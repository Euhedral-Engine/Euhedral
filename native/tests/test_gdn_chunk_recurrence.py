"""The chunked GDN recurrence (prepare plus recurrence kernels) against the float64 row recurrence, and its
invariance under block size and under cuts of the prompt on the 16-row chunk grid."""
import ctypes as C
import unittest
from pathlib import Path

import numpy as np

from gpu_harness import Gpu, NVRTC, SKIP_REASON

ROOT = Path(__file__).resolve().parents[2]
KH, VH, D = 2, 6, 128
WIDTH = 2 * KH * D + VH * D
SCALE = D ** -0.5
CONTROL_BYTES = 3328
STAGE_BYTES = 11520


def to_bf16(values):
    bits = np.asarray(values, dtype=np.float32).view(np.uint32)
    return ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype(np.uint16)


def from_bf16(bits):
    return (bits.astype(np.uint32) << 16).view(np.float32)


def make_inputs(rows, seed, regime):
    """BF16 rows, FP32 alpha and beta. `regime` is 'short' (alpha about 0.7) or 'long' (about 0.99), with the suffix
    '-corr' for keys that follow k_t = 0.97 k_(t-1) + noise with every fifth row an exact repeat, queries near the
    keys and beta in [0.9, 1)."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((rows, WIDTH), dtype=np.float32)
    correlated = regime.endswith('-corr')
    if correlated:
        k = x[:, KH * D: 2 * KH * D]
        for row in range(1, rows):
            k[row] = k[row - 1] if row % 5 == 4 else 0.97 * k[row - 1] + np.sqrt(1 - 0.97 ** 2) * k[row]
        x[:, : KH * D] = k + 0.3 * x[:, : KH * D]
    spread = (0.3, 0.3) if regime.startswith('short') else (0.0, 0.02)
    alpha = np.exp(-np.abs(rng.normal(spread[0], spread[1], (rows, VH)))).astype(np.float32)
    beta = rng.random((rows, VH), dtype=np.float32)
    if correlated:
        beta = (0.9 + 0.1 * beta).astype(np.float32)
    return to_bf16(x), alpha, beta


def initial_state(seed):
    return (np.random.default_rng(seed).standard_normal((VH, D, D))).astype(np.float32)


def reference(state, convolved, alpha, beta):
    """The row recurrence in float64: outputs before rounding, and the new state."""
    x = from_bf16(convolved).astype(np.float64)
    q = x[:, : KH * D].reshape(-1, KH, D)
    k = x[:, KH * D: 2 * KH * D].reshape(-1, KH, D)
    v = x[:, 2 * KH * D:].reshape(-1, VH, D)
    qn = q / np.sqrt((q * q).sum(-1, keepdims=True) + 1e-6)
    kn = k / np.sqrt((k * k).sum(-1, keepdims=True) + 1e-6)
    head = np.arange(VH) // (VH // KH)
    s = state.astype(np.float64).copy()
    out = np.empty((x.shape[0], VH, D))
    a64, b64 = alpha.astype(np.float64), beta.astype(np.float64)
    for row in range(x.shape[0]):
        kv, qv = kn[row][head], qn[row][head]
        u = v[row] - a64[row][:, None] * np.einsum('hnk,hk->hn', s, kv)
        s *= a64[row][:, None, None]
        s += (b64[row][:, None] * u)[:, :, None] * kv[:, None, :]
        out[row] = np.einsum('hnk,hk->hn', s, qv) * SCALE
    return out, s


@unittest.skipIf(NVRTC is None, f'pinned NVRTC unavailable: {SKIP_REASON}')
class GdnChunkRecurrenceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.gpu = Gpu(b'#include "gdn/kernels.cu"\n', include_dir=ROOT / 'native/src', cpp_std=17)

    @classmethod
    def tearDownClass(cls):
        cls.gpu.close()

    def launch(self, state, convolved, alpha, beta, warps=4):
        """One prepare plus one recurrence launch over the given rows; returns the new state and the outputs."""
        gpu = self.gpu
        rows = convolved.shape[0]
        chunks = (rows + 15) // 16
        buffers = [gpu.upload(np.ascontiguousarray(a).tobytes()) for a in (convolved, alpha, beta)]
        state_ptr = gpu.upload(np.ascontiguousarray(state, dtype=np.float32).tobytes())
        control = gpu.zeros(chunks * VH * CONTROL_BYTES, 0xa5)
        output = gpu.zeros((rows + 16) * VH * D * 2, 0xa5)  # 16 sentinel rows past the launch's last row
        try:
            gpu.launch('euhedral_gdn_chunk_prepare_bf16', chunks * KH,
                       [C.c_uint64(buffers[0]), C.c_uint64(buffers[1]), C.c_uint64(buffers[2]), C.c_uint64(control),
                        C.c_uint(rows), C.c_uint(KH), C.c_uint(VH), C.c_float(SCALE)], block=256)
            gpu.launch('euhedral_gdn_chunk_recurrence_bf16', VH * 8 // warps,
                       [C.c_uint64(buffers[0]), C.c_uint64(control), C.c_uint64(state_ptr), C.c_uint64(output),
                        C.c_uint(rows), C.c_uint(KH), C.c_uint(VH)],
                       block=32 * warps, shared=2 * (STAGE_BYTES + 512 * warps))
            new_state = np.frombuffer(gpu.download(state_ptr, VH * D * D * 4), dtype=np.float32).reshape(VH, D, D)
            raw = gpu.download(output, (rows + 16) * VH * D * 2)
            self.assertEqual(raw[rows * VH * D * 2:], b'\xa5' * (16 * VH * D * 2), 'rows past the launch were written')
            out = np.frombuffer(raw[:rows * VH * D * 2], dtype=np.uint16).reshape(rows, VH, D)
            return new_state.copy(), out.copy()
        finally:
            for pointer in buffers + [state_ptr, control, output]:
                gpu.free(pointer)

    def run_cuts(self, state, inputs, cuts, warps=4):
        """The launches of `cuts` row counts in order; the state at the end and all outputs."""
        convolved, alpha, beta = inputs
        outputs, start = [], 0
        for count in cuts:
            part = slice(start, start + count)
            state, out = self.launch(state, convolved[part], alpha[part], beta[part], warps)
            outputs.append(out)
            start += count
        return state, np.concatenate(outputs)

    def test_state_and_outputs_match_float64_on_four_regimes(self):
        for regime in ('short', 'long', 'short-corr', 'long-corr'):
            with self.subTest(regime=regime):
                inputs = make_inputs(2048, 11, regime)
                start = initial_state(3)
                state, out = self.run_cuts(start, inputs, (1024, 1024))
                want_out, want_state = reference(start, *inputs)
                error = np.linalg.norm((state - want_state).reshape(VH, -1), axis=1) \
                        / np.linalg.norm(want_state.reshape(VH, -1), axis=1)
                self.assertLessEqual(error.max(), 2e-6, f'worst-head state error {error.max():.3g}')
                equal = (out == to_bf16(want_out)).mean()
                self.assertGreaterEqual(equal, 0.999, f'outputs equal to the rounded reference: {equal:.5f}')

    def test_a_short_launch_from_a_large_state_matches_float64(self):
        # The initial state decays across a long launch; here it still carries most of the result.
        for regime in ('long', 'long-corr'):
            with self.subTest(regime=regime):
                inputs = make_inputs(64, 12, regime)
                start = initial_state(8)
                state, out = self.run_cuts(start, inputs, (64,))
                want_out, want_state = reference(start, *inputs)
                error = np.linalg.norm((state - want_state).reshape(VH, -1), axis=1) \
                        / np.linalg.norm(want_state.reshape(VH, -1), axis=1)
                self.assertLessEqual(error.max(), 2e-6, f'worst-head state error {error.max():.3g}')
                equal = (out == to_bf16(want_out)).mean()
                self.assertGreaterEqual(equal, 0.999, f'outputs equal to the rounded reference: {equal:.5f}')

    def test_block_size_changes_no_bit(self):
        inputs = make_inputs(100, 21, 'long-corr')
        start = initial_state(4)
        base_state, base_out = self.run_cuts(start, inputs, (100,), warps=4)
        for warps in (1, 2, 8):
            state, out = self.run_cuts(start, inputs, (100,), warps=warps)
            self.assertTrue(np.array_equal(state, base_state), f'state differs at {warps} warps')
            self.assertTrue(np.array_equal(out, base_out), f'outputs differ at {warps} warps')

    def test_cuts_on_the_chunk_grid_change_no_bit(self):
        inputs = make_inputs(200, 22, 'short-corr')
        start = initial_state(5)
        whole_state, whole_out = self.run_cuts(start, inputs, (200,))
        for cuts in ((16, 184), (64, 64, 72), (48, 16, 136)):
            state, out = self.run_cuts(start, inputs, cuts)
            self.assertTrue(np.array_equal(state, whole_state), f'state differs for cuts {cuts}')
            self.assertTrue(np.array_equal(out, whole_out), f'outputs differ for cuts {cuts}')

    def test_prompt_ending_mid_chunk_has_the_rows_of_a_longer_prompt(self):
        inputs = make_inputs(96, 23, 'long')
        start = initial_state(6)
        _, longer = self.run_cuts(start, inputs, (96,))
        for tail in (1, 8, 9, 15):
            rows = 32 + tail
            short_inputs = tuple(a[:rows] for a in inputs)
            _, out = self.run_cuts(start, short_inputs, (rows,))
            self.assertTrue(np.array_equal(out, longer[:rows]), f'rows differ for a tail of {tail}')

    def test_refused_shapes_write_nothing(self):
        gpu = self.gpu
        rows = 32
        sizes = (rows * WIDTH * 2, 4 * VH * CONTROL_BYTES, VH * D * D * 4, rows * VH * D * 2)
        shapes = {'three warps': (16, 96, VH, KH, rows), 'block not a multiple of 32': (16, 48, VH, KH, rows),
                  'nine warps': (6, 288, VH, KH, rows), 'valueHeads not a multiple of keyHeads': (16, 128, 5, KH, rows),
                  'zero key heads': (12, 128, VH, 0, rows), 'zero rows': (12, 128, VH, KH, 0)}
        for name, (grid, block, value_heads, key_heads, count) in shapes.items():
            buffers = [gpu.zeros(size, 0xa5) for size in sizes]
            try:
                gpu.launch('euhedral_gdn_chunk_recurrence_bf16', grid,
                           [C.c_uint64(buffers[0]), C.c_uint64(buffers[1]), C.c_uint64(buffers[2]),
                            C.c_uint64(buffers[3]), C.c_uint(count), C.c_uint(key_heads), C.c_uint(value_heads)],
                           block=block, shared=2 * (STAGE_BYTES + 512 * 8))
                for size, pointer in zip(sizes, buffers):
                    self.assertEqual(gpu.download(pointer, size), b'\xa5' * size, f'{name}: a buffer was written')
            finally:
                for pointer in buffers:
                    gpu.free(pointer)

    def test_one_row_launch(self):
        inputs = make_inputs(32, 24, 'short')
        start = initial_state(7)
        one = tuple(a[:1] for a in inputs)
        state, out = self.run_cuts(start, one, (1,))
        want_out, want_state = reference(start, *one)
        error = np.linalg.norm((state - want_state).reshape(VH, -1), axis=1) \
                / np.linalg.norm(want_state.reshape(VH, -1), axis=1)
        self.assertLessEqual(error.max(), 2e-6)
        self.assertGreaterEqual((out == to_bf16(want_out)).mean(), 0.999)
        _, longer = self.run_cuts(start, inputs, (32,))
        self.assertTrue(np.array_equal(out, longer[:1]), 'the one-row launch differs from row 0 of a longer launch')


if __name__ == '__main__':
    unittest.main()
