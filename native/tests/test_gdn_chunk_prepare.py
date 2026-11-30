"""The chunk control blocks of the chunked GDN recurrence against a float64 host computation of the same fields."""
import ctypes as C
import math
import random
import struct
import unittest
from pathlib import Path

from gpu_harness import Gpu, NVRTC, SKIP_REASON

ROOT = Path(__file__).resolve().parents[2]
KEY_HEADS, VALUE_HEADS, DIM = 2, 6, 128
GROUP = VALUE_HEADS // KEY_HEADS
WIDTH = 2 * KEY_HEADS * DIM + VALUE_HEADS * DIM
SCALE = DIM ** -0.5
CONTROL_BYTES = 3328
CONTROL_FLOATS = (16, 16, 16, 1, 15)  # pa, ha, zc, decay, reserved


def bf16(value):
    bits = struct.unpack('<I', struct.pack('<f', value))[0]
    return (bits + 0x7fff + ((bits >> 16) & 1)) >> 16


def bf16_value(bits):
    return struct.unpack('<f', struct.pack('<I', bits << 16))[0]


def make_inputs(rows, seed, zero_alpha=()):
    """BF16 rows with keys and queries correlated across rows (so the Gram entries matter), alpha in (0, 1], beta in
    [0.5, 1). `zero_alpha` lists (row, valueHead) pairs whose alpha is exactly 0; a head of None is every head."""
    rng = random.Random(seed)
    values = [rng.gauss(0.0, 1.0) for _ in range(rows * WIDTH)]
    for row in range(1, rows):
        base, previous = row * WIDTH, (row - 1) * WIDTH
        for column in range(2 * KEY_HEADS * DIM):
            values[base + column] = 0.8 * values[previous + column] + 0.6 * values[base + column]
    bits = [bf16(value) for value in values]
    alpha = [math.exp(-abs(rng.gauss(0.3, 0.3))) for _ in range(rows * VALUE_HEADS)]
    beta = [0.5 + 0.5 * rng.random() for _ in range(rows * VALUE_HEADS)]
    for row, head in zero_alpha:
        for h in range(VALUE_HEADS) if head is None else (head,):
            alpha[row * VALUE_HEADS + h] = 0.0
    alpha = list(struct.unpack(f'<{len(alpha)}f', struct.pack(f'<{len(alpha)}f', *alpha)))
    beta = list(struct.unpack(f'<{len(beta)}f', struct.pack(f'<{len(beta)}f', *beta)))
    return bits, alpha, beta


def dot(x, y):
    return sum(a * b for a, b in zip(x, y))


def expected_block(bits, alpha, beta, rows, chunk, value_head):
    """The control block of one (chunk, value head) in float64: T, M (16 x 16 each), pa, ha, zc, decay."""
    key_head = value_head // GROUP
    row0 = chunk * 16
    k, q, a, b = [], [], [], []
    for i in range(16):
        real = row0 + i < rows
        base = (row0 + i) * WIDTH
        q.append([bf16_value(bits[base + key_head * DIM + n]) if real else 0.0 for n in range(DIM)])
        k.append([bf16_value(bits[base + KEY_HEADS * DIM + key_head * DIM + n]) if real else 0.0 for n in range(DIM)])
        a.append(alpha[(row0 + i) * VALUE_HEADS + value_head] if real else 1.0)
        b.append(beta[(row0 + i) * VALUE_HEADS + value_head] if real else 0.0)
    c = [1.0 / math.sqrt(dot(k[i], k[i]) + 1e-6) for i in range(16)]
    d = [1.0 / math.sqrt(dot(q[i], q[i]) + 1e-6) for i in range(16)]

    def decay_between(j, i):
        product = 1.0
        for l in range(j + 1, i + 1):
            product *= a[l]
        return product

    lower = [[b[i] * decay_between(j, i) * c[i] * c[j] * dot(k[i], k[j]) if j < i else 0.0 for j in range(16)]
             for i in range(16)]
    m = [[SCALE * decay_between(j, i) * d[i] * c[j] * dot(q[i], k[j]) if j <= i else 0.0 for j in range(16)]
         for i in range(16)]
    t = [[0.0] * 16 for _ in range(16)]
    for j in range(16):
        for r in range(16):
            x = b[r] if r == j else 0.0
            for s in range(r):
                x -= lower[r][s] * t[s][j]
            t[r][j] = x
    through = [decay_between(-1, i) for i in range(16)]
    after = [decay_between(i, 15) for i in range(16)]
    return (t, m, [through[i] * c[i] for i in range(16)], [SCALE * through[i] * d[i] for i in range(16)],
            [after[i] * c[i] for i in range(16)], through[15])


def parse_block(raw):
    """The fields of one control block: three 16 x 16 term sets of T and of M summed to float64, then the floats."""
    shorts = struct.unpack_from('<1536H', raw, 0)
    matrices = []
    for part in range(2):
        terms = shorts[part * 768:(part + 1) * 768]
        matrices.append([[sum(bf16_value(terms[256 * n + 16 * i + j]) for n in range(3)) for j in range(16)]
                         for i in range(16)])
    floats = struct.unpack_from('<64f', raw, 3072)
    return matrices[0], matrices[1], floats[0:16], floats[16:32], floats[32:48], floats[48], floats[49:64], shorts


@unittest.skipIf(NVRTC is None, f'pinned NVRTC unavailable: {SKIP_REASON}')
class GdnChunkPrepareTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.gpu = Gpu(b'#include "gdn/kernels.cu"\n', include_dir=ROOT / 'native/src', cpp_std=17)

    @classmethod
    def tearDownClass(cls):
        cls.gpu.close()

    def prepare(self, rows, bits, alpha, beta):
        gpu = self.gpu
        chunks = (rows + 15) // 16
        packed = (struct.pack(f'<{len(bits)}H', *bits), struct.pack(f'<{len(alpha)}f', *alpha),
                  struct.pack(f'<{len(beta)}f', *beta))
        inputs = [gpu.upload(data) for data in packed]
        size = chunks * VALUE_HEADS * CONTROL_BYTES
        control = gpu.zeros(size, 0xa5)
        try:
            gpu.launch('euhedral_gdn_chunk_prepare_bf16', chunks * KEY_HEADS,
                       [C.c_uint64(inputs[0]), C.c_uint64(inputs[1]), C.c_uint64(inputs[2]), C.c_uint64(control),
                        C.c_uint(rows), C.c_uint(KEY_HEADS), C.c_uint(VALUE_HEADS), C.c_float(SCALE)], block=256)
            return gpu.download(control, size)
        finally:
            gpu.free(control)
            for pointer in inputs:
                gpu.free(pointer)

    def check(self, rows, seed, zero_alpha=()):
        bits, alpha, beta = make_inputs(rows, seed, zero_alpha)
        raw = self.prepare(rows, bits, alpha, beta)
        chunks = (rows + 15) // 16
        for chunk in range(chunks):
            valid = min(16, rows - 16 * chunk)
            for head in range(VALUE_HEADS):
                at = (chunk * VALUE_HEADS + head) * CONTROL_BYTES
                got = parse_block(raw[at:at + CONTROL_BYTES])
                want = expected_block(bits, alpha, beta, rows, chunk, head)
                where = f'rows {rows} chunk {chunk} head {head}'
                self.assertEqual(got[6], tuple([0.0] * 15), f'{where}: reserved is zero')
                self.assertTrue(all(math.isfinite(x) for part in got[:2] for line in part for x in line), where)
                for name, g, w in (('T', got[0], want[0]), ('M', got[1], want[1])):
                    scale = max(abs(x) for line in w for x in line)
                    for i in range(16):
                        for j in range(16):
                            if i >= valid or j >= valid:
                                self.assertEqual(g[i][j], 0.0, f'{where}: {name}[{i}][{j}] of a padding row or column')
                            self.assertAlmostEqual(g[i][j], w[i][j], delta=1e-6 * scale + 1e-6 * abs(w[i][j]),
                                                   msg=f'{where}: {name}[{i}][{j}]')
                for name, g, w in (('pa', got[2], want[2]), ('ha', got[3], want[3]), ('zc', got[4], want[4])):
                    for i in range(16):
                        self.assertAlmostEqual(g[i], w[i], delta=1e-6 * abs(w[i]), msg=f'{where}: {name}[{i}]')
                self.assertAlmostEqual(got[5], want[5], delta=1e-6 * abs(want[5]), msg=f'{where}: decay')

    def test_refused_shapes_write_nothing(self):
        gpu = self.gpu
        rows = 32
        shapes = {'block of 128 threads': (128, KEY_HEADS, VALUE_HEADS), 'block of 64 threads': (64, KEY_HEADS, VALUE_HEADS),
                  'nine value heads per key head': (256, 1, 9), 'valueHeads not a multiple of keyHeads': (256, 2, 5),
                  'zero key heads': (256, 0, VALUE_HEADS)}
        for name, (block, key_heads, value_heads) in shapes.items():
            sizes = (rows * WIDTH * 2, rows * VALUE_HEADS * 4, rows * VALUE_HEADS * 4, 2 * VALUE_HEADS * CONTROL_BYTES)
            buffers = [gpu.zeros(size, 0xa5) for size in sizes]
            try:
                gpu.launch('euhedral_gdn_chunk_prepare_bf16', 4,
                           [C.c_uint64(buffers[0]), C.c_uint64(buffers[1]), C.c_uint64(buffers[2]),
                            C.c_uint64(buffers[3]), C.c_uint(rows), C.c_uint(key_heads), C.c_uint(value_heads),
                            C.c_float(SCALE)], block=block)
                self.assertEqual(gpu.download(buffers[3], sizes[3]), b'\xa5' * sizes[3], f'{name}: control was written')
            finally:
                for pointer in buffers:
                    gpu.free(pointer)

    def test_full_chunk_matches_float64(self):
        self.check(16, 1)

    def test_chunks_after_the_first_match_float64(self):
        self.check(48, 2)

    def test_partial_chunk_pads_with_identity_decay_and_zero_matrices(self):
        self.check(37, 3)

    def test_chunk_with_one_real_row(self):
        self.check(17, 4)

    def test_launch_shorter_than_one_chunk(self):
        self.check(7, 5)

    def test_zero_alpha_gives_finite_blocks_without_division(self):
        # A zero alpha in a middle row of one head, and in every head of the last real row of a partial chunk.
        self.check(21, 6, zero_alpha=[(3, 1), (4, None), (20, None), (9, 4)])


if __name__ == '__main__':
    unittest.main()
