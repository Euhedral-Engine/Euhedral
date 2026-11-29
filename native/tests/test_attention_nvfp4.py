"""NVFP4 cache exact-format and attention mathematical-oracle tests.

The CPU oracle constructs H256 from its definition, rather than reproducing the
CUDA butterfly or reduction schedule. Cache rows are 128 code + 16 scale bytes.
"""
import contextlib
import struct
import ctypes as C
import unittest

try:
    import numpy as np
except ImportError:
    np = None

from gpu_harness import Gpu, NVRTC, CUDA
import attention_fold

P, U = C.c_uint64, C.c_uint
PAGE_TOKENS = 256
ROW_BYTES = 144


def fused_shared(tiles):
    """gqa_fused::Layout<tiles, Nvfp4Kv>::kBytes: V tiles, scores, probabilities, the raw K and V rings, the pair table,
    mbarriers."""
    return 2 * 16 * 264 * 2 + tiles * 1024 + tiles * 768 + 2 * 4 * 16 * ROW_BYTES + 1024 + 8 * (12 + 4 * tiles)


if np is not None:
    # The cache's INT4 midrise grid (attention/nvfp4_kv.cuh): magnitudes m + 0.5, the scale over 7.5.
    MAGNITUDES = np.arange(8, dtype=np.float64) + .5
    MAX_MAGNITUDE = np.float32(7.5)
    SCALES = np.array([(b & 7) * 2.0**-9 if b < 8 else
                       (1 + (b & 7) / 8) * 2.0**((b >> 3) - 7)
                       for b in range(127)], dtype=np.float64)
    H = np.array([[(-1.0 if (i & j).bit_count() & 1 else 1.0) / 16
                   for j in range(256)] for i in range(256)])


def verify_splits(keys, heads, ctas):
    """attention_verify_splits: 32-key splits, at most 64 and, with `ctas`, at most one wave of ctas // heads."""
    most = 64 if ctas == 0 else min(64, max(1, ctas // heads))
    return min(most, (keys + 31) // 32)


def bf16(values):
    bits = np.asarray(values, dtype=np.float32).view(np.uint32)
    rounded = ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16).astype(np.uint16)
    return rounded, (rounded.astype(np.uint32) << 16).view(np.float32)


def nearest_even(values, representable):
    # Saturate before measuring distances: at huge magnitudes floating-point
    # subtraction can make every candidate distance equal and select code zero.
    clipped = np.clip(np.asarray(values), representable[0], representable[-1])
    distance = abs(clipped[..., None] - representable)
    minimum = distance.min(axis=-1, keepdims=True)
    # Prefer an even code for exact midpoint ties.
    rank = np.arange(len(representable)) % 2
    return np.argmin(np.where(distance == minimum, rank, 2), axis=-1)


def encode(values):
    """Codes of `values` (already divided by the scale): the nearest magnitude, integers to the larger, saturating."""
    values = np.asarray(values, dtype=np.float32)
    codes = np.minimum(np.floor(np.abs(values)), 7).astype(np.uint8)
    return codes | np.signbit(values).astype(np.uint8) * 8


def pack_row(row):
    rotated = np.asarray(row, dtype=np.float64) @ H
    groups = rotated.reshape(16, 16)
    maximum = abs(groups).max(axis=1)
    raw_scale = (maximum.astype(np.float32) / MAX_MAGNITUDE).astype(np.float32)
    scales = nearest_even(np.clip(raw_scale, 2.0**-9, 448), SCALES).astype(np.uint8)
    scales[maximum == 0] = 0
    represented = SCALES[scales]
    divided = np.divide(groups.astype(np.float32), represented.astype(np.float32)[:, None],
                        out=np.zeros((16, 16), np.float32), where=represented[:, None] != 0)
    codes = encode(divided)
    packed = (codes[:, ::2] | (codes[:, 1::2] << 4)).ravel()
    return np.concatenate([packed, scales]).tobytes()


def unpack_rows(data):
    rows = np.frombuffer(data, np.uint8).reshape(-1, ROW_BYTES)
    codes = np.empty((len(rows), 256), np.uint8)
    codes[:, ::2] = rows[:, :128] & 15
    codes[:, 1::2] = rows[:, :128] >> 4
    return MAGNITUDES[codes & 7] * np.where(codes & 8, -1, 1) * np.repeat(SCALES[rows[:, 128:]], 16, axis=1)


@unittest.skipIf(NVRTC is None or CUDA is None or np is None, "CUDA/NVRTC or NumPy unavailable")
class Nvfp4AttentionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.gpu = Gpu(b'#include "attention/kernels.cu"\n#include "attention/reference_decode_gqa.cuh"\n#include "attention/reference_prefill_fa2.cuh"\n' + br'''
extern "C" __global__ void probe_nvfp4_encode(const float* input, unsigned char* output, unsigned int count) {
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) output[i] = nvfp4kv::encode_code(input[i]);
}
extern "C" __global__ void probe_nvfp4_groups(const float* input, unsigned char* output, unsigned int count) {
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const auto value = nvfp4kv::quantize_group16(input + i * 16);
    for (int b = 0; b < 4; b++) {
        output[i * 9 + b] = value.codes_lo >> (b * 8);
        output[i * 9 + 4 + b] = value.codes_hi >> (b * 8);
    }
    output[i * 9 + 8] = value.scale;
}
extern "C" __global__ void probe_nvfp4_hadamard(
        const float* input, float* forward, float* inverse, unsigned int rows) {
    const unsigned int row = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x & 31;
    if (row >= rows) return;
    float values[8];
#pragma unroll
    for (int d = 0; d < 8; d++) values[d] = input[row * 256 + lane + d * 32];
    nvfp4kv::hadamard256(values, lane);
#pragma unroll
    for (int d = 0; d < 8; d++) forward[row * 256 + lane + d * 32] = values[d];
    nvfp4kv::hadamard256(values, lane);
#pragma unroll
    for (int d = 0; d < 8; d++) inverse[row * 256 + lane + d * 32] = values[d];
}
extern "C" __global__ void probe_nvfp4_decode(float* fp32, unsigned short* fp16) {
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 16 * 256) return;
    const float value = nvfp4kv::decode_code(i % 16) * nvfp4kv::e4m3_decode(i / 16);
    fp32[i] = value;
    fp16[i] = __half_as_ushort(__float2half_rn(value));
}
''')

    @classmethod
    def tearDownClass(cls):
        cls.gpu.close()

    def owned(self, scope, ptr):
        scope.callback(self.gpu.free, ptr)
        return ptr

    def position(self, scope, value):
        """A device copy of a quantum's start position, which the decode, append and RoPE kernels read."""
        return self.owned(scope, self.gpu.upload(struct.pack('<Q', value)))

    def paged(self, scope, tokens, heads, fill=0xA5):
        pages = [self.owned(scope, self.gpu.zeros(PAGE_TOKENS * heads * ROW_BYTES, fill))
                 for _ in range((tokens + PAGE_TOKENS - 1) // PAGE_TOKENS)]
        table = self.owned(scope, self.gpu.upload(np.array(pages, dtype=np.uint64).tobytes()))
        return table, pages

    def download_pages(self, pages, heads):
        return b''.join(self.gpu.download(p, PAGE_TOKENS * heads * ROW_BYTES) for p in pages)

    def test_quantizer_midpoints_saturation_and_scale_rounding(self):
        mids = np.arange(1, 8, dtype=np.float32)
        positive = np.concatenate(([0., 1e-30, 1e30], np.nextafter(mids, -np.inf), mids,
                                   np.nextafter(mids, np.inf))).astype(np.float32)
        inputs = np.concatenate((positive, -positive))
        with contextlib.ExitStack() as scope:
            source = self.owned(scope, self.gpu.upload(inputs.tobytes()))
            output = self.owned(scope, self.gpu.zeros(len(inputs)))
            self.gpu.launch('probe_nvfp4_encode', (len(inputs) + 127) // 128,
                            [P(source), P(output), U(len(inputs))])
            expected = encode(inputs)
            self.assertEqual(expected.tobytes(), self.gpu.download(output, len(inputs)))
        raw_scales = np.concatenate(([0, 1e-30, 1e30], SCALES,
                                     (SCALES[:-1] + SCALES[1:]) / 2)).astype(np.float32)
        groups = np.tile(np.linspace(-1, 1, 16, dtype=np.float32), (len(raw_scales), 1))
        groups *= (raw_scales * MAX_MAGNITUDE)[:, None]
        with contextlib.ExitStack() as scope:
            source = self.owned(scope, self.gpu.upload(groups.tobytes()))
            output = self.owned(scope, self.gpu.zeros(len(groups) * 9))
            self.gpu.launch('probe_nvfp4_groups', (len(groups) + 127) // 128,
                            [P(source), P(output), U(len(groups))])
            expected = []
            for group in groups:
                maximum = abs(group).max()
                if maximum == 0:
                    expected.append(bytes(9)); continue
                scale = int(nearest_even(np.clip(maximum / MAX_MAGNITUDE, 2.**-9, 448), SCALES))
                divided = group / np.float32(SCALES[scale])
                codes = encode(divided)
                expected.append((codes[::2] | (codes[1::2] << 4)).tobytes() + bytes([scale]))
            self.assertEqual(b''.join(expected), self.gpu.download(output, len(groups) * 9))

    def test_hadamard_basis_order_normalization_and_inverse(self):
        rng = np.random.default_rng(19)
        values = np.concatenate((np.eye(256, dtype=np.float32) * 16,
                                 rng.integers(-32, 33, (7, 256)).astype(np.float32) / 32))
        size = values.nbytes
        with contextlib.ExitStack() as scope:
            source = self.owned(scope, self.gpu.upload(values.tobytes()))
            forward = self.owned(scope, self.gpu.zeros(size + 1024, 0xA5))
            inverse = self.owned(scope, self.gpu.zeros(size + 1024, 0xA5))
            self.gpu.launch('probe_nvfp4_hadamard', (len(values) + 3) // 4,
                            [P(source), P(forward), P(inverse), U(len(values))])
            actual = np.frombuffer(self.gpu.download(forward, size), np.float32).reshape(-1, 256)
            restored = np.frombuffer(self.gpu.download(inverse, size), np.float32).reshape(-1, 256)
            np.testing.assert_array_equal(values.astype(np.float64) @ H, actual)
            np.testing.assert_array_equal(values, restored)
            for pointer in [forward, inverse]:
                self.assertEqual(bytes([0xA5]) * 1024, self.gpu.download(pointer + size, 1024))

    def test_every_finite_code_scale_is_exact_without_local_storage(self):
        count = 16 * 256
        with contextlib.ExitStack() as scope:
            fp32 = self.owned(scope, self.gpu.zeros(count * 4))
            fp16 = self.owned(scope, self.gpu.zeros(count * 2))
            self.gpu.launch('probe_nvfp4_decode', (count + 127) // 128, [P(fp32), P(fp16)])
            codes = np.arange(16)
            magnitude = np.copysign(MAGNITUDES[codes & 7], np.where(codes & 8, -1., 1.))
            positive_scales = np.append(SCALES, np.nan)
            all_scales = np.concatenate((positive_scales, -positive_scales))
            expected = (all_scales[:, None] * magnitude[None, :]).ravel()
            finite = np.isfinite(expected)
            for pointer, dtype, width in [(fp32, np.float32, 4), (fp16, np.float16, 2)]:
                actual = np.frombuffer(self.gpu.download(pointer, count * width), dtype)
                self.assertEqual(expected[finite].astype(dtype).tobytes(), actual[finite].tobytes())
                self.assertTrue(np.isnan(actual[~finite]).all())
            symbol = C.c_void_p()
            self.assertEqual(0, self.gpu.function(C.byref(symbol), self.gpu.module, b'probe_nvfp4_decode'))
            attribute = CUDA.cuFuncGetAttribute
            attribute.argtypes = [C.POINTER(C.c_int), C.c_int, C.c_void_p]
            attribute.restype = C.c_int
            local = C.c_int()
            self.assertEqual(0, attribute(C.byref(local), 3, symbol))  # CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES
            self.assertEqual(0, local.value, 'FP4 decode must not materialize a thread-local lookup table')
            for name in [b'euhedral_attention_prefill32_nvfp4', b'euhedral_attention_prefill32_nvfp4_exact',
                         b'euhedral_attention_prefill_fold_nvfp4', b'euhedral_attention_prefill_fold_reset',
                         b'euhedral_attention_decode_nvfp4', b'euhedral_attention_decode_nvfp4_exact',
                         b'euhedral_attention_decode_gqa_nvfp4'] + [b'euhedral_attention_decode_gqa_nvfp4_fused%d' % t
                                                                     for t in range(2, 7)]:
                self.assertEqual(0, self.gpu.function(C.byref(symbol), self.gpu.module, name))
                self.assertEqual(0, attribute(C.byref(local), 3, symbol))
                self.assertEqual(0, local.value, name.decode() + ' must not use thread-local decode tables')

    def test_attention_matches_fp64_represented_cache_oracle(self):
        for name in [b'euhedral_attention_prefill32_nvfp4', b'euhedral_attention_decode_nvfp4',
                     b'euhedral_attention_merge_nvfp4']:
            symbol = C.c_void_p()
            self.assertEqual(0, self.gpu.function(C.byref(symbol), self.gpu.module, name), name)
        rng = np.random.default_rng(107)
        # Chunk edges, nonzero starts, page edges and long split-KV tails.
        for rows, start, heads, query_heads in [(17, 0, 4, 24), (33, 1, 4, 24), (3, 255, 2, 6),
                                                (1, 0, 4, 24), (1, 255, 2, 6), (1, 1022, 4, 24),
                                                (1, 1023, 4, 24), (1, 1024, 4, 24), (1, 65536, 1, 6)]:
            with self.subTest(rows=rows, start=start), contextlib.ExitStack() as scope:
                length = start + rows
                width = (heads + query_heads) * 256
                qbits, q = bf16(rng.normal(0, .3, (rows, width)))
                gbits, gate = bf16(rng.normal(0, .2, (rows, width)))
                # Independent legal represented cache, including both signs and scale extremes.
                count = ((length + 255) // 256) * 256 * heads
                kbytes = rng.integers(0, 256, (count, 144), dtype=np.uint8)
                vbytes = rng.integers(0, 256, (count, 144), dtype=np.uint8)
                kbytes[:, 128:] = rng.integers(8, 40, (count, 16))
                vbytes[:, 128:] = rng.integers(8, 40, (count, 16))
                upload = lambda data: self.owned(scope, self.gpu.upload(data))
                qp, gp = upload(qbits.tobytes()), upload(gbits.tobytes())
                kt, kp = self.paged(scope, length, heads)
                vt, vp = self.paged(scope, length, heads)
                for data, pages in [(kbytes, kp), (vbytes, vp)]:
                    for i, ptr in enumerate(pages):
                        chunk = data[i * 256 * heads:(i + 1) * 256 * heads].tobytes()
                        self.assertEqual(0, self.gpu.htod(ptr, C.create_string_buffer(chunk), len(chunk)))
                output = self.owned(scope, self.gpu.zeros(rows * query_heads * 256 * 2))
                args = [P(qp), P(gp), P(kt), P(vt), P(output), U(rows), U(query_heads),
                        U(heads), U(256), U(length), P(start)]
                observed = []
                def capture(label):
                    actual = (np.frombuffer(self.gpu.download(output, rows * query_heads * 512), np.uint16)
                              .astype(np.uint32) << 16).view(np.float32).reshape(rows, query_heads, 256)
                    observed.append((label, actual))
                if rows > 1:
                    self.gpu.launch('euhedral_attention_prefill32_nvfp4_exact', ((rows + 31) // 32) * query_heads, args)
                    capture('prefill32_exact')
                    # The relaxed kernel sums each row's softmax denominator in four partial sums.
                    self.gpu.launch('euhedral_attention_prefill32_nvfp4', ((rows + 31) // 32) * query_heads, args)
                    capture('prefill32')
                    np.testing.assert_allclose(observed[-1][1], observed[-2][1], rtol=1e-2, atol=1e-4)
                    # The folded FlashAttention-2 prefill: 16 query rows x one KV head's query-head group per item.
                    state = self.owned(scope, self.gpu.zeros(attention_fold.state_bytes(rows, heads, query_heads)))
                    attention_fold.launch(self.gpu, state, 'nvfp4', qp, gp, kt, vt, output, rows, query_heads, heads,
                                          length, start)
                    capture('prefill_fold')
                    np.testing.assert_allclose(observed[-1][1], observed[-3][1], rtol=1e-2, atol=1e-4)
                else:
                    for splits in sorted({1, 3, min(64, (length + 47) // 48), min(64, length)}):
                        scratch = self.owned(scope, self.gpu.zeros(query_heads * splits * 258 * 4, 0xA5))
                        decode_args = args[:9] + [P(self.position(scope, start)), P(0)]
                        for name, grid, block in [('euhedral_attention_decode_nvfp4', query_heads * splits, 128),
                                                  ('euhedral_attention_decode_nvfp4_exact', query_heads * splits, 128),
                                                  ('euhedral_attention_decode_gqa_nvfp4', heads * splits, 96)]:
                            self.gpu.launch(name, grid, decode_args + [P(scratch), U(splits)], block=block)
                            self.gpu.launch('euhedral_attention_merge_nvfp4', query_heads,
                                            [P(gp), P(output), P(scratch), U(query_heads), U(heads), U(splits)])
                            capture(f'{name}-splits-{splits}')
                keys = unpack_rows(kbytes.tobytes()).reshape(-1, heads, 256)[:length]
                values = unpack_rows(vbytes.tobytes()).reshape(-1, heads, 256)[:length]
                expected = np.empty((rows, query_heads, 256), dtype=np.float64)
                for h in range(query_heads):
                    kh = h // (query_heads // heads)
                    qr = q[:, h * 256:(h + 1) * 256].astype(np.float64) @ H
                    scores = qr @ keys[:, kh].T / 16
                    scores[np.arange(length)[None, :] > (start + np.arange(rows))[:, None]] = -np.inf
                    weights = np.exp(scores - scores.max(axis=1, keepdims=True))
                    weights /= weights.sum(axis=1, keepdims=True)
                    expected[:, h] = ((weights @ values[:, kh]) @ H) / (1 + np.exp(-gate[:, h * 256:(h + 1) * 256]))
                for label, actual in observed:
                    with self.subTest(route=label):
                        np.testing.assert_allclose(actual, expected, rtol=.02, atol=.0005)

    def test_row_exact_decode_twins_equal_one_row_decode_bitwise(self):
        """Speculative verification: every row of the multi-row decode twins (per-head kernel below 2048 keys,
        GQA kernel from 2048, row-split merge) is bit for bit the one-row launch at that row's position,
        across page boundaries, partial final pages and the 2048-key kernel switch."""
        query_heads, heads = 24, 4
        rng = np.random.default_rng(0x7417)
        stride = query_heads * 64 * 258
        for start in (40, 253, 1500, 2042, 3000):
            tokens = start + 8
            with contextlib.ExitStack() as scope:
                keys, key_pages = self.paged(scope, tokens, heads)
                values, value_pages = self.paged(scope, tokens, heads)
                for page in key_pages + value_pages:
                    raw = rng.integers(0, 256, (PAGE_TOKENS * heads, ROW_BYTES), dtype=np.uint8)
                    raw[:, 128:] = rng.integers(0x28, 0x48, (PAGE_TOKENS * heads, 16), dtype=np.uint8)
                    self.gpu.htod(page, C.create_string_buffer(raw.tobytes(), raw.nbytes), raw.nbytes)
                for m in (2, 3, 4, 5, 8):
                    with self.subTest(start=start, rows=m):
                        width = (query_heads + heads) * 256
                        qk, _ = bf16(rng.standard_normal((m, width)).astype(np.float32))
                        gate, _ = bf16(rng.standard_normal((m, width)).astype(np.float32))
                        dqk = self.owned(scope, self.gpu.upload(qk.tobytes()))
                        dgate = self.owned(scope, self.gpu.upload(gate.tobytes()))
                        scratch = self.owned(scope, self.gpu.zeros(m * stride * 4))
                        together = self.owned(scope, self.gpu.zeros(m * query_heads * 256 * 2, 0xA5))
                        first, last = start + 1, start + m
                        dstart = self.position(scope, start)
                        if first < 2048:
                            below = min(last, 2047)
                            self.gpu.launch('euhedral_attention_decode_nvfp4_rows',
                                            (query_heads * min(64, (below + 47) // 48), m),
                                            [P(dqk), P(keys), P(values), U(query_heads), U(heads), P(dstart),
                                             P(scratch), P(stride), U(2048)], block=128)
                        if last >= 2048:
                            self.gpu.launch('euhedral_attention_decode_gqa_nvfp4_rows',
                                            (heads * min(64, (last + 31) // 32), m),
                                            [P(dqk), P(keys), P(values), U(query_heads), U(heads), P(dstart),
                                             P(scratch), P(stride), U(2048), U(0), U(0)], block=96)
                        self.gpu.launch('euhedral_attention_merge_nvfp4_rows', (query_heads, m),
                                        [P(dgate), P(together), P(scratch), U(query_heads), U(heads), P(dstart),
                                         P(stride), U(2048), U(0)], block=128)
                        rows = self.gpu.download(together, m * query_heads * 256 * 2)
                        row_bytes = query_heads * 256 * 2
                        for r in range(m):
                            length = start + r + 1
                            gqa = length >= 2048
                            splits = min(64, (length + 31) // 32 if gqa else (length + 47) // 48)
                            rqk = self.owned(scope, self.gpu.upload(qk[r].tobytes()))
                            rgate = self.owned(scope, self.gpu.upload(gate[r].tobytes()))
                            out = self.owned(scope, self.gpu.zeros(row_bytes, 0x5A))
                            one = self.owned(scope, self.gpu.zeros(stride * 4))
                            args = [P(rqk), P(rgate), P(keys), P(values), P(out), U(1), U(query_heads), U(heads),
                                    U(256), P(dstart), P(r), P(one), U(splits)]
                            if gqa:
                                self.gpu.launch('euhedral_attention_decode_gqa_nvfp4', heads * splits, args, block=96)
                            else:
                                self.gpu.launch('euhedral_attention_decode_nvfp4', query_heads * splits, args, block=128)
                            self.gpu.launch('euhedral_attention_merge_nvfp4', query_heads,
                                            [P(rgate), P(out), P(one), U(query_heads), U(heads), U(splits)], block=128)
                            self.assertEqual(rows[r * row_bytes:(r + 1) * row_bytes], self.gpu.download(out, row_bytes),
                                             f"row {r} at length {length}")

    def test_fused_verifier_rows_equal_row_twins_bitwise(self):
        """The fused verifier kernel (every row's query heads in one CTA per KV head and key split) writes, bit for bit,
        the row twins' partials: 2 to 8 rows, rows below and above the 2048-key switch, rows on both sides of a split
        span change (left to the twin), partial last tiles and pages, every finite cache scale."""
        query_heads, heads = 24, 4
        rng = np.random.default_rng(0x2f05)
        stride = query_heads * 64 * 258
        for start, realistic in [(2042, True), (3000, False), (4094, True), (8189, False), (16380, True), (40001, False)]:
            tokens = start + 8
            with contextlib.ExitStack() as scope:
                keys, key_pages = self.paged(scope, tokens, heads)
                values, value_pages = self.paged(scope, tokens, heads)
                for page in key_pages + value_pages:
                    raw = rng.integers(0, 256, (PAGE_TOKENS * heads, ROW_BYTES), dtype=np.uint8)
                    raw[:, 128:] = (rng.integers(0x28, 0x48, (PAGE_TOKENS * heads, 16)) if realistic
                                    else rng.integers(0, 0x7f, (PAGE_TOKENS * heads, 16)))
                    self.gpu.htod(page, C.create_string_buffer(raw.tobytes(), raw.nbytes), raw.nbytes)
                for m, ctas in [(m, ctas) for m in (2, 3, 4, 5, 6, 8) for ctas in (0, 170, 340, 20)]:
                    with self.subTest(start=start, rows=m, ctas=ctas):
                        width = (query_heads + heads) * 256
                        qk, _ = bf16(rng.standard_normal((m, width)).astype(np.float32))
                        dqk = self.owned(scope, self.gpu.upload(qk.tobytes()))
                        dstart = self.position(scope, start)
                        last = start + m
                        splits = verify_splits(last, heads, ctas)
                        tiles = (m * (query_heads // heads) + 7) // 8
                        results = []
                        for fused in (False, True):
                            scratch = self.owned(scope, self.gpu.zeros(m * stride * 4, 0x11))
                            if start + 1 < 2048:
                                self.gpu.launch('euhedral_attention_decode_nvfp4_rows',
                                                (query_heads * min(64, (min(last, 2047) + 47) // 48), m),
                                                [P(dqk), P(keys), P(values), U(query_heads), U(heads), P(dstart),
                                                 P(scratch), P(stride), U(2048)], block=128)
                            if fused:
                                self.gpu.launch(f'euhedral_attention_decode_gqa_nvfp4_fused{tiles}', heads * splits,
                                                [P(dqk), P(keys), P(values), U(query_heads), U(heads), P(dstart),
                                                 P(scratch), P(stride), U(m), U(2048), U(ctas)],
                                                block=32 * (2 * tiles + 1), shared=fused_shared(tiles))
                            self.gpu.launch('euhedral_attention_decode_gqa_nvfp4_rows', (heads * splits, m),
                                            [P(dqk), P(keys), P(values), U(query_heads), U(heads), P(dstart),
                                             P(scratch), P(stride), U(2048), U(1 if fused else 0), U(ctas)], block=96)
                            results.append(self.gpu.download(scratch, m * stride * 4))
                        self.assertEqual(results[0], results[1])

    def test_verifier_rows_under_any_split_policy_equal_one_row_decode_bitwise(self):
        """The verifier rows (per-head twin below 2048 keys, the fused kernel or the GQA twin from 2048, the row merge)
        under a split count bounded by `ctas` equal, bit for bit, the one-row decode at each row's position under the
        same bound: one page, partial pages, a split-span change inside the rows, one split and the 64-split cap."""
        query_heads, heads = 24, 4
        rng = np.random.default_rng(0x51a7)
        stride = query_heads * 64 * 258
        row_bytes = query_heads * 256 * 2
        for start in (40, 253, 2042, 3000, 8189, 33000):
            tokens = start + 8
            with contextlib.ExitStack() as scope:
                keys, key_pages = self.paged(scope, tokens, heads)
                values, value_pages = self.paged(scope, tokens, heads)
                for page in key_pages + value_pages:
                    raw = rng.integers(0, 256, (PAGE_TOKENS * heads, ROW_BYTES), dtype=np.uint8)
                    raw[:, 128:] = rng.integers(0x28, 0x48, (PAGE_TOKENS * heads, 16), dtype=np.uint8)
                    self.gpu.htod(page, C.create_string_buffer(raw.tobytes(), raw.nbytes), raw.nbytes)
                for m, ctas in [(m, ctas) for m in (2, 7) for ctas in (0, 170, 340, 20, 4)]:
                    with self.subTest(start=start, rows=m, ctas=ctas):
                        width = (query_heads + heads) * 256
                        qk, _ = bf16(rng.standard_normal((m, width)).astype(np.float32))
                        gate, _ = bf16(rng.standard_normal((m, width)).astype(np.float32))
                        dqk = self.owned(scope, self.gpu.upload(qk.tobytes()))
                        dgate = self.owned(scope, self.gpu.upload(gate.tobytes()))
                        scratch = self.owned(scope, self.gpu.zeros(m * stride * 4))
                        together = self.owned(scope, self.gpu.zeros(m * row_bytes, 0xA5))
                        dstart = self.position(scope, start)
                        last = start + m
                        tiles = (m * (query_heads // heads) + 7) // 8
                        if start + 1 < 2048:
                            self.gpu.launch('euhedral_attention_decode_nvfp4_rows',
                                            (query_heads * min(64, (min(last, 2047) + 47) // 48), m),
                                            [P(dqk), P(keys), P(values), U(query_heads), U(heads), P(dstart),
                                             P(scratch), P(stride), U(2048)], block=128)
                        if last >= 2048:
                            splits = verify_splits(last, heads, ctas)
                            self.gpu.launch(f'euhedral_attention_decode_gqa_nvfp4_fused{max(tiles, 2)}', heads * splits,
                                            [P(dqk), P(keys), P(values), U(query_heads), U(heads), P(dstart),
                                             P(scratch), P(stride), U(m), U(2048), U(ctas)],
                                            block=32 * (2 * max(tiles, 2) + 1), shared=fused_shared(max(tiles, 2)))
                            self.gpu.launch('euhedral_attention_decode_gqa_nvfp4_rows', (heads * splits, m),
                                            [P(dqk), P(keys), P(values), U(query_heads), U(heads), P(dstart),
                                             P(scratch), P(stride), U(2048), U(1), U(ctas)], block=96)
                        self.gpu.launch('euhedral_attention_merge_nvfp4_rows', (query_heads, m),
                                        [P(dgate), P(together), P(scratch), U(query_heads), U(heads), P(dstart),
                                         P(stride), U(2048), U(ctas)], block=128)
                        rows = self.gpu.download(together, m * row_bytes)
                        for r in range(m):
                            length = start + r + 1
                            gqa = length >= 2048
                            splits = verify_splits(length, heads, ctas) if gqa else min(64, (length + 47) // 48)
                            rqk = self.owned(scope, self.gpu.upload(qk[r].tobytes()))
                            rgate = self.owned(scope, self.gpu.upload(gate[r].tobytes()))
                            out = self.owned(scope, self.gpu.zeros(row_bytes, 0x5A))
                            one = self.owned(scope, self.gpu.zeros(stride * 4))
                            args = [P(rqk), P(rgate), P(keys), P(values), P(out), U(1), U(query_heads), U(heads),
                                    U(256), P(dstart), P(r), P(one), U(splits)]
                            if gqa:
                                self.gpu.launch('euhedral_attention_decode_gqa_nvfp4', heads * splits, args, block=96)
                            else:
                                self.gpu.launch('euhedral_attention_decode_nvfp4', query_heads * splits, args, block=128)
                            self.gpu.launch('euhedral_attention_merge_nvfp4', query_heads,
                                            [P(rgate), P(out), P(one), U(query_heads), U(heads), U(splits)], block=128)
                            self.assertEqual(rows[r * row_bytes:(r + 1) * row_bytes], self.gpu.download(out, row_bytes),
                                             f"row {r} at length {length}")

    def test_gqa_decode_warp_specialized_equals_single_warp_reference_bitwise(self):
        """The three-warp GQA decode kernels and the batched merge equal, bit for bit, the single-warp kernels and the
        one-lane merge they replaced (reference_decode_gqa.cuh): partials and merged output, one row and the row twin,
        across tile, page and split-boundary edges (empty splits, partial last tiles), with every finite cache scale."""
        query_heads, heads = 24, 4
        rng = np.random.default_rng(0x6b17)
        stride = query_heads * 64 * 258
        for length, realistic in [(1, True), (17, True), (33, True), (100, False), (255, True), (256, True), (257, False),
                                  (700, True), (2048, True), (2049, False), (4097, True), (9000, False), (16385, True)]:
            with self.subTest(length=length, realistic=realistic), contextlib.ExitStack() as scope:
                keys, key_pages = self.paged(scope, length + 8, heads)
                values, value_pages = self.paged(scope, length + 8, heads)
                for page in key_pages + value_pages:
                    raw = rng.integers(0, 256, (PAGE_TOKENS * heads, ROW_BYTES), dtype=np.uint8)
                    # Realistic scales, or every finite E4M3 byte (0..0x7e, including the subnormals and zero).
                    raw[:, 128:] = (rng.integers(0x28, 0x48, (PAGE_TOKENS * heads, 16)) if realistic
                                    else rng.integers(0, 0x7f, (PAGE_TOKENS * heads, 16)))
                    self.gpu.htod(page, C.create_string_buffer(raw.tobytes(), raw.nbytes), raw.nbytes)
                width = (query_heads + heads) * 256
                for rows, ctas in [(1, 0), (3, 0), (3, 170), (3, 40), (3, 3)]:
                    start = length - 1
                    qk, _ = bf16(rng.standard_normal((rows, width)).astype(np.float32))
                    gate, _ = bf16(rng.standard_normal((rows, width)).astype(np.float32))
                    dqk = self.owned(scope, self.gpu.upload(qk.tobytes()))
                    dgate = self.owned(scope, self.gpu.upload(gate.tobytes()))
                    results = []
                    for suffix, decode_block, kernel_suffix in [('_reference', 32, '_reference'), ('', 96, '')]:
                        scratch = self.owned(scope, self.gpu.zeros(rows * stride * 4, 0x11))
                        out = self.owned(scope, self.gpu.zeros(rows * query_heads * 512, 0x22))
                        if rows == 1:
                            splits = min(64, (length + 31) // 32)
                            args = [P(dqk), P(dgate), P(keys), P(values), P(out), U(1), U(query_heads), U(heads),
                                    U(256), P(self.position(scope, start)), P(0), P(scratch), U(splits)]
                            self.gpu.launch('euhedral_attention_decode_gqa_nvfp4' + suffix, heads * splits, args, block=decode_block)
                            self.gpu.launch('euhedral_attention_merge_nvfp4' + kernel_suffix, query_heads,
                                            [P(dgate), P(out), P(scratch), U(query_heads), U(heads), U(splits)])
                            used = query_heads * splits * 258 * 4
                        else:
                            first = max(0, length - rows)
                            dfirst = self.position(scope, first)
                            splits = verify_splits(length, heads, ctas)
                            self.gpu.launch('euhedral_attention_decode_gqa_nvfp4_rows' + suffix, (heads * splits, rows),
                                            [P(dqk), P(keys), P(values), U(query_heads), U(heads), P(dfirst), P(scratch),
                                             P(stride), U(0)] + ([U(0)] if not suffix else []) + [U(ctas)],
                                            block=decode_block)
                            self.gpu.launch('euhedral_attention_merge_nvfp4_rows' + kernel_suffix, (query_heads, rows),
                                            [P(dgate), P(out), P(scratch), U(query_heads), U(heads), P(dfirst), P(stride), U(0), U(ctas)])
                            used = rows * stride * 4
                        results.append((self.gpu.download(scratch, used), self.gpu.download(out, rows * query_heads * 512)))
                    self.assertEqual(results[0][0], results[1][0], f"partials, rows {rows}, ctas {ctas}")
                    self.assertEqual(results[0][1], results[1][1], f"merged output, rows {rows}, ctas {ctas}")

    def fill_pages(self, rng, pages, heads, scales):
        for page in pages:
            raw = rng.integers(0, 256, (PAGE_TOKENS * heads, ROW_BYTES), dtype=np.uint8)
            raw[:, 128:] = rng.integers(scales[0], scales[1], (PAGE_TOKENS * heads, 16))
            self.gpu.htod(page, C.create_string_buffer(raw.tobytes(), raw.nbytes), raw.nbytes)

    def test_fa2_prefill_fold_of_one_piece_equals_single_role_reference_bitwise(self):
        """A unit of one key piece (at most 4096 keys) of the folded prefill equals, bit for bit, the single-role
        FlashAttention-2 reference (reference_prefill_fa2.cuh): chunk starts inside the cache, partial row
        tiles, partial last key tiles, page edges, query-head groups of 1, 3 and 6, every finite cache scale."""
        rng = np.random.default_rng(0x7e5a)
        for rows, start, heads, query_heads in [(16, 0, 4, 24), (17, 40, 4, 24), (33, 250, 2, 12), (64, 1000, 4, 24),
                                                (130, 31, 1, 6), (20, 511, 2, 6), (5, 3, 1, 1), (96, 2000, 4, 24),
                                                (1, 4095, 2, 12), (256, 3840, 1, 6)]:
            with self.subTest(rows=rows, start=start, heads=heads, query_heads=query_heads), contextlib.ExitStack() as scope:
                length = start + rows
                width = (heads + query_heads) * 256
                qbits, _ = bf16(rng.normal(0, .3, (rows, width)))
                gbits, _ = bf16(rng.normal(0, .2, (rows, width)))
                kt, kp = self.paged(scope, length + 8, heads)
                vt, vp = self.paged(scope, length + 8, heads)
                self.fill_pages(rng, kp + vp, heads, (0, 0x7f))
                qp = self.owned(scope, self.gpu.upload(qbits.tobytes()))
                gp = self.owned(scope, self.gpu.upload(gbits.tobytes()))
                size = rows * query_heads * 512
                reference = self.owned(scope, self.gpu.zeros(size, 0x5A))
                self.gpu.launch('euhedral_attention_prefill_fa2_nvfp4_reference', ((rows + 15) // 16) * heads,
                                [P(qp), P(gp), P(kt), P(vt), P(reference), U(rows), U(query_heads), U(heads), U(256),
                                 U(length), P(start)], block=32 * (query_heads // heads))
                expected = self.gpu.download(reference, size)
                state = self.owned(scope, self.gpu.zeros(attention_fold.state_bytes(rows, heads, query_heads), 0xFF))
                out = self.owned(scope, self.gpu.zeros(size, 0x5A))
                attention_fold.launch(self.gpu, state, 'nvfp4', qp, gp, kt, vt, out, rows, query_heads, heads, length,
                                      start)
                self.assertEqual(expected, self.gpu.download(out, size))

    def test_fa2_prefill_fold_rows_are_bit_equal_under_every_grid_aligned_cut(self):
        """A query row's output depends on its absolute position and the cache alone: a prompt of three key pieces
        prefilled in one chunk equals, bit for bit, the same prompt cut into chunks that start on the 256-token grid
        (2048-row chunks, short and long chunks, tails of 1, 8, 9, 64, 65, 127 and 128 rows) and a last row run alone
        off the grid; the same launch twice gives the same bits. The uncut result agrees with the single-role reference within the relaxed
        numerics of a fold of several pieces."""
        rng = np.random.default_rng(0xc07)
        body = 8448  # 33 pages; three 4096-key pieces once the tail is added
        for heads, query_heads, tails in [(2, 12, [1, 8, 9, 64, 65, 127, 128]), (1, 1, [1, 64, 65])]:
            with contextlib.ExitStack() as scope:
                group = query_heads // heads
                width = (heads + query_heads) * 256
                total = body + 128
                qbits, _ = bf16(rng.normal(0, .3, (total, width)))
                gbits, _ = bf16(rng.normal(0, .2, (total, width)))
                kt, kp = self.paged(scope, total, heads)
                vt, vp = self.paged(scope, total, heads)
                self.fill_pages(rng, kp + vp, heads, (0x20, 0x48))
                row_bytes = query_heads * 512
                state = self.owned(scope, self.gpu.zeros(attention_fold.state_bytes(total, heads, query_heads), 0xFF))
                for tail in tails:
                    length = body + tail
                    plans = {'2048-row chunks': [0, 2048, 4096, 6144, 8192],
                             'one long chunk and the tail': [0, 8448],
                             'short then long': [0, 256, 4352, 8448],
                             'the last row alone': [0, length - 1]}

                    def run(cuts):
                        result = bytearray()
                        for i, first in enumerate(cuts):
                            rows = (cuts[i + 1] if i + 1 < len(cuts) else length) - first
                            qp = self.owned(scope, self.gpu.upload(qbits[first:first + rows].tobytes()))
                            gp = self.owned(scope, self.gpu.upload(gbits[first:first + rows].tobytes()))
                            out = self.owned(scope, self.gpu.zeros(rows * row_bytes, 0x5A))
                            attention_fold.launch(self.gpu, state, 'nvfp4', qp, gp, kt, vt, out, rows, query_heads,
                                                  heads, first + rows, first)
                            result += self.gpu.download(out, rows * row_bytes)
                            self.gpu.free(out); self.gpu.free(gp); self.gpu.free(qp)
                        return np.frombuffer(bytes(result), np.uint16).reshape(length, query_heads * 256)

                    uncut = run([0])
                    with self.subTest(heads=heads, query_heads=query_heads, tail=tail, plan='uncut, again'):
                        np.testing.assert_array_equal(run([0]), uncut)
                    for label, cuts in plans.items():
                        with self.subTest(heads=heads, query_heads=query_heads, tail=tail, plan=label):
                            actual = run(cuts)
                            differing = np.flatnonzero((actual != uncut).any(axis=1))
                            self.assertEqual(0, differing.size, f'first differing rows {differing[:8].tolist()}')
                if tails[-1] == 128:
                    with self.subTest(heads=heads, query_heads=query_heads, plan='reference'):
                        length = body + 128
                        qp = self.owned(scope, self.gpu.upload(qbits.tobytes()))
                        gp = self.owned(scope, self.gpu.upload(gbits.tobytes()))
                        out = self.owned(scope, self.gpu.zeros(length * row_bytes, 0x5A))
                        self.gpu.launch('euhedral_attention_prefill_fa2_nvfp4_reference', ((length + 15) // 16) * heads,
                                        [P(qp), P(gp), P(kt), P(vt), P(out), U(length), U(query_heads), U(heads),
                                         U(256), U(length), P(0)], block=32 * group)
                        expected = (np.frombuffer(self.gpu.download(out, length * row_bytes), np.uint16)
                                    .astype(np.uint32) << 16).view(np.float32)
                        observed = (uncut.reshape(-1).astype(np.uint32) << 16).view(np.float32)
                        np.testing.assert_allclose(observed, expected, rtol=2e-2, atol=1e-3)

    def test_split_append_and_prefill_preserve_cache_and_continuation(self):
        rows, heads, query_heads = 261, 1, 6
        width = (heads + query_heads) * 256
        rng = np.random.default_rng(101)
        qbits, qvalues = bf16(rng.integers(-32, 33, (rows + 1, width)) / 32)
        gbits, gates = bf16(rng.integers(-32, 33, (rows + 1, width)) / 32)
        with contextlib.ExitStack() as scope:
            own = lambda ptr: self.owned(scope, ptr)
            q, gate = own(self.gpu.upload(qbits.tobytes())), own(self.gpu.upload(gbits.tobytes()))
            results = []
            for chunks in [[261], [253, 3, 5]]:
                kt, kp = self.paged(scope, rows, heads)
                vt, vp = self.paged(scope, rows, heads)
                out = own(self.gpu.zeros(rows * query_heads * 512, 0xA5))
                start = 0
                for count in chunks:
                    old_k, old_v = self.download_pages(kp, heads), self.download_pages(vp, heads)
                    offset = start * width * 2
                    self.gpu.launch('euhedral_attention_kv_append_nvfp4', (count * heads + 3) // 4,
                                    [P(q + offset), P(gate + offset), P(kt), P(vt), U(count),
                                     U(query_heads * 256), U(heads * 256), P(self.position(scope, start))])
                    current_k, current_v = self.download_pages(kp, heads), self.download_pages(vp, heads)
                    prefix = start * heads * ROW_BYTES
                    self.assertEqual(old_k[:prefix], current_k[:prefix])
                    self.assertEqual(old_v[:prefix], current_v[:prefix])
                    self.gpu.launch('euhedral_attention_prefill32_nvfp4', ((count + 31) // 32) * query_heads,
                                    [P(q + offset), P(gate + offset), P(kt), P(vt),
                                     P(out + start * query_heads * 512), U(count), U(query_heads), U(heads),
                                     U(256), U(start + count), P(start)])
                    start += count
                prefill = self.gpu.download(out, rows * query_heads * 512)
                offset = rows * width * 2
                self.gpu.launch('euhedral_attention_kv_append_nvfp4', 1,
                                [P(q + offset), P(gate + offset), P(kt), P(vt), U(1),
                                 U(query_heads * 256), U(heads * 256), P(self.position(scope, rows))])
                after_k, after_v = self.download_pages(kp, heads), self.download_pages(vp, heads)
                self.assertEqual(current_k[:rows * ROW_BYTES], after_k[:rows * ROW_BYTES])
                self.assertEqual(current_v[:rows * ROW_BYTES], after_v[:rows * ROW_BYTES])
                scratch = own(self.gpu.zeros(query_heads * 2 * 258 * 4, 0xA5))
                self.gpu.launch('euhedral_attention_decode_nvfp4', query_heads * 2,
                                [P(q + offset), P(gate + offset), P(kt), P(vt), P(out), U(1),
                                 U(query_heads), U(heads), U(256), P(self.position(scope, rows)), P(0), P(scratch), U(2)])
                self.gpu.launch('euhedral_attention_merge_nvfp4', query_heads,
                                [P(gate + offset), P(out), P(scratch), U(query_heads), U(heads), U(2)])
                decoded = self.gpu.download(out, query_heads * 512)
                actual = (np.frombuffer(decoded, np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(query_heads, 256)
                keys = unpack_rows(after_k[:(rows + 1) * ROW_BYTES])
                values = unpack_rows(after_v[:(rows + 1) * ROW_BYTES])
                for head in range(query_heads):
                    query = qvalues[rows, head * 256:(head + 1) * 256].astype(np.float64) @ H
                    scores = query @ keys.T / 16
                    weights = np.exp(scores - scores.max()); weights /= weights.sum()
                    expected = (weights @ values) @ H
                    expected /= 1 + np.exp(-gates[rows, head * 256:(head + 1) * 256].astype(np.float64))
                    np.testing.assert_allclose(actual[head], expected, rtol=.02, atol=.0005)
                results.append((after_k, after_v, prefill, decoded))
            self.assertEqual(results[0][0], results[1][0])
            self.assertEqual(results[0][1], results[1][1])
            self.assertEqual(results[0][2], results[1][2])
            self.assertEqual(results[0][3], results[1][3])

    def test_append_crosses_pages_and_preserves_prefix_tail(self):
        symbol = C.c_void_p()
        self.assertEqual(0, self.gpu.function(C.byref(symbol), self.gpu.module,
                                            b'euhedral_attention_kv_append_nvfp4'),
                         'NVFP4 cache append kernel is missing')
        rng = np.random.default_rng(4102)
        heads, query_heads, start, rows = 4, 24, 253, 9
        width = (heads + query_heads) * 256
        # Dyadic represented inputs make the H256 sums exact in FP32.
        qbits, q = bf16(rng.integers(-32, 33, (rows, width)) / 32)
        vbits, v = bf16(rng.integers(-32, 33, (rows, width)) / 32)
        q[:, query_heads * 256:][0] = 0
        qbits, q = bf16(q)
        with contextlib.ExitStack() as scope:
            upload = lambda data: self.owned(scope, self.gpu.upload(data))
            qp, vp = upload(qbits.tobytes()), upload(vbits.tobytes())
            kt, kp = self.paged(scope, start + rows + 5, heads)
            vt, vpages = self.paged(scope, start + rows + 5, heads)
            self.gpu.launch('euhedral_attention_kv_append_nvfp4', (rows * heads + 3) // 4,
                            [P(qp), P(vp), P(kt), P(vt), U(rows), U(query_heads * 256),
                             U(heads * 256), P(self.position(scope, start))])
            for source, pages in [(q, kp), (v, vpages)]:
                data = self.download_pages(pages, heads)
                expected = b''.join(pack_row(row) for row in source[:, query_heads * 256:].reshape(-1, 256))
                begin, end = start * heads * ROW_BYTES, (start + rows) * heads * ROW_BYTES
                self.assertEqual(data[:begin], bytes([0xA5]) * begin)
                self.assertEqual(data[begin:end], expected)
                self.assertEqual(data[end:], bytes([0xA5]) * (len(data) - end))


if __name__ == '__main__':
    unittest.main()
