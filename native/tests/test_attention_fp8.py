"""FP8 attention cache: the E4M3 append (codes and power-of-two group scales, bit for bit against a NumPy codec),
every attention route against a float64 oracle of causal GQA attention over the dequantised cache, fold cut
equality, row-exact verification twins and finite outputs for extreme keys.

Cache rows are 272 bytes per head row: 256 E4M3 codes of the values as computed of the H256-rotated row (the normalised Sylvester transform of nvfp4_kv.cuh, in FP32 with the kernel's butterfly
order), then 16 scale bytes, byte g scaling values 16g..16g+15 by 2^(byte - 127). Queries are rotated into the
rotated space and attention outputs back out of it, so the oracle reads the cache values rotated back.
"""
import contextlib
import ctypes as C
import struct
import unittest

try:
    import numpy as np
except ImportError:
    np = None

from gpu_harness import Gpu, NVRTC, CUDA
import attention_fold

P, U = C.c_uint64, C.c_uint
PAGE_TOKENS = 256
ROW_BYTES = 272
SATURATION = 57344.0
# Relative RMS error a route may add to the float64 oracle beyond the BF16 rounding of its output.
EXCESS = 1e-4


def bf16(values):
    bits = np.asarray(values, dtype=np.float32).view(np.uint32)
    rounded = ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16).astype(np.uint16)
    return rounded, (rounded.astype(np.uint32) << 16).view(np.float32)


def from_bf16(bits):
    return (np.asarray(bits, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)


def relative_rms(actual, expected):
    return np.sqrt(np.mean((actual - expected) ** 2) / np.mean(expected ** 2))


def e4m3_table():
    """The 127 non-negative finite E4M3 values, indexed by code."""
    code = np.arange(127)
    exponent, mantissa = code >> 3, code & 7
    return np.where(exponent == 0, mantissa / 8 * 2.0**-6, (1 + mantissa / 8) * 2.0**(exponent - 7.0))


TABLE = e4m3_table()


def encode(values):
    """Cache rows (..., 256) of finite values as (..., 272) bytes: round-to-nearest-even E4M3 codes of the values
    divided by their group's power of two (the smallest, in 2^-14..2^7, with the group maximum within 448 of it)."""
    values = np.clip(np.asarray(values, dtype=np.float32), -SATURATION, SATURATION)
    groups = values.reshape(values.shape[:-1] + (16, 16))
    bits = np.abs(groups).max(axis=-1).view(np.uint32)
    wanted = (bits >> 23).astype(np.int64) - 127 - 8 + ((bits & 0x7fffff) > 0x600000)
    exponent = np.clip(wanted, -14, 7)
    scaled = np.abs(groups.astype(np.float64)) * 2.0**(-exponent[..., None].astype(np.float64))
    above = np.minimum(np.searchsorted(TABLE, scaled), 126)
    below = np.maximum(above - 1, 0)
    choose_above = (TABLE[above] - scaled < scaled - TABLE[below]) \
        | ((TABLE[above] - scaled == scaled - TABLE[below]) & (above % 2 == 0))
    codes = np.where(choose_above, above, below).astype(np.uint8) | np.where(groups < 0, 0x80, 0).astype(np.uint8)
    scales = (exponent + 127).astype(np.uint8)
    return np.concatenate([codes.reshape(values.shape), scales], axis=-1)


def rotate(values):
    """The H256 rotation of rows (..., 256), FP32 with the order of nvfp4kv::hadamard256 (dimension d = lane + 32 r:
    the lane-bit stages first, then the register stages, then the 1/16 scale)."""
    x = np.array(values, dtype=np.float32)
    shape = x.shape
    x = x.reshape(-1, 8, 32)  # [row, r, lane]
    lane = np.arange(32)
    for stride in (1, 2, 4, 8, 16):
        peer = x[..., lane ^ stride]
        x = np.where((lane & stride) == 0, x + peer, peer - x).astype(np.float32)
    for span in (1, 2, 4):
        for base in range(0, 8, 2 * span):
            for offset in range(span):
                low, high = x[:, base + offset].copy(), x[:, base + offset + span].copy()
                x[:, base + offset], x[:, base + offset + span] = low + high, low - high
    return (x * np.float32(0.0625)).reshape(shape)


def hadamard_matrix():
    h = np.ones((1, 1))
    for _ in range(8):
        h = np.block([[h, h], [h, -h]])
    return h / 16


H = hadamard_matrix()


def cache_rows(values):
    """The cache rows of head rows `values` (..., 256): the codec of their rotation."""
    return encode(rotate(values))


def cache_values(rows):
    """The float64 head rows the cache rows hold: the decoded rotated rows rotated back."""
    return decode(rows) @ H


def decode(rows):
    """The float64 values of cache rows (..., 272) bytes."""
    rows = np.asarray(rows, dtype=np.uint8)
    codes = rows[..., :256].reshape(rows.shape[:-1] + (16, 16))
    magnitude = TABLE[np.minimum(codes & 0x7f, 126)] * np.where(codes & 0x80, -1.0, 1.0)
    return (magnitude * 2.0**(rows[..., 256:, None].astype(np.float64) - 127)).reshape(rows.shape[:-1] + (256,))


@unittest.skipIf(NVRTC is None or CUDA is None or np is None, "CUDA/NVRTC or NumPy unavailable")
class Fp8AttentionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.gpu = Gpu(b'#include "attention/kernels.cu"\n')

    @classmethod
    def tearDownClass(cls):
        cls.gpu.close()

    def owned(self, scope, ptr):
        scope.callback(self.gpu.free, ptr)
        return ptr

    def position(self, scope, value):
        return self.owned(scope, self.gpu.upload(struct.pack('<Q', value)))

    def paged(self, scope, values, heads, fill=0xA5):
        """Pages holding the FP8 encoding of `values` (tokens x heads x 256, or None to leave the fill), their
        table, and the dequantised cache the kernels must read."""
        tokens = len(values) if values is not None else 0
        encoded = cache_rows(values) if values is not None else None
        pages = []
        for page in range(max(1, (tokens + PAGE_TOKENS - 1) // PAGE_TOKENS)):
            data = np.full((PAGE_TOKENS, heads, ROW_BYTES), fill, np.uint8)
            if encoded is not None:
                chunk = encoded[page * PAGE_TOKENS:(page + 1) * PAGE_TOKENS]
                data[:len(chunk)] = chunk
            pages.append(self.owned(scope, self.gpu.upload(data.tobytes())))
        table = self.owned(scope, self.gpu.upload(np.array(pages, dtype=np.uint64).tobytes()))
        return table, pages, (cache_values(encoded) if encoded is not None else None)

    def test_codec_edges(self):
        """Zero, the saturating maximum, subnormals, mixed magnitudes: finite, within half a code step of the value
        and exact for the values the format represents."""
        rows = np.zeros((6, 256), np.float32)
        rows[1, :] = SATURATION
        rows[2, :] = -1e30
        rows[3, :] = 1e-30
        rows[4, :16] = np.linspace(-448, 448, 16)
        rows[4, 16:32] = [2.0**-9 * k for k in range(16)]
        rows[5, :16] = [1e-3, 448, 2**-14 * 3, -0.0078125, 1, 2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31]
        encoded = encode(rows)
        decoded = decode(encoded)
        self.assertTrue(np.isfinite(decoded).all())
        np.testing.assert_array_equal(np.zeros(256), decoded[0])
        np.testing.assert_array_equal(np.full(256, SATURATION), decoded[1])
        np.testing.assert_array_equal(np.full(256, -SATURATION), decoded[2])
        scale = 2.0**(encoded[..., 256:].astype(np.float64) - 127).repeat(16, axis=-1)
        clipped = np.clip(rows.astype(np.float64), -SATURATION, SATURATION)
        self.assertTrue((np.abs(decoded - clipped) <= np.abs(clipped) / 16 + scale * 2.0**-10).all())

    def test_append_encodes_rows_bit_for_bit_across_pages(self):
        rng = np.random.default_rng(4102)
        heads, query_heads, start, rows = 4, 24, 253, 9
        width = (heads + query_heads) * 256
        qbits, q = bf16(rng.normal(0, 3, (rows, width)))
        vbits, v = bf16(rng.normal(0, 3, (rows, width)) * rng.choice([1e-6, 1, 300, 1e5], (rows, width)))
        # Edge rows: all zero, a saturating group, a subnormal group, an exact power of two group.
        q[0, query_heads * 256:] = 0
        q[1, query_heads * 256:query_heads * 256 + 16] = 1e30
        q[2, query_heads * 256 + 16:query_heads * 256 + 32] = 1e-30
        q[3, query_heads * 256 + 32:query_heads * 256 + 48] = 2.0**-3
        qbits, q = bf16(q)
        with contextlib.ExitStack() as scope:
            qp, vp = self.owned(scope, self.gpu.upload(qbits.tobytes())), self.owned(scope, self.gpu.upload(vbits.tobytes()))
            pages_bytes = (start + rows + PAGE_TOKENS) // PAGE_TOKENS
            kpages = [self.owned(scope, self.gpu.zeros(PAGE_TOKENS * heads * ROW_BYTES, 0xA5)) for _ in range(pages_bytes)]
            vpages = [self.owned(scope, self.gpu.zeros(PAGE_TOKENS * heads * ROW_BYTES, 0xA5)) for _ in range(pages_bytes)]
            kt = self.owned(scope, self.gpu.upload(np.array(kpages, dtype=np.uint64).tobytes()))
            vt = self.owned(scope, self.gpu.upload(np.array(vpages, dtype=np.uint64).tobytes()))
            self.gpu.launch('euhedral_attention_kv_append_fp8', (rows * heads + 3) // 4,
                            [P(qp), P(vp), P(kt), P(vt), U(rows), U(query_heads * 256), U(heads * 256),
                             P(self.position(scope, start))])
            for source, pages in [(q, kpages), (v, vpages)]:
                data = b''.join(self.gpu.download(p, PAGE_TOKENS * heads * ROW_BYTES) for p in pages)
                expected = cache_rows(source[:, query_heads * 256:].reshape(rows, heads, 256)).tobytes()
                begin, end = start * heads * ROW_BYTES, (start + rows) * heads * ROW_BYTES
                self.assertEqual(bytes([0xA5]) * begin, data[:begin])
                self.assertEqual(expected, data[begin:end])
                self.assertEqual(bytes([0xA5]) * (len(data) - end), data[end:])

    def test_append_meets_the_codec_contract_on_heavy_tailed_rows(self):
        """Read from the device cache (not from the NumPy codec): in every group no code saturates (the group's
        largest value over its scale is at most 448), a code is at most 448, every normal value is within half an
        E4M3 step (2^-4 relative) and every value within 2^-10 scales of its rotation, and a zero group has the
        smallest scale and zero codes. Rows: one channel 1000x the others, a group maximum at and just above a power
        of two times 448, subnormal-only groups and a zero row."""
        rng = np.random.default_rng(907)
        heads, rows = 1, 12
        width = 256
        source = rng.normal(0, 1, (rows, 256)).astype(np.float32)
        source[1, 37] = 1000.0 * 4
        source[2] = rng.normal(0, 1, 256) * np.where(np.arange(256) == 200, 1000.0, 1.0)
        source[3] = 0
        source[4] = rng.normal(0, 1e-7, 256)
        source[5] = rng.normal(0, 1, 256) * 1e5
        for row, factor in zip((6, 7, 8, 9), (1.0, 1.0000001, 1.5, 1.7500001)):
            source[row] = 0
            source[row, 0] = 448.0 * factor   # an unrotated peak; rotation spreads it over the row
        source[10] = rng.choice([-1, 1], 256) * 448.0 * 2.0**5          # rotated: one channel of 448 * 2^5 * 16 saturates
        source[11] = rng.choice([-1, 1], 256) * 3.0
        qbits, _ = bf16(np.zeros((rows, 256)))
        vbits, v = bf16(source)
        with contextlib.ExitStack() as scope:
            qp, vp = self.owned(scope, self.gpu.upload(qbits.tobytes())), self.owned(scope, self.gpu.upload(vbits.tobytes()))
            kpages = [self.owned(scope, self.gpu.zeros(PAGE_TOKENS * heads * ROW_BYTES, 0xA5))]
            vpages = [self.owned(scope, self.gpu.zeros(PAGE_TOKENS * heads * ROW_BYTES, 0xA5))]
            kt = self.owned(scope, self.gpu.upload(np.array(kpages, dtype=np.uint64).tobytes()))
            vt = self.owned(scope, self.gpu.upload(np.array(vpages, dtype=np.uint64).tobytes()))
            self.gpu.launch('euhedral_attention_kv_append_fp8', (rows * heads + 3) // 4,
                            [P(qp), P(vp), P(kt), P(vt), U(rows), U(0), U(width), P(self.position(scope, 0))])
            data = np.frombuffer(self.gpu.download(vpages[0], PAGE_TOKENS * heads * ROW_BYTES), np.uint8)
        stored = data.reshape(PAGE_TOKENS, heads, ROW_BYTES)[:rows, 0]
        wanted = np.clip(rotate(v), -SATURATION, SATURATION).astype(np.float64)
        scale = 2.0**(stored[:, 256:].astype(np.float64) - 127)
        codes = TABLE[np.minimum(stored[:, :256] & 0x7f, 126)]
        self.assertTrue((stored[:, 256:] >= 113).all() and (stored[:, 256:] <= 134).all())
        self.assertTrue((codes <= 448).all())
        groups = np.abs(wanted).reshape(rows, 16, 16).max(axis=-1)
        fits = groups <= 448 * scale
        self.assertTrue(fits.all(), f'a group maximum above 448 scales: {(groups / scale)[~fits]}')
        # The scale is the smallest power of two that fits, unless it is the smallest allowed.
        smaller = scale / 2
        self.assertTrue(((groups > 448 * smaller) | (scale == 2.0**-14)).all())
        decoded = decode(stored)
        step = np.abs(wanted) / 16 + np.repeat(scale, 16, axis=-1) * 2.0**-10
        self.assertTrue((np.abs(decoded - wanted) <= step).all())
        zero = np.abs(wanted).reshape(rows, 16, 16).max(axis=-1) == 0
        self.assertTrue((scale[zero] == 2.0**-14).all())
        self.assertTrue((stored[:, :256].reshape(rows, 16, 16)[zero] & 0x7f == 0).all())

    def test_append_stores_non_finite_rows_as_saturated_codes(self):
        """A row holding NaN or an infinity rotates to elements that are all NaN or infinite; the append kernel stores
        every one as a saturated code of magnitude 57344 (a NaN as -57344) under the scale 2^7, so no code is NaN, no
        scale leaves its range and the stored row decodes to finite values. Rows: a NaN, +Inf, -Inf, opposite
        infinities, and a finite row beside them that is unchanged by their presence."""
        rows, heads, width = 5, 1, 256
        source = np.random.default_rng(31).normal(0, 1, (rows, 256)).astype(np.float32)
        source[0, 5] = np.nan
        source[1, 9] = np.inf
        source[2, 9] = -np.inf
        source[3, 0], source[3, 1] = np.inf, -np.inf
        qbits, _ = bf16(np.zeros((rows, 256)))
        vbits, v = bf16(source)
        with contextlib.ExitStack() as scope:
            qp, vp = self.owned(scope, self.gpu.upload(qbits.tobytes())), self.owned(scope, self.gpu.upload(vbits.tobytes()))
            kpages = [self.owned(scope, self.gpu.zeros(PAGE_TOKENS * heads * ROW_BYTES, 0xA5))]
            vpages = [self.owned(scope, self.gpu.zeros(PAGE_TOKENS * heads * ROW_BYTES, 0xA5))]
            kt = self.owned(scope, self.gpu.upload(np.array(kpages, dtype=np.uint64).tobytes()))
            vt = self.owned(scope, self.gpu.upload(np.array(vpages, dtype=np.uint64).tobytes()))
            self.gpu.launch('euhedral_attention_kv_append_fp8', (rows * heads + 3) // 4,
                            [P(qp), P(vp), P(kt), P(vt), U(rows), U(0), U(width), P(self.position(scope, 0))])
            data = np.frombuffer(self.gpu.download(vpages[0], PAGE_TOKENS * heads * ROW_BYTES), np.uint8)
        stored = data.reshape(PAGE_TOKENS, heads, ROW_BYTES)[:rows, 0]
        self.assertTrue((stored[:, 256:] >= 113).all() and (stored[:, 256:] <= 134).all())
        self.assertTrue(((stored[:, :256] & 0x7f) != 0x7f).all(), 'a stored code is NaN')
        decoded = decode(stored)
        self.assertTrue(np.isfinite(decoded).all())
        non_finite = decoded[:4]
        self.assertTrue((stored[:4, 256:] == 134).all())
        self.assertTrue((np.abs(non_finite) == SATURATION).all(), 'a non-finite row holds a value that is not saturated')
        self.assertTrue((non_finite[0] == -SATURATION).all(), 'a NaN row stores -57344 in every element')
        finite = decoded[4]
        wanted = rotate(v[4:5])[0].astype(np.float64)
        scale = 2.0**(stored[4, 256:].astype(np.float64) - 127)
        self.assertTrue((np.abs(finite - wanted) <= np.abs(wanted) / 16 + 2.0**-10 * np.repeat(scale, 16)).all())

    def oracle(self, q, gate, keys, values, rows, start, query_heads, heads):
        """Causal GQA attention in float64 over the cached values, gated by sigmoid(gate)."""
        length = start + rows
        expected = np.empty((rows, query_heads, 256))
        for h in range(query_heads):
            kh = h // (query_heads // heads)
            scores = q[:, h * 256:(h + 1) * 256].astype(np.float64) @ keys[:length, kh].astype(np.float64).T / 16
            scores[np.arange(length)[None, :] > (start + np.arange(rows))[:, None]] = -np.inf
            weights = np.exp(scores - scores.max(axis=1, keepdims=True))
            weights /= weights.sum(axis=1, keepdims=True)
            expected[:, h] = (weights @ values[:length, kh].astype(np.float64)) \
                / (1 + np.exp(-gate[:, h * 256:(h + 1) * 256].astype(np.float64)))
        return expected

    def routes(self, scope, qp, gp, kt, vt, rows, start, query_heads, heads, splits_from=None):
        """Every kernel route's BF16 output for the problem: (label, output values)."""
        length = start + rows
        out_bytes = rows * query_heads * 512
        observed = []
        args = [P(qp), P(gp), P(kt), P(vt)]
        def capture(label, output):
            observed.append((label, from_bf16(np.frombuffer(self.gpu.download(output, out_bytes), np.uint16))
                             .reshape(rows, query_heads, 256)))
        if query_heads // heads <= 6:
            output = self.owned(scope, self.gpu.zeros(out_bytes, 0x5A))
            state = self.owned(scope, self.gpu.zeros(attention_fold.state_bytes(rows, heads, query_heads), 0xFF))
            attention_fold.launch(self.gpu, state, 'fp8', qp, gp, kt, vt, output, rows, query_heads, heads, length,
                                  start)
            capture('euhedral_attention_prefill_fold_fp8', output)
        if rows > 1:
            pre = args + [None, U(rows), U(query_heads), U(heads), U(256), U(length), P(start)]
            for name, grid in [('euhedral_attention_prefill32_fp8', ((rows + 31) // 32) * query_heads),
                               ('euhedral_attention_prefill32_fp8_exact', ((rows + 31) // 32) * query_heads)]:
                output = self.owned(scope, self.gpu.zeros(out_bytes, 0x5A))
                pre[4] = P(output)
                self.gpu.launch(name, grid, pre)
                capture(name, output)
        else:
            position = self.position(scope, start)
            for splits in sorted(splits_from or {1, 3, min(64, (length + 47) // 48), min(64, (length + 31) // 32)}):
                for name, grid, block in [('euhedral_attention_decode_fp8', query_heads * splits, 128),
                                          ('euhedral_attention_decode_fp8_exact', query_heads * splits, 128),
                                          ('euhedral_attention_decode_gqa_fp8', heads * splits, 96)]:
                    if 'gqa' in name and query_heads // heads > 8:
                        continue
                    scratch = self.owned(scope, self.gpu.zeros(query_heads * splits * 258 * 4, 0xA5))
                    output = self.owned(scope, self.gpu.zeros(out_bytes, 0x5A))
                    self.gpu.launch(name, grid, args + [P(output), U(1), U(query_heads), U(heads), U(256), P(position),
                                                        P(0), P(scratch), U(splits)], block=block)
                    self.gpu.launch('euhedral_attention_merge_fp8', query_heads,
                                    [P(gp), P(output), P(scratch), U(query_heads), U(heads), U(splits)])
                    capture(f'{name}-splits-{splits}', output)
        return observed

    def check_routes(self, rows, start, heads, query_heads, seed, scale=1.0, splits=None):
        rng = np.random.default_rng(seed)
        length = start + rows
        width = (heads + query_heads) * 256
        qbits, q = bf16(rng.normal(0, .3, (rows, width)))
        gbits, gate = bf16(rng.normal(0, .5, (rows, width)))
        kbits, keys = bf16(rng.normal(0, scale, (length, heads, 256)))
        vbits, values = bf16(rng.normal(0, 1, (length, heads, 256)))
        with contextlib.ExitStack() as scope:
            qp, gp = self.owned(scope, self.gpu.upload(qbits.tobytes())), self.owned(scope, self.gpu.upload(gbits.tobytes()))
            kt, _, keys = self.paged(scope, keys, heads)
            vt, _, values = self.paged(scope, values, heads)
            observed = self.routes(scope, qp, gp, kt, vt, rows, start, query_heads, heads, splits)
        expected = self.oracle(q, gate, keys, values, rows, start, query_heads, heads)
        floor = relative_rms(bf16(expected)[1].astype(np.float64), expected)
        self.assertTrue(observed)
        for label, actual in observed:
            with self.subTest(route=label, rows=rows, start=start, heads=heads, query_heads=query_heads):
                error = relative_rms(actual.astype(np.float64), expected)
                self.assertLessEqual(error, floor + EXCESS, f'{label}: {error:.3e} against the BF16 floor {floor:.3e}')

    def test_prefill_routes_match_the_float64_oracle(self):
        # Chunk edges, nonzero starts, page edges, query-head groups of 1 to 6 and a 4096-key cache.
        for rows, start, heads, query_heads in [(2, 0, 4, 24), (17, 0, 4, 24), (33, 1, 4, 24), (3, 255, 2, 6),
                                                (130, 31, 1, 6), (5, 3, 1, 1), (64, 1000, 2, 12), (512, 0, 4, 24),
                                                (128, 3968, 4, 24), (512, 3584, 1, 6)]:
            self.check_routes(rows, start, heads, query_heads, seed=rows * 7919 + start)

    def test_fa2_prefill_fold_rows_are_bit_equal_under_every_grid_aligned_cut(self):
        """A query row's output depends on its absolute position and the cache alone: a prompt of three key pieces
        prefilled in one chunk equals, bit for bit, the same prompt in 2048-row chunks with a 65-row tail, in a long
        chunk and the tail, with its last row alone off the grid; and the uncut fold agrees with the float64 oracle."""
        rng = np.random.default_rng(0x51c8)
        heads, query_heads, length = 1, 6, 8448 + 65
        width = (heads + query_heads) * 256
        qbits, q = bf16(rng.normal(0, .3, (length, width)))
        gbits, gate = bf16(rng.normal(0, .5, (length, width)))
        kbits, keys = bf16(rng.normal(0, 1, (length, heads, 256)))
        vbits, values = bf16(rng.normal(0, 1, (length, heads, 256)))
        row_bytes = query_heads * 512
        with contextlib.ExitStack() as scope:
            kt, _, keys = self.paged(scope, keys, heads)
            vt, _, values = self.paged(scope, values, heads)
            state = self.owned(scope, self.gpu.zeros(attention_fold.state_bytes(length, heads, query_heads), 0xFF))

            def run(cuts):
                result = bytearray()
                for i, first in enumerate(cuts):
                    rows = (cuts[i + 1] if i + 1 < len(cuts) else length) - first
                    qp = self.owned(scope, self.gpu.upload(qbits[first:first + rows].tobytes()))
                    gp = self.owned(scope, self.gpu.upload(gbits[first:first + rows].tobytes()))
                    out = self.owned(scope, self.gpu.zeros(rows * row_bytes, 0x5A))
                    attention_fold.launch(self.gpu, state, 'fp8', qp, gp, kt, vt, out, rows, query_heads, heads,
                                          first + rows, first)
                    result += self.gpu.download(out, rows * row_bytes)
                return np.frombuffer(bytes(result), np.uint16).reshape(length, query_heads * 256)

            uncut = run([0])
            for label, cuts in {'2048-row chunks': [0, 2048, 4096, 6144, 8192, 8448],
                                'one long chunk and the tail': [0, 8448],
                                'the last row alone': [0, length - 1]}.items():
                with self.subTest(plan=label):
                    differing = np.flatnonzero((run(cuts) != uncut).any(axis=1))
                    self.assertEqual(0, differing.size, f'first differing rows {differing[:8].tolist()}')
        # The oracle over the last 64 rows (a full [rows x length] float64 score matrix of all rows is too large).
        tail = 64
        expected = self.oracle(q[-tail:], gate[-tail:], keys, values, tail, length - tail, query_heads, heads)
        floor = relative_rms(bf16(expected)[1].astype(np.float64), expected)
        error = relative_rms(from_bf16(uncut[-tail:]).reshape(tail, query_heads, 256).astype(np.float64), expected)
        self.assertLessEqual(error, floor + EXCESS, f'fold: {error:.3e} against the BF16 floor {floor:.3e}')

    def test_decode_routes_match_the_float64_oracle_with_split_kv(self):
        for start, heads, query_heads in [(0, 4, 24), (255, 2, 6), (1023, 4, 24), (1024, 4, 24), (2047, 4, 24),
                                          (4096, 4, 24), (9000, 2, 12)]:
            self.check_routes(1, start, heads, query_heads, seed=start + 11)
        # A 32768-key context at the host's split counts (48- and 32-key splits, at most 64).
        self.check_routes(1, 32767, 4, 24, seed=5, splits={64})

    def test_extreme_keys_stay_finite(self):
        """Keys and values beyond FP16 range: the tensor-core tiles saturate them, the FP32 kernels read them as they
        are; every output stays finite."""
        rng = np.random.default_rng(77)
        heads, query_heads = 4, 24
        width = (heads + query_heads) * 256
        for rows, start in [(1, 300), (1, 3000), (40, 0), (200, 3000)]:
            length = start + rows
            with self.subTest(rows=rows, start=start), contextlib.ExitStack() as scope:
                qbits, _ = bf16(rng.normal(0, .3, (rows, width)))
                gbits, _ = bf16(rng.normal(0, .5, (rows, width)))
                magnitude = rng.choice([1.0, 7e4, 1e30], (length, heads, 256))
                keys = bf16(rng.normal(0, 1, (length, heads, 256)) * magnitude / 256)[1]
                values = bf16(rng.normal(0, 1, (length, heads, 256)) * magnitude)[1]
                qp, gp = self.owned(scope, self.gpu.upload(qbits.tobytes())), self.owned(scope, self.gpu.upload(gbits.tobytes()))
                kt, _, keys = self.paged(scope, keys, heads)
                vt, _, values = self.paged(scope, values, heads)
                observed = self.routes(scope, qp, gp, kt, vt, rows, start, query_heads, heads)
                self.assertTrue(observed)
                for label, actual in observed:
                    self.assertTrue(np.isfinite(actual).all(), label)

    def test_row_exact_decode_twins_equal_one_row_decode_bitwise(self):
        """Speculative verification over an FP8 cache: every row of the multi-row twins (per-head kernel below 2048
        keys, GQA kernel from 2048, row-split merge) is bit for bit the one-row launch at that row's position."""
        query_heads, heads = 24, 4
        rng = np.random.default_rng(0x7418)
        stride = query_heads * 64 * 258
        for start in (40, 253, 1500, 2042, 3000):
            tokens = start + 8
            with contextlib.ExitStack() as scope:
                keys, _, _ = self.paged(scope, bf16(rng.normal(0, 1, (tokens, heads, 256)))[1], heads)
                values, _, _ = self.paged(scope, bf16(rng.normal(0, 1, (tokens, heads, 256)))[1], heads)
                for m in (2, 3, 4, 5, 8):
                    with self.subTest(start=start, rows=m):
                        width = (query_heads + heads) * 256
                        qk, _ = bf16(rng.standard_normal((m, width)))
                        gate, _ = bf16(rng.standard_normal((m, width)))
                        dqk = self.owned(scope, self.gpu.upload(qk.tobytes()))
                        dgate = self.owned(scope, self.gpu.upload(gate.tobytes()))
                        scratch = self.owned(scope, self.gpu.zeros(m * stride * 4))
                        together = self.owned(scope, self.gpu.zeros(m * query_heads * 256 * 2, 0xA5))
                        first, last = start + 1, start + m
                        dstart = self.position(scope, start)
                        if first < 2048:
                            below = min(last, 2047)
                            self.gpu.launch('euhedral_attention_decode_fp8_rows',
                                            (query_heads * min(64, (below + 47) // 48), m),
                                            [P(dqk), P(keys), P(values), U(query_heads), U(heads), P(dstart),
                                             P(scratch), P(stride), U(2048)], block=128)
                        if last >= 2048:
                            self.gpu.launch('euhedral_attention_decode_gqa_fp8_rows',
                                            (heads * min(64, (last + 31) // 32), m),
                                            [P(dqk), P(keys), P(values), U(query_heads), U(heads), P(dstart),
                                             P(scratch), P(stride), U(2048), U(0), U(0)], block=96)
                        self.gpu.launch('euhedral_attention_merge_fp8_rows', (query_heads, m),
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
                                self.gpu.launch('euhedral_attention_decode_gqa_fp8', heads * splits, args, block=96)
                            else:
                                self.gpu.launch('euhedral_attention_decode_fp8', query_heads * splits, args, block=128)
                            self.gpu.launch('euhedral_attention_merge_fp8', query_heads,
                                            [P(rgate), P(out), P(one), U(query_heads), U(heads), U(splits)], block=128)
                            self.assertEqual(rows[r * row_bytes:(r + 1) * row_bytes], self.gpu.download(out, row_bytes),
                                             f"row {r} at length {length}")

    def test_kernels_use_no_thread_local_memory(self):
        attribute = CUDA.cuFuncGetAttribute
        attribute.argtypes = [C.POINTER(C.c_int), C.c_int, C.c_void_p]
        attribute.restype = C.c_int
        for name in [b'euhedral_attention_prefill32_fp8', b'euhedral_attention_prefill32_fp8_exact',
                     b'euhedral_attention_prefill_fold_fp8', b'euhedral_attention_decode_fp8',
                     b'euhedral_attention_decode_fp8_exact', b'euhedral_attention_decode_gqa_fp8',
                     b'euhedral_attention_decode_gqa_fp8_rows', b'euhedral_attention_kv_append_fp8']:
            symbol, local = C.c_void_p(), C.c_int()
            self.assertEqual(0, self.gpu.function(C.byref(symbol), self.gpu.module, name), name)
            self.assertEqual(0, attribute(C.byref(local), 3, symbol))  # CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES
            self.assertEqual(0, local.value, name.decode() + ' spills to thread-local memory')


if __name__ == '__main__':
    unittest.main()
