"""NVFP4 weight kernels against a float64 reference of the dequantized weights.

Tensors come from the converter's NVFP4 quantizer (tools/euhedral_artifacts/nvfp4.py).
Decode accumulates in FP32 in its own order; the scalar reference (native/src/reference) in another.
"""

import contextlib
import ctypes as C
from pathlib import Path
import sys
import unittest

try:
    import numpy as np
except ImportError:
    np = None

from gpu_harness import Gpu, NVRTC, SKIP_REASON

ROOT = Path(__file__).resolve().parents[2]
UNAVAILABLE = (f"CUDA probes unavailable: {SKIP_REASON}" if NVRTC is None
               else "NumPy unavailable" if np is None else None)
converter = None
if np is not None:
    sys.path.insert(0, str(ROOT / "tools"))
    from euhedral_artifacts import nvfp4 as converter


def bf16(values):
    bits = np.asarray(values, dtype=np.float32).view(np.uint32).astype(np.uint64)
    rounded = ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype(np.uint32) << 16
    return rounded.astype(np.uint32).view(np.float32)


def to_bf16_bytes(values):
    bits = bf16(values).view(np.uint32) >> 16
    return bits.astype("<u2").tobytes()


def from_bf16_bytes(data, shape):
    return (np.frombuffer(data, "<u2").astype(np.uint32) << 16).view(np.float32).reshape(shape)


def tensor(rng, rows, k):
    """(NVFP4 tensor bytes, dequantized float32 weights [rows, k])."""
    return quantize_tensor((rng.standard_normal((rows, k)) * rng.uniform(0.01, 1.0, (rows, 1))).astype(np.float32))


def quantize_tensor(weights):
    """(NVFP4 tensor bytes, dequantized float32 weights) of float32 weights [rows, k]."""
    rows, k = weights.shape
    global_scale = converter.nvfp4_global_scale(float(np.abs(weights).max()))
    packed, scales = converter.quantize_nvfp4_rows(weights, global_scale)
    scale_offset, global_offset, size = converter.nvfp4_offsets((rows, k))
    out = bytearray(size)
    out[:packed.nbytes] = packed.tobytes()
    out[scale_offset:scale_offset + scales.nbytes] = scales.tobytes()
    out[global_offset:global_offset + 4] = np.float32(global_scale).astype("<f4").tobytes()
    return bytes(out), converter.dequantize_nvfp4_rows(packed, scales, global_scale)


def sd4_tensor(rng, rows, k):
    """(SD4 tensor bytes, the same weights as a plain NVFP4 tensor's bytes). Rows span a wide range of
    magnitudes, so the table's 16 entries are all in use."""
    weights = (rng.standard_normal((rows, k)) * np.exp(rng.uniform(-4.0, 0.0, (rows, 1)))).astype(np.float32)
    global_scale = converter.nvfp4_global_scale(float(np.abs(weights).max()))
    table = converter.sd4_table(converter.sd4_costs(weights, global_scale))
    packed, indices = converter.quantize_nvfp4_sd4_rows(weights, global_scale, table)
    assert len(np.unique(np.concatenate([indices & 15, indices >> 4]))) == 16, "every table entry in use"
    index_offset, table_offset, size = converter.nvfp4_sd4_offsets((rows, k))
    sd4 = bytearray(size)
    sd4[:packed.nbytes] = packed.tobytes()
    sd4[index_offset:index_offset + indices.nbytes] = indices.tobytes()
    sd4[table_offset:table_offset + 20] = table.tobytes() + np.float32(global_scale).astype("<f4").tobytes()
    scales = converter.expand_nvfp4_sd4(indices, table)
    scale_offset, global_offset, plain_size = converter.nvfp4_offsets((rows, k))
    plain = bytearray(plain_size)
    plain[:packed.nbytes] = packed.tobytes()
    plain[scale_offset:scale_offset + scales.nbytes] = scales.tobytes()
    plain[global_offset:global_offset + 4] = np.float32(global_scale).astype("<f4").tobytes()
    return bytes(sd4), bytes(plain)


def subtest_rng(*key):
    """A generator fixed by the subtest's own key, so the subtest draws the same inputs in any test order."""
    return np.random.default_rng([0xF4, *key])


def cancelling_case(rng, rows, n, k):
    """(NVFP4 tensor bytes, bf16 activations) whose dot products cancel to a residual of order one. The first 512
    inputs of a row repeat their weights 256 later and negate their activations, so those terms sum to zero; the
    activations there span 2**0 to 2**12, so the rounding of the warps' partial sums, which depends on their order,
    is large against the bf16 result."""
    weights = (rng.standard_normal((n, k)) * rng.uniform(0.01, 1.0, (n, 1))).astype(np.float32)
    weights[:, 256:512] = weights[:, :256]
    tensor_bytes, _ = quantize_tensor(weights)
    x = rng.standard_normal((rows, k)).astype(np.float32)
    x[:, :256] *= np.exp2(rng.integers(0, 13, (rows, 256))).astype(np.float32)
    x[:, 256:512] = -x[:, :256]
    return tensor_bytes, bf16(x)


# Decode tiles (nvfp4/kernels.cu): output rows per CTA and threads per CTA.
TILES = {"w8": (16, 256), "w4": (16, 128), "w4r2": (32, 128)}


@unittest.skipIf(UNAVAILABLE is not None, UNAVAILABLE or "")
class Nvfp4KernelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.gpu = Gpu(b'#include "nvfp4/kernels.cu"\n#include "reference/kernels.cu"\n')
        cls.rng = np.random.default_rng(0xF4)

    @classmethod
    def tearDownClass(cls):
        cls.gpu.close()

    def run_kernel(self, name, grid, x, weights, outputs, args, rows, block=128):
        with contextlib.ExitStack() as stack:
            dx = self.gpu.upload(to_bf16_bytes(x)); stack.callback(self.gpu.free, dx)
            dw = self.gpu.upload(weights); stack.callback(self.gpu.free, dw)
            dy = self.gpu.zeros(rows * outputs * 2, fill=0xA5); stack.callback(self.gpu.free, dy)
            self.gpu.launch(name, grid, [C.c_uint64(dx), C.c_uint64(dw), C.c_uint64(dy), *args], block=block)
            return from_bf16_bytes(self.gpu.download(dy, rows * outputs * 2), (rows, outputs))

    def assert_close(self, actual, expected, scale):
        error = np.abs(actual - expected)
        bound = np.abs(expected) * 2.0**-7 + scale * 1e-3
        self.assertTrue((error <= bound).all(), f"max error {error.max()} at {np.unravel_index(error.argmax(), error.shape)}")

    def decode(self, tile, x, weights, n, suffix=""):
        """Decode kernel of `tile` (w8: 16 rows per CTA, 8 warps; w4: 16 rows, 4 warps; w4r2: 32 rows, 4 warps) on x's rows."""
        rows, k = x.shape
        per_cta, block = TILES[tile]
        return self.run_kernel(f"euhedral_nvfp4_decode_rows{rows}_{tile}{suffix}", n // per_cta, x, weights, n,
                               [C.c_uint(k), C.c_uint(n)], rows, block)

    def test_decode_matches_the_reference(self):
        for tile in TILES:
            for k, n in ((640, 32), (1024, 64), (5120, 96), (17408, 32)):
                with self.subTest(tile=tile, k=k, n=n):
                    weights, dense = tensor(self.rng, n, k)
                    x = bf16(self.rng.standard_normal((1, k)).astype(np.float32))
                    expected = (x.astype(np.float64) @ dense.astype(np.float64).T)
                    self.assert_close(self.decode(tile, x, weights, n), expected, np.abs(expected).max())

    def test_rows_per_cta_do_not_change_the_bits_of_the_four_warp_tile(self):
        for k, n in ((5248, 64), (6144, 96), (17408, 64)):
            for rows in (1, 4, 8):
                with self.subTest(kernel="decode", k=k, rows=rows):
                    weights, x = cancelling_case(subtest_rng(k, n, rows, 0), rows, n, k)
                    self.assert_bitwise(self.decode("w4", x, weights, n), self.decode("w4r2", x, weights, n))
            for rows in (9, 24):
                with self.subTest(kernel="groups", k=k, rows=rows):
                    weights, x = cancelling_case(subtest_rng(k, n, rows, 1), rows, n, k)
                    self.assert_bitwise(self.decode_groups("w4", x, weights, n), self.decode_groups("w4r2", x, weights, n))

    def test_multi_row_decode_is_bitwise_one_row_decode(self):
        # 640 inputs: fewer chunks than warps; 5376: chunks that do not divide into the warps' loads in flight.
        for tile in TILES:
            for k, n in ((640, 64), (5120, 64), (5376, 64), (17408, 32)):
                weights, _ = tensor(self.rng, n, k)
                for rows in range(2, 9):
                    with self.subTest(tile=tile, k=k, rows=rows):
                        x = bf16(self.rng.standard_normal((rows, k)).astype(np.float32))
                        together = self.decode(tile, x, weights, n)
                        for row in range(rows):
                            alone = self.decode(tile, x[row:row + 1], weights, n)
                            self.assertTrue(np.array_equal(together[row].view(np.uint32), alone[0].view(np.uint32)),
                                            f"row {row}")

    def decode_groups(self, tile, x, weights, n, suffix=""):
        """Grouped decode kernel (9 to 32 rows: ceil(rows / 8) groups of 8 sharing each weight fragment) on x's rows."""
        rows, k = x.shape
        per_cta, block = TILES[tile]
        return self.run_kernel(f"euhedral_nvfp4_decode_groups{(rows + 7) // 8}_{tile}{suffix}", n // per_cta, x, weights,
                               n, [C.c_uint(k), C.c_uint(n), C.c_uint(rows)], rows, block)

    def test_grouped_decode_is_bitwise_one_row_decode(self):
        for k, n in ((5120, 64), (17408, 32)):
            weights, _ = tensor(self.rng, n, k)
            sd4, plain = sd4_tensor(self.rng, n, k)
            for tile in TILES:
                for rows in (9, 16, 21, 24, 32):
                    with self.subTest(tile=tile, k=k, rows=rows):
                        x = bf16(self.rng.standard_normal((rows, k)).astype(np.float32))
                        together = self.decode_groups(tile, x, weights, n)
                        for row in range(rows):
                            self.assert_bitwise(together[row], self.decode(tile, x[row:row + 1], weights, n)[0])
                        self.assert_bitwise(self.decode_groups(tile, x, sd4, n, "_sd4"),
                                            self.decode_groups(tile, x, plain, n))

    def test_scalar_reference_matches_the_float64_dequantization(self):
        for rows, k, n in ((1, 1024, 16), (3, 2048, 24), (9, 5120, 40)):
            with self.subTest(rows=rows, k=k, n=n):
                weights, dense = tensor(self.rng, n, k)
                x = bf16(self.rng.standard_normal((rows, k)).astype(np.float32))
                expected = x.astype(np.float64) @ dense.astype(np.float64).T
                actual = self.run_kernel("euhedral_nvfp4_reference", rows * n, x, weights, n,
                                         [C.c_uint(rows), C.c_uint(k), C.c_uint(n)], rows)
                self.assert_close(actual, expected, np.abs(expected).max())

    def assert_bitwise(self, actual, expected):
        self.assertTrue(np.array_equal(actual.view(np.uint32), expected.view(np.uint32)),
                        f"{np.count_nonzero(actual.view(np.uint32) != expected.view(np.uint32))} outputs differ")

    def test_sd4_kernels_are_bitwise_the_plain_kernels_on_the_expanded_tensor(self):
        for k, n in ((1024, 64), (5120, 128), (17408, 64)):
            sd4, plain = sd4_tensor(self.rng, n, k)
            for tile in TILES:
                for rows in range(1, 9):
                    with self.subTest(kernel="decode", tile=tile, k=k, rows=rows):
                        x = bf16(self.rng.standard_normal((rows, k)).astype(np.float32))
                        self.assert_bitwise(self.decode(tile, x, sd4, n, "_sd4"), self.decode(tile, x, plain, n))
            for rows in (1, 3):
                with self.subTest(kernel="reference", k=k, rows=rows):
                    x = bf16(self.rng.standard_normal((rows, k)).astype(np.float32))
                    args = [C.c_uint(rows), C.c_uint(k), C.c_uint(n)]
                    self.assert_bitwise(self.run_kernel("euhedral_nvfp4_reference_sd4", rows * n, x, sd4, n, args, rows),
                                        self.run_kernel("euhedral_nvfp4_reference", rows * n, x, plain, n, args, rows))


if __name__ == "__main__":
    unittest.main()
