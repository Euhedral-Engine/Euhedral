"""Sparse PLE FP8 row expansion against the E4M3 number grid."""

import ctypes as C
import unittest

from test_qwen4_experts import Gpu, UNAVAILABLE, bf16_bits, from_bits, np


@unittest.skipIf(UNAVAILABLE is not None, UNAVAILABLE or "")
class Fp8PleTest(unittest.TestCase):
    def test_ple_rows_decode_signed_normal_and_subnormal_codes_with_one_scale(self):
        gpu = Gpu(b'#include "qwen4/kernels.cu"\n', architecture="sm_120")
        try:
            codes = np.arange(256, dtype=np.uint8)
            scale = np.float32(0.005126953125)
            magnitudes = codes & 127
            exponents = (magnitudes >> 3).astype(np.int32)
            mantissas = magnitudes & 7
            values = np.where(exponents == 0, mantissas / 512,
                              np.ldexp(1.0 + mantissas / 8, exponents - 7))
            values[magnitudes == 127] = np.nan
            values = np.copysign(values, np.where(codes & 128, -1, 1))
            expected = bf16_bits(values * scale)
            source = gpu.upload(codes.tobytes())
            dest = gpu.zeros(expected.nbytes)
            try:
                gpu.launch("euhedral_q4_ngram_expand_fp8", 2,
                           [C.c_uint64(source), C.c_uint64(dest), C.c_uint(128), C.c_float(scale)], block=256)
                got = np.frombuffer(gpu.download(dest, expected.nbytes), dtype="<u2")
                finite = magnitudes != 127
                np.testing.assert_array_equal(got[finite], expected[finite])
                self.assertTrue(np.isnan(from_bits(got[~finite])).all())
            finally:
                gpu.free(dest)
                gpu.free(source)
        finally:
            gpu.close()
