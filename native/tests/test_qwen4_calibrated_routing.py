"""Calibrated expert staging preserves token rows and their BF16 routing weights."""

import ctypes as C
import unittest

from test_qwen4_experts import Gpu, UNAVAILABLE, bf16, bf16_bits, np


@unittest.skipIf(UNAVAILABLE is not None, UNAVAILABLE or "")
class CalibratedRoutingTest(unittest.TestCase):
    def test_gather_and_in_place_weight_use_the_same_sorted_pair_rows(self):
        gpu = Gpu(b'#include "qwen4/kernels.cu"\n', architecture="sm_120")
        try:
            rows = [2, 0, 2, 1]
            weights = bf16(np.array([0.125, -0.5, 0.375, 0.25], dtype=np.float32))
            pairs = np.column_stack((rows, bf16_bits(weights))).astype("<u4")
            values = bf16(np.arange(3 * 256, dtype=np.float32).reshape(3, 256) / 128 - 3)
            lookup = gpu.upload(pairs.tobytes())
            source = gpu.upload(bf16_bits(values).tobytes())
            destination = gpu.zeros(len(rows) * 256 * 2)
            try:
                gpu.launch("euhedral_q4_expert_gather_bf16", len(rows),
                           [C.c_uint64(lookup), C.c_uint64(source), C.c_uint64(destination), C.c_uint(256)])
                gathered = np.frombuffer(gpu.download(destination, len(rows) * 256 * 2), dtype="<u2")
                np.testing.assert_array_equal(gathered, bf16_bits(values[rows]).flatten())
                gpu.launch("euhedral_q4_expert_weight_bf16", len(rows),
                           [C.c_uint64(lookup), C.c_uint64(destination), C.c_uint(256)])
                weighted = np.frombuffer(gpu.download(destination, len(rows) * 256 * 2), dtype="<u2")
                np.testing.assert_array_equal(weighted, bf16_bits(values[rows] * weights[:, None]).flatten())
            finally:
                gpu.free(destination)
                gpu.free(source)
                gpu.free(lookup)
        finally:
            gpu.close()
