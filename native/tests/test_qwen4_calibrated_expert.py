"""Calibrated FP4 activations and expert projections against independently decoded operands."""

import contextlib
import ctypes as C
import json
import os
import struct
import unittest

from test_qwen4_experts import Gpu, UNAVAILABLE, bf16, bf16_bits, from_bits, np

QUANTIZE = "euhedral_q4_calibrated_quantize"
GATE_UP = "euhedral_q4_calibrated_gate_up_swiglu"
DOWN = "euhedral_q4_calibrated_down"
MMA_GATE_UP = "euhedral_q4_calibrated_mma_gate_up"
MMA_DOWN = "euhedral_q4_calibrated_mma_down"
FP4 = (0, 0.5, 1, 1.5, 2, 3, 4, 6)


def e4m3(code):
    exponent, mantissa = divmod(code, 8)
    if exponent == 0:
        return mantissa * 2.0 ** -9
    return (1.0 + mantissa / 8.0) * 2.0 ** (exponent - 7)


def nearest_even(values, grid):
    hi = np.minimum(np.searchsorted(grid, values), len(grid) - 1)
    lo = np.maximum(0, hi - 1)
    left, right = values - grid[lo], grid[hi] - values
    return np.where((left < right) | ((left == right) & ((lo & 1) == 0)), lo, hi).astype(np.uint8)


def unpack(pairs):
    codes = np.empty((pairs.shape[0], 2 * pairs.shape[1]), dtype=np.uint8)
    codes[:, ::2], codes[:, 1::2] = pairs & 15, pairs >> 4
    return codes


def quantize(x, scale):
    blocks = x.reshape(x.shape[0], -1, 16)
    grid = np.array([e4m3(code) for code in range(127)])
    scales = nearest_even(np.abs(blocks).max(axis=-1).astype(np.float64) / (6 * scale), grid)
    step = grid[scales][..., None] * scale
    magnitude = np.divide(np.abs(blocks), step, out=np.zeros(blocks.shape), where=step != 0)
    codes = nearest_even(magnitude, np.array(FP4)) | (np.signbit(blocks).astype(np.uint8) << 3)
    codes = codes.reshape(x.shape)
    return codes[:, ::2] | (codes[:, 1::2] << 4), scales


def assert_nearest(actual, normalized, grid):
    expected = nearest_even(normalized, grid)
    different = actual != expected
    if different.any():
        left, right = actual[different].astype(int), expected[different].astype(int)
        np.testing.assert_array_equal(np.abs(left - right), np.ones(left.size))
        # FP32 reciprocal approximations can move an exact midpoint to either side.
        midpoint = (grid[left] + grid[right]) * 0.5
        np.testing.assert_allclose(normalized[different], midpoint, rtol=8 * np.finfo(np.float32).eps, atol=0)


def assert_quantized(actual, x, scale):
    pairs, scales = actual
    blocks = x.astype(np.float64).reshape(x.shape[0], -1, 16)
    grid = np.array([e4m3(code) for code in range(127)])
    assert_nearest(scales, np.abs(blocks).max(axis=-1) / (6 * scale), grid)
    step = grid[scales][..., None] * scale
    magnitude = np.divide(np.abs(blocks), step, out=np.zeros(blocks.shape), where=step != 0)
    codes = unpack(pairs).reshape(blocks.shape)
    np.testing.assert_array_equal(codes >> 3, np.signbit(blocks))
    assert_nearest(codes & 7, magnitude, np.array(FP4))


def expand(pairs, scales):
    codes = unpack(pairs)
    values = np.where(codes & 8, -1, 1) * np.array(FP4)[codes & 7]
    grid = np.array([e4m3(code) for code in range(127)])
    return values * np.repeat(grid[scales], 16, axis=1)


def weight_tensor(pairs, scales, global_scale):
    padded = lambda data: data + bytes(-len(data) % 256)
    return padded(pairs.tobytes()) + padded(scales.tobytes()) + struct.pack("<f", global_scale)


def synthetic_expert():
    rng = np.random.default_rng(1654)
    return [(rng.integers(0, 256, (256, 64), dtype=np.uint8),
             rng.integers(48, 57, (256, 8), dtype=np.uint8), 2.0 ** -5, 2.0 ** -7),
            (rng.integers(0, 256, (128, 64), dtype=np.uint8),
             rng.integers(48, 57, (128, 8), dtype=np.uint8), 2.0 ** -6, 2.0 ** -9)]


def source_expert(path):
    prefix = "model.language_model.layers.0.mlp.experts.0."
    with open(path, "rb") as shard:
        size, = struct.unpack("<Q", shard.read(8))
        header = json.loads(shard.read(size))

        def tensor(projection, field, dtype):
            entry = header[f"{prefix}{projection}_proj.{field}"]
            start, end = entry["data_offsets"]
            shard.seek(8 + size + start)
            return np.frombuffer(shard.read(end - start), dtype=dtype).reshape(entry["shape"])

        def projection(name):
            return (
                tensor(name, "weight", np.uint8),
                tensor(name, "weight_scale", np.uint8),
                tensor(name, "weight_scale_2", "<f4").item(),
                tensor(name, "input_scale", "<f4").item(),
            )

        gate, up, down = map(projection, ("gate", "up", "down"))
        if gate[2:] != up[2:] or gate[3] == down[3]:
            raise ValueError("unexpected expert calibration")
        return [(np.concatenate((gate[0], up[0])), np.concatenate((gate[1], up[1])), *gate[2:]), down]


@unittest.skipIf(UNAVAILABLE is not None, UNAVAILABLE or "")
class CalibratedExpertTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.gpu = Gpu(b'#include "qwen4/kernels.cu"\n', architecture="sm_120")

    @classmethod
    def tearDownClass(cls):
        cls.gpu.close()

    def capture_quantized(self, source, packed, rows, k, scale):
        self.gpu.launch(QUANTIZE, rows, [C.c_uint64(source), C.c_uint64(packed), C.c_uint(rows), C.c_uint(k),
                                        C.c_float(scale)])
        data = np.frombuffer(self.gpu.download(packed, rows * (k // 2 + k // 16)), dtype=np.uint8)
        code_end = rows * (k // 2)
        return data[:code_end].reshape(rows, k // 2), data[code_end:].reshape(rows, k // 16)

    def test_quantization_rounds_ties_and_saturates_with_the_checkpoint_global(self):
        for rows in (1, 9):
            x = np.zeros((rows, 128), dtype=np.float32)
            # With global 1 and block amax = 6, FP4 midpoints round to even.
            x[:, :10] = [6.0, 0.25, -0.25, 0.75, -0.75, 1.25, -1.25, 1.75, -1.75, 0.0]
            x[:, 16:20] = [1e30, -1e30, 350.0, -350.0]  # scale saturates, smaller values use the saturated scale
            x[:, 32] = 6.375  # E4M3 tie between 1 and 1.125
            x[:, 48] = 7.125  # E4M3 tie between 1.125 and 1.25
            x[:, 64:66] = [2.0 ** -16, -(2.0 ** -16)]  # scale underflows to zero
            with contextlib.ExitStack() as scope:
                source = self.gpu.upload(bf16_bits(x).tobytes())
                packed = self.gpu.zeros(rows * 72)
                scope.callback(self.gpu.free, source)
                scope.callback(self.gpu.free, packed)
                actual = self.capture_quantized(source, packed, rows, 128, 1.0)
            for got, expected in zip(actual, quantize(bf16(x), 1.0)):
                np.testing.assert_array_equal(got, expected)

    def expert(self, parameters, rows, tensor_core=False):
        gate_up, down = parameters
        hidden, inter = down[0].shape[0], down[0].shape[1] * 2
        rng = np.random.default_rng(8675309)
        x = bf16(rng.normal(0, 0.4, (rows, hidden)).astype(np.float32))
        with contextlib.ExitStack() as scope:
            def alloc(data):
                ptr = self.gpu.zeros(data, 0xA5) if isinstance(data, int) else self.gpu.upload(data)
                scope.callback(self.gpu.free, ptr)
                return ptr

            pack_bytes = rows * max(hidden, inter) * 9 // 16
            packed = alloc(pack_bytes + 2 * rows * inter + 16)
            act = packed + pack_bytes
            src, dest = alloc(bf16_bits(x).tobytes()), alloc(2 * rows * hidden + 16)
            wu, wd = [alloc(weight_tensor(*parameters[:3])) for parameters in (gate_up, down)]

            def project(name, weights, out, k, n, scale):
                grid = (n // 32, (rows + 15) // 16) if tensor_core else (n // 4, rows)
                args = [C.c_uint64(packed), C.c_uint64(weights), C.c_uint64(out),
                        C.c_uint(rows), C.c_uint(k), C.c_uint(n), C.c_float(scale)]
                self.gpu.launch(name, grid, args, block=128)
                data = self.gpu.download(out, 2 * rows * n + 16)
                self.assertEqual(data[-16:], bytes([0xA5]) * 16)
                return from_bits(np.frombuffer(data[:-16], dtype="<u2").reshape(rows, n))

            def assert_projection(actual, reference):
                if not tensor_core:
                    np.testing.assert_array_equal(actual, reference)
                    return
                # FP32 MMA and blockwise scalar/FP64 sums may round differently at BF16 boundaries.
                error = actual.astype(np.float64) - reference
                self.assertLessEqual(np.linalg.norm(error), 0.005 * np.linalg.norm(reference))
                self.assertLessEqual(np.max(np.abs(error)), 0.008 * np.max(np.abs(reference)))

            packed_x = self.capture_quantized(src, packed, rows, hidden, gate_up[3])
            assert_quantized(packed_x, x, gate_up[3])
            dense_x = expand(*packed_x)
            weight_up = expand(*gate_up[:2])
            alpha = np.float32(gate_up[2]) * np.float32(gate_up[3])

            def swiglu(values):
                gate, up = np.split(bf16(values), 2, axis=1)
                silu = gate / (1.0 + np.exp(-gate.astype(np.float64)))
                return bf16(bf16(silu) * up)

            reference_act = swiglu((dense_x @ weight_up.T) * alpha)
            actual_act = project(MMA_GATE_UP if tensor_core else GATE_UP, wu, act, hidden, inter, gate_up[3])
            assert_projection(actual_act, reference_act)

            # The layer packs its own row count. Expert pairs can revisit a row and arrive out of order.
            source_rows = rows + 3
            mixed = np.concatenate([np.zeros((3, hidden), dtype=np.float32), x])
            shared = alloc(source_rows * hidden * 9 // 16)
            planes = self.capture_quantized(alloc(bf16_bits(mixed).tobytes()), shared, source_rows, hidden, gate_up[3])
            for plane, contiguous in zip(planes, packed_x):
                np.testing.assert_array_equal(plane[3:], contiguous)
            order = np.arange(rows - 1, -1, -1, dtype="<i4")
            if rows > 2:
                order[-1] = order[0]
            pairs = np.column_stack((order + 3, np.full(rows, 0x3F80, dtype="<i4")))
            indexed = alloc(2 * rows * inter + 16)
            name = "euhedral_q4_indexed_mma_gate_up" if tensor_core else "euhedral_q4_indexed_gate_up"
            grid = (inter // 32, (rows + 15) // 16) if tensor_core else (inter // 4, rows)
            self.gpu.launch(name, grid, [
                C.c_uint64(shared), C.c_uint64(wu), C.c_uint64(indexed), C.c_uint(rows), C.c_uint(hidden),
                C.c_uint(inter), C.c_float(gate_up[3]), C.c_uint64(alloc(pairs.tobytes())), C.c_uint(source_rows),
            ], block=128)
            contiguous_bits = np.frombuffer(self.gpu.download(act, 2 * rows * inter), dtype="<u2").reshape(rows, inter)
            self.assertEqual(self.gpu.download(indexed, 2 * rows * inter + 16),
                             contiguous_bits[order].tobytes() + bytes([0xA5]) * 16)
            w4a16 = swiglu((x @ weight_up.T) * gate_up[2])
            dynamic_x = np.concatenate([
                expand(*quantize(row[None, :], global_scale)) * global_scale
                for row in x for global_scale in (float(np.abs(row).max()) / (6.0 * 448.0),)
            ])
            dynamic_act = swiglu((dynamic_x @ weight_up.T) * gate_up[2])
            self.assertTrue(np.any(actual_act != w4a16))
            self.assertTrue(np.any(actual_act != dynamic_act))

            packed_act = self.capture_quantized(act, packed, rows, inter, down[3])
            assert_quantized(packed_act, actual_act, down[3])
            wrong_down_scale = quantize(reference_act, gate_up[3])
            self.assertTrue(any(np.any(actual != wrong) for actual, wrong in zip(packed_act, wrong_down_scale)))
            actual_out = project(MMA_DOWN if tensor_core else DOWN, wd, dest, inter, hidden, down[3])
            reference_out = bf16((expand(*packed_act) @ expand(*down[:2]).T)
                                 * (np.float32(down[2]) * np.float32(down[3])))
            assert_projection(actual_out, reference_out)
            return actual_act[0], actual_out[0]

    def test_rows_keep_the_same_quantized_expert_result_when_batched(self):
        expert = synthetic_expert()
        for single, grouped in zip(self.expert(expert, 1), self.expert(expert, 9)):
            np.testing.assert_array_equal(single, grouped)

    def test_exported_expert_matches_its_calibrated_operands(self):
        path = os.environ.get("EUHEDRAL_TEST_QWEN4_EXPERT_SHARD")
        if path is None:
            self.skipTest("optional source expert shard not configured")
        expert = source_expert(path)
        for single, grouped in zip(self.expert(expert, 1), self.expert(expert, 9)):
            np.testing.assert_array_equal(single, grouped)


    def test_tensor_core_expert_preserves_calibration_across_row_tails(self):
        from test_nvfp4_native import device_architecture

        architecture = device_architecture()
        if architecture is None:
            self.skipTest("block-scaled FP4 MMA requires an sm_12x device")
        base_gpu = self.gpu
        mma_gpu = Gpu(b'#include "qwen4/calibrated_experts.cuh"\n#include "qwen4/calibrated_mma.cuh"\n',
                      architecture=architecture)
        try:
            self.gpu = mma_gpu
            for rows in (1, 7, 8, 15, 16, 17, 33, 50, 157, 345):
                with self.subTest(rows=rows):
                    self.expert(synthetic_expert(), rows, tensor_core=True)
            shard = os.environ.get("EUHEDRAL_TEST_QWEN4_EXPERT_SHARD")
            if shard is not None:
                self.expert(source_expert(shard), 17, tensor_core=True)
        finally:
            mma_gpu.close()
            self.gpu = base_gpu
