"""GDN causal convolution row blocks against the frozen one-thread-per-channel kernel."""
import ctypes as C
import pathlib
import random
import struct
import unittest

from gpu_harness import Gpu, NVRTC, SKIP_REASON

HERE = pathlib.Path(__file__).resolve().parent


def bf16(value):
    bits = struct.unpack('<I', struct.pack('<f', value))[0]
    return ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16) & 0xFFFF


@unittest.skipIf(NVRTC is None, str(SKIP_REASON))
class GdnConvolutionTest(unittest.TestCase):
    def test_row_blocks_match_the_sequential_kernel_with_carried_state(self):
        source = b'#include "gdn/kernels.cu"\n' + (HERE / 'fixtures/gdn_convolution_reference.cu').read_bytes()
        gpu = Gpu(source)
        try:
            rng = random.Random(1291)
            qk_width, value_width = 96, 64
            width = qk_width + value_width
            for kernel_size in (2, 4, 32):
                history = kernel_size - 1
                weights = gpu.upload(struct.pack(f'<{kernel_size * width}H',
                                                 *[bf16(rng.uniform(-1, 1)) for _ in range(kernel_size * width)]))
                initial = struct.pack(f'<{width * history}H', *[bf16(rng.uniform(-2, 2)) for _ in range(width * history)])
                states = [gpu.upload(initial), gpu.upload(initial)]
                try:
                    # Chained calls carry state: a single row, partial and whole blocks, many blocks.
                    for rows in (1, 2, 31, 32, 33, 64, 100, 512):
                        qk = gpu.upload(struct.pack(f'<{rows * qk_width}H', *[bf16(rng.uniform(-3, 3)) for _ in range(rows * qk_width)]))
                        vz = gpu.upload(struct.pack(f'<{rows * value_width * 2}H',
                                                    *[bf16(rng.uniform(-3, 3)) for _ in range(rows * value_width * 2)]))
                        outputs = []
                        try:
                            for name, grid, state in (('reference_gdn_convolution_bf16', ((width + 127) // 128, 1), states[0]),
                                                      ('euhedral_gdn_convolution_bf16', ((width + 127) // 128, (rows + 31) // 32), states[1])):
                                y = gpu.zeros(rows * width * 2, fill=0xA5)
                                try:
                                    gpu.launch(name, grid, [C.c_uint64(qk), C.c_uint64(vz), C.c_uint64(weights), C.c_uint64(state),
                                                            C.c_uint64(y), C.c_uint(rows), C.c_uint(qk_width), C.c_uint(value_width),
                                                            C.c_uint(width), C.c_uint(kernel_size)]
                                                   + ([] if name.startswith('reference') else [C.c_uint64(0)] * 3))
                                    outputs.append(gpu.download(y, rows * width * 2))
                                finally:
                                    gpu.free(y)
                            self.assertEqual(outputs[0], outputs[1], (kernel_size, rows, 'output'))
                            self.assertEqual(gpu.download(states[0], width * history * 2),
                                             gpu.download(states[1], width * history * 2), (kernel_size, rows, 'state'))
                        finally:
                            gpu.free(qk)
                            gpu.free(vz)
                finally:
                    for pointer in states + [weights]:
                        gpu.free(pointer)
        finally:
            gpu.close()

    def test_recording_checkpoints_the_state_and_inputs_that_replay_the_accepted_rows(self):
        source = b'#include "gdn/kernels.cu"\n'
        gpu = Gpu(source)
        try:
            rng = random.Random(77)
            qk_width, value_width, kernel_size, verified = 96, 64, 4, 7
            width, history = qk_width + value_width, kernel_size - 1
            weights = gpu.upload(struct.pack(f'<{kernel_size * width}H', *[bf16(rng.uniform(-1, 1)) for _ in range(kernel_size * width)]))
            initial = struct.pack(f'<{width * history}H', *[bf16(rng.uniform(-2, 2)) for _ in range(width * history)])
            qk_bytes = struct.pack(f'<{verified * qk_width}H', *[bf16(rng.uniform(-3, 3)) for _ in range(verified * qk_width)])
            vz_bytes = struct.pack(f'<{verified * value_width * 2}H',
                                   *[bf16(rng.uniform(-3, 3)) for _ in range(verified * value_width * 2)])

            def run(state, rows, qk, vz, record=(0, 0, 0)):
                qk_device, vz_device = gpu.upload(qk[:rows * qk_width * 2]), gpu.upload(vz[:rows * value_width * 4])
                output = gpu.zeros(rows * width * 2, fill=0xA5)
                try:
                    gpu.launch('euhedral_gdn_convolution_bf16', ((width + 127) // 128, (rows + 31) // 32),
                               [C.c_uint64(qk_device), C.c_uint64(vz_device), C.c_uint64(weights), C.c_uint64(state),
                                C.c_uint64(output), C.c_uint(rows), C.c_uint(qk_width), C.c_uint(value_width),
                                C.c_uint(width), C.c_uint(kernel_size)] + [C.c_uint64(pointer) for pointer in record])
                    return gpu.download(output, rows * width * 2)
                finally:
                    for pointer in (qk_device, vz_device, output):
                        gpu.free(pointer)

            state = gpu.upload(initial)
            checkpoint = gpu.zeros(width * history * 2, fill=0xA5)
            qk_rows = gpu.zeros(verified * qk_width * 2, fill=0xA5)
            vz_rows = gpu.zeros(verified * value_width * 4, fill=0xA5)
            try:
                recorded_output = run(state, verified, qk_bytes, vz_bytes, (checkpoint, qk_rows, vz_rows))
                self.assertEqual(gpu.download(checkpoint, width * history * 2), initial)
                self.assertEqual(gpu.download(qk_rows, verified * qk_width * 2), qk_bytes)
                recorded_vz = gpu.download(vz_rows, verified * value_width * 4)
                for row in range(verified):
                    start = row * value_width * 4
                    self.assertEqual(recorded_vz[start:start + value_width * 2], vz_bytes[start:start + value_width * 2], row)
                plain = gpu.upload(initial)
                try:
                    self.assertEqual(run(plain, verified, qk_bytes, vz_bytes), recorded_output)
                    self.assertEqual(gpu.download(plain, width * history * 2), gpu.download(state, width * history * 2))
                finally:
                    gpu.free(plain)
                # Rolling back to the accepted row: restore the checkpoint, run the accepted rows again from the
                # record. The state is exactly that of running only those rows from the initial state.
                previous = None
                for accepted in range(1, verified + 1):
                    restored = gpu.upload(gpu.download(checkpoint, width * history * 2))
                    direct = gpu.upload(initial)
                    try:
                        run(restored, accepted, gpu.download(qk_rows, verified * qk_width * 2), recorded_vz)
                        run(direct, accepted, qk_bytes, vz_bytes)
                        replayed = gpu.download(restored, width * history * 2)
                        self.assertEqual(replayed, gpu.download(direct, width * history * 2), accepted)
                        # A replay of the wrong row count leaves a different state.
                        self.assertNotEqual(replayed, previous)
                        previous = replayed
                    finally:
                        gpu.free(restored)
                        gpu.free(direct)
            finally:
                for pointer in (state, checkpoint, qk_rows, vz_rows, weights):
                    gpu.free(pointer)
        finally:
            gpu.close()


if __name__ == '__main__':
    unittest.main()
