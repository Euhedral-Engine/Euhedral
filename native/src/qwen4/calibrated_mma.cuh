#pragma once

#include "nvfp4/nvfp4.cuh"
#include "nvfp4_native/native.cuh"
#include "qwen4/common.cuh"

namespace q4 {

static constexpr unsigned int kCalibratedMmaThreads = 128;
static constexpr unsigned int kCalibratedMmaRows = 16;
static constexpr unsigned int kCalibratedMmaColumns = 32;

static __device__ __forceinline__ unsigned int calibrated_word(
        const unsigned char* base, unsigned int row, unsigned int stride, unsigned int at) {
    return *reinterpret_cast<const unsigned int*>(base + (unsigned long long)row * stride + at);
}

// Four independent warps cover an output tile. Each reads one row-major K64 fragment in register layout.
template <bool kGateUp>
static __device__ __forceinline__ void calibrated_mma(const unsigned char* packed,
        const unsigned char* weights, unsigned short* output, unsigned int rows, unsigned int k,
        unsigned int n, float input_scale) {
    const unsigned int lane = threadIdx.x & 31u;
    const unsigned int group = lane >> 2, pair = lane & 3u;
    const unsigned int row = blockIdx.y * kCalibratedMmaRows + group;
    const unsigned int row_hi = row + 8u;
    const unsigned int column = blockIdx.x * kCalibratedMmaColumns + (threadIdx.x >> 5) * 8u;
    const unsigned int weight_row = column + group;
    const nvfp4::Layout w(weights, k, kGateUp ? 2u * n : n);
    const unsigned int row_bytes = k / 2u, row_scales = k / 16u;
    const unsigned char* scales = packed + (unsigned long long)rows * row_bytes;
    const unsigned int scale_row = row + 8u * (pair & 1u);
    float gate[4] = {}, up[4] = {};
    for (unsigned int step = 0; step < k / 64u; ++step) {
        const unsigned int code = step * 32u + 4u * pair;
        const unsigned int scale = step * 4u;
        const unsigned int a[4] = {
            row < rows ? calibrated_word(packed, row, row_bytes, code) : 0u,
            row_hi < rows ? calibrated_word(packed, row_hi, row_bytes, code) : 0u,
            row < rows ? calibrated_word(packed, row, row_bytes, code + 16u) : 0u,
            row_hi < rows ? calibrated_word(packed, row_hi, row_bytes, code + 16u) : 0u,
        };
        const unsigned int sa = scale_row < rows ? calibrated_word(scales, scale_row, row_scales, scale) : 0u;
        const unsigned int b0 = calibrated_word(w.codes, weight_row, row_bytes, code);
        const unsigned int b1 = calibrated_word(w.codes, weight_row, row_bytes, code + 16u);
        const unsigned int sb = calibrated_word(w.scales, weight_row, row_scales, scale);
        nvfp4n::mma<0, 0>(gate, a, b0, b1, sa, sb);
        if (kGateUp) {
            const unsigned int up_row = weight_row + n;
            const unsigned int u0 = calibrated_word(w.codes, up_row, row_bytes, code);
            const unsigned int u1 = calibrated_word(w.codes, up_row, row_bytes, code + 16u);
            const unsigned int su = calibrated_word(w.scales, up_row, row_scales, scale);
            nvfp4n::mma<0, 0>(up, a, u0, u1, sa, su);
        }
    }
    const float alpha = input_scale * w.global;
#pragma unroll
    for (unsigned int half = 0; half < 2; ++half) {
        const unsigned int out_row = row + 8u * half;
        if (out_row >= rows) continue;
#pragma unroll
        for (unsigned int i = 0; i < 2; ++i) {
            const unsigned int index = 2u * half + i;
            float value = gate[index] * alpha;
            if (kGateUp) value = round_bf(silu(round_bf(value))) * round_bf(up[index] * alpha);
            output[(unsigned long long)out_row * n + column + 2u * pair + i] = bfr(value);
        }
    }
}
}  // namespace q4

extern "C" __global__ __launch_bounds__(q4::kCalibratedMmaThreads) void euhedral_q4_calibrated_mma_gate_up(
        const unsigned char* packed, const unsigned char* weights, unsigned short* act,
        unsigned int rows, unsigned int hidden, unsigned int inter, float input_scale) {
    q4::calibrated_mma<true>(packed, weights, act, rows, hidden, inter, input_scale);
}

extern "C" __global__ __launch_bounds__(q4::kCalibratedMmaThreads) void euhedral_q4_calibrated_mma_down(
        const unsigned char* packed, const unsigned char* weights, unsigned short* output,
        unsigned int rows, unsigned int inter, unsigned int hidden, float input_scale) {
    q4::calibrated_mma<false>(packed, weights, output, rows, inter, hidden, input_scale);
}
