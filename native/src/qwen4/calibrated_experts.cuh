#pragma once
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include "nvfp4/nvfp4.cuh"
#include "qwen4/common.cuh"

namespace q4 {

static constexpr unsigned int kCalibratedThreads = 128;

// The calibrated CUDA recipe uses an approximate reciprocal to encode each block.
static __device__ __forceinline__ float calibrated_reciprocal(float value) {
    float reciprocal;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(reciprocal) : "f"(value));
    return reciprocal;
}

// The activation buffer is [rows][k/2] packed E2M1 bytes followed by [rows][k/16] E4M3 scales.
static __device__ __forceinline__ unsigned long long calibrated_scale_offset(unsigned int rows, unsigned int k) {
    return (unsigned long long)rows * (k / 2u);
}

// A warp owns one row and output column. It expands only the codes it consumes
// and applies each pair of block scales before the fixed FP32 reduction.
static __device__ __forceinline__ float packed_dot(const unsigned char* activation_codes,
        const unsigned char* activation_scales, const nvfp4::Layout& weights, unsigned int column) {
    const unsigned char* codes = weights.codes + (unsigned long long)column * weights.row_bytes;
    const unsigned char* scales = weights.scales + (unsigned long long)column * weights.row_scales;
    float sum = 0.0f;
    for (unsigned int block = threadIdx.x & 31u; block < weights.row_scales; block += 32u) {
        const float scale = nvfp4::e4m3_to_float(activation_scales[block]) * nvfp4::e4m3_to_float(scales[block]);
        float dot = 0.0f;
#pragma unroll
        for (unsigned int pair = 0; pair < 8u; ++pair) {
            const unsigned int a = activation_codes[block * 8u + pair], b = codes[block * 8u + pair];
            dot += nvfp4::e2m1_value(a & 15u) * nvfp4::e2m1_value(b & 15u);
            dot += nvfp4::e2m1_value(a >> 4) * nvfp4::e2m1_value(b >> 4);
        }
        sum = fmaf(dot, scale, sum);
    }
    return warp_sum(sum);
}

template <bool kGateUp>
static __device__ __forceinline__ void calibrated_projection(const unsigned char* packed,
        const unsigned char* weights, unsigned short* output, unsigned int rows, unsigned int k,
        unsigned int n, float input_scale) {
    const unsigned int row = blockIdx.y;
    const unsigned int column = blockIdx.x * (kCalibratedThreads / 32u) + (threadIdx.x >> 5);
    const nvfp4::Layout w(weights, k, kGateUp ? 2u * n : n);
    const unsigned char* codes = packed + (unsigned long long)row * (k / 2u);
    const unsigned char* scales = packed + calibrated_scale_offset(rows, k) + (unsigned long long)row * (k / 16u);
    const float alpha = input_scale * w.global;
    float value = packed_dot(codes, scales, w, column) * alpha;
    if (kGateUp) {
        const float up = packed_dot(codes, scales, w, column + n) * alpha;
        value = round_bf(silu(round_bf(value))) * round_bf(up);
    }
    if ((threadIdx.x & 31u) == 0u) output[(unsigned long long)row * n + column] = bfr(value);
}

}  // namespace q4

// Input is finite BF16 with K divisible by 128. The checkpoint global is shared by every row;
// each group of 16 values has a saturated, round-to-nearest-even E4M3 scale.
extern "C" __global__ __launch_bounds__(q4::kCalibratedThreads) void euhedral_q4_calibrated_quantize(
        const unsigned short* input, unsigned char* packed, unsigned int rows, unsigned int k, float input_scale) {
    const unsigned int row = blockIdx.x;
    const unsigned int blocks = k / nvfp4::kBlock;
    const unsigned short* x = input + (unsigned long long)row * k;
    unsigned char* codes = packed + (unsigned long long)row * (k / 2u);
    unsigned char* scales = packed + q4::calibrated_scale_offset(rows, k) + (unsigned long long)row * blocks;
    const float inverse_global = __frcp_rn(input_scale);
    const float decoded_global = q4::calibrated_reciprocal(inverse_global);
    const float inverse_fp4_max = q4::calibrated_reciprocal(6.0f);
    for (unsigned int block = threadIdx.x; block < blocks; block += q4::kCalibratedThreads) {
        const unsigned short* values = x + block * nvfp4::kBlock;
        float amax = 0.0f;
#pragma unroll
        for (unsigned int i = 0; i < nvfp4::kBlock; ++i) amax = fmaxf(amax, fabsf(q4::bf(values[i])));
        const unsigned char bits = __nv_cvt_float_to_fp8(
                (amax * inverse_fp4_max) * inverse_global, __NV_SATFINITE, __NV_E4M3);
        const float scale = nvfp4::e4m3_to_float(bits);
        const float inverse = scale > 0.0f ? q4::calibrated_reciprocal(scale * decoded_global) : 0.0f;
        unsigned char* pairs = codes + block * 8u;
#pragma unroll
        for (unsigned int i = 0; i < 8u; ++i) {
            pairs[i] = __nv_cvt_float2_to_fp4x2(
                    make_float2(q4::bf(values[2u * i]) * inverse, q4::bf(values[2u * i + 1u]) * inverse),
                    __NV_E2M1, cudaRoundNearest);
        }
        scales[block] = bits;
    }
}

extern "C" __global__ __launch_bounds__(q4::kCalibratedThreads) void euhedral_q4_calibrated_gate_up_swiglu(
        const unsigned char* packed, const unsigned char* weights, unsigned short* act,
        unsigned int rows, unsigned int hidden, unsigned int inter, float input_scale) {
    q4::calibrated_projection<true>(packed, weights, act, rows, hidden, inter, input_scale);
}

extern "C" __global__ __launch_bounds__(q4::kCalibratedThreads) void euhedral_q4_calibrated_down(
        const unsigned char* packed, const unsigned char* weights, unsigned short* output,
        unsigned int rows, unsigned int inter, unsigned int hidden, float input_scale) {
    q4::calibrated_projection<false>(packed, weights, output, rows, inter, hidden, input_scale);
}
