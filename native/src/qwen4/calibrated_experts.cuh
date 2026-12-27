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

// Expand four E2M1 codes to signed bytes at twice their values.
static __device__ __forceinline__ unsigned int signed_e2m1_bytes(unsigned int codes) {
    // A sign selector makes PRMT repeat the selected byte's sign bit. The table is nonnegative,
    // so negative codes select zero and positive codes select twice the magnitude.
    unsigned int positive;
    asm("prmt.b32 %0, 0x06040200, 0x18100c08, %1;" : "=r"(positive) : "r"(codes));
    const unsigned int magnitude = __byte_perm(0x03020100u, 0x0c080604u, codes & 0x7777u);
    // Bias each byte before subtraction so borrows cannot cross lanes.
    return ((positive | 0x80808080u) - magnitude) ^ 0x80808080u;
}

static __device__ __forceinline__ int accumulate_e2m1_four(unsigned int input, unsigned int weights, int sum) {
    int result;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(result)
            : "r"(signed_e2m1_bytes(input)), "r"(signed_e2m1_bytes(weights)), "r"(sum));
    return result;
}

static __device__ __forceinline__ float e2m1_block_dot(uint2 input, uint2 weights) {
    int sum = accumulate_e2m1_four(input.x, weights.x, 0);
    sum = accumulate_e2m1_four(input.x >> 16, weights.x >> 16, sum);
    sum = accumulate_e2m1_four(input.y, weights.y, sum);
    sum = accumulate_e2m1_four(input.y >> 16, weights.y >> 16, sum);
    // The scalar products are exact multiples of one quarter. Even sixteen maximal products sum to only 2,304
    // in the integer unit, so converting and scaling recovers the original FP32 block sum exactly.
    return static_cast<float>(sum) * 0.25f;
}

// A warp owns one row and output column. It expands only the codes it consumes
// and applies each pair of block scales before the fixed FP32 reduction.
template <bool kIntegerDot>
static __device__ __forceinline__ float packed_dot(const unsigned char* activation_codes,
        const unsigned char* activation_scales, const nvfp4::Layout& weights, unsigned int column) {
    const unsigned char* codes = weights.codes + (unsigned long long)column * weights.row_bytes;
    const unsigned char* scales = weights.scales + (unsigned long long)column * weights.row_scales;
    float sum = 0.0f;
    for (unsigned int block = threadIdx.x & 31u; block < weights.row_scales; block += 32u) {
        const float scale = nvfp4::e4m3_to_float(activation_scales[block]) * nvfp4::e4m3_to_float(scales[block]);
        float dot = 0.0f;
        if (kIntegerDot) {
            // The resident indirect layouts align the two eight-byte code blocks.
            dot = e2m1_block_dot(reinterpret_cast<const uint2*>(activation_codes)[block],
                    reinterpret_cast<const uint2*>(codes)[block]);
        } else {
#pragma unroll
            for (unsigned int pair = 0; pair < 8u; ++pair) {
                const unsigned int a = activation_codes[block * 8u + pair], b = codes[block * 8u + pair];
                dot += nvfp4::e2m1_value(a & 15u) * nvfp4::e2m1_value(b & 15u);
                dot += nvfp4::e2m1_value(a >> 4) * nvfp4::e2m1_value(b >> 4);
            }
        }
        sum = fmaf(dot, scale, sum);
    }
    return warp_sum(sum);
}

template <bool kGateUp, bool kIntegerDot = false>
static __device__ __forceinline__ void calibrated_projection(const unsigned char* packed,
        const unsigned char* weights, unsigned short* output, unsigned int rows, unsigned int k,
        unsigned int n, float input_scale, unsigned int row, unsigned int output_row) {
    const unsigned int column = blockIdx.x * (kCalibratedThreads / 32u) + (threadIdx.x >> 5);
    const nvfp4::Layout w(weights, k, kGateUp ? 2u * n : n);
    const unsigned char* codes = packed + (unsigned long long)row * (k / 2u);
    const unsigned char* scales = packed + calibrated_scale_offset(rows, k) + (unsigned long long)row * (k / 16u);
    const float alpha = input_scale * w.global;
    float value = packed_dot<kIntegerDot>(codes, scales, w, column) * alpha;
    if (kGateUp) {
        const float up = packed_dot<kIntegerDot>(codes, scales, w, column + n) * alpha;
        value = round_bf(silu(round_bf(value))) * round_bf(up);
    }
    if ((threadIdx.x & 31u) == 0u) output[(unsigned long long)output_row * n + column] = bfr(value);
}

template <bool kGateUp, bool kIntegerDot = false>
static __device__ __forceinline__ void calibrated_projection(const unsigned char* packed,
        const unsigned char* weights, unsigned short* output, unsigned int rows, unsigned int k,
        unsigned int n, float input_scale, unsigned int row) {
    calibrated_projection<kGateUp, kIntegerDot>(packed, weights, output, rows, k, n, input_scale, row, row);
}

// Quantizes one finite BF16 row with its shared checkpoint scale.
static __device__ __forceinline__ void calibrated_quantize(
        const unsigned short* x, unsigned char* codes, unsigned char* scales, unsigned int k, float input_scale) {
    const unsigned int blocks = k / nvfp4::kBlock;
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

}  // namespace q4

extern "C" __global__ __launch_bounds__(q4::kCalibratedThreads) void euhedral_q4_calibrated_quantize(
        const unsigned short* input, unsigned char* packed, unsigned int rows, unsigned int k, float input_scale) {
    const unsigned int row = blockIdx.x;
    q4::calibrated_quantize(input + (unsigned long long)row * k,
            packed + (unsigned long long)row * (k / 2u),
            packed + q4::calibrated_scale_offset(rows, k) + (unsigned long long)row * (k / 16u), k, input_scale);
}

extern "C" __global__ __launch_bounds__(q4::kCalibratedThreads) void euhedral_q4_calibrated_gate_up_swiglu(
        const unsigned char* packed, const unsigned char* weights, unsigned short* act,
        unsigned int rows, unsigned int hidden, unsigned int inter, float input_scale) {
    q4::calibrated_projection<true>(packed, weights, act, rows, hidden, inter, input_scale, blockIdx.y);
}

extern "C" __global__ __launch_bounds__(q4::kCalibratedThreads) void euhedral_q4_calibrated_down(
        const unsigned char* packed, const unsigned char* weights, unsigned short* output,
        unsigned int rows, unsigned int inter, unsigned int hidden, float input_scale) {
    q4::calibrated_projection<false>(packed, weights, output, rows, inter, hidden, input_scale, blockIdx.y);
}

// One independent calibrated row per expert. Scratch starts at the run's first pair.
extern "C" __global__ __launch_bounds__(q4::kCalibratedThreads) void euhedral_q4_grouped_calibrated_quantize(
        const unsigned short* input, unsigned char* packed, unsigned int input_stride,
        unsigned int scratch_stride, unsigned int k, float input_scale) {
    const unsigned int expert = blockIdx.x;
    unsigned char* codes = packed + (unsigned long long)expert * scratch_stride;
    q4::calibrated_quantize(input + (unsigned long long)expert * input_stride, codes, codes + k / 2u,
            k, input_scale);
}

// The launch carries the leased record addresses by value and reads no mutable descriptor slots.
#define EUHEDRAL_Q4_GROUPED_CALIBRATED(name, gate_up) \
extern "C" __global__ __launch_bounds__(q4::kCalibratedThreads) void name( \
        const unsigned char* packed, unsigned short* output, unsigned int scratch_stride, \
        unsigned int output_stride, unsigned int k, unsigned int n, float input_scale, \
        const unsigned char* w0, const unsigned char* w1, const unsigned char* w2, const unsigned char* w3, \
        const unsigned char* w4, const unsigned char* w5, const unsigned char* w6, const unsigned char* w7) { \
    const unsigned int expert = blockIdx.y; \
    const unsigned char* weights[] = {w0, w1, w2, w3, w4, w5, w6, w7}; \
    q4::calibrated_projection<gate_up>(packed + (unsigned long long)expert * scratch_stride, weights[expert], \
            output + (unsigned long long)expert * output_stride, 1, k, n, input_scale, 0); \
}

EUHEDRAL_Q4_GROUPED_CALIBRATED(euhedral_q4_grouped_calibrated_gate_up, true)
EUHEDRAL_Q4_GROUPED_CALIBRATED(euhedral_q4_grouped_calibrated_down, false)
#undef EUHEDRAL_Q4_GROUPED_CALIBRATED

extern "C" __global__ __launch_bounds__(q4::kCalibratedThreads) void euhedral_q4_indexed_gate_up(
        const unsigned char* packed, const unsigned char* weights, unsigned short* act,
        unsigned int rows, unsigned int hidden, unsigned int inter, float input_scale,
        const q4::ExpertPair* pairs, unsigned int source_rows) {
    const unsigned int row = blockIdx.y;
    if (row >= rows) return;
    const unsigned int source = (unsigned int)pairs[row].token;
    if (source >= source_rows) return;
    q4::calibrated_projection<true>(packed, weights, act, source_rows, hidden, inter, input_scale, source, row);
}
