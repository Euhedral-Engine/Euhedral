#pragma once
// Group-16 8-bit key/value cache codec for D256 attention heads (the FP8 cache format: E4M3 codes, one power-of-two
// scale per 16 values).
//
// Storage contract: device page tables address 256-token pages. Within each page, token-major KV heads contain
// 272-byte rows (a multiple of 16): 256 E4M3 code bytes, element d at byte d, followed by 16 scale bytes, byte g the
// scale of elements 16 g .. 16 g + 15. A scale byte s is the biased exponent of a power of two, 2^(s - 127), with s
// in [113, 134] (2^-14 .. 2^7). Every represented value is exactly e4m3(code) * 2^(s - 127), applied to the H256 rotation of the head row
// (nvfp4kv::hadamard256), so q.k is taken against queries rotated by the same transform and outputs are rotated back.
//
// Encoding: the values saturate to +-57344 (a NaN to -57344), the scale is the smallest power of two in range with
// max |value| <= 448 * scale, and each value divided by the scale (exact) rounds to nearest even to E4M3 and saturates
// at 448. The codes never hold NaN. A scale never exceeds 2^7 and every code is at most 57344 / scale, so every
// represented value is at most 57344 and the FP16 products of the tensor-core kernels stay finite and exact (an E4M3
// code times a power of two from 2^-14 is an FP16 number).
//
// A row's codes and scales are a function of that row's 256 values alone.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include "nvfp4_kv.cuh"

namespace fp8kv {

constexpr unsigned kRowBytes = 272;
constexpr unsigned kCodeBytes = 256;
constexpr unsigned kGroup = 16;
constexpr unsigned kGroups = 16;
constexpr int kMinExponent = -14;
constexpr unsigned kBias = 127;
constexpr float kSaturation = 57344.0f;
constexpr unsigned kUnitScale = kBias;  // the scale byte of 1.0

__device__ __forceinline__ const unsigned char* cache_row(
        const unsigned char* const* pages, unsigned int token, unsigned int head, unsigned int heads) {
    return pages[token / 256] + ((token % 256) * heads + head) * kRowBytes;
}

// The power of two a scale byte holds, as FP32.
__device__ __forceinline__ float scale_float(unsigned scale) { return __uint_as_float(scale << 23); }

// The power of two a scale byte holds, as two FP16 copies; the byte must be in [113, 134].
__device__ __forceinline__ unsigned scale_half2(unsigned scale) {
    const unsigned half = ((scale - 112u) & 0x1Fu) << 10;
    return half | (half << 16);
}

// Two E4M3 codes (the low 16 bits, low byte first) as an FP16 pair: exact.
__device__ __forceinline__ unsigned e4m3x2_to_half2(unsigned codes) {
    unsigned pair;
    asm("{ .reg .b16 b; cvt.u16.u32 b, %1; cvt.rn.f16x2.e4m3x2 %0, b; }" : "=r"(pair) : "r"(codes));
    return pair;
}

__device__ __forceinline__ float2 e4m3x2_to_float2(unsigned codes) {
    const unsigned pair = e4m3x2_to_half2(codes);
    return __half22float2(*reinterpret_cast<const __half2*>(&pair));
}

__device__ __forceinline__ unsigned half2_multiply(unsigned a, unsigned b) {
    const __half2 product = __hmul2(*reinterpret_cast<const __half2*>(&a), *reinterpret_cast<const __half2*>(&b));
    return *reinterpret_cast<const unsigned*>(&product);
}

// Four codes (one word) as two FP16 pairs times `scale` (scale_half2): exact.
__device__ __forceinline__ uint2 dequantize4_f16(unsigned codes, unsigned scale) {
    return make_uint2(half2_multiply(e4m3x2_to_half2(codes), scale), half2_multiply(e4m3x2_to_half2(codes >> 16), scale));
}

// Sixteen codes (one group) as eight FP16 pairs times `scale` (scale_half2), as two 16-byte stores.
__device__ __forceinline__ void dequantize16_f16(uint4 codes, unsigned scale, uint4& low, uint4& high) {
    const uint2 a = dequantize4_f16(codes.x, scale), b = dequantize4_f16(codes.y, scale);
    const uint2 c = dequantize4_f16(codes.z, scale), d = dequantize4_f16(codes.w, scale);
    low = make_uint4(a.x, a.y, b.x, b.y);
    high = make_uint4(c.x, c.y, d.x, d.y);
}

__device__ __forceinline__ float element(const unsigned char* row, unsigned int d) {
    __nv_fp8_e4m3 code;
    code.__x = row[d];
    return static_cast<float>(code) * scale_float(row[kCodeBytes + d / kGroup]);
}

// The scale byte of a group whose largest magnitude is `maximum` (finite, at most kSaturation).
__device__ __forceinline__ unsigned scale_byte(float maximum) {
    const unsigned bits = __float_as_uint(maximum);
    const int exponent = static_cast<int>(bits >> 23) - 127;
    // 448 = 1.75 * 2^8: a mantissa above 1.75 needs the next power of two.
    const int wanted = exponent - 8 + ((bits & 0x7fffffu) > 0x600000u ? 1 : 0);
    return static_cast<unsigned>(min(7, max(kMinExponent, wanted)) + static_cast<int>(kBias));
}

__device__ __forceinline__ float saturate(float value) { return fminf(fmaxf(value, -kSaturation), kSaturation); }

// Eight values (already saturated) divided by 2^(scale - 127) as eight E4M3 codes in two words.
__device__ __forceinline__ uint2 encode8(const float (&values)[8], unsigned scale) {
    const float inverse = __uint_as_float((2u * kBias - scale) << 23);
    unsigned words[4];
#pragma unroll
    for (int i = 0; i < 4; i++) {
        const float2 pair = make_float2(values[2 * i] * inverse, values[2 * i + 1] * inverse);
        words[i] = __nv_cvt_float2_to_fp8x2(pair, __NV_SATFINITE, __NV_E4M3);
    }
    return make_uint2(words[0] | (words[1] << 16), words[2] | (words[3] << 16));
}

// Writes the row a warp owns, rotated: `source` is the 256 BF16 values of the head row as computed; lane l holds the
// values l + 32 r of the rotated row (nvfp4kv::hadamard256, FP32), so a scale group of 16 lies within the 16 lanes of
// a half-warp at one r. The rotated values saturate, each group takes its scale from its largest magnitude, and the
// codes are written at their dimensions.
__device__ __forceinline__ void quantize_row(const __nv_bfloat16* source, unsigned char* row, unsigned int lane) {
    float values[8];
#pragma unroll
    for (int r = 0; r < 8; r++) values[r] = __bfloat162float(source[lane + 32 * r]);
    nvfp4kv::hadamard256(values, lane);
#pragma unroll
    for (int r = 0; r < 8; r++) {
        const float value = saturate(values[r]);
        float maximum = fabsf(value);
#pragma unroll
        for (int stride = 1; stride <= 8; stride <<= 1) maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffu, maximum, stride));
        const unsigned scale = scale_byte(maximum);
        const float inverse = __uint_as_float((2u * kBias - scale) << 23);
        row[lane + 32 * r] = static_cast<unsigned char>(__nv_cvt_float_to_fp8(value * inverse, __NV_SATFINITE, __NV_E4M3));
        if ((lane & 15u) == 0) row[kCodeBytes + 2 * r + lane / 16] = static_cast<unsigned char>(scale);
    }
}

// Writes 32 cached tokens of one KV head as FP16 rows of 256 values `stride` halves apart; tokens from `last` are
// zero. Each pass of the block writes 16 values (two 16-byte stores) per thread.
__device__ __forceinline__ void stage_tokens32(__half* kv, unsigned stride, const unsigned char* const* pages,
        unsigned base, unsigned last, unsigned head, unsigned heads) {
    for (unsigned g = threadIdx.x; g < 32u * kGroups; g += blockDim.x) {
        const unsigned token = base + g / kGroups, group = g % kGroups;
        uint4 low = make_uint4(0, 0, 0, 0), high = low;
        if (token < last) {
            const unsigned char* row = cache_row(pages, token, head, heads);
            dequantize16_f16(reinterpret_cast<const uint4*>(row)[group], scale_half2(row[kCodeBytes + group]), low, high);
        }
        uint4* dst = reinterpret_cast<uint4*>(kv + (g / kGroups) * stride + group * 16);
        dst[0] = low;
        dst[1] = high;
    }
}

}  // namespace fp8kv
