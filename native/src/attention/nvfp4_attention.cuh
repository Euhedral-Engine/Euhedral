#pragma once
#include "nvfp4_kv.cuh"
#include "bf16_kv.cuh"
#include "fp8_kv.cuh"
#include <mma.h>
#include "common/pdl.cuh"

namespace nvfp4kv {

__device__ __forceinline__ const unsigned char* cache_row(
        const unsigned char* const* pages, unsigned int token, unsigned int head, unsigned int heads) {
    return pages[token / 256] + ((token % 256) * heads + head) * 144;
}

__device__ __forceinline__ float element(const unsigned char* row, unsigned int d) {
    const unsigned int code = (row[d / 2] >> (4 * (d & 1))) & 15;
    return decode_code(code) * e4m3_decode(row[128 + d / 16]);
}

// All lanes receive the sum. No CTA barrier in the per-key decode loop.
__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
    for (int mask = 16; mask; mask >>= 1) x += __shfl_xor_sync(0xffffffffu, x, mask);
    return x;
}

} // namespace nvfp4kv

// The cache formats attention reads, as the policies of the attention kernel templates. Each kernel body is shared;
// a policy supplies the row address, the element values and the transform the rows were stored under.
struct Nvfp4Kv {
    static constexpr unsigned kRowBytes = 144;
    static __device__ __forceinline__ const unsigned char* cache_row(
            const unsigned char* const* pages, unsigned int token, unsigned int head, unsigned int heads) {
        return nvfp4kv::cache_row(pages, token, head, heads);
    }
    static __device__ __forceinline__ float element(const unsigned char* row, unsigned int d) {
        return nvfp4kv::element(row, d);
    }
    // Rows hold the H256 rotation of keys and values: queries are rotated into it, outputs back out of it.
    static __device__ __forceinline__ void rotate(float (&values)[8], unsigned int lane) {
        nvfp4kv::hadamard256(values, lane);
    }
    // This lane's part of q.k over the contiguous dimensions 8 lane .. 8 lane + 7: one code word and one scale.
    static __device__ __forceinline__ float key_dot(const unsigned char* key, const float (&q)[8], unsigned int lane) {
        const unsigned int codes = reinterpret_cast<const unsigned int*>(key)[lane];
        const float scale = nvfp4kv::e4m3_decode(key[128 + lane / 2]);
        float dot = 0;
#pragma unroll
        for (int j = 0; j < 8; j++) dot = fmaf(q[j], nvfp4kv::decode_code((codes >> (4 * j)) & 15u), dot);
        return dot * scale;
    }
    // acc = acc * a + v * b over this lane's eight contiguous dimensions.
    static __device__ __forceinline__ void value_accumulate(
            const unsigned char* value, float (&acc)[8], float a, float b, unsigned int lane) {
        const unsigned int codes = reinterpret_cast<const unsigned int*>(value)[lane];
        const float weighted = b * nvfp4kv::e4m3_decode(value[128 + lane / 2]);
#pragma unroll
        for (int j = 0; j < 8; j++) acc[j] = fmaf(nvfp4kv::decode_code((codes >> (4 * j)) & 15u), weighted, acc[j] * a);
    }
};

struct Bf16Kv {
    static constexpr unsigned kRowBytes = bf16kv::kRowBytes;
    static __device__ __forceinline__ const unsigned char* cache_row(
            const unsigned char* const* pages, unsigned int token, unsigned int head, unsigned int heads) {
        return bf16kv::cache_row(pages, token, head, heads);
    }
    static __device__ __forceinline__ float element(const unsigned char* row, unsigned int d) {
        return bf16kv::element(row, d);
    }
    // Rows hold keys and values as computed.
    static __device__ __forceinline__ void rotate(float (&)[8], unsigned int) {}
    static __device__ __forceinline__ float key_dot(const unsigned char* key, const float (&q)[8], unsigned int lane) {
        const uint4 words = reinterpret_cast<const uint4*>(key)[lane];
        const unsigned w[4] = {words.x, words.y, words.z, words.w};
        float dot = 0;
#pragma unroll
        for (int j = 0; j < 4; j++) {
            dot = fmaf(q[2 * j], bf16kv::low(w[j]), dot);
            dot = fmaf(q[2 * j + 1], bf16kv::high(w[j]), dot);
        }
        return dot;
    }
    static __device__ __forceinline__ void value_accumulate(
            const unsigned char* value, float (&acc)[8], float a, float b, unsigned int lane) {
        const uint4 words = reinterpret_cast<const uint4*>(value)[lane];
        const unsigned w[4] = {words.x, words.y, words.z, words.w};
#pragma unroll
        for (int j = 0; j < 4; j++) {
            acc[2 * j] = fmaf(bf16kv::low(w[j]), b, acc[2 * j] * a);
            acc[2 * j + 1] = fmaf(bf16kv::high(w[j]), b, acc[2 * j + 1] * a);
        }
    }
};

struct Fp8Kv {
    static constexpr unsigned kRowBytes = fp8kv::kRowBytes;
    static __device__ __forceinline__ const unsigned char* cache_row(
            const unsigned char* const* pages, unsigned int token, unsigned int head, unsigned int heads) {
        return fp8kv::cache_row(pages, token, head, heads);
    }
    static __device__ __forceinline__ float element(const unsigned char* row, unsigned int d) {
        return fp8kv::element(row, d);
    }
    // Rows hold the H256 rotation of keys and values: queries are rotated into it, outputs back out of it.
    static __device__ __forceinline__ void rotate(float (&values)[8], unsigned int lane) {
        nvfp4kv::hadamard256(values, lane);
    }
    // This lane's part of q.k over the contiguous dimensions 8 lane .. 8 lane + 7: eight code bytes, one scale.
    static __device__ __forceinline__ float key_dot(const unsigned char* key, const float (&q)[8], unsigned int lane) {
        const uint2 codes = reinterpret_cast<const uint2*>(key)[lane];
        const unsigned w[2] = {codes.x, codes.y};
        float dot = 0;
#pragma unroll
        for (int j = 0; j < 2; j++) {
            const float2 a = fp8kv::e4m3x2_to_float2(w[j]), b = fp8kv::e4m3x2_to_float2(w[j] >> 16);
            dot = fmaf(q[4 * j], a.x, dot);
            dot = fmaf(q[4 * j + 1], a.y, dot);
            dot = fmaf(q[4 * j + 2], b.x, dot);
            dot = fmaf(q[4 * j + 3], b.y, dot);
        }
        return dot * fp8kv::scale_float(key[fp8kv::kCodeBytes + lane / 2]);
    }
    static __device__ __forceinline__ void value_accumulate(
            const unsigned char* value, float (&acc)[8], float a, float b, unsigned int lane) {
        const uint2 codes = reinterpret_cast<const uint2*>(value)[lane];
        const unsigned w[2] = {codes.x, codes.y};
        const float weighted = b * fp8kv::scale_float(value[fp8kv::kCodeBytes + lane / 2]);
#pragma unroll
        for (int j = 0; j < 2; j++) {
            const float2 x = fp8kv::e4m3x2_to_float2(w[j]), y = fp8kv::e4m3x2_to_float2(w[j] >> 16);
            acc[4 * j] = fmaf(x.x, weighted, acc[4 * j] * a);
            acc[4 * j + 1] = fmaf(x.y, weighted, acc[4 * j + 1] * a);
            acc[4 * j + 2] = fmaf(y.x, weighted, acc[4 * j + 2] * a);
            acc[4 * j + 3] = fmaf(y.y, weighted, acc[4 * j + 3] * a);
        }
    }
};

// Split the context across CTAs; each warp scans a disjoint subsequence of the
// split using warp shuffles only. Shared memory is used once to combine warps.
// The exact twin of the relaxed kernel below: lane l owns dimensions l + 32 d.
template <class Kv>
static __device__ __forceinline__ void attention_decode_exact(
        const __nv_bfloat16* queryKey, const unsigned char* const* keyPages, const unsigned char* const* valuePages,
        unsigned int queryHeads, unsigned int keyHeads, const unsigned long long* position,
        unsigned long long positionOffset, float* partial, unsigned int splits) {
    const unsigned int cacheLength = (unsigned int)(*position + positionOffset) + 1u;
    const unsigned int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const unsigned int head = blockIdx.x / splits, split = blockIdx.x % splits;
    const unsigned int kh = head / (queryHeads / keyHeads);
    const unsigned int span = (cacheLength + splits - 1) / splits;
    const unsigned int begin = split * span, end = min(cacheLength, begin + span);
    float q[8], acc[8] = {};
#pragma unroll
    for (int d = 0; d < 8; d++) q[d] = __bfloat162float(queryKey[head * 256 + lane + d * 32]);
    Kv::rotate(q, lane);
    float maximum = -__int_as_float(0x7f800000), denominator = 0;
    for (unsigned int token = begin + warp; token < end; token += 4) {
        const unsigned char* key = Kv::cache_row(keyPages, token, kh, keyHeads);
        const unsigned char* value = Kv::cache_row(valuePages, token, kh, keyHeads);
        float dot = 0;
#pragma unroll
        for (int d = 0; d < 8; d++) dot += q[d] * Kv::element(key, lane + d * 32);
        const float score = nvfp4kv::warp_sum(dot) * 0.0625f;
        const float next = fmaxf(maximum, score);
        const float a = expf(maximum - next), b = expf(score - next);
        denominator = denominator * a + b;
#pragma unroll
        for (int d = 0; d < 8; d++) acc[d] = acc[d] * a + Kv::element(value, lane + d * 32) * b;
        maximum = next;
    }
    __shared__ float staging[4][258];
#pragma unroll
    for (int d = 0; d < 8; d++) staging[warp][lane + d * 32] = acc[d];
    if (lane == 0) { staging[warp][256] = maximum; staging[warp][257] = denominator; }
    __syncthreads();
    if (warp == 0) {
        float maxAll = -__int_as_float(0x7f800000);
        for (int w = 0; w < 4; w++) maxAll = fmaxf(maxAll, staging[w][256]);
        float sum = 0, combined[8] = {};
        for (int w = 0; w < 4; w++) {
            const float scale = staging[w][257] > 0 ? expf(staging[w][256] - maxAll) : 0;
            sum += staging[w][257] * scale;
#pragma unroll
            for (int d = 0; d < 8; d++) combined[d] += staging[w][lane + d * 32] * scale;
        }
        float* destination = partial + (unsigned long long)blockIdx.x * 258;
#pragma unroll
        for (int d = 0; d < 8; d++) destination[lane + d * 32] = combined[d];
        if (lane == 0) { destination[256] = maxAll; destination[257] = sum; }
    }
}

#define EUHEDRAL_ATTENTION_DECODE_EXACT(name, Kv)                                                              \
    extern "C" __global__ __launch_bounds__(128) void name(const __nv_bfloat16* queryKey,                          \
            const __nv_bfloat16* gateValue, const unsigned char* const* keyPages,                                  \
            const unsigned char* const* valuePages, __nv_bfloat16* output, unsigned int rows,                      \
            unsigned int queryHeads, unsigned int keyHeads, unsigned int headDim,                                  \
            const unsigned long long* position, unsigned long long positionOffset, float* partial,                 \
            unsigned int splits) {                                                                                 \
        euhedral_pdl_begin();                                                                                      \
        attention_decode_exact<Kv>(queryKey, keyPages, valuePages, queryHeads, keyHeads, position, positionOffset, \
                partial, splits);                                                                                  \
    }
EUHEDRAL_ATTENTION_DECODE_EXACT(euhedral_attention_decode_nvfp4_exact, Nvfp4Kv)
EUHEDRAL_ATTENTION_DECODE_EXACT(euhedral_attention_decode_bf16_exact, Bf16Kv)
EUHEDRAL_ATTENTION_DECODE_EXACT(euhedral_attention_decode_fp8_exact, Fp8Kv)

// The merge of one query head (block `head` of the one-row merge grid). Lane l owns dimensions l + 32 d. The split
// statistics are gathered across the lanes first (lane s holds splits s and s + 32; at most 64) and the per-split
// rows are loaded eight at a time, instead of one dependent load chain per split. The maximum does not depend on
// order and every sum still adds the splits in order, so the result is bit for bit the sequential merge.
template <class Kv>
static __device__ __forceinline__ void attention_merge_head(unsigned int head,
        const __nv_bfloat16* gateValue, __nv_bfloat16* output, const float* partial, unsigned int splits) {
    if (threadIdx.x >= 32) return;
    const unsigned int lane = threadIdx.x;
    const float* source = partial + (unsigned long long)head * splits * 258;
    float splitMax[2], splitSum[2];
    float maximum = -__int_as_float(0x7f800000);
#pragma unroll
    for (int i = 0; i < 2; i++) {
        const unsigned int s = lane + 32u * i;
        splitMax[i] = s < splits ? source[s * 258 + 256] : -__int_as_float(0x7f800000);
        splitSum[i] = s < splits ? source[s * 258 + 257] : 0.0f;
        maximum = fmaxf(maximum, splitMax[i]);
    }
#pragma unroll
    for (int mask = 16; mask; mask >>= 1) maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffu, maximum, mask));
    float splitScale[2];
#pragma unroll
    for (int i = 0; i < 2; i++) splitScale[i] = splitSum[i] > 0 ? expf(splitMax[i] - maximum) : 0;
    float sum = 0, values[8] = {};
    for (unsigned int first = 0; first < splits; first += 8) {
        float rows[8][8], sums[8], scales[8];
#pragma unroll
        for (int u = 0; u < 8; u++) {
            const unsigned int s = first + u;
            sums[u] = __shfl_sync(0xffffffffu, (s >> 5) ? splitSum[1] : splitSum[0], s & 31u);
            scales[u] = __shfl_sync(0xffffffffu, (s >> 5) ? splitScale[1] : splitScale[0], s & 31u);
            if (s < splits) {
#pragma unroll
                for (int d = 0; d < 8; d++) rows[u][d] = source[s * 258 + lane + d * 32];
            }
        }
#pragma unroll
        for (int u = 0; u < 8; u++) {
            if (first + u < splits) {
                sum += sums[u] * scales[u];
#pragma unroll
                for (int d = 0; d < 8; d++) values[d] += rows[u][d] * scales[u];
            }
        }
    }
#pragma unroll
    for (int d = 0; d < 8; d++) values[d] /= sum;
    Kv::rotate(values, lane);
#pragma unroll
    for (int d = 0; d < 8; d++) {
        const unsigned int col = head * 256 + lane + d * 32;
        const float gate = __bfloat162float(gateValue[col]);
        output[col] = __float2bfloat16_rn(values[d] / (1.0f + expf(-gate)));
    }
}

#define EUHEDRAL_ATTENTION_MERGE(name, Kv)                                                                     \
    extern "C" __global__ __launch_bounds__(128) void name(const __nv_bfloat16* gateValue, __nv_bfloat16* output,  \
            const float* partial, unsigned int queryHeads, unsigned int keyHeads, unsigned int splits) {            \
        euhedral_pdl_begin();                                                                                      \
        attention_merge_head<Kv>(blockIdx.x, gateValue, output, partial, splits);                                  \
    }
EUHEDRAL_ATTENTION_MERGE(euhedral_attention_merge_nvfp4, Nvfp4Kv)
EUHEDRAL_ATTENTION_MERGE(euhedral_attention_merge_bf16, Bf16Kv)
EUHEDRAL_ATTENTION_MERGE(euhedral_attention_merge_fp8, Fp8Kv)

// Relaxed decode attention: lane l owns the contiguous dimensions 8l .. 8l + 7, so each cached row costs
// one 32-bit code load and one scale byte per lane for K and again for V (NVFP4; 16 bytes per lane for BF16; the
// exact kernel decodes every element with its own loads). The query is re-laid out once through shared memory; only
// the order of each dot product's FP32 sum differs from euhedral_attention_decode_nvfp4_exact.
template <class Kv>
static __device__ __forceinline__ void attention_decode_block(unsigned int block,
        const __nv_bfloat16* queryKey, const unsigned char* const* keyPages, const unsigned char* const* valuePages,
        unsigned int queryHeads, unsigned int keyHeads, unsigned int cacheLength, float* partial, unsigned int splits) {
    const unsigned int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const unsigned int head = block / splits, split = block % splits;
    const unsigned int kh = head / (queryHeads / keyHeads);
    const unsigned int span = (cacheLength + splits - 1) / splits;
    const unsigned int begin = split * span, end = min(cacheLength, begin + span);
    __shared__ float staging[4][258];
    float q[8], acc[8] = {};
    {
        float rotated[8];
#pragma unroll
        for (int d = 0; d < 8; d++) rotated[d] = __bfloat162float(queryKey[head * 256 + lane + d * 32]);
        Kv::rotate(rotated, lane);
#pragma unroll
        for (int d = 0; d < 8; d++) staging[warp][lane + d * 32] = rotated[d];
        __syncwarp();
#pragma unroll
        for (int j = 0; j < 8; j++) q[j] = staging[warp][lane * 8 + j];
        __syncwarp();
    }
    float maximum = -__int_as_float(0x7f800000), denominator = 0;
    for (unsigned int token = begin + warp; token < end; token += 4) {
        const unsigned char* key = Kv::cache_row(keyPages, token, kh, keyHeads);
        const unsigned char* value = Kv::cache_row(valuePages, token, kh, keyHeads);
        const float score = nvfp4kv::warp_sum(Kv::key_dot(key, q, lane)) * 0.0625f;
        const float next = fmaxf(maximum, score);
        const float a = expf(maximum - next), b = expf(score - next);
        denominator = denominator * a + b;
        Kv::value_accumulate(value, acc, a, b, lane);
        maximum = next;
    }
#pragma unroll
    for (int j = 0; j < 8; j++) staging[warp][lane * 8 + j] = acc[j];
    if (lane == 0) { staging[warp][256] = maximum; staging[warp][257] = denominator; }
    __syncthreads();
    if (warp == 0) {
        float maxAll = -__int_as_float(0x7f800000);
        for (int w = 0; w < 4; w++) maxAll = fmaxf(maxAll, staging[w][256]);
        float sum = 0, combined[8] = {};
        for (int w = 0; w < 4; w++) {
            const float scale = staging[w][257] > 0 ? expf(staging[w][256] - maxAll) : 0;
            sum += staging[w][257] * scale;
#pragma unroll
            for (int d = 0; d < 8; d++) combined[d] += staging[w][lane + d * 32] * scale;
        }
        float* destination = partial + (unsigned long long)block * 258;
#pragma unroll
        for (int d = 0; d < 8; d++) destination[lane + d * 32] = combined[d];
        if (lane == 0) { destination[256] = maxAll; destination[257] = sum; }
    }
}

#define EUHEDRAL_ATTENTION_DECODE(name, Kv)                                                                    \
    extern "C" __global__ __launch_bounds__(128) void name(const __nv_bfloat16* queryKey,                          \
            const __nv_bfloat16* gateValue, const unsigned char* const* keyPages,                                  \
            const unsigned char* const* valuePages, __nv_bfloat16* output, unsigned int rows,                      \
            unsigned int queryHeads, unsigned int keyHeads, unsigned int headDim,                                  \
            const unsigned long long* position, unsigned long long positionOffset, float* partial,                 \
            unsigned int splits) {                                                                                 \
        euhedral_pdl_begin();                                                                                      \
        const unsigned int cacheLength = (unsigned int)(*position + positionOffset) + 1u;                          \
        attention_decode_block<Kv>(                                                                                \
                blockIdx.x, queryKey, keyPages, valuePages, queryHeads, keyHeads, cacheLength, partial, splits);   \
    }
EUHEDRAL_ATTENTION_DECODE(euhedral_attention_decode_nvfp4, Nvfp4Kv)
EUHEDRAL_ATTENTION_DECODE(euhedral_attention_decode_bf16, Bf16Kv)
EUHEDRAL_ATTENTION_DECODE(euhedral_attention_decode_fp8, Fp8Kv)

// Row-exact multi-row twins for speculative verification. blockIdx.y is the verified row, which attends
// the keys up to start + row with the split count and block partition of the one-row launch at that
// position (host dispatch: 48-key splits, at most 64), so every row is bit for bit one-row decode. Rows
// from `from` keys are left to the GQA twin. Each row has its own partials, rowStride floats apart.
// Grid: queryHeads * (largest split count) x rows.
#define EUHEDRAL_ATTENTION_DECODE_ROWS(name, Kv)                                                               \
    extern "C" __global__ __launch_bounds__(128) void name(const __nv_bfloat16* queryKey,                          \
            const unsigned char* const* keyPages, const unsigned char* const* valuePages, unsigned int queryHeads, \
            unsigned int keyHeads, const unsigned long long* position, float* partial,                             \
            unsigned long long rowStride, unsigned int from) {                                                     \
        euhedral_pdl_begin();                                                                                      \
        const unsigned int row = blockIdx.y;                                                                       \
        const unsigned int length = (unsigned int)*position + row + 1u;                                            \
        if (length >= from) return;                                                                                \
        unsigned int splits = (length + 47u) / 48u;                                                                \
        if (splits > 64u) splits = 64u;                                                                            \
        if (blockIdx.x >= queryHeads * splits) return;                                                             \
        attention_decode_block<Kv>(blockIdx.x, queryKey + (unsigned long long)row * (queryHeads + keyHeads) * 256u, \
                keyPages, valuePages, queryHeads, keyHeads, length, partial + row * rowStride, splits);           \
    }
EUHEDRAL_ATTENTION_DECODE_ROWS(euhedral_attention_decode_nvfp4_rows, Nvfp4Kv)
EUHEDRAL_ATTENTION_DECODE_ROWS(euhedral_attention_decode_bf16_rows, Bf16Kv)
EUHEDRAL_ATTENTION_DECODE_ROWS(euhedral_attention_decode_fp8_rows, Fp8Kv)

// The key splits of a verified row over `length` keys (from the GQA twin's switch): 32-key splits, at most 64 (the
// partials a row holds) and, when `ctas` is not 0, at most ctas / keyHeads (at least 1), so that a grid of keyHeads x
// splits CTAs fits `ctas` CTAs. Requires keyHeads > 0.
static __device__ __forceinline__ unsigned int attention_verify_splits(
        unsigned int length, unsigned int keyHeads, unsigned int ctas) {
    unsigned int most = 64u;
    if (ctas != 0u) most = min(most, max(1u, ctas / keyHeads));
    return min(most, (length + 31u) / 32u);
}

// Merge for the row twins: each row with its own split count (attention_verify_splits from `from` keys, else 48-key
// splits, at most 64). Grid: queryHeads x rows.
#define EUHEDRAL_ATTENTION_MERGE_ROWS(name, Kv)                                                                \
    extern "C" __global__ __launch_bounds__(128) void name(const __nv_bfloat16* gateValue, __nv_bfloat16* output,  \
            const float* partial, unsigned int queryHeads, unsigned int keyHeads,                                  \
            const unsigned long long* position, unsigned long long rowStride, unsigned int from,                   \
            unsigned int ctas) {                                                                                   \
        euhedral_pdl_begin();                                                                                      \
        const unsigned int row = blockIdx.y;                                                                       \
        const unsigned int length = (unsigned int)*position + row + 1u;                                            \
        unsigned int splits = length >= from ? attention_verify_splits(length, keyHeads, ctas) : (length + 47u) / 48u; \
        if (splits > 64u) splits = 64u;                                                                            \
        const unsigned long long width = (unsigned long long)(queryHeads + keyHeads) * 256u;                       \
        attention_merge_head<Kv>(blockIdx.x, gateValue + row * width,                                              \
                output + (unsigned long long)row * queryHeads * 256u, partial + row * rowStride, splits);          \
    }
EUHEDRAL_ATTENTION_MERGE_ROWS(euhedral_attention_merge_nvfp4_rows, Nvfp4Kv)
EUHEDRAL_ATTENTION_MERGE_ROWS(euhedral_attention_merge_bf16_rows, Bf16Kv)
EUHEDRAL_ATTENTION_MERGE_ROWS(euhedral_attention_merge_fp8_rows, Fp8Kv)
