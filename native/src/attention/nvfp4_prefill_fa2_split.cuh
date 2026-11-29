#pragma once
#include "nvfp4_prefill_fa2.cuh"
// Key-split FlashAttention-2 prefill: the work of euhedral_attention_prefill_fa2_* laid out as one flat axis of 32-key
// tiles and shared evenly among the CTAs, so a launch fills the device whatever the chunk and the context.
//
// Units are the (16-row query tile q, KV head kh) pairs of the unsplit kernel, in order u = q * keyHeads + kh; unit u
// owns N(q) = ceil((start + min(16 (q + 1), rows)) / 32) consecutive tiles, so the axis holds W = keyHeads * sum N(q)
// tiles. CTA c of `grid` owns [floor(c W / grid), floor((c + 1) W / grid)) and runs each unit it touches as one segment
// (one query load, one pass over the segment's tiles), writing the segment's running softmax state as a partial at slot
// u + c: slots strictly increase along the axis, so they are unique and at most units + grid - 2. The combine kernel
// then merges the partials of every unit in axis order, so a unit's result depends only on (rows, start, cacheLength,
// grid). The launch needs grid <= the total number of tiles W, so that every CTA owns at least one tile and writes its
// slots; a CTA with no tile would leave a slot unwritten and the combine kernel would read stale data.
//
// A partial is, for each query head of the group and each of the 16 rows, 256 FP32 values of the unnormalised output
// followed by the row's running maximum and denominator (258 floats).
namespace fa2split {
constexpr unsigned kPartialFloats = 258;

// The tiles of query tile q.
static __device__ __forceinline__ unsigned tiles_of(unsigned q, unsigned rows, unsigned cacheLength, unsigned long long start) {
    const unsigned last = min(cacheLength, (unsigned)(start + min(16u * (q + 1), rows)));
    return (last + fa2::KT - 1) / fa2::KT;
}
// The tiles of the query tiles before q.
static __device__ __forceinline__ unsigned long long tiles_before(unsigned q, unsigned rows, unsigned cacheLength,
        unsigned long long start) {
    unsigned long long sum = 0;
    for (unsigned i = 0; i < q; i++) sum += tiles_of(i, rows, cacheLength, start);
    return sum;
}
// The last CTA whose range starts at or before axis position x.
static __device__ __forceinline__ unsigned cta_of(unsigned long long x, unsigned long long total, unsigned grid) {
    return (unsigned)(((x + 1) * grid - 1) / total);
}
}  // namespace fa2split

template <class Kv>
static __device__ __forceinline__ void attention_prefill_fa2_split(
        const __nv_bfloat16* queryKey, const unsigned char* const* keyPages, const unsigned char* const* valuePages,
        float* partials, unsigned rows, unsigned queryHeads, unsigned keyHeads, unsigned cacheLength,
        unsigned long long start, unsigned long long total) {
    using namespace fa2;
    using namespace nvfp4pipe;
    extern __shared__ __align__(16) __half kv[];
    __shared__ __align__(16) unsigned pairs[256];
    __shared__ unsigned long long mbarriers[4];
    const unsigned lane = threadIdx.x & 31u, warp = threadIdx.x >> 5, g = lane >> 2, tig = lane & 3u;
    const unsigned group = queryHeads / keyHeads, width = (queryHeads + keyHeads) * D;
    const unsigned grid = gridDim.x, cta = blockIdx.x;
    const bool producer = warp >= group;
    for (unsigned i = threadIdx.x; i < 256; i += blockDim.x) pairs[i] = code_pair_bits(i);
    if (threadIdx.x == 0) {
        for (int s = 0; s < 2; s++) {
            mbarrier_init(&mbarriers[s], kProducerWarps * 32);
            mbarrier_init(&mbarriers[2 + s], group * 32);
        }
    }
    const unsigned long long begin = (unsigned long long)cta * total / grid, end = (unsigned long long)(cta + 1) * total / grid;
    // The unit holding `begin`: query tile q, its first tile `before` on the axis divided by keyHeads, KV head kh.
    unsigned q = 0, tiles_q = fa2split::tiles_of(0, rows, cacheLength, start);
    unsigned long long before = 0;
    while (begin >= (before + tiles_q) * keyHeads) {
        before += tiles_q;
        tiles_q = fa2split::tiles_of(++q, rows, cacheLength, start);
    }
    unsigned kh = (unsigned)((begin - before * keyHeads) / tiles_q);
    unsigned long long unit_begin = before * keyHeads + (unsigned long long)kh * tiles_q;
    unsigned long long at = begin;
    unsigned issued = 0;
    while (at < end) {
        const unsigned long long unit_end = unit_begin + tiles_q;
        const unsigned first_tile = (unsigned)(at - unit_begin), tiles = (unsigned)(min(end, unit_end) - unit_begin);
        const unsigned first = q * 16, head = kh * group + warp;
        const unsigned last = min(cacheLength, (unsigned)(start + min(first + 16, rows)));
        const unsigned long long slot = (unsigned long long)q * keyHeads + kh + cta;
        __syncthreads();  // barriers initialised, the previous segment's tiles and staging released
        unsigned qa[16][4];
        for (unsigned pass = 0; pass < (group + 1) / 2; pass++) {
            if (!producer && warp / 2 == pass) {
                __half* qs = kv + (warp & 1u) * KT * STRIDE;
                for (unsigned r = 0; r < 16; r++) {
                    float values[8];
                    for (int d = 0; d < 8; d++) values[d] = first + r < rows
                            ? __bfloat162float(queryKey[(unsigned long long)(first + r) * width + head * D + lane + d * 32]) : 0.0f;
                    Kv::rotate(values, lane);
                    for (int d = 0; d < 8; d++) qs[r * STRIDE + lane + d * 32] = __float2half_rn(values[d]);
                }
                __syncwarp();
                for (int k = 0; k < 16; k++) ldsm_x4(qa[k], qs + (lane & 15u) * STRIDE + k * 16 + (lane >> 4) * 8);
            }
            __syncthreads();
        }
        if (producer) {
            fa2::produce(Kv{}, kv, pairs, mbarriers, keyPages, valuePages, kh, keyHeads, last, first_tile, tiles, issued,
                    threadIdx.x - group * 32);
        } else {
            float o[32][4];
            for (int j = 0; j < 32; j++) { o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.0f; }
            float m0 = -__int_as_float(0x7f800000), m1 = m0, l0 = 0.0f, l1 = 0.0f;
            fa2::consume(qa, o, m0, m1, l0, l1, kv, mbarriers, first, first_tile, tiles, issued, last, rows, start);
            float* base = partials + (slot * group * 16 + warp * 16) * fa2split::kPartialFloats;
            for (int j = 0; j < 32; j++) {
                const unsigned col = j * 8 + 2 * tig;
                *reinterpret_cast<float2*>(base + g * fa2split::kPartialFloats + col) = make_float2(o[j][0], o[j][1]);
                *reinterpret_cast<float2*>(base + (g + 8) * fa2split::kPartialFloats + col) = make_float2(o[j][2], o[j][3]);
            }
            if (tig == 0) {
                *reinterpret_cast<float2*>(base + g * fa2split::kPartialFloats + D) = make_float2(m0, l0);
                *reinterpret_cast<float2*>(base + (g + 8) * fa2split::kPartialFloats + D) = make_float2(m1, l1);
            }
        }
        issued += tiles - first_tile;
        at = min(end, unit_end);
        if (at >= end) break;
        unit_begin = unit_end;
        if (++kh == keyHeads) {
            kh = 0;
            before += tiles_q;
            tiles_q = fa2split::tiles_of(++q, rows, cacheLength, start);
        }
    }
}

// Block (unit, head of the group), four warps over the unit's 16 rows: merges the partials in axis order, normalises,
// rotates back, applies the gate and writes the bf16 output rows.
template <class Kv>
static __device__ __forceinline__ void attention_prefill_fa2_combine(
        const __nv_bfloat16* gateValue, const float* partials, __nv_bfloat16* output, unsigned rows,
        unsigned queryHeads, unsigned keyHeads, unsigned cacheLength, unsigned long long start,
        unsigned long long total, unsigned grid) {
    using namespace fa2;
    const unsigned lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    const unsigned group = queryHeads / keyHeads, width = (queryHeads + keyHeads) * D;
    const unsigned q = blockIdx.x / keyHeads, kh = blockIdx.x % keyHeads;
    const unsigned tiles_q = fa2split::tiles_of(q, rows, cacheLength, start);
    const unsigned long long unit_begin = fa2split::tiles_before(q, rows, cacheLength, start) * keyHeads + (unsigned long long)kh * tiles_q;
    const unsigned first_cta = fa2split::cta_of(unit_begin, total, grid), last_cta = fa2split::cta_of(unit_begin + tiles_q - 1, total, grid);
    const unsigned member = blockIdx.y, head = kh * group + member, first = q * 16;
    for (unsigned r = warp; r < 16 && first + r < rows; r += 4) {
        float maximum = -__int_as_float(0x7f800000);
        for (unsigned c = first_cta; c <= last_cta; c++) {
            const float* row = partials + (((unsigned long long)blockIdx.x + c) * group * 16 + member * 16 + r) * fa2split::kPartialFloats;
            maximum = fmaxf(maximum, row[D]);
        }
        float values[8] = {0, 0, 0, 0, 0, 0, 0, 0}, denominator = 0.0f;
        for (unsigned c = first_cta; c <= last_cta; c++) {
            const float* row = partials + (((unsigned long long)blockIdx.x + c) * group * 16 + member * 16 + r) * fa2split::kPartialFloats;
            const float m = row[D];
            const float weight = isfinite(m) ? __expf(m - maximum) : 0.0f;
            denominator += weight * row[D + 1];
            for (int d = 0; d < 8; d++) values[d] += weight * row[lane + d * 32];
        }
        const float inverse = denominator > 0.0f ? 1.0f / denominator : 0.0f;
        for (int d = 0; d < 8; d++) values[d] *= inverse;
        Kv::rotate(values, lane);
        for (int d = 0; d < 8; d++) {
            const unsigned col = head * D + lane + d * 32;
            const float gate = __bfloat162float(gateValue[(unsigned long long)(first + r) * width + col]);
            output[(unsigned long long)(first + r) * queryHeads * D + col] = __float2bfloat16_rn(values[d] / (1.0f + expf(-gate)));
        }
    }
}

#define EUHEDRAL_ATTENTION_PREFILL_FA2_SPLIT(name, combine, Kv)                                                        \
    extern "C" __global__ __launch_bounds__(256, 1) void name(const __nv_bfloat16* queryKey,                           \
            const unsigned char* const* keyPages, const unsigned char* const* valuePages, float* partials,            \
            unsigned rows, unsigned queryHeads, unsigned keyHeads, unsigned cacheLength, unsigned long long start,    \
            unsigned long long total) {                                                                                \
        attention_prefill_fa2_split<Kv>(queryKey, keyPages, valuePages, partials, rows, queryHeads, keyHeads,         \
                cacheLength, start, total);                                                                            \
    }                                                                                                                  \
    extern "C" __global__ __launch_bounds__(128) void combine(const __nv_bfloat16* gateValue,                       \
            const float* partials, __nv_bfloat16* output, unsigned rows, unsigned queryHeads, unsigned keyHeads,      \
            unsigned cacheLength, unsigned long long start, unsigned long long total, unsigned grid) {                 \
        attention_prefill_fa2_combine<Kv>(gateValue, partials, output, rows, queryHeads, keyHeads, cacheLength,       \
                start, total, grid);                                                                                   \
    }
EUHEDRAL_ATTENTION_PREFILL_FA2_SPLIT(euhedral_attention_prefill_fa2_split_nvfp4, euhedral_attention_prefill_fa2_combine_nvfp4, Nvfp4Kv)
EUHEDRAL_ATTENTION_PREFILL_FA2_SPLIT(euhedral_attention_prefill_fa2_split_bf16, euhedral_attention_prefill_fa2_combine_bf16, Bf16Kv)
