#pragma once
#include "nvfp4_kv.cuh"
#include "nvfp4_attention.cuh"
#include "nvfp4_pipe.cuh"
// The FlashAttention-2 prefill leaf (relaxed), the parts of euhedral_attention_prefill_fold_* (nvfp4_prefill_fa2_fold.cuh):
// a CTA owns 16 query rows of one KV head's group of G query heads, one compute warp per query head and two producer
// warps (blockDim = 32 (G + 2), G <= 6). Each 32-key tile of the cache is expanded once into padded shared FP16 rows that
// the G warps share; the rotated queries (A fragments) and the 16 x 256 FP32 output stay in registers, scores and
// probabilities never leave registers, and the online softmax uses quad shuffles. mma.sync m16n8k16 FP16 with FP32
// accumulation; only the accumulation order differs from euhedral_attention_prefill32_nvfp4 (and its _exact twin).
namespace fa2 {
constexpr int D = 256, KT = 32, STRIDE = D + 8;   // padded FP16 row stride (528 bytes)
constexpr int kProducerWarps = 2;
constexpr unsigned kSharedBytes = 2 * 2 * KT * STRIDE * 2;  // [slot][K, V] FP16 tiles: 67584 bytes
static __device__ __forceinline__ void mma16816(float (&c)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
static __device__ __forceinline__ void ldsm_x4(unsigned (&r)[4], const void* p) {
    unsigned a = static_cast<unsigned>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
static __device__ __forceinline__ void ldsm_x4_t(unsigned (&r)[4], const void* p) {
    unsigned a = static_cast<unsigned>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
static __device__ __forceinline__ unsigned pack_half2(float lo, float hi) {
    __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<unsigned*>(&h);
}
// Expand 32 cached tokens of one KV head into padded FP16 rows (exact values).
static __device__ __forceinline__ void stage(__half* kv, const unsigned char* const* pages, unsigned base, unsigned last,
        unsigned head, unsigned heads) {
    for (unsigned g = threadIdx.x; g < KT * nvfp4kv::kGroups; g += blockDim.x) {
        const unsigned token = base + g / nvfp4kv::kGroups, group = g % nvfp4kv::kGroups;
        __half2 out[8];
        if (token < last) {
            const unsigned char* row = nvfp4kv::cache_row(pages, token, head, heads);
            const uint2 codes = *reinterpret_cast<const uint2*>(row + group * 8);
            const float scale = nvfp4kv::e4m3_decode(row[nvfp4kv::kCodeBytes + group]);
            __half2 (&lo)[4] = *reinterpret_cast<__half2 (*)[4]>(&out[0]);
            __half2 (&hi)[4] = *reinterpret_cast<__half2 (*)[4]>(&out[4]);
            nvfp4kv::dequantize8_f16(codes.x, scale, lo);
            nvfp4kv::dequantize8_f16(codes.y, scale, hi);
        } else {
            for (int i = 0; i < 8; i++) out[i] = __floats2half2_rn(0.0f, 0.0f);
        }
        uint4* dst = reinterpret_cast<uint4*>(kv + (g / nvfp4kv::kGroups) * STRIDE + group * 16);
        dst[0] = *reinterpret_cast<const uint4*>(&out[0]);
        dst[1] = *reinterpret_cast<const uint4*>(&out[4]);
    }
}
}  // namespace fa2

namespace fa2 {
// The producer warps of the kernel below (thread `pt` of 32 kProducerWarps): K and V tiles of 32 tokens expanded to
// FP16 rows in the slot each tile's full barrier hands over, after the consumers released it. Produces tiles
// [first_tile, tiles); `issued` is the number of tiles this CTA produced before, which continues the barrier phases.
static __device__ __forceinline__ void produce(Nvfp4Kv, __half* kv, const unsigned* pairs, unsigned long long* mbarriers,
        const unsigned char* const* keyPages, const unsigned char* const* valuePages, unsigned kh, unsigned keyHeads,
        unsigned last, unsigned first_tile, unsigned tiles, unsigned issued, unsigned pt) {
    using namespace nvfp4pipe;
    constexpr unsigned kThreads = kProducerWarps * 32, kPerThread = KT * nvfp4kv::kGroups / kThreads;
    uint2 codes[2][kPerThread];
    unsigned scales[2][kPerThread];
    auto load = [&](unsigned base) {
#pragma unroll
        for (unsigned i = 0; i < kPerThread; i++) {
            const unsigned group_index = pt + kThreads * i, token = base + group_index / nvfp4kv::kGroups;
            const unsigned slot = group_index % nvfp4kv::kGroups;
            const bool valid = token < last;
            const unsigned char* row = nvfp4kv::cache_row(keyPages, valid ? token : base, kh, keyHeads);
            const unsigned char* value = nvfp4kv::cache_row(valuePages, valid ? token : base, kh, keyHeads);
            const uint2 kc = *reinterpret_cast<const uint2*>(row + slot * 8), vc = *reinterpret_cast<const uint2*>(value + slot * 8);
            codes[0][i] = valid ? kc : make_uint2(0, 0);
            codes[1][i] = valid ? vc : make_uint2(0, 0);
            scales[0][i] = valid ? row[nvfp4kv::kCodeBytes + slot] : 0u;
            scales[1][i] = valid ? value[nvfp4kv::kCodeBytes + slot] : 0u;
        }
    };
    if (first_tile < tiles) load(first_tile * KT);
    for (unsigned tile = first_tile; tile < tiles; tile++) {
        const unsigned base = tile * KT, count = issued + tile - first_tile, slot = count & 1u;
        uint2 next_codes[2][kPerThread];
        unsigned next_scales[2][kPerThread];
        if (tile + 1 < tiles) {
            // Fetch the next tile while this one is expanded.
#pragma unroll
            for (unsigned i = 0; i < kPerThread; i++) {
                const unsigned group_index = pt + kThreads * i, token = base + KT + group_index / nvfp4kv::kGroups;
                const unsigned slot_index = group_index % nvfp4kv::kGroups;
                const bool valid = token < last;
                const unsigned char* row = nvfp4kv::cache_row(keyPages, valid ? token : base, kh, keyHeads);
                const unsigned char* value = nvfp4kv::cache_row(valuePages, valid ? token : base, kh, keyHeads);
                const uint2 kc = *reinterpret_cast<const uint2*>(row + slot_index * 8), vc = *reinterpret_cast<const uint2*>(value + slot_index * 8);
                next_codes[0][i] = valid ? kc : make_uint2(0, 0);
                next_codes[1][i] = valid ? vc : make_uint2(0, 0);
                next_scales[0][i] = valid ? row[nvfp4kv::kCodeBytes + slot_index] : 0u;
                next_scales[1][i] = valid ? value[nvfp4kv::kCodeBytes + slot_index] : 0u;
            }
        }
        if (count >= 2) mbarrier_wait(&mbarriers[2 + slot], ((count >> 1) - 1) & 1u);
#pragma unroll
        for (unsigned plane = 0; plane < 2; plane++) {
            __half* destination_plane = kv + (slot * 2 + plane) * KT * STRIDE;
#pragma unroll
            for (unsigned i = 0; i < kPerThread; i++) {
                const unsigned group_index = pt + kThreads * i, token = group_index / nvfp4kv::kGroups, slot_index = group_index % nvfp4kv::kGroups;
                const unsigned scale = scale_pair(scales[plane][i]);
                const unsigned words[2] = {codes[plane][i].x, codes[plane][i].y};
                unsigned out[8];
#pragma unroll
                for (int h = 0; h < 2; h++)
#pragma unroll
                    for (int b = 0; b < 4; b++) out[h * 4 + b] = half2_multiply(pairs[(words[h] >> (8 * b)) & 0xFFu], scale);
                uint4* destination = reinterpret_cast<uint4*>(destination_plane + token * STRIDE + slot_index * 16);
                destination[0] = make_uint4(out[0], out[1], out[2], out[3]);
                destination[1] = make_uint4(out[4], out[5], out[6], out[7]);
            }
        }
        mbarrier_arrive(&mbarriers[slot]);
        if (tile + 1 < tiles) {
#pragma unroll
            for (unsigned plane = 0; plane < 2; plane++)
#pragma unroll
                for (unsigned i = 0; i < kPerThread; i++) { codes[plane][i] = next_codes[plane][i]; scales[plane][i] = next_scales[plane][i]; }
        }
    }
}

// BF16 rows: each thread widens eight 16-value groups per plane, loaded once the slot is free (the rows of both planes
// of a tile do not fit beside the consumers' registers twice).
static __device__ __forceinline__ void produce(Bf16Kv, __half* kv, const unsigned*, unsigned long long* mbarriers,
        const unsigned char* const* keyPages, const unsigned char* const* valuePages, unsigned kh, unsigned keyHeads,
        unsigned last, unsigned first_tile, unsigned tiles, unsigned issued, unsigned pt) {
    using namespace nvfp4pipe;
    constexpr unsigned kThreads = kProducerWarps * 32, kPerThread = KT * 16 / kThreads;
    for (unsigned tile = first_tile; tile < tiles; tile++) {
        const unsigned base = tile * KT, count = issued + tile - first_tile, slot = count & 1u;
        if (count >= 2) mbarrier_wait(&mbarriers[2 + slot], ((count >> 1) - 1) & 1u);
#pragma unroll
        for (unsigned plane = 0; plane < 2; plane++) {
            const unsigned char* const* pages = plane == 0 ? keyPages : valuePages;
            uint4 words[kPerThread][2];
#pragma unroll
            for (unsigned i = 0; i < kPerThread; i++) {
                const unsigned group_index = pt + kThreads * i, token = base + group_index / 16u;
                const bool valid = token < last;
                const uint4* row = reinterpret_cast<const uint4*>(bf16kv::cache_row(pages, valid ? token : base, kh, keyHeads))
                        + (group_index % 16u) * 2;
                words[i][0] = valid ? row[0] : make_uint4(0, 0, 0, 0);
                words[i][1] = valid ? row[1] : make_uint4(0, 0, 0, 0);
            }
            __half* destination_plane = kv + (slot * 2 + plane) * KT * STRIDE;
#pragma unroll
            for (unsigned i = 0; i < kPerThread; i++) {
                const unsigned group_index = pt + kThreads * i;
                uint4* destination = reinterpret_cast<uint4*>(destination_plane + (group_index / 16u) * STRIDE + (group_index % 16u) * 16);
                destination[0] = bf16kv::widen8(words[i][0]);
                destination[1] = bf16kv::widen8(words[i][1]);
            }
        }
        mbarrier_arrive(&mbarriers[slot]);
    }
}
// FP8 rows: each thread expands eight 16-value groups per plane, loaded once the slot is free.
static __device__ __forceinline__ void produce(Fp8Kv, __half* kv, const unsigned*, unsigned long long* mbarriers,
        const unsigned char* const* keyPages, const unsigned char* const* valuePages, unsigned kh, unsigned keyHeads,
        unsigned last, unsigned first_tile, unsigned tiles, unsigned issued, unsigned pt) {
    using namespace nvfp4pipe;
    constexpr unsigned kThreads = kProducerWarps * 32, kPerThread = KT * fp8kv::kGroups / kThreads;
    for (unsigned tile = first_tile; tile < tiles; tile++) {
        const unsigned base = tile * KT, count = issued + tile - first_tile, slot = count & 1u;
        if (count >= 2) mbarrier_wait(&mbarriers[2 + slot], ((count >> 1) - 1) & 1u);
#pragma unroll
        for (unsigned plane = 0; plane < 2; plane++) {
            const unsigned char* const* pages = plane == 0 ? keyPages : valuePages;
            uint4 codes[kPerThread];
            unsigned scales[kPerThread];
#pragma unroll
            for (unsigned i = 0; i < kPerThread; i++) {
                const unsigned group_index = pt + kThreads * i, token = base + group_index / fp8kv::kGroups;
                const bool valid = token < last;
                const unsigned char* row = fp8kv::cache_row(pages, valid ? token : base, kh, keyHeads);
                const unsigned slot_index = group_index % fp8kv::kGroups;
                codes[i] = valid ? reinterpret_cast<const uint4*>(row)[slot_index] : make_uint4(0, 0, 0, 0);
                scales[i] = valid ? row[fp8kv::kCodeBytes + slot_index] : fp8kv::kUnitScale;
            }
            __half* destination_plane = kv + (slot * 2 + plane) * KT * STRIDE;
#pragma unroll
            for (unsigned i = 0; i < kPerThread; i++) {
                const unsigned group_index = pt + kThreads * i;
                uint4 low, high;
                fp8kv::dequantize16_f16(codes[i], fp8kv::scale_half2(scales[i]), low, high);
                uint4* destination = reinterpret_cast<uint4*>(destination_plane + (group_index / fp8kv::kGroups) * STRIDE
                        + (group_index % fp8kv::kGroups) * 16);
                destination[0] = low;
                destination[1] = high;
            }
        }
        mbarrier_arrive(&mbarriers[slot]);
    }
}
}  // namespace fa2

namespace fa2 {
// The query-head warps' tile loop: the online softmax and O += P V of one 16-row query tile (first row `first`) over
// the key tiles [first_tile, tiles) of the cache prefix `last`, accumulated into o, m and l (the running state of rows
// g and g + 8 of each lane's quad). `issued` is the number of tiles this CTA consumed before, which continues the
// barrier phases.
static __device__ __forceinline__ void consume(const unsigned (&qa)[16][4], float (&o)[32][4], float& m0, float& m1,
        float& l0, float& l1, const __half* kv, unsigned long long* mbarriers, unsigned first, unsigned first_tile,
        unsigned tiles, unsigned issued, unsigned last, unsigned rows, unsigned long long start) {
    using namespace nvfp4pipe;
    const unsigned lane = threadIdx.x & 31u, g = lane >> 2, tig = lane & 3u;
    const unsigned row0 = first + g, row1 = first + g + 8;
    for (unsigned tile = first_tile; tile < tiles; tile++) {
        const unsigned base = tile * KT, count = issued + tile - first_tile, slot = count & 1u;
        const __half* kbuf = kv + (slot * 2) * KT * STRIDE;
        const __half* vbuf = kv + (slot * 2 + 1) * KT * STRIDE;
        mbarrier_wait(&mbarriers[slot], (count >> 1) & 1u);
        // S = Q K^T: 16 rows x 32 keys (4 n-tiles of 8 keys).
        float s[4][4];
        for (int n = 0; n < 4; n++) { s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0.0f; }
        for (int k = 0; k < 16; k++) {
            for (int np = 0; np < 2; np++) {
                unsigned b[4];
                // keys 16 np + (lane & 7) + 8 (lane >> 4), dims 16 k + 8 ((lane >> 3) & 1)
                ldsm_x4(b, kbuf + (np * 16 + (lane & 7u) + ((lane >> 4) << 3)) * STRIDE + k * 16 + ((lane >> 3) & 1u) * 8);
                mma16816(s[2 * np], qa[k], b[0], b[1]);
                mma16816(s[2 * np + 1], qa[k], b[2], b[3]);
            }
        }
        // Mask, scale, online softmax per row (rows g and g + 8; the quad of tig lanes shares a row).
        float mx0 = m0, mx1 = m1;
        for (int n = 0; n < 4; n++) {
            for (int e = 0; e < 2; e++) {
                const unsigned key = base + n * 8 + 2 * tig + e;
                const bool v0 = row0 < rows && key < last && key <= start + row0;
                const bool v1 = row1 < rows && key < last && key <= start + row1;
                s[n][e] = v0 ? s[n][e] * 0.0625f : -__int_as_float(0x7f800000);
                s[n][2 + e] = v1 ? s[n][2 + e] * 0.0625f : -__int_as_float(0x7f800000);
                mx0 = fmaxf(mx0, s[n][e]); mx1 = fmaxf(mx1, s[n][2 + e]);
            }
        }
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1)); mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1)); mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
        const float c0 = isfinite(m0) ? __expf(m0 - mx0) : 0.0f, c1 = isfinite(m1) ? __expf(m1 - mx1) : 0.0f;
        float sum0 = 0.0f, sum1 = 0.0f;
        unsigned pa[2][4];  // P as A fragments: two k16 steps of 16 keys
        for (int n = 0; n < 4; n++) {
            const float p00 = isfinite(s[n][0]) ? __expf(s[n][0] - mx0) : 0.0f, p01 = isfinite(s[n][1]) ? __expf(s[n][1] - mx0) : 0.0f;
            const float p10 = isfinite(s[n][2]) ? __expf(s[n][2] - mx1) : 0.0f, p11 = isfinite(s[n][3]) ? __expf(s[n][3] - mx1) : 0.0f;
            sum0 += p00 + p01; sum1 += p10 + p11;
            pa[n / 2][(n & 1) * 2] = pack_half2(p00, p01);
            pa[n / 2][(n & 1) * 2 + 1] = pack_half2(p10, p11);
        }
        sum0 += __shfl_xor_sync(0xffffffffu, sum0, 1); sum0 += __shfl_xor_sync(0xffffffffu, sum0, 2);
        sum1 += __shfl_xor_sync(0xffffffffu, sum1, 1); sum1 += __shfl_xor_sync(0xffffffffu, sum1, 2);
        l0 = l0 * c0 + sum0; l1 = l1 * c1 + sum1; m0 = mx0; m1 = mx1;
        for (int j = 0; j < 32; j++) { o[j][0] *= c0; o[j][1] *= c0; o[j][2] *= c1; o[j][3] *= c1; }
        // O += P V: 2 k16 steps x 32 n-tiles of 8 dims; V^T fragments by transposed ldmatrix.
        for (int k = 0; k < 2; k++) {
            for (int jp = 0; jp < 16; jp++) {
                unsigned b[4];
                // keys 16 k + (lane & 7) + 8 ((lane >> 3) & 1), dims 16 jp + 8 (lane >> 4)
                ldsm_x4_t(b, vbuf + (k * 16 + (lane & 7u) + (((lane >> 3) & 1u) << 3)) * STRIDE + jp * 16 + (lane >> 4) * 8);
                mma16816(o[2 * jp], pa[k], b[0], b[1]);
                mma16816(o[2 * jp + 1], pa[k], b[2], b[3]);
            }
        }
        mbarrier_arrive(&mbarriers[2 + slot]);
    }
}
}  // namespace fa2

