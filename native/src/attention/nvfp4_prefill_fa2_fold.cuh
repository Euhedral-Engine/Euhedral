#pragma once
#include "nvfp4_prefill_fa2.cuh"
#include "common/pdl.cuh"
// FlashAttention-2 prefill over fixed key pieces, folded in piece order: every value a query row gets is a function of
// the row's absolute position and of the keys alone, never of the chunk the row was computed in.
//
// A unit is a (16-row query tile q, KV head kh) pair, u = q * keyHeads + kh; it owns N(q) = ceil(last(q) / 32) key tiles
// of 32 keys, last(q) = min(cacheLength, start + min(16 (q + 1), rows)). Its tiles are cut into pieces of kPieceTiles
// tiles aligned to key 0: piece k holds tiles [k P, min(N(q), (k + 1) P)). A piece runs the online softmax of
// fa2::consume from a fresh state; piece 0's state starts the unit's fold, and piece k > 0 folds into it after piece
// k - 1 (merge_row). A unit of one piece is the unsplit FlashAttention-2 leaf, value for value. A key tile or piece
// past a row's own position leaves the row's state unchanged, so a row's bits do not depend on which tile it sits in.
//
// Work items are (unit, piece) pairs, one per CTA, the launch's grid; a CTA takes the next ticket as it starts, and the
// ticket names its item: round k holds piece k of every unit with more than k pieces, rounds in order, and inside a
// round the units by descending q, then kh. A CTA folds piece k of unit u once piece k - 1 has folded (fold[u] == k);
// that piece holds a lower ticket, so a CTA that has started owns it, and piece 0 never waits: the launch always
// completes, in any order the device starts its CTAs, and that order changes the speed, never a value.
//
// Memory (`state`): the counters, counter_bytes(units) bytes (the ticket, then fold[u] per unit), zero at the launch
// (euhedral_attention_prefill_fold_reset), then per unit, per query head of the group and per row, 256 FP32 values of
// the unnormalised output and the row's running maximum and denominator (kStateFloats floats).
namespace fa2fold {
constexpr unsigned kPieceTiles = 128;
constexpr unsigned kStateFloats = 258;

// The bytes of the counters of `units` units, rounded up to 256.
static __device__ __forceinline__ unsigned long long counter_bytes(unsigned units) {
    return ((4ull * (units + 1ull)) + 255ull) / 256ull * 256ull;
}
// The key tiles of query tile q.
static __device__ __forceinline__ unsigned tiles_of(unsigned q, unsigned rows, unsigned cacheLength, unsigned long long start) {
    const unsigned last = min(cacheLength, (unsigned)(start + min(16u * (q + 1), rows)));
    return (last + fa2::KT - 1) / fa2::KT;
}
static __device__ __forceinline__ unsigned pieces_of(unsigned tiles) {
    return (tiles + kPieceTiles - 1) / kPieceTiles;
}
// The first query tile of more than k pieces; tiles_of is nondecreasing in q. `qtiles` when there is none.
static __device__ __forceinline__ unsigned first_of_round(unsigned k, unsigned qtiles, unsigned rows, unsigned cacheLength,
        unsigned long long start) {
    unsigned low = 0, high = qtiles;
    while (low < high) {
        const unsigned middle = (low + high) / 2;
        if (pieces_of(tiles_of(middle, rows, cacheLength, start)) > k) high = middle; else low = middle + 1;
    }
    return low;
}
struct Item {
    unsigned q, kh, piece, pieces, tiles;
};
// Ticket t's item, or false past the last one.
static __device__ __forceinline__ bool item_of(unsigned long long t, unsigned rows, unsigned keyHeads, unsigned cacheLength,
        unsigned long long start, Item& item) {
    const unsigned qtiles = (rows + 15) / 16;
    const unsigned rounds = pieces_of(tiles_of(qtiles - 1, rows, cacheLength, start));
    for (unsigned k = 0; k < rounds; k++) {
        const unsigned first = first_of_round(k, qtiles, rows, cacheLength, start);
        const unsigned long long count = (unsigned long long)(qtiles - first) * keyHeads;
        if (t < count) {
            item.q = qtiles - 1 - (unsigned)(t / keyHeads);
            item.kh = (unsigned)(t % keyHeads);
            item.piece = k;
            item.tiles = tiles_of(item.q, rows, cacheLength, start);
            item.pieces = pieces_of(item.tiles);
            return true;
        }
        t -= count;
    }
    return false;
}
static __device__ __forceinline__ unsigned load_acquire(const unsigned* p) {
    unsigned value;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(value) : "l"(p) : "memory");
    return value;
}
static __device__ __forceinline__ void store_release(unsigned* p, unsigned value) {
    asm volatile("st.release.gpu.global.u32 [%0], %1;" ::"l"(p), "r"(value) : "memory");
}
// Folds a piece's row state (m, l, o: this lane's 64 values of the row) into the unit's earlier pieces' state (am, al,
// ao), in place in m, l, o; `half` 0 is row g of the lane's quad, 1 row g + 8. A piece that saw no key of the row
// (m = -inf) leaves the earlier state as it is.
template <int half>
static __device__ __forceinline__ void merge_row(float& m, float& l, float (&o)[32][4], float am, float al,
        const float* ao, unsigned tig) {
    if (!isfinite(m)) {
        m = am;
        l = al;
        for (int j = 0; j < 32; j++) {
            const float2 earlier = __ldcg(reinterpret_cast<const float2*>(ao + j * 8 + 2 * tig));
            o[j][2 * half] = earlier.x;
            o[j][2 * half + 1] = earlier.y;
        }
        return;
    }
    if (!isfinite(am)) return;
    const float maximum = fmaxf(am, m);
    const float a = __expf(am - maximum), b = __expf(m - maximum);
    for (int j = 0; j < 32; j++) {
        const float2 earlier = __ldcg(reinterpret_cast<const float2*>(ao + j * 8 + 2 * tig));
        o[j][2 * half] = earlier.x * a + o[j][2 * half] * b;
        o[j][2 * half + 1] = earlier.y * a + o[j][2 * half + 1] * b;
    }
    l = al * a + l * b;
    m = maximum;
}
}  // namespace fa2fold

// The kernel: one CTA per work item, blockDim = 32 (G + 2) for a group of G <= 6 query heads, fa2::kSharedBytes of
// dynamic shared memory. `state` as above, its counters zero.
template <class Kv>
static __device__ __forceinline__ void attention_prefill_fold(
        const __nv_bfloat16* queryKey, const __nv_bfloat16* gateValue,
        const unsigned char* const* keyPages, const unsigned char* const* valuePages,
        __nv_bfloat16* output, unsigned char* state, unsigned rows, unsigned queryHeads, unsigned keyHeads,
        unsigned cacheLength, unsigned long long start) {
    using namespace fa2;
    using namespace nvfp4pipe;
    extern __shared__ __align__(16) __half kv[];  // [slot][K, V][KT][STRIDE]
    __shared__ __align__(16) unsigned pairs[256];
    __shared__ unsigned long long mbarriers[4];   // full[0..1], empty[0..1]
    __shared__ fa2fold::Item shared_item;
    __shared__ bool shared_valid;
    const unsigned lane = threadIdx.x & 31u, warp = threadIdx.x >> 5, g = lane >> 2, tig = lane & 3u;
    const unsigned group = queryHeads / keyHeads, width = (queryHeads + keyHeads) * D;
    unsigned* counters = reinterpret_cast<unsigned*>(state);
    const bool producer = warp >= group;
    const unsigned compute_threads = group * 32;
    for (unsigned i = threadIdx.x; i < 256; i += blockDim.x) pairs[i] = code_pair_bits(i);
    if (threadIdx.x == 0) {
        for (int s = 0; s < 2; s++) {
            mbarrier_init(&mbarriers[s], kProducerWarps * 32);
            mbarrier_init(&mbarriers[2 + s], group * 32);
        }
        shared_valid = fa2fold::item_of(atomicAdd(&counters[0], 1u), rows, keyHeads, cacheLength, start, shared_item);
    }
    __syncthreads();
    if (!shared_valid) return;
    const fa2fold::Item item = shared_item;
    const unsigned kh = item.kh, first = item.q * 16, head = kh * group + warp;
    const unsigned first_tile = item.piece * fa2fold::kPieceTiles;
    const unsigned end_tile = min(item.tiles, first_tile + fa2fold::kPieceTiles);
    const unsigned last = min(cacheLength, (unsigned)(start + min(first + 16, rows)));
    // Rotated queries: two warps at a time through the first slot's buffers, then into A fragments.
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
        fa2::produce(Kv{}, kv, pairs, mbarriers, keyPages, valuePages, kh, keyHeads, last, first_tile, end_tile, 0,
                threadIdx.x - group * 32);
        return;
    }
    float o[32][4];
    for (int j = 0; j < 32; j++) { o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.0f; }
    float m0 = -__int_as_float(0x7f800000), m1 = m0, l0 = 0.0f, l1 = 0.0f;
    fa2::consume(qa, o, m0, m1, l0, l1, kv, mbarriers, first, first_tile, end_tile, 0, last, rows, start);
    if (item.pieces > 1) {
        const unsigned u = item.q * keyHeads + kh;
        const unsigned units = (rows + 15) / 16 * keyHeads;
        float* unit_state = reinterpret_cast<float*>(state + fa2fold::counter_bytes(units))
                + ((unsigned long long)u * group + warp) * 16 * fa2fold::kStateFloats;
        float* row0 = unit_state + g * fa2fold::kStateFloats;
        float* row1 = unit_state + (g + 8) * fa2fold::kStateFloats;
        if (item.piece > 0) {
            if (threadIdx.x == 0) {
                while (fa2fold::load_acquire(&counters[1 + u]) != item.piece) __nanosleep(32);
            }
            asm volatile("bar.sync 1, %0;" ::"r"(compute_threads) : "memory");
            const float2 s0 = __ldcg(reinterpret_cast<const float2*>(row0 + D));
            const float2 s1 = __ldcg(reinterpret_cast<const float2*>(row1 + D));
            fa2fold::merge_row<0>(m0, l0, o, s0.x, s0.y, row0, tig);
            fa2fold::merge_row<1>(m1, l1, o, s1.x, s1.y, row1, tig);
        }
        if (item.piece + 1 < item.pieces) {
            for (int j = 0; j < 32; j++) {
                const unsigned col = j * 8 + 2 * tig;
                __stcg(reinterpret_cast<float2*>(row0 + col), make_float2(o[j][0], o[j][1]));
                __stcg(reinterpret_cast<float2*>(row1 + col), make_float2(o[j][2], o[j][3]));
            }
            // The four lanes of a quad read the row's (m, l) above; the warp has read it before lane 0 rewrites it.
            __syncwarp();
            if (tig == 0) {
                __stcg(reinterpret_cast<float2*>(row0 + D), make_float2(m0, l0));
                __stcg(reinterpret_cast<float2*>(row1 + D), make_float2(m1, l1));
            }
            __threadfence();
            asm volatile("bar.sync 1, %0;" ::"r"(compute_threads) : "memory");
            if (threadIdx.x == 0) fa2fold::store_release(&counters[1 + u], item.piece + 1);
            return;
        }
    }
    // The unit's last piece: normalize, rotate back and gate, rows through shared memory two warps at a time (named
    // barrier 1: the query-head warps only; the producers have returned).
    asm volatile("bar.sync 1, %0;" ::"r"(compute_threads) : "memory");
    const float inv0 = l0 > 0.0f ? 1.0f / l0 : 0.0f, inv1 = l1 > 0.0f ? 1.0f / l1 : 0.0f;
    float* rowsbuf = reinterpret_cast<float*>(kv);  // 16 x 256 FP32 = 16 KB per warp
    for (unsigned pass = 0; pass < (group + 1) / 2; pass++) {
        if (warp / 2 == pass) {
            float* buf = rowsbuf + (warp & 1u) * 16 * D;
            for (int j = 0; j < 32; j++) {
                const unsigned col = j * 8 + 2 * tig;
                buf[g * D + col] = o[j][0] * inv0; buf[g * D + col + 1] = o[j][1] * inv0;
                buf[(g + 8) * D + col] = o[j][2] * inv1; buf[(g + 8) * D + col + 1] = o[j][3] * inv1;
            }
            __syncwarp();
            for (unsigned r = 0; r < 16; r++) {
                const unsigned row = first + r;
                float values[8];
                for (int d = 0; d < 8; d++) values[d] = buf[r * D + lane + d * 32];
                Kv::rotate(values, lane);
                if (row < rows) {
                    for (int d = 0; d < 8; d++) {
                        const unsigned col = head * D + lane + d * 32;
                        const float gate = __bfloat162float(gateValue[(unsigned long long)row * width + col]);
                        output[(unsigned long long)row * queryHeads * D + col] = __float2bfloat16_rn(values[d] / (1.0f + expf(-gate)));
                    }
                }
            }
        }
        asm volatile("bar.sync 1, %0;" ::"r"(compute_threads) : "memory");
    }
}

// Zeroes the counters of a fold over `units` units (one thread per counter).
extern "C" __global__ void euhedral_attention_prefill_fold_reset(unsigned* counters, unsigned units) {
    euhedral_pdl_begin();
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i <= units) counters[i] = 0u;
}

#define EUHEDRAL_ATTENTION_PREFILL_FOLD(name, Kv)                                                                      \
    extern "C" __global__ __launch_bounds__(256, 1) void name(const __nv_bfloat16* queryKey,                           \
            const __nv_bfloat16* gateValue, const unsigned char* const* keyPages,                                      \
            const unsigned char* const* valuePages, __nv_bfloat16* output, unsigned char* state, unsigned rows,       \
            unsigned queryHeads, unsigned keyHeads, unsigned cacheLength, unsigned long long start) {                 \
        euhedral_pdl_begin();                                                                                          \
        attention_prefill_fold<Kv>(queryKey, gateValue, keyPages, valuePages, output, state, rows, queryHeads,        \
                keyHeads, cacheLength, start);                                                                         \
    }
EUHEDRAL_ATTENTION_PREFILL_FOLD(euhedral_attention_prefill_fold_nvfp4, Nvfp4Kv)
EUHEDRAL_ATTENTION_PREFILL_FOLD(euhedral_attention_prefill_fold_bf16, Bf16Kv)
EUHEDRAL_ATTENTION_PREFILL_FOLD(euhedral_attention_prefill_fold_fp8, Fp8Kv)
