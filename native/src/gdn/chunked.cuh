#pragma once
// Chunked Gated DeltaNet prompt recurrence: the per-chunk control blocks and the tensor-core chunk recurrence.
#include "reductions.cuh"

/// Rows of one chunk. A launch's chunk grid starts at its first row.
#define QWEN_GDN_CHUNK_ROWS 16
/// Most value heads that share one key head: one solving warp per value head.
#define QWEN_GDN_CHUNK_MAX_GROUP 8

/// The control block of one (chunk, value head), 16-byte aligned, BF16 terms as raw 16-bit patterns.
/// `t[term]` and `m[term]` are the row-major 16 x 16 matrices T = (I + L)^-1 diag(beta) and M, term 0 the BF16
/// rounding of each entry, each later term the BF16 rounding of what the earlier terms leave. `pa[i]` is
/// through_i * c_i, `ha[i]` is outputScale * through_i * d_i, `zc[i]` is after_i * c_i, `decay` is through_15.
/// `reserved` is zero.
struct __align__(16) GdnChunkControl {
    unsigned short t[3][256];
    unsigned short m[3][256];
    float pa[16];
    float ha[16];
    float zc[16];
    float decay;
    float reserved[15];
};
static_assert(sizeof(GdnChunkControl) == 3328, "GdnChunkControl is 3,328 bytes");

/// D = A B + D on one m16n8k16 BF16 tensor-core tile; `a` holds the four A registers, `b0`, `b1` the two B registers.
static __device__ __forceinline__ void gdn_chunk_mma(float* d, const unsigned* a, unsigned b0, unsigned b1) {
    asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
            "{%0,%1,%2,%3};\n"
            : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

/// Stores the three BF16 terms of `value` at `index` of `term[0..2]`.
static __device__ __forceinline__ void gdn_chunk_store_terms(unsigned short (*term)[256], uint32_t index, float value) {
#pragma unroll
    for (int n = 0; n < 3; n++) {
        const __nv_bfloat16 part = __float2bfloat16_rn(value);
        term[n][index] = __bfloat16_as_ushort(part);
        value = value - __bfloat162float(part);
    }
}

/// Builds the control blocks of a launch of `rows` rows. `convolved` is the launch's BF16 rows
/// `[row][q: keyHeads x 128 | k: keyHeads x 128 | v: valueHeads x 128]`, `alpha` and `beta` are FP32
/// `[row][valueHead]`, and block (chunk, valueHead) of `control` is at `chunk * valueHeads + valueHead` for
/// `chunk < ceil(rows / 16)`. Rows of the last chunk past `rows` act as q = k = v = 0, alpha = 1, beta = 0, so
/// the chunk's T and M have no entry in a padding row or column, and decay, after and the outputs of its real rows
/// are those of the real rows alone. Every control field is written; no result depends on the state or on
/// another block.
/// Launch: grid `ceil(rows / 16) * keyHeads`, 256 threads, no dynamic shared memory. Requires keyHeads and valueHeads
/// non-zero, valueHeads a multiple of keyHeads with a quotient of at most 8, and 128-element key and value heads;
/// a launch that breaks this returns without writing.
extern "C" __global__ __launch_bounds__(256) void euhedral_gdn_chunk_prepare_bf16(
        const __nv_bfloat16* convolved, const float* alpha, const float* beta, GdnChunkControl* control,
        uint32_t rows, uint32_t keyHeads, uint32_t valueHeads, float outputScale) {
    if (blockDim.x != 256 || keyHeads == 0 || valueHeads % keyHeads != 0
            || valueHeads / keyHeads > QWEN_GDN_CHUNK_MAX_GROUP) return;
    const uint32_t chunk = blockIdx.x / keyHeads, keyHead = blockIdx.x % keyHeads;
    const uint32_t i = threadIdx.x >> 4, j = threadIdx.x & 15;
    const uint32_t row0 = chunk * QWEN_GDN_CHUNK_ROWS;
    if (row0 >= rows) return;
    const uint32_t valid = rows - row0 < QWEN_GDN_CHUNK_ROWS ? rows - row0 : QWEN_GDN_CHUNK_ROWS;
    const uint64_t width = 2 * static_cast<uint64_t>(keyHeads) * 128 + static_cast<uint64_t>(valueHeads) * 128;
    const uint32_t qBase = keyHead * 128, kBase = keyHeads * 128 + keyHead * 128;
    const uint32_t group = valueHeads / keyHeads;
    __shared__ __align__(16) unsigned short sK[16][128], sQ[16][128];
    __shared__ float sG[16][16], sN[16][16], sL[8][16][16], sC[16], sD[16], sAlpha[8][16], sBeta[8][16];

    // Stage: the chunk's key and query rows of this key head, and its value heads' alpha and beta.
    {
        uint4 keyPiece = make_uint4(0, 0, 0, 0), queryPiece = keyPiece;
        if (i < valid) {
            const uint64_t rowOffset = static_cast<uint64_t>(row0 + i) * width;
            keyPiece = *reinterpret_cast<const uint4*>(convolved + rowOffset + kBase + j * 8);
            queryPiece = *reinterpret_cast<const uint4*>(convolved + rowOffset + qBase + j * 8);
        }
        *reinterpret_cast<uint4*>(sK[i] + j * 8) = keyPiece;
        *reinterpret_cast<uint4*>(sQ[i] + j * 8) = queryPiece;
        if (j < group) {
            const uint64_t index = static_cast<uint64_t>(row0 + i) * valueHeads + keyHead * group + j;
            sAlpha[j][i] = i < valid ? alpha[index] : 1.0f;
            sBeta[j][i] = i < valid ? beta[index] : 0.0f;
        }
    }
    __syncthreads();

    // Gram matrices K K^T, Q K^T and Q Q^T, one warp each, with the key and query scales from their diagonals.
    const uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    if (warp < 3) {
        float c[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
        const unsigned short (*left)[128] = warp == 0 ? sK : sQ;
        const unsigned short (*right)[128] = warp == 2 ? sQ : sK;
#pragma unroll
        for (int step = 0; step < 8; step++) {
            unsigned a[4];
            a[0] = *reinterpret_cast<const unsigned*>(left[g] + 16 * step + 2 * t);
            a[1] = *reinterpret_cast<const unsigned*>(left[g + 8] + 16 * step + 2 * t);
            a[2] = *reinterpret_cast<const unsigned*>(left[g] + 16 * step + 2 * t + 8);
            a[3] = *reinterpret_cast<const unsigned*>(left[g + 8] + 16 * step + 2 * t + 8);
#pragma unroll
            for (int nu = 0; nu < 2; nu++) {
                const unsigned* b = reinterpret_cast<const unsigned*>(right[8 * nu + g] + 16 * step + 2 * t);
                gdn_chunk_mma(c[nu], a, b[0], b[4]);
            }
        }
#pragma unroll
        for (int nu = 0; nu < 2; nu++)
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const uint32_t row = g + 8 * (e >> 1), column = 8 * nu + 2 * t + (e & 1);
                if (warp == 0) {
                    sG[row][column] = c[nu][e];
                    if (row == column) sC[row] = rsqrtf(c[nu][e] + 1.0e-6f);
                } else if (warp == 1) {
                    sN[row][column] = c[nu][e];
                } else if (row == column) {
                    sD[row] = rsqrtf(c[nu][e] + 1.0e-6f);
                }
            }
    }
    __syncthreads();

    // Elements: thread (i, j) builds L and M at (i, j) and, in column 0, the row's scalars, per value head.
    for (uint32_t member = 0; member < group; member++) {
        GdnChunkControl* block = control + static_cast<uint64_t>(chunk) * valueHeads + keyHead * group + member;
        float decayFromJ = 1.0f;
        for (uint32_t l = j + 1; l <= i; l++) decayFromJ = __fmul_rn(decayFromJ, sAlpha[member][l]);
        float lower = 0.0f;
        if (j < i) {
            lower = __fmul_rn(__fmul_rn(__fmul_rn(__fmul_rn(sBeta[member][i], decayFromJ), sC[i]), sC[j]), sG[i][j]);
        }
        sL[member][i][j] = lower;
        float mixed = 0.0f;
        if (j <= i) {
            mixed = __fmul_rn(__fmul_rn(__fmul_rn(__fmul_rn(outputScale, decayFromJ), sD[i]), sC[j]), sN[i][j]);
        }
        gdn_chunk_store_terms(block->m, i * 16 + j, mixed);
        if (j == 0) {
            float through = 1.0f, after = 1.0f;
            for (uint32_t l = 0; l <= i; l++) through = __fmul_rn(through, sAlpha[member][l]);
            for (uint32_t l = i + 1; l < 16; l++) after = __fmul_rn(after, sAlpha[member][l]);
            block->pa[i] = __fmul_rn(through, sC[i]);
            block->ha[i] = __fmul_rn(__fmul_rn(outputScale, through), sD[i]);
            block->zc[i] = __fmul_rn(after, sC[i]);
            if (i == 15) {
                block->decay = through;
#pragma unroll
                for (int e = 0; e < 15; e++) block->reserved[e] = 0.0f;
            }
        }
    }
    __syncthreads();

    // Solve: lane j of warp `member` forward-substitutes column j of T = (I + L)^-1 diag(beta). The rows above the
    // diagonal come out zero, so every lane runs the same 120 FMAs.
    if (warp < group && lane < 16) {
        GdnChunkControl* block = control + static_cast<uint64_t>(chunk) * valueHeads + keyHead * group + warp;
        float column[16];
#pragma unroll
        for (int r = 0; r < 16; r++) {
            float x = static_cast<uint32_t>(r) == lane ? sBeta[warp][r] : 0.0f;
#pragma unroll
            for (int m = 0; m < r; m++) x = __fmaf_rn(-sL[warp][r][m], column[m], x);
            column[r] = x;
            gdn_chunk_store_terms(block->t, r * 16 + lane, x);
        }
    }
}

/// The BF16 pair (`low` in the low 16 bits) of two floats, each rounded to nearest even.
static __device__ __forceinline__ unsigned gdn_chunk_pack(float low, float high) {
    return static_cast<unsigned>(__bfloat16_as_ushort(__float2bfloat16_rn(low)))
            | (static_cast<unsigned>(__bfloat16_as_ushort(__float2bfloat16_rn(high))) << 16);
}

/// What the BF16 rounding of `x` leaves of it (exact in FP32).
static __device__ __forceinline__ float gdn_chunk_remainder(float x) {
    return x - __bfloat162float(__float2bfloat16_rn(x));
}

/// The A fragments of the 16 x 16 FP32 matrix held as accumulator tiles `left` (columns 0 to 7) and `right`
/// (columns 8 to 15): `a[term]` is the BF16 term `term` of every element, with no data movement between lanes.
template <int TERMS>
static __device__ __forceinline__ void gdn_chunk_split(const float* left, const float* right, unsigned a[][4]) {
    float l[4] = {left[0], left[1], left[2], left[3]};
    float r[4] = {right[0], right[1], right[2], right[3]};
#pragma unroll
    for (int term = 0; term < TERMS; term++) {
        a[term][0] = gdn_chunk_pack(l[0], l[1]);
        a[term][1] = gdn_chunk_pack(l[2], l[3]);
        a[term][2] = gdn_chunk_pack(r[0], r[1]);
        a[term][3] = gdn_chunk_pack(r[2], r[3]);
        if (term + 1 < TERMS) {
#pragma unroll
            for (int e = 0; e < 4; e++) {
                l[e] = gdn_chunk_remainder(l[e]);
                r[e] = gdn_chunk_remainder(r[e]);
            }
        }
    }
}

static __device__ __forceinline__ void gdn_chunk_copy16(void* shared, const void* global) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
            :: "r"(static_cast<unsigned>(__cvta_generic_to_shared(shared))), "l"(global) : "memory");
}

static __device__ __forceinline__ void gdn_chunk_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }

template <int PENDING>
static __device__ __forceinline__ void gdn_chunk_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(PENDING) : "memory");
}

/// c[nu] += A B for the 16 x 16 matrix `b[term][row * 16 + column]` of BF16 terms: B column `8 nu + g` holds
/// destination row `8 nu + g`, its k index the source row. Over the products whose A and B term indices sum to
/// less than TERMS, those with the larger sum first.
template <int TERMS>
static __device__ __forceinline__ void gdn_chunk_small(
        float c[2][4], const unsigned a[][4], const unsigned short (*b)[256], uint32_t g, uint32_t t) {
#pragma unroll
    for (int total = TERMS - 1; total >= 0; total--)
#pragma unroll
        for (int bt = total; bt >= 0; bt--)
#pragma unroll
            for (int nu = 0; nu < 2; nu++) {
                const unsigned* br = reinterpret_cast<const unsigned*>(b[bt] + (8 * nu + g) * 16 + 2 * t);
                gdn_chunk_mma(c[nu], a[total - bt], br[0], br[4]);
            }
}

/// One stage of the recurrence's double buffer: a chunk's key and query rows of the block's key head, and the
/// control block of the block's value head.
struct GdnChunkStage {
    unsigned short k[16][128];
    unsigned short q[16][128];
    GdnChunkControl control;
};

/// Bytes of dynamic shared memory of `euhedral_gdn_chunk_recurrence_bf16` launched with `warps` warps per block.
#define QWEN_GDN_CHUNK_STAGE_BYTES(warps) (sizeof(GdnChunkStage) + 512 * (warps))
#define QWEN_GDN_CHUNK_SHARED_BYTES(warps) (2 * QWEN_GDN_CHUNK_STAGE_BYTES(warps))
static_assert(QWEN_GDN_CHUNK_SHARED_BYTES(8) == 31232, "the catalog's dynamic shared memory of the recurrence");

/// The recurrence body. TP, TH: BF16 terms of the state in the prediction and the history products; TX: terms of R
/// and T in W = T R; TM: terms of W and M in the outputs; TU: terms of the scaled W in the state update.
template <int TP, int TH, int TX, int TM, int TU>
static __device__ __forceinline__ void gdn_chunk_recurrence(
        const __nv_bfloat16* convolved, const GdnChunkControl* control, float* state, __nv_bfloat16* output,
        uint32_t rows, uint32_t keyHeads, uint32_t valueHeads) {
    extern __shared__ __align__(16) unsigned char pool[];
    const uint32_t warps = blockDim.x / 32, inBlock = threadIdx.x / 32;
    const uint32_t warp = blockIdx.x * warps + inBlock;
    const uint32_t lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const uint32_t valueHead = warp / 8, tile = warp % 8;
    const uint32_t keyHead = valueHead / (valueHeads / keyHeads);
    const uint64_t width = 2 * static_cast<uint64_t>(keyHeads) * 128 + static_cast<uint64_t>(valueHeads) * 128;
    const uint32_t qBase = keyHead * 128, kBase = keyHeads * 128 + keyHead * 128;
    const uint32_t vBase = 2 * keyHeads * 128 + valueHead * 128 + 16 * tile;
    const size_t stageBytes = QWEN_GDN_CHUNK_STAGE_BYTES(warps);
    const uint32_t pieces = 512 + sizeof(GdnChunkControl) / 16;
    float* s = state + (static_cast<uint64_t>(valueHead) * 128 + 16 * tile) * 128;

    // The warp's state slice stays in these accumulator tiles for the whole launch.
    float acc[16][4];
#pragma unroll
    for (int tau = 0; tau < 16; tau++) {
        const float2 x = *reinterpret_cast<const float2*>(s + static_cast<uint64_t>(g) * 128 + 8 * tau + 2 * t);
        const float2 y = *reinterpret_cast<const float2*>(s + static_cast<uint64_t>(g + 8) * 128 + 8 * tau + 2 * t);
        acc[tau][0] = x.x;
        acc[tau][1] = x.y;
        acc[tau][2] = y.x;
        acc[tau][3] = y.y;
    }
    const uint32_t chunks = (rows + 15) / 16;

    // Fills stage `chunk & 1` with the chunk's rows and control block; rows past the launch's end are zero.
    auto issue = [&](uint32_t chunk) {
        const uint32_t row0 = chunk * 16;
        const uint32_t valid = rows - row0 < 16 ? rows - row0 : 16;
        const __nv_bfloat16* base = convolved + static_cast<uint64_t>(row0) * width;
        unsigned char* at = pool + (chunk & 1) * stageBytes;
        GdnChunkStage* stage = reinterpret_cast<GdnChunkStage*>(at);
        const unsigned char* block =
                reinterpret_cast<const unsigned char*>(control + static_cast<uint64_t>(chunk) * valueHeads + valueHead);
        for (uint32_t piece = threadIdx.x; piece < pieces; piece += blockDim.x) {
            if (piece < 512) {
                const uint32_t row = (piece & 255) >> 4, part = piece & 15, isQuery = piece >> 8;
                unsigned short* destination = (isQuery ? stage->q[row] : stage->k[row]) + part * 8;
                if (row < valid) {
                    gdn_chunk_copy16(destination, base + row * width + (isQuery ? qBase : kBase) + part * 8);
                } else {
                    *reinterpret_cast<uint4*>(destination) = make_uint4(0, 0, 0, 0);
                }
            } else {
                gdn_chunk_copy16(reinterpret_cast<unsigned char*>(&stage->control) + 16 * (piece - 512),
                                 block + 16 * (piece - 512));
            }
        }
        unsigned short* values = reinterpret_cast<unsigned short*>(at + sizeof(GdnChunkStage) + 512 * inBlock)
                + (lane >> 1) * 16 + (lane & 1) * 8;
        if ((lane >> 1) < valid) {
            gdn_chunk_copy16(values, base + (lane >> 1) * width + vBase + (lane & 1) * 8);
        } else {
            *reinterpret_cast<uint4*>(values) = make_uint4(0, 0, 0, 0);
        }
        gdn_chunk_commit();
    };

    issue(0);
    for (uint32_t chunk = 0; chunk < chunks; chunk++) {
        const uint32_t row0 = chunk * 16;
        const uint32_t valid = rows - row0 < 16 ? rows - row0 : 16;
        if (warps > 1) __syncthreads(); else __syncwarp();
        if (chunk + 1 < chunks) {
            issue(chunk + 1);
            gdn_chunk_wait<1>();
        } else {
            gdn_chunk_wait<0>();
        }
        if (warps > 1) __syncthreads(); else __syncwarp();
        const unsigned char* at = pool + (chunk & 1) * stageBytes;
        const GdnChunkStage* stage = reinterpret_cast<const GdnChunkStage*>(at);
        const GdnChunkControl* ctl = &stage->control;
        const unsigned short* sv = reinterpret_cast<const unsigned short*>(at + sizeof(GdnChunkStage) + 512 * inBlock);

        // A. P^T = S K^T and H^T = S Q^T, accumulated per term and summed smallest term first.
        constexpr int TS = TP > TH ? TP : TH;
        float p[TP][2][4], h[TH][2][4];
#pragma unroll
        for (int nu = 0; nu < 2; nu++)
#pragma unroll
            for (int e = 0; e < 4; e++) {
#pragma unroll
                for (int term = 0; term < TP; term++) p[term][nu][e] = 0.0f;
#pragma unroll
                for (int term = 0; term < TH; term++) h[term][nu][e] = 0.0f;
            }
#pragma unroll
        for (int step = 0; step < 8; step++) {
            unsigned a[TS][4];
            gdn_chunk_split<TS>(acc[2 * step], acc[2 * step + 1], a);
#pragma unroll
            for (int nu = 0; nu < 2; nu++) {
                const uint32_t i = 8 * nu + g;
                const unsigned* kr = reinterpret_cast<const unsigned*>(stage->k[i] + 16 * step + 2 * t);
                const unsigned* qr = reinterpret_cast<const unsigned*>(stage->q[i] + 16 * step + 2 * t);
                const unsigned kb0 = kr[0], kb1 = kr[4], qb0 = qr[0], qb1 = qr[4];
#pragma unroll
                for (int term = 0; term < TP; term++) gdn_chunk_mma(p[term][nu], a[term], kb0, kb1);
#pragma unroll
                for (int term = 0; term < TH; term++) gdn_chunk_mma(h[term][nu], a[term], qb0, qb1);
            }
        }
        float pt[2][4], ht[2][4];
#pragma unroll
        for (int nu = 0; nu < 2; nu++)
#pragma unroll
            for (int e = 0; e < 4; e++) {
                float x = p[TP - 1][nu][e];
#pragma unroll
                for (int term = TP - 2; term >= 0; term--) x = x + p[term][nu][e];
                pt[nu][e] = x;
                float y = h[TH - 1][nu][e];
#pragma unroll
                for (int term = TH - 2; term >= 0; term--) y = y + h[term][nu][e];
                ht[nu][e] = y;
            }

        // B. Residual R = V - diag(pa) P.
        float r[2][4], haRow[2][2], zcRow[2][2];
#pragma unroll
        for (int nu = 0; nu < 2; nu++)
#pragma unroll
            for (int c = 0; c < 2; c++) {
                const uint32_t i = 8 * nu + 2 * t + c;
                const float pa = ctl->pa[i];
                haRow[nu][c] = ctl->ha[i];
                zcRow[nu][c] = ctl->zc[i];
#pragma unroll
                for (int half = 0; half < 2; half++) {
                    const uint32_t n = g + 8 * half;
                    const float v = __bfloat162float(__ushort_as_bfloat16(sv[i * 16 + n]));
                    r[nu][2 * half + c] = __fmaf_rn(-pa, pt[nu][2 * half + c], v);
                }
            }

        // C. W^T = R^T T^T.
        unsigned ra[TX][4];
        gdn_chunk_split<TX>(r[0], r[1], ra);
        float w[2][4];
#pragma unroll
        for (int nu = 0; nu < 2; nu++)
#pragma unroll
            for (int e = 0; e < 4; e++) w[nu][e] = 0.0f;
        gdn_chunk_small<TX>(w, ra, ctl->t, g, t);

        // D. Outputs o = ha H + M W; padding rows write nothing.
        unsigned wa[TM][4];
        gdn_chunk_split<TM>(w[0], w[1], wa);
        float o[2][4];
#pragma unroll
        for (int nu = 0; nu < 2; nu++)
#pragma unroll
            for (int e = 0; e < 4; e++) o[nu][e] = 0.0f;
        gdn_chunk_small<TM>(o, wa, ctl->m, g, t);
#pragma unroll
        for (int nu = 0; nu < 2; nu++)
#pragma unroll
            for (int c = 0; c < 2; c++) {
                const uint32_t row = 8 * nu + 2 * t + c;
#pragma unroll
                for (int half = 0; half < 2; half++) {
                    const uint32_t n = g + 8 * half;
                    const float value = __fmaf_rn(haRow[nu][c], ht[nu][2 * half + c], o[nu][2 * half + c]);
                    if (row < valid) {
                        output[static_cast<uint64_t>(row0 + row) * valueHeads * 128 + valueHead * 128 + 16 * tile + n] =
                                __float2bfloat16_rn(value);
                    }
                }
            }

        // E. State update S = decay S + sum_j (zc_j w_j) k_j^T, four tiles at a time.
        float wz[2][4];
#pragma unroll
        for (int nu = 0; nu < 2; nu++)
#pragma unroll
            for (int e = 0; e < 4; e++) wz[nu][e] = __fmul_rn(w[nu][e], zcRow[nu][e & 1]);
        unsigned za[TU][4];
        gdn_chunk_split<TU>(wz[0], wz[1], za);
        const float decay = ctl->decay;
#pragma unroll
        for (int group = 0; group < 4; group++) {
            unsigned b0[4], b1[4];
#pragma unroll
            for (int member = 0; member < 4; member++) {
                const int tau = 4 * group + member;
                const uint32_t key = 8 * tau + g;
                b0[member] = static_cast<unsigned>(stage->k[2 * t][key])
                        | (static_cast<unsigned>(stage->k[2 * t + 1][key]) << 16);
                b1[member] = static_cast<unsigned>(stage->k[2 * t + 8][key])
                        | (static_cast<unsigned>(stage->k[2 * t + 9][key]) << 16);
#pragma unroll
                for (int e = 0; e < 4; e++) acc[tau][e] = __fmul_rn(acc[tau][e], decay);
            }
#pragma unroll
            for (int term = TU - 1; term >= 0; term--)
#pragma unroll
                for (int member = 0; member < 4; member++)
                    gdn_chunk_mma(acc[4 * group + member], za[term], b0[member], b1[member]);
        }
    }
#pragma unroll
    for (int tau = 0; tau < 16; tau++) {
        *reinterpret_cast<float2*>(s + static_cast<uint64_t>(g) * 128 + 8 * tau + 2 * t) =
                make_float2(acc[tau][0], acc[tau][1]);
        *reinterpret_cast<float2*>(s + static_cast<uint64_t>(g + 8) * 128 + 8 * tau + 2 * t) =
                make_float2(acc[tau][2], acc[tau][3]);
    }
}

/// Advances the GDN state of a launch of `rows` rows chunk by chunk on tensor cores. `convolved`, `rows` and the
/// buffers are those of `euhedral_gdn_chunk_prepare_bf16`, whose `control` for the same launch it reads; `state` is
/// FP32 `[valueHead][valueColumn][key]`, read once at the start and written once at the end; `output` is BF16
/// `[row][valueHead * 128 + column]`. Warp `w` of the grid owns value head `w / 8` and its columns
/// `16 (w % 8) .. + 15` over all 128 keys; no value depends on the block size or on which warp ran, only on the
/// state, the rows and the control blocks, so the same rows give the same bits under any launch cut on the 16-row
/// chunk grid. Output rows are written only for real rows. `convolved` and `control` are 16-byte aligned and
/// `state` is 8-byte aligned.
/// Launch: grid `valueHeads * 8 / W` blocks (one warp per value head and 16-column tile), block `32 W` threads
/// with `W` in {1, 2, 4, 8}, dynamic shared memory
/// `QWEN_GDN_CHUNK_SHARED_BYTES(W)`. Requires rows > 0, keyHeads non-zero and valueHeads a multiple of keyHeads;
/// a launch that breaks this returns without writing.
extern "C" __global__ void euhedral_gdn_chunk_recurrence_bf16(
        const __nv_bfloat16* convolved, const GdnChunkControl* control, float* state, __nv_bfloat16* output,
        uint32_t rows, uint32_t keyHeads, uint32_t valueHeads) {
    const uint32_t warps = blockDim.x / 32;
    if (rows == 0 || keyHeads == 0 || valueHeads % keyHeads != 0 || blockDim.x % 32 != 0 || warps == 0 || warps > 8
            || 8 % warps != 0 || blockIdx.x * warps >= valueHeads * 8) return;
    gdn_chunk_recurrence<3, 3, 3, 3, 3>(convolved, control, state, output, rows, keyHeads, valueHeads);
}
