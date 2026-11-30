#pragma once
// Chunked Gated DeltaNet prompt recurrence, first kernel: the per-chunk control blocks.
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
