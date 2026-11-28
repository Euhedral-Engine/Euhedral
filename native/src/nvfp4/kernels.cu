#include "nvfp4.cuh"

// NVFP4 decode kernels (nvfp4.cuh), BF16 tensor cores with FP32 accumulation. Prefill runs on native FP4 tensor cores
// (nvfp4_native/kernels.cu); the scalar numerical reference lives in reference/kernels.cu.

// 1 to 8 token rows (nvfp4.cuh decode_rows), each bit for bit the one-row call on that row. Two tiles, chosen
// by shape: _w8 (16 rows per CTA, 8 warps) for in_features up to 5120, _w4 (16 rows per CTA, 4 warps) above. _w4r2 is
// the _w4 tile with 32 rows per CTA (half the CTAs, for devices with few multiprocessors); a row's result is the same
// bit for bit in both.
// Chunks in flight per warp of the _w4 tile (nvfp4.cuh depth): one row is fastest unpipelined, more rows need the loads
// ahead of the arithmetic.
#define EUHEDRAL_NVFP4_W4_DEPTH(M) ((M) == 1 ? 0 : 2)
#define EUHEDRAL_NVFP4_DECODE_ROWS(M)                                                                       \
    extern "C" __global__ __launch_bounds__(256) void euhedral_nvfp4_decode_rows##M##_w8(                   \
            const unsigned short* input, const unsigned char* weights, unsigned short* output,              \
            unsigned int in_features, unsigned int out_features) {                                          \
        nvfp4::decode_rows<M, false, 1, 8>(input, weights, output, in_features, out_features);              \
    }                                                                                                       \
    extern "C" __global__ __launch_bounds__(256) void euhedral_nvfp4_decode_rows##M##_w8_sd4(               \
            const unsigned short* input, const unsigned char* weights, unsigned short* output,              \
            unsigned int in_features, unsigned int out_features) {                                          \
        nvfp4::decode_rows<M, true, 1, 8>(input, weights, output, in_features, out_features);               \
    }                                                                                                       \
    extern "C" __global__ __launch_bounds__(128) void euhedral_nvfp4_decode_rows##M##_w4(                   \
            const unsigned short* input, const unsigned char* weights, unsigned short* output,              \
            unsigned int in_features, unsigned int out_features) {                                          \
        nvfp4::decode_rows<M, false, 1, 4, EUHEDRAL_NVFP4_W4_DEPTH(M)>(                                     \
                input, weights, output, in_features, out_features);                                         \
    }                                                                                                       \
    extern "C" __global__ __launch_bounds__(128) void euhedral_nvfp4_decode_rows##M##_w4_sd4(               \
            const unsigned short* input, const unsigned char* weights, unsigned short* output,              \
            unsigned int in_features, unsigned int out_features) {                                          \
        nvfp4::decode_rows<M, true, 1, 4, EUHEDRAL_NVFP4_W4_DEPTH(M)>(                                      \
                input, weights, output, in_features, out_features);                                         \
    }                                                                                                       \
    extern "C" __global__ __launch_bounds__(128) void euhedral_nvfp4_decode_rows##M##_w4r2(                 \
            const unsigned short* input, const unsigned char* weights, unsigned short* output,              \
            unsigned int in_features, unsigned int out_features) {                                          \
        nvfp4::decode_rows<M, false, 2, 4>(input, weights, output, in_features, out_features);              \
    }                                                                                                       \
    extern "C" __global__ __launch_bounds__(128) void euhedral_nvfp4_decode_rows##M##_w4r2_sd4(             \
            const unsigned short* input, const unsigned char* weights, unsigned short* output,              \
            unsigned int in_features, unsigned int out_features) {                                          \
        nvfp4::decode_rows<M, true, 2, 4>(input, weights, output, in_features, out_features);               \
    }
EUHEDRAL_NVFP4_DECODE_ROWS(1)
EUHEDRAL_NVFP4_DECODE_ROWS(2)
EUHEDRAL_NVFP4_DECODE_ROWS(3)
EUHEDRAL_NVFP4_DECODE_ROWS(4)
EUHEDRAL_NVFP4_DECODE_ROWS(5)
EUHEDRAL_NVFP4_DECODE_ROWS(6)
EUHEDRAL_NVFP4_DECODE_ROWS(7)
EUHEDRAL_NVFP4_DECODE_ROWS(8)

// 9 to 32 token rows (batched verification of several sequences): G groups of 8 rows share each weight fragment's
// dequantization; each row is bit for bit the one-row call on it. `rows` of the 8 G are real.
#define EUHEDRAL_NVFP4_DECODE_GROUPS(G)                                                                     \
    extern "C" __global__ __launch_bounds__(256) void euhedral_nvfp4_decode_groups##G##_w8(                 \
            const unsigned short* input, const unsigned char* weights, unsigned short* output,              \
            unsigned int in_features, unsigned int out_features, unsigned int rows) {                       \
        nvfp4::decode_row_groups<G, false, 1, 8>(input, weights, output, in_features, out_features, rows);  \
    }                                                                                                       \
    extern "C" __global__ __launch_bounds__(256) void euhedral_nvfp4_decode_groups##G##_w8_sd4(             \
            const unsigned short* input, const unsigned char* weights, unsigned short* output,              \
            unsigned int in_features, unsigned int out_features, unsigned int rows) {                       \
        nvfp4::decode_row_groups<G, true, 1, 8>(input, weights, output, in_features, out_features, rows);   \
    }                                                                                                       \
    extern "C" __global__ __launch_bounds__(128) void euhedral_nvfp4_decode_groups##G##_w4(                 \
            const unsigned short* input, const unsigned char* weights, unsigned short* output,              \
            unsigned int in_features, unsigned int out_features, unsigned int rows) {                       \
        nvfp4::decode_row_groups<G, false, 1, 4>(input, weights, output, in_features, out_features, rows);  \
    }                                                                                                       \
    extern "C" __global__ __launch_bounds__(128) void euhedral_nvfp4_decode_groups##G##_w4_sd4(             \
            const unsigned short* input, const unsigned char* weights, unsigned short* output,              \
            unsigned int in_features, unsigned int out_features, unsigned int rows) {                       \
        nvfp4::decode_row_groups<G, true, 1, 4>(input, weights, output, in_features, out_features, rows);   \
    }                                                                                                       \
    extern "C" __global__ __launch_bounds__(128) void euhedral_nvfp4_decode_groups##G##_w4r2(               \
            const unsigned short* input, const unsigned char* weights, unsigned short* output,              \
            unsigned int in_features, unsigned int out_features, unsigned int rows) {                       \
        nvfp4::decode_row_groups<G, false, 2, 4>(input, weights, output, in_features, out_features, rows);  \
    }                                                                                                       \
    extern "C" __global__ __launch_bounds__(128) void euhedral_nvfp4_decode_groups##G##_w4r2_sd4(           \
            const unsigned short* input, const unsigned char* weights, unsigned short* output,              \
            unsigned int in_features, unsigned int out_features, unsigned int rows) {                       \
        nvfp4::decode_row_groups<G, true, 2, 4>(input, weights, output, in_features, out_features, rows);   \
    }
EUHEDRAL_NVFP4_DECODE_GROUPS(2)
EUHEDRAL_NVFP4_DECODE_GROUPS(3)
EUHEDRAL_NVFP4_DECODE_GROUPS(4)
