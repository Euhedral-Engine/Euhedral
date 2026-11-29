#pragma once
// KV cache append: BF16 K/V rows into NVFP4, FP8 or BF16 cache pages.
#include "nvfp4_kv.cuh"
#include "bf16_kv.cuh"
#include "fp8_kv.cuh"
#include "reductions.cuh"
#include "common/pdl.cuh"

// Four warp-owned rows per CTA. Page-table entries point to token-major pages;
// each head row has 128 packed-code bytes followed by 16 E4M3 scale bytes.
extern "C" __global__ __launch_bounds__(128) void euhedral_attention_kv_append_nvfp4(
        const __nv_bfloat16* queryKey, const __nv_bfloat16* gateValue,
        unsigned char* const* keyPages, unsigned char* const* valuePages,
        unsigned int rows, unsigned int queryWidth, unsigned int keyValueWidth,
        const unsigned long long* startPosition) {
    euhedral_pdl_begin();
    const unsigned int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const unsigned int heads = keyValueWidth / 256;
    const unsigned int rowHead = blockIdx.x * 4 + warp;
    if (rowHead >= rows * heads) return;
    const unsigned int row = rowHead / heads, head = rowHead % heads;
    const unsigned long long position = *startPosition + row;
    const unsigned long long source = (unsigned long long)row * (queryWidth + keyValueWidth)
            + queryWidth + head * 256;
    const unsigned int offset = ((position % 256) * heads + head) * 144;
    unsigned char* key = keyPages[position / 256] + offset;
    unsigned char* value = valuePages[position / 256] + offset;
    __shared__ float scratch[4][256];
    nvfp4kv::quantize_row(queryKey + source, key, key + 128, scratch[warp], lane);
    nvfp4kv::quantize_row(gateValue + source, value, value + 128, scratch[warp], lane);
}

// KV cache append into BF16 pages: each warp copies one head row of K and of V as computed, 16 bytes per lane.
extern "C" __global__ __launch_bounds__(128) void euhedral_attention_kv_append_bf16(
        const __nv_bfloat16* queryKey, const __nv_bfloat16* gateValue,
        unsigned char* const* keyPages, unsigned char* const* valuePages,
        unsigned int rows, unsigned int queryWidth, unsigned int keyValueWidth,
        const unsigned long long* startPosition) {
    euhedral_pdl_begin();
    const unsigned int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const unsigned int heads = keyValueWidth / 256;
    const unsigned int rowHead = blockIdx.x * 4 + warp;
    if (rowHead >= rows * heads) return;
    const unsigned int row = rowHead / heads, head = rowHead % heads;
    const unsigned long long position = *startPosition + row;
    const unsigned long long source = (unsigned long long)row * (queryWidth + keyValueWidth)
            + queryWidth + head * 256;
    const unsigned int offset = ((position % 256) * heads + head) * bf16kv::kRowBytes;
    reinterpret_cast<uint4*>(keyPages[position / 256] + offset)[lane] = reinterpret_cast<const uint4*>(queryKey + source)[lane];
    reinterpret_cast<uint4*>(valuePages[position / 256] + offset)[lane] = reinterpret_cast<const uint4*>(gateValue + source)[lane];
}

// KV cache append into FP8 pages: each warp quantizes one head row of K and of V (fp8kv::quantize_row), eight values per
// lane.
extern "C" __global__ __launch_bounds__(128) void euhedral_attention_kv_append_fp8(
        const __nv_bfloat16* queryKey, const __nv_bfloat16* gateValue,
        unsigned char* const* keyPages, unsigned char* const* valuePages,
        unsigned int rows, unsigned int queryWidth, unsigned int keyValueWidth,
        const unsigned long long* startPosition) {
    euhedral_pdl_begin();
    const unsigned int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const unsigned int heads = keyValueWidth / 256;
    const unsigned int rowHead = blockIdx.x * 4 + warp;
    if (rowHead >= rows * heads) return;
    const unsigned int row = rowHead / heads, head = rowHead % heads;
    const unsigned long long position = *startPosition + row;
    const unsigned long long source = (unsigned long long)row * (queryWidth + keyValueWidth)
            + queryWidth + head * 256;
    const unsigned int offset = ((position % 256) * heads + head) * fp8kv::kRowBytes;
    fp8kv::quantize_row(queryKey + source, keyPages[position / 256] + offset, lane);
    fp8kv::quantize_row(gateValue + source, valuePages[position / 256] + offset, lane);
}
