#pragma once
#include "qwen4/linear.cuh"

namespace {
constexpr unsigned int rows_per_block = 64;
constexpr unsigned int k_per_tile = 32;
constexpr unsigned int vectors_per_row = k_per_tile / 8;
constexpr unsigned int vectors_per_tile = rows_per_block * vectors_per_row;

__device__ __forceinline__ void wait_for_inputs() {
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
}
}

namespace {
template<unsigned int Threads, unsigned int Stages>
__device__ __forceinline__ void stage_tiles(
        uint4* tiles, const unsigned short* input, unsigned int row_base, unsigned int rows,
        unsigned int k, unsigned int chunk) {
#pragma unroll
    for (unsigned int item = 0; item < Stages * vectors_per_tile / Threads; ++item) {
        const unsigned int vector = item * Threads + threadIdx.x;
        const unsigned int stage = vector / vectors_per_tile;
        const unsigned int tile_vector = vector % vectors_per_tile;
        const unsigned int row = row_base + tile_vector / vectors_per_row;
        const bool valid = row < rows && chunk + stage * k_per_tile < k;
        const auto* source = valid ? input + (unsigned long long)row * k + chunk
                                               + stage * k_per_tile + tile_vector % vectors_per_row * 8 : input;
        const auto destination = (unsigned int)__cvta_generic_to_shared(tiles + vector);
        const unsigned int source_bytes = valid ? sizeof(uint4) : 0u;
        asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;"
                     :: "r"(destination), "l"(source), "r"(source_bytes) : "memory");
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}

template<unsigned int Threads, unsigned int Stages>
__device__ __forceinline__ void linear_shared_tiles(
        const unsigned short* __restrict__ input, const unsigned short* __restrict__ weights,
        unsigned short* __restrict__ output, unsigned int rows, unsigned int k, unsigned int n) {
    __shared__ uint4 inputs[2][Stages][vectors_per_tile];
    constexpr unsigned int chunk_size = k_per_tile * Stages;
    constexpr unsigned int columns_per_block = Threads / 4;

    const unsigned int lane = threadIdx.x % 32;
    const unsigned int group = lane / 4;
    const unsigned int vector = lane % 4;
    const unsigned int first_column = blockIdx.x * columns_per_block + threadIdx.x / 32 * 8;
    const unsigned int first_row = blockIdx.y * rows_per_block;
    const auto* weight_row = weights + (unsigned long long)(first_column + group) * k;

    float acc[4][4] = {};
    unsigned int current = 0;
    stage_tiles<Threads, Stages>(inputs[current][0], input, first_row, rows, k, 0);
    wait_for_inputs();

    for (unsigned int chunk = 0; chunk < k; chunk += chunk_size) {
        const unsigned int next = current ^ 1u;
        const bool has_next = chunk + chunk_size < k;
        if (has_next) {
            stage_tiles<Threads, Stages>(inputs[next][0], input, first_row, rows, k, chunk + chunk_size);
        }

#pragma unroll
        for (unsigned int stage = 0; stage < Stages; ++stage) {
            const unsigned int k_offset = chunk + stage * k_per_tile;
            if (k_offset >= k) continue;
            const auto weight = __ldg(reinterpret_cast<const uint4*>(weight_row + k_offset + vector * 8));
#pragma unroll
            for (unsigned int tile = 0; tile < 4; ++tile) {
                const auto* tile_inputs =
                        inputs[current][stage] + (tile * 16 + group) * vectors_per_row + vector;
                const uint4 row0 = tile_inputs[0];
                const uint4 row8 = tile_inputs[8 * vectors_per_row];
                const unsigned int low[4] = {row0.x, row8.x, row0.y, row8.y};
                q4tc::mma_bf16(acc[tile], low, weight.x, weight.y);
                const unsigned int high[4] = {row0.z, row8.z, row0.w, row8.w};
                q4tc::mma_bf16(acc[tile], high, weight.z, weight.w);
            }
        }

        if (has_next) {
            wait_for_inputs();
            current = next;
        }
    }

#pragma unroll
    for (unsigned int tile = 0; tile < 4; ++tile)
#pragma unroll
        for (unsigned int half = 0; half < 2; ++half) {
            const unsigned int row = first_row + tile * 16 + group + half * 8;
            if (row >= rows) continue;
            const unsigned int pair = (unsigned int)q4::bfr(acc[tile][2 * half])
                                      | ((unsigned int)q4::bfr(acc[tile][2 * half + 1]) << 16u);
            *reinterpret_cast<unsigned int*>(
                    output + (unsigned long long)row * n + first_column + 2u * vector) = pair;
        }
}
}

extern "C" __global__ __launch_bounds__(256) void euhedral_q4_linear_tc_rows_shared_bf16(
        const unsigned short* inputs, const unsigned short* weights, unsigned short* output,
        unsigned int rows, unsigned int k, unsigned int n) {
    linear_shared_tiles<256, 1>(inputs, weights, output, rows, k, n);
}
