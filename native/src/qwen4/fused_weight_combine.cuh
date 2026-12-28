#include "qwen4/common.cuh"

// The same vector coordinates and pair order as euhedral_q4_expert_combine_bf16.
// The low half of ExpertPair::weight is BF16; the upper bits are not part of the coefficient.
extern "C" __global__ __launch_bounds__(256) void euhedral_q4_fused_weight_ordered_combine_bf16(
        const unsigned short* __restrict__ down, const q4::ExpertPair* __restrict__ pairs,
        const unsigned int* __restrict__ token_offset, const unsigned int* __restrict__ token_pair,
        unsigned short* __restrict__ out, unsigned int hidden, unsigned int zero_first) {
    const unsigned int token = blockIdx.y;
    const unsigned int begin = token_offset[token], end = token_offset[token + 1];
    const unsigned int column = (blockIdx.x * blockDim.x + threadIdx.x) * 8u;
    if (column >= hidden || (begin == end && zero_first == 0u)) return;

    uint4* destination = reinterpret_cast<uint4*>(out + (unsigned long long)token * hidden + column);
    float total[8];
    if (zero_first != 0u) {
#pragma unroll
        for (int c = 0; c < 8; ++c) total[c] = 0.0f;
    } else {
        const uint4 prior = *destination;
        const unsigned int words[4] = {prior.x, prior.y, prior.z, prior.w};
#pragma unroll
        for (int c = 0; c < 8; ++c) total[c] = q4::bf((unsigned short)(words[c >> 1] >> (16 * (c & 1))));
    }

    for (unsigned int first = begin; first < end; first += 8u) {
        const unsigned int n = min(8u, end - first);
        uint4 rows[8];
        float weights[8];
#pragma unroll
        for (unsigned int j = 0; j < 8u; ++j) {
            if (j < n) {
                const unsigned int pair = token_pair[first + j];
                rows[j] = *reinterpret_cast<const uint4*>(down + (unsigned long long)pair * hidden + column);
                weights[j] = q4::bf((unsigned short)pairs[pair].weight);
            }
        }
#pragma unroll
        for (unsigned int j = 0; j < 8u; ++j) {
            if (j < n) {
                const unsigned int words[4] = {rows[j].x, rows[j].y, rows[j].z, rows[j].w};
#pragma unroll
                for (int c = 0; c < 8; ++c) {
                    const float value = q4::bf((unsigned short)(words[c >> 1] >> (16 * (c & 1))));
                    const float weighted = q4::round_bf(__fmul_rn(value, weights[j]));
                    total[c] = q4::round_bf(__fadd_rn(total[c], weighted));
                }
            }
        }
    }

    unsigned int words[4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
        words[i] = (unsigned int)q4::bfr(total[2 * i]) | ((unsigned int)q4::bfr(total[2 * i + 1]) << 16);
    *destination = make_uint4(words[0], words[1], words[2], words[3]);
}
