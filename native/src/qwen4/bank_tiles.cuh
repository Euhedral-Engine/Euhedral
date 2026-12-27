#pragma once
#include "qwen4/calibrated_experts.cuh"

namespace {
struct BankTile {
    unsigned int expert, first_pair, rows, row_tile;
};
static_assert(sizeof(BankTile) == 16, "one item per expert tile");
using SlotAddress = unsigned long long;
constexpr SlotAddress record_bytes = 1773568;
constexpr SlotAddress down_offset = 1179904;
constexpr unsigned int hidden = 2048;
constexpr unsigned int inter = 512;

__device__ __forceinline__ unsigned char* scratch_start(unsigned char* scratch, BankTile tile) {
    return scratch + 2176ull * tile.first_pair;
}
__device__ __forceinline__ unsigned short* activation_start(unsigned char* packed, BankTile tile) {
    return reinterpret_cast<unsigned short*>(packed + 1152ull * tile.rows);
}

// Two independent M16 accumulators per warp. The second group consumes the same weights at each K64 step.
template <bool GateUp, class Rows>
__device__ __forceinline__ void paired_calibrated_mma(const unsigned char* packed, const unsigned char* weights,
        unsigned short* output, unsigned int rows, unsigned int k, unsigned int n, float input_scale,
        Rows source, unsigned int tile) {
    const unsigned int lane = threadIdx.x & 31u;
    const unsigned int group = lane >> 2, pair = lane & 3u;
    const unsigned int row = tile * 16u + group;
    const unsigned int column = blockIdx.x * 32u + (threadIdx.x >> 5) * 8u;
    const unsigned int weight_row = column + group;
    const nvfp4::Layout w(weights, k, GateUp ? 2u * n : n);
    const unsigned int row_bytes = k / 2u, row_scales = k / 16u;
    const unsigned char* scales = packed + (unsigned long long)source.count * row_bytes;
    unsigned int lo[2], hi[2];
#pragma unroll
    for (unsigned int part = 0; part < 2; ++part) {
        lo[part] = source(row + part * 16u);
        hi[part] = source(row + part * 16u + 8u);
    }
    float gate[2][4] = {}, up[2][4] = {};
    for (unsigned int step = 0; step < k / 64u; ++step) {
        const unsigned int code = step * 32u + 4u * pair, scale = step * 4u;
        const unsigned int b0 = q4::calibrated_word(w.codes, weight_row, row_bytes, code);
        const unsigned int b1 = q4::calibrated_word(w.codes, weight_row, row_bytes, code + 16u);
        const unsigned int sb = q4::calibrated_word(w.scales, weight_row, row_scales, scale);
        unsigned int u0 = 0, u1 = 0, su = 0;
        if (GateUp) {
            u0 = q4::calibrated_word(w.codes, weight_row + n, row_bytes, code);
            u1 = q4::calibrated_word(w.codes, weight_row + n, row_bytes, code + 16u);
            su = q4::calibrated_word(w.scales, weight_row + n, row_scales, scale);
        }
#pragma unroll
        for (unsigned int part = 0; part < 2; ++part) {
            const unsigned int low = lo[part], high = hi[part];
            const unsigned int a[4] = {
                low < source.count ? q4::calibrated_word(packed, low, row_bytes, code) : 0u,
                high < source.count ? q4::calibrated_word(packed, high, row_bytes, code) : 0u,
                low < source.count ? q4::calibrated_word(packed, low, row_bytes, code + 16u) : 0u,
                high < source.count ? q4::calibrated_word(packed, high, row_bytes, code + 16u) : 0u,
            };
            const unsigned int scale_row = (pair & 1u) ? high : low;
            const unsigned int sa = scale_row < source.count
                ? q4::calibrated_word(scales, scale_row, row_scales, scale) : 0u;
            nvfp4n::mma<0, 0>(gate[part], a, b0, b1, sa, sb);
            if (GateUp) nvfp4n::mma<0, 0>(up[part], a, u0, u1, sa, su);
        }
    }
    const float alpha = input_scale * w.global;
#pragma unroll
    for (unsigned int part = 0; part < 2; ++part) {
#pragma unroll
        for (unsigned int half = 0; half < 2; ++half) {
            const unsigned int out_row = row + part * 16u + half * 8u;
            if (out_row >= rows) continue;
#pragma unroll
            for (unsigned int i = 0; i < 2; ++i) {
                const unsigned int index = 2u * half + i;
                float value = gate[part][index] * alpha;
                if (GateUp) value = q4::round_bf(q4::silu(q4::round_bf(value))) * q4::round_bf(up[part][index] * alpha);
                output[(unsigned long long)out_row * n + column + 2u * pair + i] = q4::bfr(value);
            }
        }
    }
}
}

// Validate before any indirect reads. The table and the inverse remain immutable until shutdown.
extern "C" __global__ __launch_bounds__(256) void euhedral_q4_bank_check(
        const SlotAddress* records, const unsigned int* inverse, SlotAddress arena,
        unsigned int layer, const BankTile* tiles, unsigned int mma, unsigned int count,
        unsigned int pairs, unsigned int* status) {
    const unsigned int i = threadIdx.x;
    const SlotAddress address = records[i];
    const SlotAddress bytes = 10240ull * record_bytes;
    bool bad = !arena || (arena & 255) || arena > ~0ull - bytes || layer >= 40 ||
        address < arena || address > arena + bytes - record_bytes ||
        (address - arena) % record_bytes || inverse[(address - arena) / record_bytes] != layer * 256 + i;
    for (unsigned int j = i; j < count; j += 256) {
        const auto t = tiles[j];
        bad |= t.expert >= 256 || !t.rows || t.rows > pairs || t.first_pair > pairs - t.rows ||
                (t.rows >= 8) != (j < mma) || t.row_tile >= (t.rows + 15u) / 16u;
    }
    const int refused = __syncthreads_or(bad);
    if (!i) *status = refused ? 1 : 0;
}

extern "C" __global__ __launch_bounds__(128) void euhedral_q4_bank_pack_down(
        unsigned char* scratch, const BankTile* tiles, float scale, const unsigned int* status) {
    if (*status) return;
    const BankTile tile = tiles[blockIdx.y];
    const unsigned int row = tile.row_tile * 16 + blockIdx.x;
    if (row >= tile.rows) return;
    auto* expert = scratch_start(scratch, tile);
    const auto* act = activation_start(expert, tile);
    q4::calibrated_quantize(act + (unsigned long long)row * inter,
            expert + (unsigned long long)row * (inter / 2u),
            expert + q4::calibrated_scale_offset(tile.rows, inter) + (unsigned long long)row * (inter / 16u),
            inter, scale);
}

template <bool GateUp, bool Mma>
__device__ __forceinline__ void bank_projection(
        const unsigned char* mixed, unsigned char* scratch, const SlotAddress* records, const BankTile* tiles,
        unsigned short* output, const q4::ExpertPair* pairs, unsigned int source_rows, float scale,
        const unsigned int* status) {
    if (*status) return;
    const BankTile tile = tiles[blockIdx.y];
    const unsigned int row = blockIdx.z;
    if (!Mma && row >= tile.rows) return;
    const auto* weights = reinterpret_cast<const unsigned char*>(records[tile.expert]);
    auto* expert = scratch_start(scratch, tile);
    if (GateUp) {
        auto* act = activation_start(expert, tile);
        const auto* selected = pairs + tile.first_pair;
        if (Mma) {
            q4::calibrated_mma<true>(mixed, weights, act, tile.rows, hidden, inter, scale,
                    q4::RoutedRows{source_rows, tile.rows, selected}, tile.row_tile);
        } else {
            const unsigned int source = selected[row].token;
            if (source < source_rows)
                q4::calibrated_projection<true>(mixed, weights, act, source_rows, hidden, inter, scale, source, row);
        }
    } else {
        auto* target = output + (unsigned long long)tile.first_pair * hidden;
        if (Mma) {
            q4::calibrated_mma<false>(expert, weights + down_offset, target, tile.rows, inter, hidden, scale,
                    q4::ContiguousRows{tile.rows}, tile.row_tile);
        } else {
            q4::calibrated_projection<false>(expert, weights + down_offset, target, tile.rows, inter, hidden, scale, row);
        }
    }
}
namespace {
template <bool GateUp>
__device__ __forceinline__ void paired_bank_projection(
        const unsigned char* mixed, unsigned char* scratch, const SlotAddress* records, const BankTile* tiles,
        unsigned short* output, const q4::ExpertPair* pairs, unsigned int source_rows, float scale,
        const unsigned int* status) {
    if (*status) return;
    const BankTile tile = tiles[blockIdx.y];
    if (tile.row_tile & 1u) return;
    if ((tile.row_tile + 1u) * 16u >= tile.rows) {
        bank_projection<GateUp, true>(mixed, scratch, records, tiles, output, pairs, source_rows, scale, status);
        return;
    }
    const auto* weights = reinterpret_cast<const unsigned char*>(records[tile.expert]);
    auto* expert = scratch_start(scratch, tile);
    if (GateUp) {
        paired_calibrated_mma<true>(mixed, weights, activation_start(expert, tile), tile.rows, hidden, inter, scale,
                  q4::RoutedRows{source_rows, tile.rows, pairs + tile.first_pair}, tile.row_tile);
    } else {
        auto* target = output + (unsigned long long)tile.first_pair * hidden;
        paired_calibrated_mma<false>(expert, weights + down_offset, target, tile.rows, inter, hidden, scale,
                   q4::ContiguousRows{tile.rows}, tile.row_tile);
    }
}
}

#define BANK_PROJECTION(name, gate, mma) \
extern "C" __global__ __launch_bounds__(128) void name( \
        const unsigned char* mixed, unsigned char* scratch, const SlotAddress* records, const BankTile* tiles, \
        unsigned short* output, const q4::ExpertPair* pairs, unsigned int source_rows, float scale, \
        const unsigned int* status) { \
    if (mma) paired_bank_projection<gate>(mixed, scratch, records, tiles, output, pairs, source_rows, scale, status); \
    else bank_projection<gate, false>(mixed, scratch, records, tiles, output, pairs, source_rows, scale, status); \
}

BANK_PROJECTION(euhedral_q4_bank_gate_mma, true, true)
BANK_PROJECTION(euhedral_q4_bank_gate_scalar, true, false)
BANK_PROJECTION(euhedral_q4_bank_down_mma, false, true)
BANK_PROJECTION(euhedral_q4_bank_down_scalar, false, false)
#undef BANK_PROJECTION
