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
#define BANK_PROJECTION(name, gate, mma) \
extern "C" __global__ __launch_bounds__(128) void name( \
        const unsigned char* mixed, unsigned char* scratch, const SlotAddress* records, const BankTile* tiles, \
        unsigned short* output, const q4::ExpertPair* pairs, unsigned int source_rows, float scale, \
        const unsigned int* status) { \
    bank_projection<gate, mma>(mixed, scratch, records, tiles, output, pairs, source_rows, scale, status); \
}

BANK_PROJECTION(euhedral_q4_bank_gate_mma, true, true)
BANK_PROJECTION(euhedral_q4_bank_gate_scalar, true, false)
BANK_PROJECTION(euhedral_q4_bank_down_mma, false, true)
BANK_PROJECTION(euhedral_q4_bank_down_scalar, false, false)
#undef BANK_PROJECTION
