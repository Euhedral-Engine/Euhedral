#pragma once

using U64 = unsigned long long;
using U32 = unsigned int;
constexpr U64 kRecord = 1773568;
constexpr U64 kDown = 1179904;
static_assert(kDown >= 1179652 && kDown + 589828 <= kRecord, "projection bounds");

// A single owner builds the one-row descriptor. The stream orders the consumers.
extern "C" __global__ void euhedral_q4_checked_route(const int* ids, const unsigned short* weights,
        const U64* addresses, const U32* keys, U64 arena, U64 extent,
        U32 bank, U32 initialize, U32* out, U32* status) {
    if (threadIdx.x || blockIdx.x) return;
    if (initialize) {
        for (U32 i = 0; i < 40; ++i) status[i] = 2;
    }
    *status = 2;
    for (U32 i = 0; i < 76; ++i) out[i] = 0;
    if (!arena || bank >= 40 || extent != 10240 * kRecord ||
            arena > ~0ull - extent || arena % 256) return;
    U32 order[8];
    U32 pairs = 0;
    for (U32 i = 0; i < 8; ++i) {
        int id = ids[i];
        if (id < 0 || id > 255) return;
        U64 address = addresses[id];
        if (address < arena || address > arena + extent - kRecord ||
                (address - arena) % kRecord || keys[(address - arena) / kRecord] != bank * 256 + U32(id)) return;
        U32 j = pairs++;
        while (j && ids[order[j - 1]] > id) {
            order[j] = order[j - 1];
            --j;
        }
        order[j] = i;
    }
    for (U32 p = 1; p < pairs; ++p) {
        if (ids[order[p - 1]] == ids[order[p]]) return;
    }
    for (U32 p = 0; p < pairs; ++p) {
        const U64 address = addresses[ids[order[p]]];
        out[2 * p] = U32(address);
        out[2 * p + 1] = U32(address >> 32);
        out[16 + p * 4] = p;
        out[17 + p * 4] = p;
        out[18 + p * 4] = 1;
        out[49 + 2 * p] = weights[order[p]];
        out[68 + p] = p;
    }
    out[65] = pairs;
    *status = 0;
}

// The immutable descriptor is consumed only after euhedral_q4_checked_route success.
extern "C" __global__ __launch_bounds__(128) void euhedral_q4_indirect_gate_up(
        const unsigned char* packed, unsigned short* output, float scale,
        const U64* slots, const U32* status) {
    U32 expert = blockIdx.y;
    if (expert >= 8 || blockIdx.x >= 128) return;
    if (*status) {
        if (threadIdx.x < 4) output[expert * 1088 + 4 * blockIdx.x + threadIdx.x] = 0;
        return;
    }
    q4::calibrated_projection<true, true>(packed + 2176 * expert,
            reinterpret_cast<const unsigned char*>(slots[expert]), output + 1088 * expert,
            1, 2048, 512, scale, 0);
}

extern "C" __global__ __launch_bounds__(128) void euhedral_q4_indirect_down(
        const unsigned char* packed, unsigned short* output, float scale,
        const U64* slots, const U32* status) {
    U32 expert = blockIdx.y;
    if (expert >= 8 || blockIdx.x >= 512) return;
    if (*status) {
        if (threadIdx.x < 4) output[expert * 2048 + 4 * blockIdx.x + threadIdx.x] = 0;
        return;
    }
    q4::calibrated_projection<false, true>(packed + 2176 * expert,
            reinterpret_cast<const unsigned char*>(slots[expert] + kDown), output + 2048 * expert,
            1, 512, 2048, scale, 0);
}
