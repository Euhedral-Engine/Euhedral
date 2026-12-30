#include "qwen4/calibrated_mma.cuh"
#include "qwen4/bank_tiles.cuh"
#include "qwen4/experts.cuh"
#include "views.cuh"

#include "shared.cuh"
using U32=unsigned int;
#include "unpack.cuh"
struct Views {
    const unsigned char* gate_codes;
    const unsigned char* down_codes;
    const unsigned char* decoded;
    float gate_global;
    float down_global;
    unsigned int owner;
    unsigned int reserved;
};
static_assert(sizeof(Views) == 40, "split-plane probe ABI");



extern "C" __global__ __launch_bounds__(128) void euhedral_q4_compact_prefill_restore(
        const ResolvedWeight* resolved, CU32 count, const CU32* status, CU32* unpack_status) {
    const CU32 lane=blockIdx.y;
    if (*status || lane>=count) return;
    const ResolvedWeight w=resolved[lane];
    const bool gate=gridDim.x==128;
    unpack_scales(gate ? w.gate_codes+1048576 : w.down_codes+524288,
        gate ? w.gate : w.down, w.scales+(gate ? 0 : 131072),
        gate ? 131072 : 65536, unpack_status);
}
template <bool GateUp, bool Mma>
__device__ __forceinline__ void split_projection(
        const unsigned char* mixed, unsigned char* scratch, const Views* binding, const BankTile* tiles,
        unsigned short* output, const q4::ExpertPair* pairs, unsigned int source_rows, float scale,
        const unsigned int* status) {
    if (*status) return;
    const BankTile tile = tiles[blockIdx.y];
    binding += tile.expert;
    if (tile.expert != binding->owner || (!Mma && blockIdx.z >= tile.rows)) return;
    if (Mma && (tile.row_tile & 1u)) return;
    const q4::SplitWeight weights = GateUp
        ? q4::SplitWeight{binding->gate_codes, binding->decoded, binding->gate_global, 1024, 128}
        : q4::SplitWeight{binding->down_codes, binding->decoded + 131072, binding->down_global, 256, 32};
    auto* expert = scratch_start(scratch, tile);
    const bool paired = (tile.row_tile + 1u) * 16u < tile.rows;
    if (GateUp) {
        auto* act = activation_start(expert, tile);
        const auto* selected = pairs + tile.first_pair;
        if (Mma && paired) {
            q4::split_paired_calibrated_mma<true>(mixed, weights, act, tile.rows, hidden, inter, scale,
                q4::RoutedRows{source_rows, tile.rows, selected}, tile.row_tile);
        } else if (Mma) {
            q4::split_calibrated_mma<true>(mixed, weights, act, tile.rows, hidden, inter, scale,
                q4::RoutedRows{source_rows, tile.rows, selected}, tile.row_tile);
        } else {
            const unsigned int source = selected[blockIdx.z].token;
            if (source < source_rows)
                q4::split_calibrated_projection<true>(mixed, weights, act, source_rows, hidden, inter, scale, source, blockIdx.z);
        }
    } else {
        auto* target = output + (unsigned long long)tile.first_pair * hidden;
        if (Mma && paired) {
            q4::split_paired_calibrated_mma<false>(expert, weights, target, tile.rows, inter, hidden, scale,
                q4::ContiguousRows{tile.rows}, tile.row_tile);
        } else if (Mma) {
            q4::split_calibrated_mma<false>(expert, weights, target, tile.rows, inter, hidden, scale,
                q4::ContiguousRows{tile.rows}, tile.row_tile);
        } else {
            q4::split_calibrated_projection<false>(expert, weights, target, tile.rows, inter, hidden, scale,
                blockIdx.z, blockIdx.z);
        }
    }
}
#define SPLIT(name, gate, mma) \
extern "C" __global__ __launch_bounds__(128) void name( \
        const unsigned char* mixed, unsigned char* scratch, const Views* view, const BankTile* tiles, \
        unsigned short* output, const q4::ExpertPair* pairs, unsigned int source_rows, float scale, \
        const unsigned int* status) { \
    split_projection<gate, mma>(mixed, scratch, view, tiles, output, pairs, source_rows, scale, status); \
}
SPLIT(euhedral_q4_compact_prefill_gate_mma, true, true)
SPLIT(euhedral_q4_compact_prefill_gate_scalar, true, false)
SPLIT(euhedral_q4_compact_prefill_down_mma, false, true)
SPLIT(euhedral_q4_compact_prefill_down_scalar, false, false)
#undef SPLIT

extern "C" __global__ void euhedral_q4_compact_prefill_bind(
        const PublishedSlot* dir, const CU32* lengths, const ExpectedSlot* proof,
        const unsigned char* low, CU64 low_extent, CU64 low_mapped,
        const unsigned char* high, CU64 high_mapped, unsigned char* scales, CU64 capacity,
        CU64 keys, CU32 count, const BankTile* mma, CU32 mma_count,
        const BankTile* scalar, CU32 scalar_count, CU32 pairs, CU32 first,
        ResolvedWeight* resolved, Views* views, CU32* local, CU32* terminal, CU32 layer) {
    if (threadIdx.x || blockIdx.x) return;
    if (layer>=40) return;
    if (first) {
        if (layer==0) for (CU32 other=0;other<40;++other) terminal[other]=2;
        *terminal=0;
    }
    local[1]=0;
    local[0]=*terminal;
    if (*terminal) return;
    local[0]=1;
    if (!count || count>8 || (!mma_count && !scalar_count) || !pairs) return;
    CU32 m=0,s=0;
    CU32 previous=0;
    for (CU32 lane=0;lane<count;++lane) {
        const CU32 key=(keys>>(lane*8))&255u;
        if (lane && key<=previous) return;
        previous=key;
        const bool large=m<mma_count && mma[m].expert==key;
        const BankTile* set=large ? mma : scalar;
        CU32& at=large ? m : s;
        const CU32 limit=large ? mma_count : scalar_count;
        if (at>=limit) return;
        const BankTile head=set[at];
        if (head.expert!=key || !head.rows || (head.rows>=8u)!=large ||
            head.first_pair>pairs || head.rows>pairs-head.first_pair) return;
        const CU32 n=(head.rows+15u)/16u;
        if (n>limit-at) return;
        for (CU32 tile=0;tile<n;++tile) {
            const BankTile next=set[at+tile];
            if (next.expert!=key || next.rows!=head.rows || next.first_pair!=head.first_pair ||
                next.row_tile!=tile) return;
        }
        at+=n;
        ResolvedWeight w{};
        if (!resolve(dir,lengths,proof,low,low_extent,low_mapped,high,high_mapped,scales,capacity,layer,layer*256u+key,lane,w))
            return;
        resolved[lane]=w;
        views[key]={w.gate_codes,w.down_codes,w.scales,w.gate_global,w.down_global,key,0};
    }
    if (m!=mma_count || s!=scalar_count) return;
    local[0]=0;
}

extern "C" __global__ void euhedral_q4_compact_prefill_finish(CU32* local, CU32* terminal) {
    if (threadIdx.x || blockIdx.x) return;
    if (local[1]) local[0]|=2;
    *terminal|=local[0];
}

extern "C" __global__ void euhedral_q4_compact_prefill_guard(
        unsigned short* output, const CU32* terminal, CU32 pairs) {
    if (!*terminal) return;
    const CU32 i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<pairs*2048u) output[i]=0;
}
