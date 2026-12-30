#include "qwen4/common.cuh"
#include "qwen4/linear.cuh"
#include "qwen4/moe.cuh"
#include "qwen4/experts.cuh"
#include "qwen4/calibrated_experts.cuh"
#include "aliases.cuh"
#include "unpack.cuh"
#include "split.cuh"

#include "shared.cuh"
struct View {
    q4::SplitWeight gate, down;
    U32 gate_size, down_size;
};
static_assert(sizeof(View) == 72, "view stride");


constexpr U32 kPlane=196608;
// This prototype always rebuilds both planes. No cross-step residency is assumed.
extern "C" __global__ __launch_bounds__(128) void euhedral_q4_compact_decode_restore(
        const View* views, unsigned char* scales, U32* status) {
    if (*status || blockIdx.y >= 8) return;
    const U32 p = blockIdx.y;
    const View& view = views[p];
    const bool gate = gridDim.x == 128;
    unpack_scales(gate ? view.gate.codes + 1048576 : view.down.codes + 524288,
            gate ? view.gate_size : view.down_size, scales + p*kPlane + (gate ? 0 : 131072),
            gate ? 131072 : 65536, status+1);
}

extern "C" __global__ __launch_bounds__(128) void euhedral_q4_compact_decode_gate(
        const unsigned char* packed, unsigned short* output, float scale,
        const View* views, const U32* status) {
    U32 expert = blockIdx.y;
    if (expert >= 8 || blockIdx.x >= 128) return;
    if (*status) {
        if (threadIdx.x < 4) output[expert * 1088 + 4 * blockIdx.x + threadIdx.x] = 0;
        return;
    }
    q4::split_calibrated_projection<true, true>(packed + 2176 * expert,
            views[expert].gate, output + 1088 * expert,
            1, 2048, 512, scale, 0, 0);
}

extern "C" __global__ __launch_bounds__(128) void euhedral_q4_compact_decode_down(
        const unsigned char* packed, unsigned short* output, float scale,
        const View* views, const U32* status) {
    U32 expert = blockIdx.y;
    if (expert >= 8 || blockIdx.x >= 512) return;
    if (*status) {
        if (threadIdx.x < 4) output[expert * 2048 + 4 * blockIdx.x + threadIdx.x] = 0;
        return;
    }
    q4::split_calibrated_projection<false, true>(packed + 2176 * expert,
            views[expert].down, output + 2048 * expert,
            1, 512, 2048, scale, 0, 0);
}


extern "C" __global__ void euhedral_q4_compact_decode_bind(
        const PublishedSlot* dir, const CU32* lengths, const ExpectedSlot* proof,
        const unsigned char* low, CU64 low_extent, CU64 low_mapped,
        const unsigned char* high, CU64 high_mapped, unsigned char* scales, CU64 capacity,
        const int* ids, const unsigned short* weights, CU32* desc, View* views,
        CU32* local, CU32* terminal, CU32 layer) {
    if (threadIdx.x || blockIdx.x) return;
    if (layer>=40) return;
    if (layer==0) for (CU32 other=1;other<40;++other) terminal[other]=2;
    *terminal=2;
    for (CU32 i=0;i<76;++i) desc[i]=0;
    local[0]=2;
    local[1]=0;
    local[2]=0;
    CU32 order[8];
    for (CU32 i=0;i<8;++i) {
        const int key=ids[i];
        if (key<0 || key>=256) return;
        CU32 j=i;
        while (j && ids[order[j-1]]>key) {
            order[j]=order[j-1];
            --j;
        }
        order[j]=i;
    }
    for (CU32 i=1;i<8;++i)
        if (ids[order[i]]==ids[order[i-1]]) return;
    for (CU32 i=0;i<8;++i) {
        ResolvedWeight w{};
        if (!resolve(dir,lengths,proof,low,low_extent,low_mapped,high,high_mapped,scales,capacity,
                     layer,layer*256u+CU32(ids[order[i]]),i,w)) return;
        views[i]={{w.gate_codes,w.scales,w.gate_global,1024,128},
                  {w.down_codes,w.scales+131072,w.down_global,256,32},w.gate,w.down};
    }
    for (CU32 i=0;i<8;++i) {
        desc[16+4*i]=i;
        desc[17+4*i]=i;
        desc[18+4*i]=1;
        desc[49+2*i]=weights[order[i]];
        desc[68+i]=i;
    }
    desc[65]=8;
    local[2]=77;
    local[0]=0;
}

extern "C" __global__ void euhedral_q4_compact_decode_finish(CU32* local, CU32* terminal) {
    if (threadIdx.x || blockIdx.x) return;
    if (!local[0] && (local[1] || local[2]!=77)) local[0]=4;
    terminal[0]=local[0];
}
