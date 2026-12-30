#pragma once
using CU32 = unsigned int;
using CU64 = unsigned long long;

struct PublishedSlot {
    CU64 offset;
    CU32 projected, owner;
};
struct ExpectedSlot {
    CU64 offset;
    CU32 projected, gate, down, stride;
};
struct ResolvedWeight {
    const unsigned char* gate_codes;
    const unsigned char* down_codes;
    unsigned char* scales;
    float gate_global, down_global;
    CU32 gate, down, owner, pool;
};
static_assert(sizeof(PublishedSlot)==16 && sizeof(ExpectedSlot)==24 && sizeof(ResolvedWeight)==48, "checked ABI");

__device__ __forceinline__ bool resolve(
        const PublishedSlot* directory, const CU32* lengths, const ExpectedSlot* expected,
        const unsigned char* low, CU64 logical_low, CU64 mapped_low,
        const unsigned char* high, CU64 mapped_high, unsigned char* scales, CU64 scale_capacity,
        CU32 layer, CU32 key, CU32 lane, ResolvedWeight& out) {
    constexpr CU32 plane=196608u;
    if (layer >= 40 || key >= 10240 || key / 256 != layer || lane >= 8 ||
        logical_low != mapped_low || (!mapped_low && !mapped_high) ||
        !low || !high || !scales || (CU64(low) & 255u) || (CU64(high) & 255u) || (CU64(scales) & 255u) ||
        CU64(low)>~0ull-mapped_low || CU64(high)>~0ull-mapped_high || CU64(scales)>~0ull-scale_capacity ||
        scale_capacity != 8ull*plane) return false;
    const PublishedSlot slot=directory[key];
    const ExpectedSlot sealed=expected[key];
    if (!sealed.projected || slot.owner != key || slot.offset != sealed.offset ||
        slot.projected != sealed.projected || lengths[2*key]!=sealed.gate || lengths[2*key+1]!=sealed.down)
        return false;
    const CU32 pool=slot.offset>=logical_low;
    const CU64 at=slot.offset-(pool ? logical_low : 0);
    const CU64 mapped=pool ? mapped_high : mapped_low;
    const CU32 stride=pool ? 1708032u : 1687552u;
    constexpr CU32 min_gate=15+131072u/2+4*(131072u/1024+1);
    constexpr CU32 min_down=15+65536u/2+4*(65536u/1024+1);
    if (stride!=sealed.stride || at%stride || at>mapped || stride>mapped-at ||
        slot.projected>stride || (slot.projected&4095u) ||
        sealed.gate<min_gate || sealed.gate>min_gate+131072u ||
        sealed.down<min_down || sealed.down>min_down+65536u) return false;
    const CU32 g=1048576u+((sealed.gate+255u)&~255u);
    const CU32 d=g+256u+524288u+((sealed.down+255u)&~255u);
    if (((d+3840u+4095u)&~4095u)!=slot.projected) return false;
    const auto* bytes=(pool ? high : low)+at;
    const float a=*reinterpret_cast<const float*>(bytes+g);
    const float b=*reinterpret_cast<const float*>(bytes+d);
    if (!(a>0.f && b>0.f && isfinite(a) && isfinite(b))) return false;
    out={bytes,bytes+g+256u,scales+lane*CU64(plane),a,b,sealed.gate,sealed.down,key,pool};
    return true;
}
