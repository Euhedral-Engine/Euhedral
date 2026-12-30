static __device__ __forceinline__ unsigned read_le32(const unsigned char* bytes) {
    return unsigned(bytes[0]) | unsigned(bytes[1]) << 8 |
           unsigned(bytes[2]) << 16 | unsigned(bytes[3]) << 24;
}

// Payload is 15 explicit values, tile-major nibble pairs, little-endian
// restart offsets, and the exact literal suffix. Each CTA owns one tile.
static __device__ __forceinline__ void unpack_scales(
        const unsigned char* payload, unsigned size, unsigned char* output,
        unsigned count, unsigned* status) {
    const unsigned tile = blockIdx.x;
    const unsigned thread = threadIdx.x, lane = thread & 31u, warp = thread >> 5;
    if ((count != 65536u && count != 131072u) || tile >= count / 1024u ||
        size < 15u + count / 2u + 4u * (count / 1024u + 1u)) {
        if (thread == 0) atomicOr(status, 1u);
        return;
    }
    const unsigned char* restarts = payload + 15u + count / 2u;
    const unsigned char* literals = restarts + 4u * (count / 1024u + 1u);
    const unsigned literal_count = size - unsigned(literals - payload);
    const unsigned begin = read_le32(restarts + 4u * tile);
    const unsigned end = read_le32(restarts + 4u * (tile + 1u));
    if (begin > end || end > literal_count || end - begin > 1024u ||
        read_le32(restarts) != 0 || read_le32(literals - 4) != literal_count) {
        if (thread == 0) atomicOr(status, 2u);
        return;
    }
    unsigned codes[8];
    unsigned escapes = 0;
    for (unsigned i = 0; i < 4; ++i) {
        const unsigned pair = payload[15u + 512u * tile + 4u * thread + i];
        codes[2u * i] = pair & 15u;
        codes[2u * i + 1u] = pair >> 4;
        escapes += (codes[2u * i] == 15u) + (codes[2u * i + 1u] == 15u);
    }
    unsigned prefix = escapes;
#pragma unroll
    for (int delta = 1; delta < 32; delta *= 2) {
        const unsigned other = __shfl_up_sync(0xffffffffu, prefix, delta);
        if (lane >= unsigned(delta)) prefix += other;
    }
    __shared__ unsigned sums[4];
    if (lane == 31) sums[warp] = prefix;
    __syncthreads();
    const unsigned total = sums[0] + sums[1] + sums[2] + sums[3];
    if (total != end - begin) {
        if (thread == 0) atomicOr(status, 4u);
        return;
    }
    unsigned cursor = begin + prefix - escapes;
#pragma unroll
    for (unsigned i = 0; i < 4; ++i) {
        if (i < warp) cursor += sums[i];
    }
    bool invalid = false;
    if (thread < 15) {
        invalid = payload[thread] > 126;
        for (unsigned other = 0; other < thread; ++other)
            invalid |= payload[thread] == payload[other];
    }
    unsigned values[8];
#pragma unroll
    for (unsigned i = 0; i < 8; ++i) {
        values[i] = codes[i] == 15u ? literals[cursor++] : payload[codes[i]];
        invalid |= values[i] > 126;
    }
    if (__syncthreads_or(invalid)) {
        if (thread == 0) atomicOr(status, 8u);
        return;
    }
#pragma unroll
    for (unsigned i = 0; i < 8; ++i)
        output[1024u * tile + 8u * thread + i] = values[i];
}
