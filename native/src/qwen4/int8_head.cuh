extern "C" __global__ __launch_bounds__(256) void euhedral_q4_head_int8(
        const unsigned short* __restrict__ input, const signed char* __restrict__ codes,
        const float* __restrict__ scales, unsigned short* __restrict__ output,
        unsigned int k, unsigned int n) {
    const unsigned int lane = threadIdx.x & 31u;
    const unsigned int row = blockIdx.x * 8u + (threadIdx.x >> 5u);
    if (row >= n) return;
    const float scale = __shfl_sync(0xffffffffu, lane == 0 ? scales[row] : 0.0f, 0);
    const auto* weight_row = reinterpret_cast<const uint2*>(codes + (unsigned long long)row * k);
    const auto* activation = reinterpret_cast<const uint4*>(input);
    float acc = 0.0f;
    for (unsigned int v = lane; v < k / 8u; v += 32u) {
        const uint2 packed = weight_row[v];
        const uint4 x = activation[v];
        const unsigned int weight_words[2] = {packed.x, packed.y};
        const unsigned int input_words[4] = {x.x, x.y, x.z, x.w};
#pragma unroll
        for (unsigned int i = 0; i < 8u; ++i) {
            const unsigned int code = (weight_words[i / 4u] >> (8u * (i % 4u))) & 255u;
            const int signed_code = static_cast<int>(code ^ 128u) - 128;
            const float w = q4::round_bf(__fmul_rn(static_cast<float>(signed_code), scale));
            const float a = __uint_as_float(i % 2u ? input_words[i / 2u] & 0xffff0000u : input_words[i / 2u] << 16);
            acc = fmaf(w, a, acc);
        }
    }
    const float total = q4::warp_sum(acc);
    if (lane == 0) output[row] = q4::bfr(total);
}
