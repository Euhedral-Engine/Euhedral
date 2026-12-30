namespace q4 {
struct SplitWeight { const unsigned char* codes; const unsigned char* scales; float global; unsigned int row_bytes, row_scales; };
template <bool kIntegerDot>
static __device__ __forceinline__ float split_dot(const unsigned char* activation_codes,
        const unsigned char* activation_scales, const SplitWeight& weights, unsigned int column) {
    const unsigned char* codes = weights.codes + (unsigned long long)column * weights.row_bytes;
    const unsigned char* scales = weights.scales + (unsigned long long)column * weights.row_scales;
    float sum = 0.0f;
    for (unsigned int block = threadIdx.x & 31u; block < weights.row_scales; block += 32u) {
        const float scale = nvfp4::e4m3_to_float(activation_scales[block]) * nvfp4::e4m3_to_float(scales[block]);
        float dot = 0.0f;
        if (kIntegerDot) {
            // The resident indirect layouts align the two eight-byte code blocks.
            dot = e2m1_block_dot(reinterpret_cast<const uint2*>(activation_codes)[block],
                    reinterpret_cast<const uint2*>(codes)[block]);
        } else {
#pragma unroll
            for (unsigned int pair = 0; pair < 8u; ++pair) {
                const unsigned int a = activation_codes[block * 8u + pair], b = codes[block * 8u + pair];
                dot += nvfp4::e2m1_value(a & 15u) * nvfp4::e2m1_value(b & 15u);
                dot += nvfp4::e2m1_value(a >> 4) * nvfp4::e2m1_value(b >> 4);
            }
        }
        sum = fmaf(dot, scale, sum);
    }
    return warp_sum(sum);
}

template <bool kGateUp, bool kIntegerDot = false>
static __device__ __forceinline__ void split_calibrated_projection(const unsigned char* packed,
        const SplitWeight& w, unsigned short* output, unsigned int rows, unsigned int k,
        unsigned int n, float input_scale, unsigned int row, unsigned int output_row) {
    const unsigned int column = blockIdx.x * (kCalibratedThreads / 32u) + (threadIdx.x >> 5);
    const unsigned char* codes = packed + (unsigned long long)row * (k / 2u);
    const unsigned char* scales = packed + calibrated_scale_offset(rows, k) + (unsigned long long)row * (k / 16u);
    const float alpha = input_scale * w.global;
    float value = split_dot<kIntegerDot>(codes, scales, w, column) * alpha;
    if (kGateUp) {
        const float up = split_dot<kIntegerDot>(codes, scales, w, column + n) * alpha;
        value = round_bf(silu(round_bf(value))) * round_bf(up);
    }
    if ((threadIdx.x & 31u) == 0u) output[(unsigned long long)output_row * n + column] = bfr(value);
}

}
