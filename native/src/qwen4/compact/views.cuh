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

template <bool kGateUp, class Rows>
static __device__ __forceinline__ void split_calibrated_mma(const unsigned char* packed,
        const SplitWeight& w, unsigned short* output, unsigned int rows, unsigned int k,
        unsigned int n, float input_scale, Rows source, unsigned int tile) {
    const unsigned int lane = threadIdx.x & 31u;
    const unsigned int group = lane >> 2, pair = lane & 3u;
    const unsigned int row = tile * kCalibratedMmaRows + group;
    const unsigned int lo = source(row), hi = source(row + 8u);
    const unsigned int column = blockIdx.x * kCalibratedMmaColumns + (threadIdx.x >> 5) * 8u;
    const unsigned int weight_row = column + group;
    const unsigned int row_bytes = k / 2u, row_scales = k / 16u;
    const unsigned char* scales = packed + (unsigned long long)source.count * row_bytes;
    const unsigned int scale_row = (pair & 1u) ? hi : lo;
    float gate[4] = {}, up[4] = {};
    for (unsigned int step = 0; step < k / 64u; ++step) {
        const unsigned int code = step * 32u + 4u * pair;
        const unsigned int scale = step * 4u;
        const unsigned int a[4] = {
            lo < source.count ? calibrated_word(packed, lo, row_bytes, code) : 0u,
            hi < source.count ? calibrated_word(packed, hi, row_bytes, code) : 0u,
            lo < source.count ? calibrated_word(packed, lo, row_bytes, code + 16u) : 0u,
            hi < source.count ? calibrated_word(packed, hi, row_bytes, code + 16u) : 0u,
        };
        const unsigned int sa = scale_row < source.count ? calibrated_word(scales, scale_row, row_scales, scale) : 0u;
        const unsigned int b0 = calibrated_word(w.codes, weight_row, row_bytes, code);
        const unsigned int b1 = calibrated_word(w.codes, weight_row, row_bytes, code + 16u);
        const unsigned int sb = calibrated_word(w.scales, weight_row, row_scales, scale);
        nvfp4n::mma<0, 0>(gate, a, b0, b1, sa, sb);
        if (kGateUp) {
            const unsigned int up_row = weight_row + n;
            const unsigned int u0 = calibrated_word(w.codes, up_row, row_bytes, code);
            const unsigned int u1 = calibrated_word(w.codes, up_row, row_bytes, code + 16u);
            const unsigned int su = calibrated_word(w.scales, up_row, row_scales, scale);
            nvfp4n::mma<0, 0>(up, a, u0, u1, sa, su);
        }
    }
    const float alpha = input_scale * w.global;
#pragma unroll
    for (unsigned int half = 0; half < 2; ++half) {
        const unsigned int out_row = row + 8u * half;
        if (out_row >= rows) continue;
#pragma unroll
        for (unsigned int i = 0; i < 2; ++i) {
            const unsigned int index = 2u * half + i;
            float value = gate[index] * alpha;
            if (kGateUp) value = round_bf(silu(round_bf(value))) * round_bf(up[index] * alpha);
            output[(unsigned long long)out_row * n + column + 2u * pair + i] = bfr(value);
        }
    }
}

template <bool GateUp, class Rows>
__device__ __forceinline__ void split_paired_calibrated_mma(const unsigned char* packed, const SplitWeight& w,
        unsigned short* output, unsigned int rows, unsigned int k, unsigned int n, float input_scale,
        Rows source, unsigned int tile) {
    const unsigned int lane = threadIdx.x & 31u;
    const unsigned int group = lane >> 2, pair = lane & 3u;
    const unsigned int row = tile * 16u + group;
    const unsigned int column = blockIdx.x * 32u + (threadIdx.x >> 5) * 8u;
    const unsigned int weight_row = column + group;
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
