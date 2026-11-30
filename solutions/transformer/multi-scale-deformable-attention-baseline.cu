#include <cuda_runtime.h>
#include <cmath>

namespace {

__global__ __launch_bounds__(256) void ms_deform_attn_baseline_kernel(
    const float* __restrict__ value,
    const int* __restrict__ spatial_shapes,
    const float* __restrict__ sampling_loc,
    const float* __restrict__ attn_weight,
    float* __restrict__ output,
    int num_queries,
    int num_heads,
    int head_dim,
    int num_levels,
    int num_points) {
    const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int total = num_queries * num_heads * head_dim;
    if (idx >= total) {
        return;
    }

    const int d = idx % head_dim;
    const int qh = idx / head_dim;
    const int h = qh % num_heads;

    const int lp_stride = num_levels * num_points;
    const float* loc_ptr = sampling_loc + static_cast<size_t>(qh) * lp_stride * 2;
    const float* weight_ptr = attn_weight + static_cast<size_t>(qh) * lp_stride;

    float acc = 0.0f;
    int level_start = 0;

    for (int l = 0; l < num_levels; ++l) {
        const int lh = spatial_shapes[2 * l];
        const int lw = spatial_shapes[2 * l + 1];
        const float flh = static_cast<float>(lh);
        const float flw = static_cast<float>(lw);

        for (int p = 0; p < num_points; ++p) {
            const int sample_idx = l * num_points + p;
            const float loc_x = loc_ptr[2 * sample_idx];
            const float loc_y = loc_ptr[2 * sample_idx + 1];
            const float aw = weight_ptr[sample_idx];

            const float x = loc_x * flw - 0.5f;
            const float y = loc_y * flh - 0.5f;
            const float xf = floorf(x);
            const float yf = floorf(y);
            const int x0 = static_cast<int>(xf);
            const int y0 = static_cast<int>(yf);
            const float dx = x - xf;
            const float dy = y - yf;

            float val = 0.0f;
            for (int ro = 0; ro <= 1; ++ro) {
                const int yi = y0 + ro;
                if (yi < 0 || yi >= lh) {
                    continue;
                }
                const float wy = (ro == 1) ? dy : (1.0f - dy);
                for (int co = 0; co <= 1; ++co) {
                    const int xi = x0 + co;
                    if (xi < 0 || xi >= lw) {
                        continue;
                    }
                    const float wx = (co == 1) ? dx : (1.0f - dx);
                    const int s_idx = level_start + yi * lw + xi;
                    const size_t v_off =
                        (static_cast<size_t>(s_idx) * num_heads + h) * head_dim + d;
                    val += (wx * wy) * value[v_off];
                }
            }
            acc += aw * val;
        }
        level_start += lh * lw;
    }

    output[idx] = acc;
}

}  // namespace

extern "C" void solve(
    const float* value,
    const int* spatial_shapes,
    const float* sampling_loc,
    const float* attn_weight,
    float* output,
    int num_queries,
    int num_heads,
    int head_dim,
    int num_levels,
    int num_points) {
    const int total = num_queries * num_heads * head_dim;
    if (total <= 0) {
        return;
    }
    const int blocks = (total + 255) / 256;
    ms_deform_attn_baseline_kernel<<<blocks, 256>>>(
        value, spatial_shapes, sampling_loc, attn_weight, output,
        num_queries, num_heads, head_dim, num_levels, num_points);
}
