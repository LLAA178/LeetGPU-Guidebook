#include <cuda_runtime.h>

#include <cstddef>

namespace {

constexpr int kThreads = 256;

__global__ __launch_bounds__(kThreads) void vit_cls_baseline_kernel(
    const float* __restrict__ cls_token,
    const float* __restrict__ pos_embed,
    float* __restrict__ output,
    int B,
    int seq_len,
    int D) {
    const int idx = blockIdx.x * kThreads + threadIdx.x;
    const int total = B * D;
    if (idx >= total) {
        return;
    }
    const int b = idx / D;
    const int d = idx - b * D;
    const size_t out_idx =
        static_cast<size_t>(b) * static_cast<size_t>(seq_len) * static_cast<size_t>(D) +
        static_cast<size_t>(d);
    output[out_idx] = cls_token[d] + pos_embed[d];
}

__global__ __launch_bounds__(kThreads) void vit_patch_baseline_kernel(
    const float* __restrict__ images,
    const float* __restrict__ patch_weight,
    const float* __restrict__ patch_bias,
    const float* __restrict__ pos_embed,
    float* __restrict__ output,
    int B,
    int C,
    int H,
    int W,
    int P,
    int D,
    int gw,
    int N) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * static_cast<size_t>(kThreads) +
                       static_cast<size_t>(threadIdx.x);
    const size_t total = static_cast<size_t>(B) * static_cast<size_t>(N) * static_cast<size_t>(D);
    if (idx >= total) {
        return;
    }

    const int d = static_cast<int>(idx % static_cast<size_t>(D));
    const size_t patch_global = idx / static_cast<size_t>(D);
    const int n = static_cast<int>(patch_global % static_cast<size_t>(N));
    const int b = static_cast<int>(patch_global / static_cast<size_t>(N));

    const int py = n / gw;
    const int px = n - py * gw;
    const int base_y = py * P;
    const int base_x = px * P;

    const size_t img_b_off = static_cast<size_t>(b) * static_cast<size_t>(C) *
                             static_cast<size_t>(H) * static_cast<size_t>(W);
    const size_t w_d_off = static_cast<size_t>(d) * static_cast<size_t>(C) *
                           static_cast<size_t>(P) * static_cast<size_t>(P);

    float sum = 0.0f;
    for (int c = 0; c < C; ++c) {
        const size_t img_c_off = img_b_off + static_cast<size_t>(c) *
                                             static_cast<size_t>(H) * static_cast<size_t>(W);
        const size_t w_c_off = w_d_off + static_cast<size_t>(c) *
                                         static_cast<size_t>(P) * static_cast<size_t>(P);
        for (int i = 0; i < P; ++i) {
            const size_t img_row = img_c_off + static_cast<size_t>(base_y + i) * static_cast<size_t>(W) +
                                   static_cast<size_t>(base_x);
            const size_t w_row = w_c_off + static_cast<size_t>(i) * static_cast<size_t>(P);
            for (int j = 0; j < P; ++j) {
                sum = fmaf(images[img_row + static_cast<size_t>(j)],
                           patch_weight[w_row + static_cast<size_t>(j)],
                           sum);
            }
        }
    }

    const size_t out_idx =
        (static_cast<size_t>(b) * static_cast<size_t>(N + 1) + static_cast<size_t>(n + 1)) *
            static_cast<size_t>(D) +
        static_cast<size_t>(d);
    const size_t pos_idx = static_cast<size_t>(n + 1) * static_cast<size_t>(D) + static_cast<size_t>(d);
    output[out_idx] = sum + patch_bias[d] + pos_embed[pos_idx];
}

}  // namespace

extern "C" void solve(const float* images, const float* patch_weight, const float* patch_bias,
                      const float* cls_token, const float* pos_embed, float* output, int B, int C,
                      int H, int W, int P, int D) {
    if (B <= 0 || C <= 0 || H <= 0 || W <= 0 || P <= 0 || D <= 0) {
        return;
    }

    const int gh = H / P;
    const int gw = W / P;
    const int N = gh * gw;

    const int cls_blocks = (B * D + kThreads - 1) / kThreads;
    vit_cls_baseline_kernel<<<cls_blocks, kThreads>>>(cls_token, pos_embed, output, B, N + 1, D);

    const size_t total_patches_d =
        static_cast<size_t>(B) * static_cast<size_t>(N) * static_cast<size_t>(D);
    if (total_patches_d > 0) {
        const unsigned int patch_blocks =
            static_cast<unsigned int>((total_patches_d + kThreads - 1) / kThreads);
        vit_patch_baseline_kernel<<<patch_blocks, kThreads>>>(
            images, patch_weight, patch_bias, pos_embed, output, B, C, H, W, P, D, gw, N);
    }
}
