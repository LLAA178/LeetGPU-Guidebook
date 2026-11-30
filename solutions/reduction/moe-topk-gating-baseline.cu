#include <cuda_runtime.h>
#include <cmath>
#include <limits>

namespace {

constexpr int kThreads = 256;

__device__ __forceinline__ bool is_better(float val_a, int idx_a, float val_b, int idx_b) {
    return (val_a > val_b) || (val_a == val_b && idx_a < idx_b);
}

__global__ void moe_topk_gating_baseline_kernel(const float* __restrict__ logits,
                                                float* __restrict__ topk_weights,
                                                int* __restrict__ topk_indices,
                                                int M,
                                                int E,
                                                int k) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M) {
        return;
    }

    const float* row_logits = logits + static_cast<size_t>(row) * static_cast<size_t>(E);
    float* row_weights = topk_weights + static_cast<size_t>(row) * static_cast<size_t>(k);
    int* row_indices = topk_indices + static_cast<size_t>(row) * static_cast<size_t>(k);

    const float neg_inf = -INFINITY;

    for (int sel = 0; sel < k; ++sel) {
        float best_val = neg_inf;
        int best_idx = E;
        for (int e = 0; e < E; ++e) {
            bool already_picked = false;
            for (int prev = 0; prev < sel; ++prev) {
                if (row_indices[prev] == e) {
                    already_picked = true;
                    break;
                }
            }
            if (already_picked) {
                continue;
            }
            const float val = row_logits[e];
            if (best_idx == E || is_better(val, e, best_val, best_idx)) {
                best_val = val;
                best_idx = e;
            }
        }
        row_weights[sel] = best_val;
        row_indices[sel] = best_idx;
    }

    const float max_val = row_weights[0];
    float sum_exp = 0.0f;
    for (int sel = 0; sel < k; ++sel) {
        const float ex = expf(row_weights[sel] - max_val);
        row_weights[sel] = ex;
        sum_exp += ex;
    }
    const float inv_sum = 1.0f / sum_exp;
    for (int sel = 0; sel < k; ++sel) {
        row_weights[sel] *= inv_sum;
    }
}

}  // namespace

// logits, topk_weights, topk_indices are device pointers
extern "C" void solve(const float* logits,
                      float* topk_weights,
                      int* topk_indices,
                      int M,
                      int E,
                      int k) {
    if (M <= 0 || E <= 0 || k <= 0) {
        return;
    }
    if (k > E) {
        k = E;
    }

    const int blocks = (M + kThreads - 1) / kThreads;
    moe_topk_gating_baseline_kernel<<<blocks, kThreads>>>(
        logits, topk_weights, topk_indices, M, E, k);
}
