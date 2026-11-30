#include <cuda_runtime.h>
#include <cstddef>

namespace {

constexpr int kBaselineThreads = 256;

// One block per expert scans t = 0 .. T - 1 in ascending order and copies matching token rows.
__global__ void moe_token_dispatch_baseline_kernel(
    const float* __restrict__ x,
    const int* __restrict__ expert_idx,
    float* __restrict__ dispatched_x,
    int* __restrict__ token_counts,
    int T,
    int D,
    int capacity) {
    const int e = blockIdx.x;
    const int tid = threadIdx.x;

    int slot = 0;
    for (int t = 0; t < T; ++t) {
        if (expert_idx[t] == e) {
            if (slot < capacity) {
                const size_t src_base = static_cast<size_t>(t) * static_cast<size_t>(D);
                const size_t dst_base =
                    (static_cast<size_t>(e) * static_cast<size_t>(capacity) + static_cast<size_t>(slot)) *
                    static_cast<size_t>(D);
                for (int d = tid; d < D; d += kBaselineThreads) {
                    dispatched_x[dst_base + d] = x[src_base + d];
                }
            }
            ++slot;
        }
    }

    if (tid == 0) {
        token_counts[e] = slot;
    }
}

}  // namespace

// x, expert_idx, dispatched_x, token_counts are device pointers
extern "C" void solve(const float* x, const int* expert_idx, float* dispatched_x,
                      int* token_counts, int T, int D, int E, int capacity) {
    if (E <= 0) {
        return;
    }
    if (T <= 0 || D <= 0) {
        cudaMemsetAsync(token_counts, 0, static_cast<size_t>(E) * sizeof(int));
        return;
    }

    moe_token_dispatch_baseline_kernel<<<E, kBaselineThreads>>>(
        x, expert_idx, dispatched_x, token_counts, T, D, capacity);
}
