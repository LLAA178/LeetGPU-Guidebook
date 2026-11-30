#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>

namespace {

constexpr int kWarpSize = 32;
constexpr int kThreads = 256;
constexpr int kWarps = kThreads / kWarpSize;
constexpr unsigned kFullMask = 0xffffffffu;

__device__ __forceinline__ bool is_better_pair(float val_b, int idx_b, float val_a, int idx_a) {
    if (idx_b < 0) {
        return false;
    }
    if (idx_a < 0) {
        return true;
    }
    return (val_b > val_a) || (val_b == val_a && idx_b < idx_a);
}

__device__ __forceinline__ void warp_reduce_argmax(float* val, int* idx) {
    #pragma unroll
    for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
        const float other_val = __shfl_down_sync(kFullMask, *val, offset);
        const int other_idx = __shfl_down_sync(kFullMask, *idx, offset);
        if (is_better_pair(other_val, other_idx, *val, *idx)) {
            *val = other_val;
            *idx = other_idx;
        }
    }
}

__global__ __launch_bounds__(kThreads) void row_argmax_baseline_kernel(
    const float* __restrict__ logits,
    int* __restrict__ output,
    int V) {
    __shared__ float s_warp_vals[kWarps];
    __shared__ int s_warp_idxs[kWarps];

    const int tid = threadIdx.x;
    const int lane = tid & (kWarpSize - 1);
    const int warp = tid >> 5;
    const int row = blockIdx.x;
    const float* __restrict__ row_logits =
        logits + static_cast<size_t>(row) * static_cast<size_t>(V);

    float best_val = -INFINITY;
    int best_idx = -1;

    for (int col = tid; col < V; col += kThreads) {
        const float v = row_logits[col];
        if (best_idx < 0 || v > best_val || (v == best_val && col < best_idx)) {
            best_val = v;
            best_idx = col;
        }
    }

    warp_reduce_argmax(&best_val, &best_idx);
    if (lane == 0) {
        s_warp_vals[warp] = best_val;
        s_warp_idxs[warp] = best_idx;
    }
    __syncthreads();

    if (warp == 0) {
        float b_val = (lane < kWarps) ? s_warp_vals[lane] : -INFINITY;
        int b_idx = (lane < kWarps) ? s_warp_idxs[lane] : -1;
        warp_reduce_argmax(&b_val, &b_idx);
        if (lane == 0) {
            output[row] = b_idx;
        }
    }
}

}  // namespace

extern "C" void solve(const float* logits, int* output, int B, int V) {
    if (B <= 0 || V <= 0) {
        return;
    }
    row_argmax_baseline_kernel<<<B, kThreads>>>(logits, output, V);
}
