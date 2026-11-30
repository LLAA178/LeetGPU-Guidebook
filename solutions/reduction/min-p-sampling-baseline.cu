#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>

namespace {

constexpr int kWarpSize = 32;
constexpr int kThreads = 256;
constexpr int kWarps = kThreads / kWarpSize;
constexpr unsigned kFullMask = 0xffffffffu;

__device__ __forceinline__ float warp_reduce_max(float val) {
    #pragma unroll
    for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_down_sync(kFullMask, val, offset));
    }
    return val;
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(kFullMask, val, offset);
    }
    return val;
}

__global__ __launch_bounds__(kThreads) void min_p_sampling_baseline_kernel(
    const float* __restrict__ logits,
    float* __restrict__ probs,
    float min_p,
    int V) {
    __shared__ float s_warp_vals[kWarps];
    __shared__ float s_scalar;

    const int tid = threadIdx.x;
    const int lane = tid & (kWarpSize - 1);
    const int warp = tid >> 5;
    const size_t row_offset = static_cast<size_t>(blockIdx.x) * static_cast<size_t>(V);

    const float* __restrict__ row_logits = logits + row_offset;
    float* __restrict__ row_probs = probs + row_offset;

    // Pass 1: find row maximum logit.
    float local_max = -INFINITY;
    for (int j = tid; j < V; j += kThreads) {
        local_max = fmaxf(local_max, row_logits[j]);
    }
    local_max = warp_reduce_max(local_max);
    if (lane == 0) {
        s_warp_vals[warp] = local_max;
    }
    __syncthreads();

    if (warp == 0) {
        float bmax = (lane < kWarps) ? s_warp_vals[lane] : -INFINITY;
        bmax = warp_reduce_max(bmax);
        if (lane == 0) {
            s_scalar = bmax;
        }
    }
    __syncthreads();
    const float row_max = s_scalar;

    // Pass 2: sum expf(logit - row_max) for tokens meeting exp_shifted >= min_p.
    float local_sum = 0.0f;
    for (int j = tid; j < V; j += kThreads) {
        const float e = expf(row_logits[j] - row_max);
        if (e >= min_p) {
            local_sum += e;
        }
    }
    local_sum = warp_reduce_sum(local_sum);
    if (lane == 0) {
        s_warp_vals[warp] = local_sum;
    }
    __syncthreads();

    if (warp == 0) {
        float bsum = (lane < kWarps) ? s_warp_vals[lane] : 0.0f;
        bsum = warp_reduce_sum(bsum);
        if (lane == 0) {
            s_scalar = 1.0f / bsum;
        }
    }
    __syncthreads();
    const float inv_denom = s_scalar;

    // Pass 3: write renormalized probabilities for surviving tokens and 0.0f otherwise.
    for (int j = tid; j < V; j += kThreads) {
        const float e = expf(row_logits[j] - row_max);
        row_probs[j] = (e >= min_p) ? (e * inv_denom) : 0.0f;
    }
}

}  // namespace

extern "C" void solve(const float* logits, float* probs, float min_p, int B, int V) {
    if (B <= 0 || V <= 0) {
        return;
    }
    min_p_sampling_baseline_kernel<<<B, kThreads>>>(logits, probs, min_p, V);
}
