// Mean Squared Error — Block-Reduction CUDA Baseline

#include <cuda_runtime.h>

namespace {

constexpr int kThreads = 256;
constexpr int kMaxBlocks = 4096;

__global__ __launch_bounds__(kThreads) void mse_baseline_kernel(
    const float* __restrict__ predictions,
    const float* __restrict__ targets,
    float* __restrict__ mse,
    float inv_n,
    int n) {
    __shared__ double s_sum[kThreads];

    const int tid = threadIdx.x;
    const int global_tid = blockIdx.x * kThreads + tid;
    const int stride = kThreads * gridDim.x;

    double local_sum = 0.0;
    for (int i = global_tid; i < n; i += stride) {
        const float diff = predictions[i] - targets[i];
        local_sum += static_cast<double>(diff * diff);
    }
    s_sum[tid] = local_sum;
    __syncthreads();

    for (int offset = kThreads / 2; offset > 0; offset >>= 1) {
        if (tid < offset) {
            s_sum[tid] += s_sum[tid + offset];
        }
        __syncthreads();
    }

    if (tid == 0) {
        const float block_mean = static_cast<float>(s_sum[0] * static_cast<double>(inv_n));
        atomicAdd(mse, block_mean);
    }
}

}  // namespace

// predictions, targets, mse are device pointers
extern "C" void solve(const float* predictions, const float* targets, float* mse, int N) {
    if (N <= 0) {
        return;
    }

    int blocks = (N + kThreads - 1) / kThreads;
    if (blocks > kMaxBlocks) {
        blocks = kMaxBlocks;
    }

    cudaMemsetAsync(mse, 0, sizeof(float));
    const float inv_n = 1.0f / static_cast<float>(N);
    mse_baseline_kernel<<<blocks, kThreads>>>(predictions, targets, mse, inv_n, N);
}
