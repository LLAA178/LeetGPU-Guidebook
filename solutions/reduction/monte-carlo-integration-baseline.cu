#include <cuda_runtime.h>

namespace {

constexpr int kThreads = 256;
constexpr int kMaxBlocks = 1024;

__device__ double g_baseline_partials[kMaxBlocks];

__global__ __launch_bounds__(kThreads) void mc_stage1_kernel(const float* __restrict__ y_samples,
                                                             int n_samples) {
    __shared__ double s_sum[kThreads];

    const int tid = threadIdx.x;
    const int stride = gridDim.x * kThreads;

    double acc = 0.0;
    for (int i = blockIdx.x * kThreads + tid; i < n_samples; i += stride) {
        acc += static_cast<double>(y_samples[i]);
    }

    s_sum[tid] = acc;
    __syncthreads();

    for (int offset = kThreads / 2; offset > 0; offset >>= 1) {
        if (tid < offset) {
            s_sum[tid] += s_sum[tid + offset];
        }
        __syncthreads();
    }

    if (tid == 0) {
        g_baseline_partials[blockIdx.x] = s_sum[0];
    }
}

__global__ __launch_bounds__(kThreads) void mc_stage2_kernel(float* __restrict__ result,
                                                             int num_blocks,
                                                             double scale) {
    __shared__ double s_sum[kThreads];

    const int tid = threadIdx.x;
    double acc = 0.0;
    for (int i = tid; i < num_blocks; i += kThreads) {
        acc += g_baseline_partials[i];
    }

    s_sum[tid] = acc;
    __syncthreads();

    for (int offset = kThreads / 2; offset > 0; offset >>= 1) {
        if (tid < offset) {
            s_sum[tid] += s_sum[tid + offset];
        }
        __syncthreads();
    }

    if (tid == 0) {
        result[0] = static_cast<float>(s_sum[0] * scale);
    }
}

}  // namespace

// y_samples, result are device pointers
extern "C" void solve(const float* y_samples, float* result, float a, float b, int n_samples) {
    if (n_samples <= 0) {
        return;
    }

    int blocks = (n_samples + kThreads - 1) / kThreads;
    if (blocks < 1) blocks = 1;
    if (blocks > kMaxBlocks) blocks = kMaxBlocks;

    const double scale =
        (static_cast<double>(b) - static_cast<double>(a)) / static_cast<double>(n_samples);

    mc_stage1_kernel<<<blocks, kThreads>>>(y_samples, n_samples);
    mc_stage2_kernel<<<1, kThreads>>>(result, blocks, scale);
}
