#include <cuda_runtime.h>
#include <cmath>
#include <cstddef>

namespace {

constexpr int kWarp = 32;
constexpr int kThreads = 256;
constexpr int kWarps = kThreads / kWarp;
constexpr unsigned kFullMask = 0xffffffffu;

__device__ __forceinline__ double block_reduce_sum_f64(double val, double* s_warp) {
    const int lane = threadIdx.x & (kWarp - 1);
    const int warp = threadIdx.x / kWarp;

    #pragma unroll
    for (int offset = kWarp / 2; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(kFullMask, val, offset);
    }
    if (lane == 0) {
        s_warp[warp] = val;
    }
    __syncthreads();

    double sum = 0.0;
    if (warp == 0) {
        sum = (lane < kWarps) ? s_warp[lane] : 0.0;
        #pragma unroll
        for (int offset = kWarp / 2; offset > 0; offset >>= 1) {
            sum += __shfl_down_sync(kFullMask, sum, offset);
        }
    }
    return sum;
}

// Baseline: 1 block per channel `c`, two strided passes over `N` for mean & variance, third pass to write
__global__ __launch_bounds__(kThreads) void batch_norm_baseline_kernel(
    const float* __restrict__ input,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    float* __restrict__ output,
    int n,
    int c,
    float eps) {
    __shared__ double s_warp[kWarps];
    __shared__ double s_mean;
    __shared__ float s_mean_hi;
    __shared__ float s_mean_lo;
    __shared__ float s_scale;

    const int ch = blockIdx.x;
    const int tid = threadIdx.x;

    double sum = 0.0;
    for (int row = tid; row < n; row += kThreads) {
        sum += static_cast<double>(input[static_cast<size_t>(row) * c + ch]);
    }
    sum = block_reduce_sum_f64(sum, s_warp);
    if (tid == 0) {
        const double mu = sum / static_cast<double>(n);
        s_mean = mu;
        const float m_hi = static_cast<float>(mu);
        s_mean_hi = m_hi;
        s_mean_lo = static_cast<float>(mu - static_cast<double>(m_hi));
    }
    __syncthreads();

    const double mean = s_mean;
    double sq_sum = 0.0;
    for (int row = tid; row < n; row += kThreads) {
        const double d = static_cast<double>(input[static_cast<size_t>(row) * c + ch]) - mean;
        sq_sum += d * d;
    }
    sq_sum = block_reduce_sum_f64(sq_sum, s_warp);
    if (tid == 0) {
        const double var = sq_sum / static_cast<double>(n);
        const double inv_std = rsqrt(var + static_cast<double>(eps));
        s_scale = static_cast<float>(static_cast<double>(gamma[ch]) * inv_std);
    }
    __syncthreads();

    const float mean_hi = s_mean_hi;
    const float mean_lo = s_mean_lo;
    const float scale = s_scale;
    const float b = beta[ch];
    for (int row = tid; row < n; row += kThreads) {
        const size_t idx = static_cast<size_t>(row) * c + ch;
        output[idx] = fmaf((input[idx] - mean_hi) - mean_lo, scale, b);
    }
}

}  // namespace

// input, gamma, beta, output are device pointers
extern "C" void solve(const float* input, const float* gamma, const float* beta, float* output,
                      int N, int C, float eps) {
    if (N <= 0 || C <= 0) {
        return;
    }

    batch_norm_baseline_kernel<<<static_cast<unsigned>(C), kThreads>>>(
        input, gamma, beta, output, N, C, eps);
}
