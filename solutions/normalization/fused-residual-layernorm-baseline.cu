#include <cuda_runtime.h>
#include <cstddef>

namespace {

constexpr int kWarpSize = 32;
constexpr int kThreads = 256;
constexpr unsigned kFullMask = 0xffffffffu;

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(kFullMask, val, offset);
    }
    return val;
}

template <int kBlockThreads>
__device__ __forceinline__ float block_allreduce_sum(float val) {
    constexpr int kNumWarps = kBlockThreads / kWarpSize;
    __shared__ float s_warp_sums[kNumWarps];
    __shared__ float s_total;

    const int tid = threadIdx.x;
    const int lane = tid & (kWarpSize - 1);
    const int warp = tid >> 5;

    val = warp_reduce_sum(val);
    if (lane == 0) {
        s_warp_sums[warp] = val;
    }
    __syncthreads();

    if (warp == 0) {
        float block_sum = (lane < kNumWarps) ? s_warp_sums[lane] : 0.0f;
        block_sum = warp_reduce_sum(block_sum);
        if (lane == 0) {
            s_total = block_sum;
        }
    }
    __syncthreads();

    return s_total;
}

__global__ __launch_bounds__(kThreads) void fused_residual_layernorm_baseline_kernel(
    const float* __restrict__ x,
    const float* __restrict__ residual,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    float* __restrict__ y,
    float* __restrict__ residual_out,
    float* __restrict__ mean,
    float* __restrict__ rstd,
    int C,
    float inv_c,
    float eps) {
    const int tid = threadIdx.x;
    const int row = blockIdx.x;
    const size_t row_offset = static_cast<size_t>(row) * static_cast<size_t>(C);

    const float* __restrict__ row_x = x + row_offset;
    const float* __restrict__ row_res = residual + row_offset;
    float* __restrict__ row_res_out = residual_out + row_offset;
    float* __restrict__ row_y = y + row_offset;

    float sum = 0.0f;
    for (int j = tid; j < C; j += kThreads) {
        const float h = row_x[j] + row_res[j];
        row_res_out[j] = h;
        sum += h;
    }

    const float mu = block_allreduce_sum<kThreads>(sum) * inv_c;

    float var_sum = 0.0f;
    for (int j = tid; j < C; j += kThreads) {
        const float diff = row_res_out[j] - mu;
        var_sum = fmaf(diff, diff, var_sum);
    }

    const float r = rsqrtf(block_allreduce_sum<kThreads>(var_sum) * inv_c + eps);
    if (tid == 0) {
        mean[row] = mu;
        rstd[row] = r;
    }

    for (int j = tid; j < C; j += kThreads) {
        const float h = row_res_out[j];
        row_y[j] = fmaf((h - mu) * r, gamma[j], beta[j]);
    }
}

}  // namespace

// x, residual, gamma, beta, y, residual_out, mean, rstd are device pointers
extern "C" void solve(const float* x, const float* residual, const float* gamma, const float* beta,
                      float* y, float* residual_out, float* mean, float* rstd, int N, int C,
                      float eps) {
    if (N <= 0 || C <= 0) {
        return;
    }
    const float inv_c = 1.0f / static_cast<float>(C);
    fused_residual_layernorm_baseline_kernel<<<N, kThreads>>>(
        x, residual, gamma, beta, y, residual_out, mean, rstd, C, inv_c, eps);
}
