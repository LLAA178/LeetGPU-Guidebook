#include <cuda_runtime.h>

#include <cstddef>

namespace {

constexpr int kWarpSize = 32;
constexpr int kThreads = 256;
constexpr int kWarps = kThreads / kWarpSize;
constexpr unsigned kFullMask = 0xffffffffu;

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(kFullMask, val, offset);
    }
    return val;
}

__global__ __launch_bounds__(kThreads) void layernorm_bwd_baseline_dx_kernel(
    const float* __restrict__ x,
    const float* __restrict__ gamma,
    const float* __restrict__ mean,
    const float* __restrict__ rstd,
    const float* __restrict__ dy,
    float* __restrict__ dx,
    int C,
    float inv_c) {
    __shared__ float s_sum_g[kWarps];
    __shared__ float s_sum_gx[kWarps];
    __shared__ float s_mean_g;
    __shared__ float s_proj;

    const int tid = threadIdx.x;
    const int lane = tid & (kWarpSize - 1);
    const int warp = tid >> 5;
    const int row = blockIdx.x;
    const size_t row_off = static_cast<size_t>(row) * static_cast<size_t>(C);

    const float mu = mean[row];
    const float rs = rstd[row];
    const float* __restrict__ row_x = x + row_off;
    const float* __restrict__ row_dy = dy + row_off;
    float* __restrict__ row_dx = dx + row_off;

    // Pass 1 over row: compute mean_g and proj.
    float sum_g = 0.0f;
    float sum_gx = 0.0f;
    for (int j = tid; j < C; j += kThreads) {
        const float xhat = (row_x[j] - mu) * rs;
        const float g = row_dy[j] * gamma[j];
        sum_g += g;
        sum_gx = fmaf(g, xhat, sum_gx);
    }

    sum_g = warp_reduce_sum(sum_g);
    sum_gx = warp_reduce_sum(sum_gx);
    if (lane == 0) {
        s_sum_g[warp] = sum_g;
        s_sum_gx[warp] = sum_gx;
    }
    __syncthreads();

    if (warp == 0) {
        float bg = (lane < kWarps) ? s_sum_g[lane] : 0.0f;
        float bgx = (lane < kWarps) ? s_sum_gx[lane] : 0.0f;
        bg = warp_reduce_sum(bg);
        bgx = warp_reduce_sum(bgx);
        if (lane == 0) {
            s_mean_g = bg * inv_c;
            s_proj = bgx * inv_c;
        }
    }
    __syncthreads();

    const float mean_g = s_mean_g;
    const float proj = s_proj;

    // Pass 2 over row: write dx.
    for (int j = tid; j < C; j += kThreads) {
        const float xhat = (row_x[j] - mu) * rs;
        const float g = row_dy[j] * gamma[j];
        row_dx[j] = rs * (g - mean_g - xhat * proj);
    }
}

__global__ __launch_bounds__(kThreads) void layernorm_bwd_baseline_dg_db_kernel(
    const float* __restrict__ x,
    const float* __restrict__ mean,
    const float* __restrict__ rstd,
    const float* __restrict__ dy,
    float* __restrict__ dgamma,
    float* __restrict__ dbeta,
    int N,
    int C) {
    // 2D tile: 32 columns x 8 row-workers = 256 threads for coalesced global reads!
    __shared__ double s_dg[8][33];
    __shared__ double s_db[8][33];

    const int col_lane = threadIdx.x & 31;
    const int row_worker = threadIdx.x >> 5;
    const int col = blockIdx.x * 32 + col_lane;

    double acc_dg = 0.0;
    double acc_db = 0.0;

    if (col < C) {
        for (int row = row_worker; row < N; row += 8) {
            const size_t idx = static_cast<size_t>(row) * static_cast<size_t>(C) +
                               static_cast<size_t>(col);
            const float xhat = (x[idx] - mean[row]) * rstd[row];
            const float dy_v = dy[idx];
            acc_dg += static_cast<double>(dy_v) * static_cast<double>(xhat);
            acc_db += static_cast<double>(dy_v);
        }
    }

    s_dg[row_worker][col_lane] = acc_dg;
    s_db[row_worker][col_lane] = acc_db;
    __syncthreads();

    if (row_worker == 0 && col < C) {
        double sum_dg = 0.0;
        double sum_db = 0.0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            sum_dg += s_dg[w][col_lane];
            sum_db += s_db[w][col_lane];
        }
        dgamma[col] = static_cast<float>(sum_dg);
        dbeta[col] = static_cast<float>(sum_db);
    }
}

}  // namespace

extern "C" void solve(const float* x, const float* gamma, const float* mean, const float* rstd,
                      const float* dy, float* dx, float* dgamma, float* dbeta, int N, int C) {
    if (N <= 0 || C <= 0) {
        return;
    }
    const float inv_c = 1.0f / static_cast<float>(C);
    layernorm_bwd_baseline_dx_kernel<<<N, kThreads>>>(x, gamma, mean, rstd, dy, dx, C, inv_c);

    const int col_blocks = (C + 31) / 32;
    layernorm_bwd_baseline_dg_db_kernel<<<col_blocks, kThreads>>>(
        x, mean, rstd, dy, dgamma, dbeta, N, C);
}
