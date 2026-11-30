#include <cuda_runtime.h>
#include <cmath>

namespace {

constexpr int kThreads = 256;
constexpr int kMaxRows = 65536;

__device__ float g_rstd[kMaxRows];

__global__ void rmsnorm_bwd_dx_kernel(const float* __restrict__ x,
                                      const float* __restrict__ weight,
                                      const float* __restrict__ dy,
                                      float* __restrict__ dx,
                                      int C,
                                      float eps) {
    __shared__ float s_sum[kThreads];

    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const size_t row_off = static_cast<size_t>(row) * static_cast<size_t>(C);
    const float* x_row = x + row_off;
    const float* dy_row = dy + row_off;
    float* dx_row = dx + row_off;

    float sq_sum = 0.0f;
    for (int j = tid; j < C; j += kThreads) {
        const float xv = x_row[j];
        sq_sum += xv * xv;
    }
    s_sum[tid] = sq_sum;
    __syncthreads();

    for (int offset = kThreads / 2; offset > 0; offset >>= 1) {
        if (tid < offset) {
            s_sum[tid] += s_sum[tid + offset];
        }
        __syncthreads();
    }
    const float rstd = rsqrtf(s_sum[0] / static_cast<float>(C) + eps);
    if (tid == 0) {
        g_rstd[row] = rstd;
    }
    __syncthreads();

    float dot_sum = 0.0f;
    for (int j = tid; j < C; j += kThreads) {
        const float g = dy_row[j] * weight[j];
        const float xhat = x_row[j] * rstd;
        dot_sum += g * xhat;
    }
    s_sum[tid] = dot_sum;
    __syncthreads();

    for (int offset = kThreads / 2; offset > 0; offset >>= 1) {
        if (tid < offset) {
            s_sum[tid] += s_sum[tid + offset];
        }
        __syncthreads();
    }
    const float proj = s_sum[0] / static_cast<float>(C);

    for (int j = tid; j < C; j += kThreads) {
        const float g = dy_row[j] * weight[j];
        const float xhat = x_row[j] * rstd;
        dx_row[j] = rstd * (g - xhat * proj);
    }
}

__global__ void rmsnorm_bwd_dweight_kernel(const float* __restrict__ x,
                                           const float* __restrict__ dy,
                                           float* __restrict__ dweight,
                                           int N,
                                           int C) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= C) {
        return;
    }

    double acc = 0.0;
    for (int i = 0; i < N; ++i) {
        const size_t idx = static_cast<size_t>(i) * static_cast<size_t>(C) + static_cast<size_t>(col);
        acc += static_cast<double>(dy[idx] * (x[idx] * g_rstd[i]));
    }
    dweight[col] = static_cast<float>(acc);
}

}  // namespace

// x, weight, dy, dx, dweight are device pointers
extern "C" void solve(const float* x,
                      const float* weight,
                      const float* dy,
                      float* dx,
                      float* dweight,
                      int N,
                      int C,
                      float eps) {
    if (N <= 0 || C <= 0) {
        return;
    }

    rmsnorm_bwd_dx_kernel<<<N, kThreads>>>(x, weight, dy, dx, C, eps);

    const int col_blocks = (C + kThreads - 1) / kThreads;
    rmsnorm_bwd_dweight_kernel<<<col_blocks, kThreads>>>(x, dy, dweight, N, C);
}
