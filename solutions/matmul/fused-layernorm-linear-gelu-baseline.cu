#include <cuda_runtime.h>
#include <cmath>
#include <cstddef>

namespace {

constexpr int kNormThreads = 256;
constexpr int kTile = 16;
constexpr float kInvSqrt2 = 0.7071067811865475244f;

struct BaselineLnWorkspace {
    float* xn = nullptr;
    size_t cap = 0;
};

void ensure_ln_workspace(BaselineLnWorkspace& ws, size_t elems) {
    if (elems > ws.cap) {
        if (ws.xn != nullptr) cudaFree(ws.xn);
        cudaMalloc(&ws.xn, elems * sizeof(float));
        ws.cap = elems;
    }
}

__global__ void layernorm_baseline_kernel(const float* __restrict__ x,
                                          const float* __restrict__ gamma,
                                          const float* __restrict__ beta,
                                          float* __restrict__ xn,
                                          int M,
                                          int K,
                                          float eps) {
    __shared__ float s_buf[kNormThreads];

    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;

    const int tid = static_cast<int>(threadIdx.x);
    const float* row_x = x + static_cast<size_t>(m) * static_cast<size_t>(K);
    float* row_xn = xn + static_cast<size_t>(m) * static_cast<size_t>(K);

    float sum = 0.0f;
    for (int k = tid; k < K; k += kNormThreads) {
        sum += row_x[k];
    }
    s_buf[tid] = sum;
    __syncthreads();
    for (int s = kNormThreads / 2; s > 0; s >>= 1) {
        if (tid < s) s_buf[tid] += s_buf[tid + s];
        __syncthreads();
    }
    const float mean = s_buf[0] / static_cast<float>(K);

    float sq = 0.0f;
    for (int k = tid; k < K; k += kNormThreads) {
        const float d = row_x[k] - mean;
        sq = fmaf(d, d, sq);
    }
    s_buf[tid] = sq;
    __syncthreads();
    for (int s = kNormThreads / 2; s > 0; s >>= 1) {
        if (tid < s) s_buf[tid] += s_buf[tid + s];
        __syncthreads();
    }
    const float inv_std = rsqrtf(s_buf[0] / static_cast<float>(K) + eps);

    for (int k = tid; k < K; k += kNormThreads) {
        row_xn[k] = (row_x[k] - mean) * inv_std * gamma[k] + beta[k];
    }
}

__global__ void linear_gelu_baseline_kernel(const float* __restrict__ xn,
                                            const float* __restrict__ W,
                                            const float* __restrict__ bias,
                                            float* __restrict__ y,
                                            int M,
                                            int K,
                                            int N) {
    __shared__ float sA[kTile][kTile];
    __shared__ float sB[kTile][kTile];

    const int row = static_cast<int>(blockIdx.y) * kTile + static_cast<int>(threadIdx.y);
    const int col = static_cast<int>(blockIdx.x) * kTile + static_cast<int>(threadIdx.x);

    float acc = 0.0f;
    for (int k0 = 0; k0 < K; k0 += kTile) {
        const int ak = k0 + static_cast<int>(threadIdx.x);
        const int bk = k0 + static_cast<int>(threadIdx.y);
        sA[threadIdx.y][threadIdx.x] =
            (row < M && ak < K) ? xn[static_cast<size_t>(row) * static_cast<size_t>(K) + ak] : 0.0f;
        sB[threadIdx.y][threadIdx.x] =
            (bk < K && col < N) ? W[static_cast<size_t>(bk) * static_cast<size_t>(N) + col] : 0.0f;
        __syncthreads();

        #pragma unroll
        for (int kk = 0; kk < kTile; ++kk) {
            acc = fmaf(sA[threadIdx.y][kk], sB[kk][threadIdx.x], acc);
        }
        __syncthreads();
    }

    if (row < M && col < N) {
        const float h = acc + bias[col];
        y[static_cast<size_t>(row) * static_cast<size_t>(N) + col] =
            0.5f * h * (1.0f + erff(h * kInvSqrt2));
    }
}

}  // namespace

// x, gamma, beta, W, bias, y are device pointers
extern "C" void solve(const float* x, const float* gamma, const float* beta, const float* W,
                      const float* bias, float* y, int M, int K, int N, float eps) {
    if (M <= 0 || K <= 0 || N <= 0) {
        return;
    }

    static BaselineLnWorkspace ws;
    ensure_ln_workspace(ws, static_cast<size_t>(M) * static_cast<size_t>(K));

    layernorm_baseline_kernel<<<static_cast<unsigned int>(M), kNormThreads>>>(
        x, gamma, beta, ws.xn, M, K, eps);

    const dim3 block(kTile, kTile);
    const dim3 grid(static_cast<unsigned int>((N + kTile - 1) / kTile),
                    static_cast<unsigned int>((M + kTile - 1) / kTile));
    linear_gelu_baseline_kernel<<<grid, block>>>(ws.xn, W, bias, y, M, K, N);
}
