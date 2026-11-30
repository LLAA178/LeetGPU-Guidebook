#include <cuda_runtime.h>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace {

constexpr int kBlockThreads = 256;
constexpr int kTile = 16;
constexpr float kEps = 1e-6f;

struct BaselineWorkspace {
    int8_t* qx = nullptr;
    float* x_scale = nullptr;
    size_t qx_cap = 0;
    size_t scale_cap = 0;
};

void ensure_workspace(BaselineWorkspace& ws, size_t qx_bytes, size_t m_elems) {
    if (qx_bytes > ws.qx_cap) {
        if (ws.qx != nullptr) cudaFree(ws.qx);
        cudaMalloc(&ws.qx, qx_bytes);
        ws.qx_cap = qx_bytes;
    }
    if (m_elems > ws.scale_cap) {
        if (ws.x_scale != nullptr) cudaFree(ws.x_scale);
        cudaMalloc(&ws.x_scale, m_elems * sizeof(float));
        ws.scale_cap = m_elems;
    }
}

__global__ void rmsnorm_quant_baseline_kernel(const float* __restrict__ x,
                                              const float* __restrict__ gamma,
                                              int8_t* __restrict__ qx,
                                              float* __restrict__ x_scale,
                                              int M,
                                              int K) {
    __shared__ float s_buf[kBlockThreads];

    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;

    const int tid = static_cast<int>(threadIdx.x);
    const float* row_x = x + static_cast<size_t>(m) * static_cast<size_t>(K);
    int8_t* row_q = qx + static_cast<size_t>(m) * static_cast<size_t>(K);

    float sum_sq = 0.0f;
    for (int k = tid; k < K; k += kBlockThreads) {
        const float v = row_x[k];
        sum_sq += v * v;
    }
    s_buf[tid] = sum_sq;
    __syncthreads();

    for (int stride = kBlockThreads / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_buf[tid] += s_buf[tid + stride];
        }
        __syncthreads();
    }
    const float inv_rms = rsqrtf(s_buf[0] / static_cast<float>(K) + kEps);

    float local_max = 0.0f;
    for (int k = tid; k < K; k += kBlockThreads) {
        const float y = row_x[k] * inv_rms * gamma[k];
        local_max = fmaxf(local_max, fabsf(y));
    }
    s_buf[tid] = local_max;
    __syncthreads();

    for (int stride = kBlockThreads / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_buf[tid] = fmaxf(s_buf[tid], s_buf[tid + stride]);
        }
        __syncthreads();
    }

    const float row_amax = s_buf[0];
    const float scale = row_amax / 127.0f;
    if (tid == 0) {
        x_scale[m] = scale;
    }

    const float inv_scale = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
    for (int k = tid; k < K; k += kBlockThreads) {
        int q = 0;
        if (row_amax > 0.0f) {
            const float y = row_x[k] * inv_rms * gamma[k];
            const float rq = fminf(fmaxf(rintf(y * inv_scale), -127.0f), 127.0f);
            q = static_cast<int>(rq);
        }
        row_q[k] = static_cast<int8_t>(q);
    }
}

__global__ void w8a8_gemm_baseline_kernel(const int8_t* __restrict__ qx,
                                          const int8_t* __restrict__ W,
                                          const float* __restrict__ x_scale,
                                          const float* __restrict__ w_scale,
                                          float* __restrict__ output,
                                          int M,
                                          int N,
                                          int K) {
    __shared__ int sA[kTile][kTile];
    __shared__ int sB[kTile][kTile];

    const int row = static_cast<int>(blockIdx.y) * kTile + static_cast<int>(threadIdx.y);
    const int col = static_cast<int>(blockIdx.x) * kTile + static_cast<int>(threadIdx.x);

    int acc = 0;
    for (int k0 = 0; k0 < K; k0 += kTile) {
        const int ak = k0 + static_cast<int>(threadIdx.x);
        const int bk = k0 + static_cast<int>(threadIdx.y);
        sA[threadIdx.y][threadIdx.x] =
            (row < M && ak < K) ? static_cast<int>(qx[static_cast<size_t>(row) * K + ak]) : 0;
        sB[threadIdx.y][threadIdx.x] =
            (col < N && bk < K) ? static_cast<int>(W[static_cast<size_t>(col) * K + bk]) : 0;
        __syncthreads();

        #pragma unroll
        for (int kk = 0; kk < kTile; ++kk) {
            acc += sA[threadIdx.y][kk] * sB[kk][threadIdx.x];
        }
        __syncthreads();
    }

    if (row < M && col < N) {
        output[static_cast<size_t>(row) * N + col] =
            static_cast<float>(acc) * x_scale[row] * w_scale[col];
    }
}

}  // namespace

// x, gamma, W, w_scale, output are device pointers
extern "C" void solve(const float* x, const float* gamma, const int8_t* W, const float* w_scale,
                      float* output, int M, int N, int K) {
    if (M <= 0 || N <= 0 || K <= 0) {
        return;
    }

    static BaselineWorkspace ws;
    ensure_workspace(ws, static_cast<size_t>(M) * static_cast<size_t>(K), static_cast<size_t>(M));

    rmsnorm_quant_baseline_kernel<<<static_cast<unsigned int>(M), kBlockThreads>>>(
        x, gamma, ws.qx, ws.x_scale, M, K);

    const dim3 block(kTile, kTile);
    const dim3 grid(static_cast<unsigned int>((N + kTile - 1) / kTile),
                    static_cast<unsigned int>((M + kTile - 1) / kTile));
    w8a8_gemm_baseline_kernel<<<grid, block>>>(ws.qx, W, ws.x_scale, w_scale, output, M, N, K);
}
