#include <cuda_runtime.h>

#include <cstddef>

namespace {

constexpr int kTile = 16;
constexpr int kThreads = 256;

__global__ __launch_bounds__(kThreads) void base_gemm_baseline_kernel(
    const float* __restrict__ x,
    const float* __restrict__ W,
    float* __restrict__ y,
    int T,
    int K,
    int N) {
    __shared__ float sX[kTile][kTile];
    __shared__ float sW[kTile][kTile + 1];

    const int tx = threadIdx.x & 15;
    const int ty = threadIdx.x >> 4;
    const int row = static_cast<int>(blockIdx.y) * kTile + ty;
    const int col = static_cast<int>(blockIdx.x) * kTile + tx;

    float acc = 0.0f;
    for (int k0 = 0; k0 < K; k0 += kTile) {
        sX[ty][tx] = (row < T && (k0 + tx) < K)
            ? x[static_cast<size_t>(row) * K + (k0 + tx)]
            : 0.0f;
        sW[ty][tx] = ((k0 + ty) < K && col < N)
            ? W[static_cast<size_t>(k0 + ty) * N + col]
            : 0.0f;
        __syncthreads();

        #pragma unroll
        for (int k = 0; k < kTile; ++k) {
            acc = fmaf(sX[ty][k], sW[k][tx], acc);
        }
        __syncthreads();
    }

    if (row < T && col < N) {
        y[static_cast<size_t>(row) * N + col] = acc;
    }
}

__global__ __launch_bounds__(kThreads) void lora_shrink_baseline_kernel(
    const float* __restrict__ x,
    const float* __restrict__ A,
    const int* __restrict__ adapter_ids,
    float* __restrict__ shrink,
    int T,
    int K,
    int R,
    int L) {
    const int idx = static_cast<int>(blockIdx.x) * kThreads + threadIdx.x;
    if (idx >= T * R) {
        return;
    }

    const int t = idx / R;
    const int r = idx - t * R;
    const int id = adapter_ids[t];
    if (id < 0 || id >= L) {
        shrink[idx] = 0.0f;
        return;
    }

    const float* x_row = x + static_cast<size_t>(t) * K;
    const float* A_mat = A + static_cast<size_t>(id) * K * R + r;
    float acc = 0.0f;
    for (int k = 0; k < K; ++k) {
        acc = fmaf(x_row[k], A_mat[static_cast<size_t>(k) * R], acc);
    }
    shrink[idx] = acc;
}

__global__ __launch_bounds__(kThreads) void lora_expand_add_baseline_kernel(
    const float* __restrict__ shrink,
    const float* __restrict__ B,
    const int* __restrict__ adapter_ids,
    float* __restrict__ y,
    int T,
    int N,
    int R,
    int L,
    float scale) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * kThreads + threadIdx.x;
    const size_t total = static_cast<size_t>(T) * static_cast<size_t>(N);
    if (idx >= total) {
        return;
    }

    const int t = static_cast<int>(idx / static_cast<size_t>(N));
    const int n = static_cast<int>(idx % static_cast<size_t>(N));
    const int id = adapter_ids[t];
    if (id < 0 || id >= L) {
        return;
    }

    const float* s_row = shrink + static_cast<size_t>(t) * R;
    const float* B_mat = B + static_cast<size_t>(id) * R * N + n;
    float acc = 0.0f;
    for (int r = 0; r < R; ++r) {
        acc = fmaf(s_row[r], B_mat[static_cast<size_t>(r) * N], acc);
    }
    y[idx] += scale * acc;
}

}  // namespace

extern "C" void solve(const float* x, const float* W, const float* A, const float* B,
                      const int* adapter_ids, float* y, int T, int K, int N, int R, int L,
                      float scale) {
    if (T <= 0 || K <= 0 || N <= 0) {
        return;
    }

    const dim3 base_grid(static_cast<unsigned int>((N + kTile - 1) / kTile),
                         static_cast<unsigned int>((T + kTile - 1) / kTile));
    base_gemm_baseline_kernel<<<base_grid, kThreads>>>(x, W, y, T, K, N);

    if (R <= 0 || L <= 0 || scale == 0.0f) {
        return;
    }

    float* d_shrink = nullptr;
    const size_t shrink_elems = static_cast<size_t>(T) * static_cast<size_t>(R);
    cudaMallocAsync(&d_shrink, shrink_elems * sizeof(float), 0);

    const unsigned int sh_blocks =
        static_cast<unsigned int>((shrink_elems + kThreads - 1) / kThreads);
    lora_shrink_baseline_kernel<<<sh_blocks, kThreads>>>(x, A, adapter_ids, d_shrink, T, K, R, L);

    const size_t out_elems = static_cast<size_t>(T) * static_cast<size_t>(N);
    const unsigned int ex_blocks =
        static_cast<unsigned int>((out_elems + kThreads - 1) / kThreads);
    lora_expand_add_baseline_kernel<<<ex_blocks, kThreads>>>(
        d_shrink, B, adapter_ids, y, T, N, R, L, scale);

    cudaFreeAsync(d_shrink, 0);
}
