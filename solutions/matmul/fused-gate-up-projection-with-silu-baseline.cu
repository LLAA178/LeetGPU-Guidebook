#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>

namespace {

constexpr int kTile = 16;
constexpr int kThreads = 256;

__global__ __launch_bounds__(kThreads) void gate_up_gemm_baseline_kernel(
    const float* __restrict__ x,
    const float* __restrict__ W_gate_up,
    float* __restrict__ proj,
    int M,
    int H,
    int N2) {
    __shared__ float sX[kTile][kTile];
    __shared__ float sW[kTile][kTile + 1];

    const int tx = threadIdx.x & 15;
    const int ty = threadIdx.x >> 4;
    const int row = static_cast<int>(blockIdx.y) * kTile + ty;
    const int col = static_cast<int>(blockIdx.x) * kTile + tx;

    float acc = 0.0f;
    for (int k0 = 0; k0 < H; k0 += kTile) {
        sX[ty][tx] = (row < M && (k0 + tx) < H)
            ? x[static_cast<size_t>(row) * H + (k0 + tx)]
            : 0.0f;
        sW[ty][tx] = ((k0 + ty) < H && col < N2)
            ? W_gate_up[static_cast<size_t>(k0 + ty) * N2 + col]
            : 0.0f;
        __syncthreads();

        #pragma unroll
        for (int k = 0; k < kTile; ++k) {
            acc = fmaf(sX[ty][k], sW[k][tx], acc);
        }
        __syncthreads();
    }

    if (row < M && col < N2) {
        proj[static_cast<size_t>(row) * N2 + col] = acc;
    }
}

__global__ __launch_bounds__(kThreads) void silu_mul_baseline_kernel(
    const float* __restrict__ proj,
    float* __restrict__ output,
    int M,
    int I) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * kThreads + threadIdx.x;
    const size_t total = static_cast<size_t>(M) * static_cast<size_t>(I);
    if (idx >= total) {
        return;
    }

    const int m = static_cast<int>(idx / static_cast<size_t>(I));
    const int i = static_cast<int>(idx % static_cast<size_t>(I));
    const size_t row_off = static_cast<size_t>(m) * static_cast<size_t>(2 * I);
    const float gate = proj[row_off + i];
    const float up = proj[row_off + I + i];
    output[idx] = (gate / (1.0f + expf(-gate))) * up;
}

}  // namespace

extern "C" void solve(const float* x, const float* W_gate_up, float* output, int M, int H, int I) {
    if (M <= 0 || H <= 0 || I <= 0) {
        return;
    }

    const int N2 = 2 * I;
    const size_t proj_elems = static_cast<size_t>(M) * static_cast<size_t>(N2);
    float* d_proj = nullptr;
    cudaMallocAsync(&d_proj, proj_elems * sizeof(float), 0);

    const dim3 gemm_grid(static_cast<unsigned int>((N2 + kTile - 1) / kTile),
                         static_cast<unsigned int>((M + kTile - 1) / kTile));
    gate_up_gemm_baseline_kernel<<<gemm_grid, kThreads>>>(x, W_gate_up, d_proj, M, H, N2);

    const size_t out_elems = static_cast<size_t>(M) * static_cast<size_t>(I);
    const unsigned int act_blocks =
        static_cast<unsigned int>((out_elems + kThreads - 1) / kThreads);
    silu_mul_baseline_kernel<<<act_blocks, kThreads>>>(d_proj, output, M, I);

    cudaFreeAsync(d_proj, 0);
}
