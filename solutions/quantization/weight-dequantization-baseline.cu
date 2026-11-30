#include <cuda_runtime.h>
#include <cstddef>

namespace {

// Row-major naive baseline: each thread computes 1 element via integer division for tile indices,
// launched as 1D blocks along rows with 32 threads per block.
__global__ void weight_dequant_baseline_kernel(const float* X,
                                               const float* S,
                                               float* Y,
                                               int M,
                                               int N,
                                               int tile_size) {
    const size_t total = static_cast<size_t>(M) * static_cast<size_t>(N);
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }

    const int row = static_cast<int>(idx / static_cast<size_t>(N));
    const int col = static_cast<int>(idx % static_cast<size_t>(N));
    const int scale_cols = (N + tile_size - 1) / tile_size;
    const int s_row = row / tile_size;
    const int s_col = col / tile_size;
    Y[idx] = X[idx] * S[s_row * scale_cols + s_col];
}

}  // namespace

// X, S, Y are device pointers
extern "C" void solve(const float* X, const float* S, float* Y, int M, int N, int TILE_SIZE) {
    if (M <= 0 || N <= 0 || TILE_SIZE <= 0) {
        return;
    }

    constexpr unsigned int kThreads = 256;
    const size_t total = static_cast<size_t>(M) * static_cast<size_t>(N);
    const unsigned int blocks = static_cast<unsigned int>((total + kThreads - 1) / kThreads);
    weight_dequant_baseline_kernel<<<blocks, kThreads>>>(X, S, Y, M, N, TILE_SIZE);
}
