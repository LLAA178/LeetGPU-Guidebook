#include <cuda_runtime.h>

#include <cstddef>

namespace {

__global__ __launch_bounds__(256) void matrix_add_baseline_kernel(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ C,
    size_t total) {
    const size_t idx =
        static_cast<size_t>(blockIdx.x) * 256u + static_cast<size_t>(threadIdx.x);
    if (idx < total) {
        C[idx] = A[idx] + B[idx];
    }
}

}  // namespace

extern "C" void solve(const float* A, const float* B, float* C, int N) {
    if (N <= 0) {
        return;
    }

    const size_t total = static_cast<size_t>(N) * static_cast<size_t>(N);
    const unsigned int threads = 256;
    const unsigned int blocks = static_cast<unsigned int>((total + 255u) / 256u);

    matrix_add_baseline_kernel<<<blocks, threads>>>(A, B, C, total);
}
