#include <cuda_runtime.h>
#include <cstddef>

namespace {

float* g_pow_ws = nullptr;
size_t g_pow_cap = 0;

float* ensure_pow_ws(size_t elems) {
    if (elems > g_pow_cap) {
        if (g_pow_ws != nullptr) {
            cudaFree(g_pow_ws);
            g_pow_ws = nullptr;
        }
        cudaMalloc(&g_pow_ws, elems * sizeof(float));
        g_pow_cap = elems;
    }
    return g_pow_ws;
}

__global__ __launch_bounds__(256) void copy_matrix_baseline_kernel(
    const float* __restrict__ src,
    float* __restrict__ dst,
    size_t total) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * 256u + threadIdx.x;
    if (idx < total) {
        dst[idx] = src[idx];
    }
}

__global__ __launch_bounds__(256) void matmul_naive_baseline_kernel(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ C,
    int N) {
    const int col = static_cast<int>(blockIdx.x) * 16 + static_cast<int>(threadIdx.x);
    const int row = static_cast<int>(blockIdx.y) * 16 + static_cast<int>(threadIdx.y);
    if (row >= N || col >= N) {
        return;
    }

    float sum = 0.0f;
    for (int k = 0; k < N; ++k) {
        sum = fmaf(A[static_cast<size_t>(row) * N + k],
                   B[static_cast<size_t>(k) * N + col],
                   sum);
    }
    C[static_cast<size_t>(row) * N + col] = sum;
}

}  // namespace

extern "C" void solve(const float* input, float* output, int N, int P) {
    if (N <= 0 || P < 1) {
        return;
    }
    const size_t total = static_cast<size_t>(N) * static_cast<size_t>(N);
    if (P == 1) {
        const unsigned int blocks = static_cast<unsigned int>((total + 255u) / 256u);
        copy_matrix_baseline_kernel<<<blocks, 256>>>(input, output, total);
        return;
    }

    float* ws = ensure_pow_ws(total * 2u);
    float* buf0 = ws;
    float* buf1 = ws + total;

    const dim3 block(16, 16);
    const dim3 grid(static_cast<unsigned int>((N + 15) / 16),
                    static_cast<unsigned int>((N + 15) / 16));

    const float* cur = input;
    for (int step = 1; step < P; ++step) {
        float* dst = (step == P - 1) ? output : ((step & 1) ? buf0 : buf1);
        matmul_naive_baseline_kernel<<<grid, block>>>(cur, input, dst, N);
        cur = dst;
    }
}
