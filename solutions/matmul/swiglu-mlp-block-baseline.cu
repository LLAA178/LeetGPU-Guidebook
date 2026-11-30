#include <cuda_runtime.h>
#include <cmath>
#include <cstddef>

namespace {

float* g_base_ws = nullptr;
size_t g_base_cap = 0;

float* ensure_baseline_ws(size_t elems) {
    if (elems > g_base_cap) {
        if (g_base_ws != nullptr) {
            cudaFree(g_base_ws);
            g_base_ws = nullptr;
        }
        cudaMalloc(&g_base_ws, elems * sizeof(float));
        g_base_cap = elems;
    }
    return g_base_ws;
}

constexpr int kTile = 16;

__global__ __launch_bounds__(256) void gemm_tiled_baseline_kernel(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ C,
    int M,
    int K,
    int N) {
    __shared__ float sA[kTile][kTile];
    __shared__ float sB[kTile][kTile];

    const int tx = static_cast<int>(threadIdx.x);
    const int ty = static_cast<int>(threadIdx.y);
    const int row = static_cast<int>(blockIdx.y) * kTile + ty;
    const int col = static_cast<int>(blockIdx.x) * kTile + tx;

    float sum = 0.0f;
    for (int k0 = 0; k0 < K; k0 += kTile) {
        sA[ty][tx] = (row < M && (k0 + tx) < K) ? A[static_cast<size_t>(row) * K + k0 + tx] : 0.0f;
        sB[ty][tx] = ((k0 + ty) < K && col < N) ? B[static_cast<size_t>(k0 + ty) * N + col] : 0.0f;
        __syncthreads();

        #pragma unroll
        for (int k = 0; k < kTile; ++k) {
            sum = fmaf(sA[ty][k], sB[k][tx], sum);
        }
        __syncthreads();
    }

    if (row < M && col < N) {
        C[static_cast<size_t>(row) * N + col] = sum;
    }
}

__global__ __launch_bounds__(256) void swiglu_elem_baseline_kernel(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ hidden,
    size_t total) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * 256u + threadIdx.x;
    if (idx < total) {
        const float g = gate[idx];
        const float silu_g = g / (1.0f + expf(-g));
        hidden[idx] = silu_g * up[idx];
    }
}

}  // namespace

extern "C" void solve(
    const float* x,
    const float* W_gate,
    const float* W_up,
    const float* W_down,
    float* output,
    int M,
    int d_model,
    int d_ffn) {
    if (M <= 0 || d_model <= 0 || d_ffn <= 0) {
        return;
    }

    const size_t hidden_elems = static_cast<size_t>(M) * static_cast<size_t>(d_ffn);
    float* ws = ensure_baseline_ws(hidden_elems * 3u);
    float* d_gate = ws;
    float* d_up = ws + hidden_elems;
    float* d_hidden = ws + hidden_elems * 2u;

    const dim3 block(kTile, kTile);
    const dim3 grid_ffn((d_ffn + kTile - 1) / kTile, (M + kTile - 1) / kTile);
    gemm_tiled_baseline_kernel<<<grid_ffn, block>>>(x, W_gate, d_gate, M, d_model, d_ffn);
    gemm_tiled_baseline_kernel<<<grid_ffn, block>>>(x, W_up, d_up, M, d_model, d_ffn);

    const unsigned int elem_blocks = static_cast<unsigned int>((hidden_elems + 255u) / 256u);
    swiglu_elem_baseline_kernel<<<elem_blocks, 256>>>(d_gate, d_up, d_hidden, hidden_elems);

    const dim3 grid_out((d_model + kTile - 1) / kTile, (M + kTile - 1) / kTile);
    gemm_tiled_baseline_kernel<<<grid_out, block>>>(d_hidden, W_down, output, M, d_ffn, d_model);
}
