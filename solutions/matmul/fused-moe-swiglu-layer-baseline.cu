#include <cuda_runtime.h>
#include <cmath>
#include <cstddef>

namespace {

constexpr int kTile = 16;

struct BaselineMoeWorkspace {
    float* hidden = nullptr;
    size_t hidden_cap = 0;
};

void ensure_baseline_workspace(BaselineMoeWorkspace& ws, size_t elems) {
    if (elems > ws.hidden_cap) {
        if (ws.hidden != nullptr) cudaFree(ws.hidden);
        cudaMalloc(&ws.hidden, elems * sizeof(float));
        ws.hidden_cap = elems;
    }
}

__device__ __forceinline__ float silu_f32(float v) {
    return v / (1.0f + expf(-v));
}

// Stage 1: For each routed pair m = t * K + k, compute hidden[m, i] = silu(x[t] @ w_gate[e]) * (x[t] @ w_up[e])
__global__ void moe_swiglu_stage1_baseline_kernel(const float* __restrict__ x,
                                                  const int* __restrict__ topk_ids,
                                                  const float* __restrict__ w_gate,
                                                  const float* __restrict__ w_up,
                                                  float* __restrict__ hidden,
                                                  int T,
                                                  int H,
                                                  int I,
                                                  int K) {
    const int m = static_cast<int>(blockIdx.y) * kTile + static_cast<int>(threadIdx.y);
    const int col = static_cast<int>(blockIdx.x) * kTile + static_cast<int>(threadIdx.x);
    if (m >= T * K || col >= I) return;

    const int t = m / K;
    const int e = topk_ids[m];
    const float* x_row = x + static_cast<size_t>(t) * static_cast<size_t>(H);
    const float* g_mat = w_gate + static_cast<size_t>(e) * static_cast<size_t>(H) * static_cast<size_t>(I);
    const float* u_mat = w_up + static_cast<size_t>(e) * static_cast<size_t>(H) * static_cast<size_t>(I);

    float gate = 0.0f;
    float up = 0.0f;
    for (int h = 0; h < H; ++h) {
        const float xv = x_row[h];
        const size_t w_idx = static_cast<size_t>(h) * static_cast<size_t>(I) + col;
        gate = fmaf(xv, g_mat[w_idx], gate);
        up = fmaf(xv, u_mat[w_idx], up);
    }

    hidden[static_cast<size_t>(m) * static_cast<size_t>(I) + col] = silu_f32(gate) * up;
}

// Stage 2: For each token t and output feature h, sum_k topk_weights[t, k] * (hidden[t*K+k] @ w_down[e])[h]
__global__ void moe_swiglu_stage2_baseline_kernel(const float* __restrict__ hidden,
                                                  const int* __restrict__ topk_ids,
                                                  const float* __restrict__ topk_weights,
                                                  const float* __restrict__ w_down,
                                                  float* __restrict__ output,
                                                  int T,
                                                  int H,
                                                  int I,
                                                  int K) {
    const int t = static_cast<int>(blockIdx.y) * kTile + static_cast<int>(threadIdx.y);
    const int col = static_cast<int>(blockIdx.x) * kTile + static_cast<int>(threadIdx.x);
    if (t >= T || col >= H) return;

    float acc = 0.0f;
    for (int k = 0; k < K; ++k) {
        const int m = t * K + k;
        const int e = topk_ids[m];
        const float wt = topk_weights[m];
        const float* h_row = hidden + static_cast<size_t>(m) * static_cast<size_t>(I);
        const float* d_mat = w_down + static_cast<size_t>(e) * static_cast<size_t>(I) * static_cast<size_t>(H);

        float proj = 0.0f;
        for (int i = 0; i < I; ++i) {
            proj = fmaf(h_row[i], d_mat[static_cast<size_t>(i) * static_cast<size_t>(H) + col], proj);
        }
        acc = fmaf(wt, proj, acc);
    }

    output[static_cast<size_t>(t) * static_cast<size_t>(H) + col] = acc;
}

}  // namespace

// x, topk_ids, topk_weights, w_gate, w_up, w_down, output are device pointers
extern "C" void solve(const float* x, const int* topk_ids, const float* topk_weights,
                      const float* w_gate, const float* w_up, const float* w_down, float* output,
                      int T, int H, int I, int E, int K) {
    (void)E;
    if (T <= 0 || H <= 0 || I <= 0) {
        return;
    }
    if (K <= 0) {
        cudaMemset(output, 0, static_cast<size_t>(T) * static_cast<size_t>(H) * sizeof(float));
        return;
    }

    const size_t m_total = static_cast<size_t>(T) * static_cast<size_t>(K);
    static BaselineMoeWorkspace ws;
    ensure_baseline_workspace(ws, m_total * static_cast<size_t>(I));

    const dim3 block(kTile, kTile);
    const dim3 grid1(static_cast<unsigned int>((I + kTile - 1) / kTile),
                     static_cast<unsigned int>((static_cast<int>(m_total) + kTile - 1) / kTile));
    moe_swiglu_stage1_baseline_kernel<<<grid1, block>>>(x, topk_ids, w_gate, w_up, ws.hidden, T, H, I, K);

    const dim3 grid2(static_cast<unsigned int>((H + kTile - 1) / kTile),
                     static_cast<unsigned int>((T + kTile - 1) / kTile));
    moe_swiglu_stage2_baseline_kernel<<<grid2, block>>>(
        ws.hidden, topk_ids, topk_weights, w_down, output, T, H, I, K);
}
