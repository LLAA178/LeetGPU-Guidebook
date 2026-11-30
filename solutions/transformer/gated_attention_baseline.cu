#include <cuda_runtime.h>
#include <float.h>
#include <math.h>

namespace {

constexpr int kWarpSize = 32;
constexpr int kMaxElemsPerLane = 16;  // Supports d_k <= 512 (d_model <= 512)

__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
    for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffffu, val, offset);
    }
    return val;
}

// Baseline: one warp per (head, query_row) computes causal online-softmax attention
// and fuses the per-head sigmoid gate projection X[i, :] @ W_g[:, head_col].
__global__ void gated_attention_baseline_kernel(const float* __restrict__ Q,
                                                const float* __restrict__ K,
                                                const float* __restrict__ V,
                                                const float* __restrict__ X,
                                                const float* __restrict__ W_g,
                                                float* __restrict__ output,
                                                int M,
                                                int d_model,
                                                int d_k,
                                                float scale) {
    const int row = blockIdx.x;
    const int head = blockIdx.y;
    const int lane = threadIdx.x;
    if (row >= M) return;

    const int head_offset = head * d_k;
    const float* q_row = Q + static_cast<size_t>(row) * d_model + head_offset;

    float q_reg[kMaxElemsPerLane];
    float o_reg[kMaxElemsPerLane];
#pragma unroll
    for (int i = 0; i < kMaxElemsPerLane; ++i) {
        const int col = lane + i * kWarpSize;
        q_reg[i] = (col < d_k) ? q_row[col] * scale : 0.0f;
        o_reg[i] = 0.0f;
    }

    float m = -FLT_MAX;
    float l = 0.0f;

    for (int k_row = 0; k_row <= row; ++k_row) {
        const float* k_ptr = K + static_cast<size_t>(k_row) * d_model + head_offset;
        const float* v_ptr = V + static_cast<size_t>(k_row) * d_model + head_offset;

        float dot = 0.0f;
#pragma unroll
        for (int i = 0; i < kMaxElemsPerLane; ++i) {
            const int col = lane + i * kWarpSize;
            if (col < d_k) {
                dot = fmaf(q_reg[i], k_ptr[col], dot);
            }
        }
        const float score = warp_reduce_sum(dot);

        const float m_new = fmaxf(m, score);
        const float alpha = expf(m - m_new);
        const float p = expf(score - m_new);
        l = l * alpha + p;
        m = m_new;

#pragma unroll
        for (int i = 0; i < kMaxElemsPerLane; ++i) {
            const int col = lane + i * kWarpSize;
            if (col < d_k) {
                o_reg[i] = fmaf(o_reg[i], alpha, p * v_ptr[col]);
            }
        }
    }

    const float inv_l = 1.0f / l;
    const float* x_row = X + static_cast<size_t>(row) * d_model;
    float* out_row = output + static_cast<size_t>(row) * d_model + head_offset;

#pragma unroll
    for (int i = 0; i < kMaxElemsPerLane; ++i) {
        const int col = lane + i * kWarpSize;
        if (col < d_k) {
            float g = 0.0f;
            const int wg_col = head_offset + col;
            for (int t = 0; t < d_model; ++t) {
                g = fmaf(x_row[t], W_g[static_cast<size_t>(t) * d_model + wg_col], g);
            }
            const float gate = 1.0f / (1.0f + expf(-g));
            out_row[col] = (o_reg[i] * inv_l) * gate;
        }
    }
}

}  // namespace

extern "C" void solve(const float* Q,
                      const float* K,
                      const float* V,
                      const float* X,
                      const float* W_g,
                      float* output,
                      int M,
                      int d_model,
                      int h) {
    if (M <= 0 || d_model <= 0 || h <= 0) return;
    const int d_k = d_model / h;
    const float scale = rsqrtf(static_cast<float>(d_k));
    dim3 grid(M, h);
    gated_attention_baseline_kernel<<<grid, kWarpSize>>>(
        Q, K, V, X, W_g, output, M, d_model, d_k, scale);
}
