#include <cuda_runtime.h>
#include <float.h>
#include <math.h>
#include <stddef.h>

namespace {

constexpr int kWarpSize = 32;
constexpr int kWarpsPerBlock = 4;
constexpr int kThreadsPerBlock = kWarpSize * kWarpsPerBlock;

__device__ __forceinline__ float warp_reduce_sum(float val) {
    val += __shfl_xor_sync(0xffffffff, val, 16);
    val += __shfl_xor_sync(0xffffffff, val, 8);
    val += __shfl_xor_sync(0xffffffff, val, 4);
    val += __shfl_xor_sync(0xffffffff, val, 2);
    val += __shfl_xor_sync(0xffffffff, val, 1);
    return val;
}

// Baseline: one warp per (q_head, query_row), online softmax with on-the-fly rotate-half RoPE.
__global__ void fused_rope_causal_attention_baseline_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    const float* __restrict__ cos_table,
    const float* __restrict__ sin_table,
    float* __restrict__ output,
    int num_q_heads,
    int num_kv_heads,
    int seq_len,
    int head_dim,
    float scale) {
    const int warp_id = threadIdx.x / kWarpSize;
    const int lane = threadIdx.x % kWarpSize;
    const int row = blockIdx.x * kWarpsPerBlock + warp_id;
    const int q_head = blockIdx.y;
    if (row >= seq_len || q_head >= num_q_heads) {
        return;
    }

    const int group_size = num_q_heads / num_kv_heads;
    const int kv_head = q_head / group_size;
    const int half_dim = head_dim / 2;

    const float* q_row = Q + (static_cast<size_t>(q_head) * seq_len + row) * head_dim;
    const float* k_head = K + static_cast<size_t>(kv_head) * seq_len * head_dim;
    const float* v_head = V + static_cast<size_t>(kv_head) * seq_len * head_dim;
    const float* cos_q = cos_table + static_cast<size_t>(row) * half_dim;
    const float* sin_q = sin_table + static_cast<size_t>(row) * half_dim;
    float* out_row = output + (static_cast<size_t>(q_head) * seq_len + row) * head_dim;

    // head_dim <= 128 => at most 4 elements per lane (2 pairs in first/second half).
    float q_rot[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float o_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int i = 0; i < 4; ++i) {
        const int d = lane + i * kWarpSize;
        if (d < head_dim) {
            if (d < half_dim) {
                const float x1 = q_row[d];
                const float x2 = q_row[d + half_dim];
                q_rot[i] = fmaf(x1, cos_q[d], -x2 * sin_q[d]) * scale;
            } else {
                const int d0 = d - half_dim;
                const float x1 = q_row[d0];
                const float x2 = q_row[d];
                q_rot[i] = fmaf(x2, cos_q[d0], x1 * sin_q[d0]) * scale;
            }
        }
    }

    float m = -FLT_MAX;
    float l = 0.0f;

    for (int j = 0; j <= row; ++j) {
        const float* k_row = k_head + static_cast<size_t>(j) * head_dim;
        const float* v_row = v_head + static_cast<size_t>(j) * head_dim;
        const float* cos_k = cos_table + static_cast<size_t>(j) * half_dim;
        const float* sin_k = sin_table + static_cast<size_t>(j) * half_dim;

        float dot = 0.0f;
        for (int i = 0; i < 4; ++i) {
            const int d = lane + i * kWarpSize;
            if (d < head_dim) {
                float kr;
                if (d < half_dim) {
                    kr = fmaf(k_row[d], cos_k[d], -k_row[d + half_dim] * sin_k[d]);
                } else {
                    const int d0 = d - half_dim;
                    kr = fmaf(k_row[d], cos_k[d0], k_row[d0] * sin_k[d0]);
                }
                dot = fmaf(q_rot[i], kr, dot);
            }
        }
        const float score = warp_reduce_sum(dot);

        const float m_new = fmaxf(m, score);
        const float alpha = (m > -FLT_MAX) ? expf(m - m_new) : 0.0f;
        const float weight = expf(score - m_new);
        l = l * alpha + weight;
        m = m_new;

        for (int i = 0; i < 4; ++i) {
            const int d = lane + i * kWarpSize;
            if (d < head_dim) {
                o_acc[i] = fmaf(weight, v_row[d], o_acc[i] * alpha);
            }
        }
    }

    const float inv_l = 1.0f / l;
    for (int i = 0; i < 4; ++i) {
        const int d = lane + i * kWarpSize;
        if (d < head_dim) {
            out_row[d] = o_acc[i] * inv_l;
        }
    }
}

}  // namespace

// Q, K, V, cos, sin, output are device pointers
extern "C" void solve(const float* Q,
                      const float* K,
                      const float* V,
                      const float* cos,
                      const float* sin,
                      float* output,
                      int num_q_heads,
                      int num_kv_heads,
                      int seq_len,
                      int head_dim) {
    if (num_q_heads <= 0 || num_kv_heads <= 0 || seq_len <= 0 || head_dim <= 0) {
        return;
    }

    const float scale = 1.0f / sqrtf(static_cast<float>(head_dim));
    const dim3 block(kThreadsPerBlock);
    const dim3 grid((seq_len + kWarpsPerBlock - 1) / kWarpsPerBlock, num_q_heads);
    fused_rope_causal_attention_baseline_kernel<<<grid, block>>>(
        Q, K, V, cos, sin, output, num_q_heads, num_kv_heads, seq_len, head_dim, scale);
}
