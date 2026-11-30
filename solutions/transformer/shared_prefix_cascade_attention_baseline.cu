#include <cuda_runtime.h>
#include <float.h>
#include <math.h>

namespace {

constexpr int kWarpSize = 32;
constexpr int kWarpsPerBlock = 4;
constexpr int kThreads = kWarpSize * kWarpsPerBlock;

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffff, val, offset);
    }
    return val;
}

// Baseline: one warp per (b, h, q_row), streaming Online Softmax over
// K_prefix[h, 0..prefix_len-1] followed by K_suffix[b, h, 0..q_row].
__global__ void shared_prefix_cascade_attention_baseline_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ K_prefix,
    const float* __restrict__ V_prefix,
    const float* __restrict__ K_suffix,
    const float* __restrict__ V_suffix,
    float* __restrict__ output,
    int batch_size,
    int num_heads,
    int prefix_len,
    int suffix_len,
    int head_dim,
    float scale) {
    const int warp_in_block = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int q_idx = blockIdx.x * kWarpsPerBlock + warp_in_block;
    const int total_queries = batch_size * num_heads * suffix_len;
    if (q_idx >= total_queries) return;

    const int q_row = q_idx % suffix_len;
    const int bh = q_idx / suffix_len;
    const int h = bh % num_heads;

    const float* q_ptr = Q + static_cast<size_t>(q_idx) * head_dim;
    const float* kp_base = K_prefix + static_cast<size_t>(h) * prefix_len * head_dim;
    const float* vp_base = V_prefix + static_cast<size_t>(h) * prefix_len * head_dim;
    const float* ks_base = K_suffix + static_cast<size_t>(bh) * suffix_len * head_dim;
    const float* vs_base = V_suffix + static_cast<size_t>(bh) * suffix_len * head_dim;
    float* out_ptr = output + static_cast<size_t>(q_idx) * head_dim;

    float q_reg[4];
    float o_reg[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int col = lane + i * kWarpSize;
        q_reg[i] = (col < head_dim) ? (q_ptr[col] * scale) : 0.0f;
        o_reg[i] = 0.0f;
    }

    float m = -FLT_MAX;
    float l = 0.0f;

    // 1. Attend to shared prefix [0, prefix_len)
    for (int k_row = 0; k_row < prefix_len; ++k_row) {
        const float* k_ptr = kp_base + static_cast<size_t>(k_row) * head_dim;
        const float* v_ptr = vp_base + static_cast<size_t>(k_row) * head_dim;
        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int col = lane + i * kWarpSize;
            if (col < head_dim) {
                dot = fmaf(q_reg[i], k_ptr[col], dot);
            }
        }
        const float score = warp_reduce_sum(dot);
        const float m_new = fmaxf(m, score);
        const float alpha = __expf(m - m_new);
        const float p = __expf(score - m_new);
        l = l * alpha + p;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int col = lane + i * kWarpSize;
            if (col < head_dim) {
                o_reg[i] = fmaf(p, v_ptr[col], o_reg[i] * alpha);
            }
        }
        m = m_new;
    }

    // 2. Attend causally to own sequence suffix [0, q_row]
    for (int k_row = 0; k_row <= q_row; ++k_row) {
        const float* k_ptr = ks_base + static_cast<size_t>(k_row) * head_dim;
        const float* v_ptr = vs_base + static_cast<size_t>(k_row) * head_dim;
        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int col = lane + i * kWarpSize;
            if (col < head_dim) {
                dot = fmaf(q_reg[i], k_ptr[col], dot);
            }
        }
        const float score = warp_reduce_sum(dot);
        const float m_new = fmaxf(m, score);
        const float alpha = __expf(m - m_new);
        const float p = __expf(score - m_new);
        l = l * alpha + p;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int col = lane + i * kWarpSize;
            if (col < head_dim) {
                o_reg[i] = fmaf(p, v_ptr[col], o_reg[i] * alpha);
            }
        }
        m = m_new;
    }

    const float inv_l = 1.0f / l;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int col = lane + i * kWarpSize;
        if (col < head_dim) {
            out_ptr[col] = o_reg[i] * inv_l;
        }
    }
}

}  // namespace

// Q, K_prefix, V_prefix, K_suffix, V_suffix, output are device pointers
extern "C" void solve(const float* Q, const float* K_prefix, const float* V_prefix,
                      const float* K_suffix, const float* V_suffix, float* output, int batch_size,
                      int num_heads, int prefix_len, int suffix_len, int head_dim) {
    if (batch_size <= 0 || num_heads <= 0 || suffix_len <= 0 || head_dim <= 0) return;
    const float scale = rsqrtf(static_cast<float>(head_dim));
    const int total_queries = batch_size * num_heads * suffix_len;
    const int blocks = (total_queries + kWarpsPerBlock - 1) / kWarpsPerBlock;
    shared_prefix_cascade_attention_baseline_kernel<<<blocks, kThreads>>>(
        Q, K_prefix, V_prefix, K_suffix, V_suffix, output,
        batch_size, num_heads, prefix_len, suffix_len, head_dim, scale);
}
