#include <cuda_runtime.h>
#include <float.h>
#include <math.h>

namespace {

constexpr int kWarpSize = 32;
constexpr int kWarpsPerBlock = 4;
constexpr int kThreadsPerBlock = kWarpSize * kWarpsPerBlock;

__device__ __forceinline__ float warp_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffffu, val, offset);
    }
    return val;
}

__global__ void softcapped_swa_baseline_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    float* __restrict__ output,
    int num_q_heads,
    int num_kv_heads,
    int seq_len,
    int head_dim,
    int window_size,
    float softcap,
    float inv_sqrt_d_softcap) {
    const int head_idx = blockIdx.y;
    const int warp_id = threadIdx.x / kWarpSize;
    const int lane = threadIdx.x & (kWarpSize - 1);
    const int q_row = blockIdx.x * kWarpsPerBlock + warp_id;
    if (q_row >= seq_len || head_idx >= num_q_heads) return;

    const int group_size = num_q_heads / num_kv_heads;
    const int kv_head = head_idx / group_size;

    const size_t q_base = (static_cast<size_t>(head_idx) * seq_len + q_row) * head_dim;
    const size_t kv_head_base = static_cast<size_t>(kv_head) * seq_len * head_dim;

    // head_dim <= 128 => at most 4 elements per lane
    float q_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float o_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int d = lane + i * kWarpSize;
        if (d < head_dim) {
            q_reg[i] = Q[q_base + d] * inv_sqrt_d_softcap;
        }
    }

    const int j_start = (q_row - window_size + 1 > 0) ? (q_row - window_size + 1) : 0;
    const int j_end = q_row;

    float m = -FLT_MAX;
    float l = 0.0f;

    for (int j = j_start; j <= j_end; ++j) {
        const size_t kv_row_base = kv_head_base + static_cast<size_t>(j) * head_dim;
        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int d = lane + i * kWarpSize;
            if (d < head_dim) {
                dot = fmaf(q_reg[i], K[kv_row_base + d], dot);
            }
        }
        dot = warp_sum(dot);
        float score = 0.0f;
        if (lane == 0) {
            score = softcap * tanhf(dot);
        }
        score = __shfl_sync(0xffffffffu, score, 0);

        const float m_new = fmaxf(m, score);
        const float alpha = (m > -FLT_MAX * 0.5f) ? expf(m - m_new) : 0.0f;
        const float p = expf(score - m_new);
        l = l * alpha + p;
        m = m_new;

        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int d = lane + i * kWarpSize;
            if (d < head_dim) {
                o_reg[i] = fmaf(p, V[kv_row_base + d], o_reg[i] * alpha);
            }
        }
    }

    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int d = lane + i * kWarpSize;
        if (d < head_dim) {
            output[q_base + d] = o_reg[i] * inv_l;
        }
    }
}

}  // namespace

extern "C" void solve(const float* Q, const float* K, const float* V, float* output,
                      int num_q_heads, int num_kv_heads, int seq_len, int head_dim, int window_size,
                      float softcap) {
    if (num_q_heads <= 0 || num_kv_heads <= 0 || seq_len <= 0 || head_dim <= 0) return;
    const float inv_sqrt_d_softcap = 1.0f / (sqrtf(static_cast<float>(head_dim)) * softcap);
    const dim3 grid((seq_len + kWarpsPerBlock - 1) / kWarpsPerBlock, num_q_heads);
    softcapped_swa_baseline_kernel<<<grid, kThreadsPerBlock>>>(
        Q, K, V, output, num_q_heads, num_kv_heads, seq_len, head_dim, window_size,
        softcap, inv_sqrt_d_softcap);
}
