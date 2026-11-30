#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr int kWarpSize = 32;
constexpr int kMaxElemsPerThread = 8;  // supports head_dim <= 256

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffff, val, offset);
    }
    return val;
}

__global__ void int8_kv_attention_baseline_kernel(
    const float* __restrict__ Q,
    const int8_t* __restrict__ K_int8,
    const int8_t* __restrict__ V_int8,
    const float* __restrict__ k_scale,
    const float* __restrict__ v_scale,
    float* __restrict__ output,
    int seq_len,
    int head_dim,
    float inv_sqrt_d) {
    const int h = blockIdx.x;
    const int lane = threadIdx.x;

    const float* q_ptr = Q + static_cast<size_t>(h) * head_dim;
    const size_t kv_head_offset = static_cast<size_t>(h) * seq_len * head_dim;
    const size_t scale_head_offset = static_cast<size_t>(h) * seq_len;

    float q_reg[kMaxElemsPerThread];
    float o_reg[kMaxElemsPerThread];

    #pragma unroll
    for (int i = 0; i < kMaxElemsPerThread; ++i) {
        const int d = lane + i * kWarpSize;
        q_reg[i] = (d < head_dim) ? (q_ptr[d] * inv_sqrt_d) : 0.0f;
        o_reg[i] = 0.0f;
    }

    float m = -INFINITY;
    float l = 0.0f;

    for (int s = 0; s < seq_len; ++s) {
        const int8_t* k_row = K_int8 + kv_head_offset + static_cast<size_t>(s) * head_dim;
        const int8_t* v_row = V_int8 + kv_head_offset + static_cast<size_t>(s) * head_dim;
        const float ks = k_scale[scale_head_offset + s];
        const float vs = v_scale[scale_head_offset + s];

        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < kMaxElemsPerThread; ++i) {
            const int d = lane + i * kWarpSize;
            if (d < head_dim) {
                dot = fmaf(q_reg[i], static_cast<float>(k_row[d]), dot);
            }
        }
        const float score = warp_reduce_sum(dot) * ks;

        const float m_new = fmaxf(m, score);
        const float alpha = expf(m - m_new);
        const float p = expf(score - m_new);
        l = l * alpha + p;
        m = m_new;

        const float pv = p * vs;
        #pragma unroll
        for (int i = 0; i < kMaxElemsPerThread; ++i) {
            const int d = lane + i * kWarpSize;
            if (d < head_dim) {
                o_reg[i] = fmaf(pv, static_cast<float>(v_row[d]), o_reg[i] * alpha);
            }
        }
    }

    const float inv_l = 1.0f / l;
    float* out_ptr = output + static_cast<size_t>(h) * head_dim;
    #pragma unroll
    for (int i = 0; i < kMaxElemsPerThread; ++i) {
        const int d = lane + i * kWarpSize;
        if (d < head_dim) {
            out_ptr[d] = o_reg[i] * inv_l;
        }
    }
}

}  // namespace

extern "C" void solve(const float* Q, const int8_t* K_int8, const int8_t* V_int8,
                      const float* k_scale, const float* v_scale, float* output, int num_heads,
                      int seq_len, int head_dim) {
    if (num_heads <= 0 || seq_len <= 0 || head_dim <= 0) {
        return;
    }
    const float inv_sqrt_d = rsqrtf(static_cast<float>(head_dim));
    int8_kv_attention_baseline_kernel<<<num_heads, kWarpSize>>>(
        Q, K_int8, V_int8, k_scale, v_scale, output, seq_len, head_dim, inv_sqrt_d);
}
