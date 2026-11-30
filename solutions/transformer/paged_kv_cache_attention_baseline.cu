#include <cuda_runtime.h>
#include <math.h>
#include <float.h>

namespace {

constexpr int kWarpSize = 32;
constexpr int kMaxHeadDim = 256;

__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffffu, val, offset);
    }
    return val;
}

__global__ void paged_kv_attention_baseline_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ K_cache,
    const float* __restrict__ V_cache,
    const int* __restrict__ block_table,
    const int* __restrict__ context_lens,
    float* __restrict__ output,
    int num_heads,
    int head_dim,
    int block_size,
    int max_blocks_per_seq,
    float scale) {
    const int h = blockIdx.x;
    const int s = blockIdx.y;
    const int lane = threadIdx.x;

    const int ctx_len = context_lens[s];
    const size_t q_base = (static_cast<size_t>(s) * num_heads + h) * head_dim;
    const int* seq_block_table = block_table + static_cast<size_t>(s) * max_blocks_per_seq;

    constexpr int kMaxRegs = (kMaxHeadDim + kWarpSize - 1) / kWarpSize;
    float q_reg[kMaxRegs];
    float acc[kMaxRegs];
#pragma unroll
    for (int i = 0; i < kMaxRegs; ++i) {
        int d = lane + i * kWarpSize;
        q_reg[i] = (d < head_dim) ? (Q[q_base + d] * scale) : 0.0f;
        acc[i] = 0.0f;
    }

    float m = -FLT_MAX;
    float l = 0.0f;

    const size_t token_stride = static_cast<size_t>(num_heads) * head_dim;
    const size_t block_stride = static_cast<size_t>(block_size) * token_stride;
    const size_t head_offset = static_cast<size_t>(h) * head_dim;

    for (int t = 0; t < ctx_len; ++t) {
        const int logical_blk = t / block_size;
        const int tok_in_blk = t % block_size;
        const int phys_blk = seq_block_table[logical_blk];
        const size_t kv_base = static_cast<size_t>(phys_blk) * block_stride +
                               static_cast<size_t>(tok_in_blk) * token_stride +
                               head_offset;

        float dot = 0.0f;
#pragma unroll
        for (int i = 0; i < kMaxRegs; ++i) {
            int d = lane + i * kWarpSize;
            if (d < head_dim) {
                dot += q_reg[i] * K_cache[kv_base + d];
            }
        }
        float score = warp_reduce_sum(dot);

        float m_new = fmaxf(m, score);
        float alpha = expf(m - m_new);
        float beta = expf(score - m_new);
        l = l * alpha + beta;

#pragma unroll
        for (int i = 0; i < kMaxRegs; ++i) {
            int d = lane + i * kWarpSize;
            if (d < head_dim) {
                acc[i] = acc[i] * alpha + beta * V_cache[kv_base + d];
            }
        }
        m = m_new;
    }

    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
#pragma unroll
    for (int i = 0; i < kMaxRegs; ++i) {
        int d = lane + i * kWarpSize;
        if (d < head_dim) {
            output[q_base + d] = acc[i] * inv_l;
        }
    }
}

}  // namespace

extern "C" void solve(const float* Q, const float* K_cache, const float* V_cache,
                      const int* block_table, const int* context_lens, float* output,
                      int batch_size, int num_heads, int head_dim, int block_size,
                      int max_blocks_per_seq) {
    if (batch_size <= 0 || num_heads <= 0 || head_dim <= 0) return;

    const float scale = rsqrtf(static_cast<float>(head_dim));
    dim3 grid(num_heads, batch_size);
    dim3 block(kWarpSize);
    paged_kv_attention_baseline_kernel<<<grid, block>>>(
        Q, K_cache, V_cache, block_table, context_lens, output,
        num_heads, head_dim, block_size, max_blocks_per_seq, scale);
}
