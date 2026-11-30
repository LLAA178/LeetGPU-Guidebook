#include <cuda_runtime.h>
#include <float.h>
#include <math.h>

namespace {

constexpr int kThreads = 128;

__device__ __forceinline__ int find_seq_idx(const int* __restrict__ cu_seqlens_q,
                                            int num_seqs,
                                            int q_row) {
    int lo = 0;
    int hi = num_seqs - 1;
    while (lo < hi) {
        int mid = (lo + hi + 1) >> 1;
        if (cu_seqlens_q[mid] <= q_row) {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    return lo;
}

__device__ __forceinline__ float block_reduce_sum(float val, float* smem) {
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;

    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    if (lane == 0) {
        smem[wid] = val;
    }
    __syncthreads();

    float total = 0.0f;
    if (wid == 0) {
        total = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        for (int offset = 16; offset > 0; offset >>= 1) {
            total += __shfl_down_sync(0xffffffff, total, offset);
        }
        if (lane == 0) {
            smem[0] = total;
        }
    }
    __syncthreads();
    return smem[0];
}

__global__ void paged_chunked_prefill_baseline_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ K_cache,
    const float* __restrict__ V_cache,
    const int* __restrict__ block_table,
    const int* __restrict__ context_lens,
    const int* __restrict__ cu_seqlens_q,
    float* __restrict__ output,
    int num_seqs,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    int block_size,
    int max_blocks_per_seq,
    float scale) {
    const int q_row = blockIdx.x;
    const int q_head = blockIdx.y;
    const int tid = threadIdx.x;

    const int seq_idx = find_seq_idx(cu_seqlens_q, num_seqs, q_row);
    const int q_start = cu_seqlens_q[seq_idx];
    const int q_len = cu_seqlens_q[seq_idx + 1] - q_start;
    const int ctx_len = context_lens[seq_idx];
    const int q_pos = ctx_len - q_len + (q_row - q_start);

    const int gqa_ratio = num_q_heads / num_kv_heads;
    const int kv_head = q_head / gqa_ratio;

    const float* q_ptr = Q + (static_cast<size_t>(q_row) * num_q_heads + q_head) * head_dim;
    float* out_ptr = output + (static_cast<size_t>(q_row) * num_q_heads + q_head) * head_dim;
    const int* seq_block_table = block_table + static_cast<size_t>(seq_idx) * max_blocks_per_seq;

    const size_t kv_slot_stride = static_cast<size_t>(num_kv_heads) * head_dim;
    const size_t kv_block_stride = static_cast<size_t>(block_size) * kv_slot_stride;
    const size_t kv_head_offset = static_cast<size_t>(kv_head) * head_dim;

    __shared__ float s_reduce[8];
    __shared__ float s_q[256];

    for (int d = tid; d < head_dim; d += blockDim.x) {
        s_q[d] = q_ptr[d];
    }
    __syncthreads();

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float m_prev = -FLT_MAX;
    float l_prev = 0.0f;

    const int d0 = tid;
    const int d1 = tid + blockDim.x;
    const int block_mask = block_size - 1;
    const int block_shift = __ffs(block_size) - 1;

    for (int t = 0; t <= q_pos; ++t) {
        const int phys_block = seq_block_table[t >> block_shift];
        const int slot = t & block_mask;
        const size_t kv_base = static_cast<size_t>(phys_block) * kv_block_stride +
                               static_cast<size_t>(slot) * kv_slot_stride + kv_head_offset;
        const float* k_ptr = K_cache + kv_base;
        const float* v_ptr = V_cache + kv_base;

        float dot = 0.0f;
        if (d0 < head_dim) {
            dot += s_q[d0] * k_ptr[d0];
        }
        if (d1 < head_dim) {
            dot += s_q[d1] * k_ptr[d1];
        }
        float score = block_reduce_sum(dot, s_reduce) * scale;

        float m_new = fmaxf(m_prev, score);
        float alpha = (m_prev == -FLT_MAX) ? 0.0f : expf(m_prev - m_new);
        float p = expf(score - m_new);
        l_prev = l_prev * alpha + p;
        m_prev = m_new;

        if (d0 < head_dim) {
            acc0 = acc0 * alpha + p * v_ptr[d0];
        }
        if (d1 < head_dim) {
            acc1 = acc1 * alpha + p * v_ptr[d1];
        }
    }

    const float inv_l = 1.0f / l_prev;
    if (d0 < head_dim) {
        out_ptr[d0] = acc0 * inv_l;
    }
    if (d1 < head_dim) {
        out_ptr[d1] = acc1 * inv_l;
    }
}

}  // namespace

extern "C" void solve(const float* Q,
                      const float* K_cache,
                      const float* V_cache,
                      const int* block_table,
                      const int* context_lens,
                      const int* cu_seqlens_q,
                      float* output,
                      int num_seqs,
                      int total_q,
                      int num_q_heads,
                      int num_kv_heads,
                      int head_dim,
                      int block_size,
                      int max_blocks_per_seq) {
    if (total_q <= 0 || num_q_heads <= 0 || head_dim <= 0) {
        return;
    }
    dim3 grid(total_q, num_q_heads);
    float scale = 1.0f / sqrtf(static_cast<float>(head_dim));
    paged_chunked_prefill_baseline_kernel<<<grid, kThreads>>>(
        Q, K_cache, V_cache, block_table, context_lens, cu_seqlens_q, output,
        num_seqs, num_q_heads, num_kv_heads, head_dim, block_size, max_blocks_per_seq, scale);
}
