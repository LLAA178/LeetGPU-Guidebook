#include <cuda_runtime.h>
#include <math.h>
#include <float.h>
#include <stdint.h>

namespace {

constexpr int kWarpSize = 32;
constexpr int kMaxHeadDim = 256;
constexpr float kLog2E = 1.44269504088896340736f;

__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffffu, val, offset);
    }
    return val;
}

// Fast specialized kernel for head_dim == 128 (32 threads * float4 = 128 floats)
// Supports both single-pass (num_splits == 1) and Flash-Decoding Split-KV (num_splits > 1).
template <int kNumWarps, bool kSplitKV>
__global__ void paged_kv_attention_hd128_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ K_cache,
    const float* __restrict__ V_cache,
    const int* __restrict__ block_table,
    const int* __restrict__ context_lens,
    float* __restrict__ output,
    float* __restrict__ split_out,
    float* __restrict__ split_m,
    float* __restrict__ split_l,
    int num_heads,
    int block_size,
    int max_blocks_per_seq,
    int num_splits,
    float scale_log2e) {
    const int split_idx = kSplitKV ? blockIdx.x : 0;
    const int h = kSplitKV ? blockIdx.y : blockIdx.x;
    const int s = kSplitKV ? blockIdx.z : blockIdx.y;

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    const int ctx_len = context_lens[s];
    const int num_logical_blocks = (ctx_len + block_size - 1) / block_size;

    int blk_start = 0;
    int blk_end = num_logical_blocks;
    if (kSplitKV) {
        const int blocks_per_split = (num_logical_blocks + num_splits - 1) / num_splits;
        blk_start = split_idx * blocks_per_split;
        blk_end = min(blk_start + blocks_per_split, num_logical_blocks);
        if (blk_start >= blk_end) {
            if (threadIdx.x == 0) {
                const size_t split_meta_idx = (static_cast<size_t>(s) * num_heads + h) * num_splits + split_idx;
                split_m[split_meta_idx] = -FLT_MAX;
                split_l[split_meta_idx] = 0.0f;
            }
            return;
        }
    }

    const size_t q_base = (static_cast<size_t>(s) * num_heads + h) * 128;
    const float4 q4_raw = *reinterpret_cast<const float4*>(Q + q_base + lane * 4);
    const float4 q4 = make_float4(
        q4_raw.x * scale_log2e,
        q4_raw.y * scale_log2e,
        q4_raw.z * scale_log2e,
        q4_raw.w * scale_log2e);

    const int* seq_block_table = block_table + static_cast<size_t>(s) * max_blocks_per_seq;
    const size_t token_stride_f4 = static_cast<size_t>(num_heads) * 32;
    const size_t block_stride_f4 = static_cast<size_t>(block_size) * token_stride_f4;
    const size_t head_offset_f4 = static_cast<size_t>(h) * 32 + lane;

    const float4* __restrict__ K_f4 = reinterpret_cast<const float4*>(K_cache);
    const float4* __restrict__ V_f4 = reinterpret_cast<const float4*>(V_cache);

    float m = -FLT_MAX;
    float l = 0.0f;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    // Process logical blocks assigned to this split
    for (int lb = blk_start; lb < blk_end; ++lb) {
        const int phys_blk = __ldg(seq_block_table + lb);
        const int tok_base = lb * block_size;
        const int tok_end = min(block_size, ctx_len - tok_base);
        const size_t blk_base_f4 = static_cast<size_t>(phys_blk) * block_stride_f4 + head_offset_f4;

        int t = warp_id;
        // Unroll 2 tokens per iteration for memory-level parallelism
        for (; t + kNumWarps < tok_end; t += 2 * kNumWarps) {
            const size_t off0 = blk_base_f4 + static_cast<size_t>(t) * token_stride_f4;
            const size_t off1 = blk_base_f4 + static_cast<size_t>(t + kNumWarps) * token_stride_f4;

            const float4 k0 = __ldg(K_f4 + off0);
            const float4 k1 = __ldg(K_f4 + off1);
            const float4 v0 = __ldg(V_f4 + off0);
            const float4 v1 = __ldg(V_f4 + off1);

            float dot0 = q4.x * k0.x + q4.y * k0.y + q4.z * k0.z + q4.w * k0.w;
            float dot1 = q4.x * k1.x + q4.y * k1.y + q4.z * k1.z + q4.w * k1.w;

            float s0 = warp_reduce_sum(dot0);
            float s1 = warp_reduce_sum(dot1);

            float m_new = fmaxf(m, fmaxf(s0, s1));
            float alpha = exp2f(m - m_new);
            float p0 = exp2f(s0 - m_new);
            float p1 = exp2f(s1 - m_new);

            l = l * alpha + p0 + p1;
            acc.x = acc.x * alpha + p0 * v0.x + p1 * v1.x;
            acc.y = acc.y * alpha + p0 * v0.y + p1 * v1.y;
            acc.z = acc.z * alpha + p0 * v0.z + p1 * v1.z;
            acc.w = acc.w * alpha + p0 * v0.w + p1 * v1.w;
            m = m_new;
        }
        if (t < tok_end) {
            const size_t off0 = blk_base_f4 + static_cast<size_t>(t) * token_stride_f4;
            const float4 k0 = __ldg(K_f4 + off0);
            const float4 v0 = __ldg(V_f4 + off0);
            float dot0 = q4.x * k0.x + q4.y * k0.y + q4.z * k0.z + q4.w * k0.w;
            float s0 = warp_reduce_sum(dot0);

            float m_new = fmaxf(m, s0);
            float alpha = exp2f(m - m_new);
            float p0 = exp2f(s0 - m_new);

            l = l * alpha + p0;
            acc.x = acc.x * alpha + p0 * v0.x;
            acc.y = acc.y * alpha + p0 * v0.y;
            acc.z = acc.z * alpha + p0 * v0.z;
            acc.w = acc.w * alpha + p0 * v0.w;
            m = m_new;
        }
    }

    // Merge across kNumWarps in shared memory
    __shared__ float smem_m[kNumWarps];
    __shared__ float smem_l[kNumWarps];
    __shared__ float4 smem_acc[kNumWarps][kWarpSize];

    if (lane == 0) {
        smem_m[warp_id] = m;
        smem_l[warp_id] = l;
    }
    smem_acc[warp_id][lane] = acc;
    __syncthreads();

    if (warp_id == 0) {
        float m_total = -FLT_MAX;
#pragma unroll
        for (int w = 0; w < kNumWarps; ++w) {
            m_total = fmaxf(m_total, smem_m[w]);
        }

        float l_total = 0.0f;
        float4 acc_total = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
        for (int w = 0; w < kNumWarps; ++w) {
            float lw = smem_l[w];
            if (lw > 0.0f) {
                float scale_w = exp2f(smem_m[w] - m_total);
                l_total += lw * scale_w;
                float4 aw = smem_acc[w][lane];
                acc_total.x += aw.x * scale_w;
                acc_total.y += aw.y * scale_w;
                acc_total.z += aw.z * scale_w;
                acc_total.w += aw.w * scale_w;
            }
        }

        if (kSplitKV) {
            const size_t split_meta_idx = (static_cast<size_t>(s) * num_heads + h) * num_splits + split_idx;
            if (lane == 0) {
                split_m[split_meta_idx] = m_total;
                split_l[split_meta_idx] = l_total;
            }
            const float inv_l = (l_total > 0.0f) ? (1.0f / l_total) : 0.0f;
            float4 out4 = make_float4(
                acc_total.x * inv_l,
                acc_total.y * inv_l,
                acc_total.z * inv_l,
                acc_total.w * inv_l);
            *reinterpret_cast<float4*>(split_out + split_meta_idx * 128 + lane * 4) = out4;
        } else {
            const float inv_l = (l_total > 0.0f) ? (1.0f / l_total) : 0.0f;
            float4 out4 = make_float4(
                acc_total.x * inv_l,
                acc_total.y * inv_l,
                acc_total.z * inv_l,
                acc_total.w * inv_l);
            *reinterpret_cast<float4*>(output + q_base + lane * 4) = out4;
        }
    }
}

__global__ void paged_kv_reduce_hd128_kernel(
    const float* __restrict__ split_out,
    const float* __restrict__ split_m,
    const float* __restrict__ split_l,
    float* __restrict__ output,
    int num_heads,
    int num_splits) {
    const int h = blockIdx.x;
    const int s = blockIdx.y;
    const int lane = threadIdx.x;

    const size_t meta_base = (static_cast<size_t>(s) * num_heads + h) * num_splits;

    float m_total = -FLT_MAX;
    for (int sp = 0; sp < num_splits; ++sp) {
        m_total = fmaxf(m_total, split_m[meta_base + sp]);
    }

    float l_total = 0.0f;
    float4 acc_total = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int sp = 0; sp < num_splits; ++sp) {
        float ls = split_l[meta_base + sp];
        if (ls > 0.0f) {
            float w = ls * exp2f(split_m[meta_base + sp] - m_total);
            l_total += w;
            float4 o = *reinterpret_cast<const float4*>(split_out + (meta_base + sp) * 128 + lane * 4);
            acc_total.x += o.x * w;
            acc_total.y += o.y * w;
            acc_total.z += o.z * w;
            acc_total.w += o.w * w;
        }
    }

    const float inv_l = (l_total > 0.0f) ? (1.0f / l_total) : 0.0f;
    const size_t out_base = (static_cast<size_t>(s) * num_heads + h) * 128;
    *reinterpret_cast<float4*>(output + out_base + lane * 4) = make_float4(
        acc_total.x * inv_l,
        acc_total.y * inv_l,
        acc_total.z * inv_l,
        acc_total.w * inv_l);
}

// General multi-warp kernel for any head_dim <= 256 (uses float4 when head_dim % 4 == 0 and aligned)
template <int kNumWarps>
__global__ void paged_kv_attention_generic_kernel(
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
    float scale_log2e) {
    const int h = blockIdx.x;
    const int s = blockIdx.y;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    const int ctx_len = context_lens[s];
    const int num_logical_blocks = (ctx_len + block_size - 1) / block_size;
    const size_t q_base = (static_cast<size_t>(s) * num_heads + h) * head_dim;
    const int* seq_block_table = block_table + static_cast<size_t>(s) * max_blocks_per_seq;

    constexpr int kMaxRegs = (kMaxHeadDim + kWarpSize - 1) / kWarpSize;
    float q_reg[kMaxRegs];
    float acc[kMaxRegs];
#pragma unroll
    for (int i = 0; i < kMaxRegs; ++i) {
        int d = lane + i * kWarpSize;
        q_reg[i] = (d < head_dim) ? (Q[q_base + d] * scale_log2e) : 0.0f;
        acc[i] = 0.0f;
    }

    float m = -FLT_MAX;
    float l = 0.0f;

    const size_t token_stride = static_cast<size_t>(num_heads) * head_dim;
    const size_t block_stride = static_cast<size_t>(block_size) * token_stride;
    const size_t head_offset = static_cast<size_t>(h) * head_dim;

    for (int lb = 0; lb < num_logical_blocks; ++lb) {
        const int phys_blk = __ldg(seq_block_table + lb);
        const int tok_base = lb * block_size;
        const int tok_end = min(block_size, ctx_len - tok_base);
        const size_t blk_base = static_cast<size_t>(phys_blk) * block_stride + head_offset;

        for (int t = warp_id; t < tok_end; t += kNumWarps) {
            const size_t kv_base = blk_base + static_cast<size_t>(t) * token_stride;
            float dot = 0.0f;
#pragma unroll
            for (int i = 0; i < kMaxRegs; ++i) {
                int d = lane + i * kWarpSize;
                if (d < head_dim) {
                    dot += q_reg[i] * __ldg(K_cache + kv_base + d);
                }
            }
            float score = warp_reduce_sum(dot);
            float m_new = fmaxf(m, score);
            float alpha = exp2f(m - m_new);
            float p = exp2f(score - m_new);
            l = l * alpha + p;
#pragma unroll
            for (int i = 0; i < kMaxRegs; ++i) {
                int d = lane + i * kWarpSize;
                if (d < head_dim) {
                    acc[i] = acc[i] * alpha + p * __ldg(V_cache + kv_base + d);
                }
            }
            m = m_new;
        }
    }

    __shared__ float smem_m[kNumWarps];
    __shared__ float smem_l[kNumWarps];
    __shared__ float smem_acc[kNumWarps][kMaxHeadDim];

    if (lane == 0) {
        smem_m[warp_id] = m;
        smem_l[warp_id] = l;
    }
#pragma unroll
    for (int i = 0; i < kMaxRegs; ++i) {
        int d = lane + i * kWarpSize;
        if (d < head_dim) {
            smem_acc[warp_id][d] = acc[i];
        }
    }
    __syncthreads();

    if (warp_id == 0) {
        float m_total = -FLT_MAX;
#pragma unroll
        for (int w = 0; w < kNumWarps; ++w) {
            m_total = fmaxf(m_total, smem_m[w]);
        }

        float l_total = 0.0f;
        float acc_total[kMaxRegs];
#pragma unroll
        for (int i = 0; i < kMaxRegs; ++i) {
            acc_total[i] = 0.0f;
        }

#pragma unroll
        for (int w = 0; w < kNumWarps; ++w) {
            float lw = smem_l[w];
            if (lw > 0.0f) {
                float scale_w = exp2f(smem_m[w] - m_total);
                l_total += lw * scale_w;
#pragma unroll
                for (int i = 0; i < kMaxRegs; ++i) {
                    int d = lane + i * kWarpSize;
                    if (d < head_dim) {
                        acc_total[i] += smem_acc[w][d] * scale_w;
                    }
                }
            }
        }

        const float inv_l = (l_total > 0.0f) ? (1.0f / l_total) : 0.0f;
#pragma unroll
        for (int i = 0; i < kMaxRegs; ++i) {
            int d = lane + i * kWarpSize;
            if (d < head_dim) {
                output[q_base + d] = acc_total[i] * inv_l;
            }
        }
    }
}

struct SplitWorkspace {
    float* buf = nullptr;
    size_t capacity_floats = 0;

    float* ensure(size_t needed_floats) {
        if (needed_floats > capacity_floats) {
            if (buf) cudaFree(buf);
            buf = nullptr;
            capacity_floats = 0;
            if (cudaMalloc(&buf, needed_floats * sizeof(float)) == cudaSuccess) {
                capacity_floats = needed_floats;
            }
        }
        return buf;
    }
};

SplitWorkspace g_workspace;

}  // namespace

extern "C" void solve(const float* Q, const float* K_cache, const float* V_cache,
                      const int* block_table, const int* context_lens, float* output,
                      int batch_size, int num_heads, int head_dim, int block_size,
                      int max_blocks_per_seq) {
    if (batch_size <= 0 || num_heads <= 0 || head_dim <= 0) return;

    const float scale_log2e = rsqrtf(static_cast<float>(head_dim)) * kLog2E;

    const bool aligned16 =
        (reinterpret_cast<uintptr_t>(Q) % 16 == 0) &&
        (reinterpret_cast<uintptr_t>(K_cache) % 16 == 0) &&
        (reinterpret_cast<uintptr_t>(V_cache) % 16 == 0) &&
        (reinterpret_cast<uintptr_t>(output) % 16 == 0);

    if (head_dim == 128 && aligned16) {
        constexpr int kNumWarps = 4;
        const int total_heads = batch_size * num_heads;

        // Choose Split-KV factor when total_heads is small or to improve SM wave balance
        int num_splits = 1;
        if (max_blocks_per_seq >= 8) {
            if (total_heads < 40) {
                num_splits = min(max_blocks_per_seq, max(2, (160 + total_heads - 1) / total_heads));
                num_splits = min(num_splits, 16);
            } else if (total_heads < 160) {
                num_splits = min(max_blocks_per_seq, 4);
            } else if (total_heads == 256 && max_blocks_per_seq >= 32) {
                num_splits = 2;
            }
        }

        if (num_splits > 1) {
            const size_t meta_count = static_cast<size_t>(total_heads) * num_splits;
            const size_t out_count = meta_count * 128;
            float* ws = g_workspace.ensure(out_count + 2 * meta_count);
            if (ws != nullptr) {
                float* split_out = ws;
                float* split_m = ws + out_count;
                float* split_l = split_m + meta_count;

                dim3 grid1(num_splits, num_heads, batch_size);
                dim3 block1(kNumWarps * kWarpSize);
                paged_kv_attention_hd128_kernel<kNumWarps, true><<<grid1, block1>>>(
                    Q, K_cache, V_cache, block_table, context_lens, output,
                    split_out, split_m, split_l,
                    num_heads, block_size, max_blocks_per_seq, num_splits, scale_log2e);

                dim3 grid2(num_heads, batch_size);
                dim3 block2(kWarpSize);
                paged_kv_reduce_hd128_kernel<<<grid2, block2>>>(
                    split_out, split_m, split_l, output, num_heads, num_splits);
                return;
            }
        }

        dim3 grid(num_heads, batch_size);
        dim3 block(kNumWarps * kWarpSize);
        paged_kv_attention_hd128_kernel<kNumWarps, false><<<grid, block>>>(
            Q, K_cache, V_cache, block_table, context_lens, output,
            nullptr, nullptr, nullptr,
            num_heads, block_size, max_blocks_per_seq, 1, scale_log2e);
        return;
    }

    constexpr int kNumWarps = 4;
    dim3 grid(num_heads, batch_size);
    dim3 block(kNumWarps * kWarpSize);
    paged_kv_attention_generic_kernel<kNumWarps><<<grid, block>>>(
        Q, K_cache, V_cache, block_table, context_lens, output,
        num_heads, head_dim, block_size, max_blocks_per_seq, scale_log2e);
}
