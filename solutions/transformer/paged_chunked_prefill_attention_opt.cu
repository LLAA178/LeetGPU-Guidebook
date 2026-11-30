#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <float.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr float kLog2E = 1.44269504088896340736f;

__device__ __forceinline__ float subwarp4_max(float val) {
    val = fmaxf(val, __shfl_xor_sync(0xffffffff, val, 1));
    val = fmaxf(val, __shfl_xor_sync(0xffffffff, val, 2));
    return val;
}

__device__ __forceinline__ float subwarp4_sum(float val) {
    val += __shfl_xor_sync(0xffffffff, val, 1);
    val += __shfl_xor_sync(0xffffffff, val, 2);
    return val;
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
    val += __shfl_xor_sync(0xffffffff, val, 16);
    val += __shfl_xor_sync(0xffffffff, val, 8);
    val += __shfl_xor_sync(0xffffffff, val, 4);
    val += __shfl_xor_sync(0xffffffff, val, 2);
    val += __shfl_xor_sync(0xffffffff, val, 1);
    return val;
}

__device__ __forceinline__ void split_f32_to_half2(float x, float y, uint32_t& hi, uint32_t& lo) {
    __half hx = __float2half(x);
    __half hy = __float2half(y);
    __half lx = __float2half(x - __half2float(hx));
    __half ly = __float2half(y - __half2float(hy));
    __half2 h2 = __halves2half2(hx, hy);
    __half2 l2 = __halves2half2(lx, ly);
    hi = *reinterpret_cast<const uint32_t*>(&h2);
    lo = *reinterpret_cast<const uint32_t*>(&l2);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
__device__ __forceinline__ void mma_m16n8k8_f32(float& d0,
                                                float& d1,
                                                float& d2,
                                                float& d3,
                                                uint32_t a0,
                                                uint32_t a1,
                                                uint32_t b0) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(b0));
}
#endif

// ============================================================================
// Kernel 1: GQA-Grouped Decode Kernel (q_len == 1, head_dim % 4 == 0 && <= 128)
// Each block processes 1 (seq, kv_head) and up to 4 Q heads per pass so K/V
// cache is read only once across all GQA query heads sharing that KV head.
// ============================================================================
__global__ void __launch_bounds__(128, 4)
paged_decode_gqa_kernel(const float* __restrict__ Q,
                        const float* __restrict__ K_cache,
                        const float* __restrict__ V_cache,
                        const int* __restrict__ block_table,
                        const int* __restrict__ context_lens,
                        const int* __restrict__ cu_seqlens_q,
                        float* __restrict__ output,
                        int num_q_heads,
                        int num_kv_heads,
                        int head_dim,
                        int block_size,
                        int max_blocks_per_seq,
                        float scale_log2) {
    const int seq_idx = blockIdx.x;
    const int kv_head = blockIdx.y;

    const int q_start = cu_seqlens_q[seq_idx];
    const int q_len = cu_seqlens_q[seq_idx + 1] - q_start;
    if (q_len != 1) {
        return;
    }

    const int ctx_len = context_lens[seq_idx];
    const int gqa_ratio = num_q_heads / num_kv_heads;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int d_base = lane * 4;
    const bool valid_d = (d_base < head_dim);

    const int* seq_block_table = block_table + static_cast<size_t>(seq_idx) * max_blocks_per_seq;
    const size_t kv_slot_stride = static_cast<size_t>(num_kv_heads) * head_dim;
    const size_t kv_block_stride = static_cast<size_t>(block_size) * kv_slot_stride;
    const size_t kv_head_offset = static_cast<size_t>(kv_head) * head_dim;

    const int block_mask = block_size - 1;
    const int block_shift = __ffs(block_size) - 1;

    __shared__ float s_m[4][4];
    __shared__ float s_l[4][4];
    __shared__ float s_o[4][4][128];

    for (int g_base = 0; g_base < gqa_ratio; g_base += 4) {
        const int g_cnt = (g_base + 4 <= gqa_ratio) ? 4 : (gqa_ratio - g_base);

        float4 q_reg[4];
        float4 o_reg[4];
        float m_reg[4];
        float l_reg[4];

#pragma unroll
        for (int g = 0; g < 4; ++g) {
            o_reg[g] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            m_reg[g] = -FLT_MAX;
            l_reg[g] = 0.0f;
            if (g < g_cnt && valid_d) {
                const int q_head = kv_head * gqa_ratio + g_base + g;
                const float* q_ptr =
                    Q + (static_cast<size_t>(q_start) * num_q_heads + q_head) * head_dim + d_base;
                q_reg[g] = *reinterpret_cast<const float4*>(q_ptr);
            } else {
                q_reg[g] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }

        for (int t = wid; t < ctx_len; t += 4) {
            const int phys_block = seq_block_table[t >> block_shift];
            const int slot = t & block_mask;
            const size_t kv_base = static_cast<size_t>(phys_block) * kv_block_stride +
                                   static_cast<size_t>(slot) * kv_slot_stride + kv_head_offset;

            float4 k_val = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 v_val = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (valid_d) {
                k_val = *reinterpret_cast<const float4*>(K_cache + kv_base + d_base);
                v_val = *reinterpret_cast<const float4*>(V_cache + kv_base + d_base);
            }

#pragma unroll
            for (int g = 0; g < 4; ++g) {
                if (g < g_cnt) {
                    float dot = q_reg[g].x * k_val.x + q_reg[g].y * k_val.y +
                                q_reg[g].z * k_val.z + q_reg[g].w * k_val.w;
                    float score = warp_reduce_sum(dot) * scale_log2;
                    float m_new = fmaxf(m_reg[g], score);
                    float alpha = (m_reg[g] == -FLT_MAX) ? 0.0f : exp2f(m_reg[g] - m_new);
                    float p = exp2f(score - m_new);
                    l_reg[g] = l_reg[g] * alpha + p;
                    m_reg[g] = m_new;
                    o_reg[g].x = o_reg[g].x * alpha + p * v_val.x;
                    o_reg[g].y = o_reg[g].y * alpha + p * v_val.y;
                    o_reg[g].z = o_reg[g].z * alpha + p * v_val.z;
                    o_reg[g].w = o_reg[g].w * alpha + p * v_val.w;
                }
            }
        }

#pragma unroll
        for (int g = 0; g < 4; ++g) {
            if (g < g_cnt) {
                if (lane == 0) {
                    s_m[g][wid] = m_reg[g];
                    s_l[g][wid] = l_reg[g];
                }
                if (valid_d) {
                    *reinterpret_cast<float4*>(&s_o[g][wid][d_base]) = o_reg[g];
                }
            }
        }
        __syncthreads();

        if (wid < g_cnt && valid_d) {
            const int g = wid;
            float m_max = -FLT_MAX;
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                m_max = fmaxf(m_max, s_m[g][w]);
            }
            float l_sum = 0.0f;
            float4 out_val = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                if (s_l[g][w] > 0.0f) {
                    float w_scale = exp2f(s_m[g][w] - m_max);
                    l_sum += s_l[g][w] * w_scale;
                    float4 part = *reinterpret_cast<const float4*>(&s_o[g][w][d_base]);
                    out_val.x += part.x * w_scale;
                    out_val.y += part.y * w_scale;
                    out_val.z += part.z * w_scale;
                    out_val.w += part.w * w_scale;
                }
            }
            float inv_l = 1.0f / l_sum;
            out_val.x *= inv_l;
            out_val.y *= inv_l;
            out_val.z *= inv_l;
            out_val.w *= inv_l;
            const int q_head = kv_head * gqa_ratio + g_base + g;
            float* out_ptr =
                output + (static_cast<size_t>(q_start) * num_q_heads + q_head) * head_dim + d_base;
            *reinterpret_cast<float4*>(out_ptr) = out_val;
        }
        __syncthreads();
    }
}

// ============================================================================
// Device helper: SIMT FlashAttention tile for a block of Q rows
// Used both as general kernel and as PTX (#else) fallback for TC kernel.
// ============================================================================
__device__ void paged_prefill_simt_block(const float* __restrict__ Q,
                                         const float* __restrict__ K_cache,
                                         const float* __restrict__ V_cache,
                                         const int* __restrict__ block_table,
                                         const int* __restrict__ context_lens,
                                         float* __restrict__ output,
                                         int seq_idx,
                                         int q_start,
                                         int q_len,
                                         int q_tile_start,
                                         int q_tile_rows,
                                         int q_head,
                                         int num_q_heads,
                                         int num_kv_heads,
                                         int head_dim,
                                         int block_size,
                                         int max_blocks_per_seq,
                                         float scale_log2,
                                         float* s_kv) {
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int ctx_len = context_lens[seq_idx];
    const int gqa_ratio = num_q_heads / num_kv_heads;
    const int kv_head = q_head / gqa_ratio;

    const int* seq_block_table = block_table + static_cast<size_t>(seq_idx) * max_blocks_per_seq;
    const size_t kv_slot_stride = static_cast<size_t>(num_kv_heads) * head_dim;
    const size_t kv_block_stride = static_cast<size_t>(block_size) * kv_slot_stride;
    const size_t kv_head_offset = static_cast<size_t>(kv_head) * head_dim;

    const int block_mask = block_size - 1;
    const int block_shift = __ffs(block_size) - 1;

    constexpr int kBc = 16;

    for (int r_base = 0; r_base < q_tile_rows; r_base += 4) {
        const int local_q = q_tile_start + r_base + wid;
        const bool active_row = (local_q < q_len) && (r_base + wid < q_tile_rows);
        const int q_row = q_start + local_q;
        const int q_pos = ctx_len - q_len + local_q;

        // Max KV position needed by any of the 4 warps in this pass
        int last_local_q = q_tile_start + r_base + 3;
        if (last_local_q >= q_len) {
            last_local_q = q_len - 1;
        }
        const int max_kv_pos = ctx_len - q_len + last_local_q;

        float q_reg[8];
        float o_reg[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int d = lane + i * 32;
            o_reg[i] = 0.0f;
            if (active_row && d < head_dim) {
                q_reg[i] = Q[(static_cast<size_t>(q_row) * num_q_heads + q_head) * head_dim + d];
            } else {
                q_reg[i] = 0.0f;
            }
        }

        float m_prev = -FLT_MAX;
        float l_prev = 0.0f;

        for (int kv_start = 0; kv_start <= max_kv_pos; kv_start += kBc) {
            const int kv_end = (kv_start + kBc <= max_kv_pos + 1) ? (kv_start + kBc) : (max_kv_pos + 1);
            const int tile_len = kv_end - kv_start;

            // Load K tile into shared memory
            const int total_elems = tile_len * head_dim;
            for (int idx = tid; idx < total_elems; idx += 128) {
                const int tok = idx / head_dim;
                const int d = idx - tok * head_dim;
                const int t = kv_start + tok;
                const int phys_block = seq_block_table[t >> block_shift];
                const int slot = t & block_mask;
                s_kv[idx] = K_cache[static_cast<size_t>(phys_block) * kv_block_stride +
                                    static_cast<size_t>(slot) * kv_slot_stride + kv_head_offset + d];
            }
            __syncthreads();

            float scores[kBc];
            float m_tile = -FLT_MAX;
            if (active_row) {
                for (int tok = 0; tok < tile_len; ++tok) {
                    const int t = kv_start + tok;
                    if (t <= q_pos) {
                        const float* k_row = s_kv + tok * head_dim;
                        float dot = 0.0f;
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const int d = lane + i * 32;
                            if (d < head_dim) {
                                dot += q_reg[i] * k_row[d];
                            }
                        }
                        float s = warp_reduce_sum(dot) * scale_log2;
                        scores[tok] = s;
                        m_tile = fmaxf(m_tile, s);
                    } else {
                        scores[tok] = -FLT_MAX;
                    }
                }
            }
            __syncthreads();

            // Load V tile into shared memory
            for (int idx = tid; idx < total_elems; idx += 128) {
                const int tok = idx / head_dim;
                const int d = idx - tok * head_dim;
                const int t = kv_start + tok;
                const int phys_block = seq_block_table[t >> block_shift];
                const int slot = t & block_mask;
                s_kv[idx] = V_cache[static_cast<size_t>(phys_block) * kv_block_stride +
                                    static_cast<size_t>(slot) * kv_slot_stride + kv_head_offset + d];
            }
            __syncthreads();

            if (active_row && m_tile > -FLT_MAX) {
                float m_new = fmaxf(m_prev, m_tile);
                float alpha = (m_prev == -FLT_MAX) ? 0.0f : exp2f(m_prev - m_new);
                l_prev *= alpha;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    o_reg[i] *= alpha;
                }
                for (int tok = 0; tok < tile_len; ++tok) {
                    if (scores[tok] > -FLT_MAX) {
                        float p = exp2f(scores[tok] - m_new);
                        l_prev += p;
                        const float* v_row = s_kv + tok * head_dim;
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const int d = lane + i * 32;
                            if (d < head_dim) {
                                o_reg[i] += p * v_row[d];
                            }
                        }
                    }
                }
                m_prev = m_new;
            }
            __syncthreads();
        }

        if (active_row) {
            const float inv_l = 1.0f / l_prev;
            float* out_ptr =
                output + (static_cast<size_t>(q_row) * num_q_heads + q_head) * head_dim;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int d = lane + i * 32;
                if (d < head_dim) {
                    out_ptr[d] = o_reg[i] * inv_l;
                }
            }
        }
    }
}

// ============================================================================
// Kernel 2: SM 7.5 3-MMA FP16-Split Tensor Core Prefill Kernel (D = 64 or 128)
// Br = 64 (4 warps * 16 Q rows), Bc = 32, 128 threads.
// Uses 3-MMA FP16-split (hi*hi + hi*lo + lo*hi -> FP32) for full FP32 accuracy
// even when attention scores reach +-100.
// ============================================================================
template <int D>
__global__ void __launch_bounds__(128, 2)
paged_prefill_tc_kernel(const float* __restrict__ Q,
                        const float* __restrict__ K_cache,
                        const float* __restrict__ V_cache,
                        const int* __restrict__ block_table,
                        const int* __restrict__ context_lens,
                        const int* __restrict__ cu_seqlens_q,
                        float* __restrict__ output,
                        int num_seqs,
                        int num_q_heads,
                        int num_kv_heads,
                        int block_size,
                        int max_blocks_per_seq,
                        float scale_log2,
                        bool skip_decode) {
    constexpr int kBr = 64;
    constexpr int kBc = 32;

    __shared__ int s_meta[4];  // [seq_idx, q_start, q_len, q_tile_start]
    const int tid = threadIdx.x;

    if (tid == 0) {
        const int bid = blockIdx.x;
        int acc = 0;
        int found_seq = -1;
        int found_start = 0;
        int found_len = 0;
        int found_tile = 0;
        int prev = cu_seqlens_q[0];
        for (int s = 0; s < num_seqs; ++s) {
            const int next = cu_seqlens_q[s + 1];
            const int len = next - prev;
            if (!skip_decode || len > 1) {
                const int ntiles = (len + kBr - 1) / kBr;
                if (bid < acc + ntiles) {
                    found_seq = s;
                    found_start = prev;
                    found_len = len;
                    // Reverse tile order: longest causal rows launch first for load balance
                    found_tile = (ntiles - 1 - (bid - acc)) * kBr;
                    break;
                }
                acc += ntiles;
            }
            prev = next;
        }
        s_meta[0] = found_seq;
        s_meta[1] = found_start;
        s_meta[2] = found_len;
        s_meta[3] = found_tile;
    }
    __syncthreads();

    const int seq_idx = s_meta[0];
    if (seq_idx < 0) {
        return;
    }
    const int q_start = s_meta[1];
    const int q_len = s_meta[2];
    const int q_tile_start = s_meta[3];
    const int q_head = blockIdx.y;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    constexpr int kKSteps = D / 8;
    constexpr int kNTilesV = D / 8;
    constexpr int kKStride = D + 4;
    constexpr int kVStride = kBc + 4;

    union SharedKV {
        struct {
            uint16_t hi[kBc][kKStride];
            uint16_t lo[kBc][kKStride];
        } k;
        struct {
            uint16_t hi[D][kVStride];
            uint16_t lo[D][kVStride];
        } v;
    };
    __shared__ SharedKV smem;

    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;   // 0..7
    const int t_in_g = lane & 3;   // 0..3

    const int ctx_len = context_lens[seq_idx];
    const int gqa_ratio = num_q_heads / num_kv_heads;
    const int kv_head = q_head / gqa_ratio;

    const int* seq_block_table = block_table + static_cast<size_t>(seq_idx) * max_blocks_per_seq;
    const size_t kv_slot_stride = static_cast<size_t>(num_kv_heads) * D;
    const size_t kv_block_stride = static_cast<size_t>(block_size) * kv_slot_stride;
    const size_t kv_head_offset = static_cast<size_t>(kv_head) * D;

    const int block_mask = block_size - 1;
    const int block_shift = __ffs(block_size) - 1;

    // Each warp handles 16 Q rows: row0 = warp_q0 + group, row1 = warp_q0 + group + 8
    const int warp_q0 = q_tile_start + wid * 16;
    const int local_q0 = warp_q0 + group;
    const int local_q1 = warp_q0 + group + 8;
    const bool valid_q0 = (local_q0 < q_len);
    const bool valid_q1 = (local_q1 < q_len);
    const int q_pos0 = ctx_len - q_len + local_q0;
    const int q_pos1 = ctx_len - q_len + local_q1;

    // Load Q into registers and split to FP16 hi + lo
    uint32_t q_hi0[kKSteps], q_hi1[kKSteps];
    uint32_t q_lo0[kKSteps], q_lo1[kKSteps];

    const float* q_ptr0 =
        Q + (static_cast<size_t>(q_start + (valid_q0 ? local_q0 : 0)) * num_q_heads + q_head) * D;
    const float* q_ptr1 =
        Q + (static_cast<size_t>(q_start + (valid_q1 ? local_q1 : 0)) * num_q_heads + q_head) * D;

#pragma unroll
    for (int ks = 0; ks < kKSteps; ++ks) {
        const int col = ks * 8 + t_in_g * 2;
        if (valid_q0) {
            float2 f = *reinterpret_cast<const float2*>(q_ptr0 + col);
            split_f32_to_half2(f.x, f.y, q_hi0[ks], q_lo0[ks]);
        } else {
            q_hi0[ks] = 0;
            q_lo0[ks] = 0;
        }
        if (valid_q1) {
            float2 f = *reinterpret_cast<const float2*>(q_ptr1 + col);
            split_f32_to_half2(f.x, f.y, q_hi1[ks], q_lo1[ks]);
        } else {
            q_hi1[ks] = 0;
            q_lo1[ks] = 0;
        }
    }

    float o0[kNTilesV], o1[kNTilesV], o2[kNTilesV], o3[kNTilesV];
#pragma unroll
    for (int nt = 0; nt < kNTilesV; ++nt) {
        o0[nt] = 0.0f;
        o1[nt] = 0.0f;
        o2[nt] = 0.0f;
        o3[nt] = 0.0f;
    }

    float m0 = -FLT_MAX, l0 = 0.0f;
    float m1 = -FLT_MAX, l1 = 0.0f;

    int last_local_q = q_tile_start + kBr - 1;
    if (last_local_q >= q_len) {
        last_local_q = q_len - 1;
    }
    const int max_kv_pos = ctx_len - q_len + last_local_q;
    const int min_q_pos_block = ctx_len - q_len + q_tile_start;

    // 128 threads load kBc * (D/4) float4s per K or V tile
    constexpr int kVecsPerRow = D / 4;
    constexpr int kTotalVecs = kBc * kVecsPerRow;

    for (int kv_start = 0; kv_start <= max_kv_pos; kv_start += kBc) {
        const int kv_end = (kv_start + kBc <= max_kv_pos + 1) ? (kv_start + kBc) : (max_kv_pos + 1);
        const int tile_len = kv_end - kv_start;
        const bool full_unmasked = (kv_start + kBc - 1 <= min_q_pos_block);

        // 1. Load K tile into smem.k (coalesced float4) and split to FP16 hi/lo
#pragma unroll
        for (int v = tid; v < kTotalVecs; v += 128) {
            const int tok = v / kVecsPerRow;
            const int d4 = (v - tok * kVecsPerRow) * 4;
            if (tok < tile_len) {
                const int t = kv_start + tok;
                const int phys_block = seq_block_table[t >> block_shift];
                const int slot = t & block_mask;
                const float* k_ptr = K_cache + static_cast<size_t>(phys_block) * kv_block_stride +
                                     static_cast<size_t>(slot) * kv_slot_stride + kv_head_offset +
                                     d4;
                float4 f = *reinterpret_cast<const float4*>(k_ptr);
                uint32_t hi0, lo0, hi1, lo1;
                split_f32_to_half2(f.x, f.y, hi0, lo0);
                split_f32_to_half2(f.z, f.w, hi1, lo1);
                *reinterpret_cast<uint32_t*>(&smem.k.hi[tok][d4]) = hi0;
                *reinterpret_cast<uint32_t*>(&smem.k.lo[tok][d4]) = lo0;
                *reinterpret_cast<uint32_t*>(&smem.k.hi[tok][d4 + 2]) = hi1;
                *reinterpret_cast<uint32_t*>(&smem.k.lo[tok][d4 + 2]) = lo1;
            } else {
                *reinterpret_cast<uint32_t*>(&smem.k.hi[tok][d4]) = 0;
                *reinterpret_cast<uint32_t*>(&smem.k.lo[tok][d4]) = 0;
                *reinterpret_cast<uint32_t*>(&smem.k.hi[tok][d4 + 2]) = 0;
                *reinterpret_cast<uint32_t*>(&smem.k.lo[tok][d4 + 2]) = 0;
            }
        }
        __syncthreads();

        // 2. Compute S = Q * K^T via 3-MMA FP16-split (4 n-tiles of 8 -> 32 cols)
        float s0[4], s1[4], s2[4], s3[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            s0[j] = 0.0f;
            s1[j] = 0.0f;
            s2[j] = 0.0f;
            s3[j] = 0.0f;
        }

#pragma unroll
        for (int ks = 0; ks < kKSteps; ++ks) {
            const int k_col = ks * 8 + t_in_g * 2;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int k_row = j * 8 + group;
                const uint32_t kb_hi = *reinterpret_cast<const uint32_t*>(&smem.k.hi[k_row][k_col]);
                const uint32_t kb_lo = *reinterpret_cast<const uint32_t*>(&smem.k.lo[k_row][k_col]);
                mma_m16n8k8_f32(s0[j], s1[j], s2[j], s3[j], q_hi0[ks], q_hi1[ks], kb_hi);
                mma_m16n8k8_f32(s0[j], s1[j], s2[j], s3[j], q_hi0[ks], q_hi1[ks], kb_lo);
                mma_m16n8k8_f32(s0[j], s1[j], s2[j], s3[j], q_lo0[ks], q_lo1[ks], kb_hi);
            }
        }
        __syncthreads();

        // 3. Load V tile into smem.v (transposed: [D][kBc+4]) while S is in registers
#pragma unroll
        for (int v = tid; v < kTotalVecs; v += 128) {
            const int tok = v / kVecsPerRow;
            const int d4 = (v - tok * kVecsPerRow) * 4;
            if (tok < tile_len) {
                const int t = kv_start + tok;
                const int phys_block = seq_block_table[t >> block_shift];
                const int slot = t & block_mask;
                const float* v_ptr = V_cache + static_cast<size_t>(phys_block) * kv_block_stride +
                                     static_cast<size_t>(slot) * kv_slot_stride + kv_head_offset +
                                     d4;
                float4 f = *reinterpret_cast<const float4*>(v_ptr);
                __half hx = __float2half(f.x);
                __half hy = __float2half(f.y);
                __half hz = __float2half(f.z);
                __half hw = __float2half(f.w);
                smem.v.hi[d4][tok] = __half_as_ushort(hx);
                smem.v.hi[d4 + 1][tok] = __half_as_ushort(hy);
                smem.v.hi[d4 + 2][tok] = __half_as_ushort(hz);
                smem.v.hi[d4 + 3][tok] = __half_as_ushort(hw);
                smem.v.lo[d4][tok] = __half_as_ushort(__float2half(f.x - __half2float(hx)));
                smem.v.lo[d4 + 1][tok] = __half_as_ushort(__float2half(f.y - __half2float(hy)));
                smem.v.lo[d4 + 2][tok] = __half_as_ushort(__float2half(f.z - __half2float(hz)));
                smem.v.lo[d4 + 3][tok] = __half_as_ushort(__float2half(f.w - __half2float(hw)));
            } else {
                smem.v.hi[d4][tok] = 0;
                smem.v.hi[d4 + 1][tok] = 0;
                smem.v.hi[d4 + 2][tok] = 0;
                smem.v.hi[d4 + 3][tok] = 0;
                smem.v.lo[d4][tok] = 0;
                smem.v.lo[d4 + 1][tok] = 0;
                smem.v.lo[d4 + 2][tok] = 0;
                smem.v.lo[d4 + 3][tok] = 0;
            }
        }

        // 4. Pure-register Online Softmax (branch-free for interior causal tiles)
        float m0_tile = -FLT_MAX;
        float m1_tile = -FLT_MAX;

        if (full_unmasked) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                s0[j] *= scale_log2;
                s1[j] *= scale_log2;
                s2[j] *= scale_log2;
                s3[j] *= scale_log2;
                m0_tile = fmaxf(m0_tile, fmaxf(s0[j], s1[j]));
                m1_tile = fmaxf(m1_tile, fmaxf(s2[j], s3[j]));
            }
        } else {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int t0 = kv_start + j * 8 + t_in_g * 2;
                const int t1 = t0 + 1;
                s0[j] = (t0 <= q_pos0) ? (s0[j] * scale_log2) : -FLT_MAX;
                s1[j] = (t1 <= q_pos0) ? (s1[j] * scale_log2) : -FLT_MAX;
                s2[j] = (t0 <= q_pos1) ? (s2[j] * scale_log2) : -FLT_MAX;
                s3[j] = (t1 <= q_pos1) ? (s3[j] * scale_log2) : -FLT_MAX;
                m0_tile = fmaxf(m0_tile, fmaxf(s0[j], s1[j]));
                m1_tile = fmaxf(m1_tile, fmaxf(s2[j], s3[j]));
            }
        }

        m0_tile = subwarp4_max(m0_tile);
        m1_tile = subwarp4_max(m1_tile);

        const float m0_new = fmaxf(m0, m0_tile);
        const float m1_new = fmaxf(m1, m1_tile);
        const float alpha0 = (m0 == -FLT_MAX) ? 0.0f : exp2f(m0 - m0_new);
        const float alpha1 = (m1 == -FLT_MAX) ? 0.0f : exp2f(m1 - m1_new);

#pragma unroll
        for (int nt = 0; nt < kNTilesV; ++nt) {
            o0[nt] *= alpha0;
            o1[nt] *= alpha0;
            o2[nt] *= alpha1;
            o3[nt] *= alpha1;
        }

        float l0_tile = 0.0f;
        float l1_tile = 0.0f;
        uint32_t p_hi0[4], p_hi1[4], p_lo0[4], p_lo1[4];

#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float p0 = (s0[j] > -FLT_MAX) ? exp2f(s0[j] - m0_new) : 0.0f;
            const float p1 = (s1[j] > -FLT_MAX) ? exp2f(s1[j] - m0_new) : 0.0f;
            const float p2 = (s2[j] > -FLT_MAX) ? exp2f(s2[j] - m1_new) : 0.0f;
            const float p3 = (s3[j] > -FLT_MAX) ? exp2f(s3[j] - m1_new) : 0.0f;
            l0_tile += p0 + p1;
            l1_tile += p2 + p3;
            split_f32_to_half2(p0, p1, p_hi0[j], p_lo0[j]);
            split_f32_to_half2(p2, p3, p_hi1[j], p_lo1[j]);
        }

        l0 = l0 * alpha0 + subwarp4_sum(l0_tile);
        l1 = l1 * alpha1 + subwarp4_sum(l1_tile);
        m0 = m0_new;
        m1 = m1_new;

        __syncthreads();

        // 5. Compute O += P * V via 3-MMA FP16-split
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int v_col = j * 8 + t_in_g * 2;
#pragma unroll
            for (int nt = 0; nt < kNTilesV; ++nt) {
                const int d_row = nt * 8 + group;
                const uint32_t vb_hi = *reinterpret_cast<const uint32_t*>(&smem.v.hi[d_row][v_col]);
                const uint32_t vb_lo = *reinterpret_cast<const uint32_t*>(&smem.v.lo[d_row][v_col]);
                mma_m16n8k8_f32(o0[nt], o1[nt], o2[nt], o3[nt], p_hi0[j], p_hi1[j], vb_hi);
                mma_m16n8k8_f32(o0[nt], o1[nt], o2[nt], o3[nt], p_hi0[j], p_hi1[j], vb_lo);
                mma_m16n8k8_f32(o0[nt], o1[nt], o2[nt], o3[nt], p_lo0[j], p_lo1[j], vb_hi);
            }
        }
        __syncthreads();
    }

    // Write normalized output
    if (valid_q0) {
        const float inv_l0 = 1.0f / l0;
        float* out_ptr0 =
            output + (static_cast<size_t>(q_start + local_q0) * num_q_heads + q_head) * D;
#pragma unroll
        for (int nt = 0; nt < kNTilesV; ++nt) {
            const int col = nt * 8 + t_in_g * 2;
            float2 res = make_float2(o0[nt] * inv_l0, o1[nt] * inv_l0);
            *reinterpret_cast<float2*>(out_ptr0 + col) = res;
        }
    }
    if (valid_q1) {
        const float inv_l1 = 1.0f / l1;
        float* out_ptr1 =
            output + (static_cast<size_t>(q_start + local_q1) * num_q_heads + q_head) * D;
#pragma unroll
        for (int nt = 0; nt < kNTilesV; ++nt) {
            const int col = nt * 8 + t_in_g * 2;
            float2 res = make_float2(o2[nt] * inv_l1, o3[nt] * inv_l1);
            *reinterpret_cast<float2*>(out_ptr1 + col) = res;
        }
    }
#else
    __shared__ float s_kv[16 * D];
    paged_prefill_simt_block(Q, K_cache, V_cache, block_table, context_lens, output, seq_idx,
                             q_start, q_len, q_tile_start, kBr, q_head, num_q_heads, num_kv_heads,
                             D, block_size, max_blocks_per_seq, scale_log2, s_kv);
#endif
}

// ============================================================================
// Kernel 3: General SIMT FlashAttention Kernel (arbitrary even head_dim <= 256)
// ============================================================================
__global__ void __launch_bounds__(128, 2)
paged_prefill_general_kernel(const float* __restrict__ Q,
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
                             float scale_log2,
                             bool skip_decode) {
    constexpr int kBr = 16;

    __shared__ int s_meta[4];
    const int tid = threadIdx.x;
    if (tid == 0) {
        const int bid = blockIdx.x;
        int acc = 0;
        int found_seq = -1;
        int found_start = 0;
        int found_len = 0;
        int found_tile = 0;
        int prev = cu_seqlens_q[0];
        for (int s = 0; s < num_seqs; ++s) {
            const int next = cu_seqlens_q[s + 1];
            const int len = next - prev;
            if (!skip_decode || len > 1) {
                const int ntiles = (len + kBr - 1) / kBr;
                if (bid < acc + ntiles) {
                    found_seq = s;
                    found_start = prev;
                    found_len = len;
                    found_tile = (ntiles - 1 - (bid - acc)) * kBr;
                    break;
                }
                acc += ntiles;
            }
            prev = next;
        }
        s_meta[0] = found_seq;
        s_meta[1] = found_start;
        s_meta[2] = found_len;
        s_meta[3] = found_tile;
    }
    __syncthreads();

    const int seq_idx = s_meta[0];
    if (seq_idx < 0) {
        return;
    }
    extern __shared__ float s_kv[];
    paged_prefill_simt_block(Q, K_cache, V_cache, block_table, context_lens, output, seq_idx,
                             s_meta[1], s_meta[2], s_meta[3], kBr, blockIdx.y, num_q_heads,
                             num_kv_heads, head_dim, block_size, max_blocks_per_seq, scale_log2,
                             s_kv);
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
    if (total_q <= 0 || num_seqs <= 0 || num_q_heads <= 0 || head_dim <= 0) {
        return;
    }

    const float scale_log2 = kLog2E / sqrtf(static_cast<float>(head_dim));
    const bool use_decode_gqa = ((head_dim & 3) == 0) && (head_dim <= 128);

    if (use_decode_gqa) {
        dim3 decode_grid(num_seqs, num_kv_heads);
        paged_decode_gqa_kernel<<<decode_grid, 128>>>(
            Q, K_cache, V_cache, block_table, context_lens, cu_seqlens_q, output,
            num_q_heads, num_kv_heads, head_dim, block_size, max_blocks_per_seq, scale_log2);
    }

    if (head_dim == 128) {
        int max_tiles = (total_q + 63) / 64 + num_seqs;
        dim3 grid(max_tiles, num_q_heads);
        paged_prefill_tc_kernel<128><<<grid, 128>>>(
            Q, K_cache, V_cache, block_table, context_lens, cu_seqlens_q, output,
            num_seqs, num_q_heads, num_kv_heads, block_size, max_blocks_per_seq, scale_log2,
            use_decode_gqa);
    } else if (head_dim == 64) {
        int max_tiles = (total_q + 63) / 64 + num_seqs;
        dim3 grid(max_tiles, num_q_heads);
        paged_prefill_tc_kernel<64><<<grid, 128>>>(
            Q, K_cache, V_cache, block_table, context_lens, cu_seqlens_q, output,
            num_seqs, num_q_heads, num_kv_heads, block_size, max_blocks_per_seq, scale_log2,
            use_decode_gqa);
    } else {
        int max_tiles = (total_q + 15) / 16 + num_seqs;
        dim3 grid(max_tiles, num_q_heads);
        size_t smem_bytes = static_cast<size_t>(16) * head_dim * sizeof(float);
        paged_prefill_general_kernel<<<grid, 128, smem_bytes>>>(
            Q, K_cache, V_cache, block_table, context_lens, cu_seqlens_q, output,
            num_seqs, num_q_heads, num_kv_heads, head_dim, block_size, max_blocks_per_seq,
            scale_log2, use_decode_gqa);
    }
}
