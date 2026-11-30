#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <float.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr int kWarpSize = 32;
constexpr int kTcBr = 128;
constexpr int kTcBc = 32;
constexpr int kTcThreads = 256;  // 8 warps, 16 Q rows per warp
constexpr float kLog2e = 1.4426950408889634074f;

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffff, val, offset);
    }
    return val;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
__device__ __forceinline__ float quad_reduce_max(float val) {
    val = fmaxf(val, __shfl_xor_sync(0xffffffff, val, 1));
    val = fmaxf(val, __shfl_xor_sync(0xffffffff, val, 2));
    return val;
}

__device__ __forceinline__ float quad_reduce_sum(float val) {
    val += __shfl_xor_sync(0xffffffff, val, 1);
    val += __shfl_xor_sync(0xffffffff, val, 2);
    return val;
}

__device__ __forceinline__ void split_f32_to_half2(float a, float b, uint32_t& hi, uint32_t& lo) {
    const __half ha = __float2half(a);
    const __half hb = __float2half(b);
    const __half la = __float2half(a - __half2float(ha));
    const __half lb = __float2half(b - __half2float(hb));
    const __half2 h2 = __halves2half2(ha, hb);
    const __half2 l2 = __halves2half2(la, lb);
    hi = *reinterpret_cast<const uint32_t*>(&h2);
    lo = *reinterpret_cast<const uint32_t*>(&l2);
}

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

// General fallback kernel (also used as SIMT fallback when compiled below sm_75).
__device__ void cascade_attention_simt_block(
    const float* __restrict__ Q_bh,
    const float* __restrict__ Kp_h,
    const float* __restrict__ Vp_h,
    const float* __restrict__ Ks_bh,
    const float* __restrict__ Vs_bh,
    float* __restrict__ O_bh,
    int q_block_row,
    int prefix_len,
    int suffix_len,
    int head_dim,
    float scale_log2e) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    for (int r = warp_id; r < kTcBr; r += (kTcThreads >> 5)) {
        const int q_row = q_block_row + r;
        if (q_row >= suffix_len) continue;

        const float* q_ptr = Q_bh + static_cast<size_t>(q_row) * head_dim;
        float* out_ptr = O_bh + static_cast<size_t>(q_row) * head_dim;

        float q_reg[4];
        float o_reg[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int col = lane + i * kWarpSize;
            q_reg[i] = (col < head_dim) ? (q_ptr[col] * scale_log2e) : 0.0f;
            o_reg[i] = 0.0f;
        }

        float m = -FLT_MAX;
        float l = 0.0f;

        for (int k_row = 0; k_row < prefix_len; ++k_row) {
            const float* k_ptr = Kp_h + static_cast<size_t>(k_row) * head_dim;
            const float* v_ptr = Vp_h + static_cast<size_t>(k_row) * head_dim;
            float dot = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int col = lane + i * kWarpSize;
                if (col < head_dim) dot = fmaf(q_reg[i], k_ptr[col], dot);
            }
            const float score = warp_reduce_sum(dot);
            const float m_new = fmaxf(m, score);
            const float alpha = exp2f(m - m_new);
            const float p = exp2f(score - m_new);
            l = l * alpha + p;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int col = lane + i * kWarpSize;
                if (col < head_dim) o_reg[i] = fmaf(p, v_ptr[col], o_reg[i] * alpha);
            }
            m = m_new;
        }

        for (int k_row = 0; k_row <= q_row; ++k_row) {
            const float* k_ptr = Ks_bh + static_cast<size_t>(k_row) * head_dim;
            const float* v_ptr = Vs_bh + static_cast<size_t>(k_row) * head_dim;
            float dot = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int col = lane + i * kWarpSize;
                if (col < head_dim) dot = fmaf(q_reg[i], k_ptr[col], dot);
            }
            const float score = warp_reduce_sum(dot);
            const float m_new = fmaxf(m, score);
            const float alpha = exp2f(m - m_new);
            const float p = exp2f(score - m_new);
            l = l * alpha + p;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int col = lane + i * kWarpSize;
                if (col < head_dim) o_reg[i] = fmaf(p, v_ptr[col], o_reg[i] * alpha);
            }
            m = m_new;
        }

        const float inv_l = 1.0f / l;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int col = lane + i * kWarpSize;
            if (col < head_dim) out_ptr[col] = o_reg[i] * inv_l;
        }
    }
}

// SM 7.5 3-MMA FP16-Split Tensor Core Fused Cascade Attention for head_dim == 128:
// - Grid: (batch_size * q_blocks_per_seq, num_heads) -> all SMs work on the same head h
//   concurrently so K_prefix[h] and V_prefix[h] stay hot in L2 cache.
// - Br=128, Bc=32, 8 warps (256 threads); Q stays 100% in registers, pure-register Softmax.
// - Separate sK + transposed sV (35.8 KB smem, 1 block/SM = 8 warps/SM) -> only 2 __syncthreads()/tile.
// - Full SIMT fallback in #else for architectures < sm_75.
__global__ void __launch_bounds__(256, 1)
cascade_attention_tc_d128_kernel(const float* __restrict__ Q,
                                 const float* __restrict__ K_prefix,
                                 const float* __restrict__ V_prefix,
                                 const float* __restrict__ K_suffix,
                                 const float* __restrict__ V_suffix,
                                 float* __restrict__ output,
                                 int num_heads,
                                 int prefix_len,
                                 int suffix_len,
                                 int q_blocks_per_seq,
                                 float scale_log2e) {
    const int h = blockIdx.y;
    const int b = blockIdx.x / q_blocks_per_seq;
    const int q_blk = (q_blocks_per_seq - 1) - (blockIdx.x % q_blocks_per_seq);
    const int q_block_row = q_blk * kTcBr;

    const size_t bh = static_cast<size_t>(b) * num_heads + h;
    const float* Q_bh = Q + bh * suffix_len * 128;
    const float* Kp_h = K_prefix + static_cast<size_t>(h) * prefix_len * 128;
    const float* Vp_h = V_prefix + static_cast<size_t>(h) * prefix_len * 128;
    const float* Ks_bh = K_suffix + bh * suffix_len * 128;
    const float* Vs_bh = V_suffix + bh * suffix_len * 128;
    float* O_bh = output + bh * suffix_len * 128;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    // Separate sK and transposed sV: 35,840 bytes (35.0 KB) -> 1 block/SM (8 warps/SM), 2 barriers/tile.
    __shared__ __half sK_hi[32][136];
    __shared__ __half sK_lo[32][136];
    __shared__ __half sV_hi[128][36];
    __shared__ __half sV_lo[128][36];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;  // 0..7
    const int lane = tid & 31;
    const int g = lane >> 2;  // 0..7
    const int t = lane & 3;   // 0..3

    const int q_row0 = q_block_row + warp_id * 16 + g;
    const int q_row1 = q_row0 + 8;
    const bool valid_q0 = (q_row0 < suffix_len);
    const bool valid_q1 = (q_row1 < suffix_len);
    const int q_max_row = min(suffix_len, q_block_row + kTcBr) - 1;

    // Load Q (16x128 per warp) into registers, pre-scaled by scale * LOG2E and split into hi/lo.
    uint32_t q_hi[16][2];
    uint32_t q_lo[16][2];
    #pragma unroll
    for (int ks = 0; ks < 16; ++ks) {
        const int col = ks * 8 + 2 * t;
        if (valid_q0) {
            float2 v0 = *reinterpret_cast<const float2*>(&Q_bh[static_cast<size_t>(q_row0) * 128 + col]);
            split_f32_to_half2(v0.x * scale_log2e, v0.y * scale_log2e, q_hi[ks][0], q_lo[ks][0]);
        } else {
            q_hi[ks][0] = 0;
            q_lo[ks][0] = 0;
        }
        if (valid_q1) {
            float2 v1 = *reinterpret_cast<const float2*>(&Q_bh[static_cast<size_t>(q_row1) * 128 + col]);
            split_f32_to_half2(v1.x * scale_log2e, v1.y * scale_log2e, q_hi[ks][1], q_lo[ks][1]);
        } else {
            q_hi[ks][1] = 0;
            q_lo[ks][1] = 0;
        }
    }

    float o_reg[16][4];
    #pragma unroll
    for (int n = 0; n < 16; ++n) {
        o_reg[n][0] = 0.0f;
        o_reg[n][1] = 0.0f;
        o_reg[n][2] = 0.0f;
        o_reg[n][3] = 0.0f;
    }
    float m0 = -FLT_MAX, m1 = -FLT_MAX;
    float l0 = 0.0f, l1 = 0.0f;

    auto process_kv_tile = [&](const float* K_src, const float* V_src, int k_start, int kv_len, bool causal) {
        // 1. Cooperatively load K (32x128) and V (32x128 -> transposed 128x32) in one pass:
        //    256 threads * 4 float4s = 1024 float4s = 32*128 floats.
        #pragma unroll
        for (int iter = 0; iter < 4; ++iter) {
            const int idx = tid + iter * kTcThreads;  // 0..1023
            const int r = idx >> 5;                   // 0..31
            const int c4 = (idx & 31) << 2;           // 0, 4, ..., 124
            if (r < kv_len) {
                const size_t off = static_cast<size_t>(k_start + r) * 128 + c4;
                float4 kv = *reinterpret_cast<const float4*>(&K_src[off]);
                uint32_t kh0, kl0, kh1, kl1;
                split_f32_to_half2(kv.x, kv.y, kh0, kl0);
                split_f32_to_half2(kv.z, kv.w, kh1, kl1);
                *reinterpret_cast<uint32_t*>(&sK_hi[r][c4]) = kh0;
                *reinterpret_cast<uint32_t*>(&sK_lo[r][c4]) = kl0;
                *reinterpret_cast<uint32_t*>(&sK_hi[r][c4 + 2]) = kh1;
                *reinterpret_cast<uint32_t*>(&sK_lo[r][c4 + 2]) = kl1;

                float4 vv = *reinterpret_cast<const float4*>(&V_src[off]);
                __half vh0 = __float2half(vv.x), vh1 = __float2half(vv.y);
                __half vh2 = __float2half(vv.z), vh3 = __float2half(vv.w);
                sV_hi[c4 + 0][r] = vh0;
                sV_lo[c4 + 0][r] = __float2half(vv.x - __half2float(vh0));
                sV_hi[c4 + 1][r] = vh1;
                sV_lo[c4 + 1][r] = __float2half(vv.y - __half2float(vh1));
                sV_hi[c4 + 2][r] = vh2;
                sV_lo[c4 + 2][r] = __float2half(vv.z - __half2float(vh2));
                sV_hi[c4 + 3][r] = vh3;
                sV_lo[c4 + 3][r] = __float2half(vv.w - __half2float(vh3));
            } else {
                *reinterpret_cast<uint32_t*>(&sK_hi[r][c4]) = 0;
                *reinterpret_cast<uint32_t*>(&sK_lo[r][c4]) = 0;
                *reinterpret_cast<uint32_t*>(&sK_hi[r][c4 + 2]) = 0;
                *reinterpret_cast<uint32_t*>(&sK_lo[r][c4 + 2]) = 0;
                sV_hi[c4 + 0][r] = __float2half(0.0f);
                sV_lo[c4 + 0][r] = __float2half(0.0f);
                sV_hi[c4 + 1][r] = __float2half(0.0f);
                sV_lo[c4 + 1][r] = __float2half(0.0f);
                sV_hi[c4 + 2][r] = __float2half(0.0f);
                sV_lo[c4 + 2][r] = __float2half(0.0f);
                sV_hi[c4 + 3][r] = __float2half(0.0f);
                sV_lo[c4 + 3][r] = __float2half(0.0f);
            }
        }
        __syncthreads();

        // 2. 3-MMA Q @ K^T: (16x128) @ (32x128)^T -> s_reg[4][4]
        float s_reg[4][4];
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            s_reg[n][0] = 0.0f;
            s_reg[n][1] = 0.0f;
            s_reg[n][2] = 0.0f;
            s_reg[n][3] = 0.0f;
        }
        #pragma unroll
        for (int ks = 0; ks < 16; ++ks) {
            const uint32_t qh0 = q_hi[ks][0], qh1 = q_hi[ks][1];
            const uint32_t ql0 = q_lo[ks][0], ql1 = q_lo[ks][1];
            const int col = ks * 8 + 2 * t;
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                const int kr = n * 8 + g;
                const uint32_t kh = *reinterpret_cast<const uint32_t*>(&sK_hi[kr][col]);
                const uint32_t kl = *reinterpret_cast<const uint32_t*>(&sK_lo[kr][col]);
                mma_m16n8k8_f32(s_reg[n][0], s_reg[n][1], s_reg[n][2], s_reg[n][3], qh0, qh1, kh);
                mma_m16n8k8_f32(s_reg[n][0], s_reg[n][1], s_reg[n][2], s_reg[n][3], qh0, qh1, kl);
                mma_m16n8k8_f32(s_reg[n][0], s_reg[n][1], s_reg[n][2], s_reg[n][3], ql0, ql1, kh);
            }
        }

        // 3. Masking + pure-register Online Softmax
        if (causal || kv_len < kTcBc) {
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                const int k0 = n * 8 + 2 * t;
                const int k1 = k0 + 1;
                if (k0 >= kv_len || (causal && k_start + k0 > q_row0)) s_reg[n][0] = -FLT_MAX;
                if (k1 >= kv_len || (causal && k_start + k1 > q_row0)) s_reg[n][1] = -FLT_MAX;
                if (k0 >= kv_len || (causal && k_start + k0 > q_row1)) s_reg[n][2] = -FLT_MAX;
                if (k1 >= kv_len || (causal && k_start + k1 > q_row1)) s_reg[n][3] = -FLT_MAX;
            }
        }

        float row0_max = -FLT_MAX;
        float row1_max = -FLT_MAX;
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            row0_max = fmaxf(row0_max, fmaxf(s_reg[n][0], s_reg[n][1]));
            row1_max = fmaxf(row1_max, fmaxf(s_reg[n][2], s_reg[n][3]));
        }
        row0_max = quad_reduce_max(row0_max);
        row1_max = quad_reduce_max(row1_max);

        const float m0_new = fmaxf(m0, row0_max);
        const float m1_new = fmaxf(m1, row1_max);
        const float alpha0 = (m0 == -FLT_MAX) ? 0.0f : exp2f(m0 - m0_new);
        const float alpha1 = (m1 == -FLT_MAX) ? 0.0f : exp2f(m1 - m1_new);

        #pragma unroll
        for (int n = 0; n < 16; ++n) {
            o_reg[n][0] *= alpha0;
            o_reg[n][1] *= alpha0;
            o_reg[n][2] *= alpha1;
            o_reg[n][3] *= alpha1;
        }

        uint32_t p_hi[4][2];
        uint32_t p_lo[4][2];
        float row0_sum = 0.0f;
        float row1_sum = 0.0f;
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            const float p0 = (s_reg[n][0] <= -FLT_MAX * 0.5f) ? 0.0f : exp2f(s_reg[n][0] - m0_new);
            const float p1 = (s_reg[n][1] <= -FLT_MAX * 0.5f) ? 0.0f : exp2f(s_reg[n][1] - m0_new);
            const float p2 = (s_reg[n][2] <= -FLT_MAX * 0.5f) ? 0.0f : exp2f(s_reg[n][2] - m1_new);
            const float p3 = (s_reg[n][3] <= -FLT_MAX * 0.5f) ? 0.0f : exp2f(s_reg[n][3] - m1_new);
            row0_sum += p0 + p1;
            row1_sum += p2 + p3;
            split_f32_to_half2(p0, p1, p_hi[n][0], p_lo[n][0]);
            split_f32_to_half2(p2, p3, p_hi[n][1], p_lo[n][1]);
        }
        l0 = l0 * alpha0 + quad_reduce_sum(row0_sum);
        l1 = l1 * alpha1 + quad_reduce_sum(row1_sum);
        m0 = m0_new;
        m1 = m1_new;

        // 4. 3-MMA P @ V: (16x32) @ (32x128) -> o_reg[16][4]
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const uint32_t ph0 = p_hi[ks][0], ph1 = p_hi[ks][1];
            const uint32_t pl0 = p_lo[ks][0], pl1 = p_lo[ks][1];
            const int v_col = ks * 8 + 2 * t;
            #pragma unroll
            for (int n = 0; n < 16; ++n) {
                const int d_row = n * 8 + g;
                const uint32_t vh = *reinterpret_cast<const uint32_t*>(&sV_hi[d_row][v_col]);
                const uint32_t vl = *reinterpret_cast<const uint32_t*>(&sV_lo[d_row][v_col]);
                mma_m16n8k8_f32(o_reg[n][0], o_reg[n][1], o_reg[n][2], o_reg[n][3], ph0, ph1, vh);
                mma_m16n8k8_f32(o_reg[n][0], o_reg[n][1], o_reg[n][2], o_reg[n][3], ph0, ph1, vl);
                mma_m16n8k8_f32(o_reg[n][0], o_reg[n][1], o_reg[n][2], o_reg[n][3], pl0, pl1, vh);
            }
        }
        __syncthreads();  // Done reading sK/sV before next tile overwrites them
    };

    // Stage 1: Shared Prefix [0, prefix_len) — non-causal
    for (int k_start = 0; k_start < prefix_len; k_start += kTcBc) {
        const int kv_len = min(kTcBc, prefix_len - k_start);
        process_kv_tile(Kp_h, Vp_h, k_start, kv_len, false);
    }

    // Stage 2: Sequence Suffix [0, q_max_row] — causal
    for (int k_start = 0; k_start <= q_max_row; k_start += kTcBc) {
        const int kv_len = min(kTcBc, suffix_len - k_start);
        const bool need_causal = (k_start + kTcBc - 1 > q_block_row);
        process_kv_tile(Ks_bh, Vs_bh, k_start, kv_len, need_causal);
    }

    // Normalize and write output
    const float inv_l0 = 1.0f / l0;
    const float inv_l1 = 1.0f / l1;
    #pragma unroll
    for (int n = 0; n < 16; ++n) {
        const int col = n * 8 + 2 * t;
        if (valid_q0) {
            float2 out0 = make_float2(o_reg[n][0] * inv_l0, o_reg[n][1] * inv_l0);
            *reinterpret_cast<float2*>(&O_bh[static_cast<size_t>(q_row0) * 128 + col]) = out0;
        }
        if (valid_q1) {
            float2 out1 = make_float2(o_reg[n][2] * inv_l1, o_reg[n][3] * inv_l1);
            *reinterpret_cast<float2*>(&O_bh[static_cast<size_t>(q_row1) * 128 + col]) = out1;
        }
    }
#else
    cascade_attention_simt_block(
        Q_bh, Kp_h, Vp_h, Ks_bh, Vs_bh, O_bh,
        q_block_row, prefix_len, suffix_len, 128, scale_log2e);
#endif
}

// General fallback kernel for any head_dim != 128 (1..128)
__global__ void cascade_attention_general_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ K_prefix,
    const float* __restrict__ V_prefix,
    const float* __restrict__ K_suffix,
    const float* __restrict__ V_suffix,
    float* __restrict__ output,
    int num_heads,
    int prefix_len,
    int suffix_len,
    int head_dim,
    int q_blocks_per_seq,
    float scale_log2e) {
    const int h = blockIdx.y;
    const int b = blockIdx.x / q_blocks_per_seq;
    const int q_blk = blockIdx.x % q_blocks_per_seq;
    const int q_block_row = q_blk * kTcBr;

    const size_t bh = static_cast<size_t>(b) * num_heads + h;
    cascade_attention_simt_block(
        Q + bh * suffix_len * head_dim,
        K_prefix + static_cast<size_t>(h) * prefix_len * head_dim,
        V_prefix + static_cast<size_t>(h) * prefix_len * head_dim,
        K_suffix + bh * suffix_len * head_dim,
        V_suffix + bh * suffix_len * head_dim,
        output + bh * suffix_len * head_dim,
        q_block_row, prefix_len, suffix_len, head_dim, scale_log2e);
}

}  // namespace

// Q, K_prefix, V_prefix, K_suffix, V_suffix, output are device pointers
extern "C" void solve(const float* Q, const float* K_prefix, const float* V_prefix,
                      const float* K_suffix, const float* V_suffix, float* output, int batch_size,
                      int num_heads, int prefix_len, int suffix_len, int head_dim) {
    if (batch_size <= 0 || num_heads <= 0 || suffix_len <= 0 || head_dim <= 0) return;

    const float scale_log2e = rsqrtf(static_cast<float>(head_dim)) * kLog2e;
    const int q_blocks_per_seq = (suffix_len + kTcBr - 1) / kTcBr;
    const dim3 grid(batch_size * q_blocks_per_seq, num_heads);

    if (head_dim == 128) {
        cascade_attention_tc_d128_kernel<<<grid, kTcThreads>>>(
            Q, K_prefix, V_prefix, K_suffix, V_suffix, output,
            num_heads, prefix_len, suffix_len, q_blocks_per_seq, scale_log2e);
    } else {
        cascade_attention_general_kernel<<<grid, kTcThreads>>>(
            Q, K_prefix, V_prefix, K_suffix, V_suffix, output,
            num_heads, prefix_len, suffix_len, head_dim, q_blocks_per_seq, scale_log2e);
    }
}
