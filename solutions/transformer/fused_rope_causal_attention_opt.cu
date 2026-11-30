#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <float.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>

namespace {

constexpr int kTcBr = 64;        // 4 warps * 16 Q rows/warp for d=64 Tensor Core
constexpr int kTcBc = 32;        // KV tile size
constexpr int kTcThreads = 128;  // 4 warps

constexpr int kWarpSize = 32;
constexpr int kGeneralWarps = 4;
constexpr int kGeneralThreads = kWarpSize * kGeneralWarps;
constexpr float kLog2E = 1.4426950408889634f;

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

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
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

// SM 7.5 3-MMA FP16-Split Tensor Core FlashAttention with fused on-the-fly RoPE for head_dim = 64.
// - Br = 64 (4 warps x 16 Q rows/warp), Bc = 32, 128 threads.
// - Q is rotated on-the-fly in registers, pre-scaled by (1/sqrt(64)) * log2(e), and split to FP16 hi/lo.
// - K is rotated on-the-fly during tile load into sK_hi / sK_lo; V is transposed into sV_hi / sV_lo.
// - Pure-register Online Softmax with exp2f and branch-free interior causal tiles.
// - Reverse Q-block scheduling with Q-heads grouped in blockIdx.x for GQA L2 reuse.
__global__ void __launch_bounds__(128, 2)
fused_rope_causal_attention_tc_d64_kernel(const float* __restrict__ Q,
                                          const float* __restrict__ K,
                                          const float* __restrict__ V,
                                          const float* __restrict__ cos_table,
                                          const float* __restrict__ sin_table,
                                          float* __restrict__ output,
                                          int num_q_heads,
                                          int num_kv_heads,
                                          int seq_len,
                                          float scale_log2e) {
    const int q_head = blockIdx.x;
    const int q_block_idx = gridDim.y - 1 - blockIdx.y;
    const int q_block_row = q_block_idx * kTcBr;
    if (q_head >= num_q_heads || q_block_row >= seq_len) {
        return;
    }

    const int group_size = num_q_heads / num_kv_heads;
    const int kv_head = q_head / group_size;

    const float* Q_head = Q + static_cast<size_t>(q_head) * seq_len * 64;
    const float* K_head = K + static_cast<size_t>(kv_head) * seq_len * 64;
    const float* V_head = V + static_cast<size_t>(kv_head) * seq_len * 64;
    float* O_head = output + static_cast<size_t>(q_head) * seq_len * 64;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;  // 0..3 (16 Q rows per warp)
    const int lane = tid & 31;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    // 18.0 KB total shared memory
    __shared__ __half sK_hi[32][72];
    __shared__ __half sK_lo[32][72];
    __shared__ __half sV_hi[64][36];
    __shared__ __half sV_lo[64][36];

    const int q_len = min(kTcBr, seq_len - q_block_row);
    const int q_max_row = q_block_row + q_len - 1;

    const int g = lane >> 2;  // 0..7
    const int t = lane & 3;   // 0..3

    const int q_row0 = q_block_row + warp_id * 16 + g;
    const int q_row1 = q_row0 + 8;
    const bool valid_q0 = (q_row0 < seq_len);
    const bool valid_q1 = (q_row1 < seq_len);

    // Load Q (16x64 per warp) directly into registers, apply rotate-half RoPE,
    // pre-scale by scale_log2e, and split into FP16 hi/lo.
    uint32_t q_hi[8][2];
    uint32_t q_lo[8][2];
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        const int col = ks * 8 + 2 * t;  // 0..30 (even)
        if (valid_q0) {
            const float2 q1 = *reinterpret_cast<const float2*>(&Q_head[static_cast<size_t>(q_row0) * 64 + col]);
            const float2 q2 = *reinterpret_cast<const float2*>(&Q_head[static_cast<size_t>(q_row0) * 64 + col + 32]);
            const float2 c = *reinterpret_cast<const float2*>(&cos_table[static_cast<size_t>(q_row0) * 32 + col]);
            const float2 s = *reinterpret_cast<const float2*>(&sin_table[static_cast<size_t>(q_row0) * 32 + col]);
            const float r1x = fmaf(q1.x, c.x, -q2.x * s.x) * scale_log2e;
            const float r1y = fmaf(q1.y, c.y, -q2.y * s.y) * scale_log2e;
            const float r2x = fmaf(q2.x, c.x, q1.x * s.x) * scale_log2e;
            const float r2y = fmaf(q2.y, c.y, q1.y * s.y) * scale_log2e;
            split_f32_to_half2(r1x, r1y, q_hi[ks][0], q_lo[ks][0]);
            split_f32_to_half2(r2x, r2y, q_hi[ks + 4][0], q_lo[ks + 4][0]);
        } else {
            q_hi[ks][0] = 0;
            q_lo[ks][0] = 0;
            q_hi[ks + 4][0] = 0;
            q_lo[ks + 4][0] = 0;
        }
        if (valid_q1) {
            const float2 q1 = *reinterpret_cast<const float2*>(&Q_head[static_cast<size_t>(q_row1) * 64 + col]);
            const float2 q2 = *reinterpret_cast<const float2*>(&Q_head[static_cast<size_t>(q_row1) * 64 + col + 32]);
            const float2 c = *reinterpret_cast<const float2*>(&cos_table[static_cast<size_t>(q_row1) * 32 + col]);
            const float2 s = *reinterpret_cast<const float2*>(&sin_table[static_cast<size_t>(q_row1) * 32 + col]);
            const float r1x = fmaf(q1.x, c.x, -q2.x * s.x) * scale_log2e;
            const float r1y = fmaf(q1.y, c.y, -q2.y * s.y) * scale_log2e;
            const float r2x = fmaf(q2.x, c.x, q1.x * s.x) * scale_log2e;
            const float r2y = fmaf(q2.y, c.y, q1.y * s.y) * scale_log2e;
            split_f32_to_half2(r1x, r1y, q_hi[ks][1], q_lo[ks][1]);
            split_f32_to_half2(r2x, r2y, q_hi[ks + 4][1], q_lo[ks + 4][1]);
        } else {
            q_hi[ks][1] = 0;
            q_lo[ks][1] = 0;
            q_hi[ks + 4][1] = 0;
            q_lo[ks + 4][1] = 0;
        }
    }

    float o_reg[8][4];
    #pragma unroll
    for (int n = 0; n < 8; ++n) {
        o_reg[n][0] = 0.0f;
        o_reg[n][1] = 0.0f;
        o_reg[n][2] = 0.0f;
        o_reg[n][3] = 0.0f;
    }
    float m0 = -FLT_MAX, m1 = -FLT_MAX;
    float l0 = 0.0f, l1 = 0.0f;

    for (int k_start = 0; k_start <= q_max_row; k_start += kTcBc) {
        const int kv_len = min(kTcBc, seq_len - k_start);

        // Cooperatively load K (32x64, rotated on-the-fly) and V (32x64 -> transposed 64x32).
        // 128 threads * 2 iterations = 256 pairs of float4 (32 rows x 8 float4 pairs/row).
        #pragma unroll
        for (int iter = 0; iter < 2; ++iter) {
            const int idx = tid + iter * kTcThreads;  // 0..255
            const int r = idx >> 3;                   // 0..31
            const int c4 = (idx & 7) << 2;            // 0, 4, ..., 28
            if (r < kv_len) {
                const size_t k_off1 = static_cast<size_t>(k_start + r) * 64 + c4;
                const size_t k_off2 = k_off1 + 32;
                const size_t cs_off = static_cast<size_t>(k_start + r) * 32 + c4;

                const float4 k1 = *reinterpret_cast<const float4*>(&K_head[k_off1]);
                const float4 k2 = *reinterpret_cast<const float4*>(&K_head[k_off2]);
                const float4 c = *reinterpret_cast<const float4*>(&cos_table[cs_off]);
                const float4 s = *reinterpret_cast<const float4*>(&sin_table[cs_off]);

                const float rk1x = fmaf(k1.x, c.x, -k2.x * s.x);
                const float rk1y = fmaf(k1.y, c.y, -k2.y * s.y);
                const float rk1z = fmaf(k1.z, c.z, -k2.z * s.z);
                const float rk1w = fmaf(k1.w, c.w, -k2.w * s.w);

                const float rk2x = fmaf(k2.x, c.x, k1.x * s.x);
                const float rk2y = fmaf(k2.y, c.y, k1.y * s.y);
                const float rk2z = fmaf(k2.z, c.z, k1.z * s.z);
                const float rk2w = fmaf(k2.w, c.w, k1.w * s.w);

                uint32_t kh0, kl0, kh1, kl1;
                split_f32_to_half2(rk1x, rk1y, kh0, kl0);
                split_f32_to_half2(rk1z, rk1w, kh1, kl1);
                *reinterpret_cast<uint32_t*>(&sK_hi[r][c4]) = kh0;
                *reinterpret_cast<uint32_t*>(&sK_lo[r][c4]) = kl0;
                *reinterpret_cast<uint32_t*>(&sK_hi[r][c4 + 2]) = kh1;
                *reinterpret_cast<uint32_t*>(&sK_lo[r][c4 + 2]) = kl1;

                split_f32_to_half2(rk2x, rk2y, kh0, kl0);
                split_f32_to_half2(rk2z, rk2w, kh1, kl1);
                *reinterpret_cast<uint32_t*>(&sK_hi[r][c4 + 32]) = kh0;
                *reinterpret_cast<uint32_t*>(&sK_lo[r][c4 + 32]) = kl0;
                *reinterpret_cast<uint32_t*>(&sK_hi[r][c4 + 34]) = kh1;
                *reinterpret_cast<uint32_t*>(&sK_lo[r][c4 + 34]) = kl1;

                const float4 v1 = *reinterpret_cast<const float4*>(&V_head[k_off1]);
                const float4 v2 = *reinterpret_cast<const float4*>(&V_head[k_off2]);
                __half vh;
                vh = __float2half(v1.x); sV_hi[c4 + 0][r] = vh; sV_lo[c4 + 0][r] = __float2half(v1.x - __half2float(vh));
                vh = __float2half(v1.y); sV_hi[c4 + 1][r] = vh; sV_lo[c4 + 1][r] = __float2half(v1.y - __half2float(vh));
                vh = __float2half(v1.z); sV_hi[c4 + 2][r] = vh; sV_lo[c4 + 2][r] = __float2half(v1.z - __half2float(vh));
                vh = __float2half(v1.w); sV_hi[c4 + 3][r] = vh; sV_lo[c4 + 3][r] = __float2half(v1.w - __half2float(vh));

                vh = __float2half(v2.x); sV_hi[c4 + 32][r] = vh; sV_lo[c4 + 32][r] = __float2half(v2.x - __half2float(vh));
                vh = __float2half(v2.y); sV_hi[c4 + 33][r] = vh; sV_lo[c4 + 33][r] = __float2half(v2.y - __half2float(vh));
                vh = __float2half(v2.z); sV_hi[c4 + 34][r] = vh; sV_lo[c4 + 34][r] = __float2half(v2.z - __half2float(vh));
                vh = __float2half(v2.w); sV_hi[c4 + 35][r] = vh; sV_lo[c4 + 35][r] = __float2half(v2.w - __half2float(vh));
            } else {
                *reinterpret_cast<uint32_t*>(&sK_hi[r][c4]) = 0;
                *reinterpret_cast<uint32_t*>(&sK_lo[r][c4]) = 0;
                *reinterpret_cast<uint32_t*>(&sK_hi[r][c4 + 2]) = 0;
                *reinterpret_cast<uint32_t*>(&sK_lo[r][c4 + 2]) = 0;
                *reinterpret_cast<uint32_t*>(&sK_hi[r][c4 + 32]) = 0;
                *reinterpret_cast<uint32_t*>(&sK_lo[r][c4 + 32]) = 0;
                *reinterpret_cast<uint32_t*>(&sK_hi[r][c4 + 34]) = 0;
                *reinterpret_cast<uint32_t*>(&sK_lo[r][c4 + 34]) = 0;
                const __half zero_h = __float2half(0.0f);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    sV_hi[c4 + j][r] = zero_h;
                    sV_lo[c4 + j][r] = zero_h;
                    sV_hi[c4 + 32 + j][r] = zero_h;
                    sV_lo[c4 + 32 + j][r] = zero_h;
                }
            }
        }
        __syncthreads();

        // 3-MMA Q @ K^T: (16x64) @ (32x64)^T -> s_reg[4][4]
        float s_reg[4][4];
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            s_reg[n][0] = 0.0f;
            s_reg[n][1] = 0.0f;
            s_reg[n][2] = 0.0f;
            s_reg[n][3] = 0.0f;
        }
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const uint32_t qh0 = q_hi[ks][0], qh1 = q_hi[ks][1];
            const uint32_t ql0 = q_lo[ks][0], ql1 = q_lo[ks][1];
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                const uint32_t kh = *reinterpret_cast<const uint32_t*>(&sK_hi[n * 8 + g][ks * 8 + 2 * t]);
                const uint32_t kl = *reinterpret_cast<const uint32_t*>(&sK_lo[n * 8 + g][ks * 8 + 2 * t]);
                mma_m16n8k8_f32(s_reg[n][0], s_reg[n][1], s_reg[n][2], s_reg[n][3], qh0, qh1, kh);
                mma_m16n8k8_f32(s_reg[n][0], s_reg[n][1], s_reg[n][2], s_reg[n][3], qh0, qh1, kl);
                mma_m16n8k8_f32(s_reg[n][0], s_reg[n][1], s_reg[n][2], s_reg[n][3], ql0, ql1, kh);
            }
        }

        // Pure-register Online Softmax with causal masking and exp2f
        const bool is_full_tile = (k_start + kTcBc - 1 <= q_block_row + warp_id * 16) && valid_q1;
        float rmax0 = -FLT_MAX;
        float rmax1 = -FLT_MAX;
        if (is_full_tile) {
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                rmax0 = fmaxf(rmax0, fmaxf(s_reg[n][0], s_reg[n][1]));
                rmax1 = fmaxf(rmax1, fmaxf(s_reg[n][2], s_reg[n][3]));
            }
        } else {
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                const int kcol0 = k_start + n * 8 + 2 * t;
                const int kcol1 = kcol0 + 1;
                if (!valid_q0 || kcol0 > q_row0 || kcol0 >= seq_len) s_reg[n][0] = -FLT_MAX;
                if (!valid_q0 || kcol1 > q_row0 || kcol1 >= seq_len) s_reg[n][1] = -FLT_MAX;
                if (!valid_q1 || kcol0 > q_row1 || kcol0 >= seq_len) s_reg[n][2] = -FLT_MAX;
                if (!valid_q1 || kcol1 > q_row1 || kcol1 >= seq_len) s_reg[n][3] = -FLT_MAX;
                rmax0 = fmaxf(rmax0, fmaxf(s_reg[n][0], s_reg[n][1]));
                rmax1 = fmaxf(rmax1, fmaxf(s_reg[n][2], s_reg[n][3]));
            }
        }

        const float tile_max0 = subwarp4_max(rmax0);
        const float tile_max1 = subwarp4_max(rmax1);
        const float m_new0 = fmaxf(m0, tile_max0);
        const float m_new1 = fmaxf(m1, tile_max1);
        const float alpha0 = (m0 > -FLT_MAX * 0.5f) ? exp2f(m0 - m_new0) : 0.0f;
        const float alpha1 = (m1 > -FLT_MAX * 0.5f) ? exp2f(m1 - m_new1) : 0.0f;

        #pragma unroll
        for (int n = 0; n < 8; ++n) {
            o_reg[n][0] *= alpha0;
            o_reg[n][1] *= alpha0;
            o_reg[n][2] *= alpha1;
            o_reg[n][3] *= alpha1;
        }

        uint32_t p_hi[4][2];
        uint32_t p_lo[4][2];
        float rsum0 = 0.0f;
        float rsum1 = 0.0f;
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            const float p0 = (s_reg[n][0] > -FLT_MAX * 0.5f) ? exp2f(s_reg[n][0] - m_new0) : 0.0f;
            const float p1 = (s_reg[n][1] > -FLT_MAX * 0.5f) ? exp2f(s_reg[n][1] - m_new0) : 0.0f;
            const float p2 = (s_reg[n][2] > -FLT_MAX * 0.5f) ? exp2f(s_reg[n][2] - m_new1) : 0.0f;
            const float p3 = (s_reg[n][3] > -FLT_MAX * 0.5f) ? exp2f(s_reg[n][3] - m_new1) : 0.0f;
            rsum0 += p0 + p1;
            rsum1 += p2 + p3;
            split_f32_to_half2(p0, p1, p_hi[n][0], p_lo[n][0]);
            split_f32_to_half2(p2, p3, p_hi[n][1], p_lo[n][1]);
        }
        l0 = l0 * alpha0 + subwarp4_sum(rsum0);
        l1 = l1 * alpha1 + subwarp4_sum(rsum1);
        m0 = m_new0;
        m1 = m_new1;

        // 3-MMA P @ V: (16x32) @ (32x64) -> o_reg[8][4]
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const uint32_t ph0 = p_hi[ks][0], ph1 = p_hi[ks][1];
            const uint32_t pl0 = p_lo[ks][0], pl1 = p_lo[ks][1];
            #pragma unroll
            for (int n = 0; n < 8; ++n) {
                const uint32_t vh = *reinterpret_cast<const uint32_t*>(&sV_hi[n * 8 + g][ks * 8 + 2 * t]);
                const uint32_t vl = *reinterpret_cast<const uint32_t*>(&sV_lo[n * 8 + g][ks * 8 + 2 * t]);
                mma_m16n8k8_f32(o_reg[n][0], o_reg[n][1], o_reg[n][2], o_reg[n][3], ph0, ph1, vh);
                mma_m16n8k8_f32(o_reg[n][0], o_reg[n][1], o_reg[n][2], o_reg[n][3], ph0, ph1, vl);
                mma_m16n8k8_f32(o_reg[n][0], o_reg[n][1], o_reg[n][2], o_reg[n][3], pl0, pl1, vh);
            }
        }
        __syncthreads();
    }

    if (valid_q0) {
        const float inv_l0 = 1.0f / l0;
        float* out0 = &O_head[static_cast<size_t>(q_row0) * 64];
        #pragma unroll
        for (int n = 0; n < 8; ++n) {
            *reinterpret_cast<float2*>(&out0[n * 8 + 2 * t]) =
                make_float2(o_reg[n][0] * inv_l0, o_reg[n][1] * inv_l0);
        }
    }
    if (valid_q1) {
        const float inv_l1 = 1.0f / l1;
        float* out1 = &O_head[static_cast<size_t>(q_row1) * 64];
        #pragma unroll
        for (int n = 0; n < 8; ++n) {
            *reinterpret_cast<float2*>(&out1[n * 8 + 2 * t]) =
                make_float2(o_reg[n][2] * inv_l1, o_reg[n][3] * inv_l1);
        }
    }
#else
    // Complete SIMT fallback for PTX / architectures < sm_75:
    // Each of the 4 warps processes its 16 Q rows with exact on-the-fly RoPE and online softmax.
    for (int r = 0; r < 16; ++r) {
        const int row = q_block_row + warp_id * 16 + r;
        if (row >= seq_len) {
            break;
        }
        const float* q_row = Q_head + static_cast<size_t>(row) * 64;
        const float* cos_q = cos_table + static_cast<size_t>(row) * 32;
        const float* sin_q = sin_table + static_cast<size_t>(row) * 32;

        const float q1 = q_row[lane];
        const float q2 = q_row[lane + 32];
        const float cq = cos_q[lane];
        const float sq = sin_q[lane];
        const float rq1 = fmaf(q1, cq, -q2 * sq) * scale_log2e;
        const float rq2 = fmaf(q2, cq, q1 * sq) * scale_log2e;

        float o1 = 0.0f;
        float o2 = 0.0f;
        float m = -FLT_MAX;
        float l = 0.0f;

        for (int j = 0; j <= row; ++j) {
            const float* k_row = K_head + static_cast<size_t>(j) * 64;
            const float* v_row = V_head + static_cast<size_t>(j) * 64;
            const float* cos_k = cos_table + static_cast<size_t>(j) * 32;
            const float* sin_k = sin_table + static_cast<size_t>(j) * 32;

            const float k1 = k_row[lane];
            const float k2 = k_row[lane + 32];
            const float ck = cos_k[lane];
            const float sk = sin_k[lane];
            const float rk1 = fmaf(k1, ck, -k2 * sk);
            const float rk2 = fmaf(k2, ck, k1 * sk);

            const float score = warp_reduce_sum(fmaf(rq1, rk1, rq2 * rk2));
            const float m_new = fmaxf(m, score);
            const float alpha = (m > -FLT_MAX * 0.5f) ? exp2f(m - m_new) : 0.0f;
            const float weight = exp2f(score - m_new);
            l = l * alpha + weight;
            m = m_new;

            o1 = fmaf(weight, v_row[lane], o1 * alpha);
            o2 = fmaf(weight, v_row[lane + 32], o2 * alpha);
        }

        const float inv_l = 1.0f / l;
        float* out_row = O_head + static_cast<size_t>(row) * 64;
        out_row[lane] = o1 * inv_l;
        out_row[lane + 32] = o2 * inv_l;
    }
#endif
}

// General path for arbitrary even head_dim != 64 (2 <= head_dim <= 128).
// One warp per (q_head, query_row), reverse row-block scheduling, register-cached rotated Q, exp2f.
__global__ void fused_rope_causal_attention_general_kernel(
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
    float scale_log2e) {
    const int q_head = blockIdx.x;
    const int row_block = gridDim.y - 1 - blockIdx.y;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = row_block * kGeneralWarps + warp_id;
    if (q_head >= num_q_heads || row >= seq_len) {
        return;
    }

    const int group_size = num_q_heads / num_kv_heads;
    const int kv_head = q_head / group_size;
    const int half_dim = head_dim >> 1;

    const float* q_row = Q + (static_cast<size_t>(q_head) * seq_len + row) * head_dim;
    const float* k_head = K + static_cast<size_t>(kv_head) * seq_len * head_dim;
    const float* v_head = V + static_cast<size_t>(kv_head) * seq_len * head_dim;
    const float* cos_q = cos_table + static_cast<size_t>(row) * half_dim;
    const float* sin_q = sin_table + static_cast<size_t>(row) * half_dim;
    float* out_row = output + (static_cast<size_t>(q_head) * seq_len + row) * head_dim;

    // head_dim <= 128 => half_dim <= 64 => at most 2 pairs per lane.
    float rq1[2] = {0.0f, 0.0f};
    float rq2[2] = {0.0f, 0.0f};
    float o1[2] = {0.0f, 0.0f};
    float o2[2] = {0.0f, 0.0f};

    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int d = lane + i * kWarpSize;
        if (d < half_dim) {
            const float x1 = q_row[d];
            const float x2 = q_row[d + half_dim];
            const float cq = cos_q[d];
            const float sq = sin_q[d];
            rq1[i] = fmaf(x1, cq, -x2 * sq) * scale_log2e;
            rq2[i] = fmaf(x2, cq, x1 * sq) * scale_log2e;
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
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int d = lane + i * kWarpSize;
            if (d < half_dim) {
                const float k1 = k_row[d];
                const float k2 = k_row[d + half_dim];
                const float ck = cos_k[d];
                const float sk = sin_k[d];
                const float rk1 = fmaf(k1, ck, -k2 * sk);
                const float rk2 = fmaf(k2, ck, k1 * sk);
                dot = fmaf(rq1[i], rk1, fmaf(rq2[i], rk2, dot));
            }
        }
        const float score = warp_reduce_sum(dot);

        const float m_new = fmaxf(m, score);
        const float alpha = (m > -FLT_MAX * 0.5f) ? exp2f(m - m_new) : 0.0f;
        const float weight = exp2f(score - m_new);
        l = l * alpha + weight;
        m = m_new;

        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int d = lane + i * kWarpSize;
            if (d < half_dim) {
                o1[i] = fmaf(weight, v_row[d], o1[i] * alpha);
                o2[i] = fmaf(weight, v_row[d + half_dim], o2[i] * alpha);
            }
        }
    }

    const float inv_l = 1.0f / l;
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int d = lane + i * kWarpSize;
        if (d < half_dim) {
            out_row[d] = o1[i] * inv_l;
            out_row[d + half_dim] = o2[i] * inv_l;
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

    const float scale_log2e = (1.0f / sqrtf(static_cast<float>(head_dim))) * kLog2E;

    if (head_dim == 64) {
        const dim3 block(kTcThreads);
        const dim3 grid(num_q_heads, (seq_len + kTcBr - 1) / kTcBr);
        fused_rope_causal_attention_tc_d64_kernel<<<grid, block>>>(
            Q, K, V, cos, sin, output, num_q_heads, num_kv_heads, seq_len, scale_log2e);
        return;
    }

    const dim3 block(kGeneralThreads);
    const dim3 grid(num_q_heads, (seq_len + kGeneralWarps - 1) / kGeneralWarps);
    fused_rope_causal_attention_general_kernel<<<grid, block>>>(
        Q, K, V, cos, sin, output, num_q_heads, num_kv_heads, seq_len, head_dim, scale_log2e);
}
