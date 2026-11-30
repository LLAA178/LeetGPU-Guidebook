#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <float.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr int kWarpSize = 32;
constexpr int kGenWarps = 4;
constexpr int kGenThreads = kWarpSize * kGenWarps;

constexpr int kTcBr = 64;   // 4 warps x 16 Q rows
constexpr int kTcThreads = 128;

constexpr float kLog2E = 1.44269504088896340736f;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
constexpr int kTcBc = 32;   // 32 KV rows per tile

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
#endif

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

// SM 7.5 3-MMA FP16-Split Tensor Core Differential Attention for head_dim == 64 (2 * head_dim == 128):
// - Br = 64 (4 warps x 16 Q rows), Bc = 32, 128 threads, 18.4 KB shared memory (2 blocks/SM).
// - Reuses a single shared memory union for K1|K2 (17.4 KB) and transposed V (18.4 KB).
// - Fuses (A1, A2) @ V so each V tile is loaded from global & shared memory only ONCE.
// - Pre-scales Q1, Q2 by log2(e) / sqrt(64) and uses exp2f for fast base-2 online softmax.
// - Reverse block scheduling eliminates causal tail imbalance.
__global__ void __launch_bounds__(128, 2)
diff_attn_tc_d64_kernel(const float* __restrict__ Q,
                        const float* __restrict__ K,
                        const float* __restrict__ V,
                        const float* __restrict__ lambdas,
                        float* __restrict__ output,
                        int seq_len,
                        int num_heads,
                        float scale_log2,
                        float out_scale) {
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int q_block_idx = gridDim.x - 1 - blockIdx.x;
    const int q_block_row = q_block_idx * kTcBr;
    const int head = blockIdx.y;
    const size_t row_stride = static_cast<size_t>(num_heads) * 128;
    const size_t head_off = static_cast<size_t>(head) * 128;
    const float lam = lambdas[head];

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    union SmemUnion {
        struct {
            __half hi[32][136];
            __half lo[32][136];
        } k;
        struct {
            __half hi[128][36];
            __half lo[128][36];
        } v;
    };
    __shared__ SmemUnion smem;
    __shared__ uint32_t sP1_hi[4][4][2][32];
    __shared__ uint32_t sP1_lo[4][4][2][32];

    const int g = lane >> 2;  // 0..7
    const int t = lane & 3;   // 0..3

    const int q_len = min(kTcBr, seq_len - q_block_row);
    const int q_max_row = q_block_row + q_len - 1;
    const int q_row0 = q_block_row + warp_id * 16 + g;
    const int q_row1 = q_row0 + 8;
    const bool valid_q0 = (q_row0 < seq_len);
    const bool valid_q1 = (q_row1 < seq_len);

    // Load Q1 (0..63) and Q2 (64..127) directly into registers, pre-scaled by log2(e)/sqrt(64).
    uint32_t q1_hi[8][2], q1_lo[8][2];
    uint32_t q2_hi[8][2], q2_lo[8][2];
    const float* q0_ptr = valid_q0 ? (Q + static_cast<size_t>(q_row0) * row_stride + head_off) : nullptr;
    const float* q1_ptr = valid_q1 ? (Q + static_cast<size_t>(q_row1) * row_stride + head_off) : nullptr;

    #pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        const int col = ks * 8 + 2 * t;
        if (valid_q0) {
            float2 v1 = *reinterpret_cast<const float2*>(q0_ptr + col);
            float2 v2 = *reinterpret_cast<const float2*>(q0_ptr + 64 + col);
            split_f32_to_half2(v1.x * scale_log2, v1.y * scale_log2, q1_hi[ks][0], q1_lo[ks][0]);
            split_f32_to_half2(v2.x * scale_log2, v2.y * scale_log2, q2_hi[ks][0], q2_lo[ks][0]);
        } else {
            q1_hi[ks][0] = 0; q1_lo[ks][0] = 0;
            q2_hi[ks][0] = 0; q2_lo[ks][0] = 0;
        }
        if (valid_q1) {
            float2 v1 = *reinterpret_cast<const float2*>(q1_ptr + col);
            float2 v2 = *reinterpret_cast<const float2*>(q1_ptr + 64 + col);
            split_f32_to_half2(v1.x * scale_log2, v1.y * scale_log2, q1_hi[ks][1], q1_lo[ks][1]);
            split_f32_to_half2(v2.x * scale_log2, v2.y * scale_log2, q2_hi[ks][1], q2_lo[ks][1]);
        } else {
            q1_hi[ks][1] = 0; q1_lo[ks][1] = 0;
            q2_hi[ks][1] = 0; q2_lo[ks][1] = 0;
        }
    }

    float o1_reg[16][4];
    float o2_reg[16][4];
    #pragma unroll
    for (int n = 0; n < 16; ++n) {
        o1_reg[n][0] = 0.0f; o1_reg[n][1] = 0.0f; o1_reg[n][2] = 0.0f; o1_reg[n][3] = 0.0f;
        o2_reg[n][0] = 0.0f; o2_reg[n][1] = 0.0f; o2_reg[n][2] = 0.0f; o2_reg[n][3] = 0.0f;
    }

    float m1_0 = -FLT_MAX, m1_1 = -FLT_MAX;
    float l1_0 = 0.0f, l1_1 = 0.0f;
    float m2_0 = -FLT_MAX, m2_1 = -FLT_MAX;
    float l2_0 = 0.0f, l2_1 = 0.0f;

    for (int k_start = 0; k_start <= q_max_row; k_start += kTcBc) {
        const int kv_len = min(kTcBc, seq_len - k_start);

        // Phase 1: Cooperatively load K (32 x 128) into smem.k (128 threads x 8 float4 = 1024 float4).
        #pragma unroll
        for (int iter = 0; iter < 8; ++iter) {
            const int idx = tid + iter * kTcThreads;  // 0..1023
            const int r = idx >> 5;                   // 0..31
            const int c4 = (idx & 31) << 2;           // 0, 4, ..., 124
            if (r < kv_len) {
                const float* k_ptr = K + static_cast<size_t>(k_start + r) * row_stride + head_off + c4;
                float4 kv = *reinterpret_cast<const float4*>(k_ptr);
                uint32_t kh0, kl0, kh1, kl1;
                split_f32_to_half2(kv.x, kv.y, kh0, kl0);
                split_f32_to_half2(kv.z, kv.w, kh1, kl1);
                *reinterpret_cast<uint32_t*>(&smem.k.hi[r][c4]) = kh0;
                *reinterpret_cast<uint32_t*>(&smem.k.lo[r][c4]) = kl0;
                *reinterpret_cast<uint32_t*>(&smem.k.hi[r][c4 + 2]) = kh1;
                *reinterpret_cast<uint32_t*>(&smem.k.lo[r][c4 + 2]) = kl1;
            } else {
                *reinterpret_cast<uint32_t*>(&smem.k.hi[r][c4]) = 0;
                *reinterpret_cast<uint32_t*>(&smem.k.lo[r][c4]) = 0;
                *reinterpret_cast<uint32_t*>(&smem.k.hi[r][c4 + 2]) = 0;
                *reinterpret_cast<uint32_t*>(&smem.k.lo[r][c4 + 2]) = 0;
            }
        }
        __syncthreads();

        const bool is_full_tile = (k_start + kTcBc - 1 <= q_block_row + warp_id * 16) && valid_q1;

        // 3-MMA S1 = Q1 @ K1^T
        float s1[4][4];
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            s1[n][0] = 0.0f; s1[n][1] = 0.0f; s1[n][2] = 0.0f; s1[n][3] = 0.0f;
        }
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const uint32_t qh0 = q1_hi[ks][0], qh1 = q1_hi[ks][1];
            const uint32_t ql0 = q1_lo[ks][0], ql1 = q1_lo[ks][1];
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                const uint32_t kh = *reinterpret_cast<const uint32_t*>(&smem.k.hi[n * 8 + g][ks * 8 + 2 * t]);
                const uint32_t kl = *reinterpret_cast<const uint32_t*>(&smem.k.lo[n * 8 + g][ks * 8 + 2 * t]);
                mma_m16n8k8_f32(s1[n][0], s1[n][1], s1[n][2], s1[n][3], qh0, qh1, kh);
                mma_m16n8k8_f32(s1[n][0], s1[n][1], s1[n][2], s1[n][3], qh0, qh1, kl);
                mma_m16n8k8_f32(s1[n][0], s1[n][1], s1[n][2], s1[n][3], ql0, ql1, kh);
            }
        }

        // Online softmax for A1
        float rmax1_0 = -FLT_MAX, rmax1_1 = -FLT_MAX;
        if (is_full_tile) {
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                rmax1_0 = fmaxf(rmax1_0, fmaxf(s1[n][0], s1[n][1]));
                rmax1_1 = fmaxf(rmax1_1, fmaxf(s1[n][2], s1[n][3]));
            }
        } else {
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                const int kc0 = k_start + n * 8 + 2 * t;
                const int kc1 = kc0 + 1;
                if (!valid_q0 || kc0 > q_row0 || kc0 >= seq_len) s1[n][0] = -FLT_MAX;
                if (!valid_q0 || kc1 > q_row0 || kc1 >= seq_len) s1[n][1] = -FLT_MAX;
                if (!valid_q1 || kc0 > q_row1 || kc0 >= seq_len) s1[n][2] = -FLT_MAX;
                if (!valid_q1 || kc1 > q_row1 || kc1 >= seq_len) s1[n][3] = -FLT_MAX;
                rmax1_0 = fmaxf(rmax1_0, fmaxf(s1[n][0], s1[n][1]));
                rmax1_1 = fmaxf(rmax1_1, fmaxf(s1[n][2], s1[n][3]));
            }
        }
        const float m1_new0 = fmaxf(m1_0, subwarp4_max(rmax1_0));
        const float m1_new1 = fmaxf(m1_1, subwarp4_max(rmax1_1));
        const float alpha1_0 = (m1_new0 > -FLT_MAX) ? exp2f(m1_0 - m1_new0) : 1.0f;
        const float alpha1_1 = (m1_new1 > -FLT_MAX) ? exp2f(m1_1 - m1_new1) : 1.0f;
        #pragma unroll
        for (int n = 0; n < 16; ++n) {
            o1_reg[n][0] *= alpha1_0;
            o1_reg[n][1] *= alpha1_0;
            o1_reg[n][2] *= alpha1_1;
            o1_reg[n][3] *= alpha1_1;
        }
        float rsum1_0 = 0.0f, rsum1_1 = 0.0f;
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            const float p0 = (s1[n][0] > -FLT_MAX * 0.5f) ? exp2f(s1[n][0] - m1_new0) : 0.0f;
            const float p1 = (s1[n][1] > -FLT_MAX * 0.5f) ? exp2f(s1[n][1] - m1_new0) : 0.0f;
            const float p2 = (s1[n][2] > -FLT_MAX * 0.5f) ? exp2f(s1[n][2] - m1_new1) : 0.0f;
            const float p3 = (s1[n][3] > -FLT_MAX * 0.5f) ? exp2f(s1[n][3] - m1_new1) : 0.0f;
            rsum1_0 += p0 + p1;
            rsum1_1 += p2 + p3;
            uint32_t h0, l0, h1, l1;
            split_f32_to_half2(p0, p1, h0, l0);
            split_f32_to_half2(p2, p3, h1, l1);
            sP1_hi[warp_id][n][0][lane] = h0;
            sP1_lo[warp_id][n][0][lane] = l0;
            sP1_hi[warp_id][n][1][lane] = h1;
            sP1_lo[warp_id][n][1][lane] = l1;
        }
        l1_0 = l1_0 * alpha1_0 + subwarp4_sum(rsum1_0);
        l1_1 = l1_1 * alpha1_1 + subwarp4_sum(rsum1_1);
        m1_0 = m1_new0;
        m1_1 = m1_new1;

        // 3-MMA S2 = Q2 @ K2^T
        float s2[4][4];
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            s2[n][0] = 0.0f; s2[n][1] = 0.0f; s2[n][2] = 0.0f; s2[n][3] = 0.0f;
        }
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const uint32_t qh0 = q2_hi[ks][0], qh1 = q2_hi[ks][1];
            const uint32_t ql0 = q2_lo[ks][0], ql1 = q2_lo[ks][1];
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                const uint32_t kh = *reinterpret_cast<const uint32_t*>(&smem.k.hi[n * 8 + g][64 + ks * 8 + 2 * t]);
                const uint32_t kl = *reinterpret_cast<const uint32_t*>(&smem.k.lo[n * 8 + g][64 + ks * 8 + 2 * t]);
                mma_m16n8k8_f32(s2[n][0], s2[n][1], s2[n][2], s2[n][3], qh0, qh1, kh);
                mma_m16n8k8_f32(s2[n][0], s2[n][1], s2[n][2], s2[n][3], qh0, qh1, kl);
                mma_m16n8k8_f32(s2[n][0], s2[n][1], s2[n][2], s2[n][3], ql0, ql1, kh);
            }
        }

        // Online softmax for A2
        float rmax2_0 = -FLT_MAX, rmax2_1 = -FLT_MAX;
        if (is_full_tile) {
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                rmax2_0 = fmaxf(rmax2_0, fmaxf(s2[n][0], s2[n][1]));
                rmax2_1 = fmaxf(rmax2_1, fmaxf(s2[n][2], s2[n][3]));
            }
        } else {
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                const int kc0 = k_start + n * 8 + 2 * t;
                const int kc1 = kc0 + 1;
                if (!valid_q0 || kc0 > q_row0 || kc0 >= seq_len) s2[n][0] = -FLT_MAX;
                if (!valid_q0 || kc1 > q_row0 || kc1 >= seq_len) s2[n][1] = -FLT_MAX;
                if (!valid_q1 || kc0 > q_row1 || kc0 >= seq_len) s2[n][2] = -FLT_MAX;
                if (!valid_q1 || kc1 > q_row1 || kc1 >= seq_len) s2[n][3] = -FLT_MAX;
                rmax2_0 = fmaxf(rmax2_0, fmaxf(s2[n][0], s2[n][1]));
                rmax2_1 = fmaxf(rmax2_1, fmaxf(s2[n][2], s2[n][3]));
            }
        }
        const float m2_new0 = fmaxf(m2_0, subwarp4_max(rmax2_0));
        const float m2_new1 = fmaxf(m2_1, subwarp4_max(rmax2_1));
        const float alpha2_0 = (m2_new0 > -FLT_MAX) ? exp2f(m2_0 - m2_new0) : 1.0f;
        const float alpha2_1 = (m2_new1 > -FLT_MAX) ? exp2f(m2_1 - m2_new1) : 1.0f;
        #pragma unroll
        for (int n = 0; n < 16; ++n) {
            o2_reg[n][0] *= alpha2_0;
            o2_reg[n][1] *= alpha2_0;
            o2_reg[n][2] *= alpha2_1;
            o2_reg[n][3] *= alpha2_1;
        }
        uint32_t p2_hi[4][2], p2_lo[4][2];
        float rsum2_0 = 0.0f, rsum2_1 = 0.0f;
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            const float p0 = (s2[n][0] > -FLT_MAX * 0.5f) ? exp2f(s2[n][0] - m2_new0) : 0.0f;
            const float p1 = (s2[n][1] > -FLT_MAX * 0.5f) ? exp2f(s2[n][1] - m2_new0) : 0.0f;
            const float p2 = (s2[n][2] > -FLT_MAX * 0.5f) ? exp2f(s2[n][2] - m2_new1) : 0.0f;
            const float p3 = (s2[n][3] > -FLT_MAX * 0.5f) ? exp2f(s2[n][3] - m2_new1) : 0.0f;
            rsum2_0 += p0 + p1;
            rsum2_1 += p2 + p3;
            split_f32_to_half2(p0, p1, p2_hi[n][0], p2_lo[n][0]);
            split_f32_to_half2(p2, p3, p2_hi[n][1], p2_lo[n][1]);
        }
        l2_0 = l2_0 * alpha2_0 + subwarp4_sum(rsum2_0);
        l2_1 = l2_1 * alpha2_1 + subwarp4_sum(rsum2_1);
        m2_0 = m2_new0;
        m2_1 = m2_new1;

        __syncthreads();

        // Phase 2: Cooperatively load V (32 x 128 -> transposed 128 x 32) into smem.v.
        #pragma unroll
        for (int iter = 0; iter < 8; ++iter) {
            const int idx = tid + iter * kTcThreads;  // 0..1023
            const int r = idx >> 5;                   // 0..31
            const int c4 = (idx & 31) << 2;           // 0, 4, ..., 124
            if (r < kv_len) {
                const float* v_ptr = V + static_cast<size_t>(k_start + r) * row_stride + head_off + c4;
                float4 vv = *reinterpret_cast<const float4*>(v_ptr);
                __half vh0 = __float2half(vv.x), vh1 = __float2half(vv.y);
                __half vh2 = __float2half(vv.z), vh3 = __float2half(vv.w);
                smem.v.hi[c4 + 0][r] = vh0;
                smem.v.lo[c4 + 0][r] = __float2half(vv.x - __half2float(vh0));
                smem.v.hi[c4 + 1][r] = vh1;
                smem.v.lo[c4 + 1][r] = __float2half(vv.y - __half2float(vh1));
                smem.v.hi[c4 + 2][r] = vh2;
                smem.v.lo[c4 + 2][r] = __float2half(vv.z - __half2float(vh2));
                smem.v.hi[c4 + 3][r] = vh3;
                smem.v.lo[c4 + 3][r] = __float2half(vv.w - __half2float(vh3));
            } else {
                smem.v.hi[c4 + 0][r] = __float2half(0.0f);
                smem.v.lo[c4 + 0][r] = __float2half(0.0f);
                smem.v.hi[c4 + 1][r] = __float2half(0.0f);
                smem.v.lo[c4 + 1][r] = __float2half(0.0f);
                smem.v.hi[c4 + 2][r] = __float2half(0.0f);
                smem.v.lo[c4 + 2][r] = __float2half(0.0f);
                smem.v.hi[c4 + 3][r] = __float2half(0.0f);
                smem.v.lo[c4 + 3][r] = __float2half(0.0f);
            }
        }
        __syncthreads();

        // Fused 3-MMA P1 @ V and P2 @ V: share each (vh, vl) load from smem.v!
        #pragma unroll 1
        for (int ks = 0; ks < 4; ++ks) {
            const uint32_t p1h0 = sP1_hi[warp_id][ks][0][lane], p1h1 = sP1_hi[warp_id][ks][1][lane];
            const uint32_t p1l0 = sP1_lo[warp_id][ks][0][lane], p1l1 = sP1_lo[warp_id][ks][1][lane];
            const uint32_t p2h0 = p2_hi[ks][0], p2h1 = p2_hi[ks][1];
            const uint32_t p2l0 = p2_lo[ks][0], p2l1 = p2_lo[ks][1];
            #pragma unroll
            for (int n = 0; n < 16; ++n) {
                const uint32_t vh = *reinterpret_cast<const uint32_t*>(&smem.v.hi[n * 8 + g][ks * 8 + 2 * t]);
                const uint32_t vl = *reinterpret_cast<const uint32_t*>(&smem.v.lo[n * 8 + g][ks * 8 + 2 * t]);
                mma_m16n8k8_f32(o1_reg[n][0], o1_reg[n][1], o1_reg[n][2], o1_reg[n][3], p1h0, p1h1, vh);
                mma_m16n8k8_f32(o1_reg[n][0], o1_reg[n][1], o1_reg[n][2], o1_reg[n][3], p1h0, p1h1, vl);
                mma_m16n8k8_f32(o1_reg[n][0], o1_reg[n][1], o1_reg[n][2], o1_reg[n][3], p1l0, p1l1, vh);
                mma_m16n8k8_f32(o2_reg[n][0], o2_reg[n][1], o2_reg[n][2], o2_reg[n][3], p2h0, p2h1, vh);
                mma_m16n8k8_f32(o2_reg[n][0], o2_reg[n][1], o2_reg[n][2], o2_reg[n][3], p2h0, p2h1, vl);
                mma_m16n8k8_f32(o2_reg[n][0], o2_reg[n][1], o2_reg[n][2], o2_reg[n][3], p2l0, p2l1, vh);
            }
        }
        __syncthreads();
    }

    // Epilogue: O = (O1 / l1) - lambda * (O2 / l2), RMSNorm over 128 features, scale by (1 - lambda_init).
    if (valid_q0) {
        const float inv_l1 = 1.0f / l1_0;
        const float neg_lam_inv_l2 = -lam / l2_0;
        float sq_sum = 0.0f;
        #pragma unroll
        for (int n = 0; n < 16; ++n) {
            const float d0 = fmaf(neg_lam_inv_l2, o2_reg[n][0], o1_reg[n][0] * inv_l1);
            const float d1 = fmaf(neg_lam_inv_l2, o2_reg[n][1], o1_reg[n][1] * inv_l1);
            o1_reg[n][0] = d0;
            o1_reg[n][1] = d1;
            sq_sum = fmaf(d0, d0, fmaf(d1, d1, sq_sum));
        }
        sq_sum = subwarp4_sum(sq_sum);
        const float norm_scale = out_scale * rsqrtf(sq_sum * (1.0f / 128.0f) + 1e-5f);
        float* out0 = output + static_cast<size_t>(q_row0) * row_stride + head_off;
        #pragma unroll
        for (int n = 0; n < 16; ++n) {
            *reinterpret_cast<float2*>(out0 + n * 8 + 2 * t) =
                make_float2(o1_reg[n][0] * norm_scale, o1_reg[n][1] * norm_scale);
        }
    }
    if (valid_q1) {
        const float inv_l1 = 1.0f / l1_1;
        const float neg_lam_inv_l2 = -lam / l2_1;
        float sq_sum = 0.0f;
        #pragma unroll
        for (int n = 0; n < 16; ++n) {
            const float d2 = fmaf(neg_lam_inv_l2, o2_reg[n][2], o1_reg[n][2] * inv_l1);
            const float d3 = fmaf(neg_lam_inv_l2, o2_reg[n][3], o1_reg[n][3] * inv_l1);
            o1_reg[n][2] = d2;
            o1_reg[n][3] = d3;
            sq_sum = fmaf(d2, d2, fmaf(d3, d3, sq_sum));
        }
        sq_sum = subwarp4_sum(sq_sum);
        const float norm_scale = out_scale * rsqrtf(sq_sum * (1.0f / 128.0f) + 1e-5f);
        float* out1 = output + static_cast<size_t>(q_row1) * row_stride + head_off;
        #pragma unroll
        for (int n = 0; n < 16; ++n) {
            *reinterpret_cast<float2*>(out1 + n * 8 + 2 * t) =
                make_float2(o1_reg[n][2] * norm_scale, o1_reg[n][3] * norm_scale);
        }
    }
#else
    // Complete SIMT fallback for __CUDA_ARCH__ < 750 (low-arch PTX builds).
    // Each of the 4 warps processes 16 Q rows sequentially (covering all kTcBr = 64 rows).
    for (int r = 0; r < 16; ++r) {
        const int q_row = q_block_row + warp_id * 16 + r;
        if (q_row >= seq_len) break;

        const float* q_ptr = Q + static_cast<size_t>(q_row) * row_stride + head_off;
        float q1_0 = q_ptr[lane] * scale_log2;
        float q1_1 = q_ptr[lane + 32] * scale_log2;
        float q2_0 = q_ptr[64 + lane] * scale_log2;
        float q2_1 = q_ptr[96 + lane] * scale_log2;

        float o1_0 = 0.0f, o1_1 = 0.0f, o1_2 = 0.0f, o1_3 = 0.0f;
        float o2_0 = 0.0f, o2_1 = 0.0f, o2_2 = 0.0f, o2_3 = 0.0f;
        float m1 = -FLT_MAX, l1 = 0.0f;
        float m2 = -FLT_MAX, l2 = 0.0f;

        for (int t_idx = 0; t_idx <= q_row; ++t_idx) {
            const float* k_ptr = K + static_cast<size_t>(t_idx) * row_stride + head_off;
            const float* v_ptr = V + static_cast<size_t>(t_idx) * row_stride + head_off;

            float dot1 = fmaf(q1_0, k_ptr[lane], q1_1 * k_ptr[lane + 32]);
            float dot2 = fmaf(q2_0, k_ptr[64 + lane], q2_1 * k_ptr[96 + lane]);
            const float s1 = warp_reduce_sum(dot1);
            const float s2 = warp_reduce_sum(dot2);

            const float m1_new = fmaxf(m1, s1);
            const float a1 = exp2f(m1 - m1_new);
            const float p1 = exp2f(s1 - m1_new);
            l1 = l1 * a1 + p1;
            m1 = m1_new;

            const float m2_new = fmaxf(m2, s2);
            const float a2 = exp2f(m2 - m2_new);
            const float p2 = exp2f(s2 - m2_new);
            l2 = l2 * a2 + p2;
            m2 = m2_new;

            const float v0 = v_ptr[lane];
            const float v1 = v_ptr[lane + 32];
            const float v2 = v_ptr[lane + 64];
            const float v3 = v_ptr[lane + 96];

            o1_0 = fmaf(p1, v0, o1_0 * a1);
            o1_1 = fmaf(p1, v1, o1_1 * a1);
            o1_2 = fmaf(p1, v2, o1_2 * a1);
            o1_3 = fmaf(p1, v3, o1_3 * a1);

            o2_0 = fmaf(p2, v0, o2_0 * a2);
            o2_1 = fmaf(p2, v1, o2_1 * a2);
            o2_2 = fmaf(p2, v2, o2_2 * a2);
            o2_3 = fmaf(p2, v3, o2_3 * a2);
        }

        const float inv_l1 = 1.0f / l1;
        const float neg_lam_inv_l2 = -lam / l2;
        const float d0 = fmaf(neg_lam_inv_l2, o2_0, o1_0 * inv_l1);
        const float d1 = fmaf(neg_lam_inv_l2, o2_1, o1_1 * inv_l1);
        const float d2 = fmaf(neg_lam_inv_l2, o2_2, o1_2 * inv_l1);
        const float d3 = fmaf(neg_lam_inv_l2, o2_3, o1_3 * inv_l1);

        const float sq = warp_reduce_sum(fmaf(d0, d0, fmaf(d1, d1, fmaf(d2, d2, d3 * d3))));
        const float norm_scale = out_scale * rsqrtf(sq * (1.0f / 128.0f) + 1e-5f);

        float* out_ptr = output + static_cast<size_t>(q_row) * row_stride + head_off;
        out_ptr[lane] = d0 * norm_scale;
        out_ptr[lane + 32] = d1 * norm_scale;
        out_ptr[lane + 64] = d2 * norm_scale;
        out_ptr[lane + 96] = d3 * norm_scale;
    }
#endif
}

// General FP32 Differential Attention kernel for arbitrary 1 <= head_dim <= 128.
// Uses exp2f online softmax and reverse block scheduling.
__global__ void diff_attn_general_kernel(const float* __restrict__ Q,
                                         const float* __restrict__ K,
                                         const float* __restrict__ V,
                                         const float* __restrict__ lambdas,
                                         float* __restrict__ output,
                                         int seq_len,
                                         int num_heads,
                                         int head_dim,
                                         float scale_log2,
                                         float out_scale) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int q_block_idx = gridDim.x - 1 - blockIdx.x;
    const int q_row = q_block_idx * kGenWarps + warp_id;
    const int head = blockIdx.y;
    if (q_row >= seq_len) return;

    const int d2 = head_dim * 2;
    const size_t row_stride = static_cast<size_t>(num_heads) * d2;
    const size_t head_off = static_cast<size_t>(head) * d2;
    const float* q_ptr = Q + static_cast<size_t>(q_row) * row_stride + head_off;
    const float lam = lambdas[head];

    const int elems_d = (head_dim + kWarpSize - 1) / kWarpSize;
    const int elems_2d = (d2 + kWarpSize - 1) / kWarpSize;

    float q1[4], q2[4];
    for (int i = 0; i < elems_d; ++i) {
        const int j = lane + i * kWarpSize;
        q1[i] = (j < head_dim) ? q_ptr[j] * scale_log2 : 0.0f;
        q2[i] = (j < head_dim) ? q_ptr[head_dim + j] * scale_log2 : 0.0f;
    }

    float o1[8], o2[8];
    for (int i = 0; i < elems_2d; ++i) {
        o1[i] = 0.0f;
        o2[i] = 0.0f;
    }

    float m1 = -FLT_MAX, l1 = 0.0f;
    float m2 = -FLT_MAX, l2 = 0.0f;

    for (int t_idx = 0; t_idx <= q_row; ++t_idx) {
        const size_t kv_off = static_cast<size_t>(t_idx) * row_stride + head_off;
        const float* k_ptr = K + kv_off;
        const float* v_ptr = V + kv_off;

        float dot1 = 0.0f;
        float dot2 = 0.0f;
        for (int i = 0; i < elems_d; ++i) {
            const int j = lane + i * kWarpSize;
            if (j < head_dim) {
                dot1 = fmaf(q1[i], k_ptr[j], dot1);
                dot2 = fmaf(q2[i], k_ptr[head_dim + j], dot2);
            }
        }
        const float s1 = warp_reduce_sum(dot1);
        const float s2 = warp_reduce_sum(dot2);

        const float m1_new = fmaxf(m1, s1);
        const float a1 = exp2f(m1 - m1_new);
        const float p1 = exp2f(s1 - m1_new);
        l1 = l1 * a1 + p1;
        m1 = m1_new;

        const float m2_new = fmaxf(m2, s2);
        const float a2 = exp2f(m2 - m2_new);
        const float p2 = exp2f(s2 - m2_new);
        l2 = l2 * a2 + p2;
        m2 = m2_new;

        for (int i = 0; i < elems_2d; ++i) {
            const int j = lane + i * kWarpSize;
            if (j < d2) {
                const float vj = v_ptr[j];
                o1[i] = fmaf(p1, vj, o1[i] * a1);
                o2[i] = fmaf(p2, vj, o2[i] * a2);
            }
        }
    }

    const float inv_l1 = 1.0f / l1;
    const float neg_lam_inv_l2 = -lam / l2;
    float diff[8];
    float sq_sum = 0.0f;
    for (int i = 0; i < elems_2d; ++i) {
        const int j = lane + i * kWarpSize;
        if (j < d2) {
            const float val = fmaf(neg_lam_inv_l2, o2[i], o1[i] * inv_l1);
            diff[i] = val;
            sq_sum = fmaf(val, val, sq_sum);
        }
    }
    sq_sum = warp_reduce_sum(sq_sum);
    const float norm_scale = out_scale * rsqrtf(sq_sum / static_cast<float>(d2) + 1e-5f);

    float* out_ptr = output + static_cast<size_t>(q_row) * row_stride + head_off;
    for (int i = 0; i < elems_2d; ++i) {
        const int j = lane + i * kWarpSize;
        if (j < d2) {
            out_ptr[j] = diff[i] * norm_scale;
        }
    }
}

}  // namespace

extern "C" void solve(const float* Q, const float* K, const float* V, const float* lambdas,
                      float* output, int seq_len, int num_heads, int head_dim, float lambda_init) {
    if (seq_len <= 0 || num_heads <= 0 || head_dim <= 0) return;
    const float scale_log2 = kLog2E / sqrtf(static_cast<float>(head_dim));
    const float out_scale = 1.0f - lambda_init;

    if (head_dim == 64) {
        dim3 grid((seq_len + kTcBr - 1) / kTcBr, num_heads);
        diff_attn_tc_d64_kernel<<<grid, kTcThreads>>>(
            Q, K, V, lambdas, output, seq_len, num_heads, scale_log2, out_scale);
    } else {
        dim3 grid((seq_len + kGenWarps - 1) / kGenWarps, num_heads);
        diff_attn_general_kernel<<<grid, kGenThreads>>>(
            Q, K, V, lambdas, output, seq_len, num_heads, head_dim, scale_log2, out_scale);
    }
}
