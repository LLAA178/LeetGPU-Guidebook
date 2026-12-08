#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <float.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr int kWarpSize = 32;
constexpr float kLog2E = 1.44269504088896340736f;

__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
    for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffffu, val, offset);
    }
    return val;
}

#if __CUDA_ARCH__ >= 750
__device__ __forceinline__ float group4_reduce_max(float val) {
    val = fmaxf(val, __shfl_xor_sync(0xffffffffu, val, 1));
    val = fmaxf(val, __shfl_xor_sync(0xffffffffu, val, 2));
    return val;
}

__device__ __forceinline__ float group4_reduce_sum(float val) {
    val += __shfl_xor_sync(0xffffffffu, val, 1);
    val += __shfl_xor_sync(0xffffffffu, val, 2);
    return val;
}
#endif

// Generic warp-level fallback for arbitrary (M, d_model, h) and < sm_75 architectures.
constexpr int kMaxElemsPerLane = 16;  // Supports d_k <= 512

__global__ void gated_attention_generic_kernel(const float* __restrict__ Q,
                                               const float* __restrict__ K,
                                               const float* __restrict__ V,
                                               const float* __restrict__ X,
                                               const float* __restrict__ W_g,
                                               float* __restrict__ output,
                                               int M,
                                               int d_model,
                                               int d_k,
                                               float scale_log2e) {
    const int row = blockIdx.x;
    const int head = blockIdx.y;
    const int lane = threadIdx.x;
    if (row >= M) return;

    const int head_offset = head * d_k;
    const float* q_row = Q + static_cast<size_t>(row) * d_model + head_offset;

    float q_reg[kMaxElemsPerLane];
    float o_reg[kMaxElemsPerLane];
#pragma unroll
    for (int i = 0; i < kMaxElemsPerLane; ++i) {
        const int col = lane + i * kWarpSize;
        q_reg[i] = (col < d_k) ? q_row[col] * scale_log2e : 0.0f;
        o_reg[i] = 0.0f;
    }

    float m = -FLT_MAX;
    float l = 0.0f;

    for (int k_row = 0; k_row <= row; ++k_row) {
        const float* k_ptr = K + static_cast<size_t>(k_row) * d_model + head_offset;
        const float* v_ptr = V + static_cast<size_t>(k_row) * d_model + head_offset;

        float dot = 0.0f;
#pragma unroll
        for (int i = 0; i < kMaxElemsPerLane; ++i) {
            const int col = lane + i * kWarpSize;
            if (col < d_k) {
                dot = fmaf(q_reg[i], k_ptr[col], dot);
            }
        }
        const float score = warp_reduce_sum(dot);

        const float m_new = fmaxf(m, score);
        const float alpha = exp2f(m - m_new);
        const float p = exp2f(score - m_new);
        l = l * alpha + p;
        m = m_new;

#pragma unroll
        for (int i = 0; i < kMaxElemsPerLane; ++i) {
            const int col = lane + i * kWarpSize;
            if (col < d_k) {
                o_reg[i] = fmaf(o_reg[i], alpha, p * v_ptr[col]);
            }
        }
    }

    const float inv_l = 1.0f / l;
    const float* x_row = X + static_cast<size_t>(row) * d_model;
    float* out_row = output + static_cast<size_t>(row) * d_model + head_offset;

#pragma unroll
    for (int i = 0; i < kMaxElemsPerLane; ++i) {
        const int col = lane + i * kWarpSize;
        if (col < d_k) {
            float g = 0.0f;
            const int wg_col = head_offset + col;
            for (int t = 0; t < d_model; ++t) {
                g = fmaf(x_row[t], W_g[static_cast<size_t>(t) * d_model + wg_col], g);
            }
            const float gate = 1.0f / (1.0f + exp2f(-g * kLog2E));
            out_row[col] = (o_reg[i] * inv_l) * gate;
        }
    }
}

#if __CUDA_ARCH__ >= 750
__device__ __forceinline__ void mma_m16n8k8_f32_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t b0) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(b0));
}

__device__ __forceinline__ void split_f32_to_2f16(float x, __half& hi, __half& lo) {
    hi = __float2half_rn(x);
    lo = __float2half_rn(x - __half2float(hi));
}

__device__ __forceinline__ uint32_t pack_half2(__half a, __half b) {
    __half2 h2 = __halves2half2(a, b);
    return *reinterpret_cast<const uint32_t*>(&h2);
}

__device__ __forceinline__ void split_f32x4_to_u2(
    float4 v, uint2& hi, uint2& lo) {
    __half h0, l0, h1, l1, h2, l2, h3, l3;
    split_f32_to_2f16(v.x, h0, l0);
    split_f32_to_2f16(v.y, h1, l1);
    split_f32_to_2f16(v.z, h2, l2);
    split_f32_to_2f16(v.w, h3, l3);
    hi = make_uint2(pack_half2(h0, h1), pack_half2(h2, h3));
    lo = make_uint2(pack_half2(l0, l1), pack_half2(l2, l3));
}

__device__ __forceinline__ void ldmatrix_x2(
    uint32_t& r0, uint32_t& r1, const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(r0), "=r"(r1)
        : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x4_trans(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr));
}
#endif

// SM 7.5+ 3-MMA FP16-split Tensor Core FlashAttention + Fused 3-MMA Gate Projection:
// - Specialized for d_k == 64 (e.g., benchmark M=4096, d_model=512, h=8).
// - Br = 64 (4 warps, 16 Q rows per warp), Bc = 32 KV rows per tile.
// - Q_hi/Q_lo stay in registers; P stays in registers directly from S -> zero sQ/sP smem.
// - XOR-swizzled row-major sK/sV/sX/sW in 16 KB smem union -> 3 blocks/SM, 0 bank conflicts,
//   vectorized STS.64 stores and ldmatrix.sync.aligned.m8n8.{x2,x4,x4.trans} loads.
// - Complete SIMT fallback under #else so low-arch PTX builds remain 100% functional.
constexpr int kBr = 64;
#if __CUDA_ARCH__ >= 750
constexpr int kBc = 32;
#endif
constexpr int kDk = 64;
constexpr int kWarps = 4;
constexpr int kThreads = kWarps * kWarpSize;  // 128

__global__ void __launch_bounds__(kThreads, 3)
gated_attention_dk64_tc_kernel(const float* __restrict__ Q,
                               const float* __restrict__ K,
                               const float* __restrict__ V,
                               const float* __restrict__ X,
                               const float* __restrict__ W_g,
                               float* __restrict__ output,
                               int M,
                               int d_model,
                               float scale_log2e) {
    const int q_block_idx = gridDim.x - 1 - blockIdx.x;
    const int head = blockIdx.y;
    const int q_block_row = q_block_idx * kBr;
    const int q_len = min(kBr, M - q_block_row);
    if (q_len <= 0) return;

    const int head_offset = head * kDk;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

#if __CUDA_ARCH__ >= 750
    const int group = lane >> 2;      // 0..7
    const int t = lane & 3;           // 0..3
    const int warp_row0 = warp_id * 16 + group;
    const int warp_row1 = warp_row0 + 8;
    const int g_row0 = q_block_row + warp_row0;
    const int g_row1 = q_block_row + warp_row1;
    const bool valid_r0 = (warp_row0 < q_len);
    const bool valid_r1 = (warp_row1 < q_len);

    // 16 KB shared memory union (3 blocks/SM = 48 KB/SM on T4):
    // - KV phase: XOR-swizzled row-major sK_hi/sK_lo/sV_hi/sV_lo [32][64] (4 x 4 KB = 16 KB)
    // - Gate phase: XOR-swizzled row-major sX_hi/sX_lo [64][32] + sW_hi/sW_lo [32][64] (16 KB)
    __shared__ union {
        struct {
            __half k_hi[32][64];
            __half k_lo[32][64];
            __half v_hi[32][64];
            __half v_lo[32][64];
        } kv;
        struct {
            __half x_hi[64][32];
            __half x_lo[64][32];
            __half w_hi[32][64];
            __half w_lo[32][64];
        } gate;
    } smem;

    // Load Q_hi and Q_lo for this warp's 16 rows directly into registers (k = 0..63, 8 slices of 8).
    uint32_t q_hi_a0[8], q_hi_a1[8];
    uint32_t q_lo_a0[8], q_lo_a1[8];
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        const int col0 = ks * 8 + 2 * t;
        const int col1 = col0 + 1;
        float v00 = valid_r0 ? Q[static_cast<size_t>(g_row0) * d_model + head_offset + col0] * scale_log2e : 0.0f;
        float v01 = valid_r0 ? Q[static_cast<size_t>(g_row0) * d_model + head_offset + col1] * scale_log2e : 0.0f;
        float v10 = valid_r1 ? Q[static_cast<size_t>(g_row1) * d_model + head_offset + col0] * scale_log2e : 0.0f;
        float v11 = valid_r1 ? Q[static_cast<size_t>(g_row1) * d_model + head_offset + col1] * scale_log2e : 0.0f;
        __half h00, l00, h01, l01, h10, l10, h11, l11;
        split_f32_to_2f16(v00, h00, l00);
        split_f32_to_2f16(v01, h01, l01);
        split_f32_to_2f16(v10, h10, l10);
        split_f32_to_2f16(v11, h11, l11);
        q_hi_a0[ks] = pack_half2(h00, h01);
        q_lo_a0[ks] = pack_half2(l00, l01);
        q_hi_a1[ks] = pack_half2(h10, h11);
        q_lo_a1[ks] = pack_half2(l10, l11);
    }

    // Output accumulator O: 16 x 64 -> 8 n-tiles of 16 x 8 -> 4 floats per n-tile.
    float o0[8], o1[8], o2[8], o3[8];
#pragma unroll
    for (int n = 0; n < 8; ++n) {
        o0[n] = 0.0f;
        o1[n] = 0.0f;
        o2[n] = 0.0f;
        o3[n] = 0.0f;
    }
    float m0 = -FLT_MAX, m1 = -FLT_MAX;
    float l0 = 0.0f, l1 = 0.0f;

    const int q_max_row = q_block_row + q_len - 1;
    const int lane_r8 = lane & 7;
    const int lane_t4 = lane >> 3;  // 0..3

    for (int k_start = 0; k_start <= q_max_row; k_start += kBc) {
        const int kv_len = min(kBc, M - k_start);

        // Load K and V tiles row-major with XOR swizzle (STS.64, 0 bank conflicts).
        for (int idx = tid; idx < kBc * 16; idx += kThreads) {
            const int r = idx >> 4;
            const int c4 = (idx & 15) << 2;
            const int c8 = c4 >> 3;
            const int col_swiz = ((c8 ^ (r & 7)) << 3) | (c4 & 4);
            const bool in_kv = (r < kv_len);
            const size_t row_off = static_cast<size_t>(k_start + r) * d_model + head_offset + c4;
            float4 kv = in_kv ? *reinterpret_cast<const float4*>(&K[row_off])
                              : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 vv = in_kv ? *reinterpret_cast<const float4*>(&V[row_off])
                              : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            uint2 khi, klo, vhi, vlo;
            split_f32x4_to_u2(kv, khi, klo);
            split_f32x4_to_u2(vv, vhi, vlo);
            *reinterpret_cast<uint2*>(&smem.kv.k_hi[r][col_swiz]) = khi;
            *reinterpret_cast<uint2*>(&smem.kv.k_lo[r][col_swiz]) = klo;
            *reinterpret_cast<uint2*>(&smem.kv.v_hi[r][col_swiz]) = vhi;
            *reinterpret_cast<uint2*>(&smem.kv.v_lo[r][col_swiz]) = vlo;
        }
        __syncthreads();

        // Compute S = Q @ K^T (16 x 32 per warp -> 4 n-tiles of 16 x 8) via ldmatrix.x4 + 3-MMA.
        float s0[4], s1[4], s2[4], s3[4];
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            s0[n] = 0.0f;
            s1[n] = 0.0f;
            s2[n] = 0.0f;
            s3[n] = 0.0f;
        }

#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const int k_col_swiz = (ks ^ lane_r8) << 3;
            uint32_t b_hi[4], b_lo[4];
            ldmatrix_x4(b_hi[0], b_hi[1], b_hi[2], b_hi[3], &smem.kv.k_hi[lane][k_col_swiz]);
            ldmatrix_x4(b_lo[0], b_lo[1], b_lo[2], b_lo[3], &smem.kv.k_lo[lane][k_col_swiz]);
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                mma_m16n8k8_f32_f16(s0[n], s1[n], s2[n], s3[n], q_hi_a0[ks], q_hi_a1[ks], b_hi[n]);
                mma_m16n8k8_f32_f16(s0[n], s1[n], s2[n], s3[n], q_hi_a0[ks], q_hi_a1[ks], b_lo[n]);
                mma_m16n8k8_f32_f16(s0[n], s1[n], s2[n], s3[n], q_lo_a0[ks], q_lo_a1[ks], b_hi[n]);
            }
        }

        // Apply causal mask on boundary tiles.
        const bool is_full_tile = (k_start + kBc - 1 <= q_block_row) && (q_len == kBr);
        if (!is_full_tile) {
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                const int c0 = k_start + n * 8 + 2 * t;
                const int c1 = c0 + 1;
                if (!valid_r0 || c0 >= M || c0 > g_row0) s0[n] = -FLT_MAX;
                if (!valid_r0 || c1 >= M || c1 > g_row0) s1[n] = -FLT_MAX;
                if (!valid_r1 || c0 >= M || c0 > g_row1) s2[n] = -FLT_MAX;
                if (!valid_r1 || c1 >= M || c1 > g_row1) s3[n] = -FLT_MAX;
            }
        }

        // Online softmax in registers (4-thread group reduction).
        float rmax0 = -FLT_MAX, rmax1 = -FLT_MAX;
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            rmax0 = fmaxf(rmax0, fmaxf(s0[n], s1[n]));
            rmax1 = fmaxf(rmax1, fmaxf(s2[n], s3[n]));
        }
        rmax0 = group4_reduce_max(rmax0);
        rmax1 = group4_reduce_max(rmax1);

        const float m0_new = fmaxf(m0, rmax0);
        const float m1_new = fmaxf(m1, rmax1);
        const float alpha0 = (m0_new > -FLT_MAX) ? exp2f(m0 - m0_new) : 1.0f;
        const float alpha1 = (m1_new > -FLT_MAX) ? exp2f(m1 - m1_new) : 1.0f;

        uint32_t p_hi_a0[4], p_hi_a1[4];
        uint32_t p_lo_a0[4], p_lo_a1[4];
        float rsum0 = 0.0f, rsum1 = 0.0f;

#pragma unroll
        for (int n = 0; n < 4; ++n) {
            const float p0 = (s0[n] > -FLT_MAX * 0.5f) ? exp2f(s0[n] - m0_new) : 0.0f;
            const float p1 = (s1[n] > -FLT_MAX * 0.5f) ? exp2f(s1[n] - m0_new) : 0.0f;
            const float p2 = (s2[n] > -FLT_MAX * 0.5f) ? exp2f(s2[n] - m1_new) : 0.0f;
            const float p3 = (s3[n] > -FLT_MAX * 0.5f) ? exp2f(s3[n] - m1_new) : 0.0f;
            rsum0 += p0 + p1;
            rsum1 += p2 + p3;
            __half h0, lo0, h1, lo1, h2, lo2, h3, lo3;
            split_f32_to_2f16(p0, h0, lo0);
            split_f32_to_2f16(p1, h1, lo1);
            split_f32_to_2f16(p2, h2, lo2);
            split_f32_to_2f16(p3, h3, lo3);
            p_hi_a0[n] = pack_half2(h0, h1);
            p_lo_a0[n] = pack_half2(lo0, lo1);
            p_hi_a1[n] = pack_half2(h2, h3);
            p_lo_a1[n] = pack_half2(lo2, lo3);
        }

        l0 = l0 * alpha0 + group4_reduce_sum(rsum0);
        l1 = l1 * alpha1 + group4_reduce_sum(rsum1);
        m0 = m0_new;
        m1 = m1_new;

#pragma unroll
        for (int n = 0; n < 8; ++n) {
            o0[n] *= alpha0;
            o1[n] *= alpha0;
            o2[n] *= alpha1;
            o3[n] *= alpha1;
        }

        // Accumulate O += P @ V via ldmatrix.x4.trans + 3-MMA (P in registers, V row-major in smem).
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int v_row = ks * 8 + lane_r8;
#pragma unroll
            for (int half_n = 0; half_n < 2; ++half_n) {
                const int c8 = half_n * 4 + lane_t4;
                const int v_col_swiz = (c8 ^ lane_r8) << 3;
                uint32_t b_hi[4], b_lo[4];
                ldmatrix_x4_trans(b_hi[0], b_hi[1], b_hi[2], b_hi[3], &smem.kv.v_hi[v_row][v_col_swiz]);
                ldmatrix_x4_trans(b_lo[0], b_lo[1], b_lo[2], b_lo[3], &smem.kv.v_lo[v_row][v_col_swiz]);
#pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    const int n = half_n * 4 + ni;
                    mma_m16n8k8_f32_f16(o0[n], o1[n], o2[n], o3[n], p_hi_a0[ks], p_hi_a1[ks], b_hi[ni]);
                    mma_m16n8k8_f32_f16(o0[n], o1[n], o2[n], o3[n], p_hi_a0[ks], p_hi_a1[ks], b_lo[ni]);
                    mma_m16n8k8_f32_f16(o0[n], o1[n], o2[n], o3[n], p_lo_a0[ks], p_lo_a1[ks], b_hi[ni]);
                }
            }
        }
        __syncthreads();
    }

    // Fused Gate Projection Epilogue: G_tile = X[q_block_row : +64, :] @ W_g[:, head_offset : +64]
    // Computed with XOR-swizzled ldmatrix.{x2, x4.trans} + 3-MMA in K-tiles of 32.
    float g0[8], g1[8], g2[8], g3[8];
#pragma unroll
    for (int n = 0; n < 8; ++n) {
        g0[n] = 0.0f;
        g1[n] = 0.0f;
        g2[n] = 0.0f;
        g3[n] = 0.0f;
    }

    const int x_ld_row = warp_id * 16 + (lane & 15);
    const int x_ld_swiz_mask = (x_ld_row >> 1) & 3;

    for (int k_tile = 0; k_tile < d_model; k_tile += 32) {
        // Load X[64 x 32] row-major with XOR swizzle (STS.64, 0 bank conflicts).
        for (int idx = tid; idx < 64 * 8; idx += kThreads) {
            const int r = idx >> 3;
            const int c4 = (idx & 7) << 2;
            const int c8 = c4 >> 3;
            const int col_swiz = ((c8 ^ ((r >> 1) & 3)) << 3) | (c4 & 4);
            const int g_r = q_block_row + r;
            float4 xv = (r < q_len && k_tile + c4 < d_model)
                            ? *reinterpret_cast<const float4*>(
                                  &X[static_cast<size_t>(g_r) * d_model + k_tile + c4])
                            : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            uint2 xhi, xlo;
            split_f32x4_to_u2(xv, xhi, xlo);
            *reinterpret_cast<uint2*>(&smem.gate.x_hi[r][col_swiz]) = xhi;
            *reinterpret_cast<uint2*>(&smem.gate.x_lo[r][col_swiz]) = xlo;
        }
        // Load W_g[32 x 64] row-major with XOR swizzle (STS.64, 0 bank conflicts).
        for (int idx = tid; idx < 32 * 16; idx += kThreads) {
            const int r = idx >> 4;
            const int c4 = (idx & 15) << 2;
            const int c8 = c4 >> 3;
            const int col_swiz = ((c8 ^ (r & 7)) << 3) | (c4 & 4);
            float4 wv = (k_tile + r < d_model)
                            ? *reinterpret_cast<const float4*>(
                                  &W_g[static_cast<size_t>(k_tile + r) * d_model + head_offset + c4])
                            : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            uint2 whi, wlo;
            split_f32x4_to_u2(wv, whi, wlo);
            *reinterpret_cast<uint2*>(&smem.gate.w_hi[r][col_swiz]) = whi;
            *reinterpret_cast<uint2*>(&smem.gate.w_lo[r][col_swiz]) = wlo;
        }
        __syncthreads();

#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int x_col_swiz = (ks ^ x_ld_swiz_mask) << 3;
            uint32_t a_hi0, a_hi1, a_lo0, a_lo1;
            ldmatrix_x2(a_hi0, a_hi1, &smem.gate.x_hi[x_ld_row][x_col_swiz]);
            ldmatrix_x2(a_lo0, a_lo1, &smem.gate.x_lo[x_ld_row][x_col_swiz]);

            const int w_row = ks * 8 + lane_r8;
#pragma unroll
            for (int half_n = 0; half_n < 2; ++half_n) {
                const int c8 = half_n * 4 + lane_t4;
                const int w_col_swiz = (c8 ^ lane_r8) << 3;
                uint32_t b_hi[4], b_lo[4];
                ldmatrix_x4_trans(b_hi[0], b_hi[1], b_hi[2], b_hi[3], &smem.gate.w_hi[w_row][w_col_swiz]);
                ldmatrix_x4_trans(b_lo[0], b_lo[1], b_lo[2], b_lo[3], &smem.gate.w_lo[w_row][w_col_swiz]);
#pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    const int n = half_n * 4 + ni;
                    mma_m16n8k8_f32_f16(g0[n], g1[n], g2[n], g3[n], a_hi0, a_hi1, b_hi[ni]);
                    mma_m16n8k8_f32_f16(g0[n], g1[n], g2[n], g3[n], a_hi0, a_hi1, b_lo[ni]);
                    mma_m16n8k8_f32_f16(g0[n], g1[n], g2[n], g3[n], a_lo0, a_lo1, b_hi[ni]);
                }
            }
        }
        __syncthreads();
    }

    // Apply sigmoid gate and write output (float2 coalesced writes).
    const float inv_l0 = 1.0f / l0;
    const float inv_l1 = 1.0f / l1;
    if (valid_r0) {
        float* out0 = output + static_cast<size_t>(g_row0) * d_model + head_offset;
#pragma unroll
        for (int n = 0; n < 8; ++n) {
            const int col = n * 8 + 2 * t;
            const float y0 = (o0[n] * inv_l0) / (1.0f + exp2f(-g0[n] * kLog2E));
            const float y1 = (o1[n] * inv_l0) / (1.0f + exp2f(-g1[n] * kLog2E));
            *reinterpret_cast<float2*>(&out0[col]) = make_float2(y0, y1);
        }
    }
    if (valid_r1) {
        float* out1 = output + static_cast<size_t>(g_row1) * d_model + head_offset;
#pragma unroll
        for (int n = 0; n < 8; ++n) {
            const int col = n * 8 + 2 * t;
            const float y2 = (o2[n] * inv_l1) / (1.0f + exp2f(-g2[n] * kLog2E));
            const float y3 = (o3[n] * inv_l1) / (1.0f + exp2f(-g3[n] * kLog2E));
            *reinterpret_cast<float2*>(&out1[col]) = make_float2(y2, y3);
        }
    }
#else
    // Complete SIMT fallback for < sm_75 PTX builds: each warp processes 16 rows sequentially.
    for (int local_r = warp_id * 16; local_r < (warp_id + 1) * 16; ++local_r) {
        if (local_r >= q_len) break;
        const int row = q_block_row + local_r;
        const float* q_row = Q + static_cast<size_t>(row) * d_model + head_offset;

        const float q0 = q_row[lane] * scale_log2e;
        const float q1 = q_row[lane + 32] * scale_log2e;
        float o0 = 0.0f;
        float o1 = 0.0f;
        float m = -FLT_MAX;
        float l = 0.0f;

        for (int k_row = 0; k_row <= row; ++k_row) {
            const float* k_ptr = K + static_cast<size_t>(k_row) * d_model + head_offset;
            const float* v_ptr = V + static_cast<size_t>(k_row) * d_model + head_offset;
            const float score = warp_reduce_sum(fmaf(q0, k_ptr[lane], q1 * k_ptr[lane + 32]));
            const float m_new = fmaxf(m, score);
            const float alpha = exp2f(m - m_new);
            const float p = exp2f(score - m_new);
            l = l * alpha + p;
            m = m_new;
            o0 = fmaf(o0, alpha, p * v_ptr[lane]);
            o1 = fmaf(o1, alpha, p * v_ptr[lane + 32]);
        }

        const float inv_l = 1.0f / l;
        const float* x_row = X + static_cast<size_t>(row) * d_model;
        float* out_row = output + static_cast<size_t>(row) * d_model + head_offset;

        float g0 = 0.0f;
        float g1 = 0.0f;
        const int wg_col0 = head_offset + lane;
        const int wg_col1 = head_offset + lane + 32;
        for (int t_idx = 0; t_idx < d_model; ++t_idx) {
            const float xv = x_row[t_idx];
            g0 = fmaf(xv, W_g[static_cast<size_t>(t_idx) * d_model + wg_col0], g0);
            g1 = fmaf(xv, W_g[static_cast<size_t>(t_idx) * d_model + wg_col1], g1);
        }
        out_row[lane] = (o0 * inv_l) / (1.0f + exp2f(-g0 * kLog2E));
        out_row[lane + 32] = (o1 * inv_l) / (1.0f + exp2f(-g1 * kLog2E));
    }
#endif
}

}  // namespace

extern "C" void solve(const float* Q,
                      const float* K,
                      const float* V,
                      const float* X,
                      const float* W_g,
                      float* output,
                      int M,
                      int d_model,
                      int h) {
    if (M <= 0 || d_model <= 0 || h <= 0) return;
    const int d_k = d_model / h;
    const float scale_log2e = rsqrtf(static_cast<float>(d_k)) * kLog2E;

    const bool aligned16 =
        ((reinterpret_cast<uintptr_t>(Q) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(K) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(V) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(X) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(W_g) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(output) & 15u) == 0u);

    if (d_k == kDk && (d_model % 32 == 0) && aligned16) {
        dim3 grid((M + kBr - 1) / kBr, h);
        gated_attention_dk64_tc_kernel<<<grid, kThreads>>>(
            Q, K, V, X, W_g, output, M, d_model, scale_log2e);
        return;
    }

    dim3 grid(M, h);
    gated_attention_generic_kernel<<<grid, kWarpSize>>>(
        Q, K, V, X, W_g, output, M, d_model, d_k, scale_log2e);
}
