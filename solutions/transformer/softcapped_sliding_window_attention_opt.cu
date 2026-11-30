#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <float.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr int kBr = 64;
constexpr int kHeadDim64 = 64;
constexpr int kThreads = 128;  // 4 warps, 16 Q rows per warp
constexpr float kLog2E = 1.4426950408889634f;

__device__ __forceinline__ float warp_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffffu, val, offset);
    }
    return val;
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
constexpr int kBc = 32;
// Shared memory layout for head_dim == 64 (28 KB total -> 2 blocks/SM on T4):
// sQ_hi, sQ_lo: [64][72] half  (stride 72 half = 36 u32 -> 0 bank conflicts)
// sK_hi, sK_lo: [32][72] half  (stride 72 half = 36 u32 -> 0 bank conflicts)
// sV_hi, sV_lo: [64][40] half  (transposed [D][Bc_stride], stride 40 half = 20 u32 -> 0 bank conflicts)
constexpr int kQStride = 72;
constexpr int kKStride = 72;
constexpr int kVStride = 40;

__device__ __forceinline__ float subwarp4_max(float val) {
    val = fmaxf(val, __shfl_xor_sync(0xffffffffu, val, 1));
    val = fmaxf(val, __shfl_xor_sync(0xffffffffu, val, 2));
    return val;
}

__device__ __forceinline__ float subwarp4_sum(float val) {
    val += __shfl_xor_sync(0xffffffffu, val, 1);
    val += __shfl_xor_sync(0xffffffffu, val, 2);
    return val;
}

__device__ __forceinline__ void mma_m16n8k8(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t b0) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(b0));
}

__device__ __forceinline__ uint32_t pack_half2(half a, half b) {
    half2 h = __halves2half2(a, b);
    return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ void split_f32_to_h2(
    float x0, float x1, uint32_t& hi_u32, uint32_t& lo_u32) {
    half h0 = __float2half_rn(x0);
    half h1 = __float2half_rn(x1);
    half l0 = __float2half_rn(x0 - __half2float(h0));
    half l1 = __float2half_rn(x1 - __half2float(h1));
    hi_u32 = pack_half2(h0, h1);
    lo_u32 = pack_half2(l0, l1);
}
#endif

__global__ void __launch_bounds__(kThreads, 2)
softcapped_swa_tc_d64_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    float* __restrict__ output,
    int num_q_heads,
    int num_kv_heads,
    int seq_len,
    int window_size,
    float softcap_log2e,
    float inv_sqrt_d_softcap) {
    const int head_idx = blockIdx.x;
    const int q_block_row = blockIdx.y * kBr;
    if (head_idx >= num_q_heads || q_block_row >= seq_len) return;

    const int group_size = num_q_heads / num_kv_heads;
    const int kv_head = head_idx / group_size;
    const int q_len = min(kBr, seq_len - q_block_row);

    const size_t q_head_base = static_cast<size_t>(head_idx) * seq_len * kHeadDim64;
    const size_t kv_head_base = static_cast<size_t>(kv_head) * seq_len * kHeadDim64;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    __shared__ half sQ_hi[kBr * kQStride];
    __shared__ half sQ_lo[kBr * kQStride];
    __shared__ union {
        struct {
            half k_hi[kBc * kKStride];
            half k_lo[kBc * kKStride];
        };
        struct {
            half v_hi[kHeadDim64 * kVStride];
            half v_lo[kHeadDim64 * kVStride];
        };
    } sKV;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;   // 0..7
    const int t4 = lane & 3;     // 0..3

    // Load Q tile [q_len, 64], pre-scaled by inv_sqrt_d_softcap, split to (Q_hi, Q_lo)
    // 64 * 16 float4s = 1024 float4s / 128 threads = 8 float4s per thread
    for (int idx = tid; idx < kBr * 16; idx += kThreads) {
        const int r = idx >> 4;
        const int c4 = (idx & 15) << 2;
        float4 qv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (r < q_len) {
            qv = *reinterpret_cast<const float4*>(
                &Q[q_head_base + static_cast<size_t>(q_block_row + r) * kHeadDim64 + c4]);
            qv.x *= inv_sqrt_d_softcap;
            qv.y *= inv_sqrt_d_softcap;
            qv.z *= inv_sqrt_d_softcap;
            qv.w *= inv_sqrt_d_softcap;
        }
        uint32_t hi0, lo0, hi1, lo1;
        split_f32_to_h2(qv.x, qv.y, hi0, lo0);
        split_f32_to_h2(qv.z, qv.w, hi1, lo1);
        *reinterpret_cast<uint32_t*>(&sQ_hi[r * kQStride + c4]) = hi0;
        *reinterpret_cast<uint32_t*>(&sQ_lo[r * kQStride + c4]) = lo0;
        *reinterpret_cast<uint32_t*>(&sQ_hi[r * kQStride + c4 + 2]) = hi1;
        *reinterpret_cast<uint32_t*>(&sQ_lo[r * kQStride + c4 + 2]) = lo1;
    }
    __syncthreads();

    // Output accumulator O: 16x64 per warp -> 8 tiles of m16n8 (32 float regs/thread)
    float o_reg[8][4];
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        o_reg[nt][0] = 0.0f;
        o_reg[nt][1] = 0.0f;
        o_reg[nt][2] = 0.0f;
        o_reg[nt][3] = 0.0f;
    }

    float m0 = -FLT_MAX;
    float m1 = -FLT_MAX;
    float l0 = 0.0f;
    float l1 = 0.0f;

    const int q_warp_row = q_block_row + warp_id * 16;
    const int q_row0 = q_warp_row + gid;
    const int q_row1 = q_warp_row + gid + 8;
    const int q_max_row = q_block_row + q_len - 1;

    // Sliding window bounds for this Q block
    const int k_min = (q_block_row - window_size + 1 > 0) ? (q_block_row - window_size + 1) : 0;
    const int k_max = q_max_row;

    for (int k_start = k_min; k_start <= k_max; k_start += kBc) {
        const int kv_len = min(kBc, seq_len - k_start);

        // Load K tile [kv_len, 64] -> sKV.k_hi, sKV.k_lo
        for (int idx = tid; idx < kBc * 16; idx += kThreads) {
            const int r = idx >> 4;
            const int c4 = (idx & 15) << 2;
            float4 kv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (r < kv_len) {
                kv = *reinterpret_cast<const float4*>(
                    &K[kv_head_base + static_cast<size_t>(k_start + r) * kHeadDim64 + c4]);
            }
            uint32_t hi0, lo0, hi1, lo1;
            split_f32_to_h2(kv.x, kv.y, hi0, lo0);
            split_f32_to_h2(kv.z, kv.w, hi1, lo1);
            *reinterpret_cast<uint32_t*>(&sKV.k_hi[r * kKStride + c4]) = hi0;
            *reinterpret_cast<uint32_t*>(&sKV.k_lo[r * kKStride + c4]) = lo0;
            *reinterpret_cast<uint32_t*>(&sKV.k_hi[r * kKStride + c4 + 2]) = hi1;
            *reinterpret_cast<uint32_t*>(&sKV.k_lo[r * kKStride + c4 + 2]) = lo1;
        }
        __syncthreads();

        // Compute S = Q @ K^T (16x32 per warp -> 4 tiles of m16n8) using 3-MMA FP16-split
        float s_reg[4][4];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            s_reg[nt][0] = 0.0f;
            s_reg[nt][1] = 0.0f;
            s_reg[nt][2] = 0.0f;
            s_reg[nt][3] = 0.0f;
        }

        const int q_r0_off = (warp_id * 16 + gid) * kQStride;
        const int q_r1_off = (warp_id * 16 + gid + 8) * kQStride;

        #pragma unroll
        for (int ks = 0; ks < kHeadDim64; ks += 8) {
            const int kc = ks + t4 * 2;
            const uint32_t a0_hi = *reinterpret_cast<const uint32_t*>(&sQ_hi[q_r0_off + kc]);
            const uint32_t a1_hi = *reinterpret_cast<const uint32_t*>(&sQ_hi[q_r1_off + kc]);
            const uint32_t a0_lo = *reinterpret_cast<const uint32_t*>(&sQ_lo[q_r0_off + kc]);
            const uint32_t a1_lo = *reinterpret_cast<const uint32_t*>(&sQ_lo[q_r1_off + kc]);

            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int k_row = nt * 8 + gid;
                const uint32_t b_hi = *reinterpret_cast<const uint32_t*>(&sKV.k_hi[k_row * kKStride + kc]);
                const uint32_t b_lo = *reinterpret_cast<const uint32_t*>(&sKV.k_lo[k_row * kKStride + kc]);
                mma_m16n8k8(s_reg[nt][0], s_reg[nt][1], s_reg[nt][2], s_reg[nt][3], a0_hi, a1_hi, b_hi);
                mma_m16n8k8(s_reg[nt][0], s_reg[nt][1], s_reg[nt][2], s_reg[nt][3], a0_hi, a1_hi, b_lo);
                mma_m16n8k8(s_reg[nt][0], s_reg[nt][1], s_reg[nt][2], s_reg[nt][3], a0_lo, a1_lo, b_hi);
            }
        }

        // Softcap + window mask + online softmax
        const bool is_interior = (kv_len == kBc) &&
                                 (k_start + kBc - 1 <= q_block_row) &&
                                 (k_start >= q_max_row - window_size + 1);

        float rmax0 = -FLT_MAX;
        float rmax1 = -FLT_MAX;

        if (is_interior) {
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                s_reg[nt][0] = softcap_log2e * tanhf(s_reg[nt][0]);
                s_reg[nt][1] = softcap_log2e * tanhf(s_reg[nt][1]);
                s_reg[nt][2] = softcap_log2e * tanhf(s_reg[nt][2]);
                s_reg[nt][3] = softcap_log2e * tanhf(s_reg[nt][3]);
                rmax0 = fmaxf(rmax0, fmaxf(s_reg[nt][0], s_reg[nt][1]));
                rmax1 = fmaxf(rmax1, fmaxf(s_reg[nt][2], s_reg[nt][3]));
            }
        } else {
            const int w0_lo = q_row0 - window_size + 1;
            const int w1_lo = q_row1 - window_size + 1;
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int k0 = k_start + nt * 8 + t4 * 2;
                const int k1 = k0 + 1;
                const bool k0_in = (nt * 8 + t4 * 2 < kv_len);
                const bool k1_in = (nt * 8 + t4 * 2 + 1 < kv_len);

                if (k0_in && k0 <= q_row0 && k0 >= w0_lo) {
                    s_reg[nt][0] = softcap_log2e * tanhf(s_reg[nt][0]);
                    rmax0 = fmaxf(rmax0, s_reg[nt][0]);
                } else {
                    s_reg[nt][0] = -FLT_MAX;
                }
                if (k1_in && k1 <= q_row0 && k1 >= w0_lo) {
                    s_reg[nt][1] = softcap_log2e * tanhf(s_reg[nt][1]);
                    rmax0 = fmaxf(rmax0, s_reg[nt][1]);
                } else {
                    s_reg[nt][1] = -FLT_MAX;
                }
                if (k0_in && k0 <= q_row1 && k0 >= w1_lo) {
                    s_reg[nt][2] = softcap_log2e * tanhf(s_reg[nt][2]);
                    rmax1 = fmaxf(rmax1, s_reg[nt][2]);
                } else {
                    s_reg[nt][2] = -FLT_MAX;
                }
                if (k1_in && k1 <= q_row1 && k1 >= w1_lo) {
                    s_reg[nt][3] = softcap_log2e * tanhf(s_reg[nt][3]);
                    rmax1 = fmaxf(rmax1, s_reg[nt][3]);
                } else {
                    s_reg[nt][3] = -FLT_MAX;
                }
            }
        }

        const float tmax0 = subwarp4_max(rmax0);
        const float tmax1 = subwarp4_max(rmax1);
        const float m0_new = fmaxf(m0, tmax0);
        const float m1_new = fmaxf(m1, tmax1);
        const float alpha0 = (m0 > -FLT_MAX * 0.5f) ? exp2f(m0 - m0_new) : 0.0f;
        const float alpha1 = (m1 > -FLT_MAX * 0.5f) ? exp2f(m1 - m1_new) : 0.0f;

        float psum0 = 0.0f;
        float psum1 = 0.0f;
        uint32_t p_hi[4][2];
        uint32_t p_lo[4][2];

        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const float p0 = (s_reg[nt][0] > -FLT_MAX * 0.5f) ? exp2f(s_reg[nt][0] - m0_new) : 0.0f;
            const float p1 = (s_reg[nt][1] > -FLT_MAX * 0.5f) ? exp2f(s_reg[nt][1] - m0_new) : 0.0f;
            const float p2 = (s_reg[nt][2] > -FLT_MAX * 0.5f) ? exp2f(s_reg[nt][2] - m1_new) : 0.0f;
            const float p3 = (s_reg[nt][3] > -FLT_MAX * 0.5f) ? exp2f(s_reg[nt][3] - m1_new) : 0.0f;
            psum0 += p0 + p1;
            psum1 += p2 + p3;
            split_f32_to_h2(p0, p1, p_hi[nt][0], p_lo[nt][0]);
            split_f32_to_h2(p2, p3, p_hi[nt][1], p_lo[nt][1]);
        }

        l0 = l0 * alpha0 + subwarp4_sum(psum0);
        l1 = l1 * alpha1 + subwarp4_sum(psum1);
        m0 = m0_new;
        m1 = m1_new;

        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            o_reg[nt][0] *= alpha0;
            o_reg[nt][1] *= alpha0;
            o_reg[nt][2] *= alpha1;
            o_reg[nt][3] *= alpha1;
        }

        __syncthreads();

        // Load V tile [kv_len, 64] transposed into sKV.v_hi[64][40], sKV.v_lo[64][40]
        for (int idx = tid; idx < kBc * 16; idx += kThreads) {
            const int r = idx >> 4;
            const int c4 = (idx & 15) << 2;
            float4 vv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (r < kv_len) {
                vv = *reinterpret_cast<const float4*>(
                    &V[kv_head_base + static_cast<size_t>(k_start + r) * kHeadDim64 + c4]);
            }
            const half h0 = __float2half_rn(vv.x);
            const half h1 = __float2half_rn(vv.y);
            const half h2 = __float2half_rn(vv.z);
            const half h3 = __float2half_rn(vv.w);
            sKV.v_hi[(c4 + 0) * kVStride + r] = h0;
            sKV.v_lo[(c4 + 0) * kVStride + r] = __float2half_rn(vv.x - __half2float(h0));
            sKV.v_hi[(c4 + 1) * kVStride + r] = h1;
            sKV.v_lo[(c4 + 1) * kVStride + r] = __float2half_rn(vv.y - __half2float(h1));
            sKV.v_hi[(c4 + 2) * kVStride + r] = h2;
            sKV.v_lo[(c4 + 2) * kVStride + r] = __float2half_rn(vv.z - __half2float(h2));
            sKV.v_hi[(c4 + 3) * kVStride + r] = h3;
            sKV.v_lo[(c4 + 3) * kVStride + r] = __float2half_rn(vv.w - __half2float(h3));
        }
        __syncthreads();

        // Compute O += P @ V (16x64 per warp -> 8 tiles of m16n8) using 3-MMA FP16-split
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int k_off = ks * 8 + t4 * 2;
            const uint32_t a0_hi = p_hi[ks][0];
            const uint32_t a1_hi = p_hi[ks][1];
            const uint32_t a0_lo = p_lo[ks][0];
            const uint32_t a1_lo = p_lo[ks][1];

            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const int d_row = nt * 8 + gid;
                const uint32_t b_hi = *reinterpret_cast<const uint32_t*>(&sKV.v_hi[d_row * kVStride + k_off]);
                const uint32_t b_lo = *reinterpret_cast<const uint32_t*>(&sKV.v_lo[d_row * kVStride + k_off]);
                mma_m16n8k8(o_reg[nt][0], o_reg[nt][1], o_reg[nt][2], o_reg[nt][3], a0_hi, a1_hi, b_hi);
                mma_m16n8k8(o_reg[nt][0], o_reg[nt][1], o_reg[nt][2], o_reg[nt][3], a0_hi, a1_hi, b_lo);
                mma_m16n8k8(o_reg[nt][0], o_reg[nt][1], o_reg[nt][2], o_reg[nt][3], a0_lo, a1_lo, b_hi);
            }
        }
        __syncthreads();
    }

    // Store normalized output
    const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;

    if (q_row0 < seq_len) {
        float* out0 = &output[q_head_base + static_cast<size_t>(q_row0) * kHeadDim64];
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int c = nt * 8 + t4 * 2;
            *reinterpret_cast<float2*>(&out0[c]) =
                make_float2(o_reg[nt][0] * inv_l0, o_reg[nt][1] * inv_l0);
        }
    }
    if (q_row1 < seq_len) {
        float* out1 = &output[q_head_base + static_cast<size_t>(q_row1) * kHeadDim64];
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int c = nt * 8 + t4 * 2;
            *reinterpret_cast<float2*>(&out1[c]) =
                make_float2(o_reg[nt][2] * inv_l1, o_reg[nt][3] * inv_l1);
        }
    }
#else
    // Complete SIMT fallback for __CUDA_ARCH__ < 750 (e.g. default low-arch PTX)
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int q_warp_row = q_block_row + warp_id * 16;

    for (int r = 0; r < 16; ++r) {
        const int q_row = q_warp_row + r;
        if (q_row >= seq_len) break;

        const size_t q_base = q_head_base + static_cast<size_t>(q_row) * kHeadDim64;
        const float q0 = Q[q_base + lane] * inv_sqrt_d_softcap;
        const float q1 = Q[q_base + lane + 32] * inv_sqrt_d_softcap;

        const int j_start = (q_row - window_size + 1 > 0) ? (q_row - window_size + 1) : 0;
        float m = -FLT_MAX;
        float l = 0.0f;
        float o0 = 0.0f;
        float o1 = 0.0f;

        for (int j = j_start; j <= q_row; ++j) {
            const size_t kv_base = kv_head_base + static_cast<size_t>(j) * kHeadDim64;
            float dot = fmaf(q0, K[kv_base + lane], q1 * K[kv_base + lane + 32]);
            dot = warp_sum(dot);
            float score = 0.0f;
            if (lane == 0) {
                score = softcap_log2e * tanhf(dot);
            }
            score = __shfl_sync(0xffffffffu, score, 0);

            const float m_new = fmaxf(m, score);
            const float alpha = (m > -FLT_MAX * 0.5f) ? exp2f(m - m_new) : 0.0f;
            const float p = exp2f(score - m_new);
            l = l * alpha + p;
            m = m_new;

            o0 = fmaf(p, V[kv_base + lane], o0 * alpha);
            o1 = fmaf(p, V[kv_base + lane + 32], o1 * alpha);
        }

        const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
        output[q_base + lane] = o0 * inv_l;
        output[q_base + lane + 32] = o1 * inv_l;
    }
#endif
}

// General fallback kernel for any head_dim in [1, 128]
__global__ void softcapped_swa_general_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    float* __restrict__ output,
    int num_q_heads,
    int num_kv_heads,
    int seq_len,
    int head_dim,
    int window_size,
    float softcap_log2e,
    float inv_sqrt_d_softcap) {
    const int head_idx = blockIdx.y;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int q_row = blockIdx.x * 4 + warp_id;
    if (q_row >= seq_len || head_idx >= num_q_heads) return;

    const int group_size = num_q_heads / num_kv_heads;
    const int kv_head = head_idx / group_size;

    const size_t q_base = (static_cast<size_t>(head_idx) * seq_len + q_row) * head_dim;
    const size_t kv_head_base = static_cast<size_t>(kv_head) * seq_len * head_dim;

    float q_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float o_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int d = lane + i * 32;
        if (d < head_dim) {
            q_reg[i] = Q[q_base + d] * inv_sqrt_d_softcap;
        }
    }

    const int j_start = (q_row - window_size + 1 > 0) ? (q_row - window_size + 1) : 0;
    float m = -FLT_MAX;
    float l = 0.0f;

    for (int j = j_start; j <= q_row; ++j) {
        const size_t kv_row_base = kv_head_base + static_cast<size_t>(j) * head_dim;
        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int d = lane + i * 32;
            if (d < head_dim) {
                dot = fmaf(q_reg[i], K[kv_row_base + d], dot);
            }
        }
        dot = warp_sum(dot);
        float score = 0.0f;
        if (lane == 0) {
            score = softcap_log2e * tanhf(dot);
        }
        score = __shfl_sync(0xffffffffu, score, 0);

        const float m_new = fmaxf(m, score);
        const float alpha = (m > -FLT_MAX * 0.5f) ? exp2f(m - m_new) : 0.0f;
        const float p = exp2f(score - m_new);
        l = l * alpha + p;
        m = m_new;

        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int d = lane + i * 32;
            if (d < head_dim) {
                o_reg[i] = fmaf(p, V[kv_row_base + d], o_reg[i] * alpha);
            }
        }
    }

    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int d = lane + i * 32;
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
    const float softcap_log2e = softcap * kLog2E;

    if (head_dim == kHeadDim64) {
        const dim3 grid(num_q_heads, (seq_len + kBr - 1) / kBr);
        softcapped_swa_tc_d64_kernel<<<grid, kThreads>>>(
            Q, K, V, output, num_q_heads, num_kv_heads, seq_len, window_size,
            softcap_log2e, inv_sqrt_d_softcap);
    } else {
        const dim3 grid((seq_len + 3) / 4, num_q_heads);
        softcapped_swa_general_kernel<<<grid, 128>>>(
            Q, K, V, output, num_q_heads, num_kv_heads, seq_len, head_dim, window_size,
            softcap_log2e, inv_sqrt_d_softcap);
    }
}
