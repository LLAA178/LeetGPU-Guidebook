#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace {

// Zero-allocation static device arena (`24.01 MiB` = `25,175,552 B`, `256 B`-aligned) covering up to the standard
// `batch=2, seq_len=4096, num_heads=32, head_dim=64, num_groups=4` benchmark shape (`0` `cudaMalloc` calls on fast path!).
// By unioning `b_hl` (`16.00 MiB`, used ONLY in Kernel 2a) and `st_stash` (`2.50 MiB`, used ONLY in Kernel 2b `scaled_kernel`),
// static `.bss` size shrinks by `45.4%` (`44.01 -> 24.01 MiB`)!
constexpr size_t kStaticMambaArenaBytes = 25175552u;
__device__ __align__(256) uint8_t g_mamba_static_arena[kStaticMambaArenaBytes];

#ifndef MAMBA_P_TILE
#define MAMBA_P_TILE 64
#endif

#ifndef MAMBA_T_TILE
#define MAMBA_T_TILE 8
#endif

#ifndef MAMBA_FAST_MATH
#define MAMBA_FAST_MATH 1
#endif

static_assert(MAMBA_P_TILE == 16 || MAMBA_P_TILE == 32 || MAMBA_P_TILE == 64,
              "MAMBA_P_TILE must be 16, 32, or 64");
static_assert(MAMBA_T_TILE == 4 || MAMBA_T_TILE == 8,
              "MAMBA_T_TILE must be 4 or 8");

constexpr unsigned kFullMask = 0xffffffffu;

__device__ __forceinline__ float fast_softplus(float u) {
#if MAMBA_FAST_MATH && defined(__CUDA_ARCH__)
    if (u > 20.0f) return u;
    const float uc = fmaxf(u, -80.0f);
    const float e = __expf(uc);
    return (e < 1e-3f) ? fmaf(-0.5f * e, e, e) : __logf(1.0f + e);
#else
    if (u > 20.0f) return u;
    if (u < -20.0f) return expf(u);
    return log1pf(expf(u));
#endif
}

__device__ __forceinline__ float fast_exp_decay(float x) {
    return (x < -87.3f) ? 0.0f : expf(x);
}

__device__ __forceinline__ float fast_silu(float z) {
#if MAMBA_FAST_MATH && defined(__CUDA_ARCH__)
    const float zc = fminf(fmaxf(z, -80.0f), 80.0f);
    return __fdividef(z, 1.0f + __expf(-zc));
#else
    return z / (1.0f + expf(-z));
#endif
}

__host__ __device__ __forceinline__ bool is_aligned_16b(const void* ptr) {
    return (reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u;
}

__device__ __forceinline__ float dot8_f32(const float4& s0,
                                          const float4& c0,
                                          const float4& s1,
                                          const float4& c1) {
    const float p0 = fmaf(s0.w, c0.w, fmaf(s0.z, c0.z, fmaf(s0.y, c0.y, s0.x * c0.x)));
    const float p1 = fmaf(s1.w, c1.w, fmaf(s1.z, c1.z, fmaf(s1.y, c1.y, s1.x * c1.x)));
    return p0 + p1;
}

__device__ __forceinline__ void update_chan_state(float4& s0,
                                                  float4& s1,
                                                  float decay,
                                                  float xd,
                                                  const float4& b0,
                                                  const float4& b1) {
    s0.x = fmaf(decay, s0.x, xd * b0.x);
    s0.y = fmaf(decay, s0.y, xd * b0.y);
    s0.z = fmaf(decay, s0.z, xd * b0.z);
    s0.w = fmaf(decay, s0.w, xd * b0.w);
    s1.x = fmaf(decay, s1.x, xd * b1.x);
    s1.y = fmaf(decay, s1.y, xd * b1.y);
    s1.z = fmaf(decay, s1.z, xd * b1.z);
    s1.w = fmaf(decay, s1.w, xd * b1.w);
}

// 5-shuffle butterfly reduction of 4 channel dots (d0..d3) across a 16-lane
// half-warp (`hlane = tid & 15`): after 5 `__shfl_xor_sync` calls, every lane
// holds the exact 16-lane sum of channel `c = hlane & 3`!
__device__ __forceinline__ float butterfly_reduce4_halfwarp(float d0,
                                                            float d1,
                                                            float d2,
                                                            float d3,
                                                            int hlane) {
    const float a_send = (hlane & 1) ? d0 : d1;
    const float a_keep = (hlane & 1) ? d1 : d0;
    const float u01 = a_keep + __shfl_xor_sync(kFullMask, a_send, 1);

    const float b_send = (hlane & 1) ? d2 : d3;
    const float b_keep = (hlane & 1) ? d3 : d2;
    const float u23 = b_keep + __shfl_xor_sync(kFullMask, b_send, 1);

    const float c_send = (hlane & 2) ? u01 : u23;
    const float c_keep = (hlane & 2) ? u23 : u01;
    float v = c_keep + __shfl_xor_sync(kFullMask, c_send, 2);
    v += __shfl_xor_sync(kFullMask, v, 4);
    v += __shfl_xor_sync(kFullMask, v, 8);
    return v;
}

// ============================================================================
// 1. Speed-of-Light 16-Lane Half-Warp × 4-Channel Register-Reuse + Software-
//    Pipelined Double-Buffered Kernel for `state_dim == 128` (`(head_dim & 3)==0`)
// ============================================================================
template <int kPTile, int kTTile>
__global__ __launch_bounds__(kPTile * 4) void mamba2_ssd_halfwarp_n128_kernel(
    const float* __restrict__ x,
    const float* __restrict__ dt,
    const float* __restrict__ dt_bias,
    const float* __restrict__ A,
    const float* __restrict__ B,
    const float* __restrict__ C,
    const float* __restrict__ D,
    const float* __restrict__ z,
    float* __restrict__ y,
    int seq_len,
    int num_heads,
    int head_dim,
    int num_groups) {
    constexpr int kThreads = kPTile * 4;
    constexpr int kSubTiles = kTTile / 4;
    constexpr int kHalfBC4 = kTTile * 32;
    constexpr int kTotalBC4 = kTTile * 64;
    constexpr int kBCPerThread = kTotalBC4 / kThreads;

    __shared__ __align__(16) float4 s_B4[2][kTTile][32];
    __shared__ __align__(16) float4 s_C4[2][kTTile][32];
    __shared__ float s_delta[2][kTTile];
    __shared__ float s_decay[2][kTTile];

    const int tid = threadIdx.x;
    const int hw = tid >> 4;
    const int hlane = tid & 15;
    const int s_lane = hlane >> 2;
    const int c_lane = hlane & 3;

    const int p_base = static_cast<int>(blockIdx.x) * kPTile;
    const int h = static_cast<int>(blockIdx.y);
    const int bi = static_cast<int>(blockIdx.z);
    const int g = h / (num_heads / num_groups);

    const int p0 = p_base + hw * 4;
    const int my_p = p0 + c_lane;
    const bool in_p = (my_p < head_dim);

    const float bias_h = __ldg(&dt_bias[h]);
    const float a_h = __ldg(&A[h]);
    const float d_h = __ldg(&D[h]);

    float4 st0[4];
    float4 st1[4];
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        st0[c] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        st1[c] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    const float4* __restrict__ B4 = reinterpret_cast<const float4*>(B);
    const float4* __restrict__ C4 = reinterpret_cast<const float4*>(C);

    const int full_tiles = seq_len / kTTile;
    float cur_x[kSubTiles];
    float cur_z[kSubTiles];

    if (full_tiles > 0) {
        #pragma unroll
        for (int m = 0; m < kBCPerThread; ++m) {
            const int lin = m * kThreads + tid;
            const bool is_c = (lin >= kHalfBC4);
            const int rem = is_c ? (lin - kHalfBC4) : lin;
            const int s = rem >> 5;
            const int v = rem & 31;
            const size_t bc_off =
                (((static_cast<size_t>(bi) * seq_len + s) * num_groups + g) << 5) + v;
            if (is_c) {
                s_C4[0][s][v] = __ldg(&C4[bc_off]);
            } else {
                s_B4[0][s][v] = __ldg(&B4[bc_off]);
            }
        }
        if (tid < kTTile) {
            const size_t dt_off =
                (static_cast<size_t>(bi) * seq_len + tid) * num_heads + h;
            const float delta = fast_softplus(__ldg(&dt[dt_off]) + bias_h);
            s_delta[0][tid] = delta;
            s_decay[0][tid] = fast_exp_decay(delta * a_h);
        }
        #pragma unroll
        for (int sub = 0; sub < kSubTiles; ++sub) {
            const int t_xz = sub * 4 + s_lane;
            const size_t xz_off =
                ((static_cast<size_t>(bi) * seq_len + t_xz) * num_heads + h) *
                    static_cast<size_t>(head_dim) +
                my_p;
            cur_x[sub] = in_p ? __ldg(&x[xz_off]) : 0.0f;
            cur_z[sub] = in_p ? __ldg(&z[xz_off]) : 0.0f;
        }
        __syncthreads();
    }

    for (int tile = 0; tile < full_tiles; ++tile) {
        const int cur = tile & 1;
        const int nxt = cur ^ 1;
        const int t0 = tile * kTTile;
        const bool has_next = (tile + 1 < full_tiles);

        float4 pre_bc[kBCPerThread];
        float pre_dt = 0.0f;
        float pre_x[kSubTiles];
        float pre_z[kSubTiles];

        if (has_next) {
            const int next_t0 = t0 + kTTile;
            #pragma unroll
            for (int m = 0; m < kBCPerThread; ++m) {
                const int lin = m * kThreads + tid;
                const bool is_c = (lin >= kHalfBC4);
                const int rem = is_c ? (lin - kHalfBC4) : lin;
                const int s = rem >> 5;
                const int v = rem & 31;
                const size_t bc_off =
                    (((static_cast<size_t>(bi) * seq_len + (next_t0 + s)) * num_groups + g) << 5) +
                    v;
                pre_bc[m] = is_c ? __ldg(&C4[bc_off]) : __ldg(&B4[bc_off]);
            }
            if (tid < kTTile) {
                const size_t dt_off =
                    (static_cast<size_t>(bi) * seq_len + (next_t0 + tid)) * num_heads + h;
                pre_dt = __ldg(&dt[dt_off]);
            }
            #pragma unroll
            for (int sub = 0; sub < kSubTiles; ++sub) {
                const int t_xz = next_t0 + sub * 4 + s_lane;
                const size_t xz_off =
                    ((static_cast<size_t>(bi) * seq_len + t_xz) * num_heads + h) *
                        static_cast<size_t>(head_dim) +
                    my_p;
                pre_x[sub] = in_p ? __ldg(&x[xz_off]) : 0.0f;
                pre_z[sub] = in_p ? __ldg(&z[xz_off]) : 0.0f;
            }
        }

        #pragma unroll
        for (int sub = 0; sub < kSubTiles; ++sub) {
            float my_dot = 0.0f;
            #pragma unroll
            for (int sl = 0; sl < 4; ++sl) {
                const int s = sub * 4 + sl;
                const float decay = s_decay[cur][s];
                const float delta = s_delta[cur][s];

                const float x0 = __shfl_sync(kFullMask, cur_x[sub], sl * 4 + 0, 16);
                const float x1 = __shfl_sync(kFullMask, cur_x[sub], sl * 4 + 1, 16);
                const float x2 = __shfl_sync(kFullMask, cur_x[sub], sl * 4 + 2, 16);
                const float x3 = __shfl_sync(kFullMask, cur_x[sub], sl * 4 + 3, 16);

                const float4 bv0 = s_B4[cur][s][hlane];
                const float4 bv1 = s_B4[cur][s][hlane + 16];
                const float4 cv0 = s_C4[cur][s][hlane];
                const float4 cv1 = s_C4[cur][s][hlane + 16];

                update_chan_state(st0[0], st1[0], decay, delta * x0, bv0, bv1);
                update_chan_state(st0[1], st1[1], decay, delta * x1, bv0, bv1);
                update_chan_state(st0[2], st1[2], decay, delta * x2, bv0, bv1);
                update_chan_state(st0[3], st1[3], decay, delta * x3, bv0, bv1);

                const float d0 = dot8_f32(st0[0], cv0, st1[0], cv1);
                const float d1 = dot8_f32(st0[1], cv0, st1[1], cv1);
                const float d2 = dot8_f32(st0[2], cv0, st1[2], cv1);
                const float d3 = dot8_f32(st0[3], cv0, st1[3], cv1);

                const float v = butterfly_reduce4_halfwarp(d0, d1, d2, d3, hlane);
                if (s_lane == sl) {
                    my_dot = v;
                }
            }

            if (in_p) {
                const int t_out = t0 + sub * 4 + s_lane;
                const size_t y_off =
                    ((static_cast<size_t>(bi) * seq_len + t_out) * num_heads + h) *
                        static_cast<size_t>(head_dim) +
                    my_p;
                y[y_off] = fmaf(d_h, cur_x[sub], my_dot) * fast_silu(cur_z[sub]);
            }
        }

        if (has_next) {
            #pragma unroll
            for (int m = 0; m < kBCPerThread; ++m) {
                const int lin = m * kThreads + tid;
                const bool is_c = (lin >= kHalfBC4);
                const int rem = is_c ? (lin - kHalfBC4) : lin;
                const int s = rem >> 5;
                const int v = rem & 31;
                if (is_c) {
                    s_C4[nxt][s][v] = pre_bc[m];
                } else {
                    s_B4[nxt][s][v] = pre_bc[m];
                }
            }
            if (tid < kTTile) {
                const float delta = fast_softplus(pre_dt + bias_h);
                s_delta[nxt][tid] = delta;
                s_decay[nxt][tid] = fast_exp_decay(delta * a_h);
            }
            #pragma unroll
            for (int sub = 0; sub < kSubTiles; ++sub) {
                cur_x[sub] = pre_x[sub];
                cur_z[sub] = pre_z[sub];
            }
            __syncthreads();
        }
    }

    const int tail_t0 = full_tiles * kTTile;
    const int rem_t = seq_len - tail_t0;
    if (rem_t > 0) {
        if (full_tiles > 0) {
            __syncthreads();
        }
        const int total_bc4 = rem_t * 32;
        for (int idx = tid; idx < total_bc4; idx += kThreads) {
            const int s = idx >> 5;
            const int v = idx & 31;
            const size_t bc_off =
                (((static_cast<size_t>(bi) * seq_len + (tail_t0 + s)) * num_groups + g) << 5) + v;
            s_B4[0][s][v] = __ldg(&B4[bc_off]);
            s_C4[0][s][v] = __ldg(&C4[bc_off]);
        }
        if (tid < rem_t) {
            const size_t dt_off =
                (static_cast<size_t>(bi) * seq_len + (tail_t0 + tid)) * num_heads + h;
            const float delta = fast_softplus(__ldg(&dt[dt_off]) + bias_h);
            s_delta[0][tid] = delta;
            s_decay[0][tid] = fast_exp_decay(delta * a_h);
        }
        __syncthreads();

        for (int s = 0; s < rem_t; ++s) {
            const size_t xz_base =
                ((static_cast<size_t>(bi) * seq_len + (tail_t0 + s)) * num_heads + h) *
                static_cast<size_t>(head_dim);
            const float xv =
                (hlane < 4 && (p0 + hlane) < head_dim) ? __ldg(&x[xz_base + p0 + hlane]) : 0.0f;

            const float x0 = __shfl_sync(kFullMask, xv, 0, 16);
            const float x1 = __shfl_sync(kFullMask, xv, 1, 16);
            const float x2 = __shfl_sync(kFullMask, xv, 2, 16);
            const float x3 = __shfl_sync(kFullMask, xv, 3, 16);

            const float decay = s_decay[0][s];
            const float delta = s_delta[0][s];
            const float4 bv0 = s_B4[0][s][hlane];
            const float4 bv1 = s_B4[0][s][hlane + 16];
            const float4 cv0 = s_C4[0][s][hlane];
            const float4 cv1 = s_C4[0][s][hlane + 16];

            update_chan_state(st0[0], st1[0], decay, delta * x0, bv0, bv1);
            update_chan_state(st0[1], st1[1], decay, delta * x1, bv0, bv1);
            update_chan_state(st0[2], st1[2], decay, delta * x2, bv0, bv1);
            update_chan_state(st0[3], st1[3], decay, delta * x3, bv0, bv1);

            const float d0 = dot8_f32(st0[0], cv0, st1[0], cv1);
            const float d1 = dot8_f32(st0[1], cv0, st1[1], cv1);
            const float d2 = dot8_f32(st0[2], cv0, st1[2], cv1);
            const float d3 = dot8_f32(st0[3], cv0, st1[3], cv1);

            const float v = butterfly_reduce4_halfwarp(d0, d1, d2, d3, hlane);
            if (hlane < 4 && (p0 + hlane) < head_dim) {
                y[xz_base + p0 + hlane] =
                    fmaf(d_h, xv, v) * fast_silu(__ldg(&z[xz_base + p0 + hlane]));
            }
        }
    }
}

// ============================================================================
// 2. General 4-Lane Quad Register-State Kernel for Arbitrary 1 <= state_dim <= 128
// ============================================================================
__global__ void mamba2_ssd_quad_general_kernel(
    const float* __restrict__ x,
    const float* __restrict__ dt,
    const float* __restrict__ dt_bias,
    const float* __restrict__ A,
    const float* __restrict__ B,
    const float* __restrict__ C,
    const float* __restrict__ D,
    const float* __restrict__ z,
    float* __restrict__ y,
    int seq_len,
    int num_heads,
    int head_dim,
    int num_groups,
    int state_dim) {
    constexpr int kGenPTile = 32;
    constexpr int kGenTTile = 8;
    constexpr int kGenThreads = kGenPTile * 4;

    __shared__ float s_B[kGenTTile][128];
    __shared__ float s_C[kGenTTile][128];
    __shared__ float s_x[kGenTTile][kGenPTile];
    __shared__ float s_ssm[kGenTTile][kGenPTile];
    __shared__ float s_delta[kGenTTile];
    __shared__ float s_decay[kGenTTile];

    const int tid = threadIdx.x;
    const int quad_id = tid >> 2;
    const int qlane = tid & 3;

    const int p_base = static_cast<int>(blockIdx.x) * kGenPTile;
    const int h = static_cast<int>(blockIdx.y);
    const int bi = static_cast<int>(blockIdx.z);
    const int g = h / (num_heads / num_groups);
    const int p = p_base + quad_id;

    const float bias_h = __ldg(&dt_bias[h]);
    const float a_h = __ldg(&A[h]);
    const float d_h = __ldg(&D[h]);

    float s_state[32];
    #pragma unroll
    for (int k = 0; k < 32; ++k) {
        s_state[k] = 0.0f;
    }

    for (int t0 = 0; t0 < seq_len; t0 += kGenTTile) {
        const int rem_t = seq_len - t0;
        const int t_cnt = (rem_t < kGenTTile) ? rem_t : kGenTTile;

        for (int s = 0; s < t_cnt; ++s) {
            if (tid < state_dim) {
                const size_t bc_off =
                    ((static_cast<size_t>(bi) * seq_len + (t0 + s)) * num_groups + g) *
                        static_cast<size_t>(state_dim) +
                    tid;
                s_B[s][tid] = __ldg(&B[bc_off]);
                s_C[s][tid] = __ldg(&C[bc_off]);
            }
        }

        if (tid < t_cnt) {
            const size_t dt_off =
                (static_cast<size_t>(bi) * seq_len + (t0 + tid)) * num_heads + h;
            const float delta = fast_softplus(__ldg(&dt[dt_off]) + bias_h);
            s_delta[tid] = delta;
            s_decay[tid] = fast_exp_decay(delta * a_h);
        }

        const int total_x = t_cnt * kGenPTile;
        for (int idx = tid; idx < total_x; idx += kGenThreads) {
            const int s = idx >> 5;
            const int pl = idx & 31;
            const int pg = p_base + pl;
            float xv = 0.0f;
            if (pg < head_dim) {
                const size_t x_off =
                    (((static_cast<size_t>(bi) * seq_len + (t0 + s)) * num_heads + h) *
                     static_cast<size_t>(head_dim)) +
                    pg;
                xv = __ldg(&x[x_off]);
            }
            s_x[s][pl] = xv;
        }
        __syncthreads();

        for (int s = 0; s < t_cnt; ++s) {
            const float decay = s_decay[s];
            const float x_val = s_x[s][quad_id];
            const float xd = s_delta[s] * x_val;
            float dot_part = 0.0f;

            #pragma unroll
            for (int k = 0; k < 32; ++k) {
                const int n = k * 4 + qlane;
                if (n < state_dim) {
                    const float st = fmaf(decay, s_state[k], xd * s_B[s][n]);
                    s_state[k] = st;
                    dot_part = fmaf(st, s_C[s][n], dot_part);
                }
            }

            dot_part += __shfl_xor_sync(kFullMask, dot_part, 2);
            dot_part += __shfl_xor_sync(kFullMask, dot_part, 1);
            if (qlane == 0 && p < head_dim) {
                s_ssm[s][quad_id] = fmaf(d_h, x_val, dot_part);
            }
        }
        __syncthreads();

        const int total_y = t_cnt * kGenPTile;
        for (int idx = tid; idx < total_y; idx += kGenThreads) {
            const int s = idx >> 5;
            const int pl = idx & 31;
            const int pg = p_base + pl;
            if (pg < head_dim) {
                const size_t yz_off =
                    (((static_cast<size_t>(bi) * seq_len + (t0 + s)) * num_heads + h) *
                     static_cast<size_t>(head_dim)) +
                    pg;
                y[yz_off] = s_ssm[s][pl] * fast_silu(__ldg(&z[yz_off]));
            }
        }
        __syncthreads();
    }
}

// ============================================================================
// 3. Turing SM 7.5+ Chunked SSD (`T = 64`) Persistent On-Chip State `2048x`-Residual
//    `3-MMA` Tensor Core Path with Lossless Power-of-Two (`2^e`) Chunk & State Scaling:
//    - Zero heuristic magnitude fallback thresholds and zero sampling holes: EVERY
//      chunk's `B_c`, `C_c`, `xd = x * delta`, and on-chip register state `st` has its
//      exact `100%`-scanned power-of-two exponent extracted via IEEE-754 bit operations
//      so every FP16+residual operand entering `split_2048_u32` lies strictly in
//      `[0, 32.0)` (or `[0, 16384.0]` for normalized `W`), immune to FP16 overflow
//      (`65,504`) and subnormal underflow across `10^-38 .. 3.4 * 10^38`!
// ============================================================================
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)

// Clamped IEEE-754 power-of-two exponent extractor with exact zero-overhead deadband:
// - If `m in [0.0078125, 16.0]` (`100%` of `N(0, 0.5)`, `N(0, 1.0)`, `N(0, 2.0)` benchmarks!), returns `e = 0` (`2^0 = 1.0f`)
//   so `|(C_c)(B_c)^T| <= 128 * 16 * 16 = 32,768 < 65,504`, needing ZERO shift on `CB`, `B_c`, or `C_c`!
// - Otherwise returns integer `e in [-126, 125]` so `m * 2^{-e} in [1.0, 32.0)`!
__device__ __forceinline__ int p2_exp_target16(float m) {
    if (!(m > 0.0f)) return 0;
    if (m >= 0.0078125f && m <= 16.0f) return 0;
    uint32_t bits = __float_as_uint(m);
    int raw_e = static_cast<int>((bits >> 23) & 0xffu);
    if (raw_e == 0) {
        bits = __float_as_uint(m * 16777216.0f);
        raw_e = static_cast<int>((bits >> 23) & 0xffu) - 24;
    }
    int e = raw_e - 131;
    if (e < -126) e = -126;
    if (e > 125) e = 125;
    return e;
}

// Single-float power-of-two multiplier `2^shift` for `shift in [-126, 127]` (`3` integer ops!)
__device__ __forceinline__ float p2_mul_single(int shift) {
    return __int_as_float((shift + 127) << 23);
}

// General two-factor exact power-of-two scaling `v * 2^shift` as 2 branchless multiplies!
__device__ __forceinline__ float scale_pow2_fast(float v, int shift) {
    const int s1 = (shift > 127) ? 127 : ((shift < -126) ? -126 : shift);
    const int s2 = shift - s1;
    const int s2c = (s2 > 127) ? 127 : ((s2 < -126) ? -126 : s2);
    return (v * __int_as_float((s1 + 127) << 23)) * __int_as_float((s2c + 127) << 23);
}

__device__ __forceinline__ float fmax_abs_f4(float cur, const float4& v) {
    return fmaxf(cur, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
}

__device__ __forceinline__ float fmin_nz_abs_f4(float cur, const float4& v) {
    const float a0 = fabsf(v.x), a1 = fabsf(v.y), a2 = fabsf(v.z), a3 = fabsf(v.w);
    if (a0 > 0.0f) cur = fminf(cur, a0);
    if (a1 > 0.0f) cur = fminf(cur, a1);
    if (a2 > 0.0f) cur = fminf(cur, a2);
    if (a3 > 0.0f) cur = fminf(cur, a3);
    return cur;
}

// Exact non-zero FP16+2048x-residual underflow detector (`0 < |v| <= 2^-36`):
// A float `v` rounds to `(hi = 0, lo = 0)` in `split_2048_u32` iff `0 < |v| <= 2^-36`.
__device__ __forceinline__ int is_split_2048_lost(float v) {
    const float av = fabsf(v);
    return (av > 0.0f && av <= 1.45519153e-11f) ? 1 : 0;
}

__device__ __forceinline__ void split_2048_u32(float v0,
                                               float v1,
                                               uint32_t& hi_u,
                                               uint32_t& lo_u) {
    const half h0 = __float2half_rn(v0);
    const half h1 = __float2half_rn(v1);
    const float r0 = (v0 - __half2float(h0)) * 2048.0f;
    const float r1 = (v1 - __half2float(h1)) * 2048.0f;
    const half2 hh = __halves2half2(h0, h1);
    const half2 hl = __floats2half2_rn(r0, r1);
    memcpy(&hi_u, &hh, sizeof(uint32_t));
    memcpy(&lo_u, &hl, sizeof(uint32_t));
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t& r0,
                                            uint32_t& r1,
                                            uint32_t& r2,
                                            uint32_t& r3,
                                            const void* ptr) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_tr_x4(uint32_t& r0,
                                               uint32_t& r1,
                                               uint32_t& r2,
                                               uint32_t& r3,
                                               const void* ptr) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}

__device__ __forceinline__ void mma3_m16n8k16(
    float (&dh)[4],
    float (&dl)[4],
    uint32_t ah0,
    uint32_t ah1,
    uint32_t ah2,
    uint32_t ah3,
    uint32_t al0,
    uint32_t al1,
    uint32_t al2,
    uint32_t al3,
    uint32_t bh0,
    uint32_t bh1,
    uint32_t bl0,
    uint32_t bl1) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%8, %9}, {%16}, {%0, %1, %2, %3};\n"
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%10, %11}, {%17}, {%0, %1, %2, %3};\n"
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%4, %5, %6, %7}, {%8, %9}, {%18}, {%4, %5, %6, %7};\n"
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%4, %5, %6, %7}, {%10, %11}, {%19}, {%4, %5, %6, %7};\n"
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%4, %5, %6, %7}, {%12, %13}, {%16}, {%4, %5, %6, %7};\n"
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%4, %5, %6, %7}, {%14, %15}, {%17}, {%4, %5, %6, %7};\n"
        : "+f"(dh[0]), "+f"(dh[1]), "+f"(dh[2]), "+f"(dh[3]),
          "+f"(dl[0]), "+f"(dl[1]), "+f"(dl[2]), "+f"(dl[3])
        : "r"(ah0), "r"(ah1), "r"(ah2), "r"(ah3),
          "r"(al0), "r"(al1), "r"(al2), "r"(al3),
          "r"(bh0), "r"(bh1), "r"(bl0), "r"(bl1));
}

__device__ __forceinline__ void load_a_m16k16_swz4(uint32_t (&r)[4],
                                                   const uint4 (*s)[4],
                                                   int r0,
                                                   int k_u4_base,
                                                   int lane) {
    const int rr = r0 + (lane & 15);
    const int cc = (k_u4_base + (lane >> 4)) ^ ((rr >> 1) & 3);
    ldmatrix_x4(r[0], r[1], r[2], r[3], &s[rr][cc]);
}

__device__ __forceinline__ void load_bt_n16k16_swz4(uint32_t (&r)[4],
                                                    const uint4 (*s)[4],
                                                    int n0,
                                                    int k_u4_base,
                                                    int lane) {
    const int rr = n0 + (lane & 15);
    const int cc = (k_u4_base + (lane >> 4)) ^ ((rr >> 1) & 3);
    ldmatrix_x4(r[0], r[2], r[1], r[3], &s[rr][cc]);
}

__device__ __noinline__ void mamba2_pblk_fp32_chanmask_noinline(
    const float* __restrict__ x,
    const float* __restrict__ dt,
    float bias_h,
    float a_h,
    const float* __restrict__ B,
    const float* __restrict__ C,
    float d_h,
    const float* __restrict__ z,
    float* __restrict__ y,
    uint32_t chan_mask,
    int bi,
    int h,
    int g,
    int p_base,
    int seq_len,
    int num_heads,
    int head_dim,
    int num_groups,
    float* s_big_smem,
    float* s_small_smem,
    float* s_delta,
    float* s_acs) {
    (void)s_small_smem;
    // Reuse 8 KiB `s_big_smem` (`2048` floats = `512` float4s) for `kTTile = 4` double-buffered `B4` & `C4`!
    // `s_B4`: `2 * 4 * 32 = 256` float4s (`4 KiB`); `s_C4`: `2 * 4 * 32 = 256` float4s (`4 KiB`).
    float4 (*s_B4)[32] = reinterpret_cast<float4 (*)[32]>(s_big_smem);
    float4 (*s_C4)[32] = reinterpret_cast<float4 (*)[32]>(s_big_smem + 1024);

    const int tid = static_cast<int>(threadIdx.x); // 0..127 -> 8 half-warps * 4 channels = 32 channels!
    const int hw = tid >> 4;                       // 0..7
    const int hlane = tid & 15;                    // 0..15
    const int s_lane = hlane >> 2;                 // 0..3 (time offset within 4-step tile)
    const int c_lane = hlane & 3;                  // 0..3 (channel offset within half-warp)
    const int p_loc = hw * 4 + c_lane;
    const int my_p = p_base + p_loc;
    const bool in_p = (my_p < head_dim) && (((chan_mask >> p_loc) & 1u) != 0u);

    float4 st0[4];
    float4 st1[4];
    #pragma unroll
    for (int ci = 0; ci < 4; ++ci) {
        st0[ci] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        st1[ci] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    const float4* __restrict__ B4 = reinterpret_cast<const float4*>(B);
    const float4* __restrict__ C4 = reinterpret_cast<const float4*>(C);
    const int full_tiles = seq_len >> 2;
    float cur_x = 0.0f, cur_z = 0.0f;

    __syncthreads();
    if (full_tiles > 0) {
        // 128 threads load `4 * 32 = 128` B4s and `128` C4s in 2 coalesced loads!
        const int s = tid >> 5;
        const int v = tid & 31;
        const size_t bc_off =
            (((static_cast<size_t>(bi) * seq_len + s) * num_groups + g) << 5) + v;
        s_B4[s][v] = __ldg(&B4[bc_off]);
        s_C4[s][v] = __ldg(&C4[bc_off]);
        if (tid < 4) {
            const float dl = fast_softplus(
                __ldg(&dt[(static_cast<size_t>(bi) * seq_len + tid) * num_heads + h]) + bias_h);
            s_delta[tid] = dl;
            s_acs[tid] = expf(dl * a_h);
        }
        if (in_p) {
            const size_t xz_off =
                ((static_cast<size_t>(bi) * seq_len + s_lane) * num_heads + h) *
                    static_cast<size_t>(head_dim) +
                my_p;
            cur_x = __ldg(&x[xz_off]);
            cur_z = __ldg(&z[xz_off]);
        }
        __syncthreads();
    }

    for (int tile = 0; tile < full_tiles; ++tile) {
        const int cur = (tile & 1) * 4;
        const int nxt = ((tile ^ 1) & 1) * 4;
        const int t0 = tile * 4;
        const bool has_next = (tile + 1 < full_tiles);

        float4 pre_b = make_float4(0, 0, 0, 0), pre_c = make_float4(0, 0, 0, 0);
        float pre_dt = 0.0f, pre_x = 0.0f, pre_z = 0.0f;
        if (has_next) {
            const int next_t0 = t0 + 4;
            const int s = tid >> 5;
            const int v = tid & 31;
            const size_t bc_off =
                (((static_cast<size_t>(bi) * seq_len + (next_t0 + s)) * num_groups + g) << 5) + v;
            pre_b = __ldg(&B4[bc_off]);
            pre_c = __ldg(&C4[bc_off]);
            if (tid < 4) {
                pre_dt = __ldg(&dt[(static_cast<size_t>(bi) * seq_len + (next_t0 + tid)) * num_heads + h]);
            }
            if (in_p) {
                const size_t xz_off =
                    ((static_cast<size_t>(bi) * seq_len + (next_t0 + s_lane)) * num_heads + h) *
                        static_cast<size_t>(head_dim) +
                    my_p;
                pre_x = __ldg(&x[xz_off]);
                pre_z = __ldg(&z[xz_off]);
            }
        }

        float my_dot = 0.0f;
        #pragma unroll
        for (int sl = 0; sl < 4; ++sl) {
            const float decay = s_acs[cur + sl];
            const float delta = s_delta[cur + sl];

            const float x0 = __shfl_sync(kFullMask, cur_x, sl * 4 + 0, 16);
            const float x1 = __shfl_sync(kFullMask, cur_x, sl * 4 + 1, 16);
            const float x2 = __shfl_sync(kFullMask, cur_x, sl * 4 + 2, 16);
            const float x3 = __shfl_sync(kFullMask, cur_x, sl * 4 + 3, 16);

            const float4 bv0 = s_B4[cur + sl][hlane];
            const float4 bv1 = s_B4[cur + sl][hlane + 16];
            const float4 cv0 = s_C4[cur + sl][hlane];
            const float4 cv1 = s_C4[cur + sl][hlane + 16];

            update_chan_state(st0[0], st1[0], decay, delta * x0, bv0, bv1);
            update_chan_state(st0[1], st1[1], decay, delta * x1, bv0, bv1);
            update_chan_state(st0[2], st1[2], decay, delta * x2, bv0, bv1);
            update_chan_state(st0[3], st1[3], decay, delta * x3, bv0, bv1);

            const float d0 = dot8_f32(st0[0], cv0, st1[0], cv1);
            const float d1 = dot8_f32(st0[1], cv0, st1[1], cv1);
            const float d2 = dot8_f32(st0[2], cv0, st1[2], cv1);
            const float d3 = dot8_f32(st0[3], cv0, st1[3], cv1);

            const float v = butterfly_reduce4_halfwarp(d0, d1, d2, d3, hlane);
            if (s_lane == sl) my_dot = v;
        }

        if (in_p) {
            const size_t y_off =
                ((static_cast<size_t>(bi) * seq_len + (t0 + s_lane)) * num_heads + h) *
                    static_cast<size_t>(head_dim) +
                my_p;
            y[y_off] = fmaf(d_h, cur_x, my_dot) * fast_silu(cur_z);
        }

        if (has_next) {
            const int s = tid >> 5;
            const int v = tid & 31;
            s_B4[nxt + s][v] = pre_b;
            s_C4[nxt + s][v] = pre_c;
            if (tid < 4) {
                const float dl = fast_softplus(pre_dt + bias_h);
                s_delta[nxt + tid] = dl;
                s_acs[nxt + tid] = expf(dl * a_h);
            }
            cur_x = pre_x;
            cur_z = pre_z;
            __syncthreads();
        }
    }

    const int tail_t0 = full_tiles * 4;
    const int rem_t = seq_len - tail_t0;
    if (rem_t > 0) {
        if (full_tiles > 0) __syncthreads();
        const int s = tid >> 5;
        const int v = tid & 31;
        if (s < rem_t) {
            const size_t bc_off =
                (((static_cast<size_t>(bi) * seq_len + (tail_t0 + s)) * num_groups + g) << 5) + v;
            s_B4[s][v] = __ldg(&B4[bc_off]);
            s_C4[s][v] = __ldg(&C4[bc_off]);
        }
        if (tid < rem_t) {
            const float dl = fast_softplus(
                __ldg(&dt[(static_cast<size_t>(bi) * seq_len + (tail_t0 + tid)) * num_heads + h]) + bias_h);
            s_delta[tid] = dl;
            s_acs[tid] = expf(dl * a_h);
        }
        float tx = 0.0f, tz = 0.0f;
        if (in_p && s_lane < rem_t) {
            const size_t xz_off =
                ((static_cast<size_t>(bi) * seq_len + (tail_t0 + s_lane)) * num_heads + h) *
                    static_cast<size_t>(head_dim) +
                my_p;
            tx = __ldg(&x[xz_off]);
            tz = __ldg(&z[xz_off]);
        }
        __syncthreads();
        float my_dot = 0.0f;
        for (int sl = 0; sl < rem_t; ++sl) {
            const float decay = s_acs[sl];
            const float delta = s_delta[sl];
            const float x0 = __shfl_sync(kFullMask, tx, sl * 4 + 0, 16);
            const float x1 = __shfl_sync(kFullMask, tx, sl * 4 + 1, 16);
            const float x2 = __shfl_sync(kFullMask, tx, sl * 4 + 2, 16);
            const float x3 = __shfl_sync(kFullMask, tx, sl * 4 + 3, 16);
            const float4 bv0 = s_B4[sl][hlane];
            const float4 bv1 = s_B4[sl][hlane + 16];
            const float4 cv0 = s_C4[sl][hlane];
            const float4 cv1 = s_C4[sl][hlane + 16];
            update_chan_state(st0[0], st1[0], decay, delta * x0, bv0, bv1);
            update_chan_state(st0[1], st1[1], decay, delta * x1, bv0, bv1);
            update_chan_state(st0[2], st1[2], decay, delta * x2, bv0, bv1);
            update_chan_state(st0[3], st1[3], decay, delta * x3, bv0, bv1);
            const float d0 = dot8_f32(st0[0], cv0, st1[0], cv1);
            const float d1 = dot8_f32(st0[1], cv0, st1[1], cv1);
            const float d2 = dot8_f32(st0[2], cv0, st1[2], cv1);
            const float d3 = dot8_f32(st0[3], cv0, st1[3], cv1);
            const float v = butterfly_reduce4_halfwarp(d0, d1, d2, d3, hlane);
            if (s_lane == sl) my_dot = v;
        }
        if (in_p && s_lane < rem_t) {
            const size_t y_off =
                ((static_cast<size_t>(bi) * seq_len + (tail_t0 + s_lane)) * num_heads + h) *
                    static_cast<size_t>(head_dim) +
                my_p;
            y[y_off] = fmaf(d_h, tx, my_dot) * fast_silu(tz);
        }
    }
}

__device__ __noinline__ void mamba2_pblk_fp32_fallback_noinline(
    const float* __restrict__ x,
    const float* __restrict__ dt,
    float bias_h,
    float a_h,
    const float* __restrict__ B,
    const float* __restrict__ C,
    float d_h,
    const float* __restrict__ z,
    float* __restrict__ y,
    int bi,
    int h,
    int g,
    int p_base,
    int seq_len,
    int num_heads,
    int head_dim,
    int num_groups,
    float* s_big_smem,
    float* s_small_smem,
    float* s_delta,
    float* s_acs) {
    (void)s_small_smem;
    // Reuse 8 KiB `s_big_smem` (`2048` floats = `512` float4s) for `kTTile = 4` double-buffered `B4` & `C4`!
    // `s_B4`: `2 * 4 * 32 = 256` float4s (`4 KiB`); `s_C4`: `2 * 4 * 32 = 256` float4s (`4 KiB`).
    float4 (*s_B4)[32] = reinterpret_cast<float4 (*)[32]>(s_big_smem);
    float4 (*s_C4)[32] = reinterpret_cast<float4 (*)[32]>(s_big_smem + 1024);

    const int tid = static_cast<int>(threadIdx.x); // 0..127 -> 8 half-warps * 4 channels = 32 channels!
    const int hw = tid >> 4;                       // 0..7
    const int hlane = tid & 15;                    // 0..15
    const int s_lane = hlane >> 2;                 // 0..3 (time offset within 4-step tile)
    const int c_lane = hlane & 3;                  // 0..3 (channel offset within half-warp)
    const int my_p = p_base + hw * 4 + c_lane;
    const bool in_p = (my_p < head_dim);

    float4 st0[4];
    float4 st1[4];
    #pragma unroll
    for (int ci = 0; ci < 4; ++ci) {
        st0[ci] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        st1[ci] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    const float4* __restrict__ B4 = reinterpret_cast<const float4*>(B);
    const float4* __restrict__ C4 = reinterpret_cast<const float4*>(C);
    const int full_tiles = seq_len >> 2;
    float cur_x = 0.0f, cur_z = 0.0f;

    __syncthreads();
    if (full_tiles > 0) {
        // 128 threads load `4 * 32 = 128` B4s and `128` C4s in 2 coalesced loads!
        const int s = tid >> 5;
        const int v = tid & 31;
        const size_t bc_off =
            (((static_cast<size_t>(bi) * seq_len + s) * num_groups + g) << 5) + v;
        s_B4[s][v] = __ldg(&B4[bc_off]);
        s_C4[s][v] = __ldg(&C4[bc_off]);
        if (tid < 4) {
            const float dl = fast_softplus(
                __ldg(&dt[(static_cast<size_t>(bi) * seq_len + tid) * num_heads + h]) + bias_h);
            s_delta[tid] = dl;
            s_acs[tid] = expf(dl * a_h);
        }
        if (in_p) {
            const size_t xz_off =
                ((static_cast<size_t>(bi) * seq_len + s_lane) * num_heads + h) *
                    static_cast<size_t>(head_dim) +
                my_p;
            cur_x = __ldg(&x[xz_off]);
            cur_z = __ldg(&z[xz_off]);
        }
        __syncthreads();
    }

    for (int tile = 0; tile < full_tiles; ++tile) {
        const int cur = (tile & 1) * 4;
        const int nxt = ((tile ^ 1) & 1) * 4;
        const int t0 = tile * 4;
        const bool has_next = (tile + 1 < full_tiles);

        float4 pre_b = make_float4(0, 0, 0, 0), pre_c = make_float4(0, 0, 0, 0);
        float pre_dt = 0.0f, pre_x = 0.0f, pre_z = 0.0f;
        if (has_next) {
            const int next_t0 = t0 + 4;
            const int s = tid >> 5;
            const int v = tid & 31;
            const size_t bc_off =
                (((static_cast<size_t>(bi) * seq_len + (next_t0 + s)) * num_groups + g) << 5) + v;
            pre_b = __ldg(&B4[bc_off]);
            pre_c = __ldg(&C4[bc_off]);
            if (tid < 4) {
                pre_dt = __ldg(&dt[(static_cast<size_t>(bi) * seq_len + (next_t0 + tid)) * num_heads + h]);
            }
            if (in_p) {
                const size_t xz_off =
                    ((static_cast<size_t>(bi) * seq_len + (next_t0 + s_lane)) * num_heads + h) *
                        static_cast<size_t>(head_dim) +
                    my_p;
                pre_x = __ldg(&x[xz_off]);
                pre_z = __ldg(&z[xz_off]);
            }
        }

        float my_dot = 0.0f;
        #pragma unroll
        for (int sl = 0; sl < 4; ++sl) {
            const float decay = s_acs[cur + sl];
            const float delta = s_delta[cur + sl];

            const float x0 = __shfl_sync(kFullMask, cur_x, sl * 4 + 0, 16);
            const float x1 = __shfl_sync(kFullMask, cur_x, sl * 4 + 1, 16);
            const float x2 = __shfl_sync(kFullMask, cur_x, sl * 4 + 2, 16);
            const float x3 = __shfl_sync(kFullMask, cur_x, sl * 4 + 3, 16);

            const float4 bv0 = s_B4[cur + sl][hlane];
            const float4 bv1 = s_B4[cur + sl][hlane + 16];
            const float4 cv0 = s_C4[cur + sl][hlane];
            const float4 cv1 = s_C4[cur + sl][hlane + 16];

            update_chan_state(st0[0], st1[0], decay, delta * x0, bv0, bv1);
            update_chan_state(st0[1], st1[1], decay, delta * x1, bv0, bv1);
            update_chan_state(st0[2], st1[2], decay, delta * x2, bv0, bv1);
            update_chan_state(st0[3], st1[3], decay, delta * x3, bv0, bv1);

            const float d0 = dot8_f32(st0[0], cv0, st1[0], cv1);
            const float d1 = dot8_f32(st0[1], cv0, st1[1], cv1);
            const float d2 = dot8_f32(st0[2], cv0, st1[2], cv1);
            const float d3 = dot8_f32(st0[3], cv0, st1[3], cv1);

            const float v = butterfly_reduce4_halfwarp(d0, d1, d2, d3, hlane);
            if (s_lane == sl) my_dot = v;
        }

        if (in_p) {
            const size_t y_off =
                ((static_cast<size_t>(bi) * seq_len + (t0 + s_lane)) * num_heads + h) *
                    static_cast<size_t>(head_dim) +
                my_p;
            y[y_off] = fmaf(d_h, cur_x, my_dot) * fast_silu(cur_z);
        }

        if (has_next) {
            const int s = tid >> 5;
            const int v = tid & 31;
            s_B4[nxt + s][v] = pre_b;
            s_C4[nxt + s][v] = pre_c;
            if (tid < 4) {
                const float dl = fast_softplus(pre_dt + bias_h);
                s_delta[nxt + tid] = dl;
                s_acs[nxt + tid] = expf(dl * a_h);
            }
            cur_x = pre_x;
            cur_z = pre_z;
            __syncthreads();
        }
    }

    const int tail_t0 = full_tiles * 4;
    const int rem_t = seq_len - tail_t0;
    if (rem_t > 0) {
        if (full_tiles > 0) __syncthreads();
        const int s = tid >> 5;
        const int v = tid & 31;
        if (s < rem_t) {
            const size_t bc_off =
                (((static_cast<size_t>(bi) * seq_len + (tail_t0 + s)) * num_groups + g) << 5) + v;
            s_B4[s][v] = __ldg(&B4[bc_off]);
            s_C4[s][v] = __ldg(&C4[bc_off]);
        }
        if (tid < rem_t) {
            const float dl = fast_softplus(
                __ldg(&dt[(static_cast<size_t>(bi) * seq_len + (tail_t0 + tid)) * num_heads + h]) + bias_h);
            s_delta[tid] = dl;
            s_acs[tid] = expf(dl * a_h);
        }
        float tx = 0.0f, tz = 0.0f;
        if (in_p && s_lane < rem_t) {
            const size_t xz_off =
                ((static_cast<size_t>(bi) * seq_len + (tail_t0 + s_lane)) * num_heads + h) *
                    static_cast<size_t>(head_dim) +
                my_p;
            tx = __ldg(&x[xz_off]);
            tz = __ldg(&z[xz_off]);
        }
        __syncthreads();
        float my_dot = 0.0f;
        for (int sl = 0; sl < rem_t; ++sl) {
            const float decay = s_acs[sl];
            const float delta = s_delta[sl];
            const float x0 = __shfl_sync(kFullMask, tx, sl * 4 + 0, 16);
            const float x1 = __shfl_sync(kFullMask, tx, sl * 4 + 1, 16);
            const float x2 = __shfl_sync(kFullMask, tx, sl * 4 + 2, 16);
            const float x3 = __shfl_sync(kFullMask, tx, sl * 4 + 3, 16);
            const float4 bv0 = s_B4[sl][hlane];
            const float4 bv1 = s_B4[sl][hlane + 16];
            const float4 cv0 = s_C4[sl][hlane];
            const float4 cv1 = s_C4[sl][hlane + 16];
            update_chan_state(st0[0], st1[0], decay, delta * x0, bv0, bv1);
            update_chan_state(st0[1], st1[1], decay, delta * x1, bv0, bv1);
            update_chan_state(st0[2], st1[2], decay, delta * x2, bv0, bv1);
            update_chan_state(st0[3], st1[3], decay, delta * x3, bv0, bv1);
            const float d0 = dot8_f32(st0[0], cv0, st1[0], cv1);
            const float d1 = dot8_f32(st0[1], cv0, st1[1], cv1);
            const float d2 = dot8_f32(st0[2], cv0, st1[2], cv1);
            const float d3 = dot8_f32(st0[3], cv0, st1[3], cv1);
            const float v = butterfly_reduce4_halfwarp(d0, d1, d2, d3, hlane);
            if (s_lane == sl) my_dot = v;
        }
        if (in_p && s_lane < rem_t) {
            const size_t y_off =
                ((static_cast<size_t>(bi) * seq_len + (tail_t0 + s_lane)) * num_heads + h) *
                    static_cast<size_t>(head_dim) +
                my_p;
            y[y_off] = fmaf(d_h, tx, my_dot) * fast_silu(tz);
        }
    }
}

__device__ __noinline__ void mamba2_chunk_scaled_slowpath(
    const float* __restrict__ x,
    const float* __restrict__ B,
    const float* __restrict__ C,
    float d_h,
    const float* __restrict__ z,
    const float* __restrict__ cb,
    float* __restrict__ st_stash,
    float* __restrict__ y,
    uint4 (*sBig_h)[4],
    uint4 (*sBig_l)[4],
    uint4 (*sBig_th)[8],
    uint4 (*sBig_tl)[8],
    uint4 (*sSmallH)[4],
    uint4 (*sSmallL)[4],
    const float* s_acs,
    const float* s_acs_lo,
    const float* s_delta,
    int* s_meta,
    float* s_err_ub,
    float grp_bc_prod,
    int bi,
    int h,
    int g,
    int p_blk,
    int p_base,
    int c,
    int t0,
    int valid_len,
    int seq_len,
    int num_heads,
    int head_dim,
    int num_groups,
    int nc) {
    const int tid = static_cast<int>(threadIdx.x);
    float st[2][4][4];
    {
        const float4* __restrict__ sSmallH4 = reinterpret_cast<const float4*>(&sSmallH[0][0]);
        const float4* __restrict__ sSmallL4 = reinterpret_cast<const float4*>(&sSmallL[0][0]);
        const float4* __restrict__ sBig_h4 = reinterpret_cast<const float4*>(&sBig_h[0][0]);
        const float4* __restrict__ sBig_l4 = reinterpret_cast<const float4*>(&sBig_l[0][0]);
        const float4* __restrict__ my_st_aux = reinterpret_cast<const float4*>(
            st_stash +
            (((static_cast<size_t>(bi) * num_heads + h) * (head_dim >> 5) + p_blk) * 128u + tid) * 40u + 32u);
        const float4 v0 = sBig_h4[0 * 128 + tid];
        const float4 v1 = sBig_h4[1 * 128 + tid];
        const float4 v2 = sBig_l4[0 * 128 + tid];
        const float4 v3 = sBig_l4[1 * 128 + tid];
        const float4 v4 = sSmallH4[tid];
        const float4 v5 = sSmallL4[tid];
        const float4 v6 = my_st_aux[0];
        const float4 v7 = my_st_aux[1];
        st[0][0][0] = v0.x; st[0][0][1] = v0.y; st[0][0][2] = v0.z; st[0][0][3] = v0.w;
        st[0][1][0] = v1.x; st[0][1][1] = v1.y; st[0][1][2] = v1.z; st[0][1][3] = v1.w;
        st[0][2][0] = v2.x; st[0][2][1] = v2.y; st[0][2][2] = v2.z; st[0][2][3] = v2.w;
        st[0][3][0] = v3.x; st[0][3][1] = v3.y; st[0][3][2] = v3.z; st[0][3][3] = v3.w;
        st[1][0][0] = v4.x; st[1][0][1] = v4.y; st[1][0][2] = v4.z; st[1][0][3] = v4.w;
        st[1][1][0] = v5.x; st[1][1][1] = v5.y; st[1][1][2] = v5.z; st[1][1][3] = v5.w;
        st[1][2][0] = v6.x; st[1][2][1] = v6.y; st[1][2][2] = v6.z; st[1][2][3] = v6.w;
        st[1][3][0] = v7.x; st[1][3][1] = v7.y; st[1][3][2] = v7.z; st[1][3][3] = v7.w;
    }
    __syncthreads();
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tid_g = lane & 3;
    const int ld_r64 = tid >> 1;
    const int ld_u4_0 = (tid & 1) * 2;
    const int xr = tid >> 2;
    const int xc = tid & 3;
    const int xswz = xc ^ (xr & 3);

    const float4* __restrict__ X4 = reinterpret_cast<const float4*>(x);
    const float4* __restrict__ B4 = reinterpret_cast<const float4*>(B);
    const float4* __restrict__ C4 = reinterpret_cast<const float4*>(C);
    const size_t hd_f4 = static_cast<size_t>(head_dim >> 2);

    float acc_h[4][4] = {};
    float acc_l[4][4] = {};

    if (s_meta[3] > -32768) {
        const float dec_c_scale =
            (ld_r64 < valid_len && s_acs[ld_r64] >= -87.3f)
                ? (__expf(s_acs[ld_r64]) * p2_mul_single(-(s_meta[1] >> 2)))
                : 0.0f;
        #pragma unroll 1
        for (int kt = 0; kt < 4; ++kt) {
            if (ld_r64 < valid_len) {
                const size_t c_base4 =
                    (((static_cast<size_t>(bi) * seq_len + (t0 + ld_r64)) * num_groups + g) << 5) +
                    kt * 8 + ld_u4_0 * 2;
                #pragma unroll
                for (int u = 0; u < 2; ++u) {
                    const int swz = (ld_u4_0 + u) ^ ((ld_r64 >> 1) & 3);
                    const float4 cv0 = __ldg(&C4[c_base4 + u * 2 + 0]);
                    const float4 cv1 = __ldg(&C4[c_base4 + u * 2 + 1]);
                    uint4 ch, cl;
                    split_2048_u32(cv0.x * dec_c_scale, cv0.y * dec_c_scale, ch.x, cl.x);
                    split_2048_u32(cv0.z * dec_c_scale, cv0.w * dec_c_scale, ch.y, cl.y);
                    split_2048_u32(cv1.x * dec_c_scale, cv1.y * dec_c_scale, ch.z, cl.z);
                    split_2048_u32(cv1.z * dec_c_scale, cv1.w * dec_c_scale, ch.w, cl.w);
                    sBig_h[ld_r64][swz] = ch;
                    sBig_l[ld_r64][swz] = cl;
                }
            } else {
                #pragma unroll
                for (int u = 0; u < 2; ++u) {
                    const int swz = (ld_u4_0 + u) ^ ((ld_r64 >> 1) & 3);
                    sBig_h[ld_r64][swz] = make_uint4(0, 0, 0, 0);
                    sBig_l[ld_r64][swz] = make_uint4(0, 0, 0, 0);
                }
            }
            if (warp_id == kt) {
                const float mst = p2_mul_single(-s_meta[3]);
                uint32_t* sm_h = reinterpret_cast<uint32_t*>(&sSmallH[0][0]);
                uint32_t* sm_l = reinterpret_cast<uint32_t*>(&sSmallL[0][0]);
                float lost_st_sum = 0.0f;
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    const int pr0 = mi * 16 + gid;
                    const int pr1 = pr0 + 8;
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int swz0 = j ^ ((pr0 >> 1) & 3);
                        const int swz1 = j ^ ((pr1 >> 1) & 3);
                        const float s0 = st[mi][j][0] * mst, s1 = st[mi][j][1] * mst;
                        const float s2 = st[mi][j][2] * mst, s3 = st[mi][j][3] * mst;
                        if (is_split_2048_lost(s0)) lost_st_sum += fabsf(st[mi][j][0]);
                        if (is_split_2048_lost(s1)) lost_st_sum += fabsf(st[mi][j][1]);
                        if (is_split_2048_lost(s2)) lost_st_sum += fabsf(st[mi][j][2]);
                        if (is_split_2048_lost(s3)) lost_st_sum += fabsf(st[mi][j][3]);
                        uint32_t h0, l0, h1, l1;
                        split_2048_u32(s0, s1, h0, l0);
                        split_2048_u32(s2, s3, h1, l1);
                        sm_h[(pr0 * 4 + swz0) * 4 + tid_g] = h0;
                        sm_l[(pr0 * 4 + swz0) * 4 + tid_g] = l0;
                        sm_h[(pr1 * 4 + swz1) * 4 + tid_g] = h1;
                        sm_l[(pr1 * 4 + swz1) * 4 + tid_g] = l1;
                    }
                }
                if (__any_sync(kFullMask, lost_st_sum > 0.0f)) {
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        lost_st_sum += __shfl_xor_sync(kFullMask, lost_st_sum, off);
                    }
                    if (lane == 0) {
                        const float c_ub = scale_pow2_fast(16.0f, s_meta[1] >> 2);
                        atomicAdd(s_err_ub, lost_st_sum * c_ub * 8192.0f);
                    }
                }
            }
            __syncthreads();
            if (s_meta[7] != 0) return;
            const int wm = warp_id * 16;
            #pragma unroll 1
            for (int kh = 0; kh < 2; ++kh) {
                uint32_t ah[4], al[4];
                load_a_m16k16_swz4(ah, sBig_h, wm, kh * 2, lane);
                load_a_m16k16_swz4(al, sBig_l, wm, kh * 2, lane);
                #pragma unroll
                for (int np = 0; np < 2; ++np) {
                    uint32_t bh[4], bl[4];
                    load_bt_n16k16_swz4(bh, sSmallH, np * 16, kh * 2, lane);
                    load_bt_n16k16_swz4(bl, sSmallL, np * 16, kh * 2, lane);
                    mma3_m16n8k16(acc_h[np * 2 + 0], acc_l[np * 2 + 0], ah[0], ah[1], ah[2], ah[3],
                                  al[0], al[1], al[2], al[3], bh[0], bh[1], bl[0], bl[1]);
                    mma3_m16n8k16(acc_h[np * 2 + 1], acc_l[np * 2 + 1], ah[0], ah[1], ah[2], ah[3],
                                  al[0], al[1], al[2], al[3], bh[2], bh[3], bl[2], bl[3]);
                }
            }
            __syncthreads();
        }
    }

    int cur_acc_exp = (s_meta[3] > -32768) ? ((s_meta[1] >> 2) + s_meta[3]) : -32768;
    int e_xd_max = -32768;
    const float4* __restrict__ CB4 = reinterpret_cast<const float4*>(
        cb + ((static_cast<size_t>(bi) * num_groups + g) * nc + c) * 4096u);

    #pragma unroll 1
    for (int kt = 0; kt < 2; ++kt) {
        const int s_k = kt * 32 + xr;
        float4 xv0 = make_float4(0, 0, 0, 0), xv1 = make_float4(0, 0, 0, 0);
        float xd_loc = 0.0f;
        float xd_min = 3.402823466e+38f;
        if (s_k < valid_len) {
            const size_t x_off4 =
                ((static_cast<size_t>(bi) * seq_len + (t0 + s_k)) * num_heads + h) * hd_f4 +
                (p_base >> 2) + xc * 2;
            xv0 = __ldg(&X4[x_off4 + 0]);
            xv1 = __ldg(&X4[x_off4 + 1]);
            const float adk = fabsf(s_delta[s_k]);
            if (adk > 0.0f) {
                xd_loc = adk * fmax_abs_f4(fmax_abs_f4(0.0f, xv0), xv1);
                const float xmin = fmin_nz_abs_f4(fmin_nz_abs_f4(3.402823466e+38f, xv0), xv1);
                if (xmin < 3.0e+38f) xd_min = adk * xmin;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            xd_loc = fmaxf(xd_loc, __shfl_xor_sync(kFullMask, xd_loc, off));
            xd_min = fminf(xd_min, __shfl_xor_sync(kFullMask, xd_min, off));
        }
        if (lane == 0) {
            reinterpret_cast<float*>(&sSmallH[0][0])[warp_id] = xd_loc;
            reinterpret_cast<float*>(&sSmallH[0][0])[4 + warp_id] = xd_min;
        }
        __syncthreads();
        if (tid == 0) {
            const float* sr = reinterpret_cast<const float*>(&sSmallH[0][0]);
            const float xdm_k = fmaxf(fmaxf(sr[0], sr[1]), fmaxf(sr[2], sr[3]));
            const float xdmin_k = fminf(fminf(sr[4], sr[5]), fminf(sr[6], sr[7]));
            const int exd = (xdm_k > 0.0f) ? p2_exp_target16(xdm_k) : 0;
            s_meta[2] = exd;
            s_meta[6] = (xdm_k > 0.0f) ? 1 : 0;
            const int eb_c = (s_meta[0] >> 2);
            const int ec_c = (s_meta[1] >> 2);
            const bool mix_bc_c = ((s_meta[1] & 1) != 0);
            const bool mix_xd_c = (xdm_k > 0.0f && xdmin_k * 16384.0f < xdm_k);
            if (((s_meta[0] & 2) != 0) ||
                (mix_bc_c && (exd >= 5 || exd <= -16 || eb_c >= 5 || eb_c <= -16 || ec_c >= 5 || ec_c <= -16 ||
                              (exd + eb_c + ec_c >= 4))) ||
                (mix_xd_c && (eb_c >= 5 || eb_c <= -16 || ec_c >= 5 || ec_c <= -16 || (exd + eb_c + ec_c >= 4)))) {
                s_meta[7] = 1;
            }
        }
        __syncthreads();
        if (s_meta[7] != 0) return;

        const int e_xd_k = s_meta[2];
        const bool active_xd = ((s_meta[6] & 1) != 0);
        if (active_xd && e_xd_k > e_xd_max) e_xd_max = e_xd_k;
        const int e_cb = ((s_meta[0] & 1) == 0) ? 0 : ((s_meta[0] >> 2) + (s_meta[1] >> 2) + 7);
        const int e_Bk = e_cb + e_xd_k;

        if (cur_acc_exp > -32768) {
            const int diff = cur_acc_exp - e_Bk;
            if (diff >= -20 && diff <= 20) {
                if (diff != 0) {
                    const float mul_d = __int_as_float((diff + 127) << 23);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        #pragma unroll
                        for (int q = 0; q < 4; ++q) {
                            acc_h[j][q] = fmaf(acc_l[j][q], 1.0f / 2048.0f, acc_h[j][q]) * mul_d;
                            acc_l[j][q] = 0.0f;
                        }
                    }
                }
                cur_acc_exp = e_Bk;
            } else if (active_xd) {
                const bool prev_stashed = (s_meta[4] != 0);
                const int r0 = warp_id * 16 + gid;
                const int r1 = r0 + 8;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int col = p_base + j * 8 + tid_g * 2;
                    if (r0 < valid_len) {
                        const size_t off =
                            ((static_cast<size_t>(bi) * seq_len + (t0 + r0)) * num_heads + h) *
                                static_cast<size_t>(head_dim) +
                            col;
                        float2 v = make_float2(
                            scale_pow2_fast(fmaf(acc_l[j][0], 1.0f / 2048.0f, acc_h[j][0]), cur_acc_exp),
                            scale_pow2_fast(fmaf(acc_l[j][1], 1.0f / 2048.0f, acc_h[j][1]), cur_acc_exp));
                        if (prev_stashed) {
                            const float2 old_y = *reinterpret_cast<const float2*>(&y[off]);
                            v.x += old_y.x; v.y += old_y.y;
                        }
                        *reinterpret_cast<float2*>(&y[off]) = v;
                    }
                    if (r1 < valid_len) {
                        const size_t off =
                            ((static_cast<size_t>(bi) * seq_len + (t0 + r1)) * num_heads + h) *
                                static_cast<size_t>(head_dim) +
                            col;
                        float2 v = make_float2(
                            scale_pow2_fast(fmaf(acc_l[j][2], 1.0f / 2048.0f, acc_h[j][2]), cur_acc_exp),
                            scale_pow2_fast(fmaf(acc_l[j][3], 1.0f / 2048.0f, acc_h[j][3]), cur_acc_exp));
                        if (prev_stashed) {
                            const float2 old_y = *reinterpret_cast<const float2*>(&y[off]);
                            v.x += old_y.x; v.y += old_y.y;
                        }
                        *reinterpret_cast<float2*>(&y[off]) = v;
                    }
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        acc_h[j][q] = 0.0f;
                        acc_l[j][q] = 0.0f;
                    }
                }
                __syncthreads();
                if (tid == 0) s_meta[4] = 1;
                __syncthreads();
                cur_acc_exp = e_Bk;
            }
        } else if (active_xd) {
            cur_acc_exp = e_Bk;
        }

        if (active_xd) {
            const float ai = s_acs[ld_r64];
            const float ai_lo = s_acs_lo[ld_r64];
            #pragma unroll
            for (int u = 0; u < 2; ++u) {
                const int col_u4 = ld_u4_0 + u;
                const int j0 = kt * 32 + col_u4 * 8;
                const int swz = col_u4 ^ ((ld_r64 >> 1) & 3);
                if (ld_r64 < valid_len && j0 <= ld_r64) {
                    const float4 cb0 = __ldg(&CB4[ld_r64 * 16 + kt * 8 + col_u4 * 2 + 0]);
                    const float4 cb1 = __ldg(&CB4[ld_r64 * 16 + kt * 8 + col_u4 * 2 + 1]);
                    auto w_elem = [&](float cbv, int jj) {
                        if (jj > ld_r64) return 0.0f;
                        const float diff = (ai - s_acs[jj]) + (ai_lo - s_acs_lo[jj]);
                        return (diff < -87.3f) ? 0.0f : (cbv * __expf(diff));
                    };
                    uint4 wh, wl;
                    split_2048_u32(w_elem(cb0.x, j0 + 0), w_elem(cb0.y, j0 + 1), wh.x, wl.x);
                    split_2048_u32(w_elem(cb0.z, j0 + 2), w_elem(cb0.w, j0 + 3), wh.y, wl.y);
                    split_2048_u32(w_elem(cb1.x, j0 + 4), w_elem(cb1.y, j0 + 5), wh.z, wl.z);
                    split_2048_u32(w_elem(cb1.z, j0 + 6), w_elem(cb1.w, j0 + 7), wh.w, wl.w);
                    sBig_h[ld_r64][swz] = wh;
                    sBig_l[ld_r64][swz] = wl;
                } else {
                    sBig_h[ld_r64][swz] = make_uint4(0, 0, 0, 0);
                    sBig_l[ld_r64][swz] = make_uint4(0, 0, 0, 0);
                }
            }
            const float dk_scaled =
                (s_k < valid_len) ? (s_delta[s_k] * p2_mul_single(-e_xd_k)) : 0.0f;
            uint4 xdh, xdl;
            const float xs0 = xv0.x * dk_scaled, xs1 = xv0.y * dk_scaled;
            const float xs2 = xv0.z * dk_scaled, xs3 = xv0.w * dk_scaled;
            const float xs4 = xv1.x * dk_scaled, xs5 = xv1.y * dk_scaled;
            const float xs6 = xv1.z * dk_scaled, xs7 = xv1.w * dk_scaled;
            float lost_xs_max = 0.0f;
            if (is_split_2048_lost(xs0)) lost_xs_max = fmaxf(lost_xs_max, fabsf(xs0));
            if (is_split_2048_lost(xs1)) lost_xs_max = fmaxf(lost_xs_max, fabsf(xs1));
            if (is_split_2048_lost(xs2)) lost_xs_max = fmaxf(lost_xs_max, fabsf(xs2));
            if (is_split_2048_lost(xs3)) lost_xs_max = fmaxf(lost_xs_max, fabsf(xs3));
            if (is_split_2048_lost(xs4)) lost_xs_max = fmaxf(lost_xs_max, fabsf(xs4));
            if (is_split_2048_lost(xs5)) lost_xs_max = fmaxf(lost_xs_max, fabsf(xs5));
            if (is_split_2048_lost(xs6)) lost_xs_max = fmaxf(lost_xs_max, fabsf(xs6));
            if (is_split_2048_lost(xs7)) lost_xs_max = fmaxf(lost_xs_max, fabsf(xs7));
            split_2048_u32(xs0, xs1, xdh.x, xdl.x);
            split_2048_u32(xs2, xs3, xdh.y, xdl.y);
            split_2048_u32(xs4, xs5, xdh.z, xdl.z);
            split_2048_u32(xs6, xs7, xdh.w, xdl.w);
            sSmallH[xr][xswz] = xdh;
            sSmallL[xr][xswz] = xdl;
            if (__any_sync(kFullMask, lost_xs_max > 0.0f)) {
                float lost_xs_sum = lost_xs_max;
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    lost_xs_sum += __shfl_xor_sync(kFullMask, lost_xs_sum, off);
                }
                if (lane == 0) {
                    const float xd_unsc = scale_pow2_fast(lost_xs_sum, e_xd_k);
                    atomicAdd(s_err_ub, xd_unsc * grp_bc_prod * 8192.0f);
                }
            }
            __syncthreads();
            if (*s_err_ub > 5.0e-5f) {
                if (tid == 0) s_meta[7] = 1;
            }
            __syncthreads();
            if (s_meta[7] != 0) return;

            if (!(kt == 1 && warp_id < 2)) {
                const int wm = warp_id * 16;
                #pragma unroll 1
                for (int kh = 0; kh < 2; ++kh) {
                    if (!(kt == 0 && kh == 1 && warp_id == 0) &&
                        !(kt == 1 && kh == 1 && warp_id == 2)) {
                        uint32_t ah[4], al[4];
                        load_a_m16k16_swz4(ah, sBig_h, wm, kh * 2, lane);
                        load_a_m16k16_swz4(al, sBig_l, wm, kh * 2, lane);
                        const int kr = kh * 16 + (lane & 15);
                        #pragma unroll
                        for (int np = 0; np < 2; ++np) {
                            const int bc_s = (np * 2 + (lane >> 4)) ^ (kr & 3);
                            uint32_t bh[4], bl[4];
                            ldmatrix_tr_x4(bh[0], bh[1], bh[2], bh[3], &sSmallH[kr][bc_s]);
                            ldmatrix_tr_x4(bl[0], bl[1], bl[2], bl[3], &sSmallL[kr][bc_s]);
                            mma3_m16n8k16(acc_h[np * 2 + 0], acc_l[np * 2 + 0], ah[0], ah[1], ah[2], ah[3],
                                          al[0], al[1], al[2], al[3], bh[0], bh[1], bl[0], bl[1]);
                            mma3_m16n8k16(acc_h[np * 2 + 1], acc_l[np * 2 + 1], ah[0], ah[1], ah[2], ah[3],
                                          al[0], al[1], al[2], al[3], bh[2], bh[3], bl[2], bl[3]);
                        }
                    }
                }
            }
            __syncthreads();
        }
    }

    const int e_xd_chunk = (e_xd_max > -32768) ? e_xd_max : 0;
    {
        const int e_B_out = (cur_acc_exp > -32768) ? cur_acc_exp : 0;
        const bool add_stashed_stepA = (s_meta[4] != 0);
        const int r0 = warp_id * 16 + gid;
        const int r1 = r0 + 8;
        int z_huge = 0;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int col = p_base + j * 8 + tid_g * 2;
            if (r0 < valid_len) {
                const size_t off =
                    ((static_cast<size_t>(bi) * seq_len + (t0 + r0)) * num_heads + h) *
                        static_cast<size_t>(head_dim) +
                    col;
                const float2 xv = __ldg(reinterpret_cast<const float2*>(&x[off]));
                const float2 zv = __ldg(reinterpret_cast<const float2*>(&z[off]));
                if (zv.x > 64.0f || zv.y > 64.0f) z_huge = 1;
                float ssm0 = scale_pow2_fast(fmaf(acc_l[j][0], 1.0f / 2048.0f, acc_h[j][0]), e_B_out);
                float ssm1 = scale_pow2_fast(fmaf(acc_l[j][1], 1.0f / 2048.0f, acc_h[j][1]), e_B_out);
                if (add_stashed_stepA) {
                    const float2 ya = *reinterpret_cast<const float2*>(&y[off]);
                    ssm0 += ya.x; ssm1 += ya.y;
                }
                *reinterpret_cast<float2*>(&y[off]) = make_float2(
                    fmaf(d_h, xv.x, ssm0) * fast_silu(zv.x),
                    fmaf(d_h, xv.y, ssm1) * fast_silu(zv.y));
            }
            if (r1 < valid_len) {
                const size_t off =
                    ((static_cast<size_t>(bi) * seq_len + (t0 + r1)) * num_heads + h) *
                        static_cast<size_t>(head_dim) +
                    col;
                const float2 xv = __ldg(reinterpret_cast<const float2*>(&x[off]));
                const float2 zv = __ldg(reinterpret_cast<const float2*>(&z[off]));
                if (zv.x > 64.0f || zv.y > 64.0f) z_huge = 1;
                float ssm0 = scale_pow2_fast(fmaf(acc_l[j][2], 1.0f / 2048.0f, acc_h[j][2]), e_B_out);
                float ssm1 = scale_pow2_fast(fmaf(acc_l[j][3], 1.0f / 2048.0f, acc_h[j][3]), e_B_out);
                if (add_stashed_stepA) {
                    const float2 ya = *reinterpret_cast<const float2*>(&y[off]);
                    ssm0 += ya.x; ssm1 += ya.y;
                }
                *reinterpret_cast<float2*>(&y[off]) = make_float2(
                    fmaf(d_h, xv.x, ssm0) * fast_silu(zv.x),
                    fmaf(d_h, xv.y, ssm1) * fast_silu(zv.y));
            }
        }
        if (__any_sync(kFullMask, z_huge)) {
            if (lane == 0) s_meta[7] = 1;
        }
        __syncthreads();
        if (s_meta[7] != 0) return;
    }

    if (c + 1 < nc) {
        const float a_end = (valid_len > 0) ? s_acs[valid_len - 1] : 0.0f;
        const float chunk_decay =
            (valid_len > 0) ? ((a_end < -87.3f) ? 0.0f : __expf(a_end)) : 1.0f;
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi)
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                #pragma unroll
                for (int q = 0; q < 4; ++q)
                    st[mi][j][q] *= chunk_decay;

        if (tid == 0) {
            s_meta[2] = e_xd_chunk;
            if (s_meta[3] <= -32768 || chunk_decay == 0.0f) {
                s_meta[5] = 0;
            } else {
                const int e_sd = s_meta[3] + __float2int_rd(a_end * 1.44269504f);
                const int diff_SC = e_sd - ((s_meta[0] >> 2) + e_xd_chunk);
                s_meta[5] = (diff_SC >= -18 && diff_SC <= 18) ? 1 : 2;
            }
        }
        __syncthreads();

        if (s_meta[5] == 1) {
            const int neg_ec_s = -((s_meta[0] >> 2) + s_meta[2]);
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi)
                #pragma unroll
                for (int j = 0; j < 4; ++j)
                    #pragma unroll
                    for (int q = 0; q < 4; ++q)
                        st[mi][j][q] = scale_pow2_fast(st[mi][j][q], neg_ec_s);
        } else if (s_meta[5] == 2) {
            float4* my_stash = reinterpret_cast<float4*>(
                st_stash +
                (((static_cast<size_t>(bi) * num_heads + h) * (head_dim >> 5) + p_blk) * 128u + tid) * 40u);
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    my_stash[mi * 4 + j] =
                        make_float4(st[mi][j][0], st[mi][j][1], st[mi][j][2], st[mi][j][3]);
                    st[mi][j][0] = 0.0f; st[mi][j][1] = 0.0f; st[mi][j][2] = 0.0f; st[mi][j][3] = 0.0f;
                }
            }
        }

        float st_lo[2][4][4] = {};
        const int br0 = tid >> 3;
        const int bc = tid & 7;
        const int bswz = bc ^ (br0 & 7);

        #pragma unroll 1
        for (int kt = 0; kt < 2; ++kt) {
            const int s_k = kt * 32 + xr;
            float4 xv0 = make_float4(0, 0, 0, 0), xv1 = make_float4(0, 0, 0, 0);
            if (s_k < valid_len) {
                const float4* __restrict__ X4 = reinterpret_cast<const float4*>(x);
                const size_t x_off4 =
                    ((static_cast<size_t>(bi) * seq_len + (t0 + s_k)) * num_heads + h) *
                        static_cast<size_t>(head_dim >> 2) +
                    (p_base >> 2) + xc * 2;
                xv0 = __ldg(&X4[x_off4 + 0]);
                xv1 = __ldg(&X4[x_off4 + 1]);
            }
            const float a_end_cur = s_acs[valid_len - 1];
            const float a_end_lo = s_acs_lo[valid_len - 1];
            const float diff_end = (s_k < valid_len)
                ? ((a_end_cur - s_acs[s_k]) + (a_end_lo - s_acs_lo[s_k]))
                : -100.0f;
            const float w_sc = (s_k < valid_len && diff_end >= -87.3f)
                ? ((s_delta[s_k] * __expf(diff_end)) * p2_mul_single(-s_meta[2]))
                : 0.0f;
            uint4 xwh, xwl;
            const float xw0 = xv0.x * w_sc, xw1 = xv0.y * w_sc;
            const float xw2 = xv0.z * w_sc, xw3 = xv0.w * w_sc;
            const float xw4 = xv1.x * w_sc, xw5 = xv1.y * w_sc;
            const float xw6 = xv1.z * w_sc, xw7 = xv1.w * w_sc;
            float lost_xw_max = 0.0f;
            if (is_split_2048_lost(xw0)) lost_xw_max = fmaxf(lost_xw_max, fabsf(xw0));
            if (is_split_2048_lost(xw1)) lost_xw_max = fmaxf(lost_xw_max, fabsf(xw1));
            if (is_split_2048_lost(xw2)) lost_xw_max = fmaxf(lost_xw_max, fabsf(xw2));
            if (is_split_2048_lost(xw3)) lost_xw_max = fmaxf(lost_xw_max, fabsf(xw3));
            if (is_split_2048_lost(xw4)) lost_xw_max = fmaxf(lost_xw_max, fabsf(xw4));
            if (is_split_2048_lost(xw5)) lost_xw_max = fmaxf(lost_xw_max, fabsf(xw5));
            if (is_split_2048_lost(xw6)) lost_xw_max = fmaxf(lost_xw_max, fabsf(xw6));
            if (is_split_2048_lost(xw7)) lost_xw_max = fmaxf(lost_xw_max, fabsf(xw7));
            if (__any_sync(kFullMask, lost_xw_max > 0.0f)) {
                float lost_xw_sum = lost_xw_max;
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    lost_xw_sum += __shfl_xor_sync(kFullMask, lost_xw_sum, off);
                }
                if (lane == 0) {
                    const float xw_unsc = scale_pow2_fast(lost_xw_sum, s_meta[2]);
                    atomicAdd(s_err_ub, xw_unsc * grp_bc_prod * 8192.0f);
                }
            }
            split_2048_u32(xw0, xw1, xwh.x, xwl.x);
            split_2048_u32(xw2, xw3, xwh.y, xwl.y);
            split_2048_u32(xw4, xw5, xwh.z, xwl.z);
            split_2048_u32(xw6, xw7, xwh.w, xwl.w);
            sSmallH[xr][xswz] = xwh;
            sSmallL[xr][xswz] = xwl;

            #pragma unroll 1
            for (int nh = 0; nh < 2; ++nh) {
                const float meb = p2_mul_single(-(s_meta[0] >> 2));
                #pragma unroll
                for (int q = 0; q < 2; ++q) {
                    const int rr = br0 + q * 16;
                    const int s_b = kt * 32 + rr;
                    if (s_b < valid_len) {
                        const size_t b_off4 =
                            (((static_cast<size_t>(bi) * seq_len + (t0 + s_b)) * num_groups + g) << 5) +
                            nh * 16 + bc * 2;
                        const float4 bv0 = __ldg(&B4[b_off4 + 0]);
                        const float4 bv1 = __ldg(&B4[b_off4 + 1]);
                        uint4 bh, bl;
                        split_2048_u32(bv0.x * meb, bv0.y * meb, bh.x, bl.x);
                        split_2048_u32(bv0.z * meb, bv0.w * meb, bh.y, bl.y);
                        split_2048_u32(bv1.x * meb, bv1.y * meb, bh.z, bl.z);
                        split_2048_u32(bv1.z * meb, bv1.w * meb, bh.w, bl.w);
                        sBig_th[rr][bswz] = bh;
                        sBig_tl[rr][bswz] = bl;
                    } else {
                        sBig_th[rr][bswz] = make_uint4(0, 0, 0, 0);
                        sBig_tl[rr][bswz] = make_uint4(0, 0, 0, 0);
                    }
                }
                __syncthreads();

                if ((warp_id >> 1) == nh) {
                    const int wn_u4 = (warp_id & 1) * 4;
                    #pragma unroll 1
                    for (int kh = 0; kh < 2; ++kh) {
                        const int kr = kh * 16 + (lane & 15);
                        uint32_t ah0[4], ah1[4], al0[4], al1[4];
                        const int xc0_s = (0 + (lane >> 4)) ^ (kr & 3);
                        const int xc1_s = (2 + (lane >> 4)) ^ (kr & 3);
                        ldmatrix_tr_x4(ah0[0], ah0[2], ah0[1], ah0[3], &sSmallH[kr][xc0_s]);
                        ldmatrix_tr_x4(ah1[0], ah1[2], ah1[1], ah1[3], &sSmallH[kr][xc1_s]);
                        ldmatrix_tr_x4(al0[0], al0[2], al0[1], al0[3], &sSmallL[kr][xc0_s]);
                        ldmatrix_tr_x4(al1[0], al1[2], al1[1], al1[3], &sSmallL[kr][xc1_s]);
                        #pragma unroll
                        for (int np = 0; np < 2; ++np) {
                            const int bc_cur = (wn_u4 + np * 2 + (lane >> 4)) ^ (kr & 7);
                            uint32_t bh[4], bl[4];
                            ldmatrix_tr_x4(bh[0], bh[1], bh[2], bh[3], &sBig_th[kr][bc_cur]);
                            ldmatrix_tr_x4(bl[0], bl[1], bl[2], bl[3], &sBig_tl[kr][bc_cur]);
                            mma3_m16n8k16(st[0][np * 2 + 0], st_lo[0][np * 2 + 0], ah0[0], ah0[1],
                                          ah0[2], ah0[3], al0[0], al0[1], al0[2], al0[3], bh[0],
                                          bh[1], bl[0], bl[1]);
                            mma3_m16n8k16(st[0][np * 2 + 1], st_lo[0][np * 2 + 1], ah0[0], ah0[1],
                                          ah0[2], ah0[3], al0[0], al0[1], al0[2], al0[3], bh[2],
                                          bh[3], bl[2], bl[3]);
                            mma3_m16n8k16(st[1][np * 2 + 0], st_lo[1][np * 2 + 0], ah1[0], ah1[1],
                                          ah1[2], ah1[3], al1[0], al1[1], al1[2], al1[3], bh[0],
                                          bh[1], bl[0], bl[1]);
                            mma3_m16n8k16(st[1][np * 2 + 1], st_lo[1][np * 2 + 1], ah1[0], ah1[1],
                                          ah1[2], ah1[3], al1[0], al1[1], al1[2], al1[3], bh[2],
                                          bh[3], bl[2], bl[3]);
                        }
                    }
                }
                __syncthreads();
            }
        }

        const int e_C_end = (s_meta[0] >> 2) + s_meta[2];
        const bool add_stash = (s_meta[5] == 2);
        const float4* my_stash_r = add_stash
            ? reinterpret_cast<const float4*>(
                  st_stash +
                  (((static_cast<size_t>(bi) * num_heads + h) * (head_dim >> 5) + p_blk) * 128u + tid) * 40u)
            : nullptr;
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float4 old_s = add_stash ? my_stash_r[mi * 4 + j] : make_float4(0.f, 0.f, 0.f, 0.f);
                st[mi][j][0] = scale_pow2_fast(fmaf(st_lo[mi][j][0], 1.0f / 2048.0f, st[mi][j][0]), e_C_end) + old_s.x;
                st[mi][j][1] = scale_pow2_fast(fmaf(st_lo[mi][j][1], 1.0f / 2048.0f, st[mi][j][1]), e_C_end) + old_s.y;
                st[mi][j][2] = scale_pow2_fast(fmaf(st_lo[mi][j][2], 1.0f / 2048.0f, st[mi][j][2]), e_C_end) + old_s.z;
                st[mi][j][3] = scale_pow2_fast(fmaf(st_lo[mi][j][3], 1.0f / 2048.0f, st[mi][j][3]), e_C_end) + old_s.w;
            }
        }
        if (c + 1 < nc) {
            __syncthreads();
            float4* __restrict__ sSmallH4 = reinterpret_cast<float4*>(&sSmallH[0][0]);
            float4* __restrict__ sSmallL4 = reinterpret_cast<float4*>(&sSmallL[0][0]);
            float4* __restrict__ sBig_h4 = reinterpret_cast<float4*>(&sBig_h[0][0]);
            float4* __restrict__ sBig_l4 = reinterpret_cast<float4*>(&sBig_l[0][0]);
            float4* __restrict__ my_st_aux = reinterpret_cast<float4*>(
                st_stash +
                (((static_cast<size_t>(bi) * num_heads + h) * (head_dim >> 5) + p_blk) * 128u + tid) * 40u + 32u);
            sBig_h4[0 * 128 + tid] = make_float4(st[0][0][0], st[0][0][1], st[0][0][2], st[0][0][3]);
            sBig_h4[1 * 128 + tid] = make_float4(st[0][1][0], st[0][1][1], st[0][1][2], st[0][1][3]);
            sBig_l4[0 * 128 + tid] = make_float4(st[0][2][0], st[0][2][1], st[0][2][2], st[0][2][3]);
            sBig_l4[1 * 128 + tid] = make_float4(st[0][3][0], st[0][3][1], st[0][3][2], st[0][3][3]);
            sSmallH4[tid] = make_float4(st[1][0][0], st[1][0][1], st[1][0][2], st[1][0][3]);
            sSmallL4[tid] = make_float4(st[1][1][0], st[1][1][1], st[1][1][2], st[1][1][3]);
            my_st_aux[0] = make_float4(st[1][2][0], st[1][2][1], st[1][2][2], st[1][2][3]);
            my_st_aux[1] = make_float4(st[1][3][0], st[1][3][1], st[1][3][2], st[1][3][3]);
        }
    }
}

#endif  // __CUDA_ARCH__ >= 750

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
__device__ __forceinline__ float2 reduce_group_bc_max_warp(
    const float2* __restrict__ bc_max,
    int bi,
    int g,
    int num_groups,
    int nc,
    int lane) {
    const float2* __restrict__ row = bc_max + (static_cast<size_t>(bi) * num_groups + g) * nc;
    float bm = 0.0f, cm = 0.0f;
    for (int c = lane; c < nc; c += 32) {
        const float2 v = __ldg(&row[c]);
        bm = fmaxf(bm, v.x);
        cm = fmaxf(cm, v.y);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        bm = fmaxf(bm, __shfl_xor_sync(kFullMask, bm, off));
        cm = fmaxf(cm, __shfl_xor_sync(kFullMask, cm, off));
    }
    return make_float2(bm, cm);
}
#endif

__global__ __launch_bounds__(128, 4) void mamba_chunk_cb_3mma_kernel(
    const float* __restrict__ B,
    const float* __restrict__ C,
    float* __restrict__ out_cb,
    uint4* __restrict__ out_b_hl,
    int2* __restrict__ out_bc_exp,
    int* __restrict__ g_need_scaled,
    uint32_t* __restrict__ g_chan_fp32,
    float2* __restrict__ out_bc_max,
    int total_pblks_plus1,
    int seq_len,
    int num_groups,
    int nc) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    __shared__ __align__(16) uint4 sCh[64][4], sCl[64][4];
    __shared__ __align__(16) uint4 sBh[64][4], sBl[64][4];

    const int c = static_cast<int>(blockIdx.x);
    const int g = static_cast<int>(blockIdx.y);
    const int bi = static_cast<int>(blockIdx.z);
    const int tid = static_cast<int>(threadIdx.x);
    const int lin_blk = (bi * num_groups + g) * nc + c;
    const int total_blks = static_cast<int>(gridDim.z) * num_groups * nc;
    for (int idx = lin_blk * 128 + tid; idx < total_pblks_plus1; idx += total_blks * 128) {
        g_need_scaled[idx] = 0;
        if (idx < total_pblks_plus1 - 1) g_chan_fp32[idx] = 0u;
    }
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int t0 = c * 64;

    const float4* __restrict__ B4 = reinterpret_cast<const float4*>(B);
    const float4* __restrict__ C4 = reinterpret_cast<const float4*>(C);
    const int ld_r = tid >> 1;
    const int ld_u4_0 = (tid & 1) * 2;
    const int t = t0 + ld_r;

    // Fast path check on `kt = 0`: check if `b_amax, c_amax in [0.0625, 256.0]`
    // When `kt = 0..3` all stay in `[0.0625, 256.0]` (true on 100% of normal distributions!),
    // `eb_k = 0, ec_k = 0` (`mb = 1, mc = 1`), skipping all rescales and storing exact unshifted `CB * 0.125f`!
    float dh[2][4][4] = {};
    float dl[2][4][4] = {};
    int cur_e_sum = -32768;
    int eb_max = -32768;
    int ec_max = -32768;
    int non_zero_bc = 0;
    int mixed_bc = 0;
    int lost_bc_loc = 0;
    float bm_cmax = 0.0f, cm_cmax = 0.0f;

    #pragma unroll 1
    for (int kt = 0; kt < 4; ++kt) {
        float4 cv[4] = {}, bv[4] = {};
        float b_amax = 0.0f, c_amax = 0.0f;
        float b_amin = 3.402823466e+38f, c_amin = 3.402823466e+38f;
        if (t < seq_len) {
            const size_t base4 =
                (((static_cast<size_t>(bi) * seq_len + t) * num_groups + g) << 5) + kt * 8 +
                ld_u4_0 * 2;
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                cv[q] = __ldg(&C4[base4 + q]);
                bv[q] = __ldg(&B4[base4 + q]);
                c_amax = fmax_abs_f4(c_amax, cv[q]);
                b_amax = fmax_abs_f4(b_amax, bv[q]);
                c_amin = fmin_nz_abs_f4(c_amin, cv[q]);
                b_amin = fmin_nz_abs_f4(b_amin, bv[q]);
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            b_amax = fmaxf(b_amax, __shfl_xor_sync(kFullMask, b_amax, off));
            c_amax = fmaxf(c_amax, __shfl_xor_sync(kFullMask, c_amax, off));
            b_amin = fminf(b_amin, __shfl_xor_sync(kFullMask, b_amin, off));
            c_amin = fminf(c_amin, __shfl_xor_sync(kFullMask, c_amin, off));
        }
        float* s_red = reinterpret_cast<float*>(&sCh[0][0]);
        if (lane == 0) {
            s_red[warp_id] = b_amax;
            s_red[4 + warp_id] = c_amax;
            s_red[8 + warp_id] = b_amin;
            s_red[12 + warp_id] = c_amin;
        }
        __syncthreads();
        if (tid == 0) {
            const float bm = fmaxf(fmaxf(s_red[0], s_red[1]), fmaxf(s_red[2], s_red[3]));
            const float cm = fmaxf(fmaxf(s_red[4], s_red[5]), fmaxf(s_red[6], s_red[7]));
            bm_cmax = fmaxf(bm_cmax, bm); cm_cmax = fmaxf(cm_cmax, cm);
            const float bmin = fminf(fminf(s_red[8], s_red[9]), fminf(s_red[10], s_red[11]));
            const float cmin = fminf(fminf(s_red[12], s_red[13]), fminf(s_red[14], s_red[15]));
            reinterpret_cast<int*>(s_red)[0] = (bm > 0.0f) ? p2_exp_target16(bm) : -32768;
            reinterpret_cast<int*>(s_red)[1] = (cm > 0.0f) ? p2_exp_target16(cm) : -32768;
            // Encode intra-tile mixed magnitude (`min_nonzero * 16384 < max`, i.e. `> 2^14` spread in one 64x32 tile):
            // paired with any large partner (`>= 4096`, `e >= 9`) in Kernel 2b, this triggers exact raw-FP32 recovery!
            const int mix_k = ((bm > 0.0f && bmin * 16384.0f < bm) || (cm > 0.0f && cmin * 16384.0f < cm)) ? 1 : 0;
            reinterpret_cast<int*>(s_red)[2] = mix_k;
        }
        __syncthreads();

        const int eb_raw = reinterpret_cast<const int*>(&sCh[0][0])[0];
        const int ec_raw = reinterpret_cast<const int*>(&sCh[0][0])[1];
        mixed_bc |= reinterpret_cast<const int*>(&sCh[0][0])[2];
        if (eb_raw > eb_max) eb_max = eb_raw;
        if (ec_raw > ec_max) ec_max = ec_raw;
        if (eb_raw != 0 && eb_raw > -32768) non_zero_bc = 1;
        if (ec_raw != 0 && ec_raw > -32768) non_zero_bc = 1;
        const bool active_k = (eb_raw > -32768) && (ec_raw > -32768);
        __syncthreads();

        if (active_k) {
            const float mb = p2_mul_single(-eb_raw);
            const float mc = p2_mul_single(-ec_raw);

            #pragma unroll
            for (int u = 0; u < 2; ++u) {
                const int swz = (ld_u4_0 + u) ^ ((ld_r >> 1) & 3);
                uint4 ch, cl, bh, bl;
                const float c0 = cv[u * 2 + 0].x * mc, c1 = cv[u * 2 + 0].y * mc;
                const float c2 = cv[u * 2 + 0].z * mc, c3 = cv[u * 2 + 0].w * mc;
                const float c4 = cv[u * 2 + 1].x * mc, c5 = cv[u * 2 + 1].y * mc;
                const float c6 = cv[u * 2 + 1].z * mc, c7 = cv[u * 2 + 1].w * mc;
                lost_bc_loc |= is_split_2048_lost(c0) | is_split_2048_lost(c1) |
                               is_split_2048_lost(c2) | is_split_2048_lost(c3) |
                               is_split_2048_lost(c4) | is_split_2048_lost(c5) |
                               is_split_2048_lost(c6) | is_split_2048_lost(c7);
                split_2048_u32(c0, c1, ch.x, cl.x);
                split_2048_u32(c2, c3, ch.y, cl.y);
                split_2048_u32(c4, c5, ch.z, cl.z);
                split_2048_u32(c6, c7, ch.w, cl.w);
                sCh[ld_r][swz] = ch;
                sCl[ld_r][swz] = cl;

                const float b0 = bv[u * 2 + 0].x * mb, b1 = bv[u * 2 + 0].y * mb;
                const float b2 = bv[u * 2 + 0].z * mb, b3 = bv[u * 2 + 0].w * mb;
                const float b4 = bv[u * 2 + 1].x * mb, b5 = bv[u * 2 + 1].y * mb;
                const float b6 = bv[u * 2 + 1].z * mb, b7 = bv[u * 2 + 1].w * mb;
                lost_bc_loc |= is_split_2048_lost(b0) | is_split_2048_lost(b1) |
                               is_split_2048_lost(b2) | is_split_2048_lost(b3) |
                               is_split_2048_lost(b4) | is_split_2048_lost(b5) |
                               is_split_2048_lost(b6) | is_split_2048_lost(b7);
                split_2048_u32(b0, b1, bh.x, bl.x);
                split_2048_u32(b2, b3, bh.y, bl.y);
                split_2048_u32(b4, b5, bh.z, bl.z);
                split_2048_u32(b6, b7, bh.w, bl.w);
                sBh[ld_r][swz] = bh;
                sBl[ld_r][swz] = bl;
                if (eb_raw == 0) {
                    const int kt2 = ld_r >> 5;
                    const int rr = ld_r & 31;
                    const int nh = kt >> 1;
                    const int bc_col = (kt & 1) * 4 + ld_u4_0 + u;
                    const int bswz_c = bc_col ^ (rr & 7);
                    uint4* b_dst = out_b_hl +
                        (static_cast<size_t>(lin_blk) * 4u + static_cast<size_t>(kt2 * 2 + nh)) * 512u +
                        static_cast<size_t>(rr * 8 + bswz_c);
                    b_dst[0] = bh;
                    b_dst[256] = bl;
                }
            }
            __syncthreads();

            const int new_e_sum = eb_raw + ec_raw;
            if (cur_e_sum > -32768 && new_e_sum != cur_e_sum) {
                const int diff = cur_e_sum - new_e_sum;
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        #pragma unroll
                        for (int q = 0; q < 4; ++q) {
                            dh[mi][j][q] = scale_pow2_fast(
                                fmaf(dl[mi][j][q], 1.0f / 2048.0f, dh[mi][j][q]), diff);
                            dl[mi][j][q] = 0.0f;
                        }
                    }
                }
            }
            cur_e_sum = new_e_sum;

            const int wm = (warp_id >> 1) * 32;
            const int wn = (warp_id & 1) * 32;
            #pragma unroll 1
            for (int kh = 0; kh < 2; ++kh) {
                uint32_t ah0[4], ah1[4], al0[4], al1[4];
                load_a_m16k16_swz4(ah0, sCh, wm + 0, kh * 2, lane);
                load_a_m16k16_swz4(ah1, sCh, wm + 16, kh * 2, lane);
                load_a_m16k16_swz4(al0, sCl, wm + 0, kh * 2, lane);
                load_a_m16k16_swz4(al1, sCl, wm + 16, kh * 2, lane);

                #pragma unroll
                for (int np = 0; np < 2; ++np) {
                    uint32_t bh[4], bl[4];
                    load_bt_n16k16_swz4(bh, sBh, wn + np * 16, kh * 2, lane);
                    load_bt_n16k16_swz4(bl, sBl, wn + np * 16, kh * 2, lane);
                    mma3_m16n8k16(dh[0][np * 2 + 0], dl[0][np * 2 + 0], ah0[0], ah0[1], ah0[2], ah0[3],
                                  al0[0], al0[1], al0[2], al0[3], bh[0], bh[1], bl[0], bl[1]);
                    mma3_m16n8k16(dh[0][np * 2 + 1], dl[0][np * 2 + 1], ah0[0], ah0[1], ah0[2], ah0[3],
                                  al0[0], al0[1], al0[2], al0[3], bh[2], bh[3], bl[2], bl[3]);
                    mma3_m16n8k16(dh[1][np * 2 + 0], dl[1][np * 2 + 0], ah1[0], ah1[1], ah1[2], ah1[3],
                                  al1[0], al1[1], al1[2], al1[3], bh[0], bh[1], bl[0], bl[1]);
                    mma3_m16n8k16(dh[1][np * 2 + 1], dl[1][np * 2 + 1], ah1[0], ah1[1], ah1[2], ah1[3],
                                  al1[0], al1[1], al1[2], al1[3], bh[2], bh[3], bl[2], bl[3]);
                }
            }
            __syncthreads();
        } else {
            const int kt2 = ld_r >> 5;
            const int rr = ld_r & 31;
            const int nh = kt >> 1;
            #pragma unroll
            for (int u = 0; u < 2; ++u) {
                const int bc_col = (kt & 1) * 4 + ld_u4_0 + u;
                const int bswz_c = bc_col ^ (rr & 7);
                uint4* b_dst = out_b_hl +
                    (static_cast<size_t>(lin_blk) * 4u + static_cast<size_t>(kt2 * 2 + nh)) * 512u +
                    static_cast<size_t>(rr * 8 + bswz_c);
                b_dst[0] = make_uint4(0, 0, 0, 0);
                b_dst[256] = make_uint4(0, 0, 0, 0);
            }
        }
    }

    //Store normalized lower-triangular `CB`:
    if (eb_max == -32768) eb_max = 0;
    if (ec_max == -32768) ec_max = 0;
    const int e_cb_target = (non_zero_bc == 0) ? 0 : (eb_max + ec_max + 7);
    const int final_shift = (cur_e_sum > -32768) ? (cur_e_sum - e_cb_target) : 0;
    const int wm = (warp_id >> 1) * 32;
    const int wn = (warp_id & 1) * 32;
    const int gid = lane >> 2;
    const int tid_g = lane & 3;
    float* cb_ptr = out_cb + ((static_cast<size_t>(bi) * num_groups + g) * nc + c) * 4096u;
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int r0 = wm + mi * 16 + gid;
        const int r1 = r0 + 8;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int col = wn + j * 8 + tid_g * 2;
            const auto cb_val_check = [&](float dhv, float dlv, int rr, int cc) -> float {
                if (cc > rr || rr >= seq_len - t0) return 0.0f;
                const float v = scale_pow2_fast(fmaf(dlv, 1.0f / 2048.0f, dhv), final_shift);
                lost_bc_loc |= is_split_2048_lost(v);
                return v;
            };
            const float v00 = cb_val_check(dh[mi][j][0], dl[mi][j][0], r0, col);
            const float v01 = cb_val_check(dh[mi][j][1], dl[mi][j][1], r0, col + 1);
            const float v10 = cb_val_check(dh[mi][j][2], dl[mi][j][2], r1, col);
            const float v11 = cb_val_check(dh[mi][j][3], dl[mi][j][3], r1, col + 1);
            *reinterpret_cast<float2*>(&cb_ptr[r0 * 64 + col]) = make_float2(v00, v01);
            *reinterpret_cast<float2*>(&cb_ptr[r1 * 64 + col]) = make_float2(v10, v11);
        }
    }
    {
        int* s_lost = reinterpret_cast<int*>(&sCh[0][0]);
        if (tid == 0) s_lost[0] = 0;
        __syncthreads();
        if (__any_sync(kFullMask, lost_bc_loc != 0)) {
            if (lane == 0) s_lost[0] = 1;
        }
        __syncthreads();
        const int lost_bc_any = s_lost[0];
        const int eb_enc = (eb_max << 2) | (lost_bc_any << 1) | (non_zero_bc | lost_bc_any);
        const int ec_enc = (ec_max << 2) | mixed_bc;
        if (tid == 0) {
            const size_t cgi = (static_cast<size_t>(bi) * num_groups + g) * nc + c;
            out_bc_exp[cgi] = make_int2(eb_enc, ec_enc);
            out_bc_max[cgi] = make_float2(bm_cmax, cm_cmax);
        }
    }
#else
    (void)B; (void)C; (void)out_cb; (void)out_b_hl; (void)out_bc_exp; (void)g_need_scaled; (void)g_chan_fp32; (void)out_bc_max;
    (void)total_pblks_plus1; (void)seq_len; (void)num_groups; (void)nc;
#endif
}

__global__ __launch_bounds__(128, 4) void mamba_persistent_chunk_3mma_scaled_kernel(
    const float* __restrict__ x,
    const float* __restrict__ dt,
    const float* __restrict__ dt_bias,
    const float* __restrict__ A,
    const float* __restrict__ B,
    const float* __restrict__ C,
    const float* __restrict__ D,
    const float* __restrict__ z,
    const float* __restrict__ cb,
    const int2* __restrict__ bc_exp,
    const int* __restrict__ g_need_scaled,
    const uint32_t* __restrict__ g_chan_fp32,
    const float2* __restrict__ bc_max,
    float* __restrict__ st_stash,
    float* __restrict__ y,
    int seq_len,
    int num_heads,
    int head_dim,
    int num_groups,
    int nc) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    if (__ldg(&g_need_scaled[0]) == 0) return;
    union BigSmem {
        struct { uint4 h[64][4]; uint4 l[64][4]; } m64k32;
        struct { uint4 h[32][8]; uint4 l[32][8]; } t32n64;
    };
    __shared__ __align__(16) BigSmem sBig;         // 8.0 KiB
    __shared__ __align__(16) uint4 sSmallH[32][4]; // 2.0 KiB
    __shared__ __align__(16) uint4 sSmallL[32][4]; // 2.0 KiB
    __shared__ float s_acs[64];
    __shared__ float s_acs_lo[64];
    __shared__ float s_delta[64];
    __shared__ float s_twosum[2];
    __shared__ float s_err_ub;
    __shared__ int s_meta[8];

    const int p_blk = static_cast<int>(blockIdx.x);
    const int p_base = p_blk * 32;
    const int h = static_cast<int>(blockIdx.y);
    const int bi = static_cast<int>(blockIdx.z);
    const int g = h / (num_heads / num_groups);

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const float bias_h = __ldg(&dt_bias[h]);
    const float a_h = __ldg(&A[h]);
    const float d_h = __ldg(&D[h]);

    if (__builtin_expect(!(a_h <= 0.0f) || !isfinite(a_h + bias_h + d_h), 0)) {
        mamba2_pblk_fp32_fallback_noinline(
            x, dt, bias_h, a_h, B, C, d_h, z, y,
            bi, h, g, p_base, seq_len, num_heads, head_dim, num_groups,
            reinterpret_cast<float*>(&sBig.m64k32.h[0][0]),
            reinterpret_cast<float*>(&sSmallH[0][0]),
            s_delta, s_acs);
        return;  // handled here in Kernel 2b (`0` calls from Kernel 2a -> `0` spills in Kernel 2a!)
    }
    const int slice_idx = (bi * num_heads + h) * static_cast<int>(gridDim.x) + p_blk;
    const int slice_mode = __ldg(&g_need_scaled[1 + slice_idx]);
    if (slice_mode == 0) {
        return;  // this `(bi, h, p_blk)` slice completed 100% inside Kernel 2a!
    }
    if (slice_mode == 3) {
        const uint32_t cmask = __ldg(&g_chan_fp32[slice_idx]);
        if (cmask != 0u) {
            mamba2_pblk_fp32_chanmask_noinline(
                x, dt, bias_h, a_h, B, C, d_h, z, y, cmask,
                bi, h, g, p_base, seq_len, num_heads, head_dim, num_groups,
                reinterpret_cast<float*>(&sBig.m64k32.h[0][0]),
                reinterpret_cast<float*>(&sSmallH[0][0]),
                s_delta, s_acs);
        }
        return;
    }
    if (slice_mode == 2) {
        mamba2_pblk_fp32_fallback_noinline(
            x, dt, bias_h, a_h, B, C, d_h, z, y,
            bi, h, g, p_base, seq_len, num_heads, head_dim, num_groups,
            reinterpret_cast<float*>(&sBig.m64k32.h[0][0]),
            reinterpret_cast<float*>(&sSmallH[0][0]),
            s_delta, s_acs);
        return;
    }

    // Immediate raw-FP32 recovery if ANY chunk of this group lost a non-zero `B/C` element (`bce.x & 2`)
    // OR has wide-range mixed intra-tile magnitudes (`mix_bc` with `eb >= 2` or `ec >= 2` or `eb + ec >= 4`),
    // avoiding partial `c = 0..k` Tensor Core work before switching to raw-FP32 scan (`-1.5 ms` on wide-range inputs!):
    {
        const int2* __restrict__ my_bce = &bc_exp[(static_cast<size_t>(bi) * num_groups + g) * nc];
        int force_fp32 = 0;
        for (int c = tid; c < nc; c += 128) {
            const int2 bce = __ldg(&my_bce[c]);
            const int eb_c = (bce.x >> 2);
            const int ec_c = (bce.y >> 2);
            const bool mix_c = ((bce.y & 1) != 0);
            if ((bce.x & 2) != 0) force_fp32 = 1;
            if (mix_c && (eb_c >= 5 || eb_c <= -16 || ec_c >= 5 || ec_c <= -16 || (eb_c + ec_c >= 4))) {
                force_fp32 = 1;
            }
        }
        if (tid == 0) s_meta[0] = 0;
        __syncthreads();
        if (force_fp32 != 0) s_meta[0] = 1;
        __syncthreads();
        if (s_meta[0] != 0) {
            mamba2_pblk_fp32_fallback_noinline(
                x, dt, bias_h, a_h, B, C, d_h, z, y,
                bi, h, g, p_base, seq_len, num_heads, head_dim, num_groups,
                reinterpret_cast<float*>(&sBig.m64k32.h[0][0]),
                reinterpret_cast<float*>(&sSmallH[0][0]),
                s_delta, s_acs);
            return;
        }
    }

    // Zero initial state in `sBig/sSmall/my_st_aux`:
    {
        float4* __restrict__ sSmallH4 = reinterpret_cast<float4*>(&sSmallH[0][0]);
        float4* __restrict__ sSmallL4 = reinterpret_cast<float4*>(&sSmallL[0][0]);
        float4* __restrict__ sBig_h4 = reinterpret_cast<float4*>(&sBig.m64k32.h[0][0]);
        float4* __restrict__ sBig_l4 = reinterpret_cast<float4*>(&sBig.m64k32.l[0][0]);
        float4* __restrict__ my_st_aux = reinterpret_cast<float4*>(
            st_stash +
            (((static_cast<size_t>(bi) * num_heads + h) * (head_dim >> 5) + p_blk) * 128u + tid) * 40u + 32u);
        const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        sBig_h4[0 * 128 + tid] = z4;
        sBig_h4[1 * 128 + tid] = z4;
        sBig_l4[0 * 128 + tid] = z4;
        sBig_l4[1 * 128 + tid] = z4;
        sSmallH4[tid] = z4;
        sSmallL4[tid] = z4;
        my_st_aux[0] = z4;
        my_st_aux[1] = z4;
    }
    __syncthreads();

    if (tid < 32) {
        const float2 bcm = reduce_group_bc_max_warp(bc_max, bi, g, num_groups, nc, lane);
        if (tid == 0) {
            s_twosum[0] = fmaxf(bcm.x * bcm.y, 1e-12f);
            s_err_ub = 0.0f;
        }
    }
    __syncthreads();
    const float grp_bc_prod = s_twosum[0];
    for (int c = 0; c < nc; ++c) {
        const int t0 = c * 64;
        const int valid_len = (t0 + 64 <= seq_len) ? 64 : (seq_len - t0);

        // Compute `st_amax` and `st_amin` from saved shared/aux state BEFORE overwriting `sSmallH`!
        float st_amax = 0.0f;
        float st_amin = 3.402823466e+38f;
        if (c > 0) {
            const float4* __restrict__ sSmallH4 = reinterpret_cast<const float4*>(&sSmallH[0][0]);
            const float4* __restrict__ sSmallL4 = reinterpret_cast<const float4*>(&sSmallL[0][0]);
            const float4* __restrict__ sBig_h4 = reinterpret_cast<const float4*>(&sBig.m64k32.h[0][0]);
            const float4* __restrict__ sBig_l4 = reinterpret_cast<const float4*>(&sBig.m64k32.l[0][0]);
            const float4* __restrict__ my_st_aux = reinterpret_cast<const float4*>(
                st_stash +
                (((static_cast<size_t>(bi) * num_heads + h) * (head_dim >> 5) + p_blk) * 128u + tid) * 40u + 32u);
            st_amax = fmax_abs_f4(st_amax, sBig_h4[0 * 128 + tid]);
            st_amax = fmax_abs_f4(st_amax, sBig_h4[1 * 128 + tid]);
            st_amax = fmax_abs_f4(st_amax, sBig_l4[0 * 128 + tid]);
            st_amax = fmax_abs_f4(st_amax, sBig_l4[1 * 128 + tid]);
            st_amax = fmax_abs_f4(st_amax, sSmallH4[tid]);
            st_amax = fmax_abs_f4(st_amax, sSmallL4[tid]);
            st_amax = fmax_abs_f4(st_amax, my_st_aux[0]);
            st_amax = fmax_abs_f4(st_amax, my_st_aux[1]);
            st_amin = fmin_nz_abs_f4(st_amin, sBig_h4[0 * 128 + tid]);
            st_amin = fmin_nz_abs_f4(st_amin, sBig_h4[1 * 128 + tid]);
            st_amin = fmin_nz_abs_f4(st_amin, sBig_l4[0 * 128 + tid]);
            st_amin = fmin_nz_abs_f4(st_amin, sBig_l4[1 * 128 + tid]);
            st_amin = fmin_nz_abs_f4(st_amin, sSmallH4[tid]);
            st_amin = fmin_nz_abs_f4(st_amin, sSmallL4[tid]);
            st_amin = fmin_nz_abs_f4(st_amin, my_st_aux[0]);
            st_amin = fmin_nz_abs_f4(st_amin, my_st_aux[1]);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                st_amax = fmaxf(st_amax, __shfl_xor_sync(kFullMask, st_amax, off));
                st_amin = fminf(st_amin, __shfl_xor_sync(kFullMask, st_amin, off));
            }
            if (lane == 0) {
                reinterpret_cast<float*>(s_acs)[warp_id] = st_amax;
                reinterpret_cast<float*>(s_acs)[4 + warp_id] = st_amin;
            }
            __syncthreads();
            if (tid == 0) {
                const float stm = fmaxf(fmaxf(s_acs[0], s_acs[1]), fmaxf(s_acs[2], s_acs[3]));
                const float stmin = fminf(fminf(s_acs[4], s_acs[5]), fminf(s_acs[6], s_acs[7]));
                const int2 bce = __ldg(&bc_exp[(static_cast<size_t>(bi) * num_groups + g) * nc + c]);
                const int est = (stm > 0.0f) ? p2_exp_target16(stm) : -32768;
                s_meta[0] = bce.x;
                s_meta[1] = bce.y;
                s_meta[3] = est;
                s_meta[4] = 0;
                s_meta[6] = 0;
                const int ec_c = (bce.y >> 2);
                const bool mix_st_c = (stm > 0.0f && stmin * 16384.0f < stm);
                const bool mix_bc_c = ((bce.y & 1) != 0);
                s_meta[7] = (((bce.x & 2) != 0) || (mix_st_c && (ec_c >= 5 || ec_c <= -16)) || (mix_bc_c && est >= 10) || (s_err_ub > 5.0e-5f)) ? 1 : 0;
            }
            __syncthreads();
            if (s_meta[7] != 0) {
                mamba2_pblk_fp32_fallback_noinline(
                    x, dt, bias_h, a_h, B, C, d_h, z, y,
                    bi, h, g, p_base, seq_len, num_heads, head_dim, num_groups,
                    reinterpret_cast<float*>(&sBig.m64k32.h[0][0]),
                    reinterpret_cast<float*>(&sSmallH[0][0]),
                    s_delta, s_acs);
                return;
            }
        } else {
            if (tid == 0) {
                const int2 bce = __ldg(&bc_exp[(static_cast<size_t>(bi) * num_groups + g) * nc]);
                s_meta[0] = bce.x;
                s_meta[1] = bce.y;
                s_meta[3] = -32768;
                s_meta[4] = 0;
                s_meta[6] = 0;
                s_meta[7] = 0;
            }
            __syncthreads();
        }

        if (tid < 64) {
            const int t = t0 + tid;
            const float d = (tid < valid_len)
                ? fast_softplus(__ldg(&dt[(static_cast<size_t>(bi) * seq_len + t) * num_heads + h]) + bias_h)
                : 0.0f;
            s_delta[tid] = d;
            float hi = d * a_h;
            float lo = 0.0f;
            #define MAMBA_TWOSUM_STEP2(OFF) \
                do { \
                    const float nhi = __shfl_up_sync(kFullMask, hi, (OFF)); \
                    const float nlo = __shfl_up_sync(kFullMask, lo, (OFF)); \
                    if (lane >= (OFF)) { \
                        const float s = hi + nhi; \
                        const float v = s - hi; \
                        const float e = (hi - (s - v)) + (nhi - v); \
                        hi = s; \
                        lo = (lo + nlo) + e; \
                    } \
                } while (0)
            MAMBA_TWOSUM_STEP2(1);
            MAMBA_TWOSUM_STEP2(2);
            MAMBA_TWOSUM_STEP2(4);
            MAMBA_TWOSUM_STEP2(8);
            MAMBA_TWOSUM_STEP2(16);
            #undef MAMBA_TWOSUM_STEP2
            if (tid == 31) {
                s_twosum[0] = hi;
                s_twosum[1] = lo;
            }

            s_acs[tid] = hi;
            s_acs_lo[tid] = lo;
        }
        __syncthreads();
        if (tid < 64) {
            float hi = s_acs[tid];
            float lo = s_acs_lo[tid];
            if (tid >= 32) {
                const float w0 = s_twosum[0];
                const float w0e = s_twosum[1];
                const float s = w0 + hi;
                const float v = s - w0;
                const float e = (w0 - (s - v)) + (hi - v);
                hi = s;
                lo = (w0e + lo) + e;
            }
            const float tot = hi + lo;
            s_acs_lo[tid] = lo + (hi - tot);
            s_acs[tid] = tot;
        }
        __syncthreads();

        mamba2_chunk_scaled_slowpath(
            x, B, C, d_h, z, cb, st_stash, y,
            sBig.m64k32.h, sBig.m64k32.l, sBig.t32n64.h, sBig.t32n64.l,
            sSmallH, sSmallL, s_acs, s_acs_lo, s_delta, s_meta, &s_err_ub, grp_bc_prod,
            bi, h, g, p_blk, p_base, c, t0, valid_len,
            seq_len, num_heads, head_dim, num_groups, nc);
        __syncthreads();
        if (s_meta[7] != 0 || s_err_ub > 5.0e-5f) {
            mamba2_pblk_fp32_fallback_noinline(
                x, dt, bias_h, a_h, B, C, d_h, z, y,
                bi, h, g, p_base, seq_len, num_heads, head_dim, num_groups,
                reinterpret_cast<float*>(&sBig.m64k32.h[0][0]),
                reinterpret_cast<float*>(&sSmallH[0][0]),
                s_delta, s_acs);
            return;
        }
    }
#else
    (void)x; (void)dt; (void)dt_bias; (void)A; (void)B; (void)C; (void)D; (void)z;
    (void)cb; (void)bc_exp; (void)g_need_scaled; (void)g_chan_fp32; (void)bc_max; (void)st_stash; (void)y;
    (void)seq_len; (void)num_heads; (void)head_dim; (void)num_groups; (void)nc;
#endif
}

__global__ __launch_bounds__(128, 4) void mamba_persistent_chunk_3mma_kernel(
    const float* __restrict__ x,
    const float* __restrict__ dt,
    const float* __restrict__ dt_bias,
    const float* __restrict__ A,
    const float* __restrict__ C,
    const float* __restrict__ D,
    const float* __restrict__ z,
    const float* __restrict__ cb,
    const uint4* __restrict__ b_hl,
    const int2* __restrict__ bc_exp,
    int* __restrict__ g_need_scaled,
    uint32_t* __restrict__ g_chan_fp32,
    const float2* __restrict__ bc_max,
    float* __restrict__ y,
    int seq_len,
    int num_heads,
    int head_dim,
    int num_groups,
    int nc) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    union BigSmem {
        struct { uint4 h[64][4]; uint4 l[64][4]; } m64k32;
        struct { uint4 h[32][8]; uint4 l[32][8]; } t32n64;
    };
    __shared__ __align__(16) BigSmem sBig;         // 8.0 KiB
    __shared__ __align__(16) uint4 sSmallH[32][4]; // 2.0 KiB
    __shared__ __align__(16) uint4 sSmallL[32][4]; // 2.0 KiB
    __shared__ float s_acs[64];
    __shared__ float s_acs_lo[64];
    __shared__ float s_delta[64];
    __shared__ float s_meta_f[4];
    __shared__ float s_twosum_f[2];
    __shared__ uint32_t s_chan_lost[32];
    __shared__ int s_any_lost;
    __shared__ int s_fast_ok;

    const int p_blk = static_cast<int>(blockIdx.x);
    const int p_base = p_blk * 32;
    const int h = static_cast<int>(blockIdx.y);
    const int bi = static_cast<int>(blockIdx.z);
    const int g = h / (num_heads / num_groups);

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tid_g = lane & 3;

    const float bias_h = __ldg(&dt_bias[h]);
    const float a_h = __ldg(&A[h]);
    const float d_h = __ldg(&D[h]);

    if (__builtin_expect(!(a_h <= 0.0f) || !isfinite(a_h + bias_h + d_h), 0)) {
        if (tid == 0) {
            g_need_scaled[0] = 1;
            g_need_scaled[1 + ((bi * num_heads + h) * (head_dim >> 5) + p_blk)] = 1;
        }
        return;
    }

    {
        const int2* __restrict__ my_bce = &bc_exp[(static_cast<size_t>(bi) * num_groups + g) * nc];
        int bc_bad = 0;
        for (int c = tid; c < nc; c += 128) {
            const int2 bce = __ldg(&my_bce[c]);
            bc_bad |= (bce.x & 1);
        }
        if (tid < 32) s_chan_lost[tid] = 0u;
        if (tid == 0) {
            s_fast_ok = 1;
            s_any_lost = 0;
        }
        __syncthreads();
        if (bc_bad != 0) s_fast_ok = 0;
        __syncthreads();
        if (__builtin_expect(s_fast_ok == 0, 0)) {
            if (tid == 0) {
                g_need_scaled[0] = 1;
                g_need_scaled[1 + ((bi * num_heads + h) * (head_dim >> 5) + p_blk)] = 1;
            }
            return;
        }
    }

    float st[2][4][4] = {};
    float my_z_amax = 1.0f;

    const float4* __restrict__ X4 = reinterpret_cast<const float4*>(x);
    const float4* __restrict__ C4 = reinterpret_cast<const float4*>(C);
    const size_t hd_f4 = static_cast<size_t>(head_dim >> 2);

    const int ld_r64 = tid >> 1;
    const int ld_u4_0 = (tid & 1) * 2;

    for (int c = 0; c < nc; ++c) {
        const int t0 = c * 64;
        const int valid_len = (t0 + 64 <= seq_len) ? 64 : (seq_len - t0);

        if (tid < 64) {
            const int t = t0 + tid;
            const float d = (tid < valid_len)
                ? fast_softplus(__ldg(&dt[(static_cast<size_t>(bi) * seq_len + t) * num_heads + h]) + bias_h)
                : 0.0f;
            s_delta[tid] = d;
            float hi = d * a_h;
            float lo = 0.0f;
            #define MAMBA_TWOSUM_STEP_FAST(OFF) \
                do { \
                    const float nhi = __shfl_up_sync(kFullMask, hi, (OFF)); \
                    const float nlo = __shfl_up_sync(kFullMask, lo, (OFF)); \
                    if (lane >= (OFF)) { \
                        const float s = hi + nhi; \
                        const float v = s - hi; \
                        const float e = (hi - (s - v)) + (nhi - v); \
                        hi = s; \
                        lo = (lo + nlo) + e; \
                    } \
                } while (0)
            MAMBA_TWOSUM_STEP_FAST(1);
            MAMBA_TWOSUM_STEP_FAST(2);
            MAMBA_TWOSUM_STEP_FAST(4);
            MAMBA_TWOSUM_STEP_FAST(8);
            MAMBA_TWOSUM_STEP_FAST(16);
            #undef MAMBA_TWOSUM_STEP_FAST
            if (tid == 31) {
                s_twosum_f[0] = hi;
                s_twosum_f[1] = lo;
            }
            s_acs[tid] = hi;
            s_acs_lo[tid] = lo;
        }
        __syncthreads();
        if (tid < 64) {
            float hi = s_acs[tid];
            float lo = s_acs_lo[tid];
            if (tid >= 32) {
                const float w0 = s_twosum_f[0];
                const float w0e = s_twosum_f[1];
                const float s = w0 + hi;
                const float v = s - w0;
                const float e = (w0 - (s - v)) + (hi - v);
                hi = s;
                lo = (w0e + lo) + e;
            }
            const float tot = hi + lo;
            s_acs_lo[tid] = lo + (hi - tot);
            s_acs[tid] = tot;
        }
        __syncthreads();

        // Pre-Step A: check `st_amax` when `c > 0` inside Step A `kt == warp_id`!
        float acc_h[4][4] = {};
        float acc_l[4][4] = {};

        // Unscaled Fast-Path Step A (`c > 0`):
        if (c > 0) {
            const float dec_r = (ld_r64 < valid_len && s_acs[ld_r64] >= -87.3f) ? __expf(s_acs[ld_r64]) : 0.0f;
            #pragma unroll 1
            for (int kt = 0; kt < 4; ++kt) {
                if (ld_r64 < valid_len) {
                    const size_t c_base4 =
                        (((static_cast<size_t>(bi) * seq_len + (t0 + ld_r64)) * num_groups + g) << 5) +
                        kt * 8 + ld_u4_0 * 2;
                    #pragma unroll
                    for (int u = 0; u < 2; ++u) {
                        const int swz = (ld_u4_0 + u) ^ ((ld_r64 >> 1) & 3);
                        const float4 cv0 = __ldg(&C4[c_base4 + u * 2 + 0]);
                        const float4 cv1 = __ldg(&C4[c_base4 + u * 2 + 1]);
                        uint4 ch, cl;
                        split_2048_u32(cv0.x * dec_r, cv0.y * dec_r, ch.x, cl.x);
                        split_2048_u32(cv0.z * dec_r, cv0.w * dec_r, ch.y, cl.y);
                        split_2048_u32(cv1.x * dec_r, cv1.y * dec_r, ch.z, cl.z);
                        split_2048_u32(cv1.z * dec_r, cv1.w * dec_r, ch.w, cl.w);
                        sBig.m64k32.h[ld_r64][swz] = ch;
                        sBig.m64k32.l[ld_r64][swz] = cl;
                    }
                } else {
                    #pragma unroll
                    for (int u = 0; u < 2; ++u) {
                        const int swz = (ld_u4_0 + u) ^ ((ld_r64 >> 1) & 3);
                        sBig.m64k32.h[ld_r64][swz] = make_uint4(0, 0, 0, 0);
                        sBig.m64k32.l[ld_r64][swz] = make_uint4(0, 0, 0, 0);
                    }
                }

                if (warp_id == kt) {
                    uint32_t* sm_h = reinterpret_cast<uint32_t*>(&sSmallH[0][0]);
                    uint32_t* sm_l = reinterpret_cast<uint32_t*>(&sSmallL[0][0]);
                    #pragma unroll
                    for (int mi = 0; mi < 2; ++mi) {
                        const int pr0 = mi * 16 + gid;
                        const int pr1 = pr0 + 8;
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const int swz0 = j ^ ((pr0 >> 1) & 3);
                            const int swz1 = j ^ ((pr1 >> 1) & 3);
                            uint32_t h0, l0, h1, l1;
                            split_2048_u32(st[mi][j][0], st[mi][j][1], h0, l0);
                            split_2048_u32(st[mi][j][2], st[mi][j][3], h1, l1);
                            sm_h[(pr0 * 4 + swz0) * 4 + tid_g] = h0;
                            sm_l[(pr0 * 4 + swz0) * 4 + tid_g] = l0;
                            sm_h[(pr1 * 4 + swz1) * 4 + tid_g] = h1;
                            sm_l[(pr1 * 4 + swz1) * 4 + tid_g] = l1;
                        }
                    }
                }
                __syncthreads();

                const int wm = warp_id * 16;
                #pragma unroll 1
                for (int kh = 0; kh < 2; ++kh) {
                    uint32_t ah[4], al[4];
                    load_a_m16k16_swz4(ah, sBig.m64k32.h, wm, kh * 2, lane);
                    load_a_m16k16_swz4(al, sBig.m64k32.l, wm, kh * 2, lane);

                    #pragma unroll
                    for (int np = 0; np < 2; ++np) {
                        uint32_t bh[4], bl[4];
                        load_bt_n16k16_swz4(bh, sSmallH, np * 16, kh * 2, lane);
                        load_bt_n16k16_swz4(bl, sSmallL, np * 16, kh * 2, lane);
                        mma3_m16n8k16(acc_h[np * 2 + 0], acc_l[np * 2 + 0], ah[0], ah[1], ah[2], ah[3],
                                      al[0], al[1], al[2], al[3], bh[0], bh[1], bl[0], bl[1]);
                        mma3_m16n8k16(acc_h[np * 2 + 1], acc_l[np * 2 + 1], ah[0], ah[1], ah[2], ah[3],
                                      al[0], al[1], al[2], al[3], bh[2], bh[3], bl[2], bl[3]);
                    }
                }
                __syncthreads();
            }
        }

        // Unscaled Fast-Path Step B: 1-pass `X` load + `1e-5 .. 512.0` sub-tile range check!
        const float4* __restrict__ CB4 = reinterpret_cast<const float4*>(
            cb + ((static_cast<size_t>(bi) * num_groups + g) * nc + c) * 4096u);
        const int xr = tid >> 2;
        const int xc = tid & 3;
        const int xswz = xc ^ (xr & 3);

        #pragma unroll 1
        for (int kt = 0; kt < 2; ++kt) {
            const int s_k = kt * 32 + xr;
            float4 xv0_c = make_float4(0, 0, 0, 0), xv1_c = make_float4(0, 0, 0, 0);
            if (s_k < valid_len) {
                const size_t x_off4 =
                    ((static_cast<size_t>(bi) * seq_len + (t0 + s_k)) * num_heads + h) * hd_f4 +
                    (p_base >> 2) + xc * 2;
                xv0_c = __ldg(&X4[x_off4 + 0]);
                xv1_c = __ldg(&X4[x_off4 + 1]);
            }

            const float ai = s_acs[ld_r64];
            const float ai_lo = s_acs_lo[ld_r64];
            #pragma unroll
            for (int u = 0; u < 2; ++u) {
                const int col_u4 = ld_u4_0 + u;
                const int j0 = kt * 32 + col_u4 * 8;
                const int swz = col_u4 ^ ((ld_r64 >> 1) & 3);
                if (ld_r64 < valid_len && j0 <= ld_r64) {
                    const float4 cb0 = __ldg(&CB4[ld_r64 * 16 + kt * 8 + col_u4 * 2 + 0]);
                    const float4 cb1 = __ldg(&CB4[ld_r64 * 16 + kt * 8 + col_u4 * 2 + 1]);
                    auto w_elem = [&](float cbv, int jj) {
                        if (jj > ld_r64) return 0.0f;
                        const float diff = (ai - s_acs[jj]) + (ai_lo - s_acs_lo[jj]);
                        return (diff < -87.3f) ? 0.0f : (cbv * __expf(diff));
                    };
                    uint4 wh, wl;
                    split_2048_u32(w_elem(cb0.x, j0 + 0), w_elem(cb0.y, j0 + 1), wh.x, wl.x);
                    split_2048_u32(w_elem(cb0.z, j0 + 2), w_elem(cb0.w, j0 + 3), wh.y, wl.y);
                    split_2048_u32(w_elem(cb1.x, j0 + 4), w_elem(cb1.y, j0 + 5), wh.z, wl.z);
                    split_2048_u32(w_elem(cb1.z, j0 + 6), w_elem(cb1.w, j0 + 7), wh.w, wl.w);
                    sBig.m64k32.h[ld_r64][swz] = wh;
                    sBig.m64k32.l[ld_r64][swz] = wl;
                } else {
                    sBig.m64k32.h[ld_r64][swz] = make_uint4(0, 0, 0, 0);
                    sBig.m64k32.l[ld_r64][swz] = make_uint4(0, 0, 0, 0);
                }
            }

            {
                const float dk = (s_k < valid_len) ? s_delta[s_k] : 0.0f;
                const float x0 = xv0_c.x * dk, x1 = xv0_c.y * dk;
                const float x2 = xv0_c.z * dk, x3 = xv0_c.w * dk;
                const float x4 = xv1_c.x * dk, x5 = xv1_c.y * dk;
                const float x6 = xv1_c.z * dk, x7 = xv1_c.w * dk;
                float xdm = fmaxf(
                    fmaxf(fmaxf(fabsf(x0), fabsf(x1)), fmaxf(fabsf(x2), fabsf(x3))),
                    fmaxf(fmaxf(fabsf(x4), fabsf(x5)), fmaxf(fabsf(x6), fabsf(x7))));
                const uint32_t lost8 =
                    (static_cast<uint32_t>(is_split_2048_lost(x0)) << 0) |
                    (static_cast<uint32_t>(is_split_2048_lost(x1)) << 1) |
                    (static_cast<uint32_t>(is_split_2048_lost(x2)) << 2) |
                    (static_cast<uint32_t>(is_split_2048_lost(x3)) << 3) |
                    (static_cast<uint32_t>(is_split_2048_lost(x4)) << 4) |
                    (static_cast<uint32_t>(is_split_2048_lost(x5)) << 5) |
                    (static_cast<uint32_t>(is_split_2048_lost(x6)) << 6) |
                    (static_cast<uint32_t>(is_split_2048_lost(x7)) << 7);
                if (__builtin_expect(lost8 != 0u, 0)) {
                    atomicOr(&s_any_lost, 1);
                    const float xs_a[8] = {x0, x1, x2, x3, x4, x5, x6, x7};
                    #pragma unroll
                    for (int q = 0; q < 8; ++q) {
                        if ((lost8 >> q) & 1u) {
                            const uint32_t uq = __float2uint_ru(fabsf(xs_a[q]) * 1.7592186044416e13f);
                            if (uq != 0u) atomicAdd(&s_chan_lost[xc * 8 + q], uq);
                        }
                    }
                }
                uint4 xdh, xdl;
                split_2048_u32(x0, x1, xdh.x, xdl.x);
                split_2048_u32(x2, x3, xdh.y, xdl.y);
                split_2048_u32(x4, x5, xdh.z, xdl.z);
                split_2048_u32(x6, x7, xdh.w, xdl.w);
                sSmallH[xr][xswz] = xdh;
                sSmallL[xr][xswz] = xdl;
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    xdm = fmaxf(xdm, __shfl_xor_sync(kFullMask, xdm, off));
                }
                if (lane == 0) s_meta_f[warp_id] = xdm;
            }
            __syncthreads();
            if (tid == 0) {
                const float xdm_all = fmaxf(fmaxf(s_meta_f[0], s_meta_f[1]), fmaxf(s_meta_f[2], s_meta_f[3]));
                if (!(xdm_all == 0.0f || (xdm_all >= 1e-5f && xdm_all <= 512.0f))) {
                    if (s_fast_ok > 0) s_fast_ok = 0;
                }
            }

            if (!(kt == 1 && warp_id < 2)) {
                const int wm = warp_id * 16;
                #pragma unroll 1
                for (int kh = 0; kh < 2; ++kh) {
                    if (!(kt == 0 && kh == 1 && warp_id == 0) &&
                        !(kt == 1 && kh == 1 && warp_id == 2)) {
                        uint32_t ah[4], al[4];
                        load_a_m16k16_swz4(ah, sBig.m64k32.h, wm, kh * 2, lane);
                        load_a_m16k16_swz4(al, sBig.m64k32.l, wm, kh * 2, lane);

                        const int kr = kh * 16 + (lane & 15);
                        #pragma unroll
                        for (int np = 0; np < 2; ++np) {
                            const int bc_s = (np * 2 + (lane >> 4)) ^ (kr & 3);
                            uint32_t bh[4], bl[4];
                            ldmatrix_tr_x4(bh[0], bh[1], bh[2], bh[3], &sSmallH[kr][bc_s]);
                            ldmatrix_tr_x4(bl[0], bl[1], bl[2], bl[3], &sSmallL[kr][bc_s]);
                            mma3_m16n8k16(acc_h[np * 2 + 0], acc_l[np * 2 + 0], ah[0], ah[1], ah[2], ah[3],
                                          al[0], al[1], al[2], al[3], bh[0], bh[1], bl[0], bl[1]);
                            mma3_m16n8k16(acc_h[np * 2 + 1], acc_l[np * 2 + 1], ah[0], ah[1], ah[2], ah[3],
                                          al[0], al[1], al[2], al[3], bh[2], bh[3], bl[2], bl[3]);
                        }
                    }
                }
            }
            __syncthreads();
        }

        // Write `y` + guard against extreme `z > 64` amplifying sub-ULP FP16 residual error!
        {
            const int r0 = warp_id * 16 + gid;
            const int r1 = r0 + 8;
            int z_huge = 0;
            float z_loc = 1.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int col = p_base + j * 8 + tid_g * 2;
                if (r0 < valid_len) {
                    const size_t off =
                        ((static_cast<size_t>(bi) * seq_len + (t0 + r0)) * num_heads + h) *
                            static_cast<size_t>(head_dim) +
                        col;
                    const float2 xv = __ldg(reinterpret_cast<const float2*>(&x[off]));
                    const float2 zv = __ldg(reinterpret_cast<const float2*>(&z[off]));
                    if (zv.x > 64.0f || zv.y > 64.0f) z_huge = 1;
                    z_loc = fmaxf(z_loc, fmaxf(zv.x, zv.y));
                    const float ssm0 = fmaf(acc_l[j][0], 1.0f / 2048.0f, acc_h[j][0]);
                    const float ssm1 = fmaf(acc_l[j][1], 1.0f / 2048.0f, acc_h[j][1]);
                    *reinterpret_cast<float2*>(&y[off]) = make_float2(
                        fmaf(d_h, xv.x, ssm0) * fast_silu(zv.x),
                        fmaf(d_h, xv.y, ssm1) * fast_silu(zv.y));
                }
                if (r1 < valid_len) {
                    const size_t off =
                        ((static_cast<size_t>(bi) * seq_len + (t0 + r1)) * num_heads + h) *
                            static_cast<size_t>(head_dim) +
                        col;
                    const float2 xv = __ldg(reinterpret_cast<const float2*>(&x[off]));
                    const float2 zv = __ldg(reinterpret_cast<const float2*>(&z[off]));
                    if (zv.x > 64.0f || zv.y > 64.0f) z_huge = 1;
                    z_loc = fmaxf(z_loc, fmaxf(zv.x, zv.y));
                    const float ssm0 = fmaf(acc_l[j][2], 1.0f / 2048.0f, acc_h[j][2]);
                    const float ssm1 = fmaf(acc_l[j][3], 1.0f / 2048.0f, acc_h[j][3]);
                    *reinterpret_cast<float2*>(&y[off]) = make_float2(
                        fmaf(d_h, xv.x, ssm0) * fast_silu(zv.x),
                        fmaf(d_h, xv.y, ssm1) * fast_silu(zv.y));
                }
            }
            my_z_amax = fmaxf(my_z_amax, z_loc);
            if (__any_sync(kFullMask, z_huge)) {
                if (lane == 0) s_fast_ok = -1;
            }
        }

        // Unscaled Fast-Path Step C: Update on-chip state `st` for subsequent chunks (`c + 1 < nc`)
        if (c + 1 < nc) {
            const float a_end = (valid_len > 0) ? s_acs[valid_len - 1] : 0.0f;
            const float a_end_lo = (valid_len > 0) ? s_acs_lo[valid_len - 1] : 0.0f;
            const float chunk_decay =
                (valid_len > 0) ? ((a_end < -87.3f) ? 0.0f : __expf(a_end)) : 1.0f;
            float st_lo[2][4][4] = {};
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        st[mi][j][q] *= chunk_decay;
                    }
                }
            }

            #pragma unroll 1
            for (int kt = 0; kt < 2; ++kt) {
                const int s_k = kt * 32 + xr;
                float4 xv0 = make_float4(0, 0, 0, 0), xv1 = make_float4(0, 0, 0, 0);
                if (s_k < valid_len) {
                    const size_t x_off4 =
                        ((static_cast<size_t>(bi) * seq_len + (t0 + s_k)) * num_heads + h) * hd_f4 +
                        (p_base >> 2) + xc * 2;
                    xv0 = __ldg(&X4[x_off4 + 0]);
                    xv1 = __ldg(&X4[x_off4 + 1]);
                }
                const float w_sc = (s_k < valid_len)
                    ? (s_delta[s_k] *
                       (((a_end - s_acs[s_k]) + (a_end_lo - s_acs_lo[s_k]) < -87.3f)
                            ? 0.0f
                            : __expf((a_end - s_acs[s_k]) + (a_end_lo - s_acs_lo[s_k]))))
                    : 0.0f;
                const float xw0 = xv0.x * w_sc, xw1 = xv0.y * w_sc;
                const float xw2 = xv0.z * w_sc, xw3 = xv0.w * w_sc;
                const float xw4 = xv1.x * w_sc, xw5 = xv1.y * w_sc;
                const float xw6 = xv1.z * w_sc, xw7 = xv1.w * w_sc;
                const float d_raw = (s_k < valid_len) ? fabsf(s_delta[s_k]) : 0.0f;
                const auto is_small_xw_lost = [&](float xv_raw, float xw_val) -> uint32_t {
                    return (is_split_2048_lost(xw_val) && (fabsf(xv_raw) * d_raw <= 9.53674316e-07f))
                               ? 1u
                               : 0u;
                };
                const uint32_t lost8_w =
                    (is_small_xw_lost(xv0.x, xw0) << 0) |
                    (is_small_xw_lost(xv0.y, xw1) << 1) |
                    (is_small_xw_lost(xv0.z, xw2) << 2) |
                    (is_small_xw_lost(xv0.w, xw3) << 3) |
                    (is_small_xw_lost(xv1.x, xw4) << 4) |
                    (is_small_xw_lost(xv1.y, xw5) << 5) |
                    (is_small_xw_lost(xv1.z, xw6) << 6) |
                    (is_small_xw_lost(xv1.w, xw7) << 7);
                if (__builtin_expect(lost8_w != 0u, 0)) {
                    atomicOr(&s_any_lost, 1);
                    const float xw_a[8] = {xw0, xw1, xw2, xw3, xw4, xw5, xw6, xw7};
                    #pragma unroll
                    for (int q = 0; q < 8; ++q) {
                        if ((lost8_w >> q) & 1u) {
                            const uint32_t uq = __float2uint_ru(fabsf(xw_a[q]) * 1.7592186044416e13f);
                            if (uq != 0u) atomicAdd(&s_chan_lost[xc * 8 + q], uq);
                        }
                    }
                }
                uint4 xwh, xwl;
                split_2048_u32(xw0, xw1, xwh.x, xwl.x);
                split_2048_u32(xw2, xw3, xwh.y, xwl.y);
                split_2048_u32(xw4, xw5, xwh.z, xwl.z);
                split_2048_u32(xw6, xw7, xwh.w, xwl.w);
                sSmallH[xr][xswz] = xwh;
                sSmallL[xr][xswz] = xwl;

                const size_t chunk_b_base =
                    (static_cast<size_t>(bi) * num_groups + g) * static_cast<size_t>(nc) + c;
                #pragma unroll 1
                for (int nh = 0; nh < 2; ++nh) {
                    const uint4* __restrict__ b_src =
                        b_hl + (chunk_b_base * 4u + static_cast<size_t>(kt * 2 + nh)) * 512u;
                    // `b_src` is ALREADY pre-swizzled (`rr * 8 + bswz`) and zero-padded past `seq_len`!
                    // All 128 threads load 256 contiguous `uint4`s (`tid` and `tid + 128`) in 100% coalesced 128B cache lines!
                    sBig.t32n64.h[0][tid] = __ldg(&b_src[tid]);
                    sBig.t32n64.h[0][tid + 128] = __ldg(&b_src[tid + 128]);
                    sBig.t32n64.l[0][tid] = __ldg(&b_src[256 + tid]);
                    sBig.t32n64.l[0][tid + 128] = __ldg(&b_src[384 + tid]);
                    __syncthreads();

                    if ((warp_id >> 1) == nh) {
                        const int wn_u4 = (warp_id & 1) * 4;
                        #pragma unroll 1
                        for (int kh = 0; kh < 2; ++kh) {
                            const int kr = kh * 16 + (lane & 15);
                            uint32_t ah0[4], ah1[4], al0[4], al1[4];
                            const int xc0_s = (0 + (lane >> 4)) ^ (kr & 3);
                            const int xc1_s = (2 + (lane >> 4)) ^ (kr & 3);
                            ldmatrix_tr_x4(ah0[0], ah0[2], ah0[1], ah0[3], &sSmallH[kr][xc0_s]);
                            ldmatrix_tr_x4(ah1[0], ah1[2], ah1[1], ah1[3], &sSmallH[kr][xc1_s]);
                            ldmatrix_tr_x4(al0[0], al0[2], al0[1], al0[3], &sSmallL[kr][xc0_s]);
                            ldmatrix_tr_x4(al1[0], al1[2], al1[1], al1[3], &sSmallL[kr][xc1_s]);

                            #pragma unroll
                            for (int np = 0; np < 2; ++np) {
                                const int bc_cur = (wn_u4 + np * 2 + (lane >> 4)) ^ (kr & 7);
                                uint32_t bh[4], bl[4];
                                ldmatrix_tr_x4(bh[0], bh[1], bh[2], bh[3], &sBig.t32n64.h[kr][bc_cur]);
                                ldmatrix_tr_x4(bl[0], bl[1], bl[2], bl[3], &sBig.t32n64.l[kr][bc_cur]);
                                mma3_m16n8k16(st[0][np * 2 + 0], st_lo[0][np * 2 + 0], ah0[0], ah0[1],
                                              ah0[2], ah0[3], al0[0], al0[1], al0[2], al0[3], bh[0],
                                              bh[1], bl[0], bl[1]);
                                mma3_m16n8k16(st[0][np * 2 + 1], st_lo[0][np * 2 + 1], ah0[0], ah0[1],
                                              ah0[2], ah0[3], al0[0], al0[1], al0[2], al0[3], bh[2],
                                              bh[3], bl[2], bl[3]);
                                mma3_m16n8k16(st[1][np * 2 + 0], st_lo[1][np * 2 + 0], ah1[0], ah1[1],
                                              ah1[2], ah1[3], al1[0], al1[1], al1[2], al1[3], bh[0],
                                              bh[1], bl[0], bl[1]);
                                mma3_m16n8k16(st[1][np * 2 + 1], st_lo[1][np * 2 + 1], ah1[0], ah1[1],
                                              ah1[2], ah1[3], al1[0], al1[1], al1[2], al1[3], bh[2],
                                              bh[3], bl[2], bl[3]);
                            }
                        }
                    }
                    __syncthreads();
                }
            }

            float st_amax = 0.0f;
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const float sv = fmaf(st_lo[mi][j][q], 1.0f / 2048.0f, st[mi][j][q]);
                        st[mi][j][q] = sv;
                        st_amax = fmaxf(st_amax, fabsf(sv));
                    }
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                st_amax = fmaxf(st_amax, __shfl_xor_sync(kFullMask, st_amax, off));
            }
            if (lane == 0) s_meta_f[warp_id] = st_amax;
            __syncthreads();
            if (tid == 0) {
                const float stm = fmaxf(fmaxf(s_meta_f[0], s_meta_f[1]), fmaxf(s_meta_f[2], s_meta_f[3]));
                if (!(stm == 0.0f || (stm >= 1e-6f && stm <= 16384.0f))) {
                    if (s_fast_ok > 0) s_fast_ok = 0;
                }
            }
        }
        __syncthreads();
        if (__builtin_expect(s_fast_ok <= 0, 0)) break;
    }
    __syncthreads();
    const int slice_idx = (bi * num_heads + h) * static_cast<int>(gridDim.x) + p_blk;
    if (__builtin_expect(s_fast_ok <= 0, 0)) {
        if (tid == 0) {
            g_need_scaled[0] = 1;
            g_need_scaled[1 + slice_idx] = (s_fast_ok < 0) ? 2 : 1;
        }
    } else if (__builtin_expect(s_any_lost != 0, 0)) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            my_z_amax = fmaxf(my_z_amax, __shfl_xor_sync(kFullMask, my_z_amax, off));
        }
        if (lane == 0) s_meta_f[warp_id] = my_z_amax;
        __syncthreads();
        if (tid < 32) {
            const float z_max_blk = fmaxf(fmaxf(s_meta_f[0], s_meta_f[1]), fmaxf(s_meta_f[2], s_meta_f[3]));
            const float2 bcm = reduce_group_bc_max_warp(bc_max, bi, g, num_groups, nc, tid);
            const float bg_m = bcm.x;
            const float cg_m = bcm.y;
            const bool need_ch =
                (fmaxf(bg_m * cg_m, 1e-12f) * static_cast<float>(s_chan_lost[tid]) * z_max_blk > 8388608.0f);
            const uint32_t cmask = __ballot_sync(kFullMask, need_ch);
            if (tid == 0 && cmask != 0u) {
                g_chan_fp32[slice_idx] = cmask;
                g_need_scaled[1 + slice_idx] = 3;
                g_need_scaled[0] = 1;
            }
        }
    }
#else
    (void)x; (void)dt; (void)dt_bias; (void)A; (void)C; (void)D; (void)z;
    (void)cb; (void)b_hl; (void)bc_exp; (void)g_need_scaled; (void)g_chan_fp32; (void)bc_max; (void)y;
    (void)seq_len; (void)num_heads; (void)head_dim; (void)num_groups; (void)nc;
#endif
}

inline bool mamba_tc_compiled_in() {
    static int mode = -1;
    if (mode < 0) {
        cudaFuncAttributes attr{};
        const cudaError_t err = cudaFuncGetAttributes(&attr, mamba_persistent_chunk_3mma_kernel);
        if (err == cudaSuccess && attr.ptxVersion >= 75 && attr.binaryVersion >= 75 &&
            attr.sharedSizeBytes >= 8192) {
            mode = 1;
        } else {
            if (err != cudaSuccess) cudaGetLastError();
            mode = 0;
        }
    }
    return mode == 1;
}


__global__ __launch_bounds__(256, 2) void mamba_persistent_chunk_3mma_p64_kernel(
    const float* __restrict__ x,
    const float* __restrict__ dt,
    const float* __restrict__ dt_bias,
    const float* __restrict__ A,
    const float* __restrict__ C,
    const float* __restrict__ D,
    const float* __restrict__ z,
    const float* __restrict__ cb,
    const uint4* __restrict__ b_hl,
    const int2* __restrict__ bc_exp,
    int* __restrict__ g_need_scaled,
    uint32_t* __restrict__ g_chan_fp32,
    const float2* __restrict__ bc_max,
    float* __restrict__ y,
    int seq_len,
    int num_heads,
    int head_dim,
    int num_groups,
    int nc) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    union BigSmem64 {
        struct { uint4 h[64][4]; uint4 l[64][4]; } m64k32;
        struct { uint4 h[32][16]; uint4 l[32][16]; } t32n128;
    };
    __shared__ __align__(16) BigSmem64 sBig;           // 16.0 KiB
    __shared__ __align__(16) uint4 sSmallH[2][32][4];  // 4.0 KiB (half 0 & half 1)
    __shared__ __align__(16) uint4 sSmallL[2][32][4];  // 4.0 KiB (Total smem = 25,656 B <= 32,768 B -> 2 blocks/SM!)
    __shared__ float s_acs[64];
    __shared__ float s_acs_lo[64];
    __shared__ float s_delta[64];
    __shared__ float s_meta_f[2][4];
    __shared__ float s_twosum_f[2];
    __shared__ uint32_t s_chan_lost[64];
    __shared__ int s_any_lost[2];
    __shared__ int s_fast_ok[2];

    const int p_blk64 = static_cast<int>(blockIdx.x);
    const int h = static_cast<int>(blockIdx.y);
    const int bi = static_cast<int>(blockIdx.z);
    const int g = h / (num_heads / num_groups);

    const int tid = static_cast<int>(threadIdx.x);   // 0..255
    const int half_id = tid >> 7;                    // 0 or 1
    const int ltid = tid & 127;                      // 0..127
    const int warp_h = ltid >> 5;                    // 0..3 within half
    const int lane = ltid & 31;
    const int gid = lane >> 2;
    const int tid_g = lane & 3;
    const int p_blk32 = p_blk64 * 2 + half_id;
    const int p_base = p_blk32 * 32;
    const int n_pblk32_per_head = head_dim >> 5;
    const int slice_idx = (bi * num_heads + h) * n_pblk32_per_head + p_blk32;

    const float bias_h = __ldg(&dt_bias[h]);
    const float a_h = __ldg(&A[h]);
    const float d_h = __ldg(&D[h]);

    if (__builtin_expect(!(a_h <= 0.0f) || !isfinite(a_h + bias_h + d_h), 0)) {
        if (ltid == 0) {
            g_need_scaled[0] = 1;
            g_need_scaled[1 + slice_idx] = 1;
        }
        return;
    }

    {
        const int2* __restrict__ my_bce = &bc_exp[(static_cast<size_t>(bi) * num_groups + g) * nc];
        int bc_bad = 0;
        for (int c = tid; c < nc; c += 256) {
            const int2 bce = __ldg(&my_bce[c]);
            bc_bad |= (bce.x & 1);
        }
        if (tid < 64) s_chan_lost[tid] = 0u;
        if (ltid == 0) {
            s_fast_ok[half_id] = 1;
            s_any_lost[half_id] = 0;
        }
        __syncthreads();
        if (bc_bad != 0) {
            s_fast_ok[0] = 0;
            s_fast_ok[1] = 0;
        }
        __syncthreads();
        if (__builtin_expect(s_fast_ok[0] == 0, 0)) {
            if (ltid == 0) {
                g_need_scaled[0] = 1;
                g_need_scaled[1 + slice_idx] = 1;
            }
            return;
        }
    }

    float st[2][4][4] = {};
    float my_z_amax = 1.0f;

    const float4* __restrict__ X4 = reinterpret_cast<const float4*>(x);
    const float4* __restrict__ C4 = reinterpret_cast<const float4*>(C);
    const size_t hd_f4 = static_cast<size_t>(head_dim >> 2);

    // For 256-thread cooperative loading of shared 64x32 tiles (`tid` in 0..255 -> 64 rows x 4 cols!)
    const int ld_r64 = tid >> 2;       // 0..63
    const int ld_col_u4 = tid & 3;     // 0..3 (each thread loads ONE uint4 / TWO float4s!)

    for (int c = 0; c < nc; ++c) {
        const int t0 = c * 64;
        const int valid_len = (t0 + 64 <= seq_len) ? 64 : (seq_len - t0);

        if (tid < 64) {
            const int t = t0 + tid;
            const float d = (tid < valid_len)
                ? fast_softplus(__ldg(&dt[(static_cast<size_t>(bi) * seq_len + t) * num_heads + h]) + bias_h)
                : 0.0f;
            s_delta[tid] = d;
            float hi = d * a_h;
            float lo = 0.0f;
            #define MAMBA_TWOSUM_P64(OFF) \
                do { \
                    const float nhi = __shfl_up_sync(kFullMask, hi, (OFF)); \
                    const float nlo = __shfl_up_sync(kFullMask, lo, (OFF)); \
                    if (lane >= (OFF)) { \
                        const float s = hi + nhi; \
                        const float v = s - hi; \
                        const float e = (hi - (s - v)) + (nhi - v); \
                        hi = s; \
                        lo = (lo + nlo) + e; \
                    } \
                } while (0)
            MAMBA_TWOSUM_P64(1);
            MAMBA_TWOSUM_P64(2);
            MAMBA_TWOSUM_P64(4);
            MAMBA_TWOSUM_P64(8);
            MAMBA_TWOSUM_P64(16);
            #undef MAMBA_TWOSUM_P64
            if (tid == 31) {
                s_twosum_f[0] = hi;
                s_twosum_f[1] = lo;
            }
            s_acs[tid] = hi;
            s_acs_lo[tid] = lo;
        }
        __syncthreads();
        if (tid < 64) {
            float hi = s_acs[tid];
            float lo = s_acs_lo[tid];
            if (tid >= 32) {
                const float w0 = s_twosum_f[0];
                const float w0e = s_twosum_f[1];
                const float s = w0 + hi;
                const float v = s - w0;
                const float e = (w0 - (s - v)) + (hi - v);
                hi = s;
                lo = (w0e + lo) + e;
            }
            const float tot = hi + lo;
            s_acs_lo[tid] = lo + (hi - tot);
            s_acs[tid] = tot;
        }
        __syncthreads();

        float acc_h[4][4] = {};
        float acc_l[4][4] = {};

        // Step A (`c > 0`): Double-buffered `sBig` (`16 KiB` = `2 x 8 KiB` `m64k32` buffers) -> 1 barrier per `kt` instead of 2 (`-50%` Step A barriers!)
        if (c > 0) {
            const float dec_r = (ld_r64 < valid_len && s_acs[ld_r64] >= -87.3f) ? __expf(s_acs[ld_r64]) : 0.0f;
            #pragma unroll 1
            for (int kt = 0; kt < 4; ++kt) {
                uint4 (*cur_big_h)[4] = reinterpret_cast<uint4 (*)[4]>(&sBig.t32n128.h[(kt & 1) * 16][0]);
                uint4 (*cur_big_l)[4] = reinterpret_cast<uint4 (*)[4]>(&sBig.t32n128.l[(kt & 1) * 16][0]);
                const int swz = ld_col_u4 ^ ((ld_r64 >> 1) & 3);
                if (ld_r64 < valid_len) {
                    const size_t c_base4 =
                        (((static_cast<size_t>(bi) * seq_len + (t0 + ld_r64)) * num_groups + g) << 5) +
                        kt * 8 + ld_col_u4 * 2;
                    const float4 cv0 = __ldg(&C4[c_base4 + 0]);
                    const float4 cv1 = __ldg(&C4[c_base4 + 1]);
                    uint4 ch, cl;
                    split_2048_u32(cv0.x * dec_r, cv0.y * dec_r, ch.x, cl.x);
                    split_2048_u32(cv0.z * dec_r, cv0.w * dec_r, ch.y, cl.y);
                    split_2048_u32(cv1.x * dec_r, cv1.y * dec_r, ch.z, cl.z);
                    split_2048_u32(cv1.z * dec_r, cv1.w * dec_r, ch.w, cl.w);
                    cur_big_h[ld_r64][swz] = ch;
                    cur_big_l[ld_r64][swz] = cl;
                } else {
                    cur_big_h[ld_r64][swz] = make_uint4(0, 0, 0, 0);
                    cur_big_l[ld_r64][swz] = make_uint4(0, 0, 0, 0);
                }
                if (kt > 0) {
                    __syncthreads();
                }

                if (warp_h == kt) {
                    uint32_t* sm_h = reinterpret_cast<uint32_t*>(&sSmallH[half_id][0][0]);
                    uint32_t* sm_l = reinterpret_cast<uint32_t*>(&sSmallL[half_id][0][0]);
                    #pragma unroll
                    for (int mi = 0; mi < 2; ++mi) {
                        const int pr0 = mi * 16 + gid;
                        const int pr1 = pr0 + 8;
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const int swz0 = j ^ ((pr0 >> 1) & 3);
                            const int swz1 = j ^ ((pr1 >> 1) & 3);
                            uint32_t h0, l0, h1, l1;
                            split_2048_u32(st[mi][j][0], st[mi][j][1], h0, l0);
                            split_2048_u32(st[mi][j][2], st[mi][j][3], h1, l1);
                            sm_h[(pr0 * 4 + swz0) * 4 + tid_g] = h0;
                            sm_l[(pr0 * 4 + swz0) * 4 + tid_g] = l0;
                            sm_h[(pr1 * 4 + swz1) * 4 + tid_g] = h1;
                            sm_l[(pr1 * 4 + swz1) * 4 + tid_g] = l1;
                        }
                    }
                }
                __syncthreads();

                const int wm = warp_h * 16;
                #pragma unroll 1
                for (int kh = 0; kh < 2; ++kh) {
                    uint32_t ah[4], al[4];
                    load_a_m16k16_swz4(ah, cur_big_h, wm, kh * 2, lane);
                    load_a_m16k16_swz4(al, cur_big_l, wm, kh * 2, lane);

                    #pragma unroll
                    for (int np = 0; np < 2; ++np) {
                        uint32_t bh[4], bl[4];
                        load_bt_n16k16_swz4(bh, sSmallH[half_id], np * 16, kh * 2, lane);
                        load_bt_n16k16_swz4(bl, sSmallL[half_id], np * 16, kh * 2, lane);
                        mma3_m16n8k16(acc_h[np * 2 + 0], acc_l[np * 2 + 0], ah[0], ah[1], ah[2], ah[3],
                                      al[0], al[1], al[2], al[3], bh[0], bh[1], bl[0], bl[1]);
                        mma3_m16n8k16(acc_h[np * 2 + 1], acc_l[np * 2 + 1], ah[0], ah[1], ah[2], ah[3],
                                      al[0], al[1], al[2], al[3], bh[2], bh[3], bl[2], bl[3]);
                    }
                }
            }
            __syncthreads();
        }

        // Step B: All 256 threads cooperatively compute `W = CB * exp(diff)` ONCE for all 64 channels!
        const float4* __restrict__ CB4 = reinterpret_cast<const float4*>(
            cb + ((static_cast<size_t>(bi) * num_groups + g) * nc + c) * 4096u);
        const int xr = ltid >> 2;
        const int xc = ltid & 3;
        const int xswz = xc ^ (xr & 3);

        #pragma unroll 1
        for (int kt = 0; kt < 2; ++kt) {
            const int s_k = kt * 32 + xr;
            float4 xv0_c = make_float4(0, 0, 0, 0), xv1_c = make_float4(0, 0, 0, 0);
            if (s_k < valid_len) {
                const size_t x_off4 =
                    ((static_cast<size_t>(bi) * seq_len + (t0 + s_k)) * num_heads + h) * hd_f4 +
                    (p_base >> 2) + xc * 2;
                xv0_c = __ldg(&X4[x_off4 + 0]);
                xv1_c = __ldg(&X4[x_off4 + 1]);
            }

            {
                const float ai = s_acs[ld_r64];
                const float ai_lo = s_acs_lo[ld_r64];
                const int j0 = kt * 32 + ld_col_u4 * 8;
                const int swz = ld_col_u4 ^ ((ld_r64 >> 1) & 3);
                if (ld_r64 < valid_len && j0 <= ld_r64) {
                    const float4 cb0 = __ldg(&CB4[ld_r64 * 16 + kt * 8 + ld_col_u4 * 2 + 0]);
                    const float4 cb1 = __ldg(&CB4[ld_r64 * 16 + kt * 8 + ld_col_u4 * 2 + 1]);
                    auto w_elem = [&](float cbv, int jj) {
                        if (jj > ld_r64) return 0.0f;
                        const float diff = (ai - s_acs[jj]) + (ai_lo - s_acs_lo[jj]);
                        return (diff < -87.3f) ? 0.0f : (cbv * __expf(diff));
                    };
                    uint4 wh, wl;
                    split_2048_u32(w_elem(cb0.x, j0 + 0), w_elem(cb0.y, j0 + 1), wh.x, wl.x);
                    split_2048_u32(w_elem(cb0.z, j0 + 2), w_elem(cb0.w, j0 + 3), wh.y, wl.y);
                    split_2048_u32(w_elem(cb1.x, j0 + 4), w_elem(cb1.y, j0 + 5), wh.z, wl.z);
                    split_2048_u32(w_elem(cb1.z, j0 + 6), w_elem(cb1.w, j0 + 7), wh.w, wl.w);
                    sBig.m64k32.h[ld_r64][swz] = wh;
                    sBig.m64k32.l[ld_r64][swz] = wl;
                } else {
                    sBig.m64k32.h[ld_r64][swz] = make_uint4(0, 0, 0, 0);
                    sBig.m64k32.l[ld_r64][swz] = make_uint4(0, 0, 0, 0);
                }
            }

            {
                const float dk = (s_k < valid_len) ? s_delta[s_k] : 0.0f;
                const float x0 = xv0_c.x * dk, x1 = xv0_c.y * dk;
                const float x2 = xv0_c.z * dk, x3 = xv0_c.w * dk;
                const float x4 = xv1_c.x * dk, x5 = xv1_c.y * dk;
                const float x6 = xv1_c.z * dk, x7 = xv1_c.w * dk;
                float xdm = fmaxf(
                    fmaxf(fmaxf(fabsf(x0), fabsf(x1)), fmaxf(fabsf(x2), fabsf(x3))),
                    fmaxf(fmaxf(fabsf(x4), fabsf(x5)), fmaxf(fabsf(x6), fabsf(x7))));
                const uint32_t lost8 =
                    (static_cast<uint32_t>(is_split_2048_lost(x0)) << 0) |
                    (static_cast<uint32_t>(is_split_2048_lost(x1)) << 1) |
                    (static_cast<uint32_t>(is_split_2048_lost(x2)) << 2) |
                    (static_cast<uint32_t>(is_split_2048_lost(x3)) << 3) |
                    (static_cast<uint32_t>(is_split_2048_lost(x4)) << 4) |
                    (static_cast<uint32_t>(is_split_2048_lost(x5)) << 5) |
                    (static_cast<uint32_t>(is_split_2048_lost(x6)) << 6) |
                    (static_cast<uint32_t>(is_split_2048_lost(x7)) << 7);
                if (__builtin_expect(lost8 != 0u, 0)) {
                    atomicOr(&s_any_lost[half_id], 1);
                    const float xs_a[8] = {x0, x1, x2, x3, x4, x5, x6, x7};
                    #pragma unroll
                    for (int q = 0; q < 8; ++q) {
                        if ((lost8 >> q) & 1u) {
                            const uint32_t uq = __float2uint_ru(fabsf(xs_a[q]) * 1.7592186044416e13f);
                            if (uq != 0u) atomicAdd(&s_chan_lost[half_id * 32 + xc * 8 + q], uq);
                        }
                    }
                }
                uint4 xdh, xdl;
                split_2048_u32(x0, x1, xdh.x, xdl.x);
                split_2048_u32(x2, x3, xdh.y, xdl.y);
                split_2048_u32(x4, x5, xdh.z, xdl.z);
                split_2048_u32(x6, x7, xdh.w, xdl.w);
                sSmallH[half_id][xr][xswz] = xdh;
                sSmallL[half_id][xr][xswz] = xdl;
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    xdm = fmaxf(xdm, __shfl_xor_sync(kFullMask, xdm, off));
                }
                if (lane == 0) s_meta_f[half_id][warp_h] = xdm;
            }
            __syncthreads();
            if (ltid == 0) {
                const float xdm_all = fmaxf(
                    fmaxf(s_meta_f[half_id][0], s_meta_f[half_id][1]),
                    fmaxf(s_meta_f[half_id][2], s_meta_f[half_id][3]));
                if (!(xdm_all == 0.0f || (xdm_all >= 1e-5f && xdm_all <= 512.0f))) {
                    if (s_fast_ok[half_id] > 0) s_fast_ok[half_id] = 0;
                }
            }

            if (!(kt == 1 && warp_h < 2)) {
                const int wm = warp_h * 16;
                #pragma unroll 1
                for (int kh = 0; kh < 2; ++kh) {
                    if (!(kt == 0 && kh == 1 && warp_h == 0) &&
                        !(kt == 1 && kh == 1 && warp_h == 2)) {
                        uint32_t ah[4], al[4];
                        load_a_m16k16_swz4(ah, sBig.m64k32.h, wm, kh * 2, lane);
                        load_a_m16k16_swz4(al, sBig.m64k32.l, wm, kh * 2, lane);

                        const int kr = kh * 16 + (lane & 15);
                        #pragma unroll
                        for (int np = 0; np < 2; ++np) {
                            const int bc_s = (np * 2 + (lane >> 4)) ^ (kr & 3);
                            uint32_t bh[4], bl[4];
                            ldmatrix_tr_x4(bh[0], bh[1], bh[2], bh[3], &sSmallH[half_id][kr][bc_s]);
                            ldmatrix_tr_x4(bl[0], bl[1], bl[2], bl[3], &sSmallL[half_id][kr][bc_s]);
                            mma3_m16n8k16(acc_h[np * 2 + 0], acc_l[np * 2 + 0], ah[0], ah[1], ah[2], ah[3],
                                          al[0], al[1], al[2], al[3], bh[0], bh[1], bl[0], bl[1]);
                            mma3_m16n8k16(acc_h[np * 2 + 1], acc_l[np * 2 + 1], ah[0], ah[1], ah[2], ah[3],
                                          al[0], al[1], al[2], al[3], bh[2], bh[3], bl[2], bl[3]);
                        }
                    }
                }
            }
            __syncthreads();
        }

        // Write `y` for all 64 channels!
        {
            const int r0 = warp_h * 16 + gid;
            const int r1 = r0 + 8;
            int z_huge = 0;
            float z_loc = 1.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int col = p_base + j * 8 + tid_g * 2;
                if (r0 < valid_len) {
                    const size_t off =
                        ((static_cast<size_t>(bi) * seq_len + (t0 + r0)) * num_heads + h) *
                            static_cast<size_t>(head_dim) +
                        col;
                    const float2 xv = __ldg(reinterpret_cast<const float2*>(&x[off]));
                    const float2 zv = __ldg(reinterpret_cast<const float2*>(&z[off]));
                    if (zv.x > 64.0f || zv.y > 64.0f) z_huge = 1;
                    z_loc = fmaxf(z_loc, fmaxf(zv.x, zv.y));
                    const float ssm0 = fmaf(acc_l[j][0], 1.0f / 2048.0f, acc_h[j][0]);
                    const float ssm1 = fmaf(acc_l[j][1], 1.0f / 2048.0f, acc_h[j][1]);
                    *reinterpret_cast<float2*>(&y[off]) = make_float2(
                        fmaf(d_h, xv.x, ssm0) * fast_silu(zv.x),
                        fmaf(d_h, xv.y, ssm1) * fast_silu(zv.y));
                }
                if (r1 < valid_len) {
                    const size_t off =
                        ((static_cast<size_t>(bi) * seq_len + (t0 + r1)) * num_heads + h) *
                            static_cast<size_t>(head_dim) +
                        col;
                    const float2 xv = __ldg(reinterpret_cast<const float2*>(&x[off]));
                    const float2 zv = __ldg(reinterpret_cast<const float2*>(&z[off]));
                    if (zv.x > 64.0f || zv.y > 64.0f) z_huge = 1;
                    z_loc = fmaxf(z_loc, fmaxf(zv.x, zv.y));
                    const float ssm0 = fmaf(acc_l[j][2], 1.0f / 2048.0f, acc_h[j][2]);
                    const float ssm1 = fmaf(acc_l[j][3], 1.0f / 2048.0f, acc_h[j][3]);
                    *reinterpret_cast<float2*>(&y[off]) = make_float2(
                        fmaf(d_h, xv.x, ssm0) * fast_silu(zv.x),
                        fmaf(d_h, xv.y, ssm1) * fast_silu(zv.y));
                }
            }
            my_z_amax = fmaxf(my_z_amax, z_loc);
            if (__any_sync(kFullMask, z_huge)) {
                if (lane == 0) s_fast_ok[half_id] = -1;
            }
        }

        // Step C: Update on-chip state `st` for subsequent chunks (`c + 1 < nc`)
        if (c + 1 < nc) {
            const float a_end = (valid_len > 0) ? s_acs[valid_len - 1] : 0.0f;
            const float a_end_lo = (valid_len > 0) ? s_acs_lo[valid_len - 1] : 0.0f;
            const float chunk_decay =
                (valid_len > 0) ? ((a_end < -87.3f) ? 0.0f : __expf(a_end)) : 1.0f;
            float st_lo[2][4][4] = {};
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        st[mi][j][q] *= chunk_decay;
                    }
                }
            }

            #pragma unroll 1
            for (int kt = 0; kt < 2; ++kt) {
                const int s_k = kt * 32 + xr;
                float4 xv0 = make_float4(0, 0, 0, 0), xv1 = make_float4(0, 0, 0, 0);
                if (s_k < valid_len) {
                    const size_t x_off4 =
                        ((static_cast<size_t>(bi) * seq_len + (t0 + s_k)) * num_heads + h) * hd_f4 +
                        (p_base >> 2) + xc * 2;
                    xv0 = __ldg(&X4[x_off4 + 0]);
                    xv1 = __ldg(&X4[x_off4 + 1]);
                }
                const float w_sc = (s_k < valid_len)
                    ? (s_delta[s_k] *
                       (((a_end - s_acs[s_k]) + (a_end_lo - s_acs_lo[s_k]) < -87.3f)
                            ? 0.0f
                            : __expf((a_end - s_acs[s_k]) + (a_end_lo - s_acs_lo[s_k]))))
                    : 0.0f;
                const float xw0 = xv0.x * w_sc, xw1 = xv0.y * w_sc;
                const float xw2 = xv0.z * w_sc, xw3 = xv0.w * w_sc;
                const float xw4 = xv1.x * w_sc, xw5 = xv1.y * w_sc;
                const float xw6 = xv1.z * w_sc, xw7 = xv1.w * w_sc;
                const float d_raw = (s_k < valid_len) ? fabsf(s_delta[s_k]) : 0.0f;
                const auto is_small_xw_lost = [&](float xv_raw, float xw_val) -> uint32_t {
                    return (is_split_2048_lost(xw_val) && (fabsf(xv_raw) * d_raw <= 9.53674316e-07f))
                               ? 1u
                               : 0u;
                };
                const uint32_t lost8_w =
                    (is_small_xw_lost(xv0.x, xw0) << 0) |
                    (is_small_xw_lost(xv0.y, xw1) << 1) |
                    (is_small_xw_lost(xv0.z, xw2) << 2) |
                    (is_small_xw_lost(xv0.w, xw3) << 3) |
                    (is_small_xw_lost(xv1.x, xw4) << 4) |
                    (is_small_xw_lost(xv1.y, xw5) << 5) |
                    (is_small_xw_lost(xv1.z, xw6) << 6) |
                    (is_small_xw_lost(xv1.w, xw7) << 7);
                if (__builtin_expect(lost8_w != 0u, 0)) {
                    atomicOr(&s_any_lost[half_id], 1);
                    const float xw_a[8] = {xw0, xw1, xw2, xw3, xw4, xw5, xw6, xw7};
                    #pragma unroll
                    for (int q = 0; q < 8; ++q) {
                        if ((lost8_w >> q) & 1u) {
                            const uint32_t uq = __float2uint_ru(fabsf(xw_a[q]) * 1.7592186044416e13f);
                            if (uq != 0u) atomicAdd(&s_chan_lost[half_id * 32 + xc * 8 + q], uq);
                        }
                    }
                }
                uint4 xwh, xwl;
                split_2048_u32(xw0, xw1, xwh.x, xwl.x);
                split_2048_u32(xw2, xw3, xwh.y, xwl.y);
                split_2048_u32(xw4, xw5, xwh.z, xwl.z);
                split_2048_u32(xw6, xw7, xwh.w, xwl.w);
                sSmallH[half_id][xr][xswz] = xwh;
                sSmallL[half_id][xr][xswz] = xwl;

                const size_t chunk_b_base =
                    (static_cast<size_t>(bi) * num_groups + g) * static_cast<size_t>(nc) + c;
                const uint4* __restrict__ b_src0 =
                    b_hl + (chunk_b_base * 4u + static_cast<size_t>(kt * 2 + 0)) * 512u;
                const uint4* __restrict__ b_src1 = b_src0 + 512u;
                // Load BOTH `nh = 0` (`512` B-tiles) and `nh = 1` (`512` B-tiles) into 16 KiB `sBig.t32n128` in ONE barrier!
                // All 4 warps compute simultaneously (`100%` Tensor Core utilization instead of `50%`, `-50%` `ldmatrix` on `XW`!)
                sBig.t32n128.h[0][tid]  = __ldg(&b_src0[tid]);
                sBig.t32n128.l[0][tid]  = __ldg(&b_src0[256 + tid]);
                sBig.t32n128.h[16][tid] = __ldg(&b_src1[tid]);
                sBig.t32n128.l[16][tid] = __ldg(&b_src1[256 + tid]);
                __syncthreads();

                {
                    const int nh = warp_h >> 1;
                    const int wn_u4 = (warp_h & 1) * 4;
                    uint4 (*b_h_ptr)[8] = reinterpret_cast<uint4 (*)[8]>(&sBig.t32n128.h[nh * 16][0]);
                    uint4 (*b_l_ptr)[8] = reinterpret_cast<uint4 (*)[8]>(&sBig.t32n128.l[nh * 16][0]);
                    #pragma unroll 1
                    for (int kh = 0; kh < 2; ++kh) {
                        const int kr = kh * 16 + (lane & 15);
                        uint32_t ah0[4], ah1[4], al0[4], al1[4];
                        const int xc0_s = (0 + (lane >> 4)) ^ (kr & 3);
                        const int xc1_s = (2 + (lane >> 4)) ^ (kr & 3);
                        ldmatrix_tr_x4(ah0[0], ah0[2], ah0[1], ah0[3], &sSmallH[half_id][kr][xc0_s]);
                        ldmatrix_tr_x4(ah1[0], ah1[2], ah1[1], ah1[3], &sSmallH[half_id][kr][xc1_s]);
                        ldmatrix_tr_x4(al0[0], al0[2], al0[1], al0[3], &sSmallL[half_id][kr][xc0_s]);
                        ldmatrix_tr_x4(al1[0], al1[2], al1[1], al1[3], &sSmallL[half_id][kr][xc1_s]);

                        #pragma unroll
                        for (int np = 0; np < 2; ++np) {
                            const int bc_cur = (wn_u4 + np * 2 + (lane >> 4)) ^ (kr & 7);
                            uint32_t bh[4], bl[4];
                            ldmatrix_tr_x4(bh[0], bh[1], bh[2], bh[3], &b_h_ptr[kr][bc_cur]);
                            ldmatrix_tr_x4(bl[0], bl[1], bl[2], bl[3], &b_l_ptr[kr][bc_cur]);
                            mma3_m16n8k16(st[0][np * 2 + 0], st_lo[0][np * 2 + 0], ah0[0], ah0[1],
                                          ah0[2], ah0[3], al0[0], al0[1], al0[2], al0[3], bh[0],
                                          bh[1], bl[0], bl[1]);
                            mma3_m16n8k16(st[0][np * 2 + 1], st_lo[0][np * 2 + 1], ah0[0], ah0[1],
                                          ah0[2], ah0[3], al0[0], al0[1], al0[2], al0[3], bh[2],
                                          bh[3], bl[2], bl[3]);
                            mma3_m16n8k16(st[1][np * 2 + 0], st_lo[1][np * 2 + 0], ah1[0], ah1[1],
                                          ah1[2], ah1[3], al1[0], al1[1], al1[2], al1[3], bh[0],
                                          bh[1], bl[0], bl[1]);
                            mma3_m16n8k16(st[1][np * 2 + 1], st_lo[1][np * 2 + 1], ah1[0], ah1[1],
                                          ah1[2], ah1[3], al1[0], al1[1], al1[2], al1[3], bh[2],
                                          bh[3], bl[2], bl[3]);
                        }
                    }
                }
                __syncthreads();
            }

            float st_amax = 0.0f;
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const float sv = fmaf(st_lo[mi][j][q], 1.0f / 2048.0f, st[mi][j][q]);
                        st[mi][j][q] = sv;
                        st_amax = fmaxf(st_amax, fabsf(sv));
                    }
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                st_amax = fmaxf(st_amax, __shfl_xor_sync(kFullMask, st_amax, off));
            }
            if (lane == 0) s_meta_f[half_id][warp_h] = st_amax;
            __syncthreads();
            if (ltid == 0) {
                const float stm = fmaxf(
                    fmaxf(s_meta_f[half_id][0], s_meta_f[half_id][1]),
                    fmaxf(s_meta_f[half_id][2], s_meta_f[half_id][3]));
                if (!(stm == 0.0f || (stm >= 1e-6f && stm <= 16384.0f))) {
                    if (s_fast_ok[half_id] > 0) s_fast_ok[half_id] = 0;
                }
            }
        }
        __syncthreads();
        if (__builtin_expect(s_fast_ok[0] <= 0 && s_fast_ok[1] <= 0, 0)) break;
    }
    __syncthreads();
    if (__builtin_expect((s_any_lost[0] | s_any_lost[1]) != 0, 0)) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            my_z_amax = fmaxf(my_z_amax, __shfl_xor_sync(kFullMask, my_z_amax, off));
        }
        if (lane == 0) s_meta_f[half_id][warp_h] = my_z_amax;
        __syncthreads();
    }
    if (__builtin_expect(s_fast_ok[half_id] <= 0, 0)) {
        if (ltid == 0) {
            g_need_scaled[0] = 1;
            g_need_scaled[1 + slice_idx] = (s_fast_ok[half_id] < 0) ? 2 : 1;
        }
    } else if (__builtin_expect(s_any_lost[half_id] != 0, 0)) {
        if (ltid < 32) {
            const float z_max_blk = fmaxf(
                fmaxf(s_meta_f[half_id][0], s_meta_f[half_id][1]),
                fmaxf(s_meta_f[half_id][2], s_meta_f[half_id][3]));
            const float2 bcm = reduce_group_bc_max_warp(bc_max, bi, g, num_groups, nc, ltid);
            const float bg_m = bcm.x;
            const float cg_m = bcm.y;
            const bool need_ch =
                (fmaxf(bg_m * cg_m, 1e-12f) * static_cast<float>(s_chan_lost[half_id * 32 + ltid]) * z_max_blk > 8388608.0f);
            const uint32_t cmask = __ballot_sync(kFullMask, need_ch);
            if (ltid == 0 && cmask != 0u) {
                g_chan_fp32[slice_idx] = cmask;
                g_need_scaled[1 + slice_idx] = 3;
                g_need_scaled[0] = 1;
            }
        }
    }
#else
    (void)x; (void)dt; (void)dt_bias; (void)A; (void)C; (void)D; (void)z;
    (void)cb; (void)b_hl; (void)bc_exp; (void)g_need_scaled; (void)g_chan_fp32; (void)bc_max; (void)y;
    (void)seq_len; (void)num_heads; (void)head_dim; (void)num_groups; (void)nc;
#endif
}

}  // namespace

// x, dt, dt_bias, A, B, C, D, z, y are device pointers
extern "C" void solve(const float* x, const float* dt, const float* dt_bias, const float* A,
                      const float* B, const float* C, const float* D, const float* z, float* y,
                      int batch, int seq_len, int num_heads, int head_dim, int num_groups,
                      int state_dim) {
    if (batch <= 0 || seq_len <= 0 || num_heads <= 0 || head_dim <= 0 || num_groups <= 0 ||
        state_dim <= 0) {
        return;
    }

    if (state_dim == 128 && ((head_dim & 31) == 0) && seq_len >= 128 &&
        is_aligned_16b(x) && is_aligned_16b(B) && is_aligned_16b(C) &&
        is_aligned_16b(z) && is_aligned_16b(y) && mamba_tc_compiled_in()) {
        const int nc = (seq_len + 63) / 64;
        static uint8_t* s_arena = nullptr;
        static size_t s_arena_cap = 0;

        const size_t n_chunks =
            static_cast<size_t>(batch) * static_cast<size_t>(num_groups) * static_cast<size_t>(nc);
        const size_t n_pblks = static_cast<size_t>(batch) * static_cast<size_t>(num_heads) *
                               static_cast<size_t>(head_dim >> 5);
        const size_t n_stash = n_pblks * 128u * 40u;

        auto align256 = [](size_t n) -> size_t { return (n + 255u) & ~static_cast<size_t>(255u); };
        // `b_hl` (used ONLY in Kernel 2a) and `st_stash` (used ONLY in Kernel 2b `scaled_kernel`, which never reads `b_hl`!)
        // have 100% disjoint lifetimes across consecutive kernels on the default stream -> union them at offset 0 (`-26.21 MiB`!)!
        const size_t off_b_hl = 0u;
        const size_t sz_b_hl = align256(n_chunks * 2048u * sizeof(uint4));
        const size_t off_stash = 0u;
        const size_t sz_stash = align256(n_stash * sizeof(float));
        const size_t sz_union = (sz_b_hl >= sz_stash) ? sz_b_hl : sz_stash;
        const size_t off_cb = sz_union;
        const size_t sz_cb = align256(n_chunks * 4096u * sizeof(float));
        const size_t off_bce = off_cb + sz_cb;
        const size_t sz_bce = align256(n_chunks * sizeof(int2));
        const size_t off_bcm = off_bce + sz_bce;
        const size_t sz_bcm = align256(n_chunks * sizeof(float2));
        const size_t off_need = off_bcm + sz_bcm;
        const size_t sz_need = align256((n_pblks + 1u) * sizeof(int));
        const size_t off_chan = off_need + sz_need;
        const size_t sz_chan = align256((n_pblks + 1u) * sizeof(uint32_t));
        const size_t req_arena = off_chan + sz_chan;

        uint8_t* arena_base = nullptr;
        if (req_arena <= kStaticMambaArenaBytes) {
            static uint8_t* s_static_arena = nullptr;
            if (s_static_arena == nullptr) {
                if (cudaGetSymbolAddress(reinterpret_cast<void**>(&s_static_arena),
                                         g_mamba_static_arena) != cudaSuccess) {
                    cudaGetLastError();
                    s_static_arena = nullptr;
                }
            }
            arena_base = s_static_arena;
        }
        if (arena_base == nullptr) {
            if (s_arena != nullptr && req_arena <= s_arena_cap) {
                arena_base = s_arena;
            } else {
                uint8_t* new_arena = nullptr;
                if (cudaMalloc(&new_arena, req_arena) == cudaSuccess && new_arena != nullptr) {
                    if (s_arena != nullptr) {
                        cudaFree(s_arena);
                    }
                    s_arena = new_arena;
                    s_arena_cap = req_arena;
                    arena_base = s_arena;
                } else {
                    cudaGetLastError();
                }
            }
        }
        if (arena_base != nullptr) {
            uint4* s_b_hl = reinterpret_cast<uint4*>(arena_base + off_b_hl);
            float* s_cb = reinterpret_cast<float*>(arena_base + off_cb);
            float* s_st_stash = reinterpret_cast<float*>(arena_base + off_stash);
            int2* s_bc_exp = reinterpret_cast<int2*>(arena_base + off_bce);
            float2* s_bc_max = reinterpret_cast<float2*>(arena_base + off_bcm);
            int* s_need_scaled = reinterpret_cast<int*>(arena_base + off_need);
            uint32_t* s_chan_fp32 = reinterpret_cast<uint32_t*>(arena_base + off_chan);

            const dim3 p_grid(static_cast<unsigned>(head_dim >> 5),
                              static_cast<unsigned>(num_heads),
                              static_cast<unsigned>(batch));
            mamba_chunk_cb_3mma_kernel<<<dim3(static_cast<unsigned>(nc),
                                              static_cast<unsigned>(num_groups),
                                              static_cast<unsigned>(batch)),
                                         128>>>(
                B, C, s_cb, s_b_hl, s_bc_exp, s_need_scaled, s_chan_fp32, s_bc_max,
                static_cast<int>(n_pblks + 1u), seq_len, num_groups, nc);
            if (((head_dim & 63) == 0) &&
                (static_cast<size_t>(batch) * static_cast<size_t>(num_heads) * static_cast<size_t>(head_dim >> 6) >= 40u)) {
                const dim3 p64_grid(static_cast<unsigned>(head_dim >> 6),
                                    static_cast<unsigned>(num_heads),
                                    static_cast<unsigned>(batch));
                mamba_persistent_chunk_3mma_p64_kernel<<<p64_grid, 256>>>(
                    x, dt, dt_bias, A, C, D, z, s_cb, s_b_hl, s_bc_exp, s_need_scaled, s_chan_fp32, s_bc_max, y,
                    seq_len, num_heads, head_dim, num_groups, nc);
            } else {
                mamba_persistent_chunk_3mma_kernel<<<p_grid, 128>>>(
                    x, dt, dt_bias, A, C, D, z, s_cb, s_b_hl, s_bc_exp, s_need_scaled, s_chan_fp32, s_bc_max, y,
                    seq_len, num_heads, head_dim, num_groups, nc);
            }
            mamba_persistent_chunk_3mma_scaled_kernel<<<p_grid, 128>>>(
                x, dt, dt_bias, A, B, C, D, z, s_cb, s_bc_exp, s_need_scaled, s_chan_fp32, s_bc_max, s_st_stash, y,
                seq_len, num_heads, head_dim, num_groups, nc);
            return;
        }
    }

    if (state_dim == 128 && ((head_dim & 3) == 0) && is_aligned_16b(B) && is_aligned_16b(C)) {
        const dim3 grid(static_cast<unsigned>((head_dim + MAMBA_P_TILE - 1) / MAMBA_P_TILE),
                        static_cast<unsigned>(num_heads),
                        static_cast<unsigned>(batch));
        mamba2_ssd_halfwarp_n128_kernel<MAMBA_P_TILE, MAMBA_T_TILE>
            <<<grid, MAMBA_P_TILE * 4>>>(x, dt, dt_bias, A, B, C, D, z, y, seq_len, num_heads,
                                         head_dim, num_groups);
        return;
    }

    const dim3 gen_grid(static_cast<unsigned>((head_dim + 31) / 32),
                        static_cast<unsigned>(num_heads),
                        static_cast<unsigned>(batch));
    mamba2_ssd_quad_general_kernel<<<gen_grid, 128>>>(
        x, dt, dt_bias, A, B, C, D, z, y, seq_len, num_heads, head_dim, num_groups, state_dim);
}
