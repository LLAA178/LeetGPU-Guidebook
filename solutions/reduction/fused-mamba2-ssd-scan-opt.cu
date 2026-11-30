#include <cuda_runtime.h>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace {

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
#if MAMBA_FAST_MATH && defined(__CUDA_ARCH__)
    return (x < -87.3f) ? 0.0f : __expf(x);
#else
    return expf(x);
#endif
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
//    Pipelined Double-Buffered Kernel for `state_dim == 128` (`(head_dim & 3)==0`):
//    - Each 16-lane half-warp (`hlane = 0..15`) owns 4 contiguous `p`-channels
//      (`2` `float4`s × `4` channels = `32` state floats/thread), cutting
//      shared-memory `LDS.128` reads of `s_B4` & `s_C4` by **4.0x** (`4`
//      bank-conflict-free multicast `LDS.128`s per step instead of `16`!).
//    - Eliminates `s_x` and `s_ssm` shared memory completely: `x`, `z`, and `y`
//      stay in registers (`hlane = 4 * s_local + c`) with 100%-utilized 32-byte
//      GDDR6 sector loads/stores and a **5-shuffle butterfly reduction** across
//      all 4 channels (`1.25` shuffles/channel)!
//    - Double-buffers `s_B4[2]`/`s_C4[2]` and prefetches tile `t0 + kTTile`
//      global `__ldg`s into registers BEFORE the `kTTile` FMA loop, cutting
//      barriers from `3` per tile down to **1 `__syncthreads()` per tile** while
//      overlapping DRAM latency with `256`–`512` `FFMA`s per thread!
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

    // Prologue: load tile 0 into buffer 0 + cur_x/cur_z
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

    // Steady-state software-pipelined loop: 1 __syncthreads() per kTTile steps!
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

        // Compute kTTile steps using buffer `cur` while `pre_*` loads are in flight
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

    // Remainder tail (`seq_len % kTTile != 0`)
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
__global__ __launch_bounds__(128) void mamba2_ssd_quad_general_kernel(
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
