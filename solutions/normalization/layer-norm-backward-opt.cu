#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

#ifndef BWD_PIPELINE
#define BWD_PIPELINE 0
#endif

#ifndef BWD_LD_CS
#define BWD_LD_CS 0
#endif

namespace {

constexpr int kWarpSize = 32;
constexpr int kMaxPersistentBlocks = 80;  // 2 blocks/SM * 40 SMs on T4
constexpr int kMaxRegCols = 8192;         // up to C = 8,192 in persistent register path
constexpr int kMaxRegVecCols = kMaxRegCols / 4;
constexpr unsigned kFullMask = 0xffffffffu;

// Static L2-resident BSS partial buffers for (dgamma, dbeta):
// 80 * 2,048 * 16 B = 2.5 MiB each (5.0 MiB total <= 16 MB limit; 2.5 MiB active for C = 4,096).
__device__ float4 g_partial_dg4[kMaxPersistentBlocks * kMaxRegVecCols];
__device__ float4 g_partial_db4[kMaxPersistentBlocks * kMaxRegVecCols];

__device__ __forceinline__ float4 load_in_vec4(const float4* ptr) {
#if BWD_LD_CS && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    float4 val;
    asm volatile("ld.global.cs.v4.f32 {%0, %1, %2, %3}, [%4];"
                 : "=f"(val.x), "=f"(val.y), "=f"(val.z), "=f"(val.w)
                 : "l"(ptr));
    return val;
#else
    return __ldg(ptr);
#endif
}

__device__ __forceinline__ void store_streaming_vec4(float4* ptr, float4 val) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    asm volatile("st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};"
                 :
                 : "l"(ptr), "f"(val.x), "f"(val.y), "f"(val.z), "f"(val.w)
                 : "memory");
#else
    *ptr = val;
#endif
}

__device__ __forceinline__ void store_streaming_f32(float* ptr, float val) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    asm volatile("st.global.cs.f32 [%0], %1;" : : "l"(ptr), "f"(val) : "memory");
#else
    *ptr = val;
#endif
}

__device__ __forceinline__ void warp_reduce_dual_sum(float* a, float* b) {
    #pragma unroll
    for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
        *a += __shfl_down_sync(kFullMask, *a, offset);
        *b += __shfl_down_sync(kFullMask, *b, offset);
    }
}

// Race-free 2-barrier dual-scalar block allreduce using separate `s_warp` and
// ping-pong `s_bcast[iter & 1]` (eliminates any 3rd inter-row barrier!).
template <int kThreads>
__device__ __forceinline__ void block_allreduce_dual_mean_pingpong(
    float sum_g,
    float sum_gx,
    float inv_c,
    float2* s_warp,
    float2* s_bcast_slot,
    float* out_mean_g,
    float* out_proj) {
    constexpr int kWarps = kThreads / kWarpSize;
    const int lane = static_cast<int>(threadIdx.x) & (kWarpSize - 1);
    const int warp = static_cast<int>(threadIdx.x) >> 5;

    warp_reduce_dual_sum(&sum_g, &sum_gx);
    if (lane == 0) {
        s_warp[warp] = make_float2(sum_g, sum_gx);
    }
    __syncthreads();

    if (warp == 0) {
        float bg = (lane < kWarps) ? s_warp[lane].x : 0.0f;
        float bgx = (lane < kWarps) ? s_warp[lane].y : 0.0f;
        warp_reduce_dual_sum(&bg, &bgx);
        if (lane == 0) {
            *s_bcast_slot = make_float2(bg * inv_c, bgx * inv_c);
        }
    }
    __syncthreads();

    const float2 res = *s_bcast_slot;
    *out_mean_g = res.x;
    *out_proj = res.y;
}

// ============================================================================
// Dedicated Software-Pipelined Persistent Register Kernel for `C = 4,096`:
//   - 1-arg `__launch_bounds__(512)` (zero PTX JIT register-spill cliff!).
//   - Caches `gamma4[0..1023]` in `16 KiB` shared memory (`s_gamma4`) to free 8
//     live registers/thread (`2` blocks/SM = `1,024` threads/SM = 100% occupancy).
//   - Prefetches `(next_x, next_dy)` for `row + gridDim.x` BEFORE the dual-scalar
//     block reduction and `st.global.cs.v4.f32` writes so GDDR6 read latency is
//     overlapped with barrier synchronization and writeback across all ~205 rows!
// ============================================================================
__global__ __launch_bounds__(512) void layernorm_bwd_exact_4096_kernel(
    const float4* __restrict__ x4,
    const float4* __restrict__ gamma4,
    const float* __restrict__ mean,
    const float* __restrict__ rstd,
    const float4* __restrict__ dy4,
    float4* __restrict__ dx4,
    float4* __restrict__ dgamma4,
    float4* __restrict__ dbeta4,
    int N) {
    constexpr float kInv4096 = 1.0f / 4096.0f;
    __shared__ float4 s_gamma4[1024];
    __shared__ float2 s_warp[16];
    __shared__ float2 s_bcast[2];

    const unsigned int tid = threadIdx.x;
    s_gamma4[tid] = __ldg(&gamma4[tid]);
    s_gamma4[tid + 512u] = __ldg(&gamma4[tid + 512u]);
    __syncthreads();

    float4 dg0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 dg1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 db0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 db1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    int row = static_cast<int>(blockIdx.x);
    if (row < N) {
        const int stride_rows = static_cast<int>(gridDim.x);
        size_t row_base = static_cast<size_t>(row) << 10;

        float4 cx0 = load_in_vec4(&x4[row_base + tid]);
        float4 cg0 = load_in_vec4(&dy4[row_base + tid]);
        float4 cx1 = load_in_vec4(&x4[row_base + tid + 512u]);
        float4 cg1 = load_in_vec4(&dy4[row_base + tid + 512u]);
        float mu = __ldg(&mean[row]);
        float rs = __ldg(&rstd[row]);
        int iter = 0;

        while (true) {
            const int next_row = row + stride_rows;
            float4 nx0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 ng0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 nx1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 ng1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float n_mu = 0.0f;
            float n_rs = 0.0f;

            if (BWD_PIPELINE && next_row < N) {
                const size_t next_base = static_cast<size_t>(next_row) << 10;
                nx0 = load_in_vec4(&x4[next_base + tid]);
                ng0 = load_in_vec4(&dy4[next_base + tid]);
                nx1 = load_in_vec4(&x4[next_base + tid + 512u]);
                ng1 = load_in_vec4(&dy4[next_base + tid + 512u]);
                n_mu = __ldg(&mean[next_row]);
                n_rs = __ldg(&rstd[next_row]);
            }

            const float4 gam0 = s_gamma4[tid];
            const float4 gam1 = s_gamma4[tid + 512u];

            cx0.x = (cx0.x - mu) * rs;
            cx0.y = (cx0.y - mu) * rs;
            cx0.z = (cx0.z - mu) * rs;
            cx0.w = (cx0.w - mu) * rs;

            cx1.x = (cx1.x - mu) * rs;
            cx1.y = (cx1.y - mu) * rs;
            cx1.z = (cx1.z - mu) * rs;
            cx1.w = (cx1.w - mu) * rs;

            dg0.x = fmaf(cg0.x, cx0.x, dg0.x);
            dg0.y = fmaf(cg0.y, cx0.y, dg0.y);
            dg0.z = fmaf(cg0.z, cx0.z, dg0.z);
            dg0.w = fmaf(cg0.w, cx0.w, dg0.w);

            dg1.x = fmaf(cg1.x, cx1.x, dg1.x);
            dg1.y = fmaf(cg1.y, cx1.y, dg1.y);
            dg1.z = fmaf(cg1.z, cx1.z, dg1.z);
            dg1.w = fmaf(cg1.w, cx1.w, dg1.w);

            db0.x += cg0.x; db0.y += cg0.y; db0.z += cg0.z; db0.w += cg0.w;
            db1.x += cg1.x; db1.y += cg1.y; db1.z += cg1.z; db1.w += cg1.w;

            cg0.x *= gam0.x; cg0.y *= gam0.y; cg0.z *= gam0.z; cg0.w *= gam0.w;
            cg1.x *= gam1.x; cg1.y *= gam1.y; cg1.z *= gam1.z; cg1.w *= gam1.w;

            const float sum_g = ((cg0.x + cg0.y) + (cg0.z + cg0.w)) +
                                ((cg1.x + cg1.y) + (cg1.z + cg1.w));
            const float sum_gx = (fmaf(cg0.x, cx0.x, cg0.y * cx0.y) +
                                  fmaf(cg0.z, cx0.z, cg0.w * cx0.w)) +
                                 (fmaf(cg1.x, cx1.x, cg1.y * cx1.y) +
                                  fmaf(cg1.z, cx1.z, cg1.w * cx1.w));

            float mean_g = 0.0f;
            float proj = 0.0f;
            block_allreduce_dual_mean_pingpong<512>(
                sum_g, sum_gx, kInv4096, s_warp, &s_bcast[iter & 1], &mean_g, &proj);

            const float neg_rs_proj = -rs * proj;
            const float neg_rs_mg = -rs * mean_g;

            const float4 out0 = make_float4(
                fmaf(cg0.x, rs, fmaf(cx0.x, neg_rs_proj, neg_rs_mg)),
                fmaf(cg0.y, rs, fmaf(cx0.y, neg_rs_proj, neg_rs_mg)),
                fmaf(cg0.z, rs, fmaf(cx0.z, neg_rs_proj, neg_rs_mg)),
                fmaf(cg0.w, rs, fmaf(cx0.w, neg_rs_proj, neg_rs_mg)));
            const float4 out1 = make_float4(
                fmaf(cg1.x, rs, fmaf(cx1.x, neg_rs_proj, neg_rs_mg)),
                fmaf(cg1.y, rs, fmaf(cx1.y, neg_rs_proj, neg_rs_mg)),
                fmaf(cg1.z, rs, fmaf(cx1.z, neg_rs_proj, neg_rs_mg)),
                fmaf(cg1.w, rs, fmaf(cx1.w, neg_rs_proj, neg_rs_mg)));

            store_streaming_vec4(&dx4[row_base + tid], out0);
            store_streaming_vec4(&dx4[row_base + tid + 512u], out1);

            if (next_row >= N) {
                break;
            }
            row = next_row;
            row_base = static_cast<size_t>(row) << 10;
            if (BWD_PIPELINE) {
                cx0 = nx0; cg0 = ng0; cx1 = nx1; cg1 = ng1;
                mu = n_mu; rs = n_rs;
            } else {
                cx0 = load_in_vec4(&x4[row_base + tid]);
                cg0 = load_in_vec4(&dy4[row_base + tid]);
                cx1 = load_in_vec4(&x4[row_base + tid + 512u]);
                cg1 = load_in_vec4(&dy4[row_base + tid + 512u]);
                mu = __ldg(&mean[row]);
                rs = __ldg(&rstd[row]);
            }
            ++iter;
        }
    }

    if (gridDim.x == 1u) {
        dgamma4[tid] = dg0;
        dgamma4[tid + 512u] = dg1;
        dbeta4[tid] = db0;
        dbeta4[tid + 512u] = db1;
        return;
    }

    const size_t slot_base = static_cast<size_t>(blockIdx.x) * 1024u;
    g_partial_dg4[slot_base + tid] = dg0;
    g_partial_dg4[slot_base + tid + 512u] = dg1;
    g_partial_db4[slot_base + tid] = db0;
    g_partial_db4[slot_base + tid + 512u] = db1;
}

// ============================================================================
// Templated Persistent Register-Cached Kernel for Aligned `C <= 8,192` (`C != 4096`):
//   1-arg `__launch_bounds__(kThreads)` + shared `s_gamma4` + race-free ping-pong!
// ============================================================================
template <int kThreads, int kVecs>
__global__ __launch_bounds__(kThreads) void layernorm_bwd_reg_vec4_kernel(
    const float4* __restrict__ x4,
    const float4* __restrict__ gamma4,
    const float* __restrict__ mean,
    const float* __restrict__ rstd,
    const float4* __restrict__ dy4,
    float4* __restrict__ dx4,
    float4* __restrict__ dgamma4,
    float4* __restrict__ dbeta4,
    int N,
    int vec_cols,
    float inv_c) {
    __shared__ float4 s_gamma4[kThreads * kVecs];
    __shared__ float2 s_warp[kThreads / kWarpSize];
    __shared__ float2 s_bcast[2];

    const int tid = static_cast<int>(threadIdx.x);
    float4 dg[kVecs];
    float4 db[kVecs];

    #pragma unroll
    for (int v = 0; v < kVecs; ++v) {
        const int c4 = v * kThreads + tid;
        s_gamma4[c4] = (c4 < vec_cols) ? __ldg(&gamma4[c4]) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        dg[v] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        db[v] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    __syncthreads();

    int iter = 0;
    for (int row = static_cast<int>(blockIdx.x); row < N; row += static_cast<int>(gridDim.x), ++iter) {
        const size_t row_base = static_cast<size_t>(row) * static_cast<size_t>(vec_cols);
        const float mu = __ldg(&mean[row]);
        const float rs = __ldg(&rstd[row]);

        float4 xh[kVecs];
        float4 g[kVecs];
        float sum_g = 0.0f;
        float sum_gx = 0.0f;

        #pragma unroll
        for (int v = 0; v < kVecs; ++v) {
            const int c4 = v * kThreads + tid;
            if (c4 < vec_cols) {
                float4 xv = load_in_vec4(&x4[row_base + c4]);
                float4 dyv = load_in_vec4(&dy4[row_base + c4]);
                const float4 gam = s_gamma4[c4];

                xv.x = (xv.x - mu) * rs;
                xv.y = (xv.y - mu) * rs;
                xv.z = (xv.z - mu) * rs;
                xv.w = (xv.w - mu) * rs;

                dg[v].x = fmaf(dyv.x, xv.x, dg[v].x);
                dg[v].y = fmaf(dyv.y, xv.y, dg[v].y);
                dg[v].z = fmaf(dyv.z, xv.z, dg[v].z);
                dg[v].w = fmaf(dyv.w, xv.w, dg[v].w);

                db[v].x += dyv.x;
                db[v].y += dyv.y;
                db[v].z += dyv.z;
                db[v].w += dyv.w;

                dyv.x *= gam.x;
                dyv.y *= gam.y;
                dyv.z *= gam.z;
                dyv.w *= gam.w;

                sum_g += (dyv.x + dyv.y) + (dyv.z + dyv.w);
                sum_gx += fmaf(dyv.x, xv.x, dyv.y * xv.y) + fmaf(dyv.z, xv.z, dyv.w * xv.w);

                xh[v] = xv;
                g[v] = dyv;
            }
        }

        float mean_g = 0.0f;
        float proj = 0.0f;
        block_allreduce_dual_mean_pingpong<kThreads>(
            sum_g, sum_gx, inv_c, s_warp, &s_bcast[iter & 1], &mean_g, &proj);

        const float neg_rs_proj = -rs * proj;
        const float neg_rs_mg = -rs * mean_g;

        #pragma unroll
        for (int v = 0; v < kVecs; ++v) {
            const int c4 = v * kThreads + tid;
            if (c4 < vec_cols) {
                const float4 outv = make_float4(
                    fmaf(g[v].x, rs, fmaf(xh[v].x, neg_rs_proj, neg_rs_mg)),
                    fmaf(g[v].y, rs, fmaf(xh[v].y, neg_rs_proj, neg_rs_mg)),
                    fmaf(g[v].z, rs, fmaf(xh[v].z, neg_rs_proj, neg_rs_mg)),
                    fmaf(g[v].w, rs, fmaf(xh[v].w, neg_rs_proj, neg_rs_mg)));
                store_streaming_vec4(&dx4[row_base + c4], outv);
            }
        }
    }

    if (gridDim.x == 1u) {
        #pragma unroll
        for (int v = 0; v < kVecs; ++v) {
            const int c4 = v * kThreads + tid;
            if (c4 < vec_cols) {
                dgamma4[c4] = dg[v];
                dbeta4[c4] = db[v];
            }
        }
        return;
    }

    const size_t slot_base = static_cast<size_t>(blockIdx.x) * static_cast<size_t>(vec_cols);
    #pragma unroll
    for (int v = 0; v < kVecs; ++v) {
        const int c4 = v * kThreads + tid;
        if (c4 < vec_cols) {
            g_partial_dg4[slot_base + c4] = dg[v];
            g_partial_db4[slot_base + c4] = db[v];
        }
    }
}

// ============================================================================
// Full-GPU Parallel 2D L2 Partial Reduction (`64` blocks on `C = 4,096` across
// all 40 SMs instead of only `4` blocks!): `16` `float4` cols x `8` row-workers!
// ============================================================================
__global__ __launch_bounds__(128) void reduce_partial_dg_db_2d_vec4_kernel(
    float4* __restrict__ dgamma4,
    float4* __restrict__ dbeta4,
    int num_blocks,
    int vec_cols) {
    __shared__ float4 s_dg[8][16];
    __shared__ float4 s_db[8][16];

    const int tid = static_cast<int>(threadIdx.x);
    const int tx = tid & 15;   // 0..15 (`float4` column within 16-col tile -> 256B coalesced!)
    const int ty = tid >> 4;   // 0..7  (parallel row worker across `num_blocks`)
    const int c4 = static_cast<int>(blockIdx.x) * 16 + tx;

    float4 sdg = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 sdb = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    if (c4 < vec_cols) {
        for (int b = ty; b < num_blocks; b += 8) {
            const size_t idx = static_cast<size_t>(b) * static_cast<size_t>(vec_cols) +
                               static_cast<size_t>(c4);
            const float4 pg = __ldg(&g_partial_dg4[idx]);
            const float4 pb = __ldg(&g_partial_db4[idx]);
            sdg.x += pg.x; sdg.y += pg.y; sdg.z += pg.z; sdg.w += pg.w;
            sdb.x += pb.x; sdb.y += pb.y; sdb.z += pb.z; sdb.w += pb.w;
        }
    }

    s_dg[ty][tx] = sdg;
    s_db[ty][tx] = sdb;
    __syncthreads();

    if (ty == 0 && c4 < vec_cols) {
        float4 fg = s_dg[0][tx];
        float4 fb = s_db[0][tx];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            const float4 pg = s_dg[w][tx];
            const float4 pb = s_db[w][tx];
            fg.x += pg.x; fg.y += pg.y; fg.z += pg.z; fg.w += pg.w;
            fb.x += pb.x; fb.y += pb.y; fb.z += pb.z; fb.w += pb.w;
        }
        dgamma4[c4] = fg;
        dbeta4[c4] = fb;
    }
}

// ============================================================================
// General Fallback for `C > 8,192` (e.g. `C = 16,384`), Odd `C`, or Misaligned:
//   Zero inner-loop FP64 stalls + `st.global.cs.f32` writes!
// ============================================================================
__global__ __launch_bounds__(256) void layernorm_bwd_general_dx_kernel(
    const float* __restrict__ x,
    const float* __restrict__ gamma,
    const float* __restrict__ mean,
    const float* __restrict__ rstd,
    const float* __restrict__ dy,
    float* __restrict__ dx,
    int C,
    float inv_c) {
    __shared__ float2 s_warp[8];
    __shared__ float2 s_bcast;

    const int tid = static_cast<int>(threadIdx.x);
    const int row = static_cast<int>(blockIdx.x);
    const size_t row_off = static_cast<size_t>(row) * static_cast<size_t>(C);
    const float mu = __ldg(&mean[row]);
    const float rs = __ldg(&rstd[row]);

    const float* __restrict__ row_x = x + row_off;
    const float* __restrict__ row_dy = dy + row_off;
    float* __restrict__ row_dx = dx + row_off;

    float sum_g = 0.0f;
    float sum_gx = 0.0f;
    for (int j = tid; j < C; j += 256) {
        const float xhat = (__ldg(&row_x[j]) - mu) * rs;
        const float g = __ldg(&row_dy[j]) * __ldg(&gamma[j]);
        sum_g += g;
        sum_gx = fmaf(g, xhat, sum_gx);
    }

    float mean_g = 0.0f;
    float proj = 0.0f;
    block_allreduce_dual_mean_pingpong<256>(
        sum_g, sum_gx, inv_c, s_warp, &s_bcast, &mean_g, &proj);

    for (int j = tid; j < C; j += 256) {
        const float xhat = (__ldg(&row_x[j]) - mu) * rs;
        const float g = __ldg(&row_dy[j]) * __ldg(&gamma[j]);
        store_streaming_f32(&row_dx[j], rs * fmaf(-xhat, proj, g - mean_g));
    }
}

__global__ __launch_bounds__(256) void layernorm_bwd_general_dg_db_kernel(
    const float* __restrict__ x,
    const float* __restrict__ mean,
    const float* __restrict__ rstd,
    const float* __restrict__ dy,
    float* __restrict__ dgamma,
    float* __restrict__ dbeta,
    int N,
    int C) {
    __shared__ float s_dg[8][33];
    __shared__ float s_db[8][33];

    const int col_lane = static_cast<int>(threadIdx.x) & 31;
    const int row_worker = static_cast<int>(threadIdx.x) >> 5;
    const int col = static_cast<int>(blockIdx.x) * 32 + col_lane;

    float acc_dg = 0.0f;
    float acc_db = 0.0f;

    if (col < C) {
        for (int row = row_worker; row < N; row += 8) {
            const size_t idx = static_cast<size_t>(row) * static_cast<size_t>(C) +
                               static_cast<size_t>(col);
            const float xhat = (__ldg(&x[idx]) - __ldg(&mean[row])) * __ldg(&rstd[row]);
            const float dy_v = __ldg(&dy[idx]);
            acc_dg = fmaf(dy_v, xhat, acc_dg);
            acc_db += dy_v;
        }
    }

    s_dg[row_worker][col_lane] = acc_dg;
    s_db[row_worker][col_lane] = acc_db;
    __syncthreads();

    if (row_worker == 0 && col < C) {
        float sum_dg = 0.0f;
        float sum_db = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            sum_dg += s_dg[w][col_lane];
            sum_db += s_db[w][col_lane];
        }
        dgamma[col] = sum_dg;
        dbeta[col] = sum_db;
    }
}

inline bool is_aligned_16b(const void* p0,
                           const void* p1,
                           const void* p2,
                           const void* p3,
                           const void* p4,
                           const void* p5) {
    const uintptr_t mask = reinterpret_cast<uintptr_t>(p0) |
                           reinterpret_cast<uintptr_t>(p1) |
                           reinterpret_cast<uintptr_t>(p2) |
                           reinterpret_cast<uintptr_t>(p3) |
                           reinterpret_cast<uintptr_t>(p4) |
                           reinterpret_cast<uintptr_t>(p5);
    return (mask & 15u) == 0u;
}

}  // namespace

extern "C" void solve(const float* x, const float* gamma, const float* mean, const float* rstd,
                      const float* dy, float* dx, float* dgamma, float* dbeta, int N, int C) {
    if (N <= 0 || C <= 0) {
        return;
    }

    const float inv_c = 1.0f / static_cast<float>(C);

    if ((C & 3) == 0 && C <= kMaxRegCols &&
        is_aligned_16b(x, gamma, dy, dx, dgamma, dbeta)) {
        const int vec_cols = C >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(x);
        const float4* gamma4 = reinterpret_cast<const float4*>(gamma);
        const float4* dy4 = reinterpret_cast<const float4*>(dy);
        float4* dx4 = reinterpret_cast<float4*>(dx);
        float4* dgamma4 = reinterpret_cast<float4*>(dgamma);
        float4* dbeta4 = reinterpret_cast<float4*>(dbeta);

        const int blocks = (N < kMaxPersistentBlocks) ? N : kMaxPersistentBlocks;

        if (C == 4096) {
            layernorm_bwd_exact_4096_kernel<<<static_cast<unsigned int>(blocks), 512>>>(
                x4, gamma4, mean, rstd, dy4, dx4, dgamma4, dbeta4, N);
        } else if (C <= 1024) {
            layernorm_bwd_reg_vec4_kernel<256, 1><<<static_cast<unsigned int>(blocks), 256>>>(
                x4, gamma4, mean, rstd, dy4, dx4, dgamma4, dbeta4, N, vec_cols, inv_c);
        } else if (C <= 2048) {
            layernorm_bwd_reg_vec4_kernel<256, 2><<<static_cast<unsigned int>(blocks), 256>>>(
                x4, gamma4, mean, rstd, dy4, dx4, dgamma4, dbeta4, N, vec_cols, inv_c);
        } else if (C < 4096) {
            layernorm_bwd_reg_vec4_kernel<512, 2><<<static_cast<unsigned int>(blocks), 512>>>(
                x4, gamma4, mean, rstd, dy4, dx4, dgamma4, dbeta4, N, vec_cols, inv_c);
        } else {
            layernorm_bwd_reg_vec4_kernel<512, 4><<<static_cast<unsigned int>(blocks), 512>>>(
                x4, gamma4, mean, rstd, dy4, dx4, dgamma4, dbeta4, N, vec_cols, inv_c);
        }

        if (blocks > 1) {
            const unsigned int red_blocks = static_cast<unsigned int>((vec_cols + 15) / 16);
            reduce_partial_dg_db_2d_vec4_kernel<<<red_blocks, 128>>>(
                dgamma4, dbeta4, blocks, vec_cols);
        }
        return;
    }

    layernorm_bwd_general_dx_kernel<<<static_cast<unsigned int>(N), 256>>>(
        x, gamma, mean, rstd, dy, dx, C, inv_c);
    const unsigned int col_blocks = static_cast<unsigned int>((C + 31) / 32);
    layernorm_bwd_general_dg_db_kernel<<<col_blocks, 256>>>(
        x, mean, rstd, dy, dgamma, dbeta, N, C);
}
