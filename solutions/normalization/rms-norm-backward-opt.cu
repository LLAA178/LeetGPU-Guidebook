#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

#ifndef BWD_PIPELINE
#define BWD_PIPELINE 1
#endif

#ifndef BWD_LD_CS
#define BWD_LD_CS 0
#endif

namespace {

constexpr int kWarp = 32;
constexpr unsigned kFullMask = 0xffffffffu;
constexpr int kMaxPersistentBlocks = 160;
constexpr int kMaxGeneralBlocks = 80;

// Shared 5.0 MiB static BSS workspace (`160 * 2,048` float4s == `80 * 16,384` floats <= 16 MB limit!)
__device__ float4 g_partial_dw4[kMaxPersistentBlocks * 2048];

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

__device__ __forceinline__ void store_streaming_float4(float4* ptr, const float4& v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    asm volatile("st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};"
                 :
                 : "l"(ptr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)
                 : "memory");
#else
    *ptr = v;
#endif
}

__device__ __forceinline__ void store_streaming_f32(float* ptr, float v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    asm volatile("st.global.cs.f32 [%0], %1;" : : "l"(ptr), "f"(v) : "memory");
#else
    *ptr = v;
#endif
}

template <int kThreads>
__device__ __forceinline__ void block_allreduce_rms_bwd_pingpong(
    float sum_x2,
    float dot_gx,
    float inv_c,
    float eps,
    float2* s_warp,
    float2* s_bcast_slot,
    float* out_rstd,
    float* out_c2) {
    constexpr int kWarps = kThreads / kWarp;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum_x2 += __shfl_down_sync(kFullMask, sum_x2, offset);
        dot_gx += __shfl_down_sync(kFullMask, dot_gx, offset);
    }
    if (lane == 0) {
        s_warp[warp] = make_float2(sum_x2, dot_gx);
    }
    __syncthreads();

    if (warp == 0) {
        float sx2 = (lane < kWarps) ? s_warp[lane].x : 0.0f;
        float dgx = (lane < kWarps) ? s_warp[lane].y : 0.0f;
        #pragma unroll
        for (int offset = kWarps / 2; offset > 0; offset >>= 1) {
            sx2 += __shfl_down_sync(kFullMask, sx2, offset);
            dgx += __shfl_down_sync(kFullMask, dgx, offset);
        }
        if (lane == 0) {
            const float rstd = rsqrtf(sx2 * inv_c + eps);
            const float c2 = (dgx * inv_c) * (rstd * rstd * rstd);
            *s_bcast_slot = make_float2(rstd, c2);
        }
    }
    __syncthreads();

    const float2 res = *s_bcast_slot;
    *out_rstd = res.x;
    *out_c2 = res.y;
}

// ============================================================================
// Dedicated Software-Pipelined Persistent Kernel for `C = 4,096`:
//   - 1-arg `__launch_bounds__(512)` (eliminates PTX JIT register-spill cliff!).
//   - Caches `weight4[0..1023]` in `16 KiB` shared memory (`s_w4`) to free 8 live
//     registers/thread (`2` blocks/SM = `1,024` threads/SM = 100% occupancy).
//   - Ping-pong `s_bcast[iter & 1]` removes the 3rd `__syncthreads()` per row!
//   - Prefetches `(next_x, next_dy)` BEFORE the block reduction + `st.global.cs.v4.f32`
//     stores so GDDR6 read latency is hidden across all ~205 rows/block!
// ============================================================================
__global__ __launch_bounds__(512) void rmsnorm_bwd_exact_4096_kernel(
    const float4* __restrict__ x4,
    const float4* __restrict__ w4,
    const float4* __restrict__ dy4,
    float4* __restrict__ dx4,
    float4* __restrict__ dweight4,
    int N,
    float eps) {
    constexpr float kInv4096 = 1.0f / 4096.0f;
    __shared__ float4 s_w4[1024];
    __shared__ float2 s_warp[16];
    __shared__ float2 s_bcast[2];

    const unsigned int tid = threadIdx.x;
    s_w4[tid] = __ldg(&w4[tid]);
    s_w4[tid + 512u] = __ldg(&w4[tid + 512u]);
    __syncthreads();

    float4 dw0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 dw1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    int row = static_cast<int>(blockIdx.x);
    if (row < N) {
        const int stride_rows = static_cast<int>(gridDim.x);
        size_t row_base = static_cast<size_t>(row) << 10;

        float4 cx0 = load_in_vec4(&x4[row_base + tid]);
        float4 cdy0 = load_in_vec4(&dy4[row_base + tid]);
        float4 cx1 = load_in_vec4(&x4[row_base + tid + 512u]);
        float4 cdy1 = load_in_vec4(&dy4[row_base + tid + 512u]);
        int iter = 0;

        while (true) {
            const int next_row = row + stride_rows;
            float4 nx0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 ndy0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 nx1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 ndy1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

            if (BWD_PIPELINE && next_row < N) {
                const size_t next_base = static_cast<size_t>(next_row) << 10;
                nx0 = load_in_vec4(&x4[next_base + tid]);
                ndy0 = load_in_vec4(&dy4[next_base + tid]);
                nx1 = load_in_vec4(&x4[next_base + tid + 512u]);
                ndy1 = load_in_vec4(&dy4[next_base + tid + 512u]);
            }

            const float4 wv0 = s_w4[tid];
            const float4 wv1 = s_w4[tid + 512u];

            const float sum_x2 = (fmaf(cx0.x, cx0.x, cx0.y * cx0.y) +
                                  fmaf(cx0.z, cx0.z, cx0.w * cx0.w)) +
                                 (fmaf(cx1.x, cx1.x, cx1.y * cx1.y) +
                                  fmaf(cx1.z, cx1.z, cx1.w * cx1.w));

            const float dot_gx =
                (fmaf(cdy0.x * wv0.x, cx0.x, (cdy0.y * wv0.y) * cx0.y) +
                 fmaf(cdy0.z * wv0.z, cx0.z, (cdy0.w * wv0.w) * cx0.w)) +
                (fmaf(cdy1.x * wv1.x, cx1.x, (cdy1.y * wv1.y) * cx1.y) +
                 fmaf(cdy1.z * wv1.z, cx1.z, (cdy1.w * wv1.w) * cx1.w));

            float rstd = 0.0f;
            float c2 = 0.0f;
            block_allreduce_rms_bwd_pingpong<512>(
                sum_x2, dot_gx, kInv4096, eps, s_warp, &s_bcast[iter & 1], &rstd, &c2);

            dw0.x = fmaf(cdy0.x, cx0.x * rstd, dw0.x);
            dw0.y = fmaf(cdy0.y, cx0.y * rstd, dw0.y);
            dw0.z = fmaf(cdy0.z, cx0.z * rstd, dw0.z);
            dw0.w = fmaf(cdy0.w, cx0.w * rstd, dw0.w);

            dw1.x = fmaf(cdy1.x, cx1.x * rstd, dw1.x);
            dw1.y = fmaf(cdy1.y, cx1.y * rstd, dw1.y);
            dw1.z = fmaf(cdy1.z, cx1.z * rstd, dw1.z);
            dw1.w = fmaf(cdy1.w, cx1.w * rstd, dw1.w);

            const float neg_c2 = -c2;
            const float4 out0 = make_float4(
                fmaf(cdy0.x, rstd * wv0.x, neg_c2 * cx0.x),
                fmaf(cdy0.y, rstd * wv0.y, neg_c2 * cx0.y),
                fmaf(cdy0.z, rstd * wv0.z, neg_c2 * cx0.z),
                fmaf(cdy0.w, rstd * wv0.w, neg_c2 * cx0.w));
            const float4 out1 = make_float4(
                fmaf(cdy1.x, rstd * wv1.x, neg_c2 * cx1.x),
                fmaf(cdy1.y, rstd * wv1.y, neg_c2 * cx1.y),
                fmaf(cdy1.z, rstd * wv1.z, neg_c2 * cx1.z),
                fmaf(cdy1.w, rstd * wv1.w, neg_c2 * cx1.w));

            store_streaming_float4(&dx4[row_base + tid], out0);
            store_streaming_float4(&dx4[row_base + tid + 512u], out1);

            if (next_row >= N) {
                break;
            }
            row = next_row;
            row_base = static_cast<size_t>(row) << 10;
            if (BWD_PIPELINE) {
                cx0 = nx0; cdy0 = ndy0; cx1 = nx1; cdy1 = ndy1;
            } else {
                cx0 = load_in_vec4(&x4[row_base + tid]);
                cdy0 = load_in_vec4(&dy4[row_base + tid]);
                cx1 = load_in_vec4(&x4[row_base + tid + 512u]);
                cdy1 = load_in_vec4(&dy4[row_base + tid + 512u]);
            }
            ++iter;
        }
    }

    if (gridDim.x == 1u) {
        dweight4[tid] = dw0;
        dweight4[tid + 512u] = dw1;
        return;
    }

    const size_t slot_base = static_cast<size_t>(blockIdx.x) * 1024u;
    g_partial_dw4[slot_base + tid] = dw0;
    g_partial_dw4[slot_base + tid + 512u] = dw1;
}

// ============================================================================
// Templated Persistent Register-Cached Kernel for Aligned `C <= 8,192` (`C != 4096`):
//   1-arg `__launch_bounds__(kThreads)` + shared `s_w4` + race-free 2-barrier ping-pong!
// ============================================================================
template <int kThreads, int kVecs, bool kFullRow>
__global__ __launch_bounds__(kThreads) void rmsnorm_bwd_persistent_vec4_kernel(
    const float4* __restrict__ x4,
    const float4* __restrict__ w4,
    const float4* __restrict__ dy4,
    float4* __restrict__ dx4,
    float4* __restrict__ dweight4,
    int N,
    int c4,
    float inv_c,
    float eps) {
    __shared__ float4 s_w4[kThreads * kVecs];
    __shared__ float2 s_warp[kThreads / kWarp];
    __shared__ float2 s_bcast[2];

    const int tid = static_cast<int>(threadIdx.x);
    const int num_blocks = static_cast<int>(gridDim.x);
    const size_t stride_c4 = static_cast<size_t>(c4);

    float4 dw[kVecs];
    #pragma unroll
    for (int v = 0; v < kVecs; ++v) {
        const int col4 = v * kThreads + tid;
        s_w4[col4] = (kFullRow || col4 < c4)
                         ? __ldg(&w4[col4])
                         : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        dw[v] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    __syncthreads();

    int iter = 0;
    for (int row = static_cast<int>(blockIdx.x); row < N; row += num_blocks, ++iter) {
        const size_t row_off4 = static_cast<size_t>(row) * stride_c4;
        const float4* __restrict__ x_row4 = x4 + row_off4;
        const float4* __restrict__ dy_row4 = dy4 + row_off4;
        float4* __restrict__ dx_row4 = dx4 + row_off4;

        float4 xv[kVecs];
        float4 dyv[kVecs];
        float sum_x2 = 0.0f;
        float dot_gx = 0.0f;

        #pragma unroll
        for (int v = 0; v < kVecs; ++v) {
            const int col4 = v * kThreads + tid;
            if (kFullRow || col4 < c4) {
                xv[v] = load_in_vec4(&x_row4[col4]);
                dyv[v] = load_in_vec4(&dy_row4[col4]);
                const float4 wv = s_w4[col4];

                sum_x2 += fmaf(xv[v].x, xv[v].x, xv[v].y * xv[v].y) +
                          fmaf(xv[v].z, xv[v].z, xv[v].w * xv[v].w);

                dot_gx += fmaf(dyv[v].x * wv.x, xv[v].x, (dyv[v].y * wv.y) * xv[v].y) +
                          fmaf(dyv[v].z * wv.z, xv[v].z, (dyv[v].w * wv.w) * xv[v].w);
            } else {
                xv[v] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                dyv[v] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }

        float rstd = 0.0f;
        float c2 = 0.0f;
        block_allreduce_rms_bwd_pingpong<kThreads>(
            sum_x2, dot_gx, inv_c, eps, s_warp, &s_bcast[iter & 1], &rstd, &c2);

        const float neg_c2 = -c2;
        #pragma unroll
        for (int v = 0; v < kVecs; ++v) {
            const int col4 = v * kThreads + tid;
            if (kFullRow || col4 < c4) {
                const float4 wv = s_w4[col4];
                dw[v].x = fmaf(dyv[v].x, xv[v].x * rstd, dw[v].x);
                dw[v].y = fmaf(dyv[v].y, xv[v].y * rstd, dw[v].y);
                dw[v].z = fmaf(dyv[v].z, xv[v].z * rstd, dw[v].z);
                dw[v].w = fmaf(dyv[v].w, xv[v].w * rstd, dw[v].w);

                float4 out_dx;
                out_dx.x = fmaf(dyv[v].x, rstd * wv.x, neg_c2 * xv[v].x);
                out_dx.y = fmaf(dyv[v].y, rstd * wv.y, neg_c2 * xv[v].y);
                out_dx.z = fmaf(dyv[v].z, rstd * wv.z, neg_c2 * xv[v].z);
                out_dx.w = fmaf(dyv[v].w, rstd * wv.w, neg_c2 * xv[v].w);
                store_streaming_float4(&dx_row4[col4], out_dx);
            }
        }
    }

    if (num_blocks == 1) {
        #pragma unroll
        for (int v = 0; v < kVecs; ++v) {
            const int col4 = v * kThreads + tid;
            if (kFullRow || col4 < c4) {
                dweight4[col4] = dw[v];
            }
        }
        return;
    }

    float4* block_partial = g_partial_dw4 + static_cast<size_t>(blockIdx.x) * stride_c4;
    #pragma unroll
    for (int v = 0; v < kVecs; ++v) {
        const int col4 = v * kThreads + tid;
        if (kFullRow || col4 < c4) {
            block_partial[col4] = dw[v];
        }
    }
}

// ============================================================================
// Full-GPU Parallel 2D L2 Partial Reduction (`64` blocks on `C = 4,096` across
// all 40 SMs instead of `4` blocks!): `16` `float4` cols x `8` row-workers!
// ============================================================================
__global__ __launch_bounds__(128) void rmsnorm_bwd_reduce_dw4_2d_kernel(
    float4* __restrict__ dweight4,
    int num_blocks,
    int c4) {
    __shared__ float4 s_dw[8][16];

    const int tid = static_cast<int>(threadIdx.x);
    const int tx = tid & 15;   // 0..15 (`float4` column -> 256B coalesced L2 read!)
    const int ty = tid >> 4;   // 0..7  (row worker)
    const int col4 = static_cast<int>(blockIdx.x) * 16 + tx;

    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (col4 < c4) {
        const size_t stride_c4 = static_cast<size_t>(c4);
        for (int b = ty; b < num_blocks; b += 8) {
            const float4 p = __ldg(&g_partial_dw4[static_cast<size_t>(b) * stride_c4 + col4]);
            acc.x += p.x; acc.y += p.y; acc.z += p.z; acc.w += p.w;
        }
    }

    s_dw[ty][tx] = acc;
    __syncthreads();

    if (ty == 0 && col4 < c4) {
        float4 out = s_dw[0][tx];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            const float4 p = s_dw[w][tx];
            out.x += p.x; out.y += p.y; out.z += p.z; out.w += p.w;
        }
        dweight4[col4] = out;
    }
}

// ============================================================================
// General Fallback for odd `C`, `C > 8,192` (up to `16,384`), or misaligned pointers!
// Reuses `reinterpret_cast<float*>(g_partial_dw4)` (`80 * 16,384` floats = 5.0 MiB)!
// ============================================================================
__global__ __launch_bounds__(256) void rmsnorm_bwd_general_kernel(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ dy,
    float* __restrict__ dx,
    float* __restrict__ dweight,
    int N,
    int C,
    float inv_c,
    float eps) {
    __shared__ float2 s_warp[8];
    __shared__ float2 s_bcast[2];

    const int tid = static_cast<int>(threadIdx.x);
    const int num_blocks = static_cast<int>(gridDim.x);
    const size_t stride_c = static_cast<size_t>(C);

    float* partial_scalar_base = reinterpret_cast<float*>(g_partial_dw4);
    float* my_dw = (num_blocks == 1)
                       ? dweight
                       : (partial_scalar_base + static_cast<size_t>(blockIdx.x) * stride_c);
    for (int j = tid; j < C; j += 256) {
        my_dw[j] = 0.0f;
    }
    __syncthreads();

    int iter = 0;
    for (int row = static_cast<int>(blockIdx.x); row < N; row += num_blocks, ++iter) {
        const size_t row_off = static_cast<size_t>(row) * stride_c;
        const float* __restrict__ x_row = x + row_off;
        const float* __restrict__ dy_row = dy + row_off;
        float* __restrict__ dx_row = dx + row_off;

        float sum_x2 = 0.0f;
        float dot_gx = 0.0f;
        for (int j = tid; j < C; j += 256) {
            const float xv = __ldg(&x_row[j]);
            const float dyv = __ldg(&dy_row[j]);
            const float wv = __ldg(&weight[j]);
            sum_x2 = fmaf(xv, xv, sum_x2);
            dot_gx = fmaf(dyv * wv, xv, dot_gx);
        }

        float rstd = 0.0f;
        float c2 = 0.0f;
        block_allreduce_rms_bwd_pingpong<256>(
            sum_x2, dot_gx, inv_c, eps, s_warp, &s_bcast[iter & 1], &rstd, &c2);

        for (int j = tid; j < C; j += 256) {
            const float xv = __ldg(&x_row[j]);
            const float dyv = __ldg(&dy_row[j]);
            const float wv = __ldg(&weight[j]);
            my_dw[j] = fmaf(dyv, xv * rstd, my_dw[j]);
            store_streaming_f32(&dx_row[j], fmaf(rstd * dyv, wv, -c2 * xv));
        }
    }
}

__global__ __launch_bounds__(256) void rmsnorm_bwd_reduce_dw_scalar_kernel(
    float* __restrict__ dweight,
    int num_blocks,
    int C) {
    const int col = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (col >= C) {
        return;
    }

    const float* partial_scalar_base = reinterpret_cast<const float*>(g_partial_dw4);
    const size_t stride_c = static_cast<size_t>(C);
    float acc = 0.0f;
    for (int b = 0; b < num_blocks; ++b) {
        acc += __ldg(&partial_scalar_base[static_cast<size_t>(b) * stride_c + col]);
    }
    dweight[col] = acc;
}

template <int kThreads, int kVecs>
void launch_persistent_vec4(const float4* x4,
                            const float4* w4,
                            const float4* dy4,
                            float4* dx4,
                            float4* dweight4,
                            int N,
                            int c4,
                            float inv_c,
                            float eps) {
    constexpr int kMaxBlocksForShape = (kThreads == 512) ? 80 : 160;
    const int blocks = (N < kMaxBlocksForShape) ? N : kMaxBlocksForShape;
    const bool full_row = (c4 == kThreads * kVecs);

    if (full_row) {
        rmsnorm_bwd_persistent_vec4_kernel<kThreads, kVecs, true>
            <<<static_cast<unsigned int>(blocks), kThreads>>>(
                x4, w4, dy4, dx4, dweight4, N, c4, inv_c, eps);
    } else {
        rmsnorm_bwd_persistent_vec4_kernel<kThreads, kVecs, false>
            <<<static_cast<unsigned int>(blocks), kThreads>>>(
                x4, w4, dy4, dx4, dweight4, N, c4, inv_c, eps);
    }

    if (blocks > 1) {
        const unsigned int red_blocks = static_cast<unsigned int>((c4 + 15) / 16);
        rmsnorm_bwd_reduce_dw4_2d_kernel<<<red_blocks, 128>>>(dweight4, blocks, c4);
    }
}

}  // namespace

// x, weight, dy, dx, dweight are device pointers
extern "C" void solve(const float* x,
                      const float* weight,
                      const float* dy,
                      float* dx,
                      float* dweight,
                      int N,
                      int C,
                      float eps) {
    if (N <= 0 || C <= 0) {
        return;
    }

    const bool aligned_16 =
        (((reinterpret_cast<uintptr_t>(x) |
           reinterpret_cast<uintptr_t>(weight) |
           reinterpret_cast<uintptr_t>(dy) |
           reinterpret_cast<uintptr_t>(dx) |
           reinterpret_cast<uintptr_t>(dweight)) &
          15u) == 0u);

    const float inv_c = 1.0f / static_cast<float>(C);

    if (aligned_16 && (C & 3) == 0 && C <= 8192) {
        const int c4 = C >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(x);
        const float4* w4 = reinterpret_cast<const float4*>(weight);
        const float4* dy4 = reinterpret_cast<const float4*>(dy);
        float4* dx4 = reinterpret_cast<float4*>(dx);
        float4* dw4 = reinterpret_cast<float4*>(dweight);

        if (C == 4096) {
            const int blocks = (N < 80) ? N : 80;
            rmsnorm_bwd_exact_4096_kernel<<<static_cast<unsigned int>(blocks), 512>>>(
                x4, w4, dy4, dx4, dw4, N, eps);
            if (blocks > 1) {
                rmsnorm_bwd_reduce_dw4_2d_kernel<<<64, 128>>>(dw4, blocks, 1024);
            }
            return;
        }

        if (c4 <= 256) {
            launch_persistent_vec4<256, 1>(x4, w4, dy4, dx4, dw4, N, c4, inv_c, eps);
        } else if (c4 <= 512) {
            launch_persistent_vec4<256, 2>(x4, w4, dy4, dx4, dw4, N, c4, inv_c, eps);
        } else if (c4 <= 1024) {
            launch_persistent_vec4<512, 2>(x4, w4, dy4, dx4, dw4, N, c4, inv_c, eps);
        } else {
            launch_persistent_vec4<512, 4>(x4, w4, dy4, dx4, dw4, N, c4, inv_c, eps);
        }
        return;
    }

    const int blocks = (N < kMaxGeneralBlocks) ? N : kMaxGeneralBlocks;
    rmsnorm_bwd_general_kernel<<<static_cast<unsigned int>(blocks), 256>>>(
        x, weight, dy, dx, dweight, N, C, inv_c, eps);
    if (blocks > 1) {
        const unsigned int red_blocks = static_cast<unsigned int>((C + 255) / 256);
        rmsnorm_bwd_reduce_dw_scalar_kernel<<<red_blocks, 256>>>(dweight, blocks, C);
    }
}
