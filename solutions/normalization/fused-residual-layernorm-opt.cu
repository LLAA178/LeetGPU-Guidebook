#include <cuda_runtime.h>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace {

constexpr int kWarpSize = 32;
constexpr unsigned kFullMask = 0xffffffffu;

__device__ __forceinline__ float4 load_cs_v4(const float4* ptr) {
#ifdef __CUDA_ARCH__
    float4 v;
    asm("ld.global.cs.v4.f32 {%0, %1, %2, %3}, [%4];"
        : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
        : "l"(ptr));
    return v;
#else
    return *ptr;
#endif
}

__device__ __forceinline__ float4 load_in_v4(const float4* ptr, bool pin_l2) {
    return pin_l2 ? __ldg(ptr) : load_cs_v4(ptr);
}

__device__ __forceinline__ void store_cs_v4(float4* ptr, const float4& v) {
#ifdef __CUDA_ARCH__
    asm("st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};"
        :
        : "l"(ptr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)
        : "memory");
#else
    *ptr = v;
#endif
}

__device__ __forceinline__ float fast_rsqrt_f32(float x) {
#ifdef __CUDA_ARCH__
    float r;
    asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    r = r * fmaf(-0.5f * x, r * r, 1.5f);
    return r;
#else
    return 1.0f / std::sqrt(x);
#endif
}

// Single-reduction dual-scalar FP32 block allreduce (ONLY 2 `__syncthreads()` barriers per row!):
// Computes exact row-element-0 shifted `(mean, rstd)` immune to large DC offsets (e.g. mean = 500)!
template <int kThreads>
__device__ __forceinline__ void block_allreduce_shifted_stats(
    float sum_d,
    float sum_d2,
    float anchor,
    float inv_c,
    float eps,
    float2* s_warp,
    float2* s_bcast,
    float* mean_row,
    float* rstd_row,
    float* out_mu,
    float* out_r) {
    constexpr int kWarps = kThreads / kWarpSize;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & (kWarpSize - 1);
    const int warp = tid >> 5;

    #pragma unroll
    for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
        sum_d += __shfl_down_sync(kFullMask, sum_d, offset);
        sum_d2 += __shfl_down_sync(kFullMask, sum_d2, offset);
    }
    if (lane == 0) {
        s_warp[warp] = make_float2(sum_d, sum_d2);
    }
    __syncthreads();

    if (warp == 0) {
        float bd = (lane < kWarps) ? s_warp[lane].x : 0.0f;
        float bd2 = (lane < kWarps) ? s_warp[lane].y : 0.0f;
        #pragma unroll
        for (int offset = kWarps / 2; offset > 0; offset >>= 1) {
            bd += __shfl_down_sync(kFullMask, bd, offset);
            bd2 += __shfl_down_sync(kFullMask, bd2, offset);
        }
        if (lane == 0) {
            const float mean_d = bd * inv_c;
            const float mu = anchor + mean_d;
            const float var = fmaxf(fmaf(-mean_d, mean_d, bd2 * inv_c), 0.0f);
            const float r = fast_rsqrt_f32(var + eps);
            *s_bcast = make_float2(mu, r);
            *mean_row = mu;
            *rstd_row = r;
        }
    }
    __syncthreads();

    const float2 res = *s_bcast;
    *out_mu = res.x;
    *out_r = res.y;
}

// ============================================================================
// High-Occupancy 512-Thread Single-Reduction Kernel for Official `C = 4,096`:
// - 512 threads x 2 float4s = 8 floats/thread -> ONLY ~37 registers/thread =
//   2 blocks/SM = 1,024 threads/SM = 100% SM warp occupancy on Tesla T4!
// - Row-element-0 shifted single reduction cuts `__syncthreads()` barriers in
//   half (4 -> 2) while retaining full precision on large DC offsets (mean = 500).
// - Pins first 96 rows (3.0 MiB of x + residual) in L2 for warm-L2 reuse and
//   streams remaining rows + all outputs (`st.global.cs.v4.f32`)!
// ============================================================================
__global__ __launch_bounds__(512) void fused_layernorm_exact_4096_kernel(
    const float4* __restrict__ x4,
    const float4* __restrict__ res4,
    const float4* __restrict__ gamma4,
    const float4* __restrict__ beta4,
    float4* __restrict__ y4,
    float4* __restrict__ res_out4,
    float* __restrict__ mean,
    float* __restrict__ rstd,
    float eps) {
    constexpr float kInv4096 = 1.0f / 4096.0f;
    __shared__ float2 s_warp[16];
    __shared__ float2 s_bcast;

    const unsigned int tid = threadIdx.x;
    const unsigned int row = blockIdx.x;
    const size_t row_base = static_cast<size_t>(row) << 10;
    const bool pin_l2 = (row < 96u);

    const float anchor = __ldg(reinterpret_cast<const float*>(&x4[row_base])) +
                         __ldg(reinterpret_cast<const float*>(&res4[row_base]));

    const float4 x0 = load_in_v4(&x4[row_base + tid], pin_l2);
    const float4 r0 = load_in_v4(&res4[row_base + tid], pin_l2);
    const float4 x1 = load_in_v4(&x4[row_base + tid + 512u], pin_l2);
    const float4 r1 = load_in_v4(&res4[row_base + tid + 512u], pin_l2);

    const float4 h0 = make_float4(x0.x + r0.x, x0.y + r0.y, x0.z + r0.z, x0.w + r0.w);
    const float4 h1 = make_float4(x1.x + r1.x, x1.y + r1.y, x1.z + r1.z, x1.w + r1.w);

    store_cs_v4(&res_out4[row_base + tid], h0);
    store_cs_v4(&res_out4[row_base + tid + 512u], h1);

    const float d0x = h0.x - anchor, d0y = h0.y - anchor, d0z = h0.z - anchor, d0w = h0.w - anchor;
    const float d1x = h1.x - anchor, d1y = h1.y - anchor, d1z = h1.z - anchor, d1w = h1.w - anchor;

    const float sum_d = ((d0x + d0y) + (d0z + d0w)) + ((d1x + d1y) + (d1z + d1w));
    const float sum_d2 = (fmaf(d0x, d0x, d0y * d0y) + fmaf(d0z, d0z, d0w * d0w)) +
                         (fmaf(d1x, d1x, d1y * d1y) + fmaf(d1z, d1z, d1w * d1w));

    float mu = 0.0f;
    float r = 0.0f;
    block_allreduce_shifted_stats<512>(
        sum_d, sum_d2, anchor, kInv4096, eps, s_warp, &s_bcast, &mean[row], &rstd[row], &mu, &r);

    {
        const float4 g0 = __ldg(&gamma4[tid]);
        const float4 b0 = __ldg(&beta4[tid]);
        store_cs_v4(&y4[row_base + tid], make_float4(
            fmaf((h0.x - mu) * r, g0.x, b0.x), fmaf((h0.y - mu) * r, g0.y, b0.y),
            fmaf((h0.z - mu) * r, g0.z, b0.z), fmaf((h0.w - mu) * r, g0.w, b0.w)));
    }
    {
        const float4 g1 = __ldg(&gamma4[tid + 512u]);
        const float4 b1 = __ldg(&beta4[tid + 512u]);
        store_cs_v4(&y4[row_base + tid + 512u], make_float4(
            fmaf((h1.x - mu) * r, g1.x, b1.x), fmaf((h1.y - mu) * r, g1.y, b1.y),
            fmaf((h1.z - mu) * r, g1.z, b1.z), fmaf((h1.w - mu) * r, g1.w, b1.w)));
    }
}

// Register-cached single-reduction float4 kernel for aligned `C <= 8,192` (`C != 4096`).
template <int kThreads, int kVecs, bool kExact>
__global__ __launch_bounds__(kThreads) void fused_layernorm_reg_vec4_kernel(
    const float4* __restrict__ x4,
    const float4* __restrict__ res4,
    const float4* __restrict__ gamma4,
    const float4* __restrict__ beta4,
    float4* __restrict__ y4,
    float4* __restrict__ res_out4,
    float* __restrict__ mean,
    float* __restrict__ rstd,
    int vec_cols,
    int pin_rows,
    float inv_c,
    float eps) {
    constexpr int kWarps = kThreads / kWarpSize;
    __shared__ float2 s_warp[kWarps];
    __shared__ float2 s_bcast;

    const int tid = static_cast<int>(threadIdx.x);
    const unsigned int row = blockIdx.x;
    const size_t row_base = static_cast<size_t>(row) * static_cast<size_t>(vec_cols);
    const float4* __restrict__ row_x4 = x4 + row_base;
    const float4* __restrict__ row_res4 = res4 + row_base;
    float4* __restrict__ row_res_out4 = res_out4 + row_base;
    float4* __restrict__ row_y4 = y4 + row_base;
    const bool pin_l2 = (static_cast<int>(row) < pin_rows);

    const float anchor = __ldg(reinterpret_cast<const float*>(row_x4)) +
                         __ldg(reinterpret_cast<const float*>(row_res4));

    float4 h_reg[kVecs];
    float sum_d = 0.0f;
    float sum_d2 = 0.0f;

    #pragma unroll
    for (int v = 0; v < kVecs; ++v) {
        const int col4 = v * kThreads + tid;
        if (kExact || col4 < vec_cols) {
            const float4 xv = load_in_v4(&row_x4[col4], pin_l2);
            const float4 rv = load_in_v4(&row_res4[col4], pin_l2);
            const float4 hv = make_float4(xv.x + rv.x, xv.y + rv.y, xv.z + rv.z, xv.w + rv.w);
            store_cs_v4(&row_res_out4[col4], hv);
            h_reg[v] = hv;

            const float dx = hv.x - anchor;
            const float dy = hv.y - anchor;
            const float dz = hv.z - anchor;
            const float dw = hv.w - anchor;
            sum_d += (dx + dy) + (dz + dw);
            sum_d2 += fmaf(dx, dx, dy * dy) + fmaf(dz, dz, dw * dw);
        } else {
            h_reg[v] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }

    float mu = 0.0f;
    float r = 0.0f;
    block_allreduce_shifted_stats<kThreads>(
        sum_d, sum_d2, anchor, inv_c, eps, s_warp, &s_bcast, &mean[row], &rstd[row], &mu, &r);

    #pragma unroll
    for (int v = 0; v < kVecs; ++v) {
        const int col4 = v * kThreads + tid;
        if (kExact || col4 < vec_cols) {
            const float4 gv = __ldg(&gamma4[col4]);
            const float4 bv = __ldg(&beta4[col4]);
            store_cs_v4(&row_y4[col4], make_float4(
                fmaf((h_reg[v].x - mu) * r, gv.x, bv.x),
                fmaf((h_reg[v].y - mu) * r, gv.y, bv.y),
                fmaf((h_reg[v].z - mu) * r, gv.z, bv.z),
                fmaf((h_reg[v].w - mu) * r, gv.w, bv.w)));
        }
    }
}

// Single-pass dynamic shared-memory cached float4 kernel for `8,192 < C <= 12,000` (zero FP64!).
template <int kThreads>
__global__ __launch_bounds__(kThreads) void fused_layernorm_smem_vec4_kernel(
    const float4* __restrict__ x4,
    const float4* __restrict__ res4,
    const float4* __restrict__ gamma4,
    const float4* __restrict__ beta4,
    float4* __restrict__ y4,
    float4* __restrict__ res_out4,
    float* __restrict__ mean,
    float* __restrict__ rstd,
    int vec_cols,
    float inv_c,
    float eps) {
    constexpr int kWarps = kThreads / kWarpSize;
    __shared__ float2 s_warp[kWarps];
    __shared__ float2 s_bcast;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    float4* s_h4 = reinterpret_cast<float4*>(smem_raw);

    const int tid = static_cast<int>(threadIdx.x);
    const unsigned int row = blockIdx.x;
    const size_t row_base = static_cast<size_t>(row) * static_cast<size_t>(vec_cols);
    const float4* __restrict__ row_x4 = x4 + row_base;
    const float4* __restrict__ row_res4 = res4 + row_base;
    float4* __restrict__ row_res_out4 = res_out4 + row_base;
    float4* __restrict__ row_y4 = y4 + row_base;

    const float anchor = __ldg(reinterpret_cast<const float*>(row_x4)) +
                         __ldg(reinterpret_cast<const float*>(row_res4));

    float sum_d = 0.0f;
    float sum_d2 = 0.0f;
    for (int col4 = tid; col4 < vec_cols; col4 += kThreads) {
        const float4 xv = load_cs_v4(&row_x4[col4]);
        const float4 rv = load_cs_v4(&row_res4[col4]);
        const float4 hv = make_float4(xv.x + rv.x, xv.y + rv.y, xv.z + rv.z, xv.w + rv.w);
        store_cs_v4(&row_res_out4[col4], hv);
        s_h4[col4] = hv;

        const float dx = hv.x - anchor;
        const float dy = hv.y - anchor;
        const float dz = hv.z - anchor;
        const float dw = hv.w - anchor;
        sum_d += (dx + dy) + (dz + dw);
        sum_d2 += fmaf(dx, dx, dy * dy) + fmaf(dz, dz, dw * dw);
    }

    float mu = 0.0f;
    float r = 0.0f;
    block_allreduce_shifted_stats<kThreads>(
        sum_d, sum_d2, anchor, inv_c, eps, s_warp, &s_bcast, &mean[row], &rstd[row], &mu, &r);

    for (int col4 = tid; col4 < vec_cols; col4 += kThreads) {
        const float4 hv = s_h4[col4];
        const float4 gv = __ldg(&gamma4[col4]);
        const float4 bv = __ldg(&beta4[col4]);
        store_cs_v4(&row_y4[col4], make_float4(
            fmaf((hv.x - mu) * r, gv.x, bv.x),
            fmaf((hv.y - mu) * r, gv.y, bv.y),
            fmaf((hv.z - mu) * r, gv.z, bv.z),
            fmaf((hv.w - mu) * r, gv.w, bv.w)));
    }
}

// Pure-FP32 shifted two-pass fallback for ultra-wide `C > 12,000` (zero FP64 instructions!).
template <int kThreads>
__global__ __launch_bounds__(kThreads) void fused_layernorm_twopass_vec4_kernel(
    const float4* __restrict__ x4,
    const float4* __restrict__ res4,
    const float4* __restrict__ gamma4,
    const float4* __restrict__ beta4,
    float4* __restrict__ y4,
    float4* __restrict__ res_out4,
    float* __restrict__ mean,
    float* __restrict__ rstd,
    int vec_cols,
    float inv_c,
    float eps) {
    constexpr int kWarps = kThreads / kWarpSize;
    __shared__ float2 s_warp[kWarps];
    __shared__ float2 s_bcast;

    const int tid = static_cast<int>(threadIdx.x);
    const unsigned int row = blockIdx.x;
    const size_t row_base = static_cast<size_t>(row) * static_cast<size_t>(vec_cols);
    const float4* __restrict__ row_x4 = x4 + row_base;
    const float4* __restrict__ row_res4 = res4 + row_base;
    float4* __restrict__ row_res_out4 = res_out4 + row_base;
    float4* __restrict__ row_y4 = y4 + row_base;

    const float anchor = __ldg(reinterpret_cast<const float*>(row_x4)) +
                         __ldg(reinterpret_cast<const float*>(row_res4));

    float sum_d = 0.0f;
    float sum_d2 = 0.0f;
    for (int col4 = tid; col4 < vec_cols; col4 += kThreads) {
        const float4 xv = __ldg(&row_x4[col4]);
        const float4 rv = __ldg(&row_res4[col4]);
        const float4 hv = make_float4(xv.x + rv.x, xv.y + rv.y, xv.z + rv.z, xv.w + rv.w);
        row_res_out4[col4] = hv;

        const float dx = hv.x - anchor;
        const float dy = hv.y - anchor;
        const float dz = hv.z - anchor;
        const float dw = hv.w - anchor;
        sum_d += (dx + dy) + (dz + dw);
        sum_d2 += fmaf(dx, dx, dy * dy) + fmaf(dz, dz, dw * dw);
    }

    float mu = 0.0f;
    float r = 0.0f;
    block_allreduce_shifted_stats<kThreads>(
        sum_d, sum_d2, anchor, inv_c, eps, s_warp, &s_bcast, &mean[row], &rstd[row], &mu, &r);

    for (int col4 = tid; col4 < vec_cols; col4 += kThreads) {
        const float4 hv = row_res_out4[col4];
        const float4 gv = __ldg(&gamma4[col4]);
        const float4 bv = __ldg(&beta4[col4]);
        store_cs_v4(&row_y4[col4], make_float4(
            fmaf((hv.x - mu) * r, gv.x, bv.x),
            fmaf((hv.y - mu) * r, gv.y, bv.y),
            fmaf((hv.z - mu) * r, gv.z, bv.z),
            fmaf((hv.w - mu) * r, gv.w, bv.w)));
    }
}

template <int kThreads>
__global__ __launch_bounds__(kThreads) void fused_layernorm_smem_scalar_kernel(
    const float* __restrict__ x,
    const float* __restrict__ residual,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    float* __restrict__ y,
    float* __restrict__ residual_out,
    float* __restrict__ mean,
    float* __restrict__ rstd,
    int C,
    float inv_c,
    float eps) {
    constexpr int kWarps = kThreads / kWarpSize;
    __shared__ float2 s_warp[kWarps];
    __shared__ float2 s_bcast;
    extern __shared__ float s_h[];

    const int tid = static_cast<int>(threadIdx.x);
    const unsigned int row = blockIdx.x;
    const size_t row_base = static_cast<size_t>(row) * static_cast<size_t>(C);
    const float* __restrict__ row_x = x + row_base;
    const float* __restrict__ row_res = residual + row_base;
    float* __restrict__ row_res_out = residual_out + row_base;
    float* __restrict__ row_y = y + row_base;

    const float anchor = __ldg(&row_x[0]) + __ldg(&row_res[0]);
    float sum_d = 0.0f;
    float sum_d2 = 0.0f;
    for (int j = tid; j < C; j += kThreads) {
        const float h = __ldg(&row_x[j]) + __ldg(&row_res[j]);
        row_res_out[j] = h;
        s_h[j] = h;
        const float d = h - anchor;
        sum_d += d;
        sum_d2 = fmaf(d, d, sum_d2);
    }

    float mu = 0.0f;
    float r = 0.0f;
    block_allreduce_shifted_stats<kThreads>(
        sum_d, sum_d2, anchor, inv_c, eps, s_warp, &s_bcast, &mean[row], &rstd[row], &mu, &r);

    for (int j = tid; j < C; j += kThreads) {
        row_y[j] = fmaf((s_h[j] - mu) * r, __ldg(&gamma[j]), __ldg(&beta[j]));
    }
}

template <int kThreads>
__global__ __launch_bounds__(kThreads) void fused_layernorm_twopass_scalar_kernel(
    const float* __restrict__ x,
    const float* __restrict__ residual,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    float* __restrict__ y,
    float* __restrict__ residual_out,
    float* __restrict__ mean,
    float* __restrict__ rstd,
    int C,
    float inv_c,
    float eps) {
    constexpr int kWarps = kThreads / kWarpSize;
    __shared__ float2 s_warp[kWarps];
    __shared__ float2 s_bcast;

    const int tid = static_cast<int>(threadIdx.x);
    const unsigned int row = blockIdx.x;
    const size_t row_base = static_cast<size_t>(row) * static_cast<size_t>(C);
    const float* __restrict__ row_x = x + row_base;
    const float* __restrict__ row_res = residual + row_base;
    float* __restrict__ row_res_out = residual_out + row_base;
    float* __restrict__ row_y = y + row_base;

    const float anchor = __ldg(&row_x[0]) + __ldg(&row_res[0]);
    float sum_d = 0.0f;
    float sum_d2 = 0.0f;
    for (int j = tid; j < C; j += kThreads) {
        const float h = __ldg(&row_x[j]) + __ldg(&row_res[j]);
        row_res_out[j] = h;
        const float d = h - anchor;
        sum_d += d;
        sum_d2 = fmaf(d, d, sum_d2);
    }

    float mu = 0.0f;
    float r = 0.0f;
    block_allreduce_shifted_stats<kThreads>(
        sum_d, sum_d2, anchor, inv_c, eps, s_warp, &s_bcast, &mean[row], &rstd[row], &mu, &r);

    for (int j = tid; j < C; j += kThreads) {
        const float h = row_res_out[j];
        row_y[j] = fmaf((h - mu) * r, __ldg(&gamma[j]), __ldg(&beta[j]));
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

// x, residual, gamma, beta, y, residual_out, mean, rstd are device pointers
extern "C" void solve(const float* x, const float* residual, const float* gamma, const float* beta,
                      float* y, float* residual_out, float* mean, float* rstd, int N, int C,
                      float eps) {
    if (N <= 0 || C <= 0) {
        return;
    }

    const float inv_c = 1.0f / static_cast<float>(C);

    if ((C & 3) == 0 && is_aligned_16b(x, residual, gamma, beta, y, residual_out)) {
        const int vec_cols = C >> 2;
        const int pin_rows = (3 * 1024 * 1024) / (2 * C * static_cast<int>(sizeof(float)));
        const float4* x4 = reinterpret_cast<const float4*>(x);
        const float4* res4 = reinterpret_cast<const float4*>(residual);
        const float4* gamma4 = reinterpret_cast<const float4*>(gamma);
        const float4* beta4 = reinterpret_cast<const float4*>(beta);
        float4* y4 = reinterpret_cast<float4*>(y);
        float4* res_out4 = reinterpret_cast<float4*>(residual_out);

        if (C == 4096) {
            fused_layernorm_exact_4096_kernel<<<N, 512>>>(
                x4, res4, gamma4, beta4, y4, res_out4, mean, rstd, eps);
        } else if (C <= 1024) {
            if (C == 1024) {
                fused_layernorm_reg_vec4_kernel<256, 1, true><<<N, 256>>>(
                    x4, res4, gamma4, beta4, y4, res_out4, mean, rstd, vec_cols, pin_rows, inv_c, eps);
            } else {
                fused_layernorm_reg_vec4_kernel<256, 1, false><<<N, 256>>>(
                    x4, res4, gamma4, beta4, y4, res_out4, mean, rstd, vec_cols, pin_rows, inv_c, eps);
            }
        } else if (C <= 2048) {
            if (C == 2048) {
                fused_layernorm_reg_vec4_kernel<256, 2, true><<<N, 256>>>(
                    x4, res4, gamma4, beta4, y4, res_out4, mean, rstd, vec_cols, pin_rows, inv_c, eps);
            } else {
                fused_layernorm_reg_vec4_kernel<256, 2, false><<<N, 256>>>(
                    x4, res4, gamma4, beta4, y4, res_out4, mean, rstd, vec_cols, pin_rows, inv_c, eps);
            }
        } else if (C < 4096) {
            fused_layernorm_reg_vec4_kernel<512, 2, false><<<N, 512>>>(
                x4, res4, gamma4, beta4, y4, res_out4, mean, rstd, vec_cols, pin_rows, inv_c, eps);
        } else if (C <= 8192) {
            if (C == 8192) {
                fused_layernorm_reg_vec4_kernel<512, 4, true><<<N, 512>>>(
                    x4, res4, gamma4, beta4, y4, res_out4, mean, rstd, vec_cols, pin_rows, inv_c, eps);
            } else {
                fused_layernorm_reg_vec4_kernel<512, 4, false><<<N, 512>>>(
                    x4, res4, gamma4, beta4, y4, res_out4, mean, rstd, vec_cols, pin_rows, inv_c, eps);
            }
        } else if (C <= 12000) {
            const size_t smem_bytes = static_cast<size_t>(C) * sizeof(float);
            fused_layernorm_smem_vec4_kernel<512><<<N, 512, smem_bytes>>>(
                x4, res4, gamma4, beta4, y4, res_out4, mean, rstd, vec_cols, inv_c, eps);
        } else {
            fused_layernorm_twopass_vec4_kernel<512><<<N, 512>>>(
                x4, res4, gamma4, beta4, y4, res_out4, mean, rstd, vec_cols, inv_c, eps);
        }
        return;
    }

    if (C <= 12000) {
        const size_t smem_bytes = static_cast<size_t>(C) * sizeof(float);
        if (C <= 256) {
            fused_layernorm_smem_scalar_kernel<128><<<N, 128, smem_bytes>>>(
                x, residual, gamma, beta, y, residual_out, mean, rstd, C, inv_c, eps);
        } else if (C <= 2048) {
            fused_layernorm_smem_scalar_kernel<256><<<N, 256, smem_bytes>>>(
                x, residual, gamma, beta, y, residual_out, mean, rstd, C, inv_c, eps);
        } else {
            fused_layernorm_smem_scalar_kernel<512><<<N, 512, smem_bytes>>>(
                x, residual, gamma, beta, y, residual_out, mean, rstd, C, inv_c, eps);
        }
    } else {
        fused_layernorm_twopass_scalar_kernel<512><<<N, 512>>>(
            x, residual, gamma, beta, y, residual_out, mean, rstd, C, inv_c, eps);
    }
}
