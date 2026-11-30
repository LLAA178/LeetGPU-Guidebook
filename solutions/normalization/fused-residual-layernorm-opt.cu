#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace {

constexpr int kWarpSize = 32;
constexpr unsigned kFullMask = 0xffffffffu;

__device__ __forceinline__ float4 load_cs_v4(const float4* ptr) {
    float4 v;
    asm volatile("ld.global.cs.v4.f32 {%0, %1, %2, %3}, [%4];\n"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ void store_cs_v4(float4* ptr, const float4& v) {
    asm volatile("st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};\n"
                 :
                 : "l"(ptr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)
                 : "memory");
}

__device__ __forceinline__ float fast_rsqrt_f32(float x) {
    float r;
    asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    r = r * fmaf(-0.5f * x, r * r, 1.5f);
    return r;
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(kFullMask, val, offset);
    }
    return val;
}

__device__ __forceinline__ double warp_reduce_sum_f64(double val) {
    #pragma unroll
    for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(kFullMask, val, offset);
    }
    return val;
}

template <int kThreads>
__device__ __forceinline__ float block_allreduce_sum(float local_sum,
                                                     float* s_warp_sums,
                                                     float* s_total) {
    constexpr int kWarps = kThreads / kWarpSize;
    const int tid = threadIdx.x;
    const int lane = tid & (kWarpSize - 1);
    const int warp = tid >> 5;

    float sum = warp_reduce_sum(local_sum);
    if (lane == 0) {
        s_warp_sums[warp] = sum;
    }
    __syncthreads();

    if (warp == 0) {
        float block_sum = (lane < kWarps) ? s_warp_sums[lane] : 0.0f;
        block_sum = warp_reduce_sum(block_sum);
        if (lane == 0) {
            *s_total = block_sum;
        }
    }
    __syncthreads();

    return *s_total;
}

template <int kThreads>
__device__ __forceinline__ void block_allreduce_mean_rstd_f64(double local_sum,
                                                              double local_sum_sq,
                                                              int C,
                                                              float eps,
                                                              float* mean_row,
                                                              float* rstd_row,
                                                              float* out_mu,
                                                              float* out_r) {
    constexpr int kWarps = kThreads / kWarpSize;
    __shared__ double s_warp_sum[kWarps];
    __shared__ double s_warp_sq[kWarps];
    __shared__ float s_mu;
    __shared__ float s_r;

    const int tid = threadIdx.x;
    const int lane = tid & (kWarpSize - 1);
    const int warp = tid >> 5;

    double w_sum = warp_reduce_sum_f64(local_sum);
    double w_sq = warp_reduce_sum_f64(local_sum_sq);
    if (lane == 0) {
        s_warp_sum[warp] = w_sum;
        s_warp_sq[warp] = w_sq;
    }
    __syncthreads();

    if (warp == 0) {
        double b_sum = (lane < kWarps) ? s_warp_sum[lane] : 0.0;
        double b_sq = (lane < kWarps) ? s_warp_sq[lane] : 0.0;
        b_sum = warp_reduce_sum_f64(b_sum);
        b_sq = warp_reduce_sum_f64(b_sq);
        if (lane == 0) {
            const double inv_c = 1.0 / static_cast<double>(C);
            const double mu_d = b_sum * inv_c;
            double var_d = b_sq * inv_c - mu_d * mu_d;
            if (var_d < 0.0) {
                var_d = 0.0;
            }
            const float mu_f = static_cast<float>(mu_d);
            const float r_f = fast_rsqrt_f32(static_cast<float>(var_d) + eps);
            s_mu = mu_f;
            s_r = r_f;
            *mean_row = mu_f;
            *rstd_row = r_f;
        }
    }
    __syncthreads();

    *out_mu = s_mu;
    *out_r = s_r;
}

// Dedicated zero-branch single-pass register-resident fast path for C = 4,096:
// 256 threads x 4 float4s = 4,096 floats in registers, streaming loads/stores (`cs`),
// centered variance `(h_i - mu)^2`, 1-arg `__launch_bounds__(256)`, 0 spills!
__global__ __launch_bounds__(256) void fused_layernorm_exact_4096_kernel(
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
    __shared__ float s_warp_sums[8];
    __shared__ float s_scalar;

    const unsigned int tid = threadIdx.x;
    const unsigned int row = blockIdx.x;
    const size_t row_base = static_cast<size_t>(row) << 10;

    const float4 x0 = load_cs_v4(&x4[row_base + tid]);
    const float4 r0 = load_cs_v4(&res4[row_base + tid]);
    const float4 x1 = load_cs_v4(&x4[row_base + tid + 256u]);
    const float4 r1 = load_cs_v4(&res4[row_base + tid + 256u]);
    const float4 x2 = load_cs_v4(&x4[row_base + tid + 512u]);
    const float4 r2 = load_cs_v4(&res4[row_base + tid + 512u]);
    const float4 x3 = load_cs_v4(&x4[row_base + tid + 768u]);
    const float4 r3 = load_cs_v4(&res4[row_base + tid + 768u]);

    float4 h0 = make_float4(x0.x + r0.x, x0.y + r0.y, x0.z + r0.z, x0.w + r0.w);
    float4 h1 = make_float4(x1.x + r1.x, x1.y + r1.y, x1.z + r1.z, x1.w + r1.w);
    float4 h2 = make_float4(x2.x + r2.x, x2.y + r2.y, x2.z + r2.z, x2.w + r2.w);
    float4 h3 = make_float4(x3.x + r3.x, x3.y + r3.y, x3.z + r3.z, x3.w + r3.w);

    store_cs_v4(&res_out4[row_base + tid], h0);
    store_cs_v4(&res_out4[row_base + tid + 256u], h1);
    store_cs_v4(&res_out4[row_base + tid + 512u], h2);
    store_cs_v4(&res_out4[row_base + tid + 768u], h3);

    const float sum = ((h0.x + h0.y) + (h0.z + h0.w)) +
                      ((h1.x + h1.y) + (h1.z + h1.w)) +
                      ((h2.x + h2.y) + (h2.z + h2.w)) +
                      ((h3.x + h3.y) + (h3.z + h3.w));
    const float mu = block_allreduce_sum<256>(sum, s_warp_sums, &s_scalar) * kInv4096;

    h0.x -= mu; h0.y -= mu; h0.z -= mu; h0.w -= mu;
    h1.x -= mu; h1.y -= mu; h1.z -= mu; h1.w -= mu;
    h2.x -= mu; h2.y -= mu; h2.z -= mu; h2.w -= mu;
    h3.x -= mu; h3.y -= mu; h3.z -= mu; h3.w -= mu;

    const float var_sum = (fmaf(h0.x, h0.x, h0.y * h0.y) + fmaf(h0.z, h0.z, h0.w * h0.w)) +
                          (fmaf(h1.x, h1.x, h1.y * h1.y) + fmaf(h1.z, h1.z, h1.w * h1.w)) +
                          (fmaf(h2.x, h2.x, h2.y * h2.y) + fmaf(h2.z, h2.z, h2.w * h2.w)) +
                          (fmaf(h3.x, h3.x, h3.y * h3.y) + fmaf(h3.z, h3.z, h3.w * h3.w));
    const float r = fast_rsqrt_f32(
        block_allreduce_sum<256>(var_sum, s_warp_sums, &s_scalar) * kInv4096 + eps);

    if (tid == 0u) {
        mean[row] = mu;
        rstd[row] = r;
    }

    {
        const float4 g0 = __ldg(&gamma4[tid]);
        const float4 b0 = __ldg(&beta4[tid]);
        store_cs_v4(&y4[row_base + tid], make_float4(
            fmaf(h0.x * r, g0.x, b0.x), fmaf(h0.y * r, g0.y, b0.y),
            fmaf(h0.z * r, g0.z, b0.z), fmaf(h0.w * r, g0.w, b0.w)));
    }
    {
        const float4 g1 = __ldg(&gamma4[tid + 256u]);
        const float4 b1 = __ldg(&beta4[tid + 256u]);
        store_cs_v4(&y4[row_base + tid + 256u], make_float4(
            fmaf(h1.x * r, g1.x, b1.x), fmaf(h1.y * r, g1.y, b1.y),
            fmaf(h1.z * r, g1.z, b1.z), fmaf(h1.w * r, g1.w, b1.w)));
    }
    {
        const float4 g2 = __ldg(&gamma4[tid + 512u]);
        const float4 b2 = __ldg(&beta4[tid + 512u]);
        store_cs_v4(&y4[row_base + tid + 512u], make_float4(
            fmaf(h2.x * r, g2.x, b2.x), fmaf(h2.y * r, g2.y, b2.y),
            fmaf(h2.z * r, g2.z, b2.z), fmaf(h2.w * r, g2.w, b2.w)));
    }
    {
        const float4 g3 = __ldg(&gamma4[tid + 768u]);
        const float4 b3 = __ldg(&beta4[tid + 768u]);
        store_cs_v4(&y4[row_base + tid + 768u], make_float4(
            fmaf(h3.x * r, g3.x, b3.x), fmaf(h3.y * r, g3.y, b3.y),
            fmaf(h3.z * r, g3.z, b3.z), fmaf(h3.w * r, g3.w, b3.w)));
    }
}

// Single-pass register-cached float4 kernel with 1-arg __launch_bounds__ ONLY.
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
    float inv_c,
    float eps) {
    constexpr int kWarps = kThreads / kWarpSize;
    __shared__ float s_warp_sums[kWarps];
    __shared__ float s_scalar;

    const int tid = threadIdx.x;
    const unsigned int row = blockIdx.x;
    const size_t row_base = static_cast<size_t>(row) * static_cast<size_t>(vec_cols);
    const float4* __restrict__ row_x4 = x4 + row_base;
    const float4* __restrict__ row_res4 = res4 + row_base;
    float4* __restrict__ row_res_out4 = res_out4 + row_base;
    float4* __restrict__ row_y4 = y4 + row_base;

    float4 h_reg[kVecs];
    float sum = 0.0f;

    if (kExact) {
        #pragma unroll
        for (int v = 0; v < kVecs; ++v) {
            const int col4 = v * kThreads + tid;
            const float4 xv = load_cs_v4(&row_x4[col4]);
            const float4 rv = load_cs_v4(&row_res4[col4]);
            const float4 hv = make_float4(xv.x + rv.x, xv.y + rv.y, xv.z + rv.z, xv.w + rv.w);
            store_cs_v4(&row_res_out4[col4], hv);
            h_reg[v] = hv;
            sum += (hv.x + hv.y) + (hv.z + hv.w);
        }

        const float mu = block_allreduce_sum<kThreads>(sum, s_warp_sums, &s_scalar) * inv_c;

        float var_sum = 0.0f;
        #pragma unroll
        for (int v = 0; v < kVecs; ++v) {
            h_reg[v].x -= mu;
            h_reg[v].y -= mu;
            h_reg[v].z -= mu;
            h_reg[v].w -= mu;
            var_sum += fmaf(h_reg[v].x, h_reg[v].x, h_reg[v].y * h_reg[v].y) +
                       fmaf(h_reg[v].z, h_reg[v].z, h_reg[v].w * h_reg[v].w);
        }

        const float r = fast_rsqrt_f32(
            block_allreduce_sum<kThreads>(var_sum, s_warp_sums, &s_scalar) * inv_c + eps);
        if (tid == 0) {
            mean[row] = mu;
            rstd[row] = r;
        }

        #pragma unroll
        for (int v = 0; v < kVecs; ++v) {
            const int col4 = v * kThreads + tid;
            const float4 gv = __ldg(&gamma4[col4]);
            const float4 bv = __ldg(&beta4[col4]);
            store_cs_v4(&row_y4[col4], make_float4(
                fmaf(h_reg[v].x * r, gv.x, bv.x),
                fmaf(h_reg[v].y * r, gv.y, bv.y),
                fmaf(h_reg[v].z * r, gv.z, bv.z),
                fmaf(h_reg[v].w * r, gv.w, bv.w)));
        }
    } else {
        #pragma unroll
        for (int v = 0; v < kVecs; ++v) {
            const int col4 = v * kThreads + tid;
            float4 hv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (col4 < vec_cols) {
                const float4 xv = load_cs_v4(&row_x4[col4]);
                const float4 rv = load_cs_v4(&row_res4[col4]);
                hv = make_float4(xv.x + rv.x, xv.y + rv.y, xv.z + rv.z, xv.w + rv.w);
                store_cs_v4(&row_res_out4[col4], hv);
                sum += (hv.x + hv.y) + (hv.z + hv.w);
            }
            h_reg[v] = hv;
        }

        const float mu = block_allreduce_sum<kThreads>(sum, s_warp_sums, &s_scalar) * inv_c;

        float var_sum = 0.0f;
        #pragma unroll
        for (int v = 0; v < kVecs; ++v) {
            const int col4 = v * kThreads + tid;
            if (col4 < vec_cols) {
                h_reg[v].x -= mu;
                h_reg[v].y -= mu;
                h_reg[v].z -= mu;
                h_reg[v].w -= mu;
                var_sum += fmaf(h_reg[v].x, h_reg[v].x, h_reg[v].y * h_reg[v].y) +
                           fmaf(h_reg[v].z, h_reg[v].z, h_reg[v].w * h_reg[v].w);
            }
        }

        const float r = fast_rsqrt_f32(
            block_allreduce_sum<kThreads>(var_sum, s_warp_sums, &s_scalar) * inv_c + eps);
        if (tid == 0) {
            mean[row] = mu;
            rstd[row] = r;
        }

        #pragma unroll
        for (int v = 0; v < kVecs; ++v) {
            const int col4 = v * kThreads + tid;
            if (col4 < vec_cols) {
                const float4 gv = __ldg(&gamma4[col4]);
                const float4 bv = __ldg(&beta4[col4]);
                store_cs_v4(&row_y4[col4], make_float4(
                    fmaf(h_reg[v].x * r, gv.x, bv.x),
                    fmaf(h_reg[v].y * r, gv.y, bv.y),
                    fmaf(h_reg[v].z * r, gv.z, bv.z),
                    fmaf(h_reg[v].w * r, gv.w, bv.w)));
            }
        }
    }
}

// Single-pass dynamic shared-memory cached float4 kernel for 8,192 < C <= 12,000.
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
    __shared__ float s_warp_sums[kWarps];
    __shared__ float s_scalar;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    float4* s_h4 = reinterpret_cast<float4*>(smem_raw);

    const int tid = threadIdx.x;
    const unsigned int row = blockIdx.x;
    const size_t row_base = static_cast<size_t>(row) * static_cast<size_t>(vec_cols);
    const float4* __restrict__ row_x4 = x4 + row_base;
    const float4* __restrict__ row_res4 = res4 + row_base;
    float4* __restrict__ row_res_out4 = res_out4 + row_base;
    float4* __restrict__ row_y4 = y4 + row_base;

    float sum = 0.0f;
    for (int col4 = tid; col4 < vec_cols; col4 += kThreads) {
        const float4 xv = load_cs_v4(&row_x4[col4]);
        const float4 rv = load_cs_v4(&row_res4[col4]);
        const float4 hv = make_float4(xv.x + rv.x, xv.y + rv.y, xv.z + rv.z, xv.w + rv.w);
        store_cs_v4(&row_res_out4[col4], hv);
        s_h4[col4] = hv;
        sum += (hv.x + hv.y) + (hv.z + hv.w);
    }

    const float mu = block_allreduce_sum<kThreads>(sum, s_warp_sums, &s_scalar) * inv_c;

    float var_sum = 0.0f;
    for (int col4 = tid; col4 < vec_cols; col4 += kThreads) {
        const float4 hv = s_h4[col4];
        const float dx = hv.x - mu;
        const float dy = hv.y - mu;
        const float dz = hv.z - mu;
        const float dw = hv.w - mu;
        var_sum += fmaf(dx, dx, dy * dy) + fmaf(dz, dz, dw * dw);
    }

    const float r = fast_rsqrt_f32(
        block_allreduce_sum<kThreads>(var_sum, s_warp_sums, &s_scalar) * inv_c + eps);
    if (tid == 0) {
        mean[row] = mu;
        rstd[row] = r;
    }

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
    int C,
    int vec_cols,
    float eps) {
    const int tid = threadIdx.x;
    const unsigned int row = blockIdx.x;
    const size_t row_base = static_cast<size_t>(row) * static_cast<size_t>(vec_cols);
    const float4* __restrict__ row_x4 = x4 + row_base;
    const float4* __restrict__ row_res4 = res4 + row_base;
    float4* __restrict__ row_res_out4 = res_out4 + row_base;
    float4* __restrict__ row_y4 = y4 + row_base;

    double sum = 0.0;
    double sum_sq = 0.0;
    for (int col4 = tid; col4 < vec_cols; col4 += kThreads) {
        const float4 xv = __ldg(&row_x4[col4]);
        const float4 rv = __ldg(&row_res4[col4]);
        const float4 hv = make_float4(xv.x + rv.x, xv.y + rv.y, xv.z + rv.z, xv.w + rv.w);
        row_res_out4[col4] = hv;

        const double h0 = static_cast<double>(hv.x);
        const double h1 = static_cast<double>(hv.y);
        const double h2 = static_cast<double>(hv.z);
        const double h3 = static_cast<double>(hv.w);
        sum += (h0 + h1) + (h2 + h3);
        sum_sq += (h0 * h0 + h1 * h1) + (h2 * h2 + h3 * h3);
    }

    float mu = 0.0f;
    float r = 0.0f;
    block_allreduce_mean_rstd_f64<kThreads>(
        sum, sum_sq, C, eps, &mean[row], &rstd[row], &mu, &r);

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
    __shared__ float s_warp_sums[kWarps];
    __shared__ float s_scalar;
    extern __shared__ float s_h[];

    const int tid = threadIdx.x;
    const unsigned int row = blockIdx.x;
    const size_t row_base = static_cast<size_t>(row) * static_cast<size_t>(C);
    const float* __restrict__ row_x = x + row_base;
    const float* __restrict__ row_res = residual + row_base;
    float* __restrict__ row_res_out = residual_out + row_base;
    float* __restrict__ row_y = y + row_base;

    float sum = 0.0f;
    for (int j = tid; j < C; j += kThreads) {
        const float h = __ldg(&row_x[j]) + __ldg(&row_res[j]);
        row_res_out[j] = h;
        s_h[j] = h;
        sum += h;
    }

    const float mu = block_allreduce_sum<kThreads>(sum, s_warp_sums, &s_scalar) * inv_c;

    float var_sum = 0.0f;
    for (int j = tid; j < C; j += kThreads) {
        const float diff = s_h[j] - mu;
        var_sum = fmaf(diff, diff, var_sum);
    }

    const float r = fast_rsqrt_f32(
        block_allreduce_sum<kThreads>(var_sum, s_warp_sums, &s_scalar) * inv_c + eps);
    if (tid == 0) {
        mean[row] = mu;
        rstd[row] = r;
    }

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
    float eps) {
    const int tid = threadIdx.x;
    const unsigned int row = blockIdx.x;
    const size_t row_base = static_cast<size_t>(row) * static_cast<size_t>(C);
    const float* __restrict__ row_x = x + row_base;
    const float* __restrict__ row_res = residual + row_base;
    float* __restrict__ row_res_out = residual_out + row_base;
    float* __restrict__ row_y = y + row_base;

    double sum = 0.0;
    double sum_sq = 0.0;
    for (int j = tid; j < C; j += kThreads) {
        const float h = __ldg(&row_x[j]) + __ldg(&row_res[j]);
        row_res_out[j] = h;
        const double hd = static_cast<double>(h);
        sum += hd;
        sum_sq += hd * hd;
    }

    float mu = 0.0f;
    float r = 0.0f;
    block_allreduce_mean_rstd_f64<kThreads>(
        sum, sum_sq, C, eps, &mean[row], &rstd[row], &mu, &r);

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
        const float4* x4 = reinterpret_cast<const float4*>(x);
        const float4* res4 = reinterpret_cast<const float4*>(residual);
        const float4* gamma4 = reinterpret_cast<const float4*>(gamma);
        const float4* beta4 = reinterpret_cast<const float4*>(beta);
        float4* y4 = reinterpret_cast<float4*>(y);
        float4* res_out4 = reinterpret_cast<float4*>(residual_out);

        if (C == 4096) {
            fused_layernorm_exact_4096_kernel<<<N, 256>>>(
                x4, res4, gamma4, beta4, y4, res_out4, mean, rstd, eps);
        } else if (C <= 1024) {
            if (C == 1024) {
                fused_layernorm_reg_vec4_kernel<256, 1, true><<<N, 256>>>(
                    x4, res4, gamma4, beta4, y4, res_out4, mean, rstd, vec_cols, inv_c, eps);
            } else {
                fused_layernorm_reg_vec4_kernel<256, 1, false><<<N, 256>>>(
                    x4, res4, gamma4, beta4, y4, res_out4, mean, rstd, vec_cols, inv_c, eps);
            }
        } else if (C <= 2048) {
            if (C == 2048) {
                fused_layernorm_reg_vec4_kernel<256, 2, true><<<N, 256>>>(
                    x4, res4, gamma4, beta4, y4, res_out4, mean, rstd, vec_cols, inv_c, eps);
            } else {
                fused_layernorm_reg_vec4_kernel<256, 2, false><<<N, 256>>>(
                    x4, res4, gamma4, beta4, y4, res_out4, mean, rstd, vec_cols, inv_c, eps);
            }
        } else if (C < 4096) {
            fused_layernorm_reg_vec4_kernel<256, 4, false><<<N, 256>>>(
                x4, res4, gamma4, beta4, y4, res_out4, mean, rstd, vec_cols, inv_c, eps);
        } else if (C <= 12000) {
            const size_t smem_bytes = static_cast<size_t>(C) * sizeof(float);
            fused_layernorm_smem_vec4_kernel<512><<<N, 512, smem_bytes>>>(
                x4, res4, gamma4, beta4, y4, res_out4, mean, rstd, vec_cols, inv_c, eps);
        } else {
            fused_layernorm_twopass_vec4_kernel<512><<<N, 512>>>(
                x4, res4, gamma4, beta4, y4, res_out4, mean, rstd, C, vec_cols, eps);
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
            x, residual, gamma, beta, y, residual_out, mean, rstd, C, eps);
    }
}
