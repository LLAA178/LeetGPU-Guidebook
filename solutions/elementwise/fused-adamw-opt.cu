#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

#ifndef ADAMW_STREAM_STORE
#define ADAMW_STREAM_STORE 1
#endif

namespace {

constexpr int kThreads = 256;

__device__ __forceinline__ float ptx_sqrt_ftz(float x) {
#ifdef __CUDA_ARCH__
    float r;
    asm("sqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
#else
    return sqrtf(x);
#endif
}

__device__ __forceinline__ float ptx_rcp_ftz(float x) {
#ifdef __CUDA_ARCH__
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
#else
    return 1.0f / x;
#endif
}

__device__ __forceinline__ void store_vec4(float4* ptr, float4 val) {
#if ADAMW_STREAM_STORE && defined(__CUDA_ARCH__)
    asm volatile("st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};"
                 :
                 : "l"(ptr), "f"(val.x), "f"(val.y), "f"(val.z), "f"(val.w)
                 : "memory");
#else
    *ptr = val;
#endif
}

__device__ __forceinline__ void adamw_step_elem(float* p_io,
                                                float g,
                                                float* m_io,
                                                float* v_io,
                                                float decay_mul,
                                                float beta1,
                                                float one_minus_beta1,
                                                float beta2,
                                                float one_minus_beta2,
                                                float neg_step_size,
                                                float inv_sqrt_bc2,
                                                float eps) {
    const float m_new = fmaf(beta1, *m_io, one_minus_beta1 * g);
    const float v_new = fmaf(beta2, *v_io, one_minus_beta2 * (g * g));
    const float denom = fmaf(ptx_sqrt_ftz(v_new), inv_sqrt_bc2, eps);
    *p_io = fmaf(neg_step_size * m_new, ptx_rcp_ftz(denom), (*p_io) * decay_mul);
    *m_io = m_new;
    *v_io = v_new;
}

__device__ __forceinline__ void adamw_step_vec4(float4* p4,
                                                float4 g4,
                                                float4* m4,
                                                float4* v4,
                                                float decay_mul,
                                                float beta1,
                                                float one_minus_beta1,
                                                float beta2,
                                                float one_minus_beta2,
                                                float neg_step_size,
                                                float inv_sqrt_bc2,
                                                float eps) {
    adamw_step_elem(&p4->x, g4.x, &m4->x, &v4->x, decay_mul, beta1, one_minus_beta1,
                    beta2, one_minus_beta2, neg_step_size, inv_sqrt_bc2, eps);
    adamw_step_elem(&p4->y, g4.y, &m4->y, &v4->y, decay_mul, beta1, one_minus_beta1,
                    beta2, one_minus_beta2, neg_step_size, inv_sqrt_bc2, eps);
    adamw_step_elem(&p4->z, g4.z, &m4->z, &v4->z, decay_mul, beta1, one_minus_beta1,
                    beta2, one_minus_beta2, neg_step_size, inv_sqrt_bc2, eps);
    adamw_step_elem(&p4->w, g4.w, &m4->w, &v4->w, decay_mul, beta1, one_minus_beta1,
                    beta2, one_minus_beta2, neg_step_size, inv_sqrt_bc2, eps);
}

// Primary 16B-aligned, N%4==0 fast path (covers official N = 16,777,216 with zero tail branch)
__global__ __launch_bounds__(kThreads) void fused_adamw_vec4_aligned_kernel(
    float4* __restrict__ params4,
    const float4* __restrict__ grad4,
    float4* __restrict__ m4,
    float4* __restrict__ v4,
    int vec_n,
    float decay_mul,
    float beta1,
    float one_minus_beta1,
    float beta2,
    float one_minus_beta2,
    float neg_step_size,
    float inv_sqrt_bc2,
    float eps) {
    const int idx4 = static_cast<int>(blockIdx.x) * kThreads + static_cast<int>(threadIdx.x);
    if (idx4 < vec_n) {
        float4 pv = params4[idx4];
        const float4 gv = __ldg(&grad4[idx4]);
        float4 mv = m4[idx4];
        float4 vv = v4[idx4];

        adamw_step_vec4(&pv, gv, &mv, &vv,
                        decay_mul, beta1, one_minus_beta1,
                        beta2, one_minus_beta2,
                        neg_step_size, inv_sqrt_bc2, eps);

        store_vec4(&params4[idx4], pv);
        store_vec4(&m4[idx4], mv);
        store_vec4(&v4[idx4], vv);
    }
}

// 16B-aligned path with 1..3 scalar tail elements handled in block 0
__global__ __launch_bounds__(kThreads) void fused_adamw_vec4_tail_kernel(
    float4* __restrict__ params4,
    const float4* __restrict__ grad4,
    float4* __restrict__ m4,
    float4* __restrict__ v4,
    float* __restrict__ params,
    const float* __restrict__ grad,
    float* __restrict__ m,
    float* __restrict__ v,
    int vec_n,
    int N,
    float decay_mul,
    float beta1,
    float one_minus_beta1,
    float beta2,
    float one_minus_beta2,
    float neg_step_size,
    float inv_sqrt_bc2,
    float eps) {
    const int idx4 = static_cast<int>(blockIdx.x) * kThreads + static_cast<int>(threadIdx.x);
    if (idx4 < vec_n) {
        float4 pv = params4[idx4];
        const float4 gv = __ldg(&grad4[idx4]);
        float4 mv = m4[idx4];
        float4 vv = v4[idx4];

        adamw_step_vec4(&pv, gv, &mv, &vv,
                        decay_mul, beta1, one_minus_beta1,
                        beta2, one_minus_beta2,
                        neg_step_size, inv_sqrt_bc2, eps);

        store_vec4(&params4[idx4], pv);
        store_vec4(&m4[idx4], mv);
        store_vec4(&v4[idx4], vv);
    }

    if (blockIdx.x == 0u) {
        const int tail_idx = (vec_n << 2) + static_cast<int>(threadIdx.x);
        if (tail_idx < N) {
            float pv = params[tail_idx];
            const float gv = __ldg(&grad[tail_idx]);
            float mv = m[tail_idx];
            float vv = v[tail_idx];
            adamw_step_elem(&pv, gv, &mv, &vv,
                            decay_mul, beta1, one_minus_beta1,
                            beta2, one_minus_beta2,
                            neg_step_size, inv_sqrt_bc2, eps);
            params[tail_idx] = pv;
            m[tail_idx] = mv;
            v[tail_idx] = vv;
        }
    }
}

__global__ __launch_bounds__(kThreads) void fused_adamw_scalar_kernel(
    float* __restrict__ params,
    const float* __restrict__ grad,
    float* __restrict__ m,
    float* __restrict__ v,
    int N,
    float decay_mul,
    float beta1,
    float one_minus_beta1,
    float beta2,
    float one_minus_beta2,
    float neg_step_size,
    float inv_sqrt_bc2,
    float eps) {
    const int base = static_cast<int>(blockIdx.x) * (kThreads * 4) + static_cast<int>(threadIdx.x);
    #pragma unroll
    for (int item = 0; item < 4; ++item) {
        const int idx = base + item * kThreads;
        if (idx < N) {
            float pv = params[idx];
            const float gv = __ldg(&grad[idx]);
            float mv = m[idx];
            float vv = v[idx];
            adamw_step_elem(&pv, gv, &mv, &vv,
                            decay_mul, beta1, one_minus_beta1,
                            beta2, one_minus_beta2,
                            neg_step_size, inv_sqrt_bc2, eps);
            params[idx] = pv;
            m[idx] = mv;
            v[idx] = vv;
        }
    }
}

}  // namespace

extern "C" void solve(float* params, const float* grad, float* m, float* v, int N, float lr,
                      float beta1, float beta2, float eps, float weight_decay, int t) {
    if (N <= 0 || t <= 0) {
        return;
    }

    const double lr_d = static_cast<double>(lr);
    const double b1_d = static_cast<double>(beta1);
    const double b2_d = static_cast<double>(beta2);
    const double wd_d = static_cast<double>(weight_decay);
    const double bc1 = 1.0 - std::pow(b1_d, static_cast<double>(t));
    const double bc2 = 1.0 - std::pow(b2_d, static_cast<double>(t));

    const float decay_mul = static_cast<float>(1.0 - lr_d * wd_d);
    const float one_minus_beta1 = static_cast<float>(1.0 - b1_d);
    const float one_minus_beta2 = static_cast<float>(1.0 - b2_d);
    const float neg_step_size = static_cast<float>(-lr_d / bc1);
    const float inv_sqrt_bc2 = static_cast<float>(1.0 / std::sqrt(bc2));

    const uintptr_t align_mask = reinterpret_cast<uintptr_t>(params) |
                                 reinterpret_cast<uintptr_t>(grad) |
                                 reinterpret_cast<uintptr_t>(m) |
                                 reinterpret_cast<uintptr_t>(v);

    if ((align_mask & 15u) == 0u) {
        const int vec_n = N >> 2;
        int blocks = (vec_n + kThreads - 1) / kThreads;
        if (blocks < 1) {
            blocks = 1;
        }
        if ((N & 3) == 0) {
            fused_adamw_vec4_aligned_kernel<<<static_cast<unsigned int>(blocks), kThreads>>>(
                reinterpret_cast<float4*>(params),
                reinterpret_cast<const float4*>(grad),
                reinterpret_cast<float4*>(m),
                reinterpret_cast<float4*>(v),
                vec_n,
                decay_mul, beta1, one_minus_beta1,
                beta2, one_minus_beta2,
                neg_step_size, inv_sqrt_bc2, eps);
        } else {
            fused_adamw_vec4_tail_kernel<<<static_cast<unsigned int>(blocks), kThreads>>>(
                reinterpret_cast<float4*>(params),
                reinterpret_cast<const float4*>(grad),
                reinterpret_cast<float4*>(m),
                reinterpret_cast<float4*>(v),
                params, grad, m, v,
                vec_n, N,
                decay_mul, beta1, one_minus_beta1,
                beta2, one_minus_beta2,
                neg_step_size, inv_sqrt_bc2, eps);
        }
    } else {
        const unsigned int blocks = static_cast<unsigned int>((N + (kThreads * 4) - 1) / (kThreads * 4));
        fused_adamw_scalar_kernel<<<blocks, kThreads>>>(
            params, grad, m, v, N,
            decay_mul, beta1, one_minus_beta1,
            beta2, one_minus_beta2,
            neg_step_size, inv_sqrt_bc2, eps);
    }
}
