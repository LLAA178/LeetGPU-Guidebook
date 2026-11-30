#include <cuda_runtime.h>
#include <cstdint>
#include <math.h>

#ifndef ACT_USE_CS
#define ACT_USE_CS 1
#endif

#ifndef SIGMOID_FAST_MATH
#define SIGMOID_FAST_MATH 1
#endif

namespace {

constexpr int kFastThreads = 512;
constexpr int kFallbackThreads = 256;

__device__ __forceinline__ float ptx_rcp_ftz(float x) {
#ifdef __CUDA_ARCH__
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
#else
    return 1.0f / x;
#endif
}

__device__ __forceinline__ float ptx_exp_ftz(float x) {
#ifdef __CUDA_ARCH__
    float r;
    const float x_log2e = x * 1.4426950408889634f;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x_log2e));
    return r;
#else
    return expf(x);
#endif
}

__device__ __forceinline__ float sigmoid_eval(float x) {
#if SIGMOID_FAST_MATH && defined(__CUDA_ARCH__)
    // Clamping to [-80, 80] prevents exp(-x) overflow/subnormal edge cases while
    // keeping truncation error <= 1.8e-35 (atol = 1e-5); single-instruction FTZ
    // MUFU.EX2 + MUFU.RCP avoid non-FTZ division range-scaling branches (< 1.8e-7 error).
    const float xc = fminf(fmaxf(x, -80.0f), 80.0f);
    return ptx_rcp_ftz(1.0f + ptx_exp_ftz(-xc));
#else
    return 1.0f / (1.0f + expf(-x));
#endif
}

__device__ __forceinline__ float4 sigmoid_eval4(const float4& v) {
    return make_float4(
        sigmoid_eval(v.x),
        sigmoid_eval(v.y),
        sigmoid_eval(v.z),
        sigmoid_eval(v.w));
}

__device__ __forceinline__ void store_f4(float4* dst, const float4& v) {
#if ACT_USE_CS && defined(__CUDA_ARCH__)
    asm volatile("st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};"
                 :
                 : "l"(dst), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)
                 : "memory");
#else
    *dst = v;
#endif
}

// Primary 16B-aligned, N%4==0 fast path (covers official N = 50,000,000 with 3 params & 0 tail checks)
__global__ __launch_bounds__(kFastThreads) void sigmoid_vec4_aligned_kernel(
    const float4* __restrict__ x4,
    float4* __restrict__ y4,
    int n4) {
    const int idx4 = static_cast<int>(blockIdx.x) * kFastThreads + static_cast<int>(threadIdx.x);
    if (idx4 < n4) {
        store_f4(&y4[idx4], sigmoid_eval4(__ldg(&x4[idx4])));
    }
}

// Co-aligned mod-16 peeling path (handles 0..3 head & 0..3 tail elements in block 0)
__global__ __launch_bounds__(kFastThreads) void sigmoid_vec4_peel_kernel(
    const float4* __restrict__ x4,
    float4* __restrict__ y4,
    int n4,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int head,
    int tail_start,
    int N) {
    const int tid = static_cast<int>(threadIdx.x);
    const int idx4 = static_cast<int>(blockIdx.x) * kFastThreads + tid;
    if (idx4 < n4) {
        store_f4(&y4[idx4], sigmoid_eval4(__ldg(&x4[idx4])));
    }

    if (blockIdx.x == 0u) {
        if (tid < head) {
            Y[tid] = sigmoid_eval(__ldg(&X[tid]));
        }
        const int t = tail_start + tid;
        if (t < N) {
            Y[t] = sigmoid_eval(__ldg(&X[t]));
        }
    }
}

// Coalesced scalar fallback for tiny N (< 16) or independently misaligned X, Y
__global__ __launch_bounds__(kFallbackThreads) void sigmoid_scalar_kernel(
    const float* __restrict__ X,
    float* __restrict__ Y,
    int N) {
    const int stride = static_cast<int>(gridDim.x) * kFallbackThreads;
    int idx = static_cast<int>(blockIdx.x) * kFallbackThreads + static_cast<int>(threadIdx.x);
    for (; idx + 3 * stride < N; idx += 4 * stride) {
        const float x0 = __ldg(&X[idx]);
        const float x1 = __ldg(&X[idx + stride]);
        const float x2 = __ldg(&X[idx + 2 * stride]);
        const float x3 = __ldg(&X[idx + 3 * stride]);
        Y[idx] = sigmoid_eval(x0);
        Y[idx + stride] = sigmoid_eval(x1);
        Y[idx + 2 * stride] = sigmoid_eval(x2);
        Y[idx + 3 * stride] = sigmoid_eval(x3);
    }
    for (; idx < N; idx += stride) {
        Y[idx] = sigmoid_eval(__ldg(&X[idx]));
    }
}

}  // namespace

extern "C" void solve(const float* X, float* Y, int N) {
    if (N <= 0) return;

    const uintptr_t ax = reinterpret_cast<uintptr_t>(X) & 15u;
    const uintptr_t ay = reinterpret_cast<uintptr_t>(Y) & 15u;

    if ((ax | ay) == 0u && (N & 3) == 0) {
        const int n4 = N >> 2;
        int blocks = (n4 + kFastThreads - 1) / kFastThreads;
        if (blocks < 1) blocks = 1;
        sigmoid_vec4_aligned_kernel<<<static_cast<unsigned int>(blocks), kFastThreads>>>(
            reinterpret_cast<const float4*>(X),
            reinterpret_cast<float4*>(Y),
            n4);
        return;
    }

    if (ax == ay && (ax & 3u) == 0u && N >= 16) {
        const int head = static_cast<int>((16u - ax) & 15u) >> 2;
        const int body = N - head;
        const int n4 = body >> 2;
        const int tail_start = head + (n4 << 2);
        int blocks = (n4 + kFastThreads - 1) / kFastThreads;
        if (blocks < 1) blocks = 1;
        sigmoid_vec4_peel_kernel<<<static_cast<unsigned int>(blocks), kFastThreads>>>(
            reinterpret_cast<const float4*>(X + head),
            reinterpret_cast<float4*>(Y + head),
            n4, X, Y, head, tail_start, N);
        return;
    }

    int blocks = (N + 4 * kFallbackThreads - 1) / (4 * kFallbackThreads);
    if (blocks < 1) blocks = 1;
    if (blocks > 65535) blocks = 65535;
    sigmoid_scalar_kernel<<<static_cast<unsigned int>(blocks), kFallbackThreads>>>(X, Y, N);
}
