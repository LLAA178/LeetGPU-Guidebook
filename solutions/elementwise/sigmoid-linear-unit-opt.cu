#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

namespace {

constexpr int kThreads = 256;
constexpr int kTileVec4 = kThreads * 4;  // 1024 float4s = 4096 floats for huge-N 4x path

__device__ __forceinline__ void store_cs_f4(float4* ptr, float4 v) {
#if __CUDA_ARCH__ >= 700
    asm volatile("st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};"
                 :: "l"(ptr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)
                 : "memory");
#else
    *ptr = v;
#endif
}

__device__ __forceinline__ float eval_silu(float x) {
#ifdef __CUDA_ARCH__
    const float en = fminf(-x, 88.0f);
    return __fdividef(x, 1.0f + __expf(en));
#else
    return x / (1.0f + expf(-x));
#endif
}

__device__ __forceinline__ float4 eval_silu4(float4 v) {
    return make_float4(eval_silu(v.x),
                       eval_silu(v.y),
                       eval_silu(v.z),
                       eval_silu(v.w));
}

// Direct 1-float4-per-thread kernel for small/medium N (128 threads/block -> 98 blocks in 1 wave at N=50k)
__global__ __launch_bounds__(128) void silu_vec4_direct1_kernel(
    const float4* __restrict__ in4,
    float4* __restrict__ out4,
    int n4) {
    const int idx4 = static_cast<int>(blockIdx.x) * 128 + static_cast<int>(threadIdx.x);
    if (idx4 < n4) {
        out4[idx4] = eval_silu4(__ldg(&in4[idx4]));
    }
}

// Direct 4-float4-per-thread warp-contiguous kernel for large N > 1,048,576
__global__ __launch_bounds__(kThreads) void silu_vec4_direct4_kernel(
    const float4* __restrict__ in4,
    float4* __restrict__ out4,
    int n4) {
    const int block_base4 = static_cast<int>(blockIdx.x) * kTileVec4;
    const int tid = static_cast<int>(threadIdx.x);

    if (block_base4 + kTileVec4 <= n4) {
        const float4 v0 = __ldg(&in4[block_base4 + tid]);
        const float4 v1 = __ldg(&in4[block_base4 + tid + kThreads]);
        const float4 v2 = __ldg(&in4[block_base4 + tid + 2 * kThreads]);
        const float4 v3 = __ldg(&in4[block_base4 + tid + 3 * kThreads]);

        store_cs_f4(&out4[block_base4 + tid], eval_silu4(v0));
        store_cs_f4(&out4[block_base4 + tid + kThreads], eval_silu4(v1));
        store_cs_f4(&out4[block_base4 + tid + 2 * kThreads], eval_silu4(v2));
        store_cs_f4(&out4[block_base4 + tid + 3 * kThreads], eval_silu4(v3));
    } else {
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int idx4 = block_base4 + u * kThreads + tid;
            if (idx4 < n4) {
                store_cs_f4(&out4[idx4], eval_silu4(__ldg(&in4[idx4])));
            }
        }
    }
}

// Co-aligned mod-16 peel kernel (single launch handles 0..3 head + n4 float4s + 0..3 tail)
__global__ __launch_bounds__(kThreads) void silu_vec4_peel_kernel(
    const float* __restrict__ input,
    float* __restrict__ output,
    int head,
    int n4,
    int n) {
    const int tid = static_cast<int>(threadIdx.x);

    if (blockIdx.x == 0) {
        if (tid < head) {
            output[tid] = eval_silu(__ldg(&input[tid]));
        }
        const int tail_idx = head + (n4 << 2) + tid;
        if (tail_idx < n) {
            output[tail_idx] = eval_silu(__ldg(&input[tail_idx]));
        }
    }

    const float4* __restrict__ in4 = reinterpret_cast<const float4*>(input + head);
    float4* __restrict__ out4 = reinterpret_cast<float4*>(output + head);
    const int gstride4 = static_cast<int>(gridDim.x) * kThreads;
    for (int idx4 = static_cast<int>(blockIdx.x) * kThreads + tid; idx4 < n4; idx4 += gstride4) {
        store_cs_f4(&out4[idx4], eval_silu4(__ldg(&in4[idx4])));
    }
}

// Scalar fallback for tiny N < 16 or mismatched input/output mod-16 alignment
__global__ __launch_bounds__(kThreads) void silu_scalar_kernel(
    const float* __restrict__ input,
    float* __restrict__ output,
    int n) {
    const int gtid = static_cast<int>(blockIdx.x) * kThreads + static_cast<int>(threadIdx.x);
    const int gstride = static_cast<int>(gridDim.x) * kThreads;

    for (int i = gtid; i < n; i += gstride) {
        output[i] = eval_silu(__ldg(&input[i]));
    }
}

}  // namespace

// input, output are device pointers
extern "C" void solve(const float* input, float* output, int N) {
    if (N <= 0) {
        return;
    }

    const uintptr_t in_mod = reinterpret_cast<uintptr_t>(input) & 15u;
    const uintptr_t out_mod = reinterpret_cast<uintptr_t>(output) & 15u;

    if ((in_mod | out_mod) == 0u && (N & 3) == 0) {
        const int n4 = N >> 2;
        const float4* in4 = reinterpret_cast<const float4*>(input);
        float4* out4 = reinterpret_cast<float4*>(output);
        const int blocks1 = (n4 + 127) / 128;
        if (blocks1 <= 2048) {
            silu_vec4_direct1_kernel<<<static_cast<unsigned>(blocks1), 128>>>(in4, out4, n4);
        } else {
            const int blocks4 = (n4 + kTileVec4 - 1) / kTileVec4;
            silu_vec4_direct4_kernel<<<static_cast<unsigned>(blocks4), kThreads>>>(in4, out4, n4);
        }
        return;
    }

    if (in_mod == out_mod && (in_mod & 3u) == 0u && N >= 16) {
        const int head = (in_mod == 0u) ? 0 : static_cast<int>((16u - in_mod) >> 2);
        const int n4 = (N - head) >> 2;
        int blocks = (n4 + kThreads - 1) / kThreads;
        if (blocks < 1) blocks = 1;
        if (blocks > 1024) blocks = 1024;
        silu_vec4_peel_kernel<<<static_cast<unsigned>(blocks), kThreads>>>(
            input, output, head, n4, N);
        return;
    }

    int blocks = (N + kThreads - 1) / kThreads;
    if (blocks < 1) blocks = 1;
    if (blocks > 1024) blocks = 1024;
    silu_scalar_kernel<<<static_cast<unsigned>(blocks), kThreads>>>(input, output, N);
}
