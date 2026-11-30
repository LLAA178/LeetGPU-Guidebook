#include <cuda_runtime.h>
#include <cstdint>

namespace {

constexpr int kFastThreads = 512;
constexpr int kFallbackThreads = 256;
constexpr int kFallbackTileVec4 = kFallbackThreads * 4;
constexpr int kPersistentBlocks = 640;
constexpr float kAlpha = 0.01f;

__device__ __forceinline__ void store_cs_f4(float4* ptr, float4 v) {
#ifdef __CUDA_ARCH__
    asm volatile("st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};"
                 :: "l"(ptr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)
                 : "memory");
#else
    *ptr = v;
#endif
}

__device__ __forceinline__ float eval_leaky_relu(float x) {
    return (x > 0.0f) ? x : (kAlpha * x);
}

__device__ __forceinline__ float4 eval_leaky_relu4(float4 v) {
    return make_float4(eval_leaky_relu(v.x),
                       eval_leaky_relu(v.y),
                       eval_leaky_relu(v.z),
                       eval_leaky_relu(v.w));
}

// Primary 16B-aligned, N%4==0 fast path (512 threads, 1 float4/thread + st.global.cs.v4.f32)
__global__ __launch_bounds__(kFastThreads) void leaky_relu_vec4_direct_kernel(
    const float4* __restrict__ in4,
    float4* __restrict__ out4,
    int n4) {
    const int idx4 = static_cast<int>(blockIdx.x) * kFastThreads + static_cast<int>(threadIdx.x);
    if (idx4 < n4) {
        store_cs_f4(&out4[idx4], eval_leaky_relu4(__ldg(&in4[idx4])));
    }
}

__global__ __launch_bounds__(kFallbackThreads) void leaky_relu_vec4_peel_kernel(
    const float* __restrict__ input,
    float* __restrict__ output,
    int head,
    int n4,
    int n) {
    const int tid = static_cast<int>(threadIdx.x);

    if (blockIdx.x == 0u) {
        if (tid < head) {
            output[tid] = eval_leaky_relu(__ldg(&input[tid]));
        }
        const int tail_idx = head + (n4 << 2) + tid;
        if (tail_idx < n) {
            output[tail_idx] = eval_leaky_relu(__ldg(&input[tail_idx]));
        }
    }

    const float4* __restrict__ in4 = reinterpret_cast<const float4*>(input + head);
    float4* __restrict__ out4 = reinterpret_cast<float4*>(output + head);

    const int block_base4 = static_cast<int>(blockIdx.x) * kFallbackTileVec4;
    if (block_base4 + kFallbackTileVec4 <= n4) {
        const float4 v0 = __ldg(&in4[block_base4 + tid]);
        const float4 v1 = __ldg(&in4[block_base4 + tid + kFallbackThreads]);
        const float4 v2 = __ldg(&in4[block_base4 + tid + 2 * kFallbackThreads]);
        const float4 v3 = __ldg(&in4[block_base4 + tid + 3 * kFallbackThreads]);

        store_cs_f4(&out4[block_base4 + tid], eval_leaky_relu4(v0));
        store_cs_f4(&out4[block_base4 + tid + kFallbackThreads], eval_leaky_relu4(v1));
        store_cs_f4(&out4[block_base4 + tid + 2 * kFallbackThreads], eval_leaky_relu4(v2));
        store_cs_f4(&out4[block_base4 + tid + 3 * kFallbackThreads], eval_leaky_relu4(v3));
    } else {
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int idx4 = block_base4 + u * kFallbackThreads + tid;
            if (idx4 < n4) {
                store_cs_f4(&out4[idx4], eval_leaky_relu4(__ldg(&in4[idx4])));
            }
        }
    }
}

__global__ __launch_bounds__(kFallbackThreads) void leaky_relu_scalar_ilp4_kernel(
    const float* __restrict__ input,
    float* __restrict__ output,
    int n) {
    const int gtid = static_cast<int>(blockIdx.x) * kFallbackThreads + static_cast<int>(threadIdx.x);
    const int gstride = static_cast<int>(gridDim.x) * kFallbackThreads;

    int i = gtid;
    for (; i + 3 * gstride < n; i += 4 * gstride) {
        const float x0 = __ldg(&input[i]);
        const float x1 = __ldg(&input[i + gstride]);
        const float x2 = __ldg(&input[i + 2 * gstride]);
        const float x3 = __ldg(&input[i + 3 * gstride]);

        output[i] = eval_leaky_relu(x0);
        output[i + gstride] = eval_leaky_relu(x1);
        output[i + 2 * gstride] = eval_leaky_relu(x2);
        output[i + 3 * gstride] = eval_leaky_relu(x3);
    }
    for (; i < n; i += gstride) {
        output[i] = eval_leaky_relu(__ldg(&input[i]));
    }
}

}  // namespace

extern "C" void solve(const float* input, float* output, int N) {
    if (N <= 0) {
        return;
    }

    const uintptr_t in_mod = reinterpret_cast<uintptr_t>(input) & 15u;
    const uintptr_t out_mod = reinterpret_cast<uintptr_t>(output) & 15u;

    if ((in_mod | out_mod) == 0u && (N & 3) == 0) {
        const int n4 = N >> 2;
        int blocks = (n4 + kFastThreads - 1) / kFastThreads;
        if (blocks < 1) blocks = 1;
        leaky_relu_vec4_direct_kernel<<<static_cast<unsigned>(blocks), kFastThreads>>>(
            reinterpret_cast<const float4*>(input),
            reinterpret_cast<float4*>(output),
            n4);
        return;
    }

    if (in_mod == out_mod && (in_mod & 3u) == 0u && N >= 16) {
        const int head = (in_mod == 0u) ? 0 : static_cast<int>((16u - in_mod) >> 2);
        const int n4 = (N - head) >> 2;
        int blocks = (n4 + kFallbackTileVec4 - 1) / kFallbackTileVec4;
        if (blocks < 1) blocks = 1;
        leaky_relu_vec4_peel_kernel<<<static_cast<unsigned>(blocks), kFallbackThreads>>>(
            input, output, head, n4, N);
        return;
    }

    int blocks = (N + (kFallbackThreads * 4) - 1) / (kFallbackThreads * 4);
    if (blocks < 1) blocks = 1;
    if (blocks > kPersistentBlocks) blocks = kPersistentBlocks;
    leaky_relu_scalar_ilp4_kernel<<<static_cast<unsigned>(blocks), kFallbackThreads>>>(input, output, N);
}
