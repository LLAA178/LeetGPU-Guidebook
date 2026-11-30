#include <cuda_runtime.h>
#include <cstdint>

#ifndef ACT_DIRECT_GRID
#define ACT_DIRECT_GRID 1
#endif

namespace {

constexpr int kThreads = 256;
constexpr int kTileVec4 = kThreads * 4;  // 1024 float4s = 4096 floats = 16 KB per block tile
constexpr int kPersistentBlocks = 640;   // 4 waves of 160 resident blocks across 40 T4 SMs
constexpr float kAlpha = 0.01f;

__device__ __forceinline__ void store_cs_f4(float4* ptr, float4 v) {
#if __CUDA_ARCH__ >= 700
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

__global__ __launch_bounds__(kThreads) void leaky_relu_vec4_direct_kernel(
    const float4* __restrict__ in4,
    float4* __restrict__ out4,
    int n4) {
    const int idx4 = static_cast<int>(blockIdx.x) * kThreads + static_cast<int>(threadIdx.x);
    if (idx4 < n4) {
        store_cs_f4(&out4[idx4], eval_leaky_relu4(__ldg(&in4[idx4])));
    }
}

#if !ACT_DIRECT_GRID
__global__ __launch_bounds__(kThreads) void leaky_relu_vec4_persistent_kernel(
    const float4* __restrict__ in4,
    float4* __restrict__ out4,
    int n4) {
    const int tid = static_cast<int>(threadIdx.x);
    const int tile_stride = static_cast<int>(gridDim.x) * kTileVec4;
    int block_base4 = static_cast<int>(blockIdx.x) * kTileVec4;

    for (; block_base4 + kTileVec4 <= n4; block_base4 += tile_stride) {
        const float4 v0 = __ldg(&in4[block_base4 + tid]);
        const float4 v1 = __ldg(&in4[block_base4 + tid + kThreads]);
        const float4 v2 = __ldg(&in4[block_base4 + tid + 2 * kThreads]);
        const float4 v3 = __ldg(&in4[block_base4 + tid + 3 * kThreads]);

        store_cs_f4(&out4[block_base4 + tid], eval_leaky_relu4(v0));
        store_cs_f4(&out4[block_base4 + tid + kThreads], eval_leaky_relu4(v1));
        store_cs_f4(&out4[block_base4 + tid + 2 * kThreads], eval_leaky_relu4(v2));
        store_cs_f4(&out4[block_base4 + tid + 3 * kThreads], eval_leaky_relu4(v3));
    }

    if (block_base4 < n4) {
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int idx4 = block_base4 + u * kThreads + tid;
            if (idx4 < n4) {
                store_cs_f4(&out4[idx4], eval_leaky_relu4(__ldg(&in4[idx4])));
            }
        }
    }
}
#endif

__global__ __launch_bounds__(kThreads) void leaky_relu_vec4_peel_kernel(
    const float* __restrict__ input,
    float* __restrict__ output,
    int head,
    int n4,
    int n) {
    const int tid = static_cast<int>(threadIdx.x);

    if (blockIdx.x == 0) {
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

#if ACT_DIRECT_GRID
    const int block_base4 = static_cast<int>(blockIdx.x) * kTileVec4;
    if (block_base4 + kTileVec4 <= n4) {
        const float4 v0 = __ldg(&in4[block_base4 + tid]);
        const float4 v1 = __ldg(&in4[block_base4 + tid + kThreads]);
        const float4 v2 = __ldg(&in4[block_base4 + tid + 2 * kThreads]);
        const float4 v3 = __ldg(&in4[block_base4 + tid + 3 * kThreads]);

        store_cs_f4(&out4[block_base4 + tid], eval_leaky_relu4(v0));
        store_cs_f4(&out4[block_base4 + tid + kThreads], eval_leaky_relu4(v1));
        store_cs_f4(&out4[block_base4 + tid + 2 * kThreads], eval_leaky_relu4(v2));
        store_cs_f4(&out4[block_base4 + tid + 3 * kThreads], eval_leaky_relu4(v3));
    } else {
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int idx4 = block_base4 + u * kThreads + tid;
            if (idx4 < n4) {
                store_cs_f4(&out4[idx4], eval_leaky_relu4(__ldg(&in4[idx4])));
            }
        }
    }
#else
    const int tile_stride = static_cast<int>(gridDim.x) * kTileVec4;
    int block_base4 = static_cast<int>(blockIdx.x) * kTileVec4;
    for (; block_base4 + kTileVec4 <= n4; block_base4 += tile_stride) {
        const float4 v0 = __ldg(&in4[block_base4 + tid]);
        const float4 v1 = __ldg(&in4[block_base4 + tid + kThreads]);
        const float4 v2 = __ldg(&in4[block_base4 + tid + 2 * kThreads]);
        const float4 v3 = __ldg(&in4[block_base4 + tid + 3 * kThreads]);

        store_cs_f4(&out4[block_base4 + tid], eval_leaky_relu4(v0));
        store_cs_f4(&out4[block_base4 + tid + kThreads], eval_leaky_relu4(v1));
        store_cs_f4(&out4[block_base4 + tid + 2 * kThreads], eval_leaky_relu4(v2));
        store_cs_f4(&out4[block_base4 + tid + 3 * kThreads], eval_leaky_relu4(v3));
    }
    if (block_base4 < n4) {
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int idx4 = block_base4 + u * kThreads + tid;
            if (idx4 < n4) {
                store_cs_f4(&out4[idx4], eval_leaky_relu4(__ldg(&in4[idx4])));
            }
        }
    }
#endif
}

__global__ __launch_bounds__(kThreads) void leaky_relu_scalar_ilp4_kernel(
    const float* __restrict__ input,
    float* __restrict__ output,
    int n) {
    const int gtid = static_cast<int>(blockIdx.x) * kThreads + static_cast<int>(threadIdx.x);
    const int gstride = static_cast<int>(gridDim.x) * kThreads;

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

// input, output are device pointers (i.e. pointers to memory on the GPU)
extern "C" void solve(const float* input, float* output, int N) {
    if (N <= 0) {
        return;
    }

    const uintptr_t in_mod = reinterpret_cast<uintptr_t>(input) & 15u;
    const uintptr_t out_mod = reinterpret_cast<uintptr_t>(output) & 15u;

    // Fast path: 16B-aligned input & output with N divisible by 4
    if ((in_mod | out_mod) == 0u && (N & 3) == 0) {
        const int n4 = N >> 2;
        const float4* in4 = reinterpret_cast<const float4*>(input);
        float4* out4 = reinterpret_cast<float4*>(output);
#if ACT_DIRECT_GRID
        int blocks = (n4 + kThreads - 1) / kThreads;
        if (blocks < 1) blocks = 1;
        leaky_relu_vec4_direct_kernel<<<static_cast<unsigned>(blocks), kThreads>>>(in4, out4, n4);
#else
        int blocks = (n4 + kTileVec4 - 1) / kTileVec4;
        if (blocks < 1) blocks = 1;
        if (blocks > kPersistentBlocks) blocks = kPersistentBlocks;
        leaky_relu_vec4_persistent_kernel<<<static_cast<unsigned>(blocks), kThreads>>>(in4, out4, n4);
#endif
        return;
    }

    // Co-aligned mod-16 path: peel 0..3 head & 0..3 tail scalars inside one kernel launch
    if (in_mod == out_mod && (in_mod & 3u) == 0u && N >= 16) {
        const int head = (in_mod == 0u) ? 0 : static_cast<int>((16u - in_mod) >> 2);
        const int n4 = (N - head) >> 2;
        int blocks = (n4 + kTileVec4 - 1) / kTileVec4;
        if (blocks < 1) blocks = 1;
#if !ACT_DIRECT_GRID
        if (blocks > kPersistentBlocks) blocks = kPersistentBlocks;
#endif
        leaky_relu_vec4_peel_kernel<<<static_cast<unsigned>(blocks), kThreads>>>(
            input, output, head, n4, N);
        return;
    }

    // Mismatched mod-16 alignment or tiny N < 16 scalar fallback
    int blocks = (N + (kThreads * 4) - 1) / (kThreads * 4);
    if (blocks < 1) blocks = 1;
    if (blocks > kPersistentBlocks) blocks = kPersistentBlocks;
    leaky_relu_scalar_ilp4_kernel<<<static_cast<unsigned>(blocks), kThreads>>>(input, output, N);
}
