#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

#ifndef INTERLEAVE_MAX_BLOCKS
#define INTERLEAVE_MAX_BLOCKS 640
#endif

#ifndef INTERLEAVE_USE_CS
#define INTERLEAVE_USE_CS 0
#endif

#ifndef INTERLEAVE_WARP_STAGE
#define INTERLEAVE_WARP_STAGE 1
#endif

namespace {

constexpr int kWarp = 32;
constexpr int kThreads = 256;
constexpr int kWarps = kThreads / kWarp;
constexpr int kMaxBlocks = INTERLEAVE_MAX_BLOCKS;

__device__ __forceinline__ void store_out_f4(float4* ptr, const float4& v) {
#if INTERLEAVE_USE_CS && (__CUDA_ARCH__ >= 700)
    asm volatile("st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};"
                 :
                 : "l"(ptr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)
                 : "memory");
#else
    *ptr = v;
#endif
}

// ============================================================================
// Warp-Coalesced `float4` Load + Register Zip + Contiguous Streaming `float4`!
// - Each 32-lane warp reads 32 `float4`s from `A` (512 B stride-1) and 32
//   `float4`s from `B` (512 B stride-1), zips them into `(lo, hi)`, stages
//   through warp-private `s_out[warp][64]` (8 KiB/block, zero `__syncthreads`),
//   and emits TWO 100%-contiguous 512 B `st.global.cs.v4.f32` bursts (16 full
//   32-byte DRAM sectors per store, zero partial-sector Read-For-Ownership!).
// ============================================================================
__global__ __launch_bounds__(kThreads) void interleave_aligned_vec4_kernel(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ output,
    int num_vec4,
    int N) {
#if INTERLEAVE_WARP_STAGE
    __shared__ float4 s_out[kWarps][64];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const float4* __restrict__ a4 = reinterpret_cast<const float4*>(A);
    const float4* __restrict__ b4 = reinterpret_cast<const float4*>(B);
    float4* __restrict__ out4 = reinterpret_cast<float4*>(output);

    const int full_warp_vecs = num_vec4 & ~31;
    const int global_warp = blockIdx.x * kWarps + warp;
    const int total_warps = gridDim.x * kWarps;

    for (int base = global_warp * 32; base < full_warp_vecs; base += total_warps * 32) {
        const float4 va = __ldg(&a4[base + lane]);
        const float4 vb = __ldg(&b4[base + lane]);

        s_out[warp][2 * lane + 0] = make_float4(va.x, vb.x, va.y, vb.y);
        s_out[warp][2 * lane + 1] = make_float4(va.z, vb.z, va.w, vb.w);
#if __CUDA_ARCH__ >= 700
        __syncwarp(0xffffffffu);
#endif
        const size_t out_base = static_cast<size_t>(base) * 2u;
        store_out_f4(&out4[out_base + lane], s_out[warp][lane]);
        store_out_f4(&out4[out_base + 32 + lane], s_out[warp][32 + lane]);
#if __CUDA_ARCH__ >= 700
        __syncwarp(0xffffffffu);
#endif
    }

    if (blockIdx.x == 0) {
        for (int i = (full_warp_vecs << 2) + tid; i < N; i += kThreads) {
            const size_t out_idx = static_cast<size_t>(i) * 2u;
            output[out_idx] = __ldg(&A[i]);
            output[out_idx + 1u] = __ldg(&B[i]);
        }
    }
#else
    (void)kWarps;
    const int tid = threadIdx.x;
    const float4* __restrict__ a4 = reinterpret_cast<const float4*>(A);
    const float4* __restrict__ b4 = reinterpret_cast<const float4*>(B);
    float4* __restrict__ out4 = reinterpret_cast<float4*>(output);

    const int stride = gridDim.x * kThreads;
    int v = blockIdx.x * kThreads + tid;
    for (; v + stride < num_vec4; v += stride * 2) {
        const float4 a0 = __ldg(&a4[v]);
        const float4 b0 = __ldg(&b4[v]);
        const float4 a1 = __ldg(&a4[v + stride]);
        const float4 b1 = __ldg(&b4[v + stride]);

        const size_t o0 = static_cast<size_t>(v) * 2u;
        const size_t o1 = static_cast<size_t>(v + stride) * 2u;
        store_out_f4(&out4[o0], make_float4(a0.x, b0.x, a0.y, b0.y));
        store_out_f4(&out4[o0 + 1u], make_float4(a0.z, b0.z, a0.w, b0.w));
        store_out_f4(&out4[o1], make_float4(a1.x, b1.x, a1.y, b1.y));
        store_out_f4(&out4[o1 + 1u], make_float4(a1.z, b1.z, a1.w, b1.w));
    }
    for (; v < num_vec4; v += stride) {
        const float4 va = __ldg(&a4[v]);
        const float4 vb = __ldg(&b4[v]);
        const size_t o = static_cast<size_t>(v) * 2u;
        store_out_f4(&out4[o], make_float4(va.x, vb.x, va.y, vb.y));
        store_out_f4(&out4[o + 1u], make_float4(va.z, vb.z, va.w, vb.w));
    }

    if (blockIdx.x == 0) {
        const int tail_idx = (num_vec4 << 2) + tid;
        if (tail_idx < N) {
            const size_t out_idx = static_cast<size_t>(tail_idx) * 2u;
            output[out_idx] = __ldg(&A[tail_idx]);
            output[out_idx + 1u] = __ldg(&B[tail_idx]);
        }
    }
#endif
}

__global__ __launch_bounds__(kThreads) void interleave_direct_f2_kernel(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float2* __restrict__ out2,
    int N) {
    const int idx = static_cast<int>(blockIdx.x) * kThreads + static_cast<int>(threadIdx.x);
    if (idx < N) {
        out2[idx] = make_float2(__ldg(&A[idx]), __ldg(&B[idx]));
    }
}

// Coalesced stride-1 output fallback for arbitrary misaligned A / B / output pointers
__global__ __launch_bounds__(kThreads) void interleave_coalesced_scalar_kernel(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ output,
    size_t total_out) {
    const size_t stride = static_cast<size_t>(gridDim.x) * kThreads;
    for (size_t j = static_cast<size_t>(blockIdx.x) * kThreads + threadIdx.x;
         j < total_out;
         j += stride) {
        const size_t src_idx = j >> 1;
        output[j] = ((j & 1u) == 0u) ? __ldg(&A[src_idx]) : __ldg(&B[src_idx]);
    }
}

}  // namespace

// A, B, output are device pointers
extern "C" void solve(const float* A, const float* B, float* output, int N) {
    if (N <= 0) {
        return;
    }

    const uintptr_t align_mask = reinterpret_cast<uintptr_t>(A) |
                                 reinterpret_cast<uintptr_t>(B) |
                                 reinterpret_cast<uintptr_t>(output);

    if ((reinterpret_cast<uintptr_t>(output) & 7u) == 0u) {
        const int blocks = (N + kThreads - 1) / kThreads;
        interleave_direct_f2_kernel<<<blocks, kThreads>>>(
            A, B, reinterpret_cast<float2*>(output), N);
        return;
    }

    if ((align_mask & 15u) == 0u && N >= 128) {
        const int num_vec4 = N >> 2;
        int blocks = (num_vec4 + (kThreads * 4 - 1)) / (kThreads * 4);
        if (blocks < 1) blocks = 1;
        if (blocks > kMaxBlocks) blocks = kMaxBlocks;

        interleave_aligned_vec4_kernel<<<blocks, kThreads>>>(A, B, output, num_vec4, N);
    } else {
        const size_t total_out = static_cast<size_t>(N) * 2u;
        size_t blocks_sz = (total_out + (kThreads * 4 - 1)) / (kThreads * 4);
        if (blocks_sz < 1ull) blocks_sz = 1ull;
        if (blocks_sz > static_cast<size_t>(kMaxBlocks)) blocks_sz = static_cast<size_t>(kMaxBlocks);

        interleave_coalesced_scalar_kernel<<<static_cast<int>(blocks_sz), kThreads>>>(
            A, B, output, total_out);
    }
}
