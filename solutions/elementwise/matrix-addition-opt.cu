#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace {

constexpr int kBlockThreads = 256;
constexpr int kUnroll = 4;
constexpr int kTileVec4Int = kBlockThreads * kUnroll;  // 1,024 float4s/block
constexpr size_t kTileVec4 = static_cast<size_t>(kTileVec4Int);

__device__ __forceinline__ void store_cs_v4(float4* ptr, float4 val) {
#ifdef __CUDA_ARCH__
    asm volatile("st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};"
                 :
                 : "l"(ptr), "f"(val.x), "f"(val.y), "f"(val.z), "f"(val.w)
                 : "memory");
#else
    *ptr = val;
#endif
}

__device__ __forceinline__ void store_cs_f32(float* ptr, float val) {
#ifdef __CUDA_ARCH__
    asm volatile("st.global.cs.f32 [%0], %1;" : : "l"(ptr), "f"(val) : "memory");
#else
    *ptr = val;
#endif
}

// Primary 32-bit indexed fast path (`16B`-aligned `A, B, C`, `total % 4 == 0`, `n4 <= INT_MAX` —
// covers `4096 x 4096` with zero 64-bit register pairs and zero tail branches!)
__global__ __launch_bounds__(kBlockThreads) void matrix_add_vec4_int32_kernel(
    const float4* __restrict__ A4,
    const float4* __restrict__ B4,
    float4* __restrict__ C4,
    int n4) {
    const int tid = static_cast<int>(threadIdx.x);
    const int base = static_cast<int>(blockIdx.x) * kTileVec4Int + tid;

    if (base + (kUnroll - 1) * kBlockThreads < n4) {
        float4 a[kUnroll];
        float4 b[kUnroll];
        #pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
            const int idx = base + u * kBlockThreads;
            a[u] = __ldg(A4 + idx);
            b[u] = __ldg(B4 + idx);
        }
        #pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
            const int idx = base + u * kBlockThreads;
            store_cs_v4(C4 + idx,
                        make_float4(a[u].x + b[u].x,
                                    a[u].y + b[u].y,
                                    a[u].z + b[u].z,
                                    a[u].w + b[u].w));
        }
    } else {
        #pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
            const int idx = base + u * kBlockThreads;
            if (idx < n4) {
                const float4 av = __ldg(A4 + idx);
                const float4 bv = __ldg(B4 + idx);
                store_cs_v4(C4 + idx,
                            make_float4(av.x + bv.x, av.y + bv.y, av.z + bv.z, av.w + bv.w));
            }
        }
    }
}

// General 16B-aligned path for odd `N x N` (`rem == 1`) or `n4 > INT_MAX`
__global__ __launch_bounds__(kBlockThreads) void matrix_add_vec4_aligned_kernel(
    const float4* __restrict__ A4,
    const float4* __restrict__ B4,
    float4* __restrict__ C4,
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ C,
    size_t n4,
    int rem) {
    const size_t tid = static_cast<size_t>(threadIdx.x);
    const size_t base = static_cast<size_t>(blockIdx.x) * kTileVec4;

    #pragma unroll
    for (int u = 0; u < kUnroll; ++u) {
        const size_t idx = base + static_cast<size_t>(u * kBlockThreads) + tid;
        if (idx < n4) {
            const float4 av = __ldg(A4 + idx);
            const float4 bv = __ldg(B4 + idx);
            store_cs_v4(C4 + idx,
                        make_float4(av.x + bv.x, av.y + bv.y, av.z + bv.z, av.w + bv.w));
        }
    }

    if (rem > 0 && blockIdx.x == 0u && static_cast<int>(tid) < rem) {
        const size_t tail_idx = (n4 << 2) + tid;
        store_cs_f32(C + tail_idx, __ldg(A + tail_idx) + __ldg(B + tail_idx));
    }
}

// Co-aligned peel fast path (`A, B, C` share identical 4B/8B/12B offset mod 16)
__global__ __launch_bounds__(kBlockThreads) void matrix_add_vec4_peel_kernel(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ C,
    int peel,
    size_t n4,
    int rem) {
    const size_t tid = static_cast<size_t>(threadIdx.x);
    const size_t base = static_cast<size_t>(blockIdx.x) * kTileVec4;

    const float4* A4 = reinterpret_cast<const float4*>(A + peel);
    const float4* B4 = reinterpret_cast<const float4*>(B + peel);
    float4* C4 = reinterpret_cast<float4*>(C + peel);

    #pragma unroll
    for (int u = 0; u < kUnroll; ++u) {
        const size_t idx = base + static_cast<size_t>(u * kBlockThreads) + tid;
        if (idx < n4) {
            const float4 av = __ldg(A4 + idx);
            const float4 bv = __ldg(B4 + idx);
            store_cs_v4(C4 + idx,
                        make_float4(av.x + bv.x, av.y + bv.y, av.z + bv.z, av.w + bv.w));
        }
    }

    if (blockIdx.x == 0u) {
        if (static_cast<int>(tid) < peel) {
            store_cs_f32(C + tid, __ldg(A + tid) + __ldg(B + tid));
        }
        if (static_cast<int>(tid) < rem) {
            const size_t tail_idx = static_cast<size_t>(peel) + (n4 << 2) + tid;
            store_cs_f32(C + tail_idx, __ldg(A + tail_idx) + __ldg(B + tail_idx));
        }
    }
}

// General unaligned scalar fallback (mismatched `A, B, C` alignments)
__global__ __launch_bounds__(kBlockThreads) void matrix_add_scalar_opt_kernel(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ C,
    size_t total) {
    const size_t tid = static_cast<size_t>(threadIdx.x);
    const size_t base = static_cast<size_t>(blockIdx.x) * kTileVec4;

    #pragma unroll
    for (int u = 0; u < kUnroll; ++u) {
        const size_t idx = base + static_cast<size_t>(u * kBlockThreads) + tid;
        if (idx < total) {
            store_cs_f32(C + idx, __ldg(A + idx) + __ldg(B + idx));
        }
    }
}

}  // namespace

extern "C" void solve(const float* A, const float* B, float* C, int N) {
    if (N <= 0) {
        return;
    }

    const size_t total = static_cast<size_t>(N) * static_cast<size_t>(N);
    const uintptr_t ma = reinterpret_cast<uintptr_t>(A) & 15u;
    const uintptr_t mb = reinterpret_cast<uintptr_t>(B) & 15u;
    const uintptr_t mc = reinterpret_cast<uintptr_t>(C) & 15u;

    if ((ma | mb | mc) == 0u) {
        const size_t n4 = total >> 2;
        const int rem = static_cast<int>(total & 3u);
        size_t blocks = (n4 + kTileVec4 - 1u) / kTileVec4;
        if (blocks < 1u) {
            blocks = 1u;
        }
        if (rem == 0 && n4 <= 2147483647u) {
            matrix_add_vec4_int32_kernel<<<static_cast<unsigned int>(blocks), kBlockThreads>>>(
                reinterpret_cast<const float4*>(A),
                reinterpret_cast<const float4*>(B),
                reinterpret_cast<float4*>(C),
                static_cast<int>(n4));
        } else {
            matrix_add_vec4_aligned_kernel<<<static_cast<unsigned int>(blocks), kBlockThreads>>>(
                reinterpret_cast<const float4*>(A),
                reinterpret_cast<const float4*>(B),
                reinterpret_cast<float4*>(C),
                A, B, C, n4, rem);
        }
    } else if (ma == mb && mb == mc && ((ma & 3u) == 0u) && total >= 8u) {
        const int peel = static_cast<int>((16u - ma) >> 2);
        const size_t body = total - static_cast<size_t>(peel);
        const size_t n4 = body >> 2;
        const int rem = static_cast<int>(body & 3u);
        size_t blocks = (n4 + kTileVec4 - 1u) / kTileVec4;
        if (blocks < 1u) {
            blocks = 1u;
        }
        matrix_add_vec4_peel_kernel<<<static_cast<unsigned int>(blocks), kBlockThreads>>>(
            A, B, C, peel, n4, rem);
    } else {
        const unsigned int blocks = static_cast<unsigned int>((total + kTileVec4 - 1u) / kTileVec4);
        matrix_add_scalar_opt_kernel<<<blocks, kBlockThreads>>>(A, B, C, total);
    }
}
