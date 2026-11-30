#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace {

constexpr int kWarp = 32;
constexpr int kThreads = 256;
constexpr int kWarps = kThreads / kWarp;
constexpr int kUnroll = 4;  // 4 chunks * 128 px = 512 px/warp, 4096 px/block (12 float4 loads in flight!)
constexpr unsigned kFullMask = 0xffffffffu;

__device__ __forceinline__ float4 shfl_f4(const float4& v, int src_lane) {
    return make_float4(__shfl_sync(kFullMask, v.x, src_lane),
                       __shfl_sync(kFullMask, v.y, src_lane),
                       __shfl_sync(kFullMask, v.z, src_lane),
                       __shfl_sync(kFullMask, v.w, src_lane));
}

// ============================================================================
// Chinese Remainder Theorem (`Z_96 ~= Z_3 x Z_32`) Register RGB De-Interleave:
// - Warp loads 3 contiguous 512B waves `v0, v1, v2` (`96` float4s = `128` px).
// - Exact divisionless `r3 = lane - ((lane * 43) >> 7) * 3` for `lane in 0..31`
//   sorts `{v0, v1, v2}` locally by `q mod 3`, letting one warp shuffle per
//   `u0, u1, u2` deliver 4 contiguous RGB pixels with ZERO smem and ZERO barriers!
// ============================================================================
__device__ __forceinline__ float4 crt_rgb_chunk_to_gray4(const float4& v0,
                                                         const float4& v1,
                                                         const float4& v2,
                                                         int r3,
                                                         int s0,
                                                         int s1,
                                                         int s2) {
    const float4 u0 = (r3 == 0) ? v0 : ((r3 == 1) ? v1 : v2);
    const float4 u1 = (r3 == 1) ? v0 : ((r3 == 2) ? v1 : v2);
    const float4 u2 = (r3 == 2) ? v0 : ((r3 == 0) ? v1 : v2);

    const float4 a = shfl_f4(u0, s0);  // (R0, G0, B0, R1)
    const float4 b = shfl_f4(u1, s1);  // (G1, B1, R2, G2)
    const float4 c = shfl_f4(u2, s2);  // (B2, R3, G3, B3)

    const float g0 = (0.299f * a.x + 0.587f * a.y) + 0.114f * a.z;
    const float g1 = (0.299f * a.w + 0.587f * b.x) + 0.114f * b.y;
    const float g2 = (0.299f * b.z + 0.587f * b.w) + 0.114f * c.x;
    const float g3 = (0.299f * c.y + 0.587f * c.z) + 0.114f * c.w;
    return make_float4(g0, g1, g2, g3);
}

// Primary 16B-aligned exact-tile fast path (`total_pixels % 512 == 0` and 32-bit indexable,
// covers `2048 x 2048 = 4,194,304` with 12 back-to-back `__ldg`s & zero tail branches!)
__global__ __launch_bounds__(kThreads) void rgb_to_gray_crt_u4_exact_kernel(
    const float4* __restrict__ in4,
    float4* __restrict__ out4,
    int full_chunks) {
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int q3 = (lane * 43) >> 7;
    const int r3 = lane - q3 * 3;
    const int s0 = (3 * lane + 0) & 31;
    const int s1 = (3 * lane + 1) & 31;
    const int s2 = (3 * lane + 2) & 31;

    const int c0 = (static_cast<int>(blockIdx.x) * kWarps + warp) * kUnroll;
    if (c0 + kUnroll <= full_chunks) {
        float4 v0[kUnroll], v1[kUnroll], v2[kUnroll];
        #pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
            const int base = (c0 + u) * 96;
            v0[u] = __ldg(&in4[base + lane]);
            v1[u] = __ldg(&in4[base + 32 + lane]);
            v2[u] = __ldg(&in4[base + 64 + lane]);
        }
        #pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
            out4[(c0 + u) * 32 + lane] =
                crt_rgb_chunk_to_gray4(v0[u], v1[u], v2[u], r3, s0, s1, s2);
        }
    } else {
        #pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
            if (c0 + u < full_chunks) {
                const int base = (c0 + u) * 96;
                const float4 a0 = __ldg(&in4[base + lane]);
                const float4 a1 = __ldg(&in4[base + 32 + lane]);
                const float4 a2 = __ldg(&in4[base + 64 + lane]);
                out4[(c0 + u) * 32 + lane] =
                    crt_rgb_chunk_to_gray4(a0, a1, a2, r3, s0, s1, s2);
            }
        }
    }
}

// General 16B-aligned CRT path with scalar tail cleanup in block 0
__global__ __launch_bounds__(kThreads) void rgb_to_gray_crt_u4_tail_kernel(
    const float* __restrict__ input,
    float* __restrict__ output,
    int total_pixels) {
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int q3 = (lane * 43) >> 7;
    const int r3 = lane - q3 * 3;
    const int s0 = (3 * lane + 0) & 31;
    const int s1 = (3 * lane + 1) & 31;
    const int s2 = (3 * lane + 2) & 31;

    const float4* __restrict__ in4 = reinterpret_cast<const float4*>(input);
    float4* __restrict__ out4 = reinterpret_cast<float4*>(output);

    const int full_chunks = total_pixels >> 7;
    const int c0 = (static_cast<int>(blockIdx.x) * kWarps + warp) * kUnroll;

    #pragma unroll
    for (int u = 0; u < kUnroll; ++u) {
        if (c0 + u < full_chunks) {
            const size_t base = static_cast<size_t>(c0 + u) * 96u;
            const float4 a0 = __ldg(&in4[base + lane]);
            const float4 a1 = __ldg(&in4[base + 32u + lane]);
            const float4 a2 = __ldg(&in4[base + 64u + lane]);
            out4[static_cast<size_t>(c0 + u) * 32u + lane] =
                crt_rgb_chunk_to_gray4(a0, a1, a2, r3, s0, s1, s2);
        }
    }

    if (blockIdx.x == 0u) {
        for (int px = (full_chunks << 7) + tid; px < total_pixels; px += kThreads) {
            const size_t base = static_cast<size_t>(px) * 3u;
            output[px] = (0.299f * __ldg(&input[base + 0]) +
                          0.587f * __ldg(&input[base + 1])) +
                         0.114f * __ldg(&input[base + 2]);
        }
    }
}

// Coalesced shared-staging fallback for misaligned pointers or tiny images (< 128 px)
__global__ __launch_bounds__(kThreads) void rgb_to_gray_unaligned_kernel(
    const float* __restrict__ input,
    float* __restrict__ output,
    int total_pixels) {
    __shared__ float s_tile[3 * kThreads];

    const int tid = static_cast<int>(threadIdx.x);
    for (int base_px = static_cast<int>(blockIdx.x) * kThreads;
         base_px < total_pixels;
         base_px += static_cast<int>(gridDim.x) * kThreads) {
        int count = total_pixels - base_px;
        if (count > kThreads) count = kThreads;

        const float* tile_in = input + static_cast<size_t>(base_px) * 3u;
        for (int i = tid; i < 3 * count; i += kThreads) {
            s_tile[i] = __ldg(&tile_in[i]);
        }
        __syncthreads();

        if (tid < count) {
            const float r = s_tile[3 * tid + 0];
            const float g = s_tile[3 * tid + 1];
            const float b = s_tile[3 * tid + 2];
            output[base_px + tid] = (0.299f * r + 0.587f * g) + 0.114f * b;
        }
        __syncthreads();
    }
}

}  // namespace

extern "C" void solve(const float* input, float* output, int width, int height) {
    if (width <= 0 || height <= 0) {
        return;
    }

    const int total_pixels = width * height;
    const uintptr_t align_mask =
        reinterpret_cast<uintptr_t>(input) | reinterpret_cast<uintptr_t>(output);

    if ((align_mask & 15u) == 0u && total_pixels >= 128) {
        const int chunks = total_pixels >> 7;
        int blocks = (chunks + (kUnroll * kWarps) - 1) / (kUnroll * kWarps);
        if (blocks < 1) blocks = 1;
        if ((total_pixels & 127) == 0 && static_cast<size_t>(chunks) * 96u <= 2147483647u) {
            rgb_to_gray_crt_u4_exact_kernel<<<static_cast<unsigned>(blocks), kThreads>>>(
                reinterpret_cast<const float4*>(input),
                reinterpret_cast<float4*>(output),
                chunks);
        } else {
            rgb_to_gray_crt_u4_tail_kernel<<<static_cast<unsigned>(blocks), kThreads>>>(
                input, output, total_pixels);
        }
    } else {
        int blocks = (total_pixels + kThreads - 1) / kThreads;
        if (blocks < 1) blocks = 1;
        if (blocks > 512) blocks = 512;

        rgb_to_gray_unaligned_kernel<<<static_cast<unsigned>(blocks), kThreads>>>(
            input, output, total_pixels);
    }
}
