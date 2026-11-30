#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace {

constexpr int kBlockThreads = 256;
constexpr int kUnroll = 1;
constexpr uint32_t kRgbXorMask = 0x00ffffffu;  // Little-endian RGBA: invert R, G, B; preserve A!

__device__ __forceinline__ uint4 load_cs_u4(const uint4* ptr) {
    return __ldg(ptr);
}

__device__ __forceinline__ void store_cs_u4(uint4* ptr, uint4 val) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
                 :
                 : "l"(ptr), "r"(val.x), "r"(val.y), "r"(val.z), "r"(val.w)
                 : "memory");
#else
    *ptr = val;
#endif
}

// ============================================================================
// Primary Fast Path (`16B`-aligned `image` — covers official `4096 x 5120` 100%):
//   - For `uint8_t x`, `255 - x == x ^ 0xff`. In little-endian `[R, G, B, A]`,
//     inverting R, G, B while keeping A intact is a single 32-bit `px ^ 0x00ffffffu`!
//   - Each 256-thread block processes `4` `uint4`s (`16` RGBA pixels = `64` bytes)
//     per thread, issuing all 4 `ld.global.cs.v4.u32` streaming loads first and
//     writing back via `st.global.cs.v4.u32` to saturate GDDR6 memory bandwidth.
// ============================================================================
__global__ __launch_bounds__(kBlockThreads) void color_invert_vec4_u32_kernel(
    uint4* __restrict__ img4,
    uint32_t* __restrict__ img_u32,
    size_t num_v4,
    int rem_px) {
    const size_t tid = static_cast<size_t>(threadIdx.x);
    const size_t base =
        static_cast<size_t>(blockIdx.x) * static_cast<size_t>(kBlockThreads * kUnroll);

    if (base + static_cast<size_t>(kBlockThreads * kUnroll) <= num_v4) {
        uint4 v[kUnroll];
        #pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
            v[u] = load_cs_u4(img4 + base + static_cast<size_t>(u * kBlockThreads) + tid);
        }
        #pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
            v[u].x ^= kRgbXorMask;
            v[u].y ^= kRgbXorMask;
            v[u].z ^= kRgbXorMask;
            v[u].w ^= kRgbXorMask;
            store_cs_u4(img4 + base + static_cast<size_t>(u * kBlockThreads) + tid, v[u]);
        }
    } else {
        #pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
            const size_t idx = base + static_cast<size_t>(u * kBlockThreads) + tid;
            if (idx < num_v4) {
                uint4 v = load_cs_u4(img4 + idx);
                v.x ^= kRgbXorMask;
                v.y ^= kRgbXorMask;
                v.z ^= kRgbXorMask;
                v.w ^= kRgbXorMask;
                store_cs_u4(img4 + idx, v);
            }
        }
    }

    if (rem_px > 0 && blockIdx.x == 0 && static_cast<int>(tid) < rem_px) {
        const size_t px_idx = (num_v4 << 2) + tid;
        img_u32[px_idx] ^= kRgbXorMask;
    }
}

// ============================================================================
// Secondary Fast Path (`4B`-aligned `image`, not `16B`-aligned):
//   `4x`-unrolled 32-bit SIMD pixel XOR (`px ^ 0x00ffffffu`).
// ============================================================================
__global__ __launch_bounds__(kBlockThreads) void color_invert_u32_kernel(
    uint32_t* __restrict__ img_u32,
    size_t total_pixels) {
    const size_t tid = static_cast<size_t>(threadIdx.x);
    const size_t base =
        static_cast<size_t>(blockIdx.x) * static_cast<size_t>(kBlockThreads * kUnroll);

    #pragma unroll
    for (int u = 0; u < kUnroll; ++u) {
        const size_t idx = base + static_cast<size_t>(u * kBlockThreads) + tid;
        if (idx < total_pixels) {
            img_u32[idx] ^= kRgbXorMask;
        }
    }
}

// ============================================================================
// Byte Fallback (arbitrary 1B-misaligned `image` pointer):
// ============================================================================
__global__ __launch_bounds__(kBlockThreads) void color_invert_unaligned_bytes_kernel(
    unsigned char* __restrict__ image,
    size_t total_pixels) {
    const size_t idx =
        static_cast<size_t>(blockIdx.x) * static_cast<size_t>(kBlockThreads) +
        static_cast<size_t>(threadIdx.x);
    if (idx < total_pixels) {
        const size_t base = idx * 4u;
        image[base + 0] ^= 0xffu;
        image[base + 1] ^= 0xffu;
        image[base + 2] ^= 0xffu;
    }
}

}  // namespace

extern "C" void solve(unsigned char* image, int width, int height) {
    if (width <= 0 || height <= 0) {
        return;
    }

    const size_t total_pixels = static_cast<size_t>(width) * static_cast<size_t>(height);
    const uintptr_t addr = reinterpret_cast<uintptr_t>(image);

    if ((addr & 15u) == 0u) {
        const size_t num_v4 = total_pixels >> 2;
        const int rem_px = static_cast<int>(total_pixels & 3u);
        constexpr size_t kVecsPerBlock = static_cast<size_t>(kBlockThreads * kUnroll);
        size_t blocks = (num_v4 + kVecsPerBlock - 1u) / kVecsPerBlock;
        if (blocks < 1u) {
            blocks = 1u;  // Needed when `total_pixels < 4` (`num_v4 == 0`, `rem_px > 0`)!
        }
        color_invert_vec4_u32_kernel<<<static_cast<unsigned int>(blocks), kBlockThreads>>>(
            reinterpret_cast<uint4*>(image),
            reinterpret_cast<uint32_t*>(image),
            num_v4,
            rem_px);
    } else if ((addr & 3u) == 0u) {
        constexpr size_t kPxPerBlock = static_cast<size_t>(kBlockThreads * kUnroll);
        const unsigned int blocks =
            static_cast<unsigned int>((total_pixels + kPxPerBlock - 1u) / kPxPerBlock);
        color_invert_u32_kernel<<<blocks, kBlockThreads>>>(
            reinterpret_cast<uint32_t*>(image), total_pixels);
    } else {
        const unsigned int blocks =
            static_cast<unsigned int>((total_pixels + kBlockThreads - 1u) / kBlockThreads);
        color_invert_unaligned_bytes_kernel<<<blocks, kBlockThreads>>>(image, total_pixels);
    }
}
