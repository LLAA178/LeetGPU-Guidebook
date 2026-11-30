#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace {

constexpr int kBlockThreads = 256;
constexpr uint32_t kRgbXorMask = 0x00ffffffu;  // Little-endian RGBA: invert R, G, B; preserve A!

// Primary 32-bit indexed fast path (`16B`-aligned `image`, `total_pixels % 4 == 0`, `num_v4 <= INT_MAX` —
// covers official `4096 x 5120` with zero 64-bit register pairs, zero tile split, and in-place L2 hit write-back!)
__global__ __launch_bounds__(kBlockThreads) void color_invert_vec4_int32_kernel(
    uint4* __restrict__ img4,
    int num_v4) {
    const int idx = static_cast<int>(blockIdx.x) * kBlockThreads + static_cast<int>(threadIdx.x);
    if (idx < num_v4) {
        uint4 v = __ldg(img4 + idx);
        v.x ^= kRgbXorMask;
        v.y ^= kRgbXorMask;
        v.z ^= kRgbXorMask;
        v.w ^= kRgbXorMask;
        img4[idx] = v;
    }
}

// General 16B-aligned path with 1..3 tail pixels or >8 GiB images
__global__ __launch_bounds__(kBlockThreads) void color_invert_vec4_tail_kernel(
    uint4* __restrict__ img4,
    uint32_t* __restrict__ img_u32,
    size_t num_v4,
    int rem_px) {
    const size_t tid = static_cast<size_t>(threadIdx.x);
    const size_t idx = static_cast<size_t>(blockIdx.x) * static_cast<size_t>(kBlockThreads) + tid;
    if (idx < num_v4) {
        uint4 v = __ldg(img4 + idx);
        v.x ^= kRgbXorMask;
        v.y ^= kRgbXorMask;
        v.z ^= kRgbXorMask;
        v.w ^= kRgbXorMask;
        img4[idx] = v;
    }

    if (rem_px > 0 && blockIdx.x == 0u && static_cast<int>(tid) < rem_px) {
        const size_t px_idx = (num_v4 << 2) + tid;
        img_u32[px_idx] ^= kRgbXorMask;
    }
}

// Secondary fast path (`4B`-aligned `image`, not `16B`-aligned)
__global__ __launch_bounds__(kBlockThreads) void color_invert_u32_kernel(
    uint32_t* __restrict__ img_u32,
    size_t total_pixels) {
    const size_t idx =
        static_cast<size_t>(blockIdx.x) * static_cast<size_t>(kBlockThreads) +
        static_cast<size_t>(threadIdx.x);
    if (idx < total_pixels) {
        img_u32[idx] ^= kRgbXorMask;
    }
}

// Byte fallback (arbitrary 1B-misaligned `image` pointer)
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
        size_t blocks = (num_v4 + static_cast<size_t>(kBlockThreads) - 1u) /
                        static_cast<size_t>(kBlockThreads);
        if (blocks < 1u) {
            blocks = 1u;
        }
        if (rem_px == 0 && num_v4 <= 2147483647u) {
            color_invert_vec4_int32_kernel<<<static_cast<unsigned int>(blocks), kBlockThreads>>>(
                reinterpret_cast<uint4*>(image),
                static_cast<int>(num_v4));
        } else {
            color_invert_vec4_tail_kernel<<<static_cast<unsigned int>(blocks), kBlockThreads>>>(
                reinterpret_cast<uint4*>(image),
                reinterpret_cast<uint32_t*>(image),
                num_v4,
                rem_px);
        }
    } else if ((addr & 3u) == 0u) {
        const unsigned int blocks =
            static_cast<unsigned int>((total_pixels + kBlockThreads - 1u) / kBlockThreads);
        color_invert_u32_kernel<<<blocks, kBlockThreads>>>(
            reinterpret_cast<uint32_t*>(image), total_pixels);
    } else {
        const unsigned int blocks =
            static_cast<unsigned int>((total_pixels + kBlockThreads - 1u) / kBlockThreads);
        color_invert_unaligned_bytes_kernel<<<blocks, kBlockThreads>>>(image, total_pixels);
    }
}
