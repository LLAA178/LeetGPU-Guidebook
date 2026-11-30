#include <cuda_runtime.h>

#include <cstddef>

namespace {

__global__ __launch_bounds__(256) void color_inversion_baseline_kernel(
    unsigned char* image,
    size_t total_pixels) {
    const size_t idx =
        static_cast<size_t>(blockIdx.x) * 256u + static_cast<size_t>(threadIdx.x);
    if (idx < total_pixels) {
        const size_t base = idx * 4u;
        image[base + 0] = static_cast<unsigned char>(255u - image[base + 0]);
        image[base + 1] = static_cast<unsigned char>(255u - image[base + 1]);
        image[base + 2] = static_cast<unsigned char>(255u - image[base + 2]);
    }
}

}  // namespace

extern "C" void solve(unsigned char* image, int width, int height) {
    if (width <= 0 || height <= 0) {
        return;
    }

    const size_t total_pixels = static_cast<size_t>(width) * static_cast<size_t>(height);
    const unsigned int threads = 256;
    const unsigned int blocks = static_cast<unsigned int>((total_pixels + 255u) / 256u);

    color_inversion_baseline_kernel<<<blocks, threads>>>(image, total_pixels);
}
