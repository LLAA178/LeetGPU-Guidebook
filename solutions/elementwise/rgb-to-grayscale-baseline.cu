#include <cuda_runtime.h>

namespace {

constexpr int kThreads = 256;

__global__ __launch_bounds__(kThreads) void rgb_to_grayscale_baseline_kernel(
    const float* __restrict__ input,
    float* __restrict__ output,
    int total_pixels) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total_pixels) {
        const int rgb_idx = 3 * idx;
        const float r = input[rgb_idx + 0];
        const float g = input[rgb_idx + 1];
        const float b = input[rgb_idx + 2];
        output[idx] = (0.299f * r + 0.587f * g) + 0.114f * b;
    }
}

}  // namespace

// input, output are device pointers
extern "C" void solve(const float* input, float* output, int width, int height) {
    if (width <= 0 || height <= 0) {
        return;
    }
    const int total_pixels = width * height;
    const int blocks = (total_pixels + kThreads - 1) / kThreads;
    rgb_to_grayscale_baseline_kernel<<<blocks, kThreads>>>(input, output, total_pixels);
}
