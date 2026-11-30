#include <cuda_runtime.h>
#include <cfloat>
#include <cmath>

namespace {

constexpr int kWarp = 32;
constexpr int kThreads = 256;
constexpr int kWarps = kThreads / kWarp;
constexpr int kMaxBlocks = 1024;
constexpr unsigned kFullMask = 0xffffffffu;

__device__ float g_part[kMaxBlocks];
__device__ float g_max_val;
__device__ float g_sum_val;

__device__ __forceinline__ float block_reduce_max(float v, float* s_warp) {
    const int lane = threadIdx.x & (kWarp - 1);
    const int warp = threadIdx.x / kWarp;
    #pragma unroll
    for (int offset = kWarp / 2; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_down_sync(kFullMask, v, offset));
    }
    if (lane == 0) s_warp[warp] = v;
    __syncthreads();

    float out = -FLT_MAX;
    if (warp == 0) {
        out = (lane < kWarps) ? s_warp[lane] : -FLT_MAX;
        #pragma unroll
        for (int offset = kWarp / 2; offset > 0; offset >>= 1) {
            out = fmaxf(out, __shfl_down_sync(kFullMask, out, offset));
        }
    }
    return out;
}

__device__ __forceinline__ float block_reduce_sum(float v, float* s_warp) {
    const int lane = threadIdx.x & (kWarp - 1);
    const int warp = threadIdx.x / kWarp;
    #pragma unroll
    for (int offset = kWarp / 2; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(kFullMask, v, offset);
    }
    if (lane == 0) s_warp[warp] = v;
    __syncthreads();

    float out = 0.0f;
    if (warp == 0) {
        out = (lane < kWarps) ? s_warp[lane] : 0.0f;
        #pragma unroll
        for (int offset = kWarp / 2; offset > 0; offset >>= 1) {
            out += __shfl_down_sync(kFullMask, out, offset);
        }
    }
    return out;
}

__global__ __launch_bounds__(kThreads) void softmax_max_pass1_kernel(
    const float* __restrict__ input,
    int n) {
    __shared__ float s_warp[kWarps];
    float m = -FLT_MAX;
    for (int i = blockIdx.x * kThreads + threadIdx.x; i < n; i += gridDim.x * kThreads) {
        m = fmaxf(m, input[i]);
    }
    m = block_reduce_max(m, s_warp);
    if (threadIdx.x == 0) g_part[blockIdx.x] = m;
}

__global__ __launch_bounds__(kThreads) void softmax_max_pass2_kernel(int num_blocks) {
    __shared__ float s_warp[kWarps];
    float m = -FLT_MAX;
    for (int i = threadIdx.x; i < num_blocks; i += kThreads) {
        m = fmaxf(m, g_part[i]);
    }
    m = block_reduce_max(m, s_warp);
    if (threadIdx.x == 0) g_max_val = m;
}

__global__ __launch_bounds__(kThreads) void softmax_sum_pass1_kernel(
    const float* __restrict__ input,
    int n) {
    __shared__ float s_warp[kWarps];
    const float max_v = g_max_val;
    float s = 0.0f;
    for (int i = blockIdx.x * kThreads + threadIdx.x; i < n; i += gridDim.x * kThreads) {
        s += expf(input[i] - max_v);
    }
    s = block_reduce_sum(s, s_warp);
    if (threadIdx.x == 0) g_part[blockIdx.x] = s;
}

__global__ __launch_bounds__(kThreads) void softmax_sum_pass2_kernel(int num_blocks) {
    __shared__ float s_warp[kWarps];
    float s = 0.0f;
    for (int i = threadIdx.x; i < num_blocks; i += kThreads) {
        s += g_part[i];
    }
    s = block_reduce_sum(s, s_warp);
    if (threadIdx.x == 0) g_sum_val = s;
}

__global__ __launch_bounds__(kThreads) void softmax_norm_pass3_kernel(
    const float* __restrict__ input,
    float* __restrict__ output,
    int n) {
    const float max_v = g_max_val;
    const float inv_s = 1.0f / g_sum_val;
    for (int i = blockIdx.x * kThreads + threadIdx.x; i < n; i += gridDim.x * kThreads) {
        output[i] = expf(input[i] - max_v) * inv_s;
    }
}

}  // namespace

// input, output are device pointers (i.e. pointers to memory on the GPU)
extern "C" void solve(const float* input, float* output, int N) {
    if (N <= 0) {
        return;
    }

    int blocks = (N + kThreads - 1) / kThreads;
    if (blocks > kMaxBlocks) {
        blocks = kMaxBlocks;
    }
    const unsigned grid = static_cast<unsigned>(blocks);

    softmax_max_pass1_kernel<<<grid, kThreads>>>(input, N);
    softmax_max_pass2_kernel<<<1, kThreads>>>(blocks);
    softmax_sum_pass1_kernel<<<grid, kThreads>>>(input, N);
    softmax_sum_pass2_kernel<<<1, kThreads>>>(blocks);
    softmax_norm_pass3_kernel<<<grid, kThreads>>>(input, output, N);
}
