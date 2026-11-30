#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace {

constexpr int kThreads = 256;
constexpr int kMaxBlocks = 1024;

__device__ double g_base_partials[kMaxBlocks];

__global__ __launch_bounds__(kThreads) void fp16_dot_stage1_kernel(const half* __restrict__ A,
                                                                   const half* __restrict__ B,
                                                                   int N) {
    __shared__ double s_sum[kThreads];

    const int tid = threadIdx.x;
    const int stride = gridDim.x * kThreads;

    double acc = 0.0;
    for (int i = blockIdx.x * kThreads + tid; i < N; i += stride) {
        const float a = __half2float(A[i]);
        const float b = __half2float(B[i]);
        acc += static_cast<double>(a * b);
    }

    s_sum[tid] = acc;
    __syncthreads();

    for (int offset = kThreads / 2; offset > 0; offset >>= 1) {
        if (tid < offset) {
            s_sum[tid] += s_sum[tid + offset];
        }
        __syncthreads();
    }

    if (tid == 0) {
        g_base_partials[blockIdx.x] = s_sum[0];
    }
}

__global__ __launch_bounds__(kThreads) void fp16_dot_stage2_kernel(half* __restrict__ result,
                                                                   int num_blocks) {
    __shared__ double s_sum[kThreads];

    const int tid = threadIdx.x;
    double acc = 0.0;
    for (int i = tid; i < num_blocks; i += kThreads) {
        acc += g_base_partials[i];
    }

    s_sum[tid] = acc;
    __syncthreads();

    for (int offset = kThreads / 2; offset > 0; offset >>= 1) {
        if (tid < offset) {
            s_sum[tid] += s_sum[tid + offset];
        }
        __syncthreads();
    }

    if (tid == 0) {
        result[0] = __float2half(static_cast<float>(s_sum[0]));
    }
}

}  // namespace

// A, B, result are device pointers
extern "C" void solve(const half* A, const half* B, half* result, int N) {
    if (N <= 0) {
        return;
    }

    int blocks = (N + kThreads - 1) / kThreads;
    if (blocks < 1) blocks = 1;
    if (blocks > kMaxBlocks) blocks = kMaxBlocks;

    fp16_dot_stage1_kernel<<<blocks, kThreads>>>(A, B, N);
    fp16_dot_stage2_kernel<<<1, kThreads>>>(result, blocks);
}
