#include <cuda_runtime.h>
#include <cstdint>

namespace {

constexpr int kThreads = 256;
constexpr int kMaxBlocks = 1024;

__device__ int64_t g_baseline_partials[kMaxBlocks];

__global__ void subarray_sum_stage1_kernel(const int* __restrict__ sub_in,
                                           int len) {
    __shared__ int64_t s_sum[kThreads];

    const int tid = threadIdx.x;
    const int global_tid = blockIdx.x * kThreads + tid;
    const int stride = gridDim.x * kThreads;

    int64_t acc = 0;
    for (int i = global_tid; i < len; i += stride) {
        acc += static_cast<int64_t>(sub_in[i]);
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
        g_baseline_partials[blockIdx.x] = s_sum[0];
    }
}

__global__ void subarray_sum_stage2_kernel(int* __restrict__ output, int num_blocks) {
    __shared__ int64_t s_sum[kThreads];

    const int tid = threadIdx.x;
    int64_t acc = 0;
    for (int i = tid; i < num_blocks; i += kThreads) {
        acc += g_baseline_partials[i];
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
        output[0] = static_cast<int>(s_sum[0]);
    }
}

}  // namespace

// input, output are device pointers (i.e. pointers to memory on the GPU)
extern "C" void solve(const int* input, int* output, int N, int S, int E) {
    if (N <= 0 || S < 0 || E < S || E >= N) {
        return;
    }

    const int len = E - S + 1;
    int blocks = (len + kThreads - 1) / kThreads;
    if (blocks > kMaxBlocks) {
        blocks = kMaxBlocks;
    }

    subarray_sum_stage1_kernel<<<blocks, kThreads>>>(input + S, len);
    subarray_sum_stage2_kernel<<<1, kThreads>>>(output, blocks);
}
