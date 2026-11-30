#include <cuda_runtime.h>
#include <cmath>

namespace {

constexpr int kBaselineThreads = 256;

__global__ void dpo_partial_sums_baseline_kernel(
    const float* __restrict__ chosen_logps,
    const float* __restrict__ rejected_logps,
    const float* __restrict__ chosen_ref_logps,
    const float* __restrict__ rejected_ref_logps,
    double* __restrict__ partial_sums,
    float beta,
    int B) {
    __shared__ double s_sum[kBaselineThreads];

    const int tid = threadIdx.x;
    const int gid = blockIdx.x * blockDim.x + tid;
    const int stride = blockDim.x * gridDim.x;

    double local_sum = 0.0;
    for (int i = gid; i < B; i += stride) {
        const float chosen_margin = chosen_logps[i] - rejected_logps[i];
        const float ref_margin = chosen_ref_logps[i] - rejected_ref_logps[i];
        const float z = beta * (chosen_margin - ref_margin);
        const float x = -z;
        const float loss = fmaxf(x, 0.0f) + log1pf(expf(-fabsf(x)));
        local_sum += static_cast<double>(loss);
    }
    s_sum[tid] = local_sum;
    __syncthreads();

    for (int offset = kBaselineThreads / 2; offset > 0; offset >>= 1) {
        if (tid < offset) {
            s_sum[tid] += s_sum[tid + offset];
        }
        __syncthreads();
    }

    if (tid == 0) {
        partial_sums[blockIdx.x] = s_sum[0];
    }
}

__global__ void dpo_final_mean_baseline_kernel(
    const double* __restrict__ partial_sums,
    float* __restrict__ output,
    int num_blocks,
    int B) {
    __shared__ double s_sum[kBaselineThreads];

    const int tid = threadIdx.x;
    double local_sum = 0.0;
    for (int i = tid; i < num_blocks; i += kBaselineThreads) {
        local_sum += partial_sums[i];
    }
    s_sum[tid] = local_sum;
    __syncthreads();

    for (int offset = kBaselineThreads / 2; offset > 0; offset >>= 1) {
        if (tid < offset) {
            s_sum[tid] += s_sum[tid + offset];
        }
        __syncthreads();
    }

    if (tid == 0) {
        output[0] = static_cast<float>(s_sum[0] / static_cast<double>(B));
    }
}

}  // namespace

// chosen_logps, rejected_logps, chosen_ref_logps, rejected_ref_logps, output are device pointers
extern "C" void solve(const float* chosen_logps, const float* rejected_logps,
                      const float* chosen_ref_logps, const float* rejected_ref_logps, float* output,
                      float beta, int B) {
    if (B <= 0) {
        return;
    }

    int blocks = (B + kBaselineThreads - 1) / kBaselineThreads;
    if (blocks > 256) {
        blocks = 256;
    }

    double* d_partial = nullptr;
    cudaMalloc(&d_partial, static_cast<size_t>(blocks) * sizeof(double));
    dpo_partial_sums_baseline_kernel<<<blocks, kBaselineThreads>>>(
        chosen_logps, rejected_logps, chosen_ref_logps, rejected_ref_logps, d_partial, beta, B);
    dpo_final_mean_baseline_kernel<<<1, kBaselineThreads>>>(d_partial, output, blocks, B);
    cudaFree(d_partial);
}
