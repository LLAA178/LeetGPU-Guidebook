#include <cuda_runtime.h>
#include <cstddef>

namespace {

constexpr int kBaselineThreads = 256;

__global__ void group_norm_baseline_kernel(
    const float* __restrict__ X,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    float* __restrict__ Y,
    int C_per_group,
    int HW,
    int G,
    float eps) {
    __shared__ double s_sum[kBaselineThreads];
    __shared__ double s_var[kBaselineThreads];

    const int ng = blockIdx.x;
    const int tid = threadIdx.x;
    const int g = ng % G;
    const int c_base = g * C_per_group;
    const int group_elems = C_per_group * HW;

    const size_t base_offset = static_cast<size_t>(ng) * static_cast<size_t>(group_elems);
    const float* __restrict__ x_grp = X + base_offset;
    float* __restrict__ y_grp = Y + base_offset;

    double local_sum = 0.0;
    for (int idx = tid; idx < group_elems; idx += kBaselineThreads) {
        local_sum += static_cast<double>(x_grp[idx]);
    }
    s_sum[tid] = local_sum;
    __syncthreads();

    for (int offset = kBaselineThreads / 2; offset > 0; offset >>= 1) {
        if (tid < offset) {
            s_sum[tid] += s_sum[tid + offset];
        }
        __syncthreads();
    }

    const double mean_d = s_sum[0] / static_cast<double>(group_elems);
    const float mean = static_cast<float>(mean_d);

    double local_var = 0.0;
    for (int idx = tid; idx < group_elems; idx += kBaselineThreads) {
        const double diff = static_cast<double>(x_grp[idx]) - mean_d;
        local_var += diff * diff;
    }
    s_var[tid] = local_var;
    __syncthreads();

    for (int offset = kBaselineThreads / 2; offset > 0; offset >>= 1) {
        if (tid < offset) {
            s_var[tid] += s_var[tid + offset];
        }
        __syncthreads();
    }

    const float var = static_cast<float>(s_var[0] / static_cast<double>(group_elems));
    const float rstd = rsqrtf(var + eps);

    for (int idx = tid; idx < group_elems; idx += kBaselineThreads) {
        const int c = c_base + (idx / HW);
        y_grp[idx] = ((x_grp[idx] - mean) * rstd) * gamma[c] + beta[c];
    }
}

}  // namespace

// X, gamma, beta, Y are device pointers
extern "C" void solve(const float* X, const float* gamma, const float* beta, float* Y, int N, int C,
                      int H, int W, int G, float eps) {
    if (N <= 0 || C <= 0 || H <= 0 || W <= 0 || G <= 0) {
        return;
    }

    const int num_groups = N * G;
    const int C_per_group = C / G;
    const int HW = H * W;
    group_norm_baseline_kernel<<<num_groups, kBaselineThreads>>>(
        X, gamma, beta, Y, C_per_group, HW, G, eps);
}
