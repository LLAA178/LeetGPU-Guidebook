#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>

namespace {

constexpr int kWarpSize = 32;
constexpr int kThreads = 256;
constexpr int kMaxBlocks = 512;
constexpr unsigned kFullMask = 0xffffffffu;

__device__ double g_baseline_block_sums[kMaxBlocks];

__device__ __forceinline__ float warp_reduce_max(float val) {
    #pragma unroll
    for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_down_sync(kFullMask, val, offset));
    }
    return val;
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(kFullMask, val, offset);
    }
    return val;
}

__device__ __forceinline__ double warp_reduce_sum_f64(double val) {
    #pragma unroll
    for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(kFullMask, val, offset);
    }
    return val;
}

__global__ __launch_bounds__(kThreads) void cross_entropy_baseline_row_kernel(
    const float* __restrict__ logits,
    const int* __restrict__ true_labels,
    int N,
    int C) {
    constexpr int kWarps = kThreads / kWarpSize;
    __shared__ float s_warp_vals[kWarps];
    __shared__ float s_row_scalar;

    const int tid = threadIdx.x;
    const int lane = tid & (kWarpSize - 1);
    const int warp = tid >> 5;

    double block_loss_sum = 0.0;

    for (int row = blockIdx.x; row < N; row += gridDim.x) {
        const size_t row_base = static_cast<size_t>(row) * static_cast<size_t>(C);
        const float* __restrict__ row_logits = logits + row_base;

        // Pass 1: find row maximum for numerical stability.
        float local_max = -INFINITY;
        for (int j = tid; j < C; j += kThreads) {
            local_max = fmaxf(local_max, row_logits[j]);
        }
        local_max = warp_reduce_max(local_max);
        if (lane == 0) {
            s_warp_vals[warp] = local_max;
        }
        __syncthreads();

        if (warp == 0) {
            float bmax = (lane < kWarps) ? s_warp_vals[lane] : -INFINITY;
            bmax = warp_reduce_max(bmax);
            if (lane == 0) {
                s_row_scalar = bmax;
            }
        }
        __syncthreads();
        const float row_max = s_row_scalar;

        // Pass 2: accumulate sum(exp(logits[row, j] - row_max)).
        float local_sum = 0.0f;
        for (int j = tid; j < C; j += kThreads) {
            local_sum += expf(row_logits[j] - row_max);
        }
        local_sum = warp_reduce_sum(local_sum);
        if (lane == 0) {
            s_warp_vals[warp] = local_sum;
        }
        __syncthreads();

        if (warp == 0) {
            float bsum = (lane < kWarps) ? s_warp_vals[lane] : 0.0f;
            bsum = warp_reduce_sum(bsum);
            if (lane == 0) {
                // Pass 3: read target class logit and compute row cross-entropy loss.
                const int label = true_labels[row];
                const float target = row_logits[label];
                const double row_loss = static_cast<double>(row_max) +
                                        log(static_cast<double>(bsum)) -
                                        static_cast<double>(target);
                block_loss_sum += row_loss;
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        g_baseline_block_sums[blockIdx.x] = block_loss_sum;
    }
}

__global__ __launch_bounds__(kThreads) void cross_entropy_baseline_reduce_kernel(
    float* __restrict__ loss,
    int num_blocks,
    int N) {
    constexpr int kWarps = kThreads / kWarpSize;
    __shared__ double s_warp_sums[kWarps];

    const int tid = threadIdx.x;
    const int lane = tid & (kWarpSize - 1);
    const int warp = tid >> 5;

    double sum = 0.0;
    for (int i = tid; i < num_blocks; i += kThreads) {
        sum += g_baseline_block_sums[i];
    }
    sum = warp_reduce_sum_f64(sum);
    if (lane == 0) {
        s_warp_sums[warp] = sum;
    }
    __syncthreads();

    if (warp == 0) {
        double total = (lane < kWarps) ? s_warp_sums[lane] : 0.0;
        total = warp_reduce_sum_f64(total);
        if (lane == 0) {
            loss[0] = static_cast<float>(total / static_cast<double>(N));
        }
    }
}

}  // namespace

extern "C" void solve(const float* logits, const int* true_labels, float* loss, int N, int C) {
    if (N <= 0 || C <= 0) {
        return;
    }
    const int num_blocks = (N < kMaxBlocks) ? N : kMaxBlocks;
    cross_entropy_baseline_row_kernel<<<num_blocks, kThreads>>>(logits, true_labels, N, C);
    cross_entropy_baseline_reduce_kernel<<<1, kThreads>>>(loss, num_blocks, N);
}
