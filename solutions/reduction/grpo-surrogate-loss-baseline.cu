#include <cuda_runtime.h>
#include <cmath>

namespace {

constexpr int kThreads = 256;
constexpr int kMaxBlocks = 1024;
constexpr int kMaxBG = 256 * 1024;

__device__ float g_advantages[kMaxBG];
__device__ double g_partial_sums[kMaxBlocks];

__global__ void grpo_advantages_kernel(const float* __restrict__ rewards,
                                       int B,
                                       int G) {
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) {
        return;
    }

    const float* row = rewards + static_cast<size_t>(b) * static_cast<size_t>(G);
    float* adv_row = g_advantages + static_cast<size_t>(b) * static_cast<size_t>(G);

    float sum = 0.0f;
    for (int g = 0; g < G; ++g) {
        sum += row[g];
    }
    const float mu = sum / static_cast<float>(G);

    float sq_sum = 0.0f;
    for (int g = 0; g < G; ++g) {
        const float diff = row[g] - mu;
        sq_sum += diff * diff;
    }
    const float sigma = sqrtf(sq_sum / static_cast<float>(G));
    const float inv_denom = 1.0f / (sigma + 1e-8f);

    for (int g = 0; g < G; ++g) {
        adv_row[g] = (row[g] - mu) * inv_denom;
    }
}

__global__ void grpo_token_loss_kernel(const float* __restrict__ log_pi,
                                       const float* __restrict__ log_pi_old,
                                       const float* __restrict__ log_ref,
                                       float clip_lo,
                                       float clip_hi,
                                       float beta,
                                       size_t total_tokens,
                                       int S) {
    __shared__ double s_sum[kThreads];

    const int tid = threadIdx.x;
    const size_t global_tid = static_cast<size_t>(blockIdx.x) * kThreads + static_cast<size_t>(tid);
    const size_t stride = static_cast<size_t>(gridDim.x) * kThreads;

    double acc = 0.0;
    for (size_t idx = global_tid; idx < total_tokens; idx += stride) {
        const size_t bg = idx / static_cast<size_t>(S);
        const float adv = g_advantages[bg];
        const float lp = log_pi[idx];
        const float lpo = log_pi_old[idx];
        const float lref = log_ref[idx];

        const float r = expf(lp - lpo);
        const float r_hat = fminf(fmaxf(r, clip_lo), clip_hi);
        const float surr = fminf(r * adv, r_hat * adv);

        const float d = lref - lp;
        const float kl = expf(d) - d - 1.0f;
        acc += static_cast<double>(surr - beta * kl);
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
        g_partial_sums[blockIdx.x] = s_sum[0];
    }
}

__global__ void grpo_reduce_final_kernel(float* __restrict__ output,
                                         int num_blocks,
                                         double neg_inv_total) {
    __shared__ double s_sum[kThreads];

    const int tid = threadIdx.x;
    double acc = 0.0;
    for (int i = tid; i < num_blocks; i += kThreads) {
        acc += g_partial_sums[i];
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
        output[0] = static_cast<float>(s_sum[0] * neg_inv_total);
    }
}

}  // namespace

// rewards, log_pi, log_pi_old, log_ref, output are device pointers
extern "C" void solve(const float* rewards,
                      const float* log_pi,
                      const float* log_pi_old,
                      const float* log_ref,
                      float* output,
                      float clip_eps,
                      float beta,
                      int B,
                      int G,
                      int S) {
    if (B <= 0 || G <= 0 || S <= 0) {
        return;
    }

    const int adv_blocks = (B + kThreads - 1) / kThreads;
    grpo_advantages_kernel<<<adv_blocks, kThreads>>>(rewards, B, G);

    const size_t total_tokens =
        static_cast<size_t>(B) * static_cast<size_t>(G) * static_cast<size_t>(S);
    size_t blocks_sz = (total_tokens + kThreads - 1) / kThreads;
    if (blocks_sz > static_cast<size_t>(kMaxBlocks)) {
        blocks_sz = static_cast<size_t>(kMaxBlocks);
    }
    const int num_blocks = static_cast<int>(blocks_sz);

    grpo_token_loss_kernel<<<num_blocks, kThreads>>>(
        log_pi, log_pi_old, log_ref,
        1.0f - clip_eps, 1.0f + clip_eps, beta, total_tokens, S);

    const double neg_inv_total = -1.0 / static_cast<double>(total_tokens);
    grpo_reduce_final_kernel<<<1, kThreads>>>(output, num_blocks, neg_inv_total);
}
