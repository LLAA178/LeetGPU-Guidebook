#include <cuda_runtime.h>
#include <cmath>

namespace {

constexpr int kThreads = 256;

__device__ __forceinline__ bool is_better(float va, int ia, float vb, int ib) {
    return (va > vb) || (va == vb && ia < ib);
}

__global__ void beam_search_baseline_kernel(const float* __restrict__ beam_scores,
                                            const float* __restrict__ token_logprobs,
                                            float* __restrict__ new_beam_scores,
                                            int* __restrict__ parent_beam_indices,
                                            int* __restrict__ next_tokens,
                                            int K,
                                            int V) {
    __shared__ float s_val[kThreads];
    __shared__ int s_idx[kThreads];

    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int kv = K * V;

    const float* b_scores = beam_scores + static_cast<size_t>(b) * static_cast<size_t>(K);
    const float* b_logprobs = token_logprobs + static_cast<size_t>(b) * static_cast<size_t>(kv);
    float* out_scores = new_beam_scores + static_cast<size_t>(b) * static_cast<size_t>(K);
    int* out_parents = parent_beam_indices + static_cast<size_t>(b) * static_cast<size_t>(K);
    int* out_tokens = next_tokens + static_cast<size_t>(b) * static_cast<size_t>(K);

    for (int sel = 0; sel < K; ++sel) {
        float best_v = -INFINITY;
        int best_i = kv;

        for (int idx = tid; idx < kv; idx += kThreads) {
            const int k = idx / V;
            const int v = idx - k * V;
            bool picked = false;
            for (int p = 0; p < sel; ++p) {
                if (out_parents[p] == k && out_tokens[p] == v) {
                    picked = true;
                    break;
                }
            }
            if (!picked) {
                const float score = b_scores[k] + b_logprobs[idx];
                if (best_i == kv || is_better(score, idx, best_v, best_i)) {
                    best_v = score;
                    best_i = idx;
                }
            }
        }

        s_val[tid] = best_v;
        s_idx[tid] = best_i;
        __syncthreads();

        for (int offset = kThreads / 2; offset > 0; offset >>= 1) {
            if (tid < offset) {
                const float ov = s_val[tid + offset];
                const int oi = s_idx[tid + offset];
                if (oi < kv && (s_idx[tid] == kv || is_better(ov, oi, s_val[tid], s_idx[tid]))) {
                    s_val[tid] = ov;
                    s_idx[tid] = oi;
                }
            }
            __syncthreads();
        }

        if (tid == 0) {
            const int win = s_idx[0];
            out_scores[sel] = s_val[0];
            out_parents[sel] = win / V;
            out_tokens[sel] = win % V;
        }
        __syncthreads();
    }
}

}  // namespace

// beam_scores, token_logprobs, new_beam_scores, parent_beam_indices, next_tokens are device pointers
extern "C" void solve(const float* beam_scores,
                      const float* token_logprobs,
                      float* new_beam_scores,
                      int* parent_beam_indices,
                      int* next_tokens,
                      int B,
                      int K,
                      int V) {
    if (B <= 0 || K <= 0 || V <= 0) {
        return;
    }

    beam_search_baseline_kernel<<<B, kThreads>>>(
        beam_scores, token_logprobs, new_beam_scores, parent_beam_indices, next_tokens, K, V);
}
