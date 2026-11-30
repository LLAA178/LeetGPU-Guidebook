#include <cuda_runtime.h>
#include <cstddef>

namespace {

constexpr int kBaselineThreads = 256;

__global__ void scatter_prompt_seen_kernel(
    const int* __restrict__ prompt_tokens,
    int* __restrict__ prompt_counts,
    int B,
    int V,
    int P) {
    const int b = blockIdx.y;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B || idx >= P) {
        return;
    }

    const int tok = prompt_tokens[static_cast<size_t>(b) * P + idx];
    if (tok >= 0 && tok < V) {
        atomicAdd(&prompt_counts[static_cast<size_t>(b) * V + tok], 1);
    }
}

__global__ void scatter_output_counts_kernel(
    const int* __restrict__ output_tokens,
    int* __restrict__ output_counts,
    int B,
    int V,
    int G) {
    const int b = blockIdx.y;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B || idx >= G) {
        return;
    }

    const int tok = output_tokens[static_cast<size_t>(b) * G + idx];
    if (tok >= 0 && tok < V) {
        atomicAdd(&output_counts[static_cast<size_t>(b) * V + tok], 1);
    }
}

__global__ void apply_logit_penalties_baseline_kernel(
    const float* __restrict__ logits,
    const int* __restrict__ prompt_counts,
    const int* __restrict__ output_counts,
    const float* __restrict__ presence_penalty,
    const float* __restrict__ frequency_penalty,
    const float* __restrict__ repetition_penalty,
    float* __restrict__ output,
    int B,
    int V) {
    const int b = blockIdx.y;
    const int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B || v >= V) {
        return;
    }

    const size_t idx = static_cast<size_t>(b) * V + v;
    const int p_cnt = prompt_counts[idx];
    const int g_cnt = output_counts[idx];

    float val = logits[idx];
    if (p_cnt + g_cnt > 0) {
        const float rep = repetition_penalty[b];
        val = (val > 0.0f) ? (val / rep) : (val * rep);
    }
    if (g_cnt > 0) {
        val = val - frequency_penalty[b] * static_cast<float>(g_cnt) - presence_penalty[b];
    }
    output[idx] = val;
}

}  // namespace

// logits, prompt_tokens, output_tokens, presence_penalty, frequency_penalty, repetition_penalty,
// output are device pointers
extern "C" void solve(const float* logits, const int* prompt_tokens, const int* output_tokens,
                      const float* presence_penalty, const float* frequency_penalty,
                      const float* repetition_penalty, float* output, int B, int V, int P, int G) {
    if (B <= 0 || V <= 0) {
        return;
    }

    const size_t total = static_cast<size_t>(B) * static_cast<size_t>(V);
    int* d_p_counts = nullptr;
    int* d_g_counts = nullptr;
    cudaMalloc(&d_p_counts, total * sizeof(int));
    cudaMalloc(&d_g_counts, total * sizeof(int));
    cudaMemset(d_p_counts, 0, total * sizeof(int));
    cudaMemset(d_g_counts, 0, total * sizeof(int));

    if (P > 0) {
        const dim3 grid_p(static_cast<unsigned>((P + kBaselineThreads - 1) / kBaselineThreads),
                          static_cast<unsigned>(B));
        scatter_prompt_seen_kernel<<<grid_p, kBaselineThreads>>>(
            prompt_tokens, d_p_counts, B, V, P);
    }
    if (G > 0) {
        const dim3 grid_g(static_cast<unsigned>((G + kBaselineThreads - 1) / kBaselineThreads),
                          static_cast<unsigned>(B));
        scatter_output_counts_kernel<<<grid_g, kBaselineThreads>>>(
            output_tokens, d_g_counts, B, V, G);
    }

    const dim3 grid_v(static_cast<unsigned>((V + kBaselineThreads - 1) / kBaselineThreads),
                      static_cast<unsigned>(B));
    apply_logit_penalties_baseline_kernel<<<grid_v, kBaselineThreads>>>(
        logits, d_p_counts, d_g_counts, presence_penalty, frequency_penalty, repetition_penalty,
        output, B, V);

    cudaFree(d_g_counts);
    cudaFree(d_p_counts);
}
