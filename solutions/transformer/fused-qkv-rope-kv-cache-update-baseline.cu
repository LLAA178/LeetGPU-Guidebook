#include <cuda_runtime.h>

#include <cstddef>

namespace {

constexpr int kThreads = 256;

__global__ __launch_bounds__(kThreads) void qkv_gemm_baseline_kernel(
    const float* __restrict__ x,
    const float* __restrict__ W_qkv,
    float* __restrict__ qkv,
    int B,
    int d_model,
    int N_total) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * kThreads + threadIdx.x;
    const size_t total = static_cast<size_t>(B) * static_cast<size_t>(N_total);
    if (idx >= total) {
        return;
    }

    const int b = static_cast<int>(idx / static_cast<size_t>(N_total));
    const int col = static_cast<int>(idx % static_cast<size_t>(N_total));
    const float* x_row = x + static_cast<size_t>(b) * static_cast<size_t>(d_model);

    float acc = 0.0f;
    for (int k = 0; k < d_model; ++k) {
        acc = fmaf(x_row[k],
                   W_qkv[static_cast<size_t>(k) * static_cast<size_t>(N_total) + col],
                   acc);
    }
    qkv[idx] = acc;
}

__global__ __launch_bounds__(kThreads) void rope_and_kv_cache_baseline_kernel(
    const float* __restrict__ qkv,
    const float* __restrict__ cos_sin_cache,
    const int* __restrict__ positions,
    float* __restrict__ K_cache,
    float* __restrict__ V_cache,
    float* __restrict__ Q_out,
    int B,
    int H_q,
    int H_kv,
    int D,
    int S_max) {
    const int half_D = D >> 1;
    const int H_total = H_q + 2 * H_kv;
    const int N_total = H_total * D;

    const size_t idx = static_cast<size_t>(blockIdx.x) * kThreads + threadIdx.x;
    const size_t total_pairs =
        static_cast<size_t>(B) * static_cast<size_t>(H_q + 2 * H_kv) * static_cast<size_t>(half_D);
    if (idx >= total_pairs) {
        return;
    }

    const int j = static_cast<int>(idx % static_cast<size_t>(half_D));
    const size_t rem = idx / static_cast<size_t>(half_D);
    const int head_id = static_cast<int>(rem % static_cast<size_t>(H_total));
    const int b = static_cast<int>(rem / static_cast<size_t>(H_total));

    const int pos = positions[b];
    const float* qkv_head =
        qkv + static_cast<size_t>(b) * static_cast<size_t>(N_total) +
        static_cast<size_t>(head_id) * static_cast<size_t>(D);

    const float t1 = qkv_head[j];
    const float t2 = qkv_head[j + half_D];

    if (head_id < H_q) {
        const float c = cos_sin_cache[static_cast<size_t>(pos) * D + j];
        const float s = cos_sin_cache[static_cast<size_t>(pos) * D + half_D + j];
        float* q_dst = Q_out + (static_cast<size_t>(b) * H_q + head_id) * D;
        q_dst[j] = t1 * c - t2 * s;
        q_dst[j + half_D] = t2 * c + t1 * s;
    } else if (head_id < H_q + H_kv) {
        const int h_kv = head_id - H_q;
        const float c = cos_sin_cache[static_cast<size_t>(pos) * D + j];
        const float s = cos_sin_cache[static_cast<size_t>(pos) * D + half_D + j];
        float* k_dst =
            K_cache + ((static_cast<size_t>(b) * H_kv + h_kv) * S_max + pos) * D;
        k_dst[j] = t1 * c - t2 * s;
        k_dst[j + half_D] = t2 * c + t1 * s;
    } else {
        const int h_v = head_id - (H_q + H_kv);
        float* v_dst =
            V_cache + ((static_cast<size_t>(b) * H_kv + h_v) * S_max + pos) * D;
        v_dst[j] = t1;
        v_dst[j + half_D] = t2;
    }
}

}  // namespace

extern "C" void solve(const float* x, const float* W_qkv, const float* cos_sin_cache,
                      const int* positions, float* K_cache, float* V_cache, float* Q_out, int B,
                      int d_model, int H_q, int H_kv, int D, int S_max) {
    if (B <= 0 || d_model <= 0 || D <= 0) {
        return;
    }

    const int N_total = (H_q + 2 * H_kv) * D;
    const size_t qkv_elems = static_cast<size_t>(B) * static_cast<size_t>(N_total);

    float* d_qkv = nullptr;
    cudaMallocAsync(&d_qkv, qkv_elems * sizeof(float), 0);

    const unsigned int gemm_blocks =
        static_cast<unsigned int>((qkv_elems + kThreads - 1) / kThreads);
    qkv_gemm_baseline_kernel<<<gemm_blocks, kThreads>>>(
        x, W_qkv, d_qkv, B, d_model, N_total);

    const size_t total_pairs =
        static_cast<size_t>(B) * static_cast<size_t>(H_q + 2 * H_kv) * static_cast<size_t>(D >> 1);
    const unsigned int rope_blocks =
        static_cast<unsigned int>((total_pairs + kThreads - 1) / kThreads);
    rope_and_kv_cache_baseline_kernel<<<rope_blocks, kThreads>>>(
        d_qkv, cos_sin_cache, positions, K_cache, V_cache, Q_out, B, H_q, H_kv, D, S_max);

    cudaFreeAsync(d_qkv, 0);
}
