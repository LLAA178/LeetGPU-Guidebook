#include <cuda_runtime.h>
#include <math.h>

namespace {

constexpr int kWarpSize = 32;
constexpr int kWarpsPerBlock = 4;
constexpr int kThreads = kWarpSize * kWarpsPerBlock;
constexpr int kMaxD = 128;
constexpr int kElemsPerLane = kMaxD / kWarpSize;

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

__global__ void compute_ld_baseline_kernel(const float* __restrict__ Q,
                                           const float* __restrict__ K,
                                           const float* __restrict__ V,
                                           const float* __restrict__ dO,
                                           float* __restrict__ L,
                                           float* __restrict__ D,
                                           int M,
                                           int N,
                                           int d,
                                           float scale) {
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / kWarpSize;
    const int lane = threadIdx.x & (kWarpSize - 1);
    if (warp_id >= M) return;

    const float* q_row = Q + static_cast<size_t>(warp_id) * d;
    const float* do_row = dO + static_cast<size_t>(warp_id) * d;

    float q_reg[kElemsPerLane];
    float do_reg[kElemsPerLane];
#pragma unroll
    for (int i = 0; i < kElemsPerLane; ++i) {
        const int col = lane + i * kWarpSize;
        q_reg[i] = (col < d) ? q_row[col] : 0.0f;
        do_reg[i] = (col < d) ? do_row[col] : 0.0f;
    }

    float m = -INFINITY;
    float l = 0.0f;
    float num = 0.0f;

    for (int j = 0; j < N; ++j) {
        const float* k_row = K + static_cast<size_t>(j) * d;
        const float* v_row = V + static_cast<size_t>(j) * d;

        float qk = 0.0f;
        float dov = 0.0f;
#pragma unroll
        for (int i = 0; i < kElemsPerLane; ++i) {
            const int col = lane + i * kWarpSize;
            if (col < d) {
                qk = fmaf(q_reg[i], k_row[col], qk);
                dov = fmaf(do_reg[i], v_row[col], dov);
            }
        }
        float score = __shfl_sync(0xffffffff, warp_reduce_sum(qk), 0) * scale;
        float dp = __shfl_sync(0xffffffff, warp_reduce_sum(dov), 0);

        float m_new = fmaxf(m, score);
        float alpha = expf(m - m_new);
        float p = expf(score - m_new);
        l = l * alpha + p;
        num = num * alpha + p * dp;
        m = m_new;
    }

    if (lane == 0) {
        L[warp_id] = m + logf(l);
        D[warp_id] = num / l;
    }
}

__global__ void compute_dq_baseline_kernel(const float* __restrict__ Q,
                                           const float* __restrict__ K,
                                           const float* __restrict__ V,
                                           const float* __restrict__ dO,
                                           const float* __restrict__ L,
                                           const float* __restrict__ D,
                                           float* __restrict__ dQ,
                                           int M,
                                           int N,
                                           int d,
                                           float scale) {
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / kWarpSize;
    const int lane = threadIdx.x & (kWarpSize - 1);
    if (warp_id >= M) return;

    const float* q_row = Q + static_cast<size_t>(warp_id) * d;
    const float* do_row = dO + static_cast<size_t>(warp_id) * d;
    const float l_i = L[warp_id];
    const float d_i = D[warp_id];

    float q_reg[kElemsPerLane];
    float do_reg[kElemsPerLane];
    float dq_reg[kElemsPerLane];
#pragma unroll
    for (int i = 0; i < kElemsPerLane; ++i) {
        const int col = lane + i * kWarpSize;
        q_reg[i] = (col < d) ? q_row[col] : 0.0f;
        do_reg[i] = (col < d) ? do_row[col] : 0.0f;
        dq_reg[i] = 0.0f;
    }

    for (int j = 0; j < N; ++j) {
        const float* k_row = K + static_cast<size_t>(j) * d;
        const float* v_row = V + static_cast<size_t>(j) * d;

        float qk = 0.0f;
        float dov = 0.0f;
#pragma unroll
        for (int i = 0; i < kElemsPerLane; ++i) {
            const int col = lane + i * kWarpSize;
            if (col < d) {
                qk = fmaf(q_reg[i], k_row[col], qk);
                dov = fmaf(do_reg[i], v_row[col], dov);
            }
        }
        float score = __shfl_sync(0xffffffff, warp_reduce_sum(qk), 0) * scale;
        float dp = __shfl_sync(0xffffffff, warp_reduce_sum(dov), 0);
        float p = expf(score - l_i);
        float ds = p * (dp - d_i) * scale;

#pragma unroll
        for (int i = 0; i < kElemsPerLane; ++i) {
            const int col = lane + i * kWarpSize;
            if (col < d) {
                dq_reg[i] = fmaf(ds, k_row[col], dq_reg[i]);
            }
        }
    }

    float* dq_row = dQ + static_cast<size_t>(warp_id) * d;
#pragma unroll
    for (int i = 0; i < kElemsPerLane; ++i) {
        const int col = lane + i * kWarpSize;
        if (col < d) {
            dq_row[col] = dq_reg[i];
        }
    }
}

__global__ void compute_dkdv_baseline_kernel(const float* __restrict__ Q,
                                             const float* __restrict__ K,
                                             const float* __restrict__ V,
                                             const float* __restrict__ dO,
                                             const float* __restrict__ L,
                                             const float* __restrict__ D,
                                             float* __restrict__ dK,
                                             float* __restrict__ dV,
                                             int M,
                                             int N,
                                             int d,
                                             float scale) {
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / kWarpSize;
    const int lane = threadIdx.x & (kWarpSize - 1);
    if (warp_id >= N) return;

    const float* k_row = K + static_cast<size_t>(warp_id) * d;
    const float* v_row = V + static_cast<size_t>(warp_id) * d;

    float k_reg[kElemsPerLane];
    float v_reg[kElemsPerLane];
    float dk_reg[kElemsPerLane];
    float dv_reg[kElemsPerLane];
#pragma unroll
    for (int i = 0; i < kElemsPerLane; ++i) {
        const int col = lane + i * kWarpSize;
        k_reg[i] = (col < d) ? k_row[col] : 0.0f;
        v_reg[i] = (col < d) ? v_row[col] : 0.0f;
        dk_reg[i] = 0.0f;
        dv_reg[i] = 0.0f;
    }

    for (int i = 0; i < M; ++i) {
        const float* q_row = Q + static_cast<size_t>(i) * d;
        const float* do_row = dO + static_cast<size_t>(i) * d;

        float qk = 0.0f;
        float dov = 0.0f;
#pragma unroll
        for (int e = 0; e < kElemsPerLane; ++e) {
            const int col = lane + e * kWarpSize;
            if (col < d) {
                qk = fmaf(q_row[col], k_reg[e], qk);
                dov = fmaf(do_row[col], v_reg[e], dov);
            }
        }
        float score = __shfl_sync(0xffffffff, warp_reduce_sum(qk), 0) * scale;
        float dp = __shfl_sync(0xffffffff, warp_reduce_sum(dov), 0);
        float p = expf(score - L[i]);
        float ds = p * (dp - D[i]) * scale;

#pragma unroll
        for (int e = 0; e < kElemsPerLane; ++e) {
            const int col = lane + e * kWarpSize;
            if (col < d) {
                dv_reg[e] = fmaf(p, do_row[col], dv_reg[e]);
                dk_reg[e] = fmaf(ds, q_row[col], dk_reg[e]);
            }
        }
    }

    float* dk_row = dK + static_cast<size_t>(warp_id) * d;
    float* dv_row = dV + static_cast<size_t>(warp_id) * d;
#pragma unroll
    for (int i = 0; i < kElemsPerLane; ++i) {
        const int col = lane + i * kWarpSize;
        if (col < d) {
            dk_row[col] = dk_reg[i];
            dv_row[col] = dv_reg[i];
        }
    }
}

}  // namespace

// Q, K, V, dO, dQ, dK, dV are device pointers
extern "C" void solve(const float* Q, const float* K, const float* V, const float* dO, float* dQ,
                      float* dK, float* dV, int M, int N, int d) {
    if (M <= 0 || N <= 0 || d <= 0) return;

    float* L = nullptr;
    float* D = nullptr;
    cudaMalloc(&L, static_cast<size_t>(M) * sizeof(float));
    cudaMalloc(&D, static_cast<size_t>(M) * sizeof(float));

    const float scale = rsqrtf(static_cast<float>(d));
    const int m_blocks = (M + kWarpsPerBlock - 1) / kWarpsPerBlock;
    const int n_blocks = (N + kWarpsPerBlock - 1) / kWarpsPerBlock;

    compute_ld_baseline_kernel<<<m_blocks, kThreads>>>(Q, K, V, dO, L, D, M, N, d, scale);
    compute_dq_baseline_kernel<<<m_blocks, kThreads>>>(Q, K, V, dO, L, D, dQ, M, N, d, scale);
    compute_dkdv_baseline_kernel<<<n_blocks, kThreads>>>(Q, K, V, dO, L, D, dK, dV, M, N, d, scale);

    cudaFree(L);
    cudaFree(D);
}
