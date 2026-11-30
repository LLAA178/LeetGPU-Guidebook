#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>

namespace {

constexpr int kMaxN = 8192;
constexpr int kRowsPerBlock = 8;
constexpr int kWarpsPerBlock = 8;
constexpr int kThreads = kWarpsPerBlock * 32;  // 256

__device__ float g_base_row_loss[kMaxN];

// ============================================================================
// Baseline Kernel 1:
// Stream across vocabulary `v = 0 .. V - 1` without materializing `[N, V]` logits.
// Each block of 256 threads (8 warps) processes `kRowsPerBlock = 8` rows of `X`
// simultaneously so `W[v, :]` is coalesced across the 32 lanes of each warp.
// ============================================================================
__global__ __launch_bounds__(kThreads) void lce_baseline_rows_kernel(
    const float* __restrict__ X,
    const float* __restrict__ W,
    const int* __restrict__ targets,
    float* __restrict__ fallback_loss,
    int N,
    int D,
    int V) {
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int row_base = blockIdx.x * kRowsPerBlock;

    int tgt[kRowsPerBlock];
    #pragma unroll
    for (int r = 0; r < kRowsPerBlock; ++r) {
        const int row = row_base + r;
        tgt[r] = (row < N) ? targets[row] : -1;
    }

    float m_local[kRowsPerBlock];
    float d_local[kRowsPerBlock];
    float tgt_logit_local[kRowsPerBlock];
    #pragma unroll
    for (int r = 0; r < kRowsPerBlock; ++r) {
        m_local[r] = -INFINITY;
        d_local[r] = 0.0f;
        tgt_logit_local[r] = 0.0f;
    }

    for (int v = warp_id; v < V; v += kWarpsPerBlock) {
        const float* __restrict__ w_row = W + static_cast<size_t>(v) * static_cast<size_t>(D);
        float dot[kRowsPerBlock];
        #pragma unroll
        for (int r = 0; r < kRowsPerBlock; ++r) {
            dot[r] = 0.0f;
        }

        for (int d = lane; d < D; d += 32) {
            const float w_val = w_row[d];
            #pragma unroll
            for (int r = 0; r < kRowsPerBlock; ++r) {
                const int row = row_base + r;
                if (row < N) {
                    dot[r] = fmaf(X[static_cast<size_t>(row) * static_cast<size_t>(D) +
                                    static_cast<size_t>(d)],
                                  w_val,
                                  dot[r]);
                }
            }
        }

        // Warp-wide sum reduction for each of the 8 logits (100% uniform shuffles)
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            #pragma unroll
            for (int r = 0; r < kRowsPerBlock; ++r) {
                dot[r] += __shfl_down_sync(0xffffffffu, dot[r], offset);
            }
        }

        if (lane == 0) {
            #pragma unroll
            for (int r = 0; r < kRowsPerBlock; ++r) {
                const float z = dot[r];
                if (z > m_local[r]) {
                    d_local[r] = d_local[r] * expf(m_local[r] - z) + 1.0f;
                    m_local[r] = z;
                } else {
                    d_local[r] += expf(z - m_local[r]);
                }
                if (v == tgt[r]) {
                    tgt_logit_local[r] = z;
                }
            }
        }
    }

    __shared__ float s_m[kRowsPerBlock][kWarpsPerBlock];
    __shared__ float s_d[kRowsPerBlock][kWarpsPerBlock];
    __shared__ float s_tgt[kRowsPerBlock];

    if (tid < kRowsPerBlock) {
        s_tgt[tid] = 0.0f;
    }
    __syncthreads();

    if (lane == 0) {
        #pragma unroll
        for (int r = 0; r < kRowsPerBlock; ++r) {
            s_m[r][warp_id] = m_local[r];
            s_d[r][warp_id] = d_local[r];
            if (tgt[r] >= 0 && (tgt[r] % kWarpsPerBlock) == warp_id) {
                s_tgt[r] = tgt_logit_local[r];
            }
        }
    }
    __syncthreads();

    if (tid < kRowsPerBlock) {
        const int row = row_base + tid;
        if (row < N) {
            float m_row = -INFINITY;
            float d_row = 0.0f;
            for (int w = 0; w < kWarpsPerBlock; ++w) {
                const float mw = s_m[tid][w];
                const float dw = s_d[tid][w];
                if (dw > 0.0f) {
                    if (mw > m_row) {
                        d_row = d_row * expf(m_row - mw) + dw;
                        m_row = mw;
                    } else {
                        d_row += dw * expf(mw - m_row);
                    }
                }
            }
            const float row_loss = (m_row + logf(d_row)) - s_tgt[tid];
            if (N <= kMaxN) {
                g_base_row_loss[row] = row_loss;
            } else {
                atomicAdd(fallback_loss, row_loss / static_cast<float>(N));
            }
        }
    }
}

__global__ __launch_bounds__(256) void lce_baseline_mean_kernel(float* __restrict__ loss, int N) {
    __shared__ double s_sum[256];
    const int tid = threadIdx.x;
    double acc = 0.0;
    for (int i = tid; i < N; i += 256) {
        acc += static_cast<double>(g_base_row_loss[i]);
    }
    s_sum[tid] = acc;
    __syncthreads();

    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_sum[tid] += s_sum[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0) {
        loss[0] = static_cast<float>(s_sum[0] / static_cast<double>(N));
    }
}

__global__ void zero_scalar_kernel(float* out) {
    out[0] = 0.0f;
}

}  // namespace

extern "C" void solve(const float* X, const float* W, const int* targets, float* loss,
                      int N, int D, int V) {
    if (N <= 0 || D <= 0 || V <= 0) {
        return;
    }

    if (N > kMaxN) {
        zero_scalar_kernel<<<1, 1>>>(loss);
    }

    const int blocks = (N + kRowsPerBlock - 1) / kRowsPerBlock;
    lce_baseline_rows_kernel<<<blocks, kThreads>>>(X, W, targets, loss, N, D, V);

    if (N <= kMaxN) {
        lce_baseline_mean_kernel<<<1, 256>>>(loss, N);
    }
}
