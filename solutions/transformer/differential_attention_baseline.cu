#include <cuda_runtime.h>
#include <float.h>
#include <math.h>

namespace {

constexpr int kWarpSize = 32;
constexpr int kWarpsPerBlock = 4;
constexpr int kThreads = kWarpSize * kWarpsPerBlock;

__device__ __forceinline__ float warp_reduce_sum(float val) {
    val += __shfl_xor_sync(0xffffffff, val, 16);
    val += __shfl_xor_sync(0xffffffff, val, 8);
    val += __shfl_xor_sync(0xffffffff, val, 4);
    val += __shfl_xor_sync(0xffffffff, val, 2);
    val += __shfl_xor_sync(0xffffffff, val, 1);
    return val;
}

// Baseline: one warp per (query_row, head), online softmax over keys 0..q_row.
// Supports all 1 <= head_dim <= 128 (2 * head_dim <= 256, <= 8 elems/lane).
__global__ void differential_attention_baseline_kernel(const float* __restrict__ Q,
                                                       const float* __restrict__ K,
                                                       const float* __restrict__ V,
                                                       const float* __restrict__ lambdas,
                                                       float* __restrict__ output,
                                                       int seq_len,
                                                       int num_heads,
                                                       int head_dim,
                                                       float scale,
                                                       float out_scale) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int q_row = blockIdx.x * kWarpsPerBlock + warp_id;
    const int head = blockIdx.y;
    if (q_row >= seq_len) return;

    const int d2 = head_dim * 2;
    const size_t row_stride = static_cast<size_t>(num_heads) * d2;
    const float* q_ptr = Q + static_cast<size_t>(q_row) * row_stride + static_cast<size_t>(head) * d2;
    const float lam = lambdas[head];

    const int elems_d = (head_dim + kWarpSize - 1) / kWarpSize;
    const int elems_2d = (d2 + kWarpSize - 1) / kWarpSize;

    float q1[4];
    float q2[4];
    for (int i = 0; i < elems_d; ++i) {
        const int j = lane + i * kWarpSize;
        q1[i] = (j < head_dim) ? q_ptr[j] * scale : 0.0f;
        q2[i] = (j < head_dim) ? q_ptr[head_dim + j] * scale : 0.0f;
    }

    float o1[8];
    float o2[8];
    for (int i = 0; i < elems_2d; ++i) {
        o1[i] = 0.0f;
        o2[i] = 0.0f;
    }

    float m1 = -FLT_MAX, l1 = 0.0f;
    float m2 = -FLT_MAX, l2 = 0.0f;

    for (int t = 0; t <= q_row; ++t) {
        const size_t kv_off = static_cast<size_t>(t) * row_stride + static_cast<size_t>(head) * d2;
        const float* k_ptr = K + kv_off;
        const float* v_ptr = V + kv_off;

        float dot1 = 0.0f;
        float dot2 = 0.0f;
        for (int i = 0; i < elems_d; ++i) {
            const int j = lane + i * kWarpSize;
            if (j < head_dim) {
                dot1 = fmaf(q1[i], k_ptr[j], dot1);
                dot2 = fmaf(q2[i], k_ptr[head_dim + j], dot2);
            }
        }
        const float s1 = warp_reduce_sum(dot1);
        const float s2 = warp_reduce_sum(dot2);

        const float m1_new = fmaxf(m1, s1);
        const float alpha1 = expf(m1 - m1_new);
        const float p1 = expf(s1 - m1_new);
        l1 = l1 * alpha1 + p1;
        m1 = m1_new;

        const float m2_new = fmaxf(m2, s2);
        const float alpha2 = expf(m2 - m2_new);
        const float p2 = expf(s2 - m2_new);
        l2 = l2 * alpha2 + p2;
        m2 = m2_new;

        for (int i = 0; i < elems_2d; ++i) {
            const int j = lane + i * kWarpSize;
            if (j < d2) {
                const float vj = v_ptr[j];
                o1[i] = fmaf(p1, vj, o1[i] * alpha1);
                o2[i] = fmaf(p2, vj, o2[i] * alpha2);
            }
        }
    }

    const float inv_l1 = 1.0f / l1;
    const float inv_l2 = 1.0f / l2;
    float diff[8];
    float sq_sum = 0.0f;
    for (int i = 0; i < elems_2d; ++i) {
        const int j = lane + i * kWarpSize;
        if (j < d2) {
            const float val = o1[i] * inv_l1 - lam * (o2[i] * inv_l2);
            diff[i] = val;
            sq_sum = fmaf(val, val, sq_sum);
        }
    }
    sq_sum = warp_reduce_sum(sq_sum);
    const float norm_scale = out_scale * rsqrtf(sq_sum / static_cast<float>(d2) + 1e-5f);

    float* out_ptr = output + static_cast<size_t>(q_row) * row_stride + static_cast<size_t>(head) * d2;
    for (int i = 0; i < elems_2d; ++i) {
        const int j = lane + i * kWarpSize;
        if (j < d2) {
            out_ptr[j] = diff[i] * norm_scale;
        }
    }
}

}  // namespace

extern "C" void solve(const float* Q, const float* K, const float* V, const float* lambdas,
                      float* output, int seq_len, int num_heads, int head_dim, float lambda_init) {
    if (seq_len <= 0 || num_heads <= 0 || head_dim <= 0) return;
    const float scale = 1.0f / sqrtf(static_cast<float>(head_dim));
    const float out_scale = 1.0f - lambda_init;
    dim3 grid((seq_len + kWarpsPerBlock - 1) / kWarpsPerBlock, num_heads);
    differential_attention_baseline_kernel<<<grid, kThreads>>>(
        Q, K, V, lambdas, output, seq_len, num_heads, head_dim, scale, out_scale);
}
