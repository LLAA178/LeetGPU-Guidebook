#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

namespace {

constexpr int kMaxN = 20000;
constexpr int kMaxPow2 = 32768;

__device__ uint64_t g_base_keys[kMaxPow2];
__device__ int g_base_suppressed[kMaxN];

// Convert float score into a 32-bit key whose ascending unsigned order matches
// descending float order, canonicalizing -0.0f to +0.0f so ties break by index.
__device__ __forceinline__ uint32_t float_to_desc_key(float s) {
    if (s == 0.0f) {
        s = 0.0f;
    }
    const uint32_t u = __float_as_uint(s);
    const uint32_t asc = (u & 0x80000000u) ? (~u) : (u ^ 0x80000000u);
    return ~asc;
}

// Exact IEEE-754 non-FMA IoU matching PyTorch `reference_impl` bit-for-bit.
__device__ __forceinline__ bool boxes_suppress_exact(
    float ax1, float ay1, float ax2, float ay2,
    float bx1, float by1, float bx2, float by2,
    float iou_threshold) {
    const float xx1 = fmaxf(ax1, bx1);
    const float yy1 = fmaxf(ay1, by1);
    const float xx2 = fminf(ax2, bx2);
    const float yy2 = fminf(ay2, by2);
    const float w = fmaxf(0.0f, __fsub_rn(xx2, xx1));
    const float h = fmaxf(0.0f, __fsub_rn(yy2, yy1));
    const float inter = __fmul_rn(w, h);
    if (inter <= 0.0f) {
        return false;
    }
    const float area_a = __fmul_rn(__fsub_rn(ax2, ax1), __fsub_rn(ay2, ay1));
    const float area_b = __fmul_rn(__fsub_rn(bx2, bx1), __fsub_rn(by2, by1));
    const float uni = __fsub_rn(__fadd_rn(area_a, area_b), inter);
    return __fdiv_rn(inter, uni) > iou_threshold;
}

__global__ __launch_bounds__(256) void baseline_init_keys_kernel(
    const float* __restrict__ scores,
    int N,
    int P) {
    const int i = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (i < N) {
        const uint64_t hi = static_cast<uint64_t>(float_to_desc_key(scores[i]));
        g_base_keys[i] = (hi << 32) | static_cast<uint64_t>(static_cast<uint32_t>(i));
        g_base_suppressed[i] = 0;
    } else if (i < P) {
        g_base_keys[i] = 0xffffffffffffffffULL;
    }
}

__global__ __launch_bounds__(256) void baseline_bitonic_step_kernel(int num_pairs, int k, int j) {
    const int pair_id = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (pair_id >= num_pairs) {
        return;
    }
    const int low = pair_id & (j - 1);
    const int i0 = ((pair_id - low) << 1) | low;
    const int i1 = i0 | j;

    const uint64_t a = g_base_keys[i0];
    const uint64_t b = g_base_keys[i1];
    const bool asc = ((i0 & k) == 0);
    if ((asc && a > b) || (!asc && a < b)) {
        g_base_keys[i0] = b;
        g_base_keys[i1] = a;
    }
}

// Sequential greedy outer loop over `0 .. N - 1`, parallel inner suppression sweep on 1 block.
__global__ __launch_bounds__(256) void baseline_greedy_nms_kernel(
    const float* __restrict__ boxes,
    int* __restrict__ keep,
    int N,
    float iou_threshold) {
    const int tid = static_cast<int>(threadIdx.x);

    for (int r = 0; r < N; ++r) {
        const int is_sup = g_base_suppressed[r];
        if (is_sup == 0) {
            const int orig_r = static_cast<int>(g_base_keys[r] & 0xffffffffULL);
            if (tid == 0) {
                keep[orig_r] = 1;
            }
            const float ax1 = boxes[orig_r * 4 + 0];
            const float ay1 = boxes[orig_r * 4 + 1];
            const float ax2 = boxes[orig_r * 4 + 2];
            const float ay2 = boxes[orig_r * 4 + 3];

            for (int c = r + 1 + tid; c < N; c += 256) {
                if (g_base_suppressed[c] == 0) {
                    const int orig_c = static_cast<int>(g_base_keys[c] & 0xffffffffULL);
                    if (boxes_suppress_exact(
                            ax1, ay1, ax2, ay2,
                            boxes[orig_c * 4 + 0], boxes[orig_c * 4 + 1],
                            boxes[orig_c * 4 + 2], boxes[orig_c * 4 + 3],
                            iou_threshold)) {
                        g_base_suppressed[c] = 1;
                    }
                }
            }
        } else if (tid == 0) {
            const int orig_r = static_cast<int>(g_base_keys[r] & 0xffffffffULL);
            keep[orig_r] = 0;
        }
        __syncthreads();
    }
}

}  // namespace

extern "C" void solve(const float* boxes, const float* scores, int* keep,
                      int N, float iou_threshold) {
    if (N <= 0) {
        return;
    }

    int P = 1;
    while (P < N) {
        P <<= 1;
    }

    const unsigned int init_blocks = static_cast<unsigned int>((P + 255) / 256);
    baseline_init_keys_kernel<<<init_blocks, 256>>>(scores, N, P);

    const int num_pairs = P >> 1;
    if (num_pairs > 0) {
        const unsigned int sort_blocks = static_cast<unsigned int>((num_pairs + 255) / 256);
        for (int k = 2; k <= P; k <<= 1) {
            for (int j = (k >> 1); j >= 1; j >>= 1) {
                baseline_bitonic_step_kernel<<<sort_blocks, 256>>>(num_pairs, k, j);
            }
        }
    }

    baseline_greedy_nms_kernel<<<1, 256>>>(boxes, keep, N, iou_threshold);
}
