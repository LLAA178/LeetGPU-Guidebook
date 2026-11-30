#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace {

constexpr int kWarpSize = 32;
constexpr int kThreads = 256;
constexpr int kMaxBins = 257;
constexpr int kMaxK = 1024;

__device__ int g_base_hist[kMaxBins];
__device__ int g_base_cut_dist;
__device__ int g_base_strict_cnt;
__device__ int g_base_strict_pos;
__device__ int g_base_tie_cnt;
__device__ int g_base_strict_keys[kMaxK];
__device__ int g_base_tie_idxs[1048576];  // up to 1M ties before direct ordered scan

__global__ __launch_bounds__(288) void hamming_base_clear_kernel() {
    const int tid = threadIdx.x;
    if (tid < kMaxBins) {
        g_base_hist[tid] = 0;
    }
    if (tid == 0) {
        g_base_strict_pos = 0;
        g_base_tie_cnt = 0;
    }
}

__global__ __launch_bounds__(kThreads) void hamming_base_hist_kernel(
    const int* __restrict__ codes,
    const int* __restrict__ query,
    int N) {
    __shared__ uint32_t s_q[8];
    __shared__ int s_hist[kMaxBins];

    const int tid = threadIdx.x;
    if (tid < 8) {
        s_q[tid] = static_cast<uint32_t>(query[tid]);
    }
    for (int b = tid; b < kMaxBins; b += kThreads) {
        s_hist[b] = 0;
    }
    __syncthreads();

    for (int i = blockIdx.x * kThreads + tid; i < N; i += gridDim.x * kThreads) {
        const size_t off = static_cast<size_t>(i) << 3;
        int dist = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            dist += __popc(static_cast<uint32_t>(codes[off + static_cast<size_t>(w)]) ^ s_q[w]);
        }
        atomicAdd(&s_hist[dist], 1);
    }
    __syncthreads();

    for (int b = tid; b < kMaxBins; b += kThreads) {
        if (s_hist[b] > 0) {
            atomicAdd(&g_base_hist[b], s_hist[b]);
        }
    }
}

__global__ __launch_bounds__(kThreads) void hamming_base_find_cutoff_kernel(int k) {
    if (threadIdx.x == 0) {
        int acc = 0;
        int cut = 256;
        for (int d = 0; d < kMaxBins; ++d) {
            const int c = g_base_hist[d];
            if (acc + c >= k) {
                cut = d;
                break;
            }
            acc += c;
        }
        g_base_cut_dist = cut;
        g_base_strict_cnt = acc;
    }
}

__global__ __launch_bounds__(kThreads) void hamming_base_collect_kernel(
    const int* __restrict__ codes,
    const int* __restrict__ query,
    int N) {
    __shared__ uint32_t s_q[8];
    if (threadIdx.x < 8) {
        s_q[threadIdx.x] = static_cast<uint32_t>(query[threadIdx.x]);
    }
    __syncthreads();

    const int cut = g_base_cut_dist;
    for (int i = blockIdx.x * kThreads + threadIdx.x; i < N; i += gridDim.x * kThreads) {
        const size_t off = static_cast<size_t>(i) << 3;
        int dist = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            dist += __popc(static_cast<uint32_t>(codes[off + static_cast<size_t>(w)]) ^ s_q[w]);
        }
        if (dist < cut) {
            const int pos = atomicAdd(&g_base_strict_pos, 1);
            // Pack (dist << 24) | i since N <= 10,000,000 < 2^24!
            g_base_strict_keys[pos] = (dist << 24) | i;
        } else if (dist == cut) {
            const int pos = atomicAdd(&g_base_tie_cnt, 1);
            if (pos < 1048576) {
                g_base_tie_idxs[pos] = i;
            }
        }
    }
}

__global__ __launch_bounds__(512) void hamming_base_finalize_kernel(
    const int* __restrict__ codes,
    const int* __restrict__ query,
    int* __restrict__ output,
    int N,
    int k) {
    __shared__ uint32_t s_strict[kMaxK];
    const int tid = threadIdx.x;
    const int strict_cnt = g_base_strict_cnt;

    int padded_s = 1;
    while (padded_s < strict_cnt) padded_s <<= 1;

    for (int i = tid; i < padded_s; i += 512) {
        s_strict[i] = (i < strict_cnt) ? static_cast<uint32_t>(g_base_strict_keys[i]) : 0xffffffffu;
    }
    __syncthreads();

    for (int len = 2; len <= padded_s; len <<= 1) {
        for (int j = len >> 1; j > 0; j >>= 1) {
            for (int i = tid; i < padded_s; i += 512) {
                const int ixj = i ^ j;
                if (ixj > i) {
                    const uint32_t a = s_strict[i];
                    const uint32_t b = s_strict[ixj];
                    const bool asc = ((i & len) == 0);
                    if ((asc && a > b) || (!asc && a < b)) {
                        s_strict[i] = b;
                        s_strict[ixj] = a;
                    }
                }
            }
            __syncthreads();
        }
    }

    for (int i = tid; i < strict_cnt; i += 512) {
        output[i] = static_cast<int>(s_strict[i] & 0x00ffffffu);
    }

    const int need_ties = k - strict_cnt;
    if (need_ties <= 0) {
        return;
    }

    // Select the `need_ties` smallest indices at distance `g_base_cut_dist`.
    const int total_ties = g_base_tie_cnt;
    __shared__ int s_ties[2048];
    if (total_ties <= 2048) {
        int padded_t = 1;
        while (padded_t < total_ties) padded_t <<= 1;
        for (int i = tid; i < padded_t; i += 512) {
            s_ties[i] = (i < total_ties) ? g_base_tie_idxs[i] : 0x7fffffff;
        }
        __syncthreads();
        for (int len = 2; len <= padded_t; len <<= 1) {
            for (int j = len >> 1; j > 0; j >>= 1) {
                for (int i = tid; i < padded_t; i += 512) {
                    const int ixj = i ^ j;
                    if (ixj > i) {
                        const int a = s_ties[i];
                        const int b = s_ties[ixj];
                        const bool asc = ((i & len) == 0);
                        if ((asc && a > b) || (!asc && a < b)) {
                            s_ties[i] = b;
                            s_ties[ixj] = a;
                        }
                    }
                }
                __syncthreads();
            }
        }
        for (int i = tid; i < need_ties; i += 512) {
            output[strict_cnt + i] = s_ties[i];
        }
    } else if (tid == 0) {
        // Ordered left-to-right scan guarantees smallest `need_ties` indices!
        uint32_t q[8];
        for (int w = 0; w < 8; ++w) q[w] = static_cast<uint32_t>(query[w]);
        const int cut = g_base_cut_dist;
        int written = 0;
        for (int i = 0; i < N && written < need_ties; ++i) {
            const size_t off = static_cast<size_t>(i) << 3;
            int dist = 0;
            for (int w = 0; w < 8; ++w) {
                dist += __popc(static_cast<uint32_t>(codes[off + static_cast<size_t>(w)]) ^ q[w]);
            }
            if (dist == cut) {
                output[strict_cnt + written] = i;
                ++written;
            }
        }
    }
}

}  // namespace

extern "C" void solve(const int* codes, const int* query, int* output, int N, int k) {
    if (N <= 0 || k <= 0) {
        return;
    }
    int blocks = (N + kThreads - 1) / kThreads;
    if (blocks > 320) blocks = 320;

    hamming_base_clear_kernel<<<1, 288>>>();
    hamming_base_hist_kernel<<<blocks, kThreads>>>(codes, query, N);
    hamming_base_find_cutoff_kernel<<<1, 32>>>(k);
    hamming_base_collect_kernel<<<blocks, kThreads>>>(codes, query, N);
    hamming_base_finalize_kernel<<<1, 512>>>(codes, query, output, N, k);
}
