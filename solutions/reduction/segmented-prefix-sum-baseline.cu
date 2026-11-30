#include <cuda_runtime.h>

namespace {

constexpr int kWarp = 32;
constexpr int kThreads = 256;
constexpr int kWarps = kThreads / kWarp;
constexpr int kGroup = 512;
constexpr unsigned kFull = 0xffffffffu;

__device__ __forceinline__ void warp_segmented_inclusive_scan(float& val, int& flag) {
    const int lane = threadIdx.x & (kWarp - 1);
    #pragma unroll
    for (int step = 1; step < kWarp; step <<= 1) {
        const float prev_val = __shfl_up_sync(kFull, val, step);
        const int prev_flag = __shfl_up_sync(kFull, flag, step);
        if (lane >= step) {
            if (!flag) val += prev_val;
            flag |= prev_flag;
        }
    }
}

__global__ __launch_bounds__(kThreads) void scan_tiles_baseline(
    const float* __restrict__ values,
    const int* __restrict__ flags,
    float* __restrict__ output,
    float* __restrict__ tile_sums,
    int* __restrict__ tile_flags,
    int n) {
    __shared__ float s_warp_sums[kWarps];
    __shared__ int s_warp_flags[kWarps];

    const int lane = threadIdx.x & (kWarp - 1);
    const int warp = threadIdx.x / kWarp;
    const int idx = blockIdx.x * kThreads + threadIdx.x;

    const float v = idx < n ? values[idx] : 0.0f;
    const int f = idx < n ? (flags[idx] != 0) : 0;

    float w_val = v;
    int w_flag = f;
    warp_segmented_inclusive_scan(w_val, w_flag);

    if (lane == kWarp - 1) {
        s_warp_sums[warp] = w_val;
        s_warp_flags[warp] = w_flag;
    }
    __syncthreads();

    if (warp == 0) {
        float b_val = lane < kWarps ? s_warp_sums[lane] : 0.0f;
        int b_flag = lane < kWarps ? s_warp_flags[lane] : 0;
        warp_segmented_inclusive_scan(b_val, b_flag);

        const float prev_val = __shfl_up_sync(kFull, b_val, 1);
        if (lane < kWarps) {
            s_warp_sums[lane] = (lane == 0) ? 0.0f : prev_val;
        }
        if (tile_sums && lane == kWarps - 1) {
            tile_sums[blockIdx.x] = b_val;
            tile_flags[blockIdx.x] = b_flag;
        }
    }
    __syncthreads();

    if (idx < n) {
        const float warp_exc = f ? 0.0f : (w_val - v);
        const float carry = w_flag ? 0.0f : s_warp_sums[warp];
        output[idx] = carry + warp_exc;
    }
}

__global__ __launch_bounds__(kGroup) void scan_hierarchy_inclusive(
    float* __restrict__ sums,
    int* __restrict__ flags,
    float* __restrict__ group_sums,
    int* __restrict__ group_flags,
    int count) {
    constexpr int kGroupWarps = kGroup / kWarp;
    __shared__ float s_wsums[kGroupWarps];
    __shared__ int s_wflags[kGroupWarps];

    const int lane = threadIdx.x & (kWarp - 1);
    const int warp = threadIdx.x / kWarp;
    const int idx = blockIdx.x * kGroup + threadIdx.x;

    float val = idx < count ? sums[idx] : 0.0f;
    int flg = idx < count ? flags[idx] : 0;

    warp_segmented_inclusive_scan(val, flg);
    if (lane == kWarp - 1) {
        s_wsums[warp] = val;
        s_wflags[warp] = flg;
    }
    __syncthreads();

    if (warp == 0) {
        float wv = lane < kGroupWarps ? s_wsums[lane] : 0.0f;
        int wf = lane < kGroupWarps ? s_wflags[lane] : 0;
        warp_segmented_inclusive_scan(wv, wf);
        const float prev_wv = __shfl_up_sync(kFull, wv, 1);
        const int prev_wf = __shfl_up_sync(kFull, wf, 1);
        if (lane < kGroupWarps) {
            s_wsums[lane] = (lane == 0) ? 0.0f : prev_wv;
            s_wflags[lane] = (lane == 0) ? 0 : prev_wf;
        }
        if (group_sums && lane == kGroupWarps - 1) {
            group_sums[blockIdx.x] = wv;
            group_flags[blockIdx.x] = wf;
        }
    }
    __syncthreads();

    if (idx < count) {
        sums[idx] = flg ? val : (s_wsums[warp] + val);
        flags[idx] = s_wflags[warp] | flg;
    }
}

__global__ __launch_bounds__(kGroup) void add_hierarchy_carry(
    float* __restrict__ sums,
    int* __restrict__ flags,
    const float* __restrict__ group_sums,
    const int* __restrict__ group_flags,
    int count) {
    if (blockIdx.x == 0) return;
    const int idx = blockIdx.x * kGroup + threadIdx.x;
    if (idx < count) {
        const int f = flags[idx];
        if (!f) {
            sums[idx] += group_sums[blockIdx.x - 1];
        }
        flags[idx] = f | group_flags[blockIdx.x - 1];
    }
}

__global__ __launch_bounds__(kThreads) void add_tile_carry_baseline(
    const int* __restrict__ flags,
    float* __restrict__ output,
    const float* __restrict__ tile_inc_sums,
    int n) {
    if (blockIdx.x == 0) return;
    __shared__ int s_warp_flags[kWarps];

    const int lane = threadIdx.x & (kWarp - 1);
    const int warp = threadIdx.x / kWarp;
    const int idx = blockIdx.x * kThreads + threadIdx.x;

    int f = idx < n ? (flags[idx] != 0) : 0;
    #pragma unroll
    for (int step = 1; step < kWarp; step <<= 1) {
        const int pf = __shfl_up_sync(kFull, f, step);
        if (lane >= step) f |= pf;
    }
    if (lane == kWarp - 1) s_warp_flags[warp] = f;
    __syncthreads();

    if (warp == 0) {
        int wf = lane < kWarps ? s_warp_flags[lane] : 0;
        #pragma unroll
        for (int step = 1; step < kWarps; step <<= 1) {
            const int pf = __shfl_up_sync(kFull, wf, step);
            if (lane >= step) wf |= pf;
        }
        const int prev_wf = __shfl_up_sync(kFull, wf, 1);
        if (lane < kWarps) s_warp_flags[lane] = (lane == 0) ? 0 : prev_wf;
    }
    __syncthreads();

    if (idx < n && !(s_warp_flags[warp] | f)) {
        output[idx] += tile_inc_sums[blockIdx.x - 1];
    }
}

void inclusive_segmented_scan_blocks(float* sums, int* flags, int count) {
    if (count <= kGroup) {
        scan_hierarchy_inclusive<<<1, kGroup>>>(sums, flags, nullptr, nullptr, count);
        return;
    }
    const int groups = (count + kGroup - 1) / kGroup;
    float* g_sums = nullptr;
    int* g_flags = nullptr;
    cudaMallocAsync(&g_sums, static_cast<size_t>(groups) * sizeof(float), 0);
    cudaMallocAsync(&g_flags, static_cast<size_t>(groups) * sizeof(int), 0);
    scan_hierarchy_inclusive<<<groups, kGroup>>>(sums, flags, g_sums, g_flags, count);
    inclusive_segmented_scan_blocks(g_sums, g_flags, groups);
    add_hierarchy_carry<<<groups, kGroup>>>(sums, flags, g_sums, g_flags, count);
    cudaFreeAsync(g_flags, 0);
    cudaFreeAsync(g_sums, 0);
}

}  // namespace

extern "C" void solve(const float* values, const int* flags, float* output, int N) {
    if (N <= 0) return;

    const int tiles = (N + kThreads - 1) / kThreads;
    if (tiles == 1) {
        scan_tiles_baseline<<<1, kThreads>>>(values, flags, output, nullptr, nullptr, N);
        return;
    }

    float* tile_sums = nullptr;
    int* tile_flags = nullptr;
    cudaMallocAsync(&tile_sums, static_cast<size_t>(tiles) * sizeof(float), 0);
    cudaMallocAsync(&tile_flags, static_cast<size_t>(tiles) * sizeof(int), 0);

    scan_tiles_baseline<<<tiles, kThreads>>>(values, flags, output, tile_sums, tile_flags, N);
    inclusive_segmented_scan_blocks(tile_sums, tile_flags, tiles);
    add_tile_carry_baseline<<<tiles, kThreads>>>(flags, output, tile_sums, N);

    cudaFreeAsync(tile_flags, 0);
    cudaFreeAsync(tile_sums, 0);
}
