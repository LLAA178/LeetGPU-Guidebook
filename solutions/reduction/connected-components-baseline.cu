#include <cuda_runtime.h>

namespace {

constexpr int kThreads = 256;

__global__ void init_labels_baseline_kernel(int* __restrict__ labels, int N) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        labels[idx] = idx;
    }
}

__global__ void union_edges_baseline_kernel(const int* __restrict__ src,
                                            const int* __restrict__ dst,
                                            int* __restrict__ labels,
                                            int M) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= M) {
        return;
    }

    int p1 = src[e];
    int p2 = dst[e];
    volatile int* v_labels = labels;

    while (p1 != p2) {
        const int hi = (p1 > p2) ? p1 : p2;
        const int lo = (p1 > p2) ? p2 : p1;
        const int cur = v_labels[hi];
        if (cur < hi) {
            p1 = cur;
            p2 = lo;
            continue;
        }
        const int prev = atomicMin(&labels[hi], lo);
        if (prev == hi) {
            break;
        }
        p1 = prev;
        p2 = lo;
    }
}

__global__ void compress_labels_baseline_kernel(int* __restrict__ labels, int N) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) {
        return;
    }

    int r = labels[idx];
    while (true) {
        const int p = labels[r];
        if (p == r) {
            break;
        }
        r = p;
    }
    labels[idx] = r;
}

}  // namespace

// src, dst, labels are device pointers
extern "C" void solve(const int* src, const int* dst, int* labels, int N, int M) {
    if (N <= 0) {
        return;
    }

    const int v_blocks = (N + kThreads - 1) / kThreads;
    init_labels_baseline_kernel<<<v_blocks, kThreads>>>(labels, N);

    if (M > 0) {
        const int e_blocks = (M + kThreads - 1) / kThreads;
        union_edges_baseline_kernel<<<e_blocks, kThreads>>>(src, dst, labels, M);
        compress_labels_baseline_kernel<<<v_blocks, kThreads>>>(labels, N);
    }
}
