#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

#ifndef COUNT3D_MAX_BLOCKS
#define COUNT3D_MAX_BLOCKS 720
#endif

namespace {

constexpr int kWarp = 32;
constexpr int kThreads = 256;
constexpr int kWarps = kThreads / kWarp;
constexpr int kMaxBlocks = COUNT3D_MAX_BLOCKS;
static_assert(kMaxBlocks >= 1 && kMaxBlocks <= 2048, "COUNT3D_MAX_BLOCKS must be in [1, 2048]");
constexpr unsigned kFullMask = 0xffffffffu;

// Since `output` is `int*` (total count <= INT_MAX < 2^32 when valid, and modulo 2^32 matches
// truncated `int` for any 32-bit return), `uint32_t` partials halve .bss, smem, and shuffle width!
__device__ uint32_t g_partial_counts[kMaxBlocks];
__device__ unsigned int g_retired = 0u;

__device__ __forceinline__ uint32_t warp_reduce_sum_u32(uint32_t val) {
#pragma unroll
    for (int offset = kWarp / 2; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(kFullMask, val, offset);
    }
    return val;
}

__device__ __forceinline__ uint32_t count_eq_int4(const int4& v, int target) {
    return static_cast<uint32_t>(v.x == target) + static_cast<uint32_t>(v.y == target) +
           static_cast<uint32_t>(v.z == target) + static_cast<uint32_t>(v.w == target);
}

// ============================================================================
// Wave-Exact (`720` blocks = `6 * 120` = `4.5 * 160`, <= 32 regs on C52)
// 4x-Unrolled `int4` + Pure 32-Bit Shuffle Retire on 500 MB 3D Tensor!
// ============================================================================
__global__ __launch_bounds__(kThreads) void count_3d_aligned_vec4_u32_kernel(
    const int* __restrict__ input,
    int* __restrict__ output,
    uint32_t head_elems,
    uint32_t num_vec4,
    uint32_t total_elems,
    int target) {
    __shared__ uint32_t s_warp[kWarps];
    __shared__ bool s_is_last;

    const uint32_t tid = threadIdx.x;
    const int lane = static_cast<int>(tid & 31u);
    const int warp = static_cast<int>(tid >> 5);
    const uint32_t num_blocks = gridDim.x;

    const int4* __restrict__ vec_ptr = reinterpret_cast<const int4*>(input + head_elems);
    const uint32_t stride = num_blocks * static_cast<uint32_t>(kThreads);
    const uint32_t stride4 = stride * 4u;
    uint32_t idx = blockIdx.x * static_cast<uint32_t>(kThreads) + tid;

    uint32_t acc0 = 0u;
    uint32_t acc1 = 0u;
    for (; idx + 3u * stride < num_vec4; idx += stride4) {
        const int4 v0 = __ldg(&vec_ptr[idx]);
        const int4 v1 = __ldg(&vec_ptr[idx + stride]);
        const int4 v2 = __ldg(&vec_ptr[idx + 2u * stride]);
        const int4 v3 = __ldg(&vec_ptr[idx + 3u * stride]);
        acc0 += count_eq_int4(v0, target) + count_eq_int4(v1, target);
        acc1 += count_eq_int4(v2, target) + count_eq_int4(v3, target);
    }
    for (; idx < num_vec4; idx += stride) {
        acc0 += count_eq_int4(__ldg(&vec_ptr[idx]), target);
    }

    if (blockIdx.x == 0u) {
        if (tid < head_elems) {
            acc0 += static_cast<uint32_t>(__ldg(&input[tid]) == target);
        }
        const uint32_t tail_idx = head_elems + (num_vec4 << 2) + tid;
        if (tail_idx < total_elems) {
            acc1 += static_cast<uint32_t>(__ldg(&input[tail_idx]) == target);
        }
    }

    const uint32_t warp_sum = warp_reduce_sum_u32(acc0 + acc1);
    if (lane == 0) {
        s_warp[warp] = warp_sum;
    }
    __syncthreads();

    if (warp == 0) {
        uint32_t bsum = (lane < kWarps) ? s_warp[lane] : 0u;
        bsum = warp_reduce_sum_u32(bsum);
        if (lane == 0) {
            if (num_blocks == 1u) {
                output[0] = static_cast<int>(bsum);
                s_is_last = false;
            } else {
                static_cast<volatile uint32_t*>(g_partial_counts)[blockIdx.x] = bsum;
                __threadfence();
                const unsigned int prev = atomicAdd(&g_retired, 1u);
                s_is_last = (prev == num_blocks - 1u);
            }
        }
    }
    __syncthreads();

    if (s_is_last) {
        __threadfence();
        const volatile uint32_t* v_partials = g_partial_counts;
        uint32_t sum = 0u;
        for (uint32_t i = tid; i < num_blocks; i += static_cast<uint32_t>(kThreads)) {
            sum += v_partials[i];
        }
        sum = warp_reduce_sum_u32(sum);
        if (lane == 0) {
            s_warp[warp] = sum;
        }
        __syncthreads();

        if (warp == 0) {
            uint32_t total = (lane < kWarps) ? s_warp[lane] : 0u;
            total = warp_reduce_sum_u32(total);
            if (lane == 0) {
                atomicExch(&g_retired, 0u);
                output[0] = static_cast<int>(total);
            }
        }
    }
}

// 64-bit / non-4B-aligned scalar fallback
__global__ __launch_bounds__(kThreads) void count_3d_scalar_u64_kernel(
    const int* __restrict__ input,
    int* __restrict__ output,
    size_t total_elems,
    int target) {
    __shared__ uint32_t s_warp[kWarps];
    __shared__ bool s_is_last;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int num_blocks = gridDim.x;

    uint32_t acc = 0u;
    const size_t stride = static_cast<size_t>(num_blocks) * kThreads;
    for (size_t i = static_cast<size_t>(blockIdx.x) * kThreads + static_cast<size_t>(tid);
         i < total_elems;
         i += stride) {
        acc += static_cast<uint32_t>(__ldg(&input[i]) == target);
    }

    acc = warp_reduce_sum_u32(acc);
    if (lane == 0) {
        s_warp[warp] = acc;
    }
    __syncthreads();

    if (warp == 0) {
        uint32_t bsum = (lane < kWarps) ? s_warp[lane] : 0u;
        bsum = warp_reduce_sum_u32(bsum);
        if (lane == 0) {
            if (num_blocks == 1) {
                output[0] = static_cast<int>(bsum);
                s_is_last = false;
            } else {
                static_cast<volatile uint32_t*>(g_partial_counts)[blockIdx.x] = bsum;
                __threadfence();
                const unsigned int prev = atomicAdd(&g_retired, 1u);
                s_is_last = (prev == static_cast<unsigned int>(num_blocks - 1));
            }
        }
    }
    __syncthreads();

    if (s_is_last) {
        __threadfence();
        const volatile uint32_t* v_partials = g_partial_counts;
        uint32_t sum = 0u;
        for (int i = tid; i < num_blocks; i += kThreads) {
            sum += v_partials[i];
        }
        sum = warp_reduce_sum_u32(sum);
        if (lane == 0) {
            s_warp[warp] = sum;
        }
        __syncthreads();

        if (warp == 0) {
            uint32_t total = (lane < kWarps) ? s_warp[lane] : 0u;
            total = warp_reduce_sum_u32(total);
            if (lane == 0) {
                atomicExch(&g_retired, 0u);
                output[0] = static_cast<int>(total);
            }
        }
    }
}

}  // namespace

// input, output are device pointers (i.e. pointers to memory on the GPU)
extern "C" void solve(const int* input, int* output, int N, int M, int K, int P) {
    if (N <= 0 || M <= 0 || K <= 0) {
        return;
    }

    const size_t total_elems =
        static_cast<size_t>(N) * static_cast<size_t>(M) * static_cast<size_t>(K);
    const uintptr_t addr = reinterpret_cast<uintptr_t>(input);

    if ((addr & 3u) == 0u && total_elems <= 0xf0000000ull) {
        uint32_t head_elems = static_cast<uint32_t>((4u - static_cast<unsigned>((addr >> 2) & 3u)) & 3u);
        const uint32_t total_u32 = static_cast<uint32_t>(total_elems);
        if (head_elems > total_u32) {
            head_elems = total_u32;
        }
        const uint32_t num_vec4 = (total_u32 - head_elems) >> 2;
        uint32_t blocks = (num_vec4 + 2047u) / 2048u;
        if (blocks < 1u) blocks = 1u;
        if (blocks > static_cast<uint32_t>(kMaxBlocks)) blocks = static_cast<uint32_t>(kMaxBlocks);

        count_3d_aligned_vec4_u32_kernel<<<blocks, kThreads>>>(
            input, output, head_elems, num_vec4, total_u32, P);
    } else {
        size_t blocks_sz = (total_elems + 2047ull) / 2048ull;
        if (blocks_sz < 1ull) blocks_sz = 1ull;
        if (blocks_sz > static_cast<size_t>(kMaxBlocks)) blocks_sz = static_cast<size_t>(kMaxBlocks);
        const int blocks = static_cast<int>(blocks_sz);

        count_3d_scalar_u64_kernel<<<blocks, kThreads>>>(input, output, total_elems, P);
    }
}
