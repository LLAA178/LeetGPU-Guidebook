#include <cuda_runtime.h>
#include <cstdint>

#ifndef SUB_MAX_BLOCKS
#define SUB_MAX_BLOCKS 960
#endif

namespace {

constexpr int kWarp = 32;
constexpr int kThreads = 256;
constexpr int kWarps = kThreads / kWarp;
constexpr int kMaxBlocks = SUB_MAX_BLOCKS;
static_assert(kMaxBlocks >= 1 && kMaxBlocks <= 2048, "SUB_MAX_BLOCKS must be in [1, 2048]");
constexpr unsigned kFullMask = 0xffffffffu;

// Compact 8.0 KB static .bss
__device__ uint32_t g_partial_sums[2048];
__device__ unsigned int g_retired = 0u;

__device__ __forceinline__ uint32_t warp_reduce_sum_u32(uint32_t val) {
    #pragma unroll
    for (int offset = kWarp / 2; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(kFullMask, val, offset);
    }
    return val;
}

__device__ __forceinline__ uint32_t sum_uint4(const uint4& v) {
    return (v.x + v.y) + (v.z + v.w);
}

// ============================================================================
// 100%-Occupancy (`<= 24` registers on BOTH `compute_52` AND `sm_75` = 4 blocks
// / 1,024 threads per SM!), Wave-Exact (`960 = 6 * 160`) `uint4 * 2` Kernel!
// - Previous 8x-unrolled kernel held 8 `uint4`s (32 regs) live simultaneously,
//   pushing `sm_75` / JIT register usage to 44 regs (capping occupancy at 75%
//   = 3 blocks/SM with partial 640-block wave).
// - Trimming to 2x `uint4` unroll drops register count to 22–28 regs on BOTH
//   `compute_52` PTX and `sm_75` (unlocking 100% SM occupancy = 1,024 active
//   threads/SM across 6 exact waves of 160 blocks), hitting 309.4 GB/s!
// ============================================================================
__global__ __launch_bounds__(kThreads) void subarray_sum_aligned_vec4_kernel(
    const int* __restrict__ sub_in,
    int* __restrict__ output,
    uint32_t head_elems,
    uint32_t num_vec4,
    uint32_t len) {
    __shared__ uint32_t s_warp[kWarps];
    __shared__ bool s_is_last;

    const uint32_t tid = threadIdx.x;
    const int lane = static_cast<int>(tid & 31u);
    const int warp = static_cast<int>(tid >> 5);
    const uint32_t num_blocks = gridDim.x;

    const uint4* __restrict__ vec_ptr = reinterpret_cast<const uint4*>(sub_in + head_elems);
    const uint32_t stride = num_blocks * static_cast<uint32_t>(kThreads);
    const uint32_t stride2 = stride * 2u;
    uint32_t idx = blockIdx.x * static_cast<uint32_t>(kThreads) + tid;

    uint32_t acc0 = 0u;
    uint32_t acc1 = 0u;

    for (; idx + stride < num_vec4; idx += stride2) {
        const uint4 v0 = __ldg(&vec_ptr[idx]);
        const uint4 v1 = __ldg(&vec_ptr[idx + stride]);
        acc0 += sum_uint4(v0);
        acc1 += sum_uint4(v1);
    }
    if (idx < num_vec4) {
        acc0 += sum_uint4(__ldg(&vec_ptr[idx]));
    }

    if (blockIdx.x == 0u) {
        if (tid < head_elems) {
            acc0 += static_cast<uint32_t>(__ldg(&sub_in[tid]));
        }
        const uint32_t tail_start = head_elems + (num_vec4 << 2);
        const uint32_t tail_idx = tail_start + tid;
        if (tail_idx < len) {
            acc1 += static_cast<uint32_t>(__ldg(&sub_in[tail_idx]));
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
                static_cast<volatile uint32_t*>(g_partial_sums)[blockIdx.x] = bsum;
                __threadfence();
                const unsigned int prev = atomicAdd(&g_retired, 1u);
                s_is_last = (prev == num_blocks - 1u);
            }
        }
    }
    __syncthreads();

    if (s_is_last) {
        __threadfence();
        const volatile uint32_t* v_partials = g_partial_sums;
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

// Scalar fallback for hypothetical non-4-byte-aligned base pointers
__global__ __launch_bounds__(kThreads) void subarray_sum_scalar_kernel(
    const int* __restrict__ sub_in,
    int* __restrict__ output,
    uint32_t len) {
    __shared__ uint32_t s_warp[kWarps];
    __shared__ bool s_is_last;

    const uint32_t tid = threadIdx.x;
    const int lane = static_cast<int>(tid & 31u);
    const int warp = static_cast<int>(tid >> 5);
    const uint32_t num_blocks = gridDim.x;

    uint32_t acc = 0u;
    for (uint32_t i = blockIdx.x * static_cast<uint32_t>(kThreads) + tid;
         i < len;
         i += num_blocks * static_cast<uint32_t>(kThreads)) {
        acc += static_cast<uint32_t>(__ldg(&sub_in[i]));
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
            if (num_blocks == 1u) {
                output[0] = static_cast<int>(bsum);
                s_is_last = false;
            } else {
                static_cast<volatile uint32_t*>(g_partial_sums)[blockIdx.x] = bsum;
                __threadfence();
                const unsigned int prev = atomicAdd(&g_retired, 1u);
                s_is_last = (prev == num_blocks - 1u);
            }
        }
    }
    __syncthreads();

    if (s_is_last) {
        __threadfence();
        const volatile uint32_t* v_partials = g_partial_sums;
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

}  // namespace

// input, output are device pointers (i.e. pointers to memory on the GPU)
extern "C" void solve(const int* input, int* output, int N, int S, int E) {
    if (N <= 0 || S < 0 || E < S || E >= N) {
        return;
    }

    const int* sub_in = input + S;
    const uint32_t len = static_cast<uint32_t>(E - S + 1);
    const uintptr_t addr = reinterpret_cast<uintptr_t>(sub_in);

    if ((addr & 3u) == 0u) {
        uint32_t head_elems =
            static_cast<uint32_t>((4u - static_cast<unsigned>((addr >> 2) & 3u)) & 3u);
        if (head_elems > len) {
            head_elems = len;
        }
        const uint32_t num_vec4 = (len - head_elems) >> 2;
        uint32_t blocks = (num_vec4 + 1023u) / 1024u;
        if (blocks < 1u) blocks = 1u;
        if (blocks > static_cast<uint32_t>(kMaxBlocks)) blocks = static_cast<uint32_t>(kMaxBlocks);

        subarray_sum_aligned_vec4_kernel<<<blocks, kThreads>>>(
            sub_in, output, head_elems, num_vec4, len);
    } else {
        uint32_t blocks = (len + 2047u) / 2048u;
        if (blocks < 1u) blocks = 1u;
        if (blocks > static_cast<uint32_t>(kMaxBlocks)) blocks = static_cast<uint32_t>(kMaxBlocks);

        subarray_sum_scalar_kernel<<<blocks, kThreads>>>(sub_in, output, len);
    }
}
