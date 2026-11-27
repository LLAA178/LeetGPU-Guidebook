#include <cuda_runtime.h>
#include <cstdint>

#ifndef SUB_MAX_BLOCKS
#define SUB_MAX_BLOCKS 640
#endif

#ifndef SUB_USE_CS
#define SUB_USE_CS 0
#endif

#ifndef SUB_CONTIGUOUS
#define SUB_CONTIGUOUS 0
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

__device__ __forceinline__ uint4 load_vec4_u32(const uint4* ptr) {
#if SUB_USE_CS && defined(__CUDA_ARCH__)
    uint4 ret;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(ret.x), "=r"(ret.y), "=r"(ret.z), "=r"(ret.w)
                 : "l"(ptr));
    return ret;
#else
    return __ldg(ptr);
#endif
}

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
// Single-Kernel Byte-Aligned `uint4 * 8` Native-32b `IADD3` Streaming + Retire!
// - Reads ONLY `[S .. E]`, peeling 0..3 `head_elems` so `sub_in + head_elems`
//   is guaranteed 16-byte aligned for 128-bit vector loads on any odd `S`.
// - By ring homomorphism `Z/2^64Z -> Z/2^32Z`, modulo-2^32 `uint32_t` addition
//   produces the EXACT same 32-bit `int` result as `int64_t` truncated to `int`
//   with zero signed-overflow UB, while unlocking Turing's 1-cycle 3-input
//   32-bit `IADD3` hardware instruction and halving register/shuffle width!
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

    uint32_t acc0 = 0u;
    uint32_t acc1 = 0u;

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

    const uint4* __restrict__ vec_ptr = reinterpret_cast<const uint4*>(sub_in + head_elems);

#if SUB_CONTIGUOUS
    const uint32_t tiles = (num_vec4 + 255u) >> 8;
    const uint32_t tiles_per_block = (tiles + num_blocks - 1u) / num_blocks;
    const uint32_t chunk_vec4 = tiles_per_block << 8;
    const uint32_t b_start = blockIdx.x * chunk_vec4;
    uint32_t b_end = b_start + chunk_vec4;
    if (b_end > num_vec4) {
        b_end = num_vec4;
    }

    if (b_start < b_end) {
        const uint32_t step = static_cast<uint32_t>(kThreads);
        const uint32_t step8 = step * 8u;
        uint32_t idx = b_start + tid;

        for (; idx + 7u * step < b_end; idx += step8) {
            const uint4 v0 = load_vec4_u32(&vec_ptr[idx]);
            const uint4 v1 = load_vec4_u32(&vec_ptr[idx + step]);
            const uint4 v2 = load_vec4_u32(&vec_ptr[idx + 2u * step]);
            const uint4 v3 = load_vec4_u32(&vec_ptr[idx + 3u * step]);
            const uint4 v4 = load_vec4_u32(&vec_ptr[idx + 4u * step]);
            const uint4 v5 = load_vec4_u32(&vec_ptr[idx + 5u * step]);
            const uint4 v6 = load_vec4_u32(&vec_ptr[idx + 6u * step]);
            const uint4 v7 = load_vec4_u32(&vec_ptr[idx + 7u * step]);

            acc0 += (sum_uint4(v0) + sum_uint4(v1)) + (sum_uint4(v2) + sum_uint4(v3));
            acc1 += (sum_uint4(v4) + sum_uint4(v5)) + (sum_uint4(v6) + sum_uint4(v7));
        }
        for (; idx < b_end; idx += step) {
            acc0 += sum_uint4(load_vec4_u32(&vec_ptr[idx]));
        }
    }
#else
    const uint32_t stride = num_blocks * static_cast<uint32_t>(kThreads);
    const uint32_t stride8 = stride * 8u;
    uint32_t idx = blockIdx.x * static_cast<uint32_t>(kThreads) + tid;

    for (; idx + 7u * stride < num_vec4; idx += stride8) {
        const uint4 v0 = load_vec4_u32(&vec_ptr[idx]);
        const uint4 v1 = load_vec4_u32(&vec_ptr[idx + stride]);
        const uint4 v2 = load_vec4_u32(&vec_ptr[idx + 2u * stride]);
        const uint4 v3 = load_vec4_u32(&vec_ptr[idx + 3u * stride]);
        const uint4 v4 = load_vec4_u32(&vec_ptr[idx + 4u * stride]);
        const uint4 v5 = load_vec4_u32(&vec_ptr[idx + 5u * stride]);
        const uint4 v6 = load_vec4_u32(&vec_ptr[idx + 6u * stride]);
        const uint4 v7 = load_vec4_u32(&vec_ptr[idx + 7u * stride]);

        acc0 += (sum_uint4(v0) + sum_uint4(v1)) + (sum_uint4(v2) + sum_uint4(v3));
        acc1 += (sum_uint4(v4) + sum_uint4(v5)) + (sum_uint4(v6) + sum_uint4(v7));
    }
    for (; idx < num_vec4; idx += stride) {
        acc0 += sum_uint4(load_vec4_u32(&vec_ptr[idx]));
    }
#endif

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
        uint32_t blocks = (num_vec4 + 2047u) / 2048u;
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
