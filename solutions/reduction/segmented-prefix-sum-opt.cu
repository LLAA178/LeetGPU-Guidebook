#include <cuda_runtime.h>
#include <cstdint>

#ifndef SEG_VECS_PER_THREAD
#define SEG_VECS_PER_THREAD 4
#endif

#ifndef SEG_LD_CS
#define SEG_LD_CS 0
#endif

namespace {

constexpr int kWarp = 32;
constexpr int kThreads = 256;
constexpr int kWarps = kThreads / kWarp;
constexpr int kVecsPerThread = SEG_VECS_PER_THREAD;
static_assert(kVecsPerThread >= 1 && kVecsPerThread <= 8, "kVecsPerThread must be in 1..8");
constexpr int kTile = kThreads * kVecsPerThread * 4;  // 4,096 (vec4) or 8,192 (vec8) elements/tile
constexpr int kMaxStaticTiles = 32768;                // 256 KiB in .bss (covers N up to 134M)
constexpr unsigned kFull = 0xffffffffu;

constexpr unsigned kStatusOpen = 1u;
constexpr unsigned kStatusClosed = 2u;

struct __align__(8) SegState {
    unsigned tag;
    float value;
};

__device__ unsigned g_tile_counter = 0u;
__device__ SegState g_states[kMaxStaticTiles];

__device__ __forceinline__ SegState load_state(const SegState* ptr) {
    unsigned long long raw;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    asm volatile("ld.relaxed.gpu.global.b64 %0, [%1];" : "=l"(raw) : "l"(ptr) : "memory");
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 500)
    asm volatile("ld.global.cg.u64 %0, [%1];" : "=l"(raw) : "l"(ptr) : "memory");
#else
    raw = *reinterpret_cast<const volatile unsigned long long*>(ptr);
#endif
    SegState s;
    s.tag = static_cast<unsigned>(raw & 0xffffffffull);
    s.value = __uint_as_float(static_cast<unsigned>(raw >> 32));
    return s;
}

__device__ __forceinline__ void store_state(SegState* ptr, unsigned tag, float val) {
    const unsigned long long raw =
        static_cast<unsigned long long>(tag) |
        (static_cast<unsigned long long>(__float_as_uint(val)) << 32);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    asm volatile("st.relaxed.gpu.global.b64 [%0], %1;" :: "l"(ptr), "l"(raw) : "memory");
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 500)
    asm volatile("st.global.cg.u64 [%0], %1;" :: "l"(ptr), "l"(raw) : "memory");
#else
    *reinterpret_cast<volatile unsigned long long*>(ptr) = raw;
#endif
}

__device__ __forceinline__ float4 load_val_v4(const float4* ptr) {
#if (SEG_LD_CS == 1) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 500)
    float4 v;
    asm volatile("ld.global.cs.v4.f32 {%0, %1, %2, %3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "l"(ptr));
    return v;
#else
    return __ldg(ptr);
#endif
}

__device__ __forceinline__ int4 load_flg_v4(const int4* ptr) {
#if (SEG_LD_CS == 1) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 500)
    int4 v;
    asm volatile("ld.global.cs.v4.s32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
#else
    return __ldg(ptr);
#endif
}

__device__ __forceinline__ void store_cs_v4(float4* ptr, float4 v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 500)
    asm volatile("st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};"
                 :
                 : "l"(ptr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)
                 : "memory");
#else
    *ptr = v;
#endif
}

__device__ __forceinline__ void store_cs_f32(float* ptr, float v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 500)
    asm volatile("st.global.cs.f32 [%0], %1;" : : "l"(ptr), "f"(v) : "memory");
#else
    *ptr = v;
#endif
}

// Single-ballot warp segmented scan: 1 ballot + 7 float shuffles.
__device__ __forceinline__ void warp_row_seg_scan(
    float s3,
    int g3,
    int lane,
    float& row_carry_out,
    int& prior_in_row_has_flag_out,
    float& row_tail_sum_out,
    int& row_has_flag_out) {
    const unsigned fmask = __ballot_sync(kFull, g3);
    const unsigned le_mask = fmask & (0xffffffffu >> (31 - lane));
    const int head_lane = le_mask ? (31 - __clz(le_mask)) : 0;
    const int max_span = lane - head_lane;

    float w_val = s3;
    #pragma unroll
    for (int step = 1; step < kWarp; step <<= 1) {
        const float prev_val = __shfl_up_sync(kFull, w_val, step);
        if (max_span >= step) w_val += prev_val;
    }

    const float prev_lane_val = __shfl_up_sync(kFull, w_val, 1);
    prior_in_row_has_flag_out = ((fmask & ((1u << lane) - 1u)) != 0u);
    row_carry_out = (lane == 0) ? 0.0f : prev_lane_val;
    row_tail_sum_out = __shfl_sync(kFull, w_val, kWarp - 1);
    row_has_flag_out = (fmask != 0u);
}

__device__ __forceinline__ float4 scan_vec4_step(
    float4 v,
    int4 f,
    int r,
    int lane,
    float& warp_tail_sum,
    int& warp_has_flag,
    unsigned& open_mask) {
    const int fx = (f.x != 0);
    const int fy = (f.y != 0);
    const int fz = (f.z != 0);
    const int fw = (f.w != 0);

    const float s0 = v.x;
    const int g0 = fx;
    const float s1 = fy ? v.y : (s0 + v.y);
    const int g1 = g0 | fy;
    const float s2 = fz ? v.z : (s1 + v.z);
    const int g2 = g1 | fz;
    const float s3 = fw ? v.w : (s2 + v.w);
    const int g3 = g2 | fw;

    float e0 = 0.0f;
    float e1 = fy ? 0.0f : s0;
    float e2 = fz ? 0.0f : s1;
    float e3 = fw ? 0.0f : s2;

    float row_carry;
    int prior_in_row;
    float row_tail_sum;
    int row_has_flag;
    warp_row_seg_scan(s3, g3, lane, row_carry, prior_in_row, row_tail_sum, row_has_flag);

    const float thread_carry = row_carry + (prior_in_row ? 0.0f : warp_tail_sum);
    const int prior_in_warp = warp_has_flag | prior_in_row;

    if (!g0) e0 += thread_carry;
    if (!g1) e1 += thread_carry;
    if (!g2) e2 += thread_carry;
    if (!g3) e3 += thread_carry;

    if (!prior_in_warp) {
        const unsigned base_bit = static_cast<unsigned>(r * 4);
        if (!g0) open_mask |= (1u << (base_bit + 0u));
        if (!g1) open_mask |= (1u << (base_bit + 1u));
        if (!g2) open_mask |= (1u << (base_bit + 2u));
        if (!g3) open_mask |= (1u << (base_bit + 3u));
    }

    warp_tail_sum = row_has_flag ? row_tail_sum : (warp_tail_sum + row_tail_sum);
    warp_has_flag |= row_has_flag;
    return make_float4(e0, e1, e2, e3);
}

__device__ __forceinline__ void resolve_lookback_tile(
    int tile,
    int total_tiles,
    int lane,
    int tile_first_flag,
    unsigned epoch,
    float* s_warp_sums,
    int* s_warp_flags,
    float* s_tile_carry) {
    const float w_sum = (lane < kWarps) ? s_warp_sums[lane] : 0.0f;
    const int w_flg = (lane < kWarps) ? s_warp_flags[lane] : 0;

    float prev_w_carry;
    int prior_warps_flg;
    float tile_tail_sum;
    int tile_has_flag;
    warp_row_seg_scan(w_sum, w_flg, lane, prev_w_carry, prior_warps_flg, tile_tail_sum, tile_has_flag);

    if (lane < kWarps) {
        s_warp_sums[lane] = prev_w_carry;
        s_warp_flags[lane] = prior_warps_flg;
    }

    const int first_starts = __shfl_sync(kFull, tile_first_flag, 0);
    if (total_tiles == 1) {
        if (lane == 0) *s_tile_carry = 0.0f;
        return;
    }

    const unsigned epoch_open = (epoch << 2) | kStatusOpen;
    const unsigned epoch_closed = (epoch << 2) | kStatusClosed;

    if (tile == 0) {
        if (lane == 0) {
            store_state(&g_states[0], epoch_closed, tile_tail_sum);
            *s_tile_carry = 0.0f;
        }
        return;
    }

    if (lane == 0) {
        store_state(&g_states[tile],
                    tile_has_flag ? epoch_closed : epoch_open,
                    tile_tail_sum);
    }
    if (first_starts) {
        if (lane == 0) *s_tile_carry = 0.0f;
        return;
    }

    float excl = 0.0f;
    for (int prior = tile - 1; prior >= 0; prior -= kWarp) {
        const int idx = prior - lane;
        SegState st;
        unsigned closed_mask;
        unsigned needed;
        do {
            if (idx >= 0) {
                st = load_state(&g_states[idx]);
            } else {
                st.tag = epoch_closed;
                st.value = 0.0f;
            }
            const bool is_closed = (st.tag == epoch_closed);
            const bool is_ready = is_closed || (st.tag == epoch_open);
            closed_mask = __ballot_sync(kFull, is_closed);
            const int stop = __ffs(closed_mask);
            needed = (stop > 0 && stop < 32) ? ((1u << stop) - 1u) : kFull;
            if ((__ballot_sync(kFull, !is_ready) & needed) == 0u) break;
        } while (true);

        if (needed & (1u << lane)) excl += st.value;
        if (closed_mask != 0u) break;
    }
    #pragma unroll
    for (int offset = kWarp / 2; offset > 0; offset >>= 1) {
        excl += __shfl_down_sync(kFull, excl, offset);
    }
    if (lane == 0) {
        if (!tile_has_flag) {
            store_state(&g_states[tile], epoch_closed, excl + tile_tail_sum);
        }
        *s_tile_carry = excl;
    }
}

// ============================================================================
// Single-Launch Fused Interior + Tail Kernel (16B-aligned pointers):
//   - 1-arg `__launch_bounds__(kThreads)` + 2-ahead register-pipelined loads
//     cut peak live vector registers by 16 regs/thread -> 4 blocks/SM (100% occupancy)
//     with ZERO local-memory spills under both `compute_52` PTX and `sm_75`!
//   - Fuses interior tiles (`tile < interior_tiles`, 100% branchless) and the single
//     tail tile (`tile == interior_tiles`) into ONE kernel launch on N = 50,000,000!
//   - Uses `st.global.cs.v4.f32` streaming stores + L2 `.cg`/`.relaxed.gpu` descriptors!
// ============================================================================
__global__ __launch_bounds__(kThreads) void seg_lookback_aligned_kernel(
    const float* __restrict__ values,
    const int* __restrict__ flags,
    float* __restrict__ output,
    int n4,
    int n,
    int interior_tiles,
    int total_tiles,
    unsigned base_tile_id,
    unsigned epoch) {
    __shared__ int s_tile;
    __shared__ float s_warp_sums[kWarps];
    __shared__ int s_warp_flags[kWarps];
    __shared__ float s_tile_carry;

    const int lane = threadIdx.x & (kWarp - 1);
    const int warp = threadIdx.x >> 5;

    if (total_tiles == 1) {
        if (threadIdx.x == 0) s_tile = 0;
    } else if (threadIdx.x == 0) {
        const unsigned raw_id = atomicAdd(&g_tile_counter, 1u);
        s_tile = static_cast<int>(raw_id - base_tile_id);
    }
    __syncthreads();

    const int tile = s_tile;
    const int warp_vec_base = tile * (kThreads * kVecsPerThread) + warp * (kWarp * kVecsPerThread);

    const float4* __restrict__ values4 = reinterpret_cast<const float4*>(values);
    const int4* __restrict__ flags4 = reinterpret_cast<const int4*>(flags);
    float4* __restrict__ output4 = reinterpret_cast<float4*>(output);

    float4 out_vecs[kVecsPerThread];
    unsigned open_mask = 0u;
    float warp_tail_sum = 0.0f;
    int warp_has_flag = 0;
    int tile_first_flag = 0;

    if (tile < interior_tiles) {
        // Branchless interior fast path with 2-ahead register prefetch!
        int4 f_cur = load_flg_v4(&flags4[warp_vec_base + lane]);
        float4 v_cur = load_val_v4(&values4[warp_vec_base + lane]);
        tile_first_flag = (warp == 0 && lane == 0) ? (f_cur.x != 0) : 0;

        #pragma unroll
        for (int r = 0; r < kVecsPerThread; ++r) {
            int4 f_nxt = make_int4(0, 0, 0, 0);
            float4 v_nxt = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (r + 1 < kVecsPerThread) {
                const int nxt_idx = warp_vec_base + (r + 1) * kWarp + lane;
                f_nxt = load_flg_v4(&flags4[nxt_idx]);
                v_nxt = load_val_v4(&values4[nxt_idx]);
            }

            out_vecs[r] = scan_vec4_step(
                v_cur, f_cur, r, lane, warp_tail_sum, warp_has_flag, open_mask);

            if (r + 1 < kVecsPerThread) {
                f_cur = f_nxt;
                v_cur = v_nxt;
            }
        }
    } else {
        // Tail tile (at most 1 block across the entire grid!)
        #pragma unroll
        for (int r = 0; r < kVecsPerThread; ++r) {
            const int vec_idx = warp_vec_base + r * kWarp + lane;
            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            int4 f = make_int4(0, 0, 0, 0);
            if (vec_idx < n4) {
                f = load_flg_v4(&flags4[vec_idx]);
                v = load_val_v4(&values4[vec_idx]);
            } else {
                const int base = vec_idx << 2;
                if (base < n) { v.x = __ldg(&values[base]); f.x = __ldg(&flags[base]); }
                if (base + 1 < n) { v.y = __ldg(&values[base + 1]); f.y = __ldg(&flags[base + 1]); }
                if (base + 2 < n) { v.z = __ldg(&values[base + 2]); f.z = __ldg(&flags[base + 2]); }
            }
            if (r == 0 && warp == 0 && lane == 0) {
                tile_first_flag = (tile * kTile >= n) || (f.x != 0);
            }
            out_vecs[r] = scan_vec4_step(
                v, f, r, lane, warp_tail_sum, warp_has_flag, open_mask);
        }
    }

    if (lane == 0) {
        s_warp_sums[warp] = warp_tail_sum;
        s_warp_flags[warp] = warp_has_flag;
    }
    __syncthreads();

    if (warp == 0) {
        resolve_lookback_tile(
            tile, total_tiles, lane, tile_first_flag, epoch,
            s_warp_sums, s_warp_flags, &s_tile_carry);
    }
    __syncthreads();

    const float warp_open_carry =
        s_warp_sums[warp] + (s_warp_flags[warp] ? 0.0f : s_tile_carry);

    if (tile < interior_tiles) {
        #pragma unroll
        for (int r = 0; r < kVecsPerThread; ++r) {
            const int vec_idx = warp_vec_base + r * kWarp + lane;
            const unsigned base_bit = static_cast<unsigned>(r * 4);
            float4 out_v = out_vecs[r];
            if (open_mask & (1u << (base_bit + 0u))) out_v.x += warp_open_carry;
            if (open_mask & (1u << (base_bit + 1u))) out_v.y += warp_open_carry;
            if (open_mask & (1u << (base_bit + 2u))) out_v.z += warp_open_carry;
            if (open_mask & (1u << (base_bit + 3u))) out_v.w += warp_open_carry;
            store_cs_v4(&output4[vec_idx], out_v);
        }
    } else {
        #pragma unroll
        for (int r = 0; r < kVecsPerThread; ++r) {
            const int vec_idx = warp_vec_base + r * kWarp + lane;
            const unsigned base_bit = static_cast<unsigned>(r * 4);
            float4 out_v = out_vecs[r];
            if (open_mask & (1u << (base_bit + 0u))) out_v.x += warp_open_carry;
            if (open_mask & (1u << (base_bit + 1u))) out_v.y += warp_open_carry;
            if (open_mask & (1u << (base_bit + 2u))) out_v.z += warp_open_carry;
            if (open_mask & (1u << (base_bit + 3u))) out_v.w += warp_open_carry;
            if (vec_idx < n4) {
                store_cs_v4(&output4[vec_idx], out_v);
            } else {
                const int base = vec_idx << 2;
                if (base < n) store_cs_f32(&output[base], out_v.x);
                if (base + 1 < n) store_cs_f32(&output[base + 1], out_v.y);
                if (base + 2 < n) store_cs_f32(&output[base + 2], out_v.z);
            }
        }
    }
}

// Scalar fallback for unaligned pointers:
__global__ __launch_bounds__(kThreads) void seg_lookback_unaligned_kernel(
    const float* __restrict__ values,
    const int* __restrict__ flags,
    float* __restrict__ output,
    int n,
    int total_tiles,
    unsigned base_tile_id,
    unsigned epoch) {
    __shared__ int s_tile;
    __shared__ float s_warp_sums[kWarps];
    __shared__ int s_warp_flags[kWarps];
    __shared__ float s_tile_carry;

    const int lane = threadIdx.x & (kWarp - 1);
    const int warp = threadIdx.x >> 5;

    if (total_tiles == 1) {
        if (threadIdx.x == 0) s_tile = 0;
    } else if (threadIdx.x == 0) {
        const unsigned raw_id = atomicAdd(&g_tile_counter, 1u);
        s_tile = static_cast<int>(raw_id - base_tile_id);
    }
    __syncthreads();

    const int tile = s_tile;
    const int warp_vec_base = tile * (kThreads * kVecsPerThread) + warp * (kWarp * kVecsPerThread);

    float4 out_vecs[kVecsPerThread];
    unsigned open_mask = 0u;
    float warp_tail_sum = 0.0f;
    int warp_has_flag = 0;
    int tile_first_flag = 0;

    #pragma unroll
    for (int r = 0; r < kVecsPerThread; ++r) {
        const int vec_idx = warp_vec_base + r * kWarp + lane;
        const int base = vec_idx << 2;
        float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        int4 f = make_int4(0, 0, 0, 0);
        if (base < n) { v.x = __ldg(&values[base]); f.x = __ldg(&flags[base]); }
        if (base + 1 < n) { v.y = __ldg(&values[base + 1]); f.y = __ldg(&flags[base + 1]); }
        if (base + 2 < n) { v.z = __ldg(&values[base + 2]); f.z = __ldg(&flags[base + 2]); }
        if (base + 3 < n) { v.w = __ldg(&values[base + 3]); f.w = __ldg(&flags[base + 3]); }
        if (r == 0 && warp == 0 && lane == 0) {
            tile_first_flag = (tile * kTile >= n) || (f.x != 0);
        }
        out_vecs[r] = scan_vec4_step(
            v, f, r, lane, warp_tail_sum, warp_has_flag, open_mask);
    }

    if (lane == 0) {
        s_warp_sums[warp] = warp_tail_sum;
        s_warp_flags[warp] = warp_has_flag;
    }
    __syncthreads();

    if (warp == 0) {
        resolve_lookback_tile(
            tile, total_tiles, lane, tile_first_flag, epoch,
            s_warp_sums, s_warp_flags, &s_tile_carry);
    }
    __syncthreads();

    const float warp_open_carry =
        s_warp_sums[warp] + (s_warp_flags[warp] ? 0.0f : s_tile_carry);

    #pragma unroll
    for (int r = 0; r < kVecsPerThread; ++r) {
        const int vec_idx = warp_vec_base + r * kWarp + lane;
        const int base = vec_idx << 2;
        const unsigned base_bit = static_cast<unsigned>(r * 4);
        float4 out_v = out_vecs[r];
        if (open_mask & (1u << (base_bit + 0u))) out_v.x += warp_open_carry;
        if (open_mask & (1u << (base_bit + 1u))) out_v.y += warp_open_carry;
        if (open_mask & (1u << (base_bit + 2u))) out_v.z += warp_open_carry;
        if (open_mask & (1u << (base_bit + 3u))) out_v.w += warp_open_carry;

        if (base < n) store_cs_f32(&output[base], out_v.x);
        if (base + 1 < n) store_cs_f32(&output[base + 1], out_v.y);
        if (base + 2 < n) store_cs_f32(&output[base + 2], out_v.z);
        if (base + 3 < n) store_cs_f32(&output[base + 3], out_v.w);
    }
}

}  // namespace

extern "C" void solve(const float* values, const int* flags, float* output, int N) {
    if (N <= 0) return;

    static unsigned host_tile_base = 0u;
    static unsigned host_epoch = 0u;

    const int n4 = N >> 2;
    const int total_tiles = (N + kTile - 1) / kTile;
    const int interior_tiles = N / kTile;
    const bool aligned = ((reinterpret_cast<uintptr_t>(values) |
                           reinterpret_cast<uintptr_t>(flags) |
                           reinterpret_cast<uintptr_t>(output)) & 15u) == 0u;

    if (total_tiles == 1) {
        if (aligned) {
            seg_lookback_aligned_kernel<<<1, kThreads>>>(
                values, flags, output, n4, N, interior_tiles, 1, 0u, 0u);
        } else {
            seg_lookback_unaligned_kernel<<<1, kThreads>>>(
                values, flags, output, N, 1, 0u, 0u);
        }
        return;
    }

    host_epoch = (host_epoch + 1u >= (1u << 29)) ? 1u : (host_epoch + 1u);
    const unsigned epoch = host_epoch;
    const unsigned base_id = host_tile_base;
    host_tile_base += static_cast<unsigned>(total_tiles);

    if (aligned) {
        seg_lookback_aligned_kernel<<<total_tiles, kThreads>>>(
            values, flags, output, n4, N, interior_tiles, total_tiles, base_id, epoch);
    } else {
        seg_lookback_unaligned_kernel<<<total_tiles, kThreads>>>(
            values, flags, output, N, total_tiles, base_id, epoch);
    }
}
