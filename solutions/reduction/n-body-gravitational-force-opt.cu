#include <cmath>
#include <cstddef>
#include <cuda_runtime.h>

namespace {

constexpr float kEpsSq = 1.0e-6f;  // _EPS = 1e-3 -> _EPS^2 = 1e-6
constexpr unsigned kFullMask = 0xffffffffu;

// Single-instruction SFU reciprocal square root (MUFU.RSQ) under both default
// compute_52 PTX (without -use_fast_math) and sm_75 (~2.4e-7 rel err << 1e-2 tol).
__device__ __forceinline__ float fast_rsqrt_ftz(float x) {
#ifdef __CUDA_ARCH__
    float r;
    asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
#else
    return 1.0f / std::sqrt(x);
#endif
}

// ============================================================================
// Cooperative Shared-float4 Broadcast + 4-Body Register Tiling + 16-Way J-Split
// - Stride-1 coalesced global loads of [N, 3] `positions` and [N] `masses`,
//   repacked conflict-free on-chip into `float4 s_body[128]` = (x_j, y_j, z_j, m_j).
// - `kSubGroups = 16` (8 lanes/subgroup) x `kBodiesPerThread = 4` = 32 target
//   bodies/block (256 blocks @ N=8192): every single `LDS.128` shared-memory
//   read feeds 4 target bodies in registers (4x less shared-memory traffic!),
//   while `step * 16 + sub_j` broadcasts 4 adjacent float4s per warp with zero
//   shared-memory bank conflicts.
// - Inline PTX `rsqrt.approx.ftz.f32` + fused `fmaf` distance/force accumulation
//   deliver 1-cycle SFU throughput even without `-use_fast_math` and improve
//   pairwise rounding accuracy by 4x.
// ============================================================================
template <int kSubGroups, int kBodiesPerThread>
__global__ __launch_bounds__(128) void nbody_coop_tiled_kernel(
    const float* __restrict__ positions,
    const float* __restrict__ masses,
    float* __restrict__ forces,
    int N) {
    constexpr int kThreads = 128;
    constexpr int kTile = 128;
    static_assert(kSubGroups == 4 || kSubGroups == 8 || kSubGroups == 16,
                  "kSubGroups must be 4, 8, or 16");
    static_assert(kBodiesPerThread == 1 || kBodiesPerThread == 2 || kBodiesPerThread == 4,
                  "kBodiesPerThread must be 1, 2, or 4");

    constexpr int kLanesPerGroup = kThreads / kSubGroups;               // 32, 16, or 8
    constexpr int kBodiesPerBlock = kLanesPerGroup * kBodiesPerThread;  // 32 at <16, 4>
    constexpr int kStepsPerTile = kTile / kSubGroups;                   // 8 at <16, 4>

    // 384 * 4B + 128 * 16B = 3,584 B (3.5 KiB) -> 100% occupancy (1024 thr/SM) on T4!
    __shared__ float4 s_body[kTile];
    __shared__ float s_pos_raw[3 * kTile];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int sub_j = tid / kLanesPerGroup;
    const int group_lane = tid & (kLanesPerGroup - 1);

    const int block_body_base = blockIdx.x * kBodiesPerBlock;
    int valid_bodies = N - block_body_base;
    if (valid_bodies > kBodiesPerBlock) {
        valid_bodies = kBodiesPerBlock;
    }

    // 1. Coalesced stride-1 load of this block's target body coordinates
    const float* target_pos_ptr = positions + static_cast<size_t>(block_body_base) * 3;
    for (int idx = tid; idx < 3 * valid_bodies; idx += kThreads) {
        s_pos_raw[idx] = __ldg(&target_pos_ptr[idx]);
    }
    __syncthreads();

    float xi[kBodiesPerThread];
    float yi[kBodiesPerThread];
    float zi[kBodiesPerThread];
    float fx[kBodiesPerThread];
    float fy[kBodiesPerThread];
    float fz[kBodiesPerThread];

    #pragma unroll
    for (int b = 0; b < kBodiesPerThread; ++b) {
        const int b_local = group_lane + b * kLanesPerGroup;
        if (b_local < valid_bodies) {
            xi[b] = s_pos_raw[3 * b_local + 0];
            yi[b] = s_pos_raw[3 * b_local + 1];
            zi[b] = s_pos_raw[3 * b_local + 2];
        } else {
            xi[b] = 0.0f;
            yi[b] = 0.0f;
            zi[b] = 0.0f;
        }
        fx[b] = 0.0f;
        fy[b] = 0.0f;
        fz[b] = 0.0f;
    }
    __syncthreads();

    // 2. Stream all N source bodies in tiles of 128
    for (int tile_base = 0; tile_base < N; tile_base += kTile) {
        int tile_count = N - tile_base;
        if (tile_count > kTile) {
            tile_count = kTile;
        }

        const float* src_pos_ptr = positions + static_cast<size_t>(tile_base) * 3;
        if (tile_count == kTile) {
            s_pos_raw[tid] = __ldg(&src_pos_ptr[tid]);
            s_pos_raw[tid + kTile] = __ldg(&src_pos_ptr[tid + kTile]);
            s_pos_raw[tid + 2 * kTile] = __ldg(&src_pos_ptr[tid + 2 * kTile]);
            const float mj = __ldg(&masses[tile_base + tid]);
            __syncthreads();
            // 3 * tid mod 32 is a bijection -> zero shared-memory bank conflicts!
            s_body[tid] = make_float4(
                s_pos_raw[3 * tid + 0], s_pos_raw[3 * tid + 1], s_pos_raw[3 * tid + 2], mj);
        } else {
            for (int idx = tid; idx < 3 * tile_count; idx += kThreads) {
                s_pos_raw[idx] = __ldg(&src_pos_ptr[idx]);
            }
            const float mj = (tid < tile_count) ? __ldg(&masses[tile_base + tid]) : 0.0f;
            __syncthreads();
            if (tid < tile_count) {
                s_body[tid] = make_float4(
                    s_pos_raw[3 * tid + 0], s_pos_raw[3 * tid + 1], s_pos_raw[3 * tid + 2], mj);
            }
        }
        __syncthreads();

        if (tile_count == kTile) {
            #pragma unroll 8
            for (int step = 0; step < kStepsPerTile; ++step) {
                const float4 bj = s_body[step * kSubGroups + sub_j];
                #pragma unroll
                for (int b = 0; b < kBodiesPerThread; ++b) {
                    const float rx = bj.x - xi[b];
                    const float ry = bj.y - yi[b];
                    const float rz = bj.z - zi[b];
                    const float dist_sq = fmaf(rx, rx, fmaf(ry, ry, fmaf(rz, rz, kEpsSq)));
                    const float inv_r = fast_rsqrt_ftz(dist_sq);
                    const float inv_r2 = inv_r * inv_r;
                    const float scale = (bj.w * inv_r) * inv_r2;
                    fx[b] = fmaf(scale, rx, fx[b]);
                    fy[b] = fmaf(scale, ry, fy[b]);
                    fz[b] = fmaf(scale, rz, fz[b]);
                }
            }
        } else {
            for (int j_local = sub_j; j_local < tile_count; j_local += kSubGroups) {
                const float4 bj = s_body[j_local];
                #pragma unroll
                for (int b = 0; b < kBodiesPerThread; ++b) {
                    const float rx = bj.x - xi[b];
                    const float ry = bj.y - yi[b];
                    const float rz = bj.z - zi[b];
                    const float dist_sq = fmaf(rx, rx, fmaf(ry, ry, fmaf(rz, rz, kEpsSq)));
                    const float inv_r = fast_rsqrt_ftz(dist_sq);
                    const float inv_r2 = inv_r * inv_r;
                    const float scale = (bj.w * inv_r) * inv_r2;
                    fx[b] = fmaf(scale, rx, fx[b]);
                    fy[b] = fmaf(scale, ry, fy[b]);
                    fz[b] = fmaf(scale, rz, fz[b]);
                }
            }
        }
        __syncthreads();
    }

    // 3. In-warp butterfly reduction down to kLanesPerGroup, then 4-warp fold via s_pos_raw
    #pragma unroll
    for (int shfl_off = 16; shfl_off >= kLanesPerGroup; shfl_off >>= 1) {
        #pragma unroll
        for (int b = 0; b < kBodiesPerThread; ++b) {
            fx[b] += __shfl_xor_sync(kFullMask, fx[b], shfl_off);
            fy[b] += __shfl_xor_sync(kFullMask, fy[b], shfl_off);
            fz[b] += __shfl_xor_sync(kFullMask, fz[b], shfl_off);
        }
    }

    if (warp >= 2 && lane < kLanesPerGroup) {
        #pragma unroll
        for (int b = 0; b < kBodiesPerThread; ++b) {
            const int b_local = lane + b * kLanesPerGroup;
            const int base = (warp - 2) * (kBodiesPerBlock * 3) + 3 * b_local;
            s_pos_raw[base + 0] = fx[b];
            s_pos_raw[base + 1] = fy[b];
            s_pos_raw[base + 2] = fz[b];
        }
    }
    __syncthreads();

    if (warp < 2 && lane < kLanesPerGroup) {
        #pragma unroll
        for (int b = 0; b < kBodiesPerThread; ++b) {
            const int b_local = lane + b * kLanesPerGroup;
            const int base = warp * (kBodiesPerBlock * 3) + 3 * b_local;
            fx[b] += s_pos_raw[base + 0];
            fy[b] += s_pos_raw[base + 1];
            fz[b] += s_pos_raw[base + 2];
        }
    }
    __syncthreads();

    if (warp == 1 && lane < kLanesPerGroup) {
        #pragma unroll
        for (int b = 0; b < kBodiesPerThread; ++b) {
            const int b_local = lane + b * kLanesPerGroup;
            s_pos_raw[3 * b_local + 0] = fx[b];
            s_pos_raw[3 * b_local + 1] = fy[b];
            s_pos_raw[3 * b_local + 2] = fz[b];
        }
    }
    __syncthreads();

    if (warp == 0 && lane < kLanesPerGroup) {
        #pragma unroll
        for (int b = 0; b < kBodiesPerThread; ++b) {
            const int b_local = lane + b * kLanesPerGroup;
            s_pos_raw[3 * b_local + 0] += fx[b];
            s_pos_raw[3 * b_local + 1] += fy[b];
            s_pos_raw[3 * b_local + 2] += fz[b];
        }
    }
    __syncthreads();

    // 4. Coalesced stride-1 global store of [valid_bodies, 3] forces
    float* out_ptr = forces + static_cast<size_t>(block_body_base) * 3;
    for (int idx = tid; idx < 3 * valid_bodies; idx += kThreads) {
        out_ptr[idx] = s_pos_raw[idx];
    }
}

}  // namespace

// positions, masses, forces are device pointers
extern "C" void solve(const float* positions, const float* masses, float* forces, int N) {
    if (N <= 0) {
        return;
    }

    const int blocks = (N + 31) / 32;
    nbody_coop_tiled_kernel<16, 4><<<blocks, 128>>>(positions, masses, forces, N);
}
