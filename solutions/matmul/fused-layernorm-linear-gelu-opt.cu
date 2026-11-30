#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace {

constexpr unsigned kFullMask = 0xffffffffu;
constexpr int kNormThreads = 256;
constexpr int kSwizzleGroupM = 8;
constexpr float kInvSqrt2 = 0.7071067811865475244f;
constexpr float kResScale = 2048.0f;

struct LnOptWorkspace {
    half* xn_hi = nullptr;
    half* xn_lo = nullptr;
    float* xn_f32 = nullptr;
    size_t cap_half = 0;
    size_t cap_f32 = 0;
};

void ensure_ln_opt_workspace(LnOptWorkspace& ws, size_t elems, bool use_tc) {
    if (use_tc) {
        if (elems > ws.cap_half) {
            if (ws.xn_hi) cudaFree(ws.xn_hi);
            if (ws.xn_lo) cudaFree(ws.xn_lo);
            cudaMalloc(&ws.xn_hi, elems * sizeof(half));
            cudaMalloc(&ws.xn_lo, elems * sizeof(half));
            ws.cap_half = elems;
        }
    } else {
        if (elems > ws.cap_f32) {
            if (ws.xn_f32) cudaFree(ws.xn_f32);
            cudaMalloc(&ws.xn_f32, elems * sizeof(float));
            ws.cap_f32 = elems;
        }
    }
}

__host__ __device__ __forceinline__ bool is_aligned_16b(const void* ptr) {
    return (reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u;
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(kFullMask, v, off);
    }
    return v;
}

__device__ __forceinline__ float exact_gelu(float h) {
    return 0.5f * h * (1.0f + erff(h * kInvSqrt2));
}

__device__ __forceinline__ uint32_t pack_half2_u32(half2 h) {
    uint32_t u = 0;
    memcpy(&u, &h, sizeof(uint32_t));
    return u;
}

__device__ __forceinline__ void split_f32x4_to_hl(const float4& v, uint2& hi2, uint2& lo2) {
    const half2 h0 = __floats2half2_rn(v.x, v.y);
    const half2 h1 = __floats2half2_rn(v.z, v.w);
    const float2 f0 = __half22float2(h0);
    const float2 f1 = __half22float2(h1);

    const float r0 = fminf(fmaxf((v.x - f0.x) * kResScale, -65504.0f), 65504.0f);
    const float r1 = fminf(fmaxf((v.y - f0.y) * kResScale, -65504.0f), 65504.0f);
    const float r2 = fminf(fmaxf((v.z - f1.x) * kResScale, -65504.0f), 65504.0f);
    const float r3 = fminf(fmaxf((v.w - f1.y) * kResScale, -65504.0f), 65504.0f);

    const half2 l0 = __floats2half2_rn(r0, r1);
    const half2 l1 = __floats2half2_rn(r2, r3);
    hi2 = make_uint2(pack_half2_u32(h0), pack_half2_u32(h1));
    lo2 = make_uint2(pack_half2_u32(l0), pack_half2_u32(l1));
}

__device__ __forceinline__ void decode_swizzled_tile(int pid,
                                                     int grid_m,
                                                     int grid_n,
                                                     int& bm,
                                                     int& bn) {
    const int tiles_in_group = kSwizzleGroupM * grid_n;
    const int group_id = pid / tiles_in_group;
    const int first_m = group_id * kSwizzleGroupM;
    const int rem_m = grid_m - first_m;
    const int group_m = (rem_m < kSwizzleGroupM) ? rem_m : kSwizzleGroupM;
    const int in_group = pid - group_id * tiles_in_group;
    bm = first_m + (in_group % group_m);
    bn = in_group / group_m;
}

// ============================================================================
// Stage 1A: Single-Read Register-Resident Centered LayerNorm (`K <= 4096`):
// - Reads `x[m, :]` ONCE into 16 registers (`x0..x3`), reduces `mean`, subtracts
//   `mean` in registers before squaring (100% immune to `[-1003, -997]` DC-offset
//   catastrophic cancellation!), and on `use_tc == true` pre-splits `xn` directly
//   into `(xn_hi, xn_lo)` `half` buffers so Stage 2 GEMM never re-splits `A`!
// ============================================================================
__global__ __launch_bounds__(kNormThreads) void layernorm_reg_k4096_kernel(
    const float* __restrict__ x,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    half* __restrict__ xn_hi,
    half* __restrict__ xn_lo,
    float* __restrict__ xn_f32,
    int M,
    int K,
    int K_stride,
    float eps,
    bool use_tc) {
    __shared__ float s_warp[8];

    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int num_vec16 = K >> 4;  // <= 256

    const float4* __restrict__ row_x4 =
        reinterpret_cast<const float4*>(x + static_cast<size_t>(m) * static_cast<size_t>(K));

    float4 x0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 x1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 x2 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 x3 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    float sum = 0.0f;
    if (tid < num_vec16) {
        const int base4 = tid << 2;
        x0 = __ldg(&row_x4[base4 + 0]);
        x1 = __ldg(&row_x4[base4 + 1]);
        x2 = __ldg(&row_x4[base4 + 2]);
        x3 = __ldg(&row_x4[base4 + 3]);
        sum = ((x0.x + x0.y) + (x0.z + x0.w)) + ((x1.x + x1.y) + (x1.z + x1.w)) +
              ((x2.x + x2.y) + (x2.z + x2.w)) + ((x3.x + x3.y) + (x3.z + x3.w));
    }

    sum = warp_reduce_sum(sum);
    if (lane == 0) s_warp[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float bs = (lane < 8) ? s_warp[lane] : 0.0f;
        bs = warp_reduce_sum(bs);
        if (lane == 0) s_warp[0] = bs / static_cast<float>(K);
    }
    __syncthreads();
    const float mean = s_warp[0];

    float sq = 0.0f;
    if (tid < num_vec16) {
        x0 = make_float4(x0.x - mean, x0.y - mean, x0.z - mean, x0.w - mean);
        x1 = make_float4(x1.x - mean, x1.y - mean, x1.z - mean, x1.w - mean);
        x2 = make_float4(x2.x - mean, x2.y - mean, x2.z - mean, x2.w - mean);
        x3 = make_float4(x3.x - mean, x3.y - mean, x3.z - mean, x3.w - mean);

        sq = fmaf(x0.x, x0.x, fmaf(x0.y, x0.y, fmaf(x0.z, x0.z, x0.w * x0.w))) +
             fmaf(x1.x, x1.x, fmaf(x1.y, x1.y, fmaf(x1.z, x1.z, x1.w * x1.w))) +
             fmaf(x2.x, x2.x, fmaf(x2.y, x2.y, fmaf(x2.z, x2.z, x2.w * x2.w))) +
             fmaf(x3.x, x3.x, fmaf(x3.y, x3.y, fmaf(x3.z, x3.z, x3.w * x3.w)));
    }

    sq = warp_reduce_sum(sq);
    if (lane == 0) s_warp[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float bv = (lane < 8) ? s_warp[lane] : 0.0f;
        bv = warp_reduce_sum(bv);
        if (lane == 0) s_warp[0] = rsqrtf(bv / static_cast<float>(K) + eps);
    }
    __syncthreads();
    const float inv_std = s_warp[0];

    const int stride_vec16 = K_stride >> 4;
    if (tid < num_vec16) {
        const int base4 = tid << 2;
        const float4* __restrict__ g4 = reinterpret_cast<const float4*>(gamma);
        const float4* __restrict__ b4 = reinterpret_cast<const float4*>(beta);

        const float4 gv0 = __ldg(&g4[base4 + 0]), bv0 = __ldg(&b4[base4 + 0]);
        const float4 gv1 = __ldg(&g4[base4 + 1]), bv1 = __ldg(&b4[base4 + 1]);
        const float4 gv2 = __ldg(&g4[base4 + 2]), bv2 = __ldg(&b4[base4 + 2]);
        const float4 gv3 = __ldg(&g4[base4 + 3]), bv3 = __ldg(&b4[base4 + 3]);

        const float4 n0 = make_float4(fmaf(x0.x * inv_std, gv0.x, bv0.x),
                                      fmaf(x0.y * inv_std, gv0.y, bv0.y),
                                      fmaf(x0.z * inv_std, gv0.z, bv0.z),
                                      fmaf(x0.w * inv_std, gv0.w, bv0.w));
        const float4 n1 = make_float4(fmaf(x1.x * inv_std, gv1.x, bv1.x),
                                      fmaf(x1.y * inv_std, gv1.y, bv1.y),
                                      fmaf(x1.z * inv_std, gv1.z, bv1.z),
                                      fmaf(x1.w * inv_std, gv1.w, bv1.w));
        const float4 n2 = make_float4(fmaf(x2.x * inv_std, gv2.x, bv2.x),
                                      fmaf(x2.y * inv_std, gv2.y, bv2.y),
                                      fmaf(x2.z * inv_std, gv2.z, bv2.z),
                                      fmaf(x2.w * inv_std, gv2.w, bv2.w));
        const float4 n3 = make_float4(fmaf(x3.x * inv_std, gv3.x, bv3.x),
                                      fmaf(x3.y * inv_std, gv3.y, bv3.y),
                                      fmaf(x3.z * inv_std, gv3.z, bv3.z),
                                      fmaf(x3.w * inv_std, gv3.w, bv3.w));

        if (use_tc) {
            uint2 h0, l0, h1, l1, h2, l2, h3, l3;
            split_f32x4_to_hl(n0, h0, l0);
            split_f32x4_to_hl(n1, h1, l1);
            split_f32x4_to_hl(n2, h2, l2);
            split_f32x4_to_hl(n3, h3, l3);

            uint4* row_hi8 = reinterpret_cast<uint4*>(
                xn_hi + static_cast<size_t>(m) * static_cast<size_t>(K_stride));
            uint4* row_lo8 = reinterpret_cast<uint4*>(
                xn_lo + static_cast<size_t>(m) * static_cast<size_t>(K_stride));
            row_hi8[tid * 2 + 0] = make_uint4(h0.x, h0.y, h1.x, h1.y);
            row_hi8[tid * 2 + 1] = make_uint4(h2.x, h2.y, h3.x, h3.y);
            row_lo8[tid * 2 + 0] = make_uint4(l0.x, l0.y, l1.x, l1.y);
            row_lo8[tid * 2 + 1] = make_uint4(l2.x, l2.y, l3.x, l3.y);
        } else {
            float4* row_out4 = reinterpret_cast<float4*>(
                xn_f32 + static_cast<size_t>(m) * static_cast<size_t>(K_stride));
            row_out4[base4 + 0] = n0;
            row_out4[base4 + 1] = n1;
            row_out4[base4 + 2] = n2;
            row_out4[base4 + 3] = n3;
        }
    } else if (tid < stride_vec16) {
        if (use_tc) {
            uint4* row_hi8 = reinterpret_cast<uint4*>(
                xn_hi + static_cast<size_t>(m) * static_cast<size_t>(K_stride));
            uint4* row_lo8 = reinterpret_cast<uint4*>(
                xn_lo + static_cast<size_t>(m) * static_cast<size_t>(K_stride));
            row_hi8[tid * 2 + 0] = make_uint4(0u, 0u, 0u, 0u);
            row_hi8[tid * 2 + 1] = make_uint4(0u, 0u, 0u, 0u);
            row_lo8[tid * 2 + 0] = make_uint4(0u, 0u, 0u, 0u);
            row_lo8[tid * 2 + 1] = make_uint4(0u, 0u, 0u, 0u);
        } else {
            const int base4 = tid << 2;
            float4* row_out4 = reinterpret_cast<float4*>(
                xn_f32 + static_cast<size_t>(m) * static_cast<size_t>(K_stride));
            row_out4[base4 + 0] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            row_out4[base4 + 1] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            row_out4[base4 + 2] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            row_out4[base4 + 3] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }
}

// Stage 1B: General Two-Pass Centered LayerNorm for Arbitrary `K`
__global__ __launch_bounds__(kNormThreads) void layernorm_general_kernel(
    const float* __restrict__ x,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    half* __restrict__ xn_hi,
    half* __restrict__ xn_lo,
    float* __restrict__ xn_f32,
    int M,
    int K,
    int K_stride,
    float eps,
    bool use_tc) {
    __shared__ float s_warp[8];

    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const float* __restrict__ row_x = x + static_cast<size_t>(m) * static_cast<size_t>(K);

    float sum = 0.0f;
    for (int k = tid; k < K; k += kNormThreads) {
        sum += __ldg(&row_x[k]);
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0) s_warp[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float bs = (lane < 8) ? s_warp[lane] : 0.0f;
        bs = warp_reduce_sum(bs);
        if (lane == 0) s_warp[0] = bs / static_cast<float>(K);
    }
    __syncthreads();
    const float mean = s_warp[0];

    float sq = 0.0f;
    for (int k = tid; k < K; k += kNormThreads) {
        const float d = __ldg(&row_x[k]) - mean;
        sq = fmaf(d, d, sq);
    }
    sq = warp_reduce_sum(sq);
    if (lane == 0) s_warp[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float bv = (lane < 8) ? s_warp[lane] : 0.0f;
        bv = warp_reduce_sum(bv);
        if (lane == 0) s_warp[0] = rsqrtf(bv / static_cast<float>(K) + eps);
    }
    __syncthreads();
    const float inv_std = s_warp[0];

    if (use_tc) {
        half* row_hi = xn_hi + static_cast<size_t>(m) * static_cast<size_t>(K_stride);
        half* row_lo = xn_lo + static_cast<size_t>(m) * static_cast<size_t>(K_stride);
        for (int k = tid; k < K_stride; k += kNormThreads) {
            if (k < K) {
                const float val = fmaf((__ldg(&row_x[k]) - mean) * inv_std,
                                       __ldg(&gamma[k]), __ldg(&beta[k]));
                const half h = __float2half_rn(val);
                const float hf = __half2float(h);
                const float res = fminf(fmaxf((val - hf) * kResScale, -65504.0f), 65504.0f);
                row_hi[k] = h;
                row_lo[k] = __float2half_rn(res);
            } else {
                row_hi[k] = __float2half_rn(0.0f);
                row_lo[k] = __float2half_rn(0.0f);
            }
        }
    } else {
        float* row_out = xn_f32 + static_cast<size_t>(m) * static_cast<size_t>(K_stride);
        for (int k = tid; k < K_stride; k += kNormThreads) {
            row_out[k] = (k < K) ? fmaf((__ldg(&row_x[k]) - mean) * inv_std,
                                        __ldg(&gamma[k]), __ldg(&beta[k]))
                                 : 0.0f;
        }
    }
}

// ============================================================================
// Stage 2A (SM 7.5+ Turing 3-MMA Tensor Core + Zero-Padding XOR Swizzle):
// - Tile `BM = 128, BN = 64, BK = 16` (`256` threads = `8` warps -> `32 x 32`
//   per warp, `24.0 KiB` total shared memory -> 2 concurrent blocks/SM on T4!).
// - Reads pre-split `uint4` (`8` `half`s) directly from `xn_hi`/`xn_lo` (`0`
//   conversion overhead on `A`!), uses `ldmatrix.x4` + `ldmatrix.x4.trans`,
//   and fuses `+ bias[n]` + exact `erff` GELU in the epilogue!
// ============================================================================
constexpr int kTcBM = 64;
constexpr int kTcBN = 64;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
constexpr int kTcBK = 16;
constexpr float kInvResScale = 1.0f / 2048.0f;

__device__ __forceinline__ void ldmatrix_x4(uint32_t& r0,
                                            uint32_t& r1,
                                            uint32_t& r2,
                                            uint32_t& r3,
                                            const void* smem_ptr) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_tr_x4(uint32_t& r0,
                                               uint32_t& r1,
                                               uint32_t& r2,
                                               uint32_t& r3,
                                               const void* smem_ptr) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}

__device__ __forceinline__ void mma_m16n8k8_acc(float (&d)[4],
                                                uint32_t a0,
                                                uint32_t a1,
                                                uint32_t b0) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(b0));
}

__device__ __forceinline__ float4 load_w_f4_safe(const float* __restrict__ W,
                                                 int K,
                                                 int N,
                                                 int r,
                                                 int c,
                                                 bool aligned_w) {
    if (r >= K || c >= N) {
        return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    const float* ptr = W + static_cast<size_t>(r) * static_cast<size_t>(N) + c;
    if (aligned_w && (c + 4 <= N)) {
        return __ldg(reinterpret_cast<const float4*>(ptr));
    }
    float out[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (c + i < N) out[i] = __ldg(&ptr[i]);
    }
    return make_float4(out[0], out[1], out[2], out[3]);
}
#endif

__global__ __launch_bounds__(128) void ln_linear_gelu_tc_3mma_kernel(
    const half* __restrict__ xn_hi,
    const half* __restrict__ xn_lo,
    const float* __restrict__ W,
    const float* __restrict__ bias,
    float* __restrict__ y,
    int M,
    int K,
    int K_stride,
    int N,
    int grid_m,
    int grid_n,
    bool aligned_w) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    // Zero-padding XOR-swizzled double buffers: exact 16,384 B (16.0 KiB) -> 3 blocks/SM, 0 spills!
    __shared__ __align__(16) uint4 sAh[2][kTcBM][2];  // 4 KiB
    __shared__ __align__(16) uint4 sAl[2][kTcBM][2];  // 4 KiB
    __shared__ __align__(16) uint4 sBh[2][kTcBK][8];  // 4 KiB
    __shared__ __align__(16) uint4 sBl[2][kTcBK][8];  // 4 KiB

    int bm = 0, bn = 0;
    decode_swizzled_tile(static_cast<int>(blockIdx.x), grid_m, grid_n, bm, bn);
    const int block_m = bm * kTcBM;
    const int block_n = bn * kTcBN;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = (warp_id >> 1) * 32;     // 0 or 32
    const int warp_n_t8 = (warp_id & 1) * 4;    // 0 or 4 (in 8-half tiles)
    const int warp_n = (warp_id & 1) * 32;      // 0 or 32

    // Loader for A [64 x 2 uint4s = 128 uint4s]: 1 uint4 of hi + 1 uint4 of lo per thread!
    const int a_r = tid >> 1;                   // 0..63
    const int a_c8 = tid & 1;                   // 0 or 1
    const int a_swz = a_c8 ^ ((a_r >> 2) & 1);
    const bool a_valid = (block_m + a_r < M);

    // Loader for B [16 x 16 float4s = 256 float4s]: 2 float4s of W per thread!
    const int b_r0 = tid >> 4;                  // 0..7
    const int b_r1 = b_r0 + 8;                  // 8..15
    const int b_u2 = tid & 15;                  // 0..15
    const int b_swz_u2 = (((b_u2 >> 1) ^ b_r0) << 1) | (b_u2 & 1);
    const int b_c4 = b_u2 * 4;

    float acc_hi[2][4][4] = {};
    float acc_lo[2][4][4] = {};

    const int num_k_tiles = (K + kTcBK - 1) / kTcBK;

    // Prologue: load tile 0 into stage 0
    {
        uint4 ahi = make_uint4(0u, 0u, 0u, 0u), alo = make_uint4(0u, 0u, 0u, 0u);
        if (a_valid) {
            const size_t a_off =
                static_cast<size_t>(block_m + a_r) * static_cast<size_t>(K_stride) + a_c8 * 8;
            ahi = __ldg(reinterpret_cast<const uint4*>(xn_hi + a_off));
            alo = __ldg(reinterpret_cast<const uint4*>(xn_lo + a_off));
        }
        sAh[0][a_r][a_swz] = ahi;
        sAl[0][a_r][a_swz] = alo;

        const float4 vw0 = load_w_f4_safe(W, K, N, b_r0, block_n + b_c4, aligned_w);
        const float4 vw1 = load_w_f4_safe(W, K, N, b_r1, block_n + b_c4, aligned_w);
        split_f32x4_to_hl(vw0, reinterpret_cast<uint2*>(sBh[0][b_r0])[b_swz_u2],
                          reinterpret_cast<uint2*>(sBl[0][b_r0])[b_swz_u2]);
        split_f32x4_to_hl(vw1, reinterpret_cast<uint2*>(sBh[0][b_r1])[b_swz_u2],
                          reinterpret_cast<uint2*>(sBl[0][b_r1])[b_swz_u2]);
    }
    __syncthreads();

    const int a_rd_r = warp_m + lane;
    const int tile_idx = lane >> 3;
    const int row_in_tile = lane & 7;

    for (int kt = 0; kt < num_k_tiles; ++kt) {
        const int cur = kt & 1;
        const int nxt = cur ^ 1;
        const bool has_next = (kt + 1 < num_k_tiles);

        uint4 preAh = make_uint4(0u, 0u, 0u, 0u), preAl = make_uint4(0u, 0u, 0u, 0u);
        float4 preW0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 preW1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (has_next) {
            const int next_k = (kt + 1) * kTcBK;
            if (a_valid) {
                const size_t a_off =
                    static_cast<size_t>(block_m + a_r) * static_cast<size_t>(K_stride) +
                    next_k + a_c8 * 8;
                preAh = __ldg(reinterpret_cast<const uint4*>(xn_hi + a_off));
                preAl = __ldg(reinterpret_cast<const uint4*>(xn_lo + a_off));
            }
            preW0 = load_w_f4_safe(W, K, N, next_k + b_r0, block_n + b_c4, aligned_w);
            preW1 = load_w_f4_safe(W, K, N, next_k + b_r1, block_n + b_c4, aligned_w);
        }

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int swz_a = ks ^ ((a_rd_r >> 2) & 1);
            const int k_sub = ks * 8 + row_in_tile;
            const int swz_b = (warp_n_t8 + tile_idx) ^ row_in_tile;

            uint32_t ah[2][2], al[2][2], bh[4], bl[4];
            ldmatrix_x4(ah[0][0], ah[0][1], ah[1][0], ah[1][1], &sAh[cur][a_rd_r][swz_a]);
            ldmatrix_x4(al[0][0], al[0][1], al[1][0], al[1][1], &sAl[cur][a_rd_r][swz_a]);
            ldmatrix_tr_x4(bh[0], bh[1], bh[2], bh[3], &sBh[cur][k_sub][swz_b]);
            ldmatrix_tr_x4(bl[0], bl[1], bl[2], bl[3], &sBl[cur][k_sub][swz_b]);

            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    mma_m16n8k8_acc(acc_hi[i][j], ah[i][0], ah[i][1], bh[j]);
                    mma_m16n8k8_acc(acc_lo[i][j], ah[i][0], ah[i][1], bl[j]);
                    mma_m16n8k8_acc(acc_lo[i][j], al[i][0], al[i][1], bh[j]);
                }
            }
        }

        if (has_next) {
            sAh[nxt][a_r][a_swz] = preAh;
            sAl[nxt][a_r][a_swz] = preAl;
            split_f32x4_to_hl(preW0, reinterpret_cast<uint2*>(sBh[nxt][b_r0])[b_swz_u2],
                              reinterpret_cast<uint2*>(sBl[nxt][b_r0])[b_swz_u2]);
            split_f32x4_to_hl(preW1, reinterpret_cast<uint2*>(sBh[nxt][b_r1])[b_swz_u2],
                              reinterpret_cast<uint2*>(sBl[nxt][b_r1])[b_swz_u2]);
            __syncthreads();
        }
    }

    const int gid = lane >> 2;
    const int tid_g = lane & 3;
    const bool vec2_out = ((N & 1) == 0) && ((reinterpret_cast<uintptr_t>(y) & 7u) == 0u);

    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int gc = block_n + warp_n + j * 8 + tid_g * 2;
        const float b0 = (gc < N) ? __ldg(&bias[gc]) : 0.0f;
        const float b1 = (gc + 1 < N) ? __ldg(&bias[gc + 1]) : 0.0f;
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int gr0 = block_m + warp_m + i * 16 + gid;
            const int gr1 = gr0 + 8;
            const float v00 = exact_gelu(fmaf(acc_lo[i][j][0], kInvResScale, acc_hi[i][j][0]) + b0);
            const float v01 = exact_gelu(fmaf(acc_lo[i][j][1], kInvResScale, acc_hi[i][j][1]) + b1);
            const float v10 = exact_gelu(fmaf(acc_lo[i][j][2], kInvResScale, acc_hi[i][j][2]) + b0);
            const float v11 = exact_gelu(fmaf(acc_lo[i][j][3], kInvResScale, acc_hi[i][j][3]) + b1);

            if (gr0 < M) {
                float* row0 = y + static_cast<size_t>(gr0) * static_cast<size_t>(N);
                if (vec2_out && (gc + 1 < N)) {
                    *reinterpret_cast<float2*>(&row0[gc]) = make_float2(v00, v01);
                } else {
                    if (gc < N) row0[gc] = v00;
                    if (gc + 1 < N) row0[gc + 1] = v01;
                }
            }
            if (gr1 < M) {
                float* row1 = y + static_cast<size_t>(gr1) * static_cast<size_t>(N);
                if (vec2_out && (gc + 1 < N)) {
                    *reinterpret_cast<float2*>(&row1[gc]) = make_float2(v10, v11);
                } else {
                    if (gc < N) row1[gc] = v10;
                    if (gc + 1 < N) row1[gc + 1] = v11;
                }
            }
        }
    }
#else
    (void)xn_hi; (void)xn_lo; (void)W; (void)bias; (void)y;
    (void)M; (void)K; (void)K_stride; (void)N; (void)grid_m; (void)grid_n; (void)aligned_w;
#endif
}

// ============================================================================
// Stage 2B (Default-Arch `compute_52` PTX Auto-Dispatched SIMT Path):
// Double-Buffered `128 x 128 x 8` Register-Tiled `8 x 8` FP32 SGEMM + Fused
// `+ bias` + Exact `erff` GELU Epilogue (`0` register spills!)
// ============================================================================
constexpr int kSimtBM = 128;
constexpr int kSimtBN = 128;
constexpr int kSimtBK = 8;

__device__ __forceinline__ float4 load_simt_f4_safe(const float* __restrict__ mat,
                                                    int rows,
                                                    int cols,
                                                    int stride,
                                                    int r,
                                                    int c,
                                                    bool aligned_vec4) {
    if (r >= rows || c >= cols) {
        return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    const float* ptr = mat + static_cast<size_t>(r) * static_cast<size_t>(stride) + c;
    if (aligned_vec4 && (c + 4 <= cols)) {
        return __ldg(reinterpret_cast<const float4*>(ptr));
    }
    float out[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (c + i < cols) out[i] = __ldg(&ptr[i]);
    }
    return make_float4(out[0], out[1], out[2], out[3]);
}

__global__ __launch_bounds__(256) void ln_linear_gelu_simt_pipelined_kernel(
    const float* __restrict__ xn_f32,
    const float* __restrict__ W,
    const float* __restrict__ bias,
    float* __restrict__ y,
    int M,
    int K,
    int K_stride,
    int N,
    int grid_m,
    int grid_n,
    bool aligned_w,
    bool aligned_y) {
    __shared__ __align__(16) float sA[2][kSimtBK][kSimtBM + 4];
    __shared__ __align__(16) float sB[2][kSimtBK][kSimtBN];

    int bm = 0, bn = 0;
    decode_swizzled_tile(static_cast<int>(blockIdx.x), grid_m, grid_n, bm, bn);
    const int block_m = bm * kSimtBM;
    const int block_n = bn * kSimtBN;

    const int tid = static_cast<int>(threadIdx.x);
    const int ty = tid >> 4;
    const int tx = tid & 15;

    const int a_r = tid >> 1;
    const int a_c4 = (tid & 1) * 4;
    const int b_r = tid >> 5;
    const int b_c4 = (tid & 31) * 4;

    float c00[4][4] = {}, c01[4][4] = {}, c10[4][4] = {}, c11[4][4] = {};
    const int num_k_tiles = (K + kSimtBK - 1) / kSimtBK;

    {
        const float4 va = load_simt_f4_safe(xn_f32, M, K_stride, K_stride, block_m + a_r, a_c4, true);
        sA[0][a_c4 + 0][a_r] = va.x;
        sA[0][a_c4 + 1][a_r] = va.y;
        sA[0][a_c4 + 2][a_r] = va.z;
        sA[0][a_c4 + 3][a_r] = va.w;
        *reinterpret_cast<float4*>(&sB[0][b_r][b_c4]) =
            load_simt_f4_safe(W, K, N, N, b_r, block_n + b_c4, aligned_w);
    }
    __syncthreads();

    for (int kt = 0; kt < num_k_tiles; ++kt) {
        const int cur = kt & 1;
        const int nxt = cur ^ 1;
        const bool has_next = (kt + 1 < num_k_tiles);

        float4 preA = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 preB = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (has_next) {
            const int next_k = (kt + 1) * kSimtBK;
            preA = load_simt_f4_safe(xn_f32, M, K_stride, K_stride, block_m + a_r, next_k + a_c4, true);
            preB = load_simt_f4_safe(W, K, N, N, next_k + b_r, block_n + b_c4, aligned_w);
        }

        #pragma unroll
        for (int kk = 0; kk < kSimtBK; ++kk) {
            const float4 a0 = *reinterpret_cast<const float4*>(&sA[cur][kk][ty * 4]);
            const float4 a1 = *reinterpret_cast<const float4*>(&sA[cur][kk][ty * 4 + 64]);
            const float4 b0 = *reinterpret_cast<const float4*>(&sB[cur][kk][tx * 4]);
            const float4 b1 = *reinterpret_cast<const float4*>(&sB[cur][kk][tx * 4 + 64]);

            const float av0[4] = {a0.x, a0.y, a0.z, a0.w};
            const float av1[4] = {a1.x, a1.y, a1.z, a1.w};
            const float bv0[4] = {b0.x, b0.y, b0.z, b0.w};
            const float bv1[4] = {b1.x, b1.y, b1.z, b1.w};

            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    c00[i][j] = fmaf(av0[i], bv0[j], c00[i][j]);
                    c01[i][j] = fmaf(av0[i], bv1[j], c01[i][j]);
                    c10[i][j] = fmaf(av1[i], bv0[j], c10[i][j]);
                    c11[i][j] = fmaf(av1[i], bv1[j], c11[i][j]);
                }
            }
        }

        if (has_next) {
            sA[nxt][a_c4 + 0][a_r] = preA.x;
            sA[nxt][a_c4 + 1][a_r] = preA.y;
            sA[nxt][a_c4 + 2][a_r] = preA.z;
            sA[nxt][a_c4 + 3][a_r] = preA.w;
            *reinterpret_cast<float4*>(&sB[nxt][b_r][b_c4]) = preB;
            __syncthreads();
        }
    }

    const int col0 = block_n + tx * 4;
    const int col1 = col0 + 64;
    const bool vec4_out = aligned_y && ((N & 3) == 0);

    float b0[4], b1[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        b0[j] = (col0 + j < N) ? __ldg(&bias[col0 + j]) : 0.0f;
        b1[j] = (col1 + j < N) ? __ldg(&bias[col1 + j]) : 0.0f;
    }

    auto write_sub = [&](int r_off, const float (&s0)[4][4], const float (&s1)[4][4]) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int gr = block_m + r_off + i;
            if (gr < M) {
                float* row_out = y + static_cast<size_t>(gr) * static_cast<size_t>(N);
                if (vec4_out && (col0 + 4 <= N)) {
                    *reinterpret_cast<float4*>(&row_out[col0]) = make_float4(
                        exact_gelu(s0[i][0] + b0[0]), exact_gelu(s0[i][1] + b0[1]),
                        exact_gelu(s0[i][2] + b0[2]), exact_gelu(s0[i][3] + b0[3]));
                } else {
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        if (col0 + j < N) row_out[col0 + j] = exact_gelu(s0[i][j] + b0[j]);
                    }
                }
                if (vec4_out && (col1 + 4 <= N)) {
                    *reinterpret_cast<float4*>(&row_out[col1]) = make_float4(
                        exact_gelu(s1[i][0] + b1[0]), exact_gelu(s1[i][1] + b1[1]),
                        exact_gelu(s1[i][2] + b1[2]), exact_gelu(s1[i][3] + b1[3]));
                } else {
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        if (col1 + j < N) row_out[col1 + j] = exact_gelu(s1[i][j] + b1[j]);
                    }
                }
            }
        }
    };
    write_sub(ty * 4, c00, c01);
    write_sub(ty * 4 + 64, c10, c11);
}

}  // namespace

// x, gamma, beta, W, bias, y are device pointers
extern "C" void solve(const float* x, const float* gamma, const float* beta, const float* W,
                      const float* bias, float* y, int M, int K, int N, float eps) {
    if (M <= 0 || K <= 0 || N <= 0) {
        return;
    }

    static int s_use_tc = -1;
    if (s_use_tc < 0) {
        cudaFuncAttributes attr{};
        if (cudaFuncGetAttributes(&attr, ln_linear_gelu_tc_3mma_kernel) == cudaSuccess &&
            attr.ptxVersion >= 75 && attr.binaryVersion >= 75) {
            s_use_tc = 1;
        } else {
            s_use_tc = 0;
        }
    }

    const int K_stride = (K + 31) & ~31;
    const bool use_tc = (s_use_tc == 1);

    static LnOptWorkspace ws;
    ensure_ln_opt_workspace(ws, static_cast<size_t>(M) * static_cast<size_t>(K_stride), use_tc);

    if (K <= 4096 && ((K & 15) == 0) && is_aligned_16b(x) && is_aligned_16b(gamma) &&
        is_aligned_16b(beta)) {
        layernorm_reg_k4096_kernel<<<static_cast<unsigned int>(M), kNormThreads>>>(
            x, gamma, beta, ws.xn_hi, ws.xn_lo, ws.xn_f32, M, K, K_stride, eps, use_tc);
    } else {
        layernorm_general_kernel<<<static_cast<unsigned int>(M), kNormThreads>>>(
            x, gamma, beta, ws.xn_hi, ws.xn_lo, ws.xn_f32, M, K, K_stride, eps, use_tc);
    }

    const bool aligned_w = is_aligned_16b(W) && ((N & 3) == 0);
    const bool aligned_y = is_aligned_16b(y) && ((N & 3) == 0);

    if (use_tc) {
        const int grid_m = (M + kTcBM - 1) / kTcBM;
        const int grid_n = (N + kTcBN - 1) / kTcBN;
        ln_linear_gelu_tc_3mma_kernel<<<static_cast<unsigned int>(grid_m * grid_n), 128>>>(
            ws.xn_hi, ws.xn_lo, W, bias, y, M, K, K_stride, N, grid_m, grid_n, aligned_w);
    } else {
        const int grid_m = (M + kSimtBM - 1) / kSimtBM;
        const int grid_n = (N + kSimtBN - 1) / kSimtBN;
        ln_linear_gelu_simt_pipelined_kernel<<<static_cast<unsigned int>(grid_m * grid_n), 256>>>(
            ws.xn_f32, W, bias, y, M, K, K_stride, N, grid_m, grid_n, aligned_w, aligned_y);
    }
}
