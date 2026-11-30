// Diffusion Transformer Block — Fused Dual-Path CUDA Optimization
//
// End-to-end fused 8-launch pipeline with zero transpose kernels, zero materialized
// [B*H, S, S] attention matrix, lifetime-multiplexed workspace, and automatic
// runtime dispatch via cudaFuncGetAttributes between:
//   - SM 7.5+ Tensor Core Path:
//       * 2048x-scaled 3-MMA software-pipelined NT-GEMMs using non-transposed
//         ldmatrix.x4 on BOTH A [M, K] and B [N, K] (30.0 KiB smem -> 2 blocks/SM)
//       * 2048x-scaled 3-MMA FlashAttention (BM=64, BN=64, DH=64) with online
//         4-lane quad softmax and direct interleaved [B*S, 512] output write
//   - Default PTX (compute_52 JIT) Double-Buffered SIMT Path:
//       * Double-buffered 8x8 register-blocked NT-GEMMs (BM=128, BN=128, BK=8)
//       * Online-softmax FlashAttention (BM=32, BN=32, DH=64) in registers + smem
//
// Fused Epilogues eliminate 5 standalone elementwise/transpose passes:
//   1. silu_adaln_proj_kernel: reads W_ada [3072, 512] ONCE across all batch samples
//   2. fused_ln_modulate_kernel: single-pass register-cached LayerNorm + (1+scale)+shift
//   3. QKV NT-GEMM epilogue: writes directly to head-major Q, K, V [B*8, S, 64]
//   4. FlashAttention epilogue: writes directly to token-major [B*S, 512]
//   5. W_o NT-GEMM epilogue: fuses x1 = x + gate_msa * (attn @ W_o^T + b_o)
//   6. FC1 NT-GEMM epilogue: fuses tanh-approximated GELU in registers
//   7. FC2 NT-GEMM epilogue: fuses output = x1 + gate_mlp * (fc1 @ W_fc2^T + b_fc2)

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>

namespace {

constexpr int kD = 512;
constexpr int kH = 8;
constexpr int kDH = 64;
constexpr int kMLP = 2048;
constexpr float kEps = 1e-6f;
constexpr float kAttnScale = 0.125f;   // 1 / sqrt(64)
constexpr float kLoScale = 2048.0f;
constexpr float kInvLoScale = 1.0f / 2048.0f;

// Packed weight offsets
constexpr int kOffWAda = 0;
constexpr int kOffBAda = kOffWAda + 6 * kD * kD;        // 1,572,864
constexpr int kOffWQkv = kOffBAda + 6 * kD;             // 1,575,936
constexpr int kOffBQkv = kOffWQkv + 3 * kD * kD;        // 2,362,368
constexpr int kOffWO   = kOffBQkv + 3 * kD;             // 2,363,904
constexpr int kOffBO   = kOffWO + kD * kD;              // 2,626,048
constexpr int kOffWFc1 = kOffBO + kD;                   // 2,626,560
constexpr int kOffBFc1 = kOffWFc1 + kMLP * kD;          // 3,675,136
constexpr int kOffWFc2 = kOffBFc1 + kMLP;               // 3,677,184
constexpr int kOffBFc2 = kOffWFc2 + kD * kMLP;          // 4,725,760
constexpr int kTotalWeights = kOffBFc2 + kD;            // 4,726,272

enum EpilogueMode : int {
    kEpiQKVHeadMajor = 0,
    kEpiGatedRes     = 1,
    kEpiGeluTanh     = 2
};

__device__ __forceinline__ float gelu_tanh_fn(float z) {
    const float z3 = z * z * z;
    const float inner = 0.7978845608028654f * (z + 0.044715f * z3);
    return 0.5f * z * (1.0f + tanhf(inner));
}

__device__ __forceinline__ void swizzle_tile_2d(
    int block_idx,
    int grid_m,
    int grid_n,
    int& tile_m,
    int& tile_n) {
    constexpr int kGroupM = 8;
    const int blocks_per_group = kGroupM * grid_n;
    const int group_id = block_idx / blocks_per_group;
    const int first_m = group_id * kGroupM;
    const int group_m = min(grid_m - first_m, kGroupM);
    const int in_group = block_idx % blocks_per_group;
    tile_m = first_m + (in_group % group_m);
    tile_n = in_group / group_m;
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
__device__ __forceinline__ uint32_t smem_u32addr(const void* smem_ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0,
    uint32_t& r1,
    uint32_t& r2,
    uint32_t& r3,
    uint32_t addr) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x4_trans(
    uint32_t& r0,
    uint32_t& r1,
    uint32_t& r2,
    uint32_t& r3,
    uint32_t addr) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr));
}

__device__ __forceinline__ void mma_m16n8k16_f32(
    float& d0,
    float& d1,
    float& d2,
    float& d3,
    uint32_t a0,
    uint32_t a1,
    uint32_t a2,
    uint32_t a3,
    uint32_t b0,
    uint32_t b1) {
#if __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%7, %8}, {%9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(b0), "r"(a2), "r"(a3), "r"(b1));
#endif
}

__device__ __forceinline__ void pack_f32x4_to_hi_lo_2048(
    const float4& v,
    uint32_t& hi01,
    uint32_t& hi23,
    uint32_t& lo01,
    uint32_t& lo23) {
    const half h0 = __float2half_rn(v.x);
    const half h1 = __float2half_rn(v.y);
    const half h2 = __float2half_rn(v.z);
    const half h3 = __float2half_rn(v.w);

    const half l0 = __float2half_rn((v.x - __half2float(h0)) * kLoScale);
    const half l1 = __float2half_rn((v.y - __half2float(h1)) * kLoScale);
    const half l2 = __float2half_rn((v.z - __half2float(h2)) * kLoScale);
    const half l3 = __float2half_rn((v.w - __half2float(h3)) * kLoScale);

    const half2 hh01 = __halves2half2(h0, h1);
    const half2 hh23 = __halves2half2(h2, h3);
    const half2 ll01 = __halves2half2(l0, l1);
    const half2 ll23 = __halves2half2(l2, l3);

    hi01 = reinterpret_cast<const uint32_t&>(hh01);
    hi23 = reinterpret_cast<const uint32_t&>(hh23);
    lo01 = reinterpret_cast<const uint32_t&>(ll01);
    lo23 = reinterpret_cast<const uint32_t&>(ll23);
}
#endif

// ============================================================================
// Kernel 1: Fused SiLU(c) + adaLN Projection (mod = SiLU(c) @ W_ada^T + b_ada)
// Reads W_ada [3072, 512] (6.29 MB) ONCE across all batch_size <= 16 samples!
// Grid: 384 blocks (8 warps/block -> 1 warp per output column n in [0, 3072)).
// ============================================================================
__global__ __launch_bounds__(256) void silu_adaln_proj_kernel(
    const float* __restrict__ c,
    const float* __restrict__ W_ada,
    const float* __restrict__ b_ada,
    float* __restrict__ mod,
    int batch_size) {
    alignas(16) __shared__ float s_csilu[16][kD];

    const int tid = threadIdx.x;
    const int total_c = batch_size * kD;
    for (int idx = tid; idx < total_c; idx += 256) {
        const float v = __ldg(&c[idx]);
        s_csilu[0][idx] = v / (1.0f + __expf(-v));
    }
    __syncthreads();

    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int n = blockIdx.x * 8 + warp_id;  // 0..3071

    const float* w_row = W_ada + static_cast<size_t>(n) * kD;
    const float4 w0 = __ldg(reinterpret_cast<const float4*>(w_row + 0 * 128 + lane * 4));
    const float4 w1 = __ldg(reinterpret_cast<const float4*>(w_row + 1 * 128 + lane * 4));
    const float4 w2 = __ldg(reinterpret_cast<const float4*>(w_row + 2 * 128 + lane * 4));
    const float4 w3 = __ldg(reinterpret_cast<const float4*>(w_row + 3 * 128 + lane * 4));
    const float bias = (lane == 0) ? __ldg(&b_ada[n]) : 0.0f;

    for (int b = 0; b < batch_size; ++b) {
        const float4 c0 = *reinterpret_cast<const float4*>(&s_csilu[b][0 * 128 + lane * 4]);
        const float4 c1 = *reinterpret_cast<const float4*>(&s_csilu[b][1 * 128 + lane * 4]);
        const float4 c2 = *reinterpret_cast<const float4*>(&s_csilu[b][2 * 128 + lane * 4]);
        const float4 c3 = *reinterpret_cast<const float4*>(&s_csilu[b][3 * 128 + lane * 4]);

        float sum = 0.0f;
        sum = fmaf(w0.x, c0.x, sum); sum = fmaf(w0.y, c0.y, sum);
        sum = fmaf(w0.z, c0.z, sum); sum = fmaf(w0.w, c0.w, sum);
        sum = fmaf(w1.x, c1.x, sum); sum = fmaf(w1.y, c1.y, sum);
        sum = fmaf(w1.z, c1.z, sum); sum = fmaf(w1.w, c1.w, sum);
        sum = fmaf(w2.x, c2.x, sum); sum = fmaf(w2.y, c2.y, sum);
        sum = fmaf(w2.z, c2.z, sum); sum = fmaf(w2.w, c2.w, sum);
        sum = fmaf(w3.x, c3.x, sum); sum = fmaf(w3.y, c3.y, sum);
        sum = fmaf(w3.z, c3.z, sum); sum = fmaf(w3.w, c3.w, sum);

        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            sum += __shfl_xor_sync(0xffffffffu, sum, mask);
        }
        if (lane == 0) {
            mod[static_cast<size_t>(b) * (6 * kD) + n] = sum + bias;
        }
    }
}

// ============================================================================
// Kernel 2: Single-Pass Register-Cached LayerNorm + adaLN Modulation
// Grid: M = batch_size * seq_len blocks, 128 threads/block (1 float4/thread).
// ============================================================================
__global__ __launch_bounds__(128) void fused_ln_modulate_kernel(
    const float* __restrict__ inp,
    const float* __restrict__ mod,
    float* __restrict__ out,
    int seq_len,
    int shift_slice,
    int scale_slice) {
    __shared__ float s_warp[4];
    __shared__ float s_scalar;

    const int m = blockIdx.x;
    const int b = m / seq_len;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const float* row_in = inp + static_cast<size_t>(m) * kD + tid * 4;
    float4 v;
    if ((reinterpret_cast<uintptr_t>(row_in) & 15u) == 0u) {
        v = __ldg(reinterpret_cast<const float4*>(row_in));
    } else {
        v.x = __ldg(&row_in[0]);
        v.y = __ldg(&row_in[1]);
        v.z = __ldg(&row_in[2]);
        v.w = __ldg(&row_in[3]);
    }

    float s1 = v.x + v.y + v.z + v.w;
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        s1 += __shfl_xor_sync(0xffffffffu, s1, mask);
    }
    if (lane == 0) s_warp[warp_id] = s1;
    __syncthreads();
    if (tid == 0) {
        s_scalar = (s_warp[0] + s_warp[1] + s_warp[2] + s_warp[3]) * (1.0f / 512.0f);
    }
    __syncthreads();
    const float mean = s_scalar;

    const float dx0 = v.x - mean;
    const float dx1 = v.y - mean;
    const float dx2 = v.z - mean;
    const float dx3 = v.w - mean;

    float s2 = dx0 * dx0 + dx1 * dx1 + dx2 * dx2 + dx3 * dx3;
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        s2 += __shfl_xor_sync(0xffffffffu, s2, mask);
    }
    if (lane == 0) s_warp[warp_id] = s2;
    __syncthreads();
    if (tid == 0) {
        s_scalar = rsqrtf((s_warp[0] + s_warp[1] + s_warp[2] + s_warp[3]) * (1.0f / 512.0f) + kEps);
    }
    __syncthreads();
    const float rstd = s_scalar;

    const float* mod_b = mod + static_cast<size_t>(b) * (6 * kD);
    const float4 shift = __ldg(reinterpret_cast<const float4*>(mod_b + shift_slice * kD + tid * 4));
    const float4 scale = __ldg(reinterpret_cast<const float4*>(mod_b + scale_slice * kD + tid * 4));

    float4 res;
    res.x = dx0 * rstd * (1.0f + scale.x) + shift.x;
    res.y = dx1 * rstd * (1.0f + scale.y) + shift.y;
    res.z = dx2 * rstd * (1.0f + scale.z) + shift.z;
    res.w = dx3 * rstd * (1.0f + scale.w) + shift.w;

    *reinterpret_cast<float4*>(out + static_cast<size_t>(m) * kD + tid * 4) = res;
}

// Shared epilogue store helper for pairs of adjacent columns (col, col + 1)
template <int Mode>
__device__ __forceinline__ void apply_epilogue_pair(
    float acc0,
    float acc1,
    int row,
    int col,
    int M,
    int N,
    int seq_len,
    const float* __restrict__ bias,
    const float* __restrict__ res_in,
    const float* __restrict__ gate_base,
    float* __restrict__ out) {
    const float b0 = __ldg(&bias[col]);
    const float b1 = __ldg(&bias[col + 1]);
    float v0 = acc0 + b0;
    float v1 = acc1 + b1;

    if (Mode == kEpiQKVHeadMajor) {
        const int b = row / seq_len;
        const int s = row % seq_len;
        const int qkv_part = col >> 9;          // 0 (Q), 1 (K), 2 (V)
        const int rem = col & 511;
        const int h = rem >> 6;                 // 0..7
        const int dh = rem & 63;                // 0..62 (even)
        float* dst_part = out + static_cast<size_t>(qkv_part) * M * kD;
        const size_t idx = (static_cast<size_t>(b * kH + h) * seq_len + s) * kDH + dh;
        *reinterpret_cast<float2*>(dst_part + idx) = make_float2(v0, v1);
    } else if (Mode == kEpiGeluTanh) {
        v0 = gelu_tanh_fn(v0);
        v1 = gelu_tanh_fn(v1);
        *reinterpret_cast<float2*>(out + static_cast<size_t>(row) * N + col) = make_float2(v0, v1);
    } else {
        // kEpiGatedRes: out[row, col] = res_in[row, col] + gate[b, col] * v
        const int b = row / seq_len;
        const float2 g = __ldg(reinterpret_cast<const float2*>(gate_base + static_cast<size_t>(b) * (6 * kD) + col));
        const float* r_ptr = res_in + static_cast<size_t>(row) * N + col;
        float r0, r1;
        if ((reinterpret_cast<uintptr_t>(r_ptr) & 7u) == 0u) {
            const float2 rv = __ldg(reinterpret_cast<const float2*>(r_ptr));
            r0 = rv.x;
            r1 = rv.y;
        } else {
            r0 = __ldg(&r_ptr[0]);
            r1 = __ldg(&r_ptr[1]);
        }
        const float o0 = fmaf(g.x, v0, r0);
        const float o1 = fmaf(g.y, v1, r1);
        float* o_ptr = out + static_cast<size_t>(row) * N + col;
        if ((reinterpret_cast<uintptr_t>(o_ptr) & 7u) == 0u) {
            *reinterpret_cast<float2*>(o_ptr) = make_float2(o0, o1);
        } else {
            o_ptr[0] = o0;
            o_ptr[1] = o1;
        }
    }
}

// ============================================================================
// Engine 1A (SM 7.5+ Tensor Core):
// Software-Pipelined 2048x-Scaled 3-MMA NT-GEMM (C = A[M, K] @ B[N, K]^T + bias)
// BM=128, BN=64, BK=32, 256 threads (8 warps), 30.0 KiB smem -> 2 blocks/SM!
// Both sA [128, 40] and sB [64, 40] use non-transposed ldmatrix.x4!
// ============================================================================
constexpr int kTcBM = 128;
constexpr int kTcBN = 64;

template <int Mode>
__global__ __launch_bounds__(256) void gemm_nt_tc_3mma_kernel(
    const float* __restrict__ A,
    const float* __restrict__ B,
    const float* __restrict__ bias,
    const float* __restrict__ res_in,
    const float* __restrict__ gate_base,
    float* __restrict__ C,
    int M,
    int N,
    int K,
    int seq_len,
    int grid_m,
    int grid_n) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    constexpr int kBK = 32;
    constexpr int kStride = kBK + 8;  // 40 halves = 80 bytes
    // sA_hi[128][40] + sA_lo[128][40] + sB_hi[64][40] + sB_lo[64][40] = 7,680 uint32s = 30,720 B
    alignas(16) __shared__ uint32_t smem_raw[7680];

    half (*sA_hi)[kStride] = reinterpret_cast<half (*)[kStride]>(smem_raw);
    half (*sA_lo)[kStride] = reinterpret_cast<half (*)[kStride]>(smem_raw + 2560);
    half (*sB_hi)[kStride] = reinterpret_cast<half (*)[kStride]>(smem_raw + 5120);
    half (*sB_lo)[kStride] = reinterpret_cast<half (*)[kStride]>(smem_raw + 6400);

    int tile_m = 0, tile_n = 0;
    swizzle_tile_2d(static_cast<int>(blockIdx.x), grid_m, grid_n, tile_m, tile_n);
    const int block_m = tile_m * kTcBM;
    const int block_n = tile_n * kTcBN;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = (warp_id >> 1) * 32;  // 0, 32, 64, 96
    const int warp_n = (warp_id & 1) * 32;   // 0 or 32

    // Load A [128, 32]: 256 threads -> 4 float4s/thread
    const int a_r_base = tid >> 3;     // 0..31
    const int a_col4 = (tid & 7) * 4;  // 0..28

    // Load B [64, 32]: 256 threads -> 2 float4s/thread
    const int b_n_base = tid >> 3;     // 0..31
    const int b_col4 = (tid & 7) * 4;  // 0..28

    float acc_hi[2][4][4];
    float acc_lo[2][4][4];
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                acc_hi[i][j][c] = 0.0f;
                acc_lo[i][j][c] = 0.0f;
            }
        }
    }

    const int num_k_tiles = K / kBK;
    float4 pre_a[4];
    float4 pre_b[2];

    // Prologue: load K-tile 0
    {
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int r = a_r_base + u * 32;
            const int gm = block_m + r;
            pre_a[u] = (gm < M)
                           ? __ldg(reinterpret_cast<const float4*>(A + static_cast<size_t>(gm) * K + a_col4))
                           : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        #pragma unroll
        for (int v = 0; v < 2; ++v) {
            const int bn = b_n_base + v * 32;
            const int gn = block_n + bn;
            pre_b[v] = __ldg(reinterpret_cast<const float4*>(B + static_cast<size_t>(gn) * K + b_col4));
        }

        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int r = a_r_base + u * 32;
            uint32_t h01, h23, l01, l23;
            pack_f32x4_to_hi_lo_2048(pre_a[u], h01, h23, l01, l23);
            *reinterpret_cast<uint2*>(&sA_hi[r][a_col4]) = make_uint2(h01, h23);
            *reinterpret_cast<uint2*>(&sA_lo[r][a_col4]) = make_uint2(l01, l23);
        }
        #pragma unroll
        for (int v = 0; v < 2; ++v) {
            const int bn = b_n_base + v * 32;
            uint32_t h01, h23, l01, l23;
            pack_f32x4_to_hi_lo_2048(pre_b[v], h01, h23, l01, l23);
            *reinterpret_cast<uint2*>(&sB_hi[bn][b_col4]) = make_uint2(h01, h23);
            *reinterpret_cast<uint2*>(&sB_lo[bn][b_col4]) = make_uint2(l01, l23);
        }
    }
    __syncthreads();

    for (int kt = 0; kt < num_k_tiles; ++kt) {
        const int next_kt = kt + 1;
        if (next_kt < num_k_tiles) {
            const int k_off = next_kt * kBK;
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int r = a_r_base + u * 32;
                const int gm = block_m + r;
                pre_a[u] = (gm < M)
                               ? __ldg(reinterpret_cast<const float4*>(
                                     A + static_cast<size_t>(gm) * K + k_off + a_col4))
                               : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
            #pragma unroll
            for (int v = 0; v < 2; ++v) {
                const int bn = b_n_base + v * 32;
                const int gn = block_n + bn;
                pre_b[v] = __ldg(reinterpret_cast<const float4*>(
                    B + static_cast<size_t>(gn) * K + k_off + b_col4));
            }
        }

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int k_sub = ks * 16;

            uint32_t ahi[2][4], alo[2][4];
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int ar = warp_m + i * 16 + (lane & 15);
                const int ac = k_sub + ((lane & 16) ? 8 : 0);
                ldmatrix_x4(ahi[i][0], ahi[i][1], ahi[i][2], ahi[i][3], smem_u32addr(&sA_hi[ar][ac]));
                ldmatrix_x4(alo[i][0], alo[i][1], alo[i][2], alo[i][3], smem_u32addr(&sA_lo[ar][ac]));
            }

            // Stream jp = 0..1 (each loading n16 x k16 = 8 regs instead of 16 regs!)
            #pragma unroll
            for (int jp = 0; jp < 2; ++jp) {
                const int bn = warp_n + jp * 16 + ((lane & 16) ? 8 : 0) + (lane & 7);
                const int bk = k_sub + ((lane & 8) ? 8 : 0);
                uint32_t bhi0, bhi1, bhi2, bhi3;
                uint32_t blo0, blo1, blo2, blo3;
                ldmatrix_x4(bhi0, bhi1, bhi2, bhi3, smem_u32addr(&sB_hi[bn][bk]));
                ldmatrix_x4(blo0, blo1, blo2, blo3, smem_u32addr(&sB_lo[bn][bk]));

                const int j0 = jp * 2;
                const int j1 = jp * 2 + 1;
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    mma_m16n8k16_f32(
                        acc_hi[i][j0][0], acc_hi[i][j0][1], acc_hi[i][j0][2], acc_hi[i][j0][3],
                        ahi[i][0], ahi[i][1], ahi[i][2], ahi[i][3],
                        bhi0, bhi1);
                    mma_m16n8k16_f32(
                        acc_lo[i][j0][0], acc_lo[i][j0][1], acc_lo[i][j0][2], acc_lo[i][j0][3],
                        ahi[i][0], ahi[i][1], ahi[i][2], ahi[i][3],
                        blo0, blo1);
                    mma_m16n8k16_f32(
                        acc_lo[i][j0][0], acc_lo[i][j0][1], acc_lo[i][j0][2], acc_lo[i][j0][3],
                        alo[i][0], alo[i][1], alo[i][2], alo[i][3],
                        bhi0, bhi1);

                    mma_m16n8k16_f32(
                        acc_hi[i][j1][0], acc_hi[i][j1][1], acc_hi[i][j1][2], acc_hi[i][j1][3],
                        ahi[i][0], ahi[i][1], ahi[i][2], ahi[i][3],
                        bhi2, bhi3);
                    mma_m16n8k16_f32(
                        acc_lo[i][j1][0], acc_lo[i][j1][1], acc_lo[i][j1][2], acc_lo[i][j1][3],
                        ahi[i][0], ahi[i][1], ahi[i][2], ahi[i][3],
                        blo2, blo3);
                    mma_m16n8k16_f32(
                        acc_lo[i][j1][0], acc_lo[i][j1][1], acc_lo[i][j1][2], acc_lo[i][j1][3],
                        alo[i][0], alo[i][1], alo[i][2], alo[i][3],
                        bhi2, bhi3);
                }
            }
        }

        if (next_kt < num_k_tiles) {
            __syncthreads();
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int r = a_r_base + u * 32;
                uint32_t h01, h23, l01, l23;
                pack_f32x4_to_hi_lo_2048(pre_a[u], h01, h23, l01, l23);
                *reinterpret_cast<uint2*>(&sA_hi[r][a_col4]) = make_uint2(h01, h23);
                *reinterpret_cast<uint2*>(&sA_lo[r][a_col4]) = make_uint2(l01, l23);
            }
            #pragma unroll
            for (int v = 0; v < 2; ++v) {
                const int bn = b_n_base + v * 32;
                uint32_t h01, h23, l01, l23;
                pack_f32x4_to_hi_lo_2048(pre_b[v], h01, h23, l01, l23);
                *reinterpret_cast<uint2*>(&sB_hi[bn][b_col4]) = make_uint2(h01, h23);
                *reinterpret_cast<uint2*>(&sB_lo[bn][b_col4]) = make_uint2(l01, l23);
            }
            __syncthreads();
        }
    }

    // Fold 2048x residual scale once after the K-loop
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                acc_hi[i][j][c] = fmaf(acc_lo[i][j][c], kInvLoScale, acc_hi[i][j][c]);
            }
        }
    }

    const int group_id = lane >> 2;
    const int tid_in_grp = lane & 3;
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int r0 = block_m + warp_m + i * 16 + group_id;
        const int r1 = r0 + 8;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int col = block_n + warp_n + j * 8 + tid_in_grp * 2;
            if (r0 < M) {
                apply_epilogue_pair<Mode>(
                    acc_hi[i][j][0], acc_hi[i][j][1],
                    r0, col, M, N, seq_len, bias, res_in, gate_base, C);
            }
            if (r1 < M) {
                apply_epilogue_pair<Mode>(
                    acc_hi[i][j][2], acc_hi[i][j][3],
                    r1, col, M, N, seq_len, bias, res_in, gate_base, C);
            }
        }
    }
#else
    (void)A; (void)B; (void)bias; (void)res_in; (void)gate_base;
    (void)C; (void)M; (void)N; (void)K; (void)seq_len; (void)grid_m; (void)grid_n;
#endif
}

// ============================================================================
// Engine 1B (Default PTX / Universal SIMT):
// Double-Buffered 8x8 Register-Blocked NT-GEMM (BM=128, BN=128, BK=8, 256 threads)
// ============================================================================
constexpr int kSimtBM = 128;
constexpr int kSimtBN = 128;
constexpr int kSimtBK = 8;

template <int Mode>
__global__ __launch_bounds__(256) void gemm_nt_simt_kernel(
    const float* __restrict__ A,
    const float* __restrict__ B,
    const float* __restrict__ bias,
    const float* __restrict__ res_in,
    const float* __restrict__ gate_base,
    float* __restrict__ C,
    int M,
    int N,
    int K,
    int seq_len,
    int grid_m,
    int grid_n) {
    alignas(16) __shared__ float sA[2][kSimtBK][kSimtBM + 4];
    alignas(16) __shared__ float sB[2][kSimtBK][kSimtBN + 4];

    int tile_m = 0, tile_n = 0;
    swizzle_tile_2d(static_cast<int>(blockIdx.x), grid_m, grid_n, tile_m, tile_n);
    const int block_m = tile_m * kSimtBM;
    const int block_n = tile_n * kSimtBN;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;           // 0..7
    const int lane = tid & 31;              // 0..31
    const int warp_r = (warp_id >> 1) * 32; // 0, 32, 64, 96
    const int warp_c = (warp_id & 1) * 64;  // 0, 64
    const int lane_r = lane >> 3;           // 0..3
    const int lane_c = lane & 7;            // 0..7

    // Load A [128, 8] & B [128, 8]: 1 float4 per thread each!
    const int ld_idx = tid >> 1;            // 0..127
    const int ld_k4  = (tid & 1) << 2;      // 0 or 4

    float acc[8][8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            acc[i][j] = 0.0f;
        }
    }

    const int num_k_tiles = K / kSimtBK;

    // Prologue: load tile 0 into stage 0
    {
        const int gm = block_m + ld_idx;
        const int gn = block_n + ld_idx;
        const float4 av = (gm < M)
                              ? __ldg(reinterpret_cast<const float4*>(A + static_cast<size_t>(gm) * K + ld_k4))
                              : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const float4 bv = __ldg(reinterpret_cast<const float4*>(B + static_cast<size_t>(gn) * K + ld_k4));
        sA[0][ld_k4 + 0][ld_idx] = av.x;
        sA[0][ld_k4 + 1][ld_idx] = av.y;
        sA[0][ld_k4 + 2][ld_idx] = av.z;
        sA[0][ld_k4 + 3][ld_idx] = av.w;
        sB[0][ld_k4 + 0][ld_idx] = bv.x;
        sB[0][ld_k4 + 1][ld_idx] = bv.y;
        sB[0][ld_k4 + 2][ld_idx] = bv.z;
        sB[0][ld_k4 + 3][ld_idx] = bv.w;
    }
    __syncthreads();

    for (int kt = 0; kt < num_k_tiles; ++kt) {
        const int stage = kt & 1;
        const int next_kt = kt + 1;
        float4 next_a = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 next_b = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (next_kt < num_k_tiles) {
            const int k_off = next_kt * kSimtBK + ld_k4;
            const int gm = block_m + ld_idx;
            const int gn = block_n + ld_idx;
            if (gm < M) {
                next_a = __ldg(reinterpret_cast<const float4*>(A + static_cast<size_t>(gm) * K + k_off));
            }
            next_b = __ldg(reinterpret_cast<const float4*>(B + static_cast<size_t>(gn) * K + k_off));
        }

        #pragma unroll
        for (int k = 0; k < kSimtBK; ++k) {
            const float4 a0 = *reinterpret_cast<const float4*>(&sA[stage][k][warp_r + lane_r * 4]);
            const float4 a1 = *reinterpret_cast<const float4*>(&sA[stage][k][warp_r + 16 + lane_r * 4]);
            const float4 b0 = *reinterpret_cast<const float4*>(&sB[stage][k][warp_c + lane_c * 4]);
            const float4 b1 = *reinterpret_cast<const float4*>(&sB[stage][k][warp_c + 32 + lane_c * 4]);

            const float ar[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
            const float br[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    acc[i][j] = fmaf(ar[i], br[j], acc[i][j]);
                }
            }
        }

        if (next_kt < num_k_tiles) {
            const int next_stage = stage ^ 1;
            sA[next_stage][ld_k4 + 0][ld_idx] = next_a.x;
            sA[next_stage][ld_k4 + 1][ld_idx] = next_a.y;
            sA[next_stage][ld_k4 + 2][ld_idx] = next_a.z;
            sA[next_stage][ld_k4 + 3][ld_idx] = next_a.w;
            sB[next_stage][ld_k4 + 0][ld_idx] = next_b.x;
            sB[next_stage][ld_k4 + 1][ld_idx] = next_b.y;
            sB[next_stage][ld_k4 + 2][ld_idx] = next_b.z;
            sB[next_stage][ld_k4 + 3][ld_idx] = next_b.w;
            __syncthreads();
        }
    }

    #pragma unroll
    for (int sub_i = 0; sub_i < 2; ++sub_i) {
        #pragma unroll
        for (int ii = 0; ii < 4; ++ii) {
            const int i = sub_i * 4 + ii;
            const int row = block_m + warp_r + sub_i * 16 + lane_r * 4 + ii;
            if (row < M) {
                #pragma unroll
                for (int sub_j = 0; sub_j < 2; ++sub_j) {
                    const int col_base = block_n + warp_c + sub_j * 32 + lane_c * 4;
                    apply_epilogue_pair<Mode>(
                        acc[i][sub_j * 4 + 0], acc[i][sub_j * 4 + 1],
                        row, col_base + 0, M, N, seq_len, bias, res_in, gate_base, C);
                    apply_epilogue_pair<Mode>(
                        acc[i][sub_j * 4 + 2], acc[i][sub_j * 4 + 3],
                        row, col_base + 2, M, N, seq_len, bias, res_in, gate_base, C);
                }
            }
        }
    }
}

// ============================================================================
// Engine 2A (SM 7.5+ Tensor Core):
// Bidirectional 2048x-Scaled 3-MMA FlashAttention (BM=64, BN=64, DH=64)
// 128 threads (4 warps, 16 Q-rows/warp), 18.4 KiB smem -> 3 blocks/SM!
// Writes directly to interleaved [B*S, 512] token-major layout!
// ============================================================================
__global__ __launch_bounds__(128) void flash_attn_d64_tc_3mma_kernel(
    const float* __restrict__ q_all,
    const float* __restrict__ k_all,
    const float* __restrict__ v_all,
    float* __restrict__ attn_out,
    int seq_len) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    constexpr int kBM = 64;
    constexpr int kBN = 64;
    constexpr int kStride = kDH + 8;  // 72 halves = 144 bytes
    // sKV_hi[64][72] + sKV_lo[64][72] = 4,608 uint32s = 18,432 bytes
    alignas(16) __shared__ uint32_t smem_raw[4608];
    half (*sKV_hi)[kStride] = reinterpret_cast<half (*)[kStride]>(smem_raw);
    half (*sKV_lo)[kStride] = reinterpret_cast<half (*)[kStride]>(smem_raw + 2304);

    const int bh = blockIdx.y;
    const int b = bh >> 3;
    const int h = bh & 7;
    const int q_start = blockIdx.x * kBM;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int group_id = lane >> 2;
    const int tid_in_grp = lane & 3;

    const float* Q_bh = q_all + static_cast<size_t>(bh) * seq_len * kDH;
    const float* K_bh = k_all + static_cast<size_t>(bh) * seq_len * kDH;
    const float* V_bh = v_all + static_cast<size_t>(bh) * seq_len * kDH;

    // Cooperatively load Q [64, 64] -> sKV_hi/lo once, then ldmatrix into warp registers
    const int ld_r_base = tid >> 4;       // 0..7
    const int ld_c4 = (tid & 15) * 4;     // 0..60
    #pragma unroll
    for (int u = 0; u < 8; ++u) {
        const int r = ld_r_base + u * 8;
        const int gq = q_start + r;
        const float4 qv = (gq < seq_len)
                              ? __ldg(reinterpret_cast<const float4*>(Q_bh + static_cast<size_t>(gq) * kDH + ld_c4))
                              : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        uint32_t h01, h23, l01, l23;
        pack_f32x4_to_hi_lo_2048(qv, h01, h23, l01, l23);
        *reinterpret_cast<uint2*>(&sKV_hi[r][ld_c4]) = make_uint2(h01, h23);
        *reinterpret_cast<uint2*>(&sKV_lo[r][ld_c4]) = make_uint2(l01, l23);
    }
    __syncthreads();

    uint32_t q_hi[4][4];
    uint32_t q_lo[4][4];
    const int q_warp_r = warp_id * 16 + (lane & 15);
    #pragma unroll
    for (int kd = 0; kd < 4; ++kd) {
        const int qc = kd * 16 + ((lane & 16) ? 8 : 0);
        ldmatrix_x4(q_hi[kd][0], q_hi[kd][1], q_hi[kd][2], q_hi[kd][3], smem_u32addr(&sKV_hi[q_warp_r][qc]));
        ldmatrix_x4(q_lo[kd][0], q_lo[kd][1], q_lo[kd][2], q_lo[kd][3], smem_u32addr(&sKV_lo[q_warp_r][qc]));
    }
    __syncthreads();

    float o_acc[8][4];
    #pragma unroll
    for (int n = 0; n < 8; ++n) {
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            o_acc[n][c] = 0.0f;
        }
    }
    float m_row0 = -1e30f, m_row1 = -1e30f;
    float l_row0 = 0.0f,   l_row1 = 0.0f;

    for (int kv_base = 0; kv_base < seq_len; kv_base += kBN) {
        // 1. Load K_tile [64, 64] into sKV_hi / sKV_lo
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int r = ld_r_base + u * 8;
            const int gk = kv_base + r;
            const float4 kv = (gk < seq_len)
                                  ? __ldg(reinterpret_cast<const float4*>(K_bh + static_cast<size_t>(gk) * kDH + ld_c4))
                                  : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            uint32_t h01, h23, l01, l23;
            pack_f32x4_to_hi_lo_2048(kv, h01, h23, l01, l23);
            *reinterpret_cast<uint2*>(&sKV_hi[r][ld_c4]) = make_uint2(h01, h23);
            *reinterpret_cast<uint2*>(&sKV_lo[r][ld_c4]) = make_uint2(l01, l23);
        }
        __syncthreads();

        // 2. S_tile [16, 64] = 0.125f * (Q @ K^T) via 2048x 3-MMA
        float s_hi[8][4];
        float s_lo[8][4];
        #pragma unroll
        for (int n = 0; n < 8; ++n) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                s_hi[n][c] = 0.0f;
                s_lo[n][c] = 0.0f;
            }
        }

        #pragma unroll
        for (int kd = 0; kd < 4; ++kd) {
            const int kc = kd * 16 + ((lane & 8) ? 8 : 0);
            #pragma unroll
            for (int np = 0; np < 4; ++np) {
                const int kn = np * 16 + ((lane & 16) ? 8 : 0) + (lane & 7);
                uint32_t khi0, khi1, khi2, khi3;
                uint32_t klo0, klo1, klo2, klo3;
                ldmatrix_x4(khi0, khi1, khi2, khi3, smem_u32addr(&sKV_hi[kn][kc]));
                ldmatrix_x4(klo0, klo1, klo2, klo3, smem_u32addr(&sKV_lo[kn][kc]));

                const int n0 = np * 2;
                const int n1 = np * 2 + 1;
                mma_m16n8k16_f32(
                    s_hi[n0][0], s_hi[n0][1], s_hi[n0][2], s_hi[n0][3],
                    q_hi[kd][0], q_hi[kd][1], q_hi[kd][2], q_hi[kd][3], khi0, khi1);
                mma_m16n8k16_f32(
                    s_lo[n0][0], s_lo[n0][1], s_lo[n0][2], s_lo[n0][3],
                    q_hi[kd][0], q_hi[kd][1], q_hi[kd][2], q_hi[kd][3], klo0, klo1);
                mma_m16n8k16_f32(
                    s_lo[n0][0], s_lo[n0][1], s_lo[n0][2], s_lo[n0][3],
                    q_lo[kd][0], q_lo[kd][1], q_lo[kd][2], q_lo[kd][3], khi0, khi1);

                mma_m16n8k16_f32(
                    s_hi[n1][0], s_hi[n1][1], s_hi[n1][2], s_hi[n1][3],
                    q_hi[kd][0], q_hi[kd][1], q_hi[kd][2], q_hi[kd][3], khi2, khi3);
                mma_m16n8k16_f32(
                    s_lo[n1][0], s_lo[n1][1], s_lo[n1][2], s_lo[n1][3],
                    q_hi[kd][0], q_hi[kd][1], q_hi[kd][2], q_hi[kd][3], klo2, klo3);
                mma_m16n8k16_f32(
                    s_lo[n1][0], s_lo[n1][1], s_lo[n1][2], s_lo[n1][3],
                    q_lo[kd][0], q_lo[kd][1], q_lo[kd][2], q_lo[kd][3], khi2, khi3);
            }
        }

        // 3. Fold 2048x residual, scale by 1/sqrt(64), mask out-of-bounds KV columns,
        //    and run 4-lane quad online softmax
        float tmax0 = -1e30f, tmax1 = -1e30f;
        #pragma unroll
        for (int n = 0; n < 8; ++n) {
            const int col0 = kv_base + n * 8 + tid_in_grp * 2;
            const int col1 = col0 + 1;
            s_hi[n][0] = (col0 < seq_len) ? (kAttnScale * fmaf(s_lo[n][0], kInvLoScale, s_hi[n][0])) : -1e30f;
            s_hi[n][1] = (col1 < seq_len) ? (kAttnScale * fmaf(s_lo[n][1], kInvLoScale, s_hi[n][1])) : -1e30f;
            s_hi[n][2] = (col0 < seq_len) ? (kAttnScale * fmaf(s_lo[n][2], kInvLoScale, s_hi[n][2])) : -1e30f;
            s_hi[n][3] = (col1 < seq_len) ? (kAttnScale * fmaf(s_lo[n][3], kInvLoScale, s_hi[n][3])) : -1e30f;

            tmax0 = fmaxf(tmax0, fmaxf(s_hi[n][0], s_hi[n][1]));
            tmax1 = fmaxf(tmax1, fmaxf(s_hi[n][2], s_hi[n][3]));
        }
        tmax0 = fmaxf(tmax0, __shfl_xor_sync(0xffffffffu, tmax0, 1));
        tmax0 = fmaxf(tmax0, __shfl_xor_sync(0xffffffffu, tmax0, 2));
        tmax1 = fmaxf(tmax1, __shfl_xor_sync(0xffffffffu, tmax1, 1));
        tmax1 = fmaxf(tmax1, __shfl_xor_sync(0xffffffffu, tmax1, 2));

        const float m_new0 = fmaxf(m_row0, tmax0);
        const float m_new1 = fmaxf(m_row1, tmax1);
        const float alpha0 = __expf(m_row0 - m_new0);
        const float alpha1 = __expf(m_row1 - m_new1);
        m_row0 = m_new0;
        m_row1 = m_new1;

        float tsum0 = 0.0f, tsum1 = 0.0f;
        #pragma unroll
        for (int n = 0; n < 8; ++n) {
            s_hi[n][0] = __expf(s_hi[n][0] - m_new0);
            s_hi[n][1] = __expf(s_hi[n][1] - m_new0);
            s_hi[n][2] = __expf(s_hi[n][2] - m_new1);
            s_hi[n][3] = __expf(s_hi[n][3] - m_new1);
            tsum0 += s_hi[n][0] + s_hi[n][1];
            tsum1 += s_hi[n][2] + s_hi[n][3];

            o_acc[n][0] *= alpha0;
            o_acc[n][1] *= alpha0;
            o_acc[n][2] *= alpha1;
            o_acc[n][3] *= alpha1;
        }
        tsum0 += __shfl_xor_sync(0xffffffffu, tsum0, 1);
        tsum0 += __shfl_xor_sync(0xffffffffu, tsum0, 2);
        tsum1 += __shfl_xor_sync(0xffffffffu, tsum1, 1);
        tsum1 += __shfl_xor_sync(0xffffffffu, tsum1, 2);
        l_row0 = fmaf(l_row0, alpha0, tsum0);
        l_row1 = fmaf(l_row1, alpha1, tsum1);

        // Pack P into FP16 registers BEFORE overwriting sKV_hi with V
        uint32_t p_hi[4][4];
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int n0 = ks * 2;
            const int n1 = ks * 2 + 1;
            const half2 p01 = __floats2half2_rn(s_hi[n0][0], s_hi[n0][1]);
            const half2 p23 = __floats2half2_rn(s_hi[n0][2], s_hi[n0][3]);
            const half2 q01 = __floats2half2_rn(s_hi[n1][0], s_hi[n1][1]);
            const half2 q23 = __floats2half2_rn(s_hi[n1][2], s_hi[n1][3]);
            p_hi[ks][0] = reinterpret_cast<const uint32_t&>(p01);
            p_hi[ks][1] = reinterpret_cast<const uint32_t&>(p23);
            p_hi[ks][2] = reinterpret_cast<const uint32_t&>(q01);
            p_hi[ks][3] = reinterpret_cast<const uint32_t&>(q23);
        }

        __syncthreads();

        // 4. Load V_tile [64, 64] into sKV_hi (FP16)
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int r = ld_r_base + u * 8;
            const int gk = kv_base + r;
            const float4 vv = (gk < seq_len)
                                  ? __ldg(reinterpret_cast<const float4*>(V_bh + static_cast<size_t>(gk) * kDH + ld_c4))
                                  : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            const half2 vh01 = __floats2half2_rn(vv.x, vv.y);
            const half2 vh23 = __floats2half2_rn(vv.z, vv.w);
            *reinterpret_cast<uint2*>(&sKV_hi[r][ld_c4]) = make_uint2(
                reinterpret_cast<const uint32_t&>(vh01),
                reinterpret_cast<const uint32_t&>(vh23));
        }
        __syncthreads();

        // 5. Accumulate P_tile @ V_tile via ldmatrix.x4.trans + FP32-accumulated MMA
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int vr = ks * 16 + (lane & 15);
            #pragma unroll
            for (int dp = 0; dp < 4; ++dp) {
                const int vc = dp * 16 + ((lane & 16) ? 8 : 0);
                uint32_t vhi0, vhi1, vhi2, vhi3;
                ldmatrix_x4_trans(vhi0, vhi1, vhi2, vhi3, smem_u32addr(&sKV_hi[vr][vc]));

                const int d0 = dp * 2;
                const int d1 = dp * 2 + 1;
                mma_m16n8k16_f32(
                    o_acc[d0][0], o_acc[d0][1], o_acc[d0][2], o_acc[d0][3],
                    p_hi[ks][0], p_hi[ks][1], p_hi[ks][2], p_hi[ks][3], vhi0, vhi1);
                mma_m16n8k16_f32(
                    o_acc[d1][0], o_acc[d1][1], o_acc[d1][2], o_acc[d1][3],
                    p_hi[ks][0], p_hi[ks][1], p_hi[ks][2], p_hi[ks][3], vhi2, vhi3);
            }
        }
        __syncthreads();
    }

    const float inv_l0 = 1.0f / l_row0;
    const float inv_l1 = 1.0f / l_row1;
    const int q_row0 = q_start + warp_id * 16 + group_id;
    const int q_row1 = q_row0 + 8;

    #pragma unroll
    for (int n = 0; n < 8; ++n) {
        const int dh = n * 8 + tid_in_grp * 2;
        if (q_row0 < seq_len) {
            const size_t dst0 = static_cast<size_t>(b * seq_len + q_row0) * kD + h * kDH + dh;
            *reinterpret_cast<float2*>(attn_out + dst0) =
                make_float2(o_acc[n][0] * inv_l0, o_acc[n][1] * inv_l0);
        }
        if (q_row1 < seq_len) {
            const size_t dst1 = static_cast<size_t>(b * seq_len + q_row1) * kD + h * kDH + dh;
            *reinterpret_cast<float2*>(attn_out + dst1) =
                make_float2(o_acc[n][2] * inv_l1, o_acc[n][3] * inv_l1);
        }
    }
#else
    (void)q_all; (void)k_all; (void)v_all; (void)attn_out; (void)seq_len;
#endif
}

// ============================================================================
// Engine 2B (Default PTX / Universal SIMT):
// Online-Softmax FlashAttention (BM=32, BN=32, DH=64, 128 threads = 4 threads/row)
// Each thread holds 16 floats of Q and 16 floats of O in registers; streams
// K/V tiles through shared memory sK[32][68] + sV[32][68] (17.0 KiB -> 3 blocks/SM).
// ============================================================================
__global__ __launch_bounds__(128) void flash_attn_d64_simt_kernel(
    const float* __restrict__ q_all,
    const float* __restrict__ k_all,
    const float* __restrict__ v_all,
    float* __restrict__ attn_out,
    int seq_len) {
    constexpr int kBM = 32;
    constexpr int kBN = 32;
    alignas(16) __shared__ float sK[kBN][kDH + 4];
    alignas(16) __shared__ float sV[kBN][kDH + 4];

    const int bh = blockIdx.y;
    const int b = bh >> 3;
    const int h = bh & 7;
    const int q_start = blockIdx.x * kBM;

    const int tid = threadIdx.x;
    const int q_local = tid >> 2;          // 0..31
    const int sub = tid & 3;               // 0..3 -> owns dh = v*16 + sub*4 .. +3 (conflict-free!)
    const int sub_c4 = sub * 4;
    const int q_row = q_start + q_local;

    const float* Q_bh = q_all + static_cast<size_t>(bh) * seq_len * kDH;
    const float* K_bh = k_all + static_cast<size_t>(bh) * seq_len * kDH;
    const float* V_bh = v_all + static_cast<size_t>(bh) * seq_len * kDH;

    float q_reg[16];
    float o_reg[16];
    if (q_row < seq_len) {
        const float* q_ptr = Q_bh + static_cast<size_t>(q_row) * kDH + sub_c4;
        #pragma unroll
        for (int v = 0; v < 4; ++v) {
            const float4 qv = __ldg(reinterpret_cast<const float4*>(q_ptr + v * 16));
            q_reg[v * 4 + 0] = qv.x * kAttnScale;
            q_reg[v * 4 + 1] = qv.y * kAttnScale;
            q_reg[v * 4 + 2] = qv.z * kAttnScale;
            q_reg[v * 4 + 3] = qv.w * kAttnScale;
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 16; ++i) q_reg[i] = 0.0f;
    }
    #pragma unroll
    for (int i = 0; i < 16; ++i) o_reg[i] = 0.0f;

    float m_row = -1e30f;
    float l_row = 0.0f;

    // 128 threads load [32, 64] = 512 float4s -> 4 coalesced float4s per thread!
    const int ld_row_base = tid >> 4;  // 0..7
    const int ld_col4 = (tid & 15) * 4;

    for (int kv_base = 0; kv_base < seq_len; kv_base += kBN) {
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int r = ld_row_base + u * 8;
            const int gk = kv_base + r;
            if (gk < seq_len) {
                *reinterpret_cast<float4*>(&sK[r][ld_col4]) =
                    __ldg(reinterpret_cast<const float4*>(K_bh + static_cast<size_t>(gk) * kDH + ld_col4));
                *reinterpret_cast<float4*>(&sV[r][ld_col4]) =
                    __ldg(reinterpret_cast<const float4*>(V_bh + static_cast<size_t>(gk) * kDH + ld_col4));
            }
        }
        __syncthreads();

        const int kv_cnt = min(kBN, seq_len - kv_base);
        int j = 0;
        for (; j + 3 < kv_cnt; j += 4) {
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            #pragma unroll
            for (int v = 0; v < 4; ++v) {
                const int col = v * 16 + sub_c4;
                const float4 k0 = *reinterpret_cast<const float4*>(&sK[j + 0][col]);
                const float4 k1 = *reinterpret_cast<const float4*>(&sK[j + 1][col]);
                const float4 k2 = *reinterpret_cast<const float4*>(&sK[j + 2][col]);
                const float4 k3 = *reinterpret_cast<const float4*>(&sK[j + 3][col]);
                const int b4 = v * 4;
                d0 = fmaf(q_reg[b4 + 0], k0.x, d0); d0 = fmaf(q_reg[b4 + 1], k0.y, d0);
                d0 = fmaf(q_reg[b4 + 2], k0.z, d0); d0 = fmaf(q_reg[b4 + 3], k0.w, d0);
                d1 = fmaf(q_reg[b4 + 0], k1.x, d1); d1 = fmaf(q_reg[b4 + 1], k1.y, d1);
                d1 = fmaf(q_reg[b4 + 2], k1.z, d1); d1 = fmaf(q_reg[b4 + 3], k1.w, d1);
                d2 = fmaf(q_reg[b4 + 0], k2.x, d2); d2 = fmaf(q_reg[b4 + 1], k2.y, d2);
                d2 = fmaf(q_reg[b4 + 2], k2.z, d2); d2 = fmaf(q_reg[b4 + 3], k2.w, d2);
                d3 = fmaf(q_reg[b4 + 0], k3.x, d3); d3 = fmaf(q_reg[b4 + 1], k3.y, d3);
                d3 = fmaf(q_reg[b4 + 2], k3.z, d3); d3 = fmaf(q_reg[b4 + 3], k3.w, d3);
            }
            d0 += __shfl_xor_sync(0xffffffffu, d0, 1);
            d0 += __shfl_xor_sync(0xffffffffu, d0, 2);
            d1 += __shfl_xor_sync(0xffffffffu, d1, 1);
            d1 += __shfl_xor_sync(0xffffffffu, d1, 2);
            d2 += __shfl_xor_sync(0xffffffffu, d2, 1);
            d2 += __shfl_xor_sync(0xffffffffu, d2, 2);
            d3 += __shfl_xor_sync(0xffffffffu, d3, 1);
            d3 += __shfl_xor_sync(0xffffffffu, d3, 2);

            const float blk_max = fmaxf(fmaxf(d0, d1), fmaxf(d2, d3));
            const float m_new = fmaxf(m_row, blk_max);
            const float alpha = __expf(m_row - m_new);
            m_row = m_new;

            const float p0 = __expf(d0 - m_new);
            const float p1 = __expf(d1 - m_new);
            const float p2 = __expf(d2 - m_new);
            const float p3 = __expf(d3 - m_new);
            l_row = fmaf(l_row, alpha, (p0 + p1) + (p2 + p3));

            #pragma unroll
            for (int v = 0; v < 4; ++v) {
                const int col = v * 16 + sub_c4;
                const float4 v0 = *reinterpret_cast<const float4*>(&sV[j + 0][col]);
                const float4 v1 = *reinterpret_cast<const float4*>(&sV[j + 1][col]);
                const float4 v2 = *reinterpret_cast<const float4*>(&sV[j + 2][col]);
                const float4 v3 = *reinterpret_cast<const float4*>(&sV[j + 3][col]);
                const int b4 = v * 4;
                o_reg[b4 + 0] = o_reg[b4 + 0] * alpha + p0 * v0.x + p1 * v1.x + p2 * v2.x + p3 * v3.x;
                o_reg[b4 + 1] = o_reg[b4 + 1] * alpha + p0 * v0.y + p1 * v1.y + p2 * v2.y + p3 * v3.y;
                o_reg[b4 + 2] = o_reg[b4 + 2] * alpha + p0 * v0.z + p1 * v1.z + p2 * v2.z + p3 * v3.z;
                o_reg[b4 + 3] = o_reg[b4 + 3] * alpha + p0 * v0.w + p1 * v1.w + p2 * v2.w + p3 * v3.w;
            }
        }
        for (; j < kv_cnt; ++j) {
            float d0 = 0.0f;
            #pragma unroll
            for (int v = 0; v < 4; ++v) {
                const float4 k0 = *reinterpret_cast<const float4*>(&sK[j][v * 16 + sub_c4]);
                const int b4 = v * 4;
                d0 = fmaf(q_reg[b4 + 0], k0.x, d0); d0 = fmaf(q_reg[b4 + 1], k0.y, d0);
                d0 = fmaf(q_reg[b4 + 2], k0.z, d0); d0 = fmaf(q_reg[b4 + 3], k0.w, d0);
            }
            d0 += __shfl_xor_sync(0xffffffffu, d0, 1);
            d0 += __shfl_xor_sync(0xffffffffu, d0, 2);

            const float m_new = fmaxf(m_row, d0);
            const float alpha = __expf(m_row - m_new);
            m_row = m_new;
            const float p0 = __expf(d0 - m_new);
            l_row = fmaf(l_row, alpha, p0);

            #pragma unroll
            for (int v = 0; v < 4; ++v) {
                const float4 v0 = *reinterpret_cast<const float4*>(&sV[j][v * 16 + sub_c4]);
                const int b4 = v * 4;
                o_reg[b4 + 0] = fmaf(p0, v0.x, o_reg[b4 + 0] * alpha);
                o_reg[b4 + 1] = fmaf(p0, v0.y, o_reg[b4 + 1] * alpha);
                o_reg[b4 + 2] = fmaf(p0, v0.z, o_reg[b4 + 2] * alpha);
                o_reg[b4 + 3] = fmaf(p0, v0.w, o_reg[b4 + 3] * alpha);
            }
        }
        __syncthreads();
    }

    if (q_row < seq_len) {
        const float inv_l = 1.0f / l_row;
        float* dst = attn_out + static_cast<size_t>(b * seq_len + q_row) * kD + h * kDH + sub_c4;
        #pragma unroll
        for (int v = 0; v < 4; ++v) {
            const int b4 = v * 4;
            *reinterpret_cast<float4*>(dst + v * 16) = make_float4(
                o_reg[b4 + 0] * inv_l,
                o_reg[b4 + 1] * inv_l,
                o_reg[b4 + 2] * inv_l,
                o_reg[b4 + 3] * inv_l);
        }
    }
}

template <int Mode>
inline void launch_gemm_nt(
    bool use_tc,
    const float* A,
    const float* B,
    const float* bias,
    const float* res_in,
    const float* gate_base,
    float* C,
    int M,
    int N,
    int K,
    int seq_len) {
    if (use_tc) {
        const int grid_m = (M + kTcBM - 1) / kTcBM;
        const int grid_n = N / kTcBN;
        gemm_nt_tc_3mma_kernel<Mode><<<grid_m * grid_n, 256>>>(
            A, B, bias, res_in, gate_base, C, M, N, K, seq_len, grid_m, grid_n);
    } else {
        const int grid_m = (M + kSimtBM - 1) / kSimtBM;
        const int grid_n = N / kSimtBN;
        gemm_nt_simt_kernel<Mode><<<grid_m * grid_n, 256>>>(
            A, B, bias, res_in, gate_base, C, M, N, K, seq_len, grid_m, grid_n);
    }
}

inline void run_dit_block_impl(
    const float* x,
    const float* c,
    float* output,
    const float* weights,
    int batch_size,
    int seq_len,
    bool use_tc) {
    const int M = batch_size * seq_len;
    const bool weights_aligned = ((reinterpret_cast<uintptr_t>(weights) & 15u) == 0u);

    // Lifetime-multiplexed workspace:
    //   d_mod:       B * 3072
    //   d_buf512:    M * 512   (reused for h1 -> attn -> h2)
    //   d_x1:        M * 512   (holds x1 across Steps 5..8)
    //   d_scratch4x: M * 2048  (holds head-major Q,K,V [3*M*512] in Steps 3..4,
    //                           then reused for fc1 [M*2048] in Steps 7..8!)
    //   d_w_align:   kTotalWeights (ONLY if weights pointer is not 16B aligned)
    const size_t sz_mod  = static_cast<size_t>(batch_size) * 6 * kD;
    const size_t sz_512  = static_cast<size_t>(M) * kD;
    const size_t sz_2048 = static_cast<size_t>(M) * kMLP;
    const size_t sz_w    = weights_aligned ? 0u : static_cast<size_t>(kTotalWeights);
    const size_t needed_floats = sz_mod + 2 * sz_512 + sz_2048 + sz_w;

    static float* s_ws = nullptr;
    static size_t s_ws_cap = 0;
    if (needed_floats > s_ws_cap) {
        if (s_ws) cudaFree(s_ws);
        cudaMalloc(&s_ws, needed_floats * sizeof(float));
        s_ws_cap = needed_floats;
    }

    size_t off = 0;
    float* d_mod       = s_ws + off; off += sz_mod;
    float* d_buf512    = s_ws + off; off += sz_512;
    float* d_x1        = s_ws + off; off += sz_512;
    float* d_scratch4x = s_ws + off; off += sz_2048;

    const float* w_ptr = weights;
    if (!weights_aligned) {
        float* d_w_aligned = s_ws + off;
        cudaMemcpyAsync(
            d_w_aligned, weights, static_cast<size_t>(kTotalWeights) * sizeof(float),
            cudaMemcpyDeviceToDevice);
        w_ptr = d_w_aligned;
    }

    const float* W_ada = w_ptr + kOffWAda;
    const float* b_ada = w_ptr + kOffBAda;
    const float* W_qkv = w_ptr + kOffWQkv;
    const float* b_qkv = w_ptr + kOffBQkv;
    const float* W_o   = w_ptr + kOffWO;
    const float* b_o   = w_ptr + kOffBO;
    const float* W_fc1 = w_ptr + kOffWFc1;
    const float* b_fc1 = w_ptr + kOffBFc1;
    const float* W_fc2 = w_ptr + kOffWFc2;
    const float* b_fc2 = w_ptr + kOffBFc2;

    // 1. Fused SiLU(c) + adaLN projection (6 * 512 / 8 = 384 blocks)
    silu_adaln_proj_kernel<<<(6 * kD) / 8, 256>>>(c, W_ada, b_ada, d_mod, batch_size);

    // 2. Fused LayerNorm(x) + MSA modulation -> d_buf512 (h1)
    fused_ln_modulate_kernel<<<M, 128>>>(x, d_mod, d_buf512, seq_len, 0, 1);

    // 3. Fused QKV NT-GEMM writing directly to head-major Q, K, V in d_scratch4x
    launch_gemm_nt<kEpiQKVHeadMajor>(
        use_tc, d_buf512, W_qkv, b_qkv, nullptr, nullptr,
        d_scratch4x, M, 3 * kD, kD, seq_len);

    // 4. Bidirectional FlashAttention writing directly to token-major d_buf512 (attn)
    const float* d_Q = d_scratch4x;
    const float* d_K = d_scratch4x + sz_512;
    const float* d_V = d_scratch4x + 2 * sz_512;
    if (use_tc) {
        flash_attn_d64_tc_3mma_kernel<<<dim3((seq_len + 63) / 64, batch_size * kH), 128>>>(
            d_Q, d_K, d_V, d_buf512, seq_len);
    } else {
        flash_attn_d64_simt_kernel<<<dim3((seq_len + 31) / 32, batch_size * kH), 128>>>(
            d_Q, d_K, d_V, d_buf512, seq_len);
    }

    // 5. Fused W_o NT-GEMM + gated residual: d_x1 = x + gate_msa * (attn @ W_o^T + b_o)
    launch_gemm_nt<kEpiGatedRes>(
        use_tc, d_buf512, W_o, b_o, x, d_mod + 2 * kD,
        d_x1, M, kD, kD, seq_len);

    // 6. Fused LayerNorm(d_x1) + MLP modulation -> d_buf512 (h2)
    fused_ln_modulate_kernel<<<M, 128>>>(d_x1, d_mod, d_buf512, seq_len, 3, 4);

    // 7. Fused MLP FC1 NT-GEMM + tanh-GELU -> d_scratch4x (fc1)
    launch_gemm_nt<kEpiGeluTanh>(
        use_tc, d_buf512, W_fc1, b_fc1, nullptr, nullptr,
        d_scratch4x, M, kMLP, kD, seq_len);

    // 8. Fused MLP FC2 NT-GEMM + gated residual: output = d_x1 + gate_mlp * (fc1 @ W_fc2^T + b_fc2)
    launch_gemm_nt<kEpiGatedRes>(
        use_tc, d_scratch4x, W_fc2, b_fc2, d_x1, d_mod + 5 * kD,
        output, M, kD, kMLP, seq_len);
}

}  // namespace

extern "C" void solve(
    const float* x,
    const float* c,
    float* output,
    const float* weights,
    int batch_size,
    int seq_len) {
    if (batch_size <= 0 || seq_len <= 0) return;

    static int has_tc = -1;
    if (has_tc < 0) {
        cudaFuncAttributes attr_gemm{};
        cudaFuncAttributes attr_fa{};
        const cudaError_t e1 = cudaFuncGetAttributes(&attr_gemm, gemm_nt_tc_3mma_kernel<kEpiQKVHeadMajor>);
        const cudaError_t e2 = cudaFuncGetAttributes(&attr_fa, flash_attn_d64_tc_3mma_kernel);
        has_tc = (e1 == cudaSuccess && e2 == cudaSuccess &&
                  attr_gemm.ptxVersion >= 75 && attr_gemm.sharedSizeBytes >= 16384 &&
                  attr_fa.ptxVersion >= 75 && attr_fa.sharedSizeBytes >= 8192)
                     ? 1
                     : 0;
    }

    run_dit_block_impl(x, c, output, weights, batch_size, seq_len, has_tc == 1);
}

#ifdef DIT_TEST_FORCE_SIMT
extern "C" void solve_force_simt(
    const float* x,
    const float* c,
    float* output,
    const float* weights,
    int batch_size,
    int seq_len) {
    if (batch_size <= 0 || seq_len <= 0) return;
    run_dit_block_impl(x, c, output, weights, batch_size, seq_len, false);
}
#endif
