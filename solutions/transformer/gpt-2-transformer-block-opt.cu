// GPT-2 Transformer Block — End-to-End 7-Launch Fused CUDA Optimization
//
// Fuses the entire GPT-2 124M pre-norm Transformer block (d_model=768, H=12,
// d_head=64, FFN=3072, non-causal scaled dot-product attention, tanh-GELU) into
// 7 kernel launches with zero standalone transpose/activation/residual passes,
// zero materialized [H, S, S] attention matrix, and lifetime-multiplexed
// capacity-cached workspace:
//   1. fused_ln_affine_768_kernel<<<seq_len, 192>>>: 1 float4/thread in registers
//   2. QKV NN-GEMM + fused head-major [12, seq_len, 64] write epilogue
//   3. Online-softmax FlashAttention (DH=64) writing directly to [seq_len, 768]
//   4. W_attn NN-GEMM + fused residual add (hidden = x + attn_proj)
//   5. fused_ln_affine_768_kernel<<<seq_len, 192>>>: LN2(hidden) -> h_norm
//   6. W_fc NN-GEMM + fused tanh-GELU epilogue -> d_fc [seq_len, 3072]
//   7. W_proj NN-GEMM + fused residual add (output = hidden + proj)
//
// Runtime cudaFuncGetAttributes auto-dispatch selects between:
//   - SM 7.5+ Tensor Core: 2048x-scaled 3-MMA software-pipelined NN-GEMMs
//     (ldmatrix.x4 on A, ldmatrix.x4.trans on B; 128 regs, 29.0 KiB smem ->
//      2 blocks/SM) + 2048x-scaled 3-MMA QK / FP16 PV FlashAttention
//   - Default PTX (compute_52 JIT): Conflict-free 4x8-warp double-buffered
//     8x8 SIMT NN-GEMMs + quad-interleaved online-softmax SIMT FlashAttention

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>

namespace {

constexpr int kD = 768;
constexpr int kH = 12;
constexpr int kDH = 64;
constexpr int kFFN = 3072;
constexpr float kEps = 1e-5f;
constexpr float kAttnScale = 0.125f;   // 1 / sqrt(64)
constexpr float kLoScale = 2048.0f;
constexpr float kInvLoScale = 1.0f / 2048.0f;

// Packed weight offsets (all 2D weight matrices are row-major (in_dim, out_dim))
constexpr size_t kOffLn1W       = 0;
constexpr size_t kOffLn1B       = kOffLn1W + kD;             // 768
constexpr size_t kOffWQkv       = kOffLn1B + kD;             // 1,536
constexpr size_t kOffBQkv       = kOffWQkv + kD * (3 * kD);  // 1,771,008
constexpr size_t kOffWAttn      = kOffBQkv + 3 * kD;         // 1,773,312
constexpr size_t kOffBAttn      = kOffWAttn + kD * kD;       // 2,363,136
constexpr size_t kOffLn2W       = kOffBAttn + kD;            // 2,363,904
constexpr size_t kOffLn2B       = kOffLn2W + kD;             // 2,364,672
constexpr size_t kOffWFc        = kOffLn2B + kD;             // 2,365,440
constexpr size_t kOffBFc        = kOffWFc + kD * kFFN;       // 4,724,736
constexpr size_t kOffWProj      = kOffBFc + kFFN;            // 4,727,808
constexpr size_t kOffBProj      = kOffWProj + kFFN * kD;     // 7,087,104
constexpr size_t kTotalWeights  = kOffBProj + kD;            // 7,087,872

enum EpilogueMode : int {
    kEpiQKVHeadMajor = 0,
    kEpiResidualAdd  = 1,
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
// Kernel 1: Single-Pass Register-Cached LayerNorm (D = 768 = 192 * 4)
// Grid: seq_len blocks, 192 threads/block (6 warps, 1 float4 per thread).
// ============================================================================
__global__ __launch_bounds__(192) void fused_ln_affine_768_kernel(
    const float* __restrict__ inp,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    float* __restrict__ out) {
    __shared__ float s_warp[6];
    __shared__ float s_scalar;

    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const float* row_in = inp + static_cast<size_t>(row) * kD + tid * 4;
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
        s_scalar = (s_warp[0] + s_warp[1] + s_warp[2] + s_warp[3] + s_warp[4] + s_warp[5]) *
                   (1.0f / 768.0f);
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
        s_scalar = rsqrtf(
            (s_warp[0] + s_warp[1] + s_warp[2] + s_warp[3] + s_warp[4] + s_warp[5]) *
                (1.0f / 768.0f) +
            kEps);
    }
    __syncthreads();
    const float rstd = s_scalar;

    const float4 gw = __ldg(reinterpret_cast<const float4*>(gamma + tid * 4));
    const float4 bw = __ldg(reinterpret_cast<const float4*>(beta + tid * 4));

    float4 res;
    res.x = dx0 * rstd * gw.x + bw.x;
    res.y = dx1 * rstd * gw.y + bw.y;
    res.z = dx2 * rstd * gw.z + bw.z;
    res.w = dx3 * rstd * gw.w + bw.w;

    *reinterpret_cast<float4*>(out + static_cast<size_t>(row) * kD + tid * 4) = res;
}

// Shared epilogue store helper for pairs of adjacent columns (col, col + 1)
template <int Mode>
__device__ __forceinline__ void apply_epilogue_pair(
    float acc0,
    float acc1,
    int row,
    int col,
    int seq_len,
    int N,
    const float* __restrict__ bias,
    const float* __restrict__ res_in,
    float* __restrict__ out) {
    float v0 = acc0 + __ldg(&bias[col]);
    float v1 = acc1 + __ldg(&bias[col + 1]);

    if (Mode == kEpiQKVHeadMajor) {
        // col in [0, 2304): split into Q [0..767], K [768..1535], V [1536..2303]
        const int qkv_part = (col < kD) ? 0 : ((col < 2 * kD) ? 1 : 2);
        const int rem = col - qkv_part * kD;
        const int h = rem >> 6;     // 0..11
        const int dh = rem & 63;    // 0..62 (even)
        float* dst_part = out + static_cast<size_t>(qkv_part) * seq_len * kD;
        const size_t idx = (static_cast<size_t>(h) * seq_len + row) * kDH + dh;
        *reinterpret_cast<float2*>(dst_part + idx) = make_float2(v0, v1);
    } else if (Mode == kEpiGeluTanh) {
        v0 = gelu_tanh_fn(v0);
        v1 = gelu_tanh_fn(v1);
        *reinterpret_cast<float2*>(out + static_cast<size_t>(row) * N + col) = make_float2(v0, v1);
    } else {
        // kEpiResidualAdd: out[row, col] = res_in[row, col] + v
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
        const float o0 = r0 + v0;
        const float o1 = r1 + v1;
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
// Software-Pipelined 2048x-Scaled 3-MMA NN-GEMM (C = A[M, K] @ B[K, N] + bias)
// BM=128, BN=64, BK=32, 256 threads (8 warps), 29.0 KiB smem -> 2 blocks/SM!
// ============================================================================
constexpr int kTcBM = 128;
constexpr int kTcBN = 64;

template <int Mode>
__global__ __launch_bounds__(256) void gemm_nn_tc_3mma_kernel(
    const float* __restrict__ A,
    const float* __restrict__ B,
    const float* __restrict__ bias,
    const float* __restrict__ res_in,
    float* __restrict__ C,
    int M,
    int N,
    int K,
    int grid_m,
    int grid_n) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    constexpr int kBK = 32;
    constexpr int kAStride = kBK + 8;   // 40 halves
    constexpr int kBStride = kTcBN + 8; // 72 halves
    // 2 * (128*40 + 32*72) * 2 = 29,696 bytes (7,424 uint32s = 29.0 KiB)
    alignas(16) __shared__ uint32_t smem_raw[7424];

    half (*sA_hi)[kAStride] = reinterpret_cast<half (*)[kAStride]>(smem_raw);
    half (*sA_lo)[kAStride] = reinterpret_cast<half (*)[kAStride]>(smem_raw + 2560);
    half (*sB_hi)[kBStride] = reinterpret_cast<half (*)[kBStride]>(smem_raw + 5120);
    half (*sB_lo)[kBStride] = reinterpret_cast<half (*)[kBStride]>(smem_raw + 6272);

    int tile_m = 0, tile_n = 0;
    swizzle_tile_2d(static_cast<int>(blockIdx.x), grid_m, grid_n, tile_m, tile_n);
    const int block_m = tile_m * kTcBM;
    const int block_n = tile_n * kTcBN;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = (warp_id >> 1) * 32;  // 0, 32, 64, 96
    const int warp_n = (warp_id & 1) * 32;   // 0 or 32

    // Load A [128, 32]: 4 float4s/thread
    const int a_r_base = tid >> 3;     // 0..31
    const int a_col4 = (tid & 7) * 4;  // 0..28

    // Load B [32, 64]: 2 float4s/thread (16 threads/row = 64 floats coalesced!)
    const int b_k_base = tid >> 4;      // 0..15
    const int b_n4 = (tid & 15) * 4;    // 0..60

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
            const int bk = b_k_base + v * 16;
            pre_b[v] = __ldg(reinterpret_cast<const float4*>(
                B + static_cast<size_t>(bk) * N + block_n + b_n4));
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
            const int bk = b_k_base + v * 16;
            uint32_t h01, h23, l01, l23;
            pack_f32x4_to_hi_lo_2048(pre_b[v], h01, h23, l01, l23);
            *reinterpret_cast<uint2*>(&sB_hi[bk][b_n4]) = make_uint2(h01, h23);
            *reinterpret_cast<uint2*>(&sB_lo[bk][b_n4]) = make_uint2(l01, l23);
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
                const int bk = b_k_base + v * 16;
                pre_b[v] = __ldg(reinterpret_cast<const float4*>(
                    B + static_cast<size_t>(k_off + bk) * N + block_n + b_n4));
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

            const int bk_ld = k_sub + (lane & 15);
            #pragma unroll
            for (int jp = 0; jp < 2; ++jp) {
                const int bn_ld = warp_n + jp * 16 + ((lane & 16) ? 8 : 0);
                uint32_t bhi0, bhi1, bhi2, bhi3;
                uint32_t blo0, blo1, blo2, blo3;
                ldmatrix_x4_trans(bhi0, bhi1, bhi2, bhi3, smem_u32addr(&sB_hi[bk_ld][bn_ld]));
                ldmatrix_x4_trans(blo0, blo1, blo2, blo3, smem_u32addr(&sB_lo[bk_ld][bn_ld]));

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
                const int bk = b_k_base + v * 16;
                uint32_t h01, h23, l01, l23;
                pack_f32x4_to_hi_lo_2048(pre_b[v], h01, h23, l01, l23);
                *reinterpret_cast<uint2*>(&sB_hi[bk][b_n4]) = make_uint2(h01, h23);
                *reinterpret_cast<uint2*>(&sB_lo[bk][b_n4]) = make_uint2(l01, l23);
            }
            __syncthreads();
        }
    }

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
                    acc_hi[i][j][0], acc_hi[i][j][1], r0, col, M, N, bias, res_in, C);
            }
            if (r1 < M) {
                apply_epilogue_pair<Mode>(
                    acc_hi[i][j][2], acc_hi[i][j][3], r1, col, M, N, bias, res_in, C);
            }
        }
    }
#else
    (void)A; (void)B; (void)bias; (void)res_in; (void)C;
    (void)M; (void)N; (void)K; (void)grid_m; (void)grid_n;
#endif
}

// ============================================================================
// Engine 1B (Default PTX / Universal SIMT):
// Conflict-Free 4x8-Warp Double-Buffered 8x8 NN-GEMM (BM=128, BN=128, BK=8)
// ============================================================================
constexpr int kSimtBM = 128;
constexpr int kSimtBN = 128;
constexpr int kSimtBK = 8;

template <int Mode>
__global__ __launch_bounds__(256) void gemm_nn_simt_kernel(
    const float* __restrict__ A,
    const float* __restrict__ B,
    const float* __restrict__ bias,
    const float* __restrict__ res_in,
    float* __restrict__ C,
    int M,
    int N,
    int K,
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

    // Load A [128, 8]: 1 float4/thread
    const int a_ld_r = tid >> 1;            // 0..127
    const int a_ld_k4 = (tid & 1) << 2;     // 0 or 4

    // Load B [8, 128]: 1 coalesced float4/thread (32 lanes = 128 floats = 512 B!)
    const int b_ld_k = tid >> 5;            // 0..7
    const int b_ld_n4 = (tid & 31) << 2;    // 0..124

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
        const int gm = block_m + a_ld_r;
        const float4 av = (gm < M)
                              ? __ldg(reinterpret_cast<const float4*>(A + static_cast<size_t>(gm) * K + a_ld_k4))
                              : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const float4 bv = __ldg(reinterpret_cast<const float4*>(
            B + static_cast<size_t>(b_ld_k) * N + block_n + b_ld_n4));
        sA[0][a_ld_k4 + 0][a_ld_r] = av.x;
        sA[0][a_ld_k4 + 1][a_ld_r] = av.y;
        sA[0][a_ld_k4 + 2][a_ld_r] = av.z;
        sA[0][a_ld_k4 + 3][a_ld_r] = av.w;
        *reinterpret_cast<float4*>(&sB[0][b_ld_k][b_ld_n4]) = bv;
    }
    __syncthreads();

    for (int kt = 0; kt < num_k_tiles; ++kt) {
        const int stage = kt & 1;
        const int next_kt = kt + 1;
        float4 next_a = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 next_b = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (next_kt < num_k_tiles) {
            const int k_base = next_kt * kSimtBK;
            const int gm = block_m + a_ld_r;
            if (gm < M) {
                next_a = __ldg(reinterpret_cast<const float4*>(
                    A + static_cast<size_t>(gm) * K + k_base + a_ld_k4));
            }
            next_b = __ldg(reinterpret_cast<const float4*>(
                B + static_cast<size_t>(k_base + b_ld_k) * N + block_n + b_ld_n4));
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
            sA[next_stage][a_ld_k4 + 0][a_ld_r] = next_a.x;
            sA[next_stage][a_ld_k4 + 1][a_ld_r] = next_a.y;
            sA[next_stage][a_ld_k4 + 2][a_ld_r] = next_a.z;
            sA[next_stage][a_ld_k4 + 3][a_ld_r] = next_a.w;
            *reinterpret_cast<float4*>(&sB[next_stage][b_ld_k][b_ld_n4]) = next_b;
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
                        row, col_base + 0, M, N, bias, res_in, C);
                    apply_epilogue_pair<Mode>(
                        acc[i][sub_j * 4 + 2], acc[i][sub_j * 4 + 3],
                        row, col_base + 2, M, N, bias, res_in, C);
                }
            }
        }
    }
}

// ============================================================================
// Engine 2A (SM 7.5+ Tensor Core):
// Non-Causal Online-Softmax FlashAttention (BM=64, BN=64, DH=64, H=12)
// Writes directly to interleaved [seq_len, 768] token-major layout!
// ============================================================================
__global__ __launch_bounds__(128) void flash_attn_d64_tc_kernel(
    const float* __restrict__ q_all,
    const float* __restrict__ k_all,
    const float* __restrict__ v_all,
    float* __restrict__ attn_out,
    int seq_len) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    constexpr int kBM = 64;
    constexpr int kBN = 64;
    constexpr int kStride = kDH + 8;  // 72 halves
    alignas(16) __shared__ uint32_t smem_raw[4608];
    half (*sKV_hi)[kStride] = reinterpret_cast<half (*)[kStride]>(smem_raw);
    half (*sKV_lo)[kStride] = reinterpret_cast<half (*)[kStride]>(smem_raw + 2304);

    const int h = blockIdx.y;
    const int q_start = blockIdx.x * kBM;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int group_id = lane >> 2;
    const int tid_in_grp = lane & 3;

    const float* Q_h = q_all + static_cast<size_t>(h) * seq_len * kDH;
    const float* K_h = k_all + static_cast<size_t>(h) * seq_len * kDH;
    const float* V_h = v_all + static_cast<size_t>(h) * seq_len * kDH;

    const int ld_r_base = tid >> 4;
    const int ld_c4 = (tid & 15) * 4;
    #pragma unroll
    for (int u = 0; u < 8; ++u) {
        const int r = ld_r_base + u * 8;
        const int gq = q_start + r;
        const float4 qv = (gq < seq_len)
                              ? __ldg(reinterpret_cast<const float4*>(Q_h + static_cast<size_t>(gq) * kDH + ld_c4))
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
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int r = ld_r_base + u * 8;
            const int gk = kv_base + r;
            const float4 kv = (gk < seq_len)
                                  ? __ldg(reinterpret_cast<const float4*>(K_h + static_cast<size_t>(gk) * kDH + ld_c4))
                                  : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            uint32_t h01, h23, l01, l23;
            pack_f32x4_to_hi_lo_2048(kv, h01, h23, l01, l23);
            *reinterpret_cast<uint2*>(&sKV_hi[r][ld_c4]) = make_uint2(h01, h23);
            *reinterpret_cast<uint2*>(&sKV_lo[r][ld_c4]) = make_uint2(l01, l23);
        }
        __syncthreads();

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

        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int r = ld_r_base + u * 8;
            const int gk = kv_base + r;
            const float4 vv = (gk < seq_len)
                                  ? __ldg(reinterpret_cast<const float4*>(V_h + static_cast<size_t>(gk) * kDH + ld_c4))
                                  : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            const half2 vh01 = __floats2half2_rn(vv.x, vv.y);
            const half2 vh23 = __floats2half2_rn(vv.z, vv.w);
            *reinterpret_cast<uint2*>(&sKV_hi[r][ld_c4]) = make_uint2(
                reinterpret_cast<const uint32_t&>(vh01),
                reinterpret_cast<const uint32_t&>(vh23));
        }
        __syncthreads();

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
            const size_t dst0 = static_cast<size_t>(q_row0) * kD + h * kDH + dh;
            *reinterpret_cast<float2*>(attn_out + dst0) =
                make_float2(o_acc[n][0] * inv_l0, o_acc[n][1] * inv_l0);
        }
        if (q_row1 < seq_len) {
            const size_t dst1 = static_cast<size_t>(q_row1) * kD + h * kDH + dh;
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
// Conflict-Free Quad-Interleaved Online-Softmax FlashAttention (BM=32, BN=32)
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

    const int h = blockIdx.y;
    const int q_start = blockIdx.x * kBM;

    const int tid = threadIdx.x;
    const int q_local = tid >> 2;
    const int sub = tid & 3;
    const int sub_c4 = sub * 4;
    const int q_row = q_start + q_local;

    const float* Q_h = q_all + static_cast<size_t>(h) * seq_len * kDH;
    const float* K_h = k_all + static_cast<size_t>(h) * seq_len * kDH;
    const float* V_h = v_all + static_cast<size_t>(h) * seq_len * kDH;

    float q_reg[16];
    float o_reg[16];
    if (q_row < seq_len) {
        const float* q_ptr = Q_h + static_cast<size_t>(q_row) * kDH + sub_c4;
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

    const int ld_row_base = tid >> 4;
    const int ld_col4 = (tid & 15) * 4;

    for (int kv_base = 0; kv_base < seq_len; kv_base += kBN) {
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int r = ld_row_base + u * 8;
            const int gk = kv_base + r;
            if (gk < seq_len) {
                *reinterpret_cast<float4*>(&sK[r][ld_col4]) =
                    __ldg(reinterpret_cast<const float4*>(K_h + static_cast<size_t>(gk) * kDH + ld_col4));
                *reinterpret_cast<float4*>(&sV[r][ld_col4]) =
                    __ldg(reinterpret_cast<const float4*>(V_h + static_cast<size_t>(gk) * kDH + ld_col4));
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
        float* dst = attn_out + static_cast<size_t>(q_row) * kD + h * kDH + sub_c4;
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
inline void launch_gemm_nn(
    bool use_tc,
    const float* A,
    const float* B,
    const float* bias,
    const float* res_in,
    float* C,
    int M,
    int N,
    int K) {
    if (use_tc) {
        const int grid_m = (M + kTcBM - 1) / kTcBM;
        const int grid_n = N / kTcBN;
        gemm_nn_tc_3mma_kernel<Mode><<<grid_m * grid_n, 256>>>(
            A, B, bias, res_in, C, M, N, K, grid_m, grid_n);
    } else {
        const int grid_m = (M + kSimtBM - 1) / kSimtBM;
        const int grid_n = N / kSimtBN;
        gemm_nn_simt_kernel<Mode><<<grid_m * grid_n, 256>>>(
            A, B, bias, res_in, C, M, N, K, grid_m, grid_n);
    }
}

inline void run_gpt2_block_impl(
    const float* x,
    float* output,
    const float* weights,
    int seq_len,
    bool use_tc) {
    const bool weights_aligned = ((reinterpret_cast<uintptr_t>(weights) & 15u) == 0u);

    // Lifetime-multiplexed workspace:
    //   d_buf768:    seq_len * 768  (x_norm -> attn_out -> h_norm)
    //   d_hidden:    seq_len * 768  (hidden = x + attn_proj)
    //   d_scratch4x: seq_len * 3072 (head-major Q,K,V [seq_len*2304] in Steps 2..3,
    //                                reused for d_fc [seq_len*3072] in Steps 6..7)
    const size_t sz_768  = static_cast<size_t>(seq_len) * kD;
    const size_t sz_3072 = static_cast<size_t>(seq_len) * kFFN;
    const size_t sz_w    = weights_aligned ? 0u : kTotalWeights;
    const size_t needed_floats = 2 * sz_768 + sz_3072 + sz_w;

    static float* s_ws = nullptr;
    static size_t s_ws_cap = 0;
    if (needed_floats > s_ws_cap) {
        if (s_ws) cudaFree(s_ws);
        cudaMalloc(&s_ws, needed_floats * sizeof(float));
        s_ws_cap = needed_floats;
    }

    size_t off = 0;
    float* d_buf768    = s_ws + off; off += sz_768;
    float* d_hidden    = s_ws + off; off += sz_768;
    float* d_scratch4x = s_ws + off; off += sz_3072;

    const float* w_ptr = weights;
    if (!weights_aligned) {
        float* d_w_aligned = s_ws + off;
        cudaMemcpyAsync(
            d_w_aligned, weights, kTotalWeights * sizeof(float),
            cudaMemcpyDeviceToDevice);
        w_ptr = d_w_aligned;
    }

    // 1. LayerNorm 1: x -> d_buf768 (x_norm)
    fused_ln_affine_768_kernel<<<seq_len, 192>>>(
        x, w_ptr + kOffLn1W, w_ptr + kOffLn1B, d_buf768);

    // 2. QKV NN-GEMM writing directly to head-major Q, K, V in d_scratch4x
    launch_gemm_nn<kEpiQKVHeadMajor>(
        use_tc, d_buf768, w_ptr + kOffWQkv, w_ptr + kOffBQkv, nullptr,
        d_scratch4x, seq_len, 3 * kD, kD);

    // 3. Non-causal online-softmax FlashAttention -> d_buf768 (attn_out)
    const float* d_Q = d_scratch4x;
    const float* d_K = d_scratch4x + sz_768;
    const float* d_V = d_scratch4x + 2 * sz_768;
    if (use_tc) {
        flash_attn_d64_tc_kernel<<<dim3((seq_len + 63) / 64, kH), 128>>>(
            d_Q, d_K, d_V, d_buf768, seq_len);
    } else {
        flash_attn_d64_simt_kernel<<<dim3((seq_len + 31) / 32, kH), 128>>>(
            d_Q, d_K, d_V, d_buf768, seq_len);
    }

    // 4. W_attn NN-GEMM + fused residual add: d_hidden = x + (attn_out @ W_attn + b_attn)
    launch_gemm_nn<kEpiResidualAdd>(
        use_tc, d_buf768, w_ptr + kOffWAttn, w_ptr + kOffBAttn, x,
        d_hidden, seq_len, kD, kD);

    // 5. LayerNorm 2: d_hidden -> d_buf768 (h_norm)
    fused_ln_affine_768_kernel<<<seq_len, 192>>>(
        d_hidden, w_ptr + kOffLn2W, w_ptr + kOffLn2B, d_buf768);

    // 6. W_fc NN-GEMM + fused tanh-GELU -> d_scratch4x (d_fc)
    launch_gemm_nn<kEpiGeluTanh>(
        use_tc, d_buf768, w_ptr + kOffWFc, w_ptr + kOffBFc, nullptr,
        d_scratch4x, seq_len, kFFN, kD);

    // 7. W_proj NN-GEMM + fused residual add: output = d_hidden + (d_fc @ W_proj + b_proj)
    launch_gemm_nn<kEpiResidualAdd>(
        use_tc, d_scratch4x, w_ptr + kOffWProj, w_ptr + kOffBProj, d_hidden,
        output, seq_len, kD, kFFN);
}

}  // namespace

extern "C" void solve(
    const float* x,
    float* output,
    const float* weights,
    int seq_len) {
    if (!x || !output || !weights || seq_len <= 0) return;

    static int has_tc = -1;
    if (has_tc < 0) {
        cudaFuncAttributes attr_gemm{};
        cudaFuncAttributes attr_fa{};
        const cudaError_t e1 = cudaFuncGetAttributes(&attr_gemm, gemm_nn_tc_3mma_kernel<kEpiQKVHeadMajor>);
        const cudaError_t e2 = cudaFuncGetAttributes(&attr_fa, flash_attn_d64_tc_kernel);
        has_tc = (e1 == cudaSuccess && e2 == cudaSuccess &&
                  attr_gemm.ptxVersion >= 75 && attr_gemm.sharedSizeBytes >= 16384 &&
                  attr_fa.ptxVersion >= 75 && attr_fa.sharedSizeBytes >= 8192)
                     ? 1
                     : 0;
    }

    run_gpt2_block_impl(x, output, weights, seq_len, has_tc == 1);
}

#ifdef GPT2_TEST_FORCE_SIMT
extern "C" void solve_force_simt(
    const float* x,
    float* output,
    const float* weights,
    int seq_len) {
    if (!x || !output || !weights || seq_len <= 0) return;
    run_gpt2_block_impl(x, output, weights, seq_len, false);
}
#endif
