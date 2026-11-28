#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstddef>
#include <cstdint>

#ifndef SWIGLU_TC_BM
#define SWIGLU_TC_BM 256
#endif

namespace {

float* g_hidden_ws = nullptr;
size_t g_hidden_cap = 0;

float* ensure_hidden_ws(size_t elems) {
    if (elems > g_hidden_cap) {
        if (g_hidden_ws != nullptr) {
            cudaFree(g_hidden_ws);
            g_hidden_ws = nullptr;
        }
        cudaMalloc(&g_hidden_ws, elems * sizeof(float));
        g_hidden_cap = elems;
    }
    return g_hidden_ws;
}

__device__ __forceinline__ float silu_f32(float z) {
    if (z < -88.0f) return 0.0f;
    if (z > 88.0f) return z;
    return z / (1.0f + expf(-z));
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)

// Exact power-of-2 input prescaling keeps hi & residual lo out of FP16 subnormals
// while needing ONLY ONE FP32 accumulator array (64 regs/thread, 0 spills)!
constexpr float kScaleA = 4.0f;
constexpr float kScaleB = 8.0f;
constexpr float kInvScaleAB = 1.0f / (kScaleA * kScaleB);  // 2^-5 exact

__device__ __forceinline__ void split_scaled_f4(
    float4 v,
    float scale,
    half* dst_hi,
    half* dst_lo) {
    const float s0 = v.x * scale;
    const float s1 = v.y * scale;
    const float s2 = v.z * scale;
    const float s3 = v.w * scale;
    const half2 h01 = __floats2half2_rn(s0, s1);
    const half2 h23 = __floats2half2_rn(s2, s3);
    const float2 f01 = __half22float2(h01);
    const float2 f23 = __half22float2(h23);
    const half2 l01 = __floats2half2_rn(s0 - f01.x, s1 - f01.y);
    const half2 l23 = __floats2half2_rn(s2 - f23.x, s3 - f23.y);
    reinterpret_cast<half2*>(dst_hi)[0] = h01;
    reinterpret_cast<half2*>(dst_hi)[1] = h23;
    reinterpret_cast<half2*>(dst_lo)[0] = l01;
    reinterpret_cast<half2*>(dst_lo)[1] = l23;
}

__device__ __forceinline__ void ldmatrix_x4_row(
    uint32_t& r0,
    uint32_t& r1,
    uint32_t& r2,
    uint32_t& r3,
    const void* smem_ptr) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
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
    const void* smem_ptr) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr));
}

__device__ __forceinline__ void mma_m16n8k8_f32_f16(
    float& d0,
    float& d1,
    float& d2,
    float& d3,
    uint32_t a0,
    uint32_t a1,
    uint32_t b0) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(b0));
}

#endif

// ============================================================================
// SM 7.5+ Tensor Core Stage 1: Paired Gate + Up + Fused SiLU
// Computes hidden[BM, 32] = silu(x @ W_gate) * (x @ W_up) in ONE kernel!
// - Template BM in {256, 128, 64}: BM=256 cuts 470 MB weight traffic in HALF (2x reads)!
// - Reads x[BM, d_model] ONCE for both W_gate and W_up!
// ============================================================================
template <int BM>
__global__ __launch_bounds__(256) void swiglu_gate_up_tc_kernel(
    const float* __restrict__ x,
    const float* __restrict__ W_gate,
    const float* __restrict__ W_up,
    float* __restrict__ hidden,
    int M,
    int d_model,
    int d_ffn) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    constexpr int BN = 32;
    constexpr int BK = 16;
    constexpr int kAPad = 24;  // 16 + 8 -> 12 banks, 0 ldmatrix bank conflicts!
    constexpr int kBPad = 40;  // 32 + 8 -> 20 banks, 0 ldmatrix.trans bank conflicts!

    __shared__ alignas(16) half sA_hi[BM][kAPad];
    __shared__ alignas(16) half sA_lo[BM][kAPad];
    __shared__ alignas(16) half sBg_hi[BK][kBPad];
    __shared__ alignas(16) half sBg_lo[BK][kBPad];
    __shared__ alignas(16) half sBu_hi[BK][kBPad];
    __shared__ alignas(16) half sBu_lo[BK][kBPad];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;   // 0..7
    const int lane = tid & 31;      // 0..31
    const int block_m = static_cast<int>(blockIdx.y) * BM;
    const int block_n = static_cast<int>(blockIdx.x) * BN;

    // 8 warps span BM rows: each warp owns (BM / 8) rows x 32 cols
    constexpr int kWarpRows = BM / 8;         // 32 (if BM=256), 16 (if BM=128)
    constexpr int kMmaM = kWarpRows / 16;     // 2 (if BM=256), 1 (if BM=128)
    const int warp_row = warp_id * kWarpRows;

    float acc_g[kMmaM][4][4];
    float acc_u[kMmaM][4][4];
    #pragma unroll
    for (int im = 0; im < kMmaM; ++im) {
        #pragma unroll
        for (int in = 0; in < 4; ++in) {
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                acc_g[im][in][e] = 0.0f;
                acc_u[im][in][e] = 0.0f;
            }
        }
    }

    // Load mapping for sA[BM][16]: 4 threads per row (c = (tid & 3) * 4), 64 rows per pass
    const int a_r0 = tid >> 2;        // 0..63
    const int a_c4 = (tid & 3) << 2;  // 0, 4, 8, 12
    constexpr int kAPasses = BM / 64;

    // Load mapping for sBg[16][32] (tid < 128) & sBu[16][32] (tid >= 128): 8 threads per row
    const bool is_up_loader = (tid >= 128);
    const int b_tid = tid & 127;
    const int b_r = b_tid >> 3;        // 0..15
    const int b_c4 = (b_tid & 7) << 2; // 0..28

    const int r8 = lane & 7;
    const int j4 = lane >> 3;

    const float* W_src = is_up_loader ? W_up : W_gate;
    half (*dst_hi)[kBPad] = is_up_loader ? sBu_hi : sBg_hi;
    half (*dst_lo)[kBPad] = is_up_loader ? sBu_lo : sBg_lo;

    for (int k0 = 0; k0 < d_model; k0 += BK) {
        #pragma unroll
        for (int p = 0; p < kAPasses; ++p) {
            const int r = a_r0 + p * 64;
            const float4 vx = __ldg(reinterpret_cast<const float4*>(
                x + static_cast<size_t>(block_m + r) * d_model + k0 + a_c4));
            split_scaled_f4(vx, kScaleA, &sA_hi[r][a_c4], &sA_lo[r][a_c4]);
        }

        const float4 vw = __ldg(reinterpret_cast<const float4*>(
            W_src + static_cast<size_t>(k0 + b_r) * d_ffn + block_n + b_c4));
        split_scaled_f4(vw, kScaleB, &dst_hi[b_r][b_c4], &dst_lo[b_r][b_c4]);
        __syncthreads();

        #pragma unroll
        for (int kk = 0; kk < BK; kk += 8) {
            uint32_t bg_hi[4], bg_lo[4], bu_hi[4], bu_lo[4];
            ldmatrix_x4_trans(bg_hi[0], bg_hi[1], bg_hi[2], bg_hi[3], &sBg_hi[kk + r8][j4 * 8]);
            ldmatrix_x4_trans(bg_lo[0], bg_lo[1], bg_lo[2], bg_lo[3], &sBg_lo[kk + r8][j4 * 8]);
            ldmatrix_x4_trans(bu_hi[0], bu_hi[1], bu_hi[2], bu_hi[3], &sBu_hi[kk + r8][j4 * 8]);
            ldmatrix_x4_trans(bu_lo[0], bu_lo[1], bu_lo[2], bu_lo[3], &sBu_lo[kk + r8][j4 * 8]);

            if (kMmaM == 2) {
                uint32_t a_hi[4], a_lo[4];
                ldmatrix_x4_row(a_hi[0], a_hi[1], a_hi[2], a_hi[3], &sA_hi[warp_row + lane][kk]);
                ldmatrix_x4_row(a_lo[0], a_lo[1], a_lo[2], a_lo[3], &sA_lo[warp_row + lane][kk]);

                #pragma unroll
                for (int im = 0; im < kMmaM; ++im) {
                    const uint32_t ah0 = a_hi[im * 2 + 0], ah1 = a_hi[im * 2 + 1];
                    const uint32_t al0 = a_lo[im * 2 + 0], al1 = a_lo[im * 2 + 1];
                    #pragma unroll
                    for (int in = 0; in < 4; ++in) {
                        mma_m16n8k8_f32_f16(acc_g[im][in][0], acc_g[im][in][1], acc_g[im][in][2], acc_g[im][in][3], ah0, ah1, bg_hi[in]);
                        mma_m16n8k8_f32_f16(acc_g[im][in][0], acc_g[im][in][1], acc_g[im][in][2], acc_g[im][in][3], ah0, ah1, bg_lo[in]);
                        mma_m16n8k8_f32_f16(acc_g[im][in][0], acc_g[im][in][1], acc_g[im][in][2], acc_g[im][in][3], al0, al1, bg_hi[in]);

                        mma_m16n8k8_f32_f16(acc_u[im][in][0], acc_u[im][in][1], acc_u[im][in][2], acc_u[im][in][3], ah0, ah1, bu_hi[in]);
                        mma_m16n8k8_f32_f16(acc_u[im][in][0], acc_u[im][in][1], acc_u[im][in][2], acc_u[im][in][3], ah0, ah1, bu_lo[in]);
                        mma_m16n8k8_f32_f16(acc_u[im][in][0], acc_u[im][in][1], acc_u[im][in][2], acc_u[im][in][3], al0, al1, bu_hi[in]);
                    }
                }
            } else {
                uint32_t ah0, ah1, al0, al1;
                const uint32_t addr_hi = static_cast<uint32_t>(__cvta_generic_to_shared(&sA_hi[warp_row + (lane & 15)][kk]));
                const uint32_t addr_lo = static_cast<uint32_t>(__cvta_generic_to_shared(&sA_lo[warp_row + (lane & 15)][kk]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n" : "=r"(ah0), "=r"(ah1) : "r"(addr_hi));
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n" : "=r"(al0), "=r"(al1) : "r"(addr_lo));
                #pragma unroll
                for (int in = 0; in < 4; ++in) {
                    mma_m16n8k8_f32_f16(acc_g[0][in][0], acc_g[0][in][1], acc_g[0][in][2], acc_g[0][in][3], ah0, ah1, bg_hi[in]);
                    mma_m16n8k8_f32_f16(acc_g[0][in][0], acc_g[0][in][1], acc_g[0][in][2], acc_g[0][in][3], ah0, ah1, bg_lo[in]);
                    mma_m16n8k8_f32_f16(acc_g[0][in][0], acc_g[0][in][1], acc_g[0][in][2], acc_g[0][in][3], al0, al1, bg_hi[in]);

                    mma_m16n8k8_f32_f16(acc_u[0][in][0], acc_u[0][in][1], acc_u[0][in][2], acc_u[0][in][3], ah0, ah1, bu_hi[in]);
                    mma_m16n8k8_f32_f16(acc_u[0][in][0], acc_u[0][in][1], acc_u[0][in][2], acc_u[0][in][3], ah0, ah1, bu_lo[in]);
                    mma_m16n8k8_f32_f16(acc_u[0][in][0], acc_u[0][in][1], acc_u[0][in][2], acc_u[0][in][3], al0, al1, bu_hi[in]);
                }
            }
        }
        __syncthreads();
    }

    const int gid = lane >> 2;
    const int tid4 = lane & 3;
    #pragma unroll
    for (int im = 0; im < kMmaM; ++im) {
        const int r0 = block_m + warp_row + im * 16 + gid;
        const int r1 = r0 + 8;
        #pragma unroll
        for (int in = 0; in < 4; ++in) {
            const int c0 = block_n + in * 8 + tid4 * 2;
            const float g00 = acc_g[im][in][0] * kInvScaleAB;
            const float g01 = acc_g[im][in][1] * kInvScaleAB;
            const float g10 = acc_g[im][in][2] * kInvScaleAB;
            const float g11 = acc_g[im][in][3] * kInvScaleAB;
            const float u00 = acc_u[im][in][0] * kInvScaleAB;
            const float u01 = acc_u[im][in][1] * kInvScaleAB;
            const float u10 = acc_u[im][in][2] * kInvScaleAB;
            const float u11 = acc_u[im][in][3] * kInvScaleAB;
            *reinterpret_cast<float2*>(hidden + static_cast<size_t>(r0) * d_ffn + c0) =
                make_float2(silu_f32(g00) * u00, silu_f32(g01) * u01);
            *reinterpret_cast<float2*>(hidden + static_cast<size_t>(r1) * d_ffn + c0) =
                make_float2(silu_f32(g10) * u10, silu_f32(g11) * u11);
        }
    }
#else
    (void)x; (void)W_gate; (void)W_up; (void)hidden; (void)M; (void)d_model; (void)d_ffn;
#endif
}

// ============================================================================
// SM 7.5+ Tensor Core Stage 2: Down Projection (output[M, d_model] = hidden @ W_down)
// - BM in {256, 128}, BN = 64, BK = 16 (28.5 KiB static smem when BM=256!)
// ============================================================================
template <int BM>
__global__ __launch_bounds__(256) void swiglu_down_tc_kernel(
    const float* __restrict__ hidden,
    const float* __restrict__ W_down,
    float* __restrict__ output,
    int M,
    int d_ffn,
    int d_model) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    constexpr int BN = 64;
    constexpr int BK = 16;
    constexpr int kAPad = 24;
    constexpr int kBPad = 72;  // 64 + 8 -> 36 banks, 0 ldmatrix.trans bank conflicts!

    __shared__ alignas(16) half sA_hi[BM][kAPad];
    __shared__ alignas(16) half sA_lo[BM][kAPad];
    __shared__ alignas(16) half sB_hi[BK][kBPad];
    __shared__ alignas(16) half sB_lo[BK][kBPad];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;       // 0..7
    const int lane = tid & 31;          // 0..31
    const int warp_m_idx = warp_id >> 1;  // 0..3
    const int warp_n_idx = warp_id & 1;   // 0..1

    constexpr int kWarpRows = BM / 4;   // 64 (if BM=256), 32 (if BM=128)
    constexpr int kMmaM = kWarpRows / 16; // 4 (if BM=256), 2 (if BM=128)
    const int warp_row = warp_m_idx * kWarpRows;
    const int warp_col = warp_n_idx * 32;

    const int block_m = static_cast<int>(blockIdx.y) * BM;
    const int block_n = static_cast<int>(blockIdx.x) * BN;

    float acc[kMmaM][4][4];
    #pragma unroll
    for (int im = 0; im < kMmaM; ++im)
        #pragma unroll
        for (int in = 0; in < 4; ++in)
            #pragma unroll
            for (int e = 0; e < 4; ++e)
                acc[im][in][e] = 0.0f;

    const int a_r0 = tid >> 2;        // 0..63
    const int a_c4 = (tid & 3) << 2;  // 0..12
    constexpr int kAPasses = BM / 64;

    // 256 threads load 16 x 64 = 1024 floats = 256 float4s (1 float4 per thread!)
    const int b_r = tid >> 4;         // 0..15
    const int b_c4 = (tid & 15) << 2; // 0..60

    const int r8 = lane & 7;
    const int j4 = lane >> 3;

    for (int k0 = 0; k0 < d_ffn; k0 += BK) {
        #pragma unroll
        for (int p = 0; p < kAPasses; ++p) {
            const int r = a_r0 + p * 64;
            const float4 vh = __ldg(reinterpret_cast<const float4*>(
                hidden + static_cast<size_t>(block_m + r) * d_ffn + k0 + a_c4));
            split_scaled_f4(vh, kScaleA, &sA_hi[r][a_c4], &sA_lo[r][a_c4]);
        }

        const float4 vw = __ldg(reinterpret_cast<const float4*>(
            W_down + static_cast<size_t>(k0 + b_r) * d_model + block_n + b_c4));
        split_scaled_f4(vw, kScaleB, &sB_hi[b_r][b_c4], &sB_lo[b_r][b_c4]);
        __syncthreads();

        #pragma unroll
        for (int kk = 0; kk < BK; kk += 8) {
            uint32_t b_hi[4], b_lo[4];
            ldmatrix_x4_trans(b_hi[0], b_hi[1], b_hi[2], b_hi[3], &sB_hi[kk + r8][warp_col + j4 * 8]);
            ldmatrix_x4_trans(b_lo[0], b_lo[1], b_lo[2], b_lo[3], &sB_lo[kk + r8][warp_col + j4 * 8]);

            #pragma unroll
            for (int grp = 0; grp < kMmaM / 2; ++grp) {
                uint32_t a_hi[4], a_lo[4];
                ldmatrix_x4_row(a_hi[0], a_hi[1], a_hi[2], a_hi[3],
                                &sA_hi[warp_row + grp * 32 + lane][kk]);
                ldmatrix_x4_row(a_lo[0], a_lo[1], a_lo[2], a_lo[3],
                                &sA_lo[warp_row + grp * 32 + lane][kk]);
                #pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int im = grp * 2 + sub;
                    const uint32_t ah0 = a_hi[sub * 2 + 0], ah1 = a_hi[sub * 2 + 1];
                    const uint32_t al0 = a_lo[sub * 2 + 0], al1 = a_lo[sub * 2 + 1];
                    #pragma unroll
                    for (int in = 0; in < 4; ++in) {
                        mma_m16n8k8_f32_f16(acc[im][in][0], acc[im][in][1], acc[im][in][2], acc[im][in][3], ah0, ah1, b_hi[in]);
                        mma_m16n8k8_f32_f16(acc[im][in][0], acc[im][in][1], acc[im][in][2], acc[im][in][3], ah0, ah1, b_lo[in]);
                        mma_m16n8k8_f32_f16(acc[im][in][0], acc[im][in][1], acc[im][in][2], acc[im][in][3], al0, al1, b_hi[in]);
                    }
                }
            }
        }
        __syncthreads();
    }

    const int gid = lane >> 2;
    const int tid4 = lane & 3;
    #pragma unroll
    for (int im = 0; im < kMmaM; ++im) {
        const int r0 = block_m + warp_row + im * 16 + gid;
        const int r1 = r0 + 8;
        #pragma unroll
        for (int in = 0; in < 4; ++in) {
            const int c0 = block_n + warp_col + in * 8 + tid4 * 2;
            *reinterpret_cast<float2*>(output + static_cast<size_t>(r0) * d_model + c0) =
                make_float2(acc[im][in][0] * kInvScaleAB, acc[im][in][1] * kInvScaleAB);
            *reinterpret_cast<float2*>(output + static_cast<size_t>(r1) * d_model + c0) =
                make_float2(acc[im][in][2] * kInvScaleAB, acc[im][in][3] * kInvScaleAB);
        }
    }
#else
    (void)hidden; (void)W_down; (void)output; (void)M; (void)d_ffn; (void)d_model;
#endif
}

// ============================================================================
// Double-Buffered FP32 SIMT Path (for compute_52 PTX AND arbitrary odd shapes!)
// - Stage 1 Paired Gate+Up: BM=128, BN=64, BK=8 (256 threads, 8x4 gate + 8x4 up = 64 acc regs!)
// - Stage 2 Down          : BM=128, BN=128, BK=8 (256 threads, 8x8 = 64 acc regs!)
// ============================================================================
constexpr int kSimtBM = 128;
constexpr int kSimtBK = 8;

__device__ __forceinline__ float4 fetch_row_128x8(
    const float* __restrict__ mat,
    int rows,
    int cols,
    int block_row,
    int k_base,
    int tid,
    bool vec4_ok) {
    const int r = tid >> 1;        // 0..127
    const int c = (tid & 1) << 2;  // 0 or 4
    const int gr = block_row + r;
    if (vec4_ok && gr < rows && k_base + kSimtBK <= cols) {
        return __ldg(reinterpret_cast<const float4*>(
            mat + static_cast<size_t>(gr) * cols + k_base + c));
    }
    float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (gr < rows) {
        if (k_base + c + 0 < cols) v.x = __ldg(&mat[static_cast<size_t>(gr) * cols + k_base + c + 0]);
        if (k_base + c + 1 < cols) v.y = __ldg(&mat[static_cast<size_t>(gr) * cols + k_base + c + 1]);
        if (k_base + c + 2 < cols) v.z = __ldg(&mat[static_cast<size_t>(gr) * cols + k_base + c + 2]);
        if (k_base + c + 3 < cols) v.w = __ldg(&mat[static_cast<size_t>(gr) * cols + k_base + c + 3]);
    }
    return v;
}

__device__ __forceinline__ void store_trans_128x8(
    float4 v,
    float smem[kSimtBK][kSimtBM + 4],
    int tid) {
    const int r = tid >> 1;
    const int c = (tid & 1) << 2;
    smem[c + 0][r] = v.x;
    smem[c + 1][r] = v.y;
    smem[c + 2][r] = v.z;
    smem[c + 3][r] = v.w;
}

__global__ __launch_bounds__(256) void swiglu_gate_up_simt_kernel(
    const float* __restrict__ x,
    const float* __restrict__ W_gate,
    const float* __restrict__ W_up,
    float* __restrict__ hidden,
    int M,
    int d_model,
    int d_ffn,
    bool vec4_x,
    bool vec4_w) {
    constexpr int BN = 64;
    __shared__ alignas(16) float As[2][kSimtBK][kSimtBM + 4];
    __shared__ alignas(16) float Bgs[2][kSimtBK][BN + 4];
    __shared__ alignas(16) float Bus[2][kSimtBK][BN + 4];

    const int tid = static_cast<int>(threadIdx.x);
    const int ty = tid >> 4;   // 0..15 (rows: ty*4 and ty*4+64)
    const int tx = tid & 15;   // 0..15 (cols: tx*4 in 0..60)
    const int block_m = static_cast<int>(blockIdx.y) * kSimtBM;
    const int block_n = static_cast<int>(blockIdx.x) * BN;

    float acc_g[8][4];
    float acc_u[8][4];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc_g[i][j] = 0.0f;
            acc_u[i][j] = 0.0f;
        }
    }

    // For B[8][64] = 512 floats = 128 float4s: tid < 128 loads W_gate, tid >= 128 loads W_up!
    const bool is_up = (tid >= 128);
    const int b_tid = tid & 127;
    const int b_r = b_tid >> 4;         // 0..7
    const int b_c = (b_tid & 15) << 2;  // 0..60

    auto fetch_b64 = [&](int k_base) -> float4 {
        const float* W = is_up ? W_up : W_gate;
        const int gk = k_base + b_r;
        const int gc = block_n + b_c;
        if (vec4_w && gk < d_model && gc + 4 <= d_ffn) {
            return __ldg(reinterpret_cast<const float4*>(W + static_cast<size_t>(gk) * d_ffn + gc));
        }
        float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (gk < d_model) {
            if (gc + 0 < d_ffn) v.x = __ldg(&W[static_cast<size_t>(gk) * d_ffn + gc + 0]);
            if (gc + 1 < d_ffn) v.y = __ldg(&W[static_cast<size_t>(gk) * d_ffn + gc + 1]);
            if (gc + 2 < d_ffn) v.z = __ldg(&W[static_cast<size_t>(gk) * d_ffn + gc + 2]);
            if (gc + 3 < d_ffn) v.w = __ldg(&W[static_cast<size_t>(gk) * d_ffn + gc + 3]);
        }
        return v;
    };

    const int num_k_tiles = (d_model + kSimtBK - 1) / kSimtBK;
    float4 ldg_a = fetch_row_128x8(x, M, d_model, block_m, 0, tid, vec4_x);
    float4 ldg_b = fetch_b64(0);
    store_trans_128x8(ldg_a, As[0], tid);
    *reinterpret_cast<float4*>(&(is_up ? Bus : Bgs)[0][b_r][b_c]) = ldg_b;
    __syncthreads();

    for (int kt = 0; kt < num_k_tiles; ++kt) {
        const int cur = kt & 1;
        const int nxt = cur ^ 1;
        if (kt + 1 < num_k_tiles) {
            const int nk = (kt + 1) * kSimtBK;
            ldg_a = fetch_row_128x8(x, M, d_model, block_m, nk, tid, vec4_x);
            ldg_b = fetch_b64(nk);
        }

        #pragma unroll
        for (int k = 0; k < kSimtBK; ++k) {
            float ra[8];
            *reinterpret_cast<float4*>(&ra[0]) = *reinterpret_cast<const float4*>(&As[cur][k][ty * 4]);
            *reinterpret_cast<float4*>(&ra[4]) = *reinterpret_cast<const float4*>(&As[cur][k][ty * 4 + 64]);
            const float4 rbg = *reinterpret_cast<const float4*>(&Bgs[cur][k][tx * 4]);
            const float4 rbu = *reinterpret_cast<const float4*>(&Bus[cur][k][tx * 4]);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                acc_g[i][0] = fmaf(ra[i], rbg.x, acc_g[i][0]);
                acc_g[i][1] = fmaf(ra[i], rbg.y, acc_g[i][1]);
                acc_g[i][2] = fmaf(ra[i], rbg.z, acc_g[i][2]);
                acc_g[i][3] = fmaf(ra[i], rbg.w, acc_g[i][3]);
                acc_u[i][0] = fmaf(ra[i], rbu.x, acc_u[i][0]);
                acc_u[i][1] = fmaf(ra[i], rbu.y, acc_u[i][1]);
                acc_u[i][2] = fmaf(ra[i], rbu.z, acc_u[i][2]);
                acc_u[i][3] = fmaf(ra[i], rbu.w, acc_u[i][3]);
            }
        }

        if (kt + 1 < num_k_tiles) {
            store_trans_128x8(ldg_a, As[nxt], tid);
            *reinterpret_cast<float4*>(&(is_up ? Bus : Bgs)[nxt][b_r][b_c]) = ldg_b;
        }
        __syncthreads();
    }

    const int c0 = block_n + tx * 4;
    #pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r = block_m + sub * 64 + ty * 4 + i;
            if (r < M) {
                const int ii = sub * 4 + i;
                const float h0 = silu_f32(acc_g[ii][0]) * acc_u[ii][0];
                const float h1 = silu_f32(acc_g[ii][1]) * acc_u[ii][1];
                const float h2 = silu_f32(acc_g[ii][2]) * acc_u[ii][2];
                const float h3 = silu_f32(acc_g[ii][3]) * acc_u[ii][3];
                if (vec4_w && c0 + 4 <= d_ffn) {
                    *reinterpret_cast<float4*>(hidden + static_cast<size_t>(r) * d_ffn + c0) =
                        make_float4(h0, h1, h2, h3);
                } else {
                    if (c0 + 0 < d_ffn) hidden[static_cast<size_t>(r) * d_ffn + c0 + 0] = h0;
                    if (c0 + 1 < d_ffn) hidden[static_cast<size_t>(r) * d_ffn + c0 + 1] = h1;
                    if (c0 + 2 < d_ffn) hidden[static_cast<size_t>(r) * d_ffn + c0 + 2] = h2;
                    if (c0 + 3 < d_ffn) hidden[static_cast<size_t>(r) * d_ffn + c0 + 3] = h3;
                }
            }
        }
    }
}

__global__ __launch_bounds__(256) void swiglu_down_simt_kernel(
    const float* __restrict__ hidden,
    const float* __restrict__ W_down,
    float* __restrict__ output,
    int M,
    int d_ffn,
    int d_model,
    bool vec4_h,
    bool vec4_out) {
    constexpr int BN = 128;
    __shared__ alignas(16) float As[2][kSimtBK][kSimtBM + 4];
    __shared__ alignas(16) float Bs[2][kSimtBK][BN + 4];

    const int tid = static_cast<int>(threadIdx.x);
    const int ty = tid >> 4;
    const int tx = tid & 15;
    const int block_m = static_cast<int>(blockIdx.y) * kSimtBM;
    const int block_n = static_cast<int>(blockIdx.x) * BN;

    float acc[8][8];
    #pragma unroll
    for (int i = 0; i < 8; ++i)
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            acc[i][j] = 0.0f;

    // B[8][128] = 1024 floats = 256 float4s (1 float4 per thread!)
    const int b_r = tid >> 5;         // 0..7
    const int b_c = (tid & 31) << 2;  // 0..124

    auto fetch_b128 = [&](int k_base) -> float4 {
        const int gk = k_base + b_r;
        const int gc = block_n + b_c;
        if (vec4_out && gk < d_ffn && gc + 4 <= d_model) {
            return __ldg(reinterpret_cast<const float4*>(
                W_down + static_cast<size_t>(gk) * d_model + gc));
        }
        float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (gk < d_ffn) {
            if (gc + 0 < d_model) v.x = __ldg(&W_down[static_cast<size_t>(gk) * d_model + gc + 0]);
            if (gc + 1 < d_model) v.y = __ldg(&W_down[static_cast<size_t>(gk) * d_model + gc + 1]);
            if (gc + 2 < d_model) v.z = __ldg(&W_down[static_cast<size_t>(gk) * d_model + gc + 2]);
            if (gc + 3 < d_model) v.w = __ldg(&W_down[static_cast<size_t>(gk) * d_model + gc + 3]);
        }
        return v;
    };

    const int num_k_tiles = (d_ffn + kSimtBK - 1) / kSimtBK;
    float4 ldg_a = fetch_row_128x8(hidden, M, d_ffn, block_m, 0, tid, vec4_h);
    float4 ldg_b = fetch_b128(0);
    store_trans_128x8(ldg_a, As[0], tid);
    *reinterpret_cast<float4*>(&Bs[0][b_r][b_c]) = ldg_b;
    __syncthreads();

    for (int kt = 0; kt < num_k_tiles; ++kt) {
        const int cur = kt & 1;
        const int nxt = cur ^ 1;
        if (kt + 1 < num_k_tiles) {
            const int nk = (kt + 1) * kSimtBK;
            ldg_a = fetch_row_128x8(hidden, M, d_ffn, block_m, nk, tid, vec4_h);
            ldg_b = fetch_b128(nk);
        }

        #pragma unroll
        for (int k = 0; k < kSimtBK; ++k) {
            float ra[8], rb[8];
            *reinterpret_cast<float4*>(&ra[0]) = *reinterpret_cast<const float4*>(&As[cur][k][ty * 4]);
            *reinterpret_cast<float4*>(&ra[4]) = *reinterpret_cast<const float4*>(&As[cur][k][ty * 4 + 64]);
            *reinterpret_cast<float4*>(&rb[0]) = *reinterpret_cast<const float4*>(&Bs[cur][k][tx * 4]);
            *reinterpret_cast<float4*>(&rb[4]) = *reinterpret_cast<const float4*>(&Bs[cur][k][tx * 4 + 64]);
            #pragma unroll
            for (int i = 0; i < 8; ++i)
                #pragma unroll
                for (int j = 0; j < 8; ++j)
                    acc[i][j] = fmaf(ra[i], rb[j], acc[i][j]);
        }

        if (kt + 1 < num_k_tiles) {
            store_trans_128x8(ldg_a, As[nxt], tid);
            *reinterpret_cast<float4*>(&Bs[nxt][b_r][b_c]) = ldg_b;
        }
        __syncthreads();
    }

    #pragma unroll
    for (int sub_m = 0; sub_m < 2; ++sub_m) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r = block_m + sub_m * 64 + ty * 4 + i;
            if (r < M) {
                const int ii = sub_m * 4 + i;
                #pragma unroll
                for (int sub_n = 0; sub_n < 2; ++sub_n) {
                    const int c = block_n + sub_n * 64 + tx * 4;
                    const int jj = sub_n * 4;
                    if (vec4_out && c + 4 <= d_model) {
                        *reinterpret_cast<float4*>(output + static_cast<size_t>(r) * d_model + c) =
                            make_float4(acc[ii][jj + 0], acc[ii][jj + 1], acc[ii][jj + 2], acc[ii][jj + 3]);
                    } else {
                        for (int u = 0; u < 4; ++u) {
                            if (c + u < d_model) {
                                output[static_cast<size_t>(r) * d_model + c + u] = acc[ii][jj + u];
                            }
                        }
                    }
                }
            }
        }
    }
}

inline bool has_sm75_tc_ptx() {
    static int cached = -1;
    if (cached < 0) {
        cudaFuncAttributes attr{};
        const cudaError_t err = cudaFuncGetAttributes(
            &attr, reinterpret_cast<const void*>(swiglu_gate_up_tc_kernel<SWIGLU_TC_BM>));
        cached = (err == cudaSuccess && attr.ptxVersion >= 75) ? 1 : 0;
    }
    return cached == 1;
}

inline bool is_16b_aligned(const void* p) {
    return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u;
}

}  // namespace

extern "C" void solve(
    const float* x,
    const float* W_gate,
    const float* W_up,
    const float* W_down,
    float* output,
    int M,
    int d_model,
    int d_ffn) {
    if (M <= 0 || d_model <= 0 || d_ffn <= 0) {
        return;
    }

    float* hidden = ensure_hidden_ws(static_cast<size_t>(M) * static_cast<size_t>(d_ffn));

    const bool all_aligned16 =
        is_16b_aligned(x) && is_16b_aligned(W_gate) && is_16b_aligned(W_up) &&
        is_16b_aligned(W_down) && is_16b_aligned(output) && is_16b_aligned(hidden);

    if (has_sm75_tc_ptx() && all_aligned16 &&
        ((d_model & 63) == 0) && ((d_ffn & 31) == 0)) {
        if ((M % SWIGLU_TC_BM) == 0) {
            const dim3 grid1(static_cast<unsigned>(d_ffn / 32),
                             static_cast<unsigned>(M / SWIGLU_TC_BM));
            swiglu_gate_up_tc_kernel<SWIGLU_TC_BM><<<grid1, 256>>>(
                x, W_gate, W_up, hidden, M, d_model, d_ffn);

            const dim3 grid2(static_cast<unsigned>(d_model / 64),
                             static_cast<unsigned>(M / SWIGLU_TC_BM));
            swiglu_down_tc_kernel<SWIGLU_TC_BM><<<grid2, 256>>>(
                hidden, W_down, output, M, d_ffn, d_model);
            return;
        }
        if ((M % 128) == 0) {
            const dim3 grid1(static_cast<unsigned>(d_ffn / 32),
                             static_cast<unsigned>(M / 128));
            swiglu_gate_up_tc_kernel<128><<<grid1, 256>>>(
                x, W_gate, W_up, hidden, M, d_model, d_ffn);

            const dim3 grid2(static_cast<unsigned>(d_model / 64),
                             static_cast<unsigned>(M / 128));
            swiglu_down_tc_kernel<128><<<grid2, 256>>>(
                hidden, W_down, output, M, d_ffn, d_model);
            return;
        }
    }

    const bool vec4_x = ((d_model & 3) == 0) && is_16b_aligned(x);
    const bool vec4_w = ((d_ffn & 3) == 0) && is_16b_aligned(W_gate) &&
                        is_16b_aligned(W_up) && is_16b_aligned(hidden);
    const bool vec4_h = ((d_ffn & 3) == 0) && is_16b_aligned(hidden);
    const bool vec4_out = ((d_model & 3) == 0) && is_16b_aligned(W_down) &&
                          is_16b_aligned(output);

    const dim3 grid1(static_cast<unsigned>((d_ffn + 63) / 64),
                     static_cast<unsigned>((M + kSimtBM - 1) / kSimtBM));
    swiglu_gate_up_simt_kernel<<<grid1, 256>>>(
        x, W_gate, W_up, hidden, M, d_model, d_ffn, vec4_x, vec4_w);

    const dim3 grid2(static_cast<unsigned>((d_model + 127) / 128),
                     static_cast<unsigned>((M + kSimtBM - 1) / kSimtBM));
    swiglu_down_simt_kernel<<<grid2, 256>>>(
        hidden, W_down, output, M, d_ffn, d_model, vec4_h, vec4_out);
}
