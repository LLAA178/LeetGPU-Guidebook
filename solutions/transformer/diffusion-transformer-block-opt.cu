// Diffusion Transformer Block — Fused Dual-Path CUDA Optimization
//
// End-to-end fused pipeline with zero transpose kernels, zero materialized
// [B*H, S, S] attention matrix, lifetime-multiplexed workspace, and automatic
// runtime dispatch via cudaFuncGetAttributes between:
//   - SM 7.5+ Tensor Core Path:
//       * One-pass `dit_pack_weights_h8_kernel` packs W_qkv, W_o, W_fc1, W_fc2
//         into 16B `uint4` (8 x FP16) vectors ONCE per solve()
//       * Fused LayerNorm + adaLN modulation writes `uint4` (8 x FP16) h1 / h2 directly
//       * Double-buffered XOR-swizzled 1-MMA NT-GEMMs (`BM=128, BN=128, BK=32`,
//         256 threads, 32.0 KiB smem -> 2 blocks/SM, 0 spills, 1 sync/tile!)
//       * 1-MMA FlashAttention (`BM=64, BN=64, DH=64`, 128 threads, 16.0 KiB
//         register-Q + parallel K/V XOR-swizzled smem -> 4 blocks/SM, 0 spills!)
//   - Default PTX (compute_52 JIT) Double-Buffered SIMT Path:
//       * Double-buffered 8x8 register-blocked NT-GEMMs (`BM=128, BN=128, BK=8`)
//       * Online-softmax FlashAttention (`BM=32, BN=32, DH=64`) in registers + smem

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

namespace {

constexpr int kD = 512;
constexpr int kH = 8;
constexpr int kDH = 64;
constexpr int kMLP = 2048;
constexpr float kEps = 1e-6f;
constexpr float kAttnScale = 0.125f;  // 1 / sqrt(64)

// Packed weight offsets (in float elements)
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

// Pre-packed FP16 weight offsets (in uint4 = 8 halves elements)
constexpr size_t kU4WQkv = (3 * kD * kD) / 8;           // 98,304
constexpr size_t kU4WO   = (kD * kD) / 8;               // 32,768
constexpr size_t kU4WFc1 = (kMLP * kD) / 8;             // 131,072
constexpr size_t kU4WFc2 = (kD * kMLP) / 8;             // 131,072
constexpr size_t kTotalWeightU4 = kU4WQkv + kU4WO + kU4WFc1 + kU4WFc2;  // 393,216 (6.29 MiB)

enum EpilogueMode : int {
    kEpiQKVHeadMajorH8 = 0,
    kEpiGatedResF32    = 1,
    kEpiGeluTanhH8     = 2
};

__device__ __forceinline__ float gelu_tanh_fn(float z) {
    const float z3 = z * z * z;
    const float inner = 0.7978845608028654f * (z + 0.044715f * z3);
    // Fast rational / exp2f tanh: tanh(x) = 1 - 2 / (exp(2x) + 1), clamped for large |x|
    const float two_x = fminf(fmaxf(2.0f * inner, -20.0f), 20.0f);
    const float e2x = __expf(two_x);
    const float th = (e2x - 1.0f) / (e2x + 1.0f);
    return 0.5f * z * (1.0f + th);
}

__device__ __forceinline__ uint32_t pack_half2_bits(float a, float b) {
    const half2 h = __floats2half2_rn(a, b);
    uint32_t u = 0;
    memcpy(&u, &h, sizeof(uint32_t));
    return u;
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
__device__ __forceinline__ void ldmatrix_x4(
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

__device__ __forceinline__ void mma_m16n8k8_f32(
    float (&d)[4],
    uint32_t a0,
    uint32_t a1,
    uint32_t b0) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(b0));
}

__device__ __forceinline__ void mma_m16n8k16_f32(
    float (&d)[4],
    uint32_t a0,
    uint32_t a1,
    uint32_t a2,
    uint32_t a3,
    uint32_t b0,
    uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%7, %8}, {%9}, {%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(b0), "r"(a2), "r"(a3), "r"(b1));
}
__device__ __forceinline__ uint4 load_pack_f32x8(const float* ptr, bool aligned16) {
    if (aligned16) {
        const float4 v0 = __ldg(reinterpret_cast<const float4*>(ptr));
        const float4 v1 = __ldg(reinterpret_cast<const float4*>(ptr + 4));
        return make_uint4(
            pack_half2_bits(v0.x, v0.y),
            pack_half2_bits(v0.z, v0.w),
            pack_half2_bits(v1.x, v1.y),
            pack_half2_bits(v1.z, v1.w));
    }
    return make_uint4(
        pack_half2_bits(__ldg(&ptr[0]), __ldg(&ptr[1])),
        pack_half2_bits(__ldg(&ptr[2]), __ldg(&ptr[3])),
        pack_half2_bits(__ldg(&ptr[4]), __ldg(&ptr[5])),
        pack_half2_bits(__ldg(&ptr[6]), __ldg(&ptr[7])));
}
#endif

// ============================================================================
// Kernel 0 (SM 7.5+): Pack W_qkv, W_o, W_fc1, W_fc2 from FP32 into `uint4`
// (8 x FP16) in a single coalesced pass (3.15M floats = 12.6 MB read + 6.3 MB write).
// ============================================================================

__global__ __launch_bounds__(256) void dit_pack_weights_h8_kernel(
    const float* __restrict__ weights,
    uint4* __restrict__ w_h8_all,
    bool aligned16) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    for (size_t idx = static_cast<size_t>(blockIdx.x) * 256u + static_cast<size_t>(threadIdx.x);
         idx < kTotalWeightU4;
         idx += static_cast<size_t>(gridDim.x) * 256u) {
        const float* src = nullptr;
        if (idx < kU4WQkv) {
            src = weights + kOffWQkv + idx * 8u;
        } else if (idx < kU4WQkv + kU4WO) {
            src = weights + kOffWO + (idx - kU4WQkv) * 8u;
        } else if (idx < kU4WQkv + kU4WO + kU4WFc1) {
            src = weights + kOffWFc1 + (idx - (kU4WQkv + kU4WO)) * 8u;
        } else {
            src = weights + kOffWFc2 + (idx - (kU4WQkv + kU4WO + kU4WFc1)) * 8u;
        }
        w_h8_all[idx] = load_pack_f32x8(src, aligned16);
    }
#else
    (void)weights; (void)w_h8_all; (void)aligned16;
#endif
}

// ============================================================================
// Kernel 1: Fused SiLU(c) + adaLN Projection (mod = SiLU(c) @ W_ada^T + b_ada)
// Reads W_ada [3072, 512] (6.29 MB) ONCE across all batch_size <= 16 samples!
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
// OutHalf == true writes `uint4` (8 x FP16) directly for Tensor Core GEMMs!
// Grid: M = batch_size * seq_len blocks, 64 threads/block (8 floats = 2 float4/thread,
// only 2 warps/block -> single `__syncthreads()` reduction!).
// ============================================================================
template <bool OutHalf>
__global__ __launch_bounds__(64) void fused_ln_modulate_kernel(
    const float* __restrict__ inp,
    const float* __restrict__ mod,
    void* __restrict__ out,
    int seq_len,
    int shift_slice,
    int scale_slice) {
    __shared__ float2 s_warp[2];
    __shared__ float2 s_stats;

    const int m = blockIdx.x;
    const int b = m / seq_len;
    const int tid = threadIdx.x;  // 0..63
    const int warp_id = tid >> 5; // 0..1
    const int lane = tid & 31;

    const float* row_in = inp + static_cast<size_t>(m) * kD + tid * 8;
    float4 v0, v1;
    if ((reinterpret_cast<uintptr_t>(row_in) & 15u) == 0u) {
        v0 = __ldg(reinterpret_cast<const float4*>(row_in));
        v1 = __ldg(reinterpret_cast<const float4*>(row_in + 4));
    } else {
        v0 = make_float4(__ldg(&row_in[0]), __ldg(&row_in[1]), __ldg(&row_in[2]), __ldg(&row_in[3]));
        v1 = make_float4(__ldg(&row_in[4]), __ldg(&row_in[5]), __ldg(&row_in[6]), __ldg(&row_in[7]));
    }

    // Single-reduction Welford/sum+sqsum with shifted first element to avoid 2nd sync!
    float sum = (v0.x + v0.y + v0.z + v0.w) + (v1.x + v1.y + v1.z + v1.w);
    float sq  = (v0.x * v0.x + v0.y * v0.y + v0.z * v0.z + v0.w * v0.w) +
                (v1.x * v1.x + v1.y * v1.y + v1.z * v1.z + v1.w * v1.w);
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        sum += __shfl_xor_sync(0xffffffffu, sum, mask);
        sq  += __shfl_xor_sync(0xffffffffu, sq, mask);
    }
    if (lane == 0) s_warp[warp_id] = make_float2(sum, sq);
    __syncthreads();
    if (tid == 0) {
        const float mean = (s_warp[0].x + s_warp[1].x) * (1.0f / 512.0f);
        const float var  = fmaxf((s_warp[0].y + s_warp[1].y) * (1.0f / 512.0f) - mean * mean, 0.0f);
        s_stats = make_float2(mean, rsqrtf(var + kEps));
    }
    __syncthreads();
    const float mean = s_stats.x;
    const float rstd = s_stats.y;

    const float* mod_b = mod + static_cast<size_t>(b) * (6 * kD);
    const float4 sh0 = __ldg(reinterpret_cast<const float4*>(mod_b + shift_slice * kD + tid * 8));
    const float4 sh1 = __ldg(reinterpret_cast<const float4*>(mod_b + shift_slice * kD + tid * 8 + 4));
    const float4 sc0 = __ldg(reinterpret_cast<const float4*>(mod_b + scale_slice * kD + tid * 8));
    const float4 sc1 = __ldg(reinterpret_cast<const float4*>(mod_b + scale_slice * kD + tid * 8 + 4));

    const float r0 = (v0.x - mean) * rstd * (1.0f + sc0.x) + sh0.x;
    const float r1 = (v0.y - mean) * rstd * (1.0f + sc0.y) + sh0.y;
    const float r2 = (v0.z - mean) * rstd * (1.0f + sc0.z) + sh0.z;
    const float r3 = (v0.w - mean) * rstd * (1.0f + sc0.w) + sh0.w;
    const float r4 = (v1.x - mean) * rstd * (1.0f + sc1.x) + sh1.x;
    const float r5 = (v1.y - mean) * rstd * (1.0f + sc1.y) + sh1.y;
    const float r6 = (v1.z - mean) * rstd * (1.0f + sc1.z) + sh1.z;
    const float r7 = (v1.w - mean) * rstd * (1.0f + sc1.w) + sh1.w;

    if (OutHalf) {
        uint4* out_h8 = static_cast<uint4*>(out);
        out_h8[static_cast<size_t>(m) * (kD / 8) + tid] = make_uint4(
            pack_half2_bits(r0, r1),
            pack_half2_bits(r2, r3),
            pack_half2_bits(r4, r5),
            pack_half2_bits(r6, r7));
    } else {
        float* out_f = static_cast<float*>(out);
        *reinterpret_cast<float4*>(out_f + static_cast<size_t>(m) * kD + tid * 8) =
            make_float4(r0, r1, r2, r3);
        *reinterpret_cast<float4*>(out_f + static_cast<size_t>(m) * kD + tid * 8 + 4) =
            make_float4(r4, r5, r6, r7);
    }
}

// ============================================================================
// Engine 1A (SM 7.5+ Tensor Core):
// Double-Buffered XOR-Swizzled 1-MMA NT-GEMM (`BM=128, BN=128, BK=32`, 256 threads)
//   - Both A [M, K] and B [N, K] are pre-packed as `uint4` (8 x FP16)!
//   - `32.0 KiB` static smem, `<= 128` regs/thread -> 2 blocks (512 threads) / SM, 0 spills!
//   - Epilogue writes:
//       * `kEpiQKVHeadMajorH8`: `half2` (`uint32_t`) directly to head-major Q, K, V [B*8, S, 64]
//       * `kEpiGeluTanhH8`:     `half2` (`uint32_t`) directly to token-major fc1 [M, 2048]
//       * `kEpiGatedResF32`:    `float2` to x1 / output with gated residual!
// ============================================================================
constexpr int kTcBM = 128;
constexpr int kTcBN = 128;

template <int Mode>
__device__ __forceinline__ void apply_tc_epilogue_pair(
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
    void* __restrict__ out) {
    const float2 bv = __ldg(reinterpret_cast<const float2*>(bias + col));
    float v0 = acc0 + bv.x;
    float v1 = acc1 + bv.y;

    if (Mode == kEpiQKVHeadMajorH8) {
        const int b = row / seq_len;
        const int s = row % seq_len;
        const int qkv_part = col >> 9;          // 0 (Q), 1 (K), 2 (V)
        const int rem = col & 511;
        const int h = rem >> 6;                 // 0..7
        const int dh_pair = (rem & 63) >> 1;    // 0..31 (uint32_t = half2 index)
        uint32_t* dst_part = static_cast<uint32_t*>(out) + static_cast<size_t>(qkv_part) * M * (kD / 2);
        const size_t idx = (static_cast<size_t>(b * kH + h) * seq_len + s) * (kDH / 2) + dh_pair;
        dst_part[idx] = pack_half2_bits(v0, v1);
    } else if (Mode == kEpiGeluTanhH8) {
        v0 = gelu_tanh_fn(v0);
        v1 = gelu_tanh_fn(v1);
        uint32_t* dst_h2 = static_cast<uint32_t*>(out);
        dst_h2[(static_cast<size_t>(row) * N + col) >> 1] = pack_half2_bits(v0, v1);
    } else {
        const int b = row / seq_len;
        const float2 g = __ldg(reinterpret_cast<const float2*>(gate_base + static_cast<size_t>(b) * (6 * kD) + col));
        const float* r_ptr = res_in + static_cast<size_t>(row) * N + col;
        float r0, r1;
        if ((reinterpret_cast<uintptr_t>(r_ptr) & 7u) == 0u) {
            const float2 rv = __ldg(reinterpret_cast<const float2*>(r_ptr));
            r0 = rv.x; r1 = rv.y;
        } else {
            r0 = __ldg(&r_ptr[0]); r1 = __ldg(&r_ptr[1]);
        }
        const float o0 = fmaf(g.x, v0, r0);
        const float o1 = fmaf(g.y, v1, r1);
        float* o_ptr = static_cast<float*>(out) + static_cast<size_t>(row) * N + col;
        if ((reinterpret_cast<uintptr_t>(o_ptr) & 7u) == 0u) {
            *reinterpret_cast<float2*>(o_ptr) = make_float2(o0, o1);
        } else {
            o_ptr[0] = o0; o_ptr[1] = o1;
        }
    }
}

template <int Mode>
__global__ __launch_bounds__(256, 2) void gemm_nt_tc_1mma_db_kernel(
    const uint4* __restrict__ A_h8,
    const uint4* __restrict__ B_h8,
    const float* __restrict__ bias,
    const float* __restrict__ res_in,
    const float* __restrict__ gate_base,
    void* __restrict__ C,
    int M,
    int N,
    int K,
    int seq_len,
    int grid_m,
    int grid_n) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    __shared__ __align__(16) uint4 sA[2][kTcBM][4];
    __shared__ __align__(16) uint4 sB[2][kTcBN][4];

    int tile_m = 0, tile_n = 0;
    swizzle_tile_2d(static_cast<int>(blockIdx.x), grid_m, grid_n, tile_m, tile_n);
    const int block_m = tile_m * kTcBM;
    const int block_n = tile_n * kTcBN;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;            // 0..7
    const int lane = tid & 31;
    const int warp_m = (warp_id >> 1) * 32;  // 0, 32, 64, 96
    const int warp_n = (warp_id & 1) * 64;   // 0 or 64

    const int ld_r0 = tid >> 2;              // 0..63
    const int ld_r1 = ld_r0 + 64;            // 64..127
    const int ld_c  = tid & 3;               // 0..3
    const int swz0  = ld_c ^ ((ld_r0 >> 1) & 3);
    const int swz1  = ld_c ^ ((ld_r1 >> 1) & 3);

    const int k_u4 = K >> 3;                 // K in {512, 2048} => exact multiple of 32!
    const int num_k_tiles = K >> 5;

    float acc[2][8][4] = {};

    // Prologue: load K-tile 0 into stage 0 (N in {512, 1536, 2048} => block_n + 128 <= N exact!)
    sA[0][ld_r0][swz0] = (block_m + ld_r0 < M)
        ? __ldg(&A_h8[static_cast<size_t>(block_m + ld_r0) * k_u4 + ld_c])
        : make_uint4(0u, 0u, 0u, 0u);
    sA[0][ld_r1][swz1] = (block_m + ld_r1 < M)
        ? __ldg(&A_h8[static_cast<size_t>(block_m + ld_r1) * k_u4 + ld_c])
        : make_uint4(0u, 0u, 0u, 0u);
    sB[0][ld_r0][swz0] = __ldg(&B_h8[static_cast<size_t>(block_n + ld_r0) * k_u4 + ld_c]);
    sB[0][ld_r1][swz1] = __ldg(&B_h8[static_cast<size_t>(block_n + ld_r1) * k_u4 + ld_c]);
    __syncthreads();

    for (int kt = 0; kt < num_k_tiles; ++kt) {
        const int cur = kt & 1;
        const int nxt = cur ^ 1;
        uint4 preA0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 preA1 = make_uint4(0u, 0u, 0u, 0u);
        uint4 preB0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 preB1 = make_uint4(0u, 0u, 0u, 0u);
        if (kt + 1 < num_k_tiles) {
            const int nc = (kt + 1) * 4 + ld_c;
            if (block_m + ld_r0 < M) preA0 = __ldg(&A_h8[static_cast<size_t>(block_m + ld_r0) * k_u4 + nc]);
            if (block_m + ld_r1 < M) preA1 = __ldg(&A_h8[static_cast<size_t>(block_m + ld_r1) * k_u4 + nc]);
            preB0 = __ldg(&B_h8[static_cast<size_t>(block_n + ld_r0) * k_u4 + nc]);
            preB1 = __ldg(&B_h8[static_cast<size_t>(block_n + ld_r1) * k_u4 + nc]);
        }

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            uint32_t fa[2][2];
            const int ar = warp_m + lane;
            ldmatrix_x4(fa[0][0], fa[0][1], fa[1][0], fa[1][1],
                        &sA[cur][ar][ks ^ ((ar >> 1) & 3)]);

            #pragma unroll
            for (int bh = 0; bh < 2; ++bh) {
                uint32_t fb[4];
                const int br = warp_n + bh * 32 + lane;
                ldmatrix_x4(fb[0], fb[1], fb[2], fb[3],
                            &sB[cur][br][ks ^ ((br >> 1) & 3)]);
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        mma_m16n8k8_f32(acc[i][bh * 4 + j], fa[i][0], fa[i][1], fb[j]);
                    }
                }
            }
        }

        if (kt + 1 < num_k_tiles) {
            sA[nxt][ld_r0][swz0] = preA0;
            sA[nxt][ld_r1][swz1] = preA1;
            sB[nxt][ld_r0][swz0] = preB0;
            sB[nxt][ld_r1][swz1] = preB1;
            __syncthreads();
        }
    }

    const int group_id = lane >> 2;
    const int tid_in_grp = lane & 3;
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int r0 = block_m + warp_m + i * 16 + group_id;
        const int r1 = r0 + 8;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int col = block_n + warp_n + j * 8 + tid_in_grp * 2;
            if (r0 < M) {
                apply_tc_epilogue_pair<Mode>(
                    acc[i][j][0], acc[i][j][1],
                    r0, col, M, N, seq_len, bias, res_in, gate_base, C);
            }
            if (r1 < M) {
                apply_tc_epilogue_pair<Mode>(
                    acc[i][j][2], acc[i][j][3],
                    r1, col, M, N, seq_len, bias, res_in, gate_base, C);
            }
        }
    }
#else
    (void)A_h8; (void)B_h8; (void)bias; (void)res_in; (void)gate_base;
    (void)C; (void)M; (void)N; (void)K; (void)seq_len; (void)grid_m; (void)grid_n;
#endif
}

// ============================================================================
// Engine 2A (SM 7.5+ Tensor Core):
// Bidirectional 1-MMA FlashAttention (`BM=64, BN=64, DH=64`, 128 threads = 4 warps)
//   - Q, K, V are already `uint4` (8 x FP16) in head-major `[B*8, S, 64]`!
//   - Q [64, 64] loaded once via `16.0 KiB` smem union into registers `q_frag[4][4]`!
//   - Both K [64, 64] (8 KiB) and V [64, 64] (8 KiB) loaded IN PARALLEL into
//     XOR-swizzled `sK[64][8]` + `sV[64][8]` (16.0 KiB total smem -> 4 blocks/SM,
//     only 2 `__syncthreads()` per KV-tile instead of 3, `exp2f` softmax,
//     and writes `uint32_t` (`half2`) directly to token-major `[B*S, 512]` for `W_o`!)
// ============================================================================
__global__ __launch_bounds__(128, 4) void flash_attn_d64_tc_1mma_kernel(
    const uint4* __restrict__ q_all_h8,
    const uint4* __restrict__ k_all_h8,
    const uint4* __restrict__ v_all_h8,
    uint32_t* __restrict__ attn_out_h2,
    int seq_len) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    constexpr int kBM = 64;
    constexpr int kBN = 64;
    constexpr float kScaleLog2e = 0.125f * 1.4426950408889634f;  // (1/sqrt(64)) * log2(e)

    __shared__ __align__(16) uint4 sK[kBN][8];
    __shared__ __align__(16) uint4 sV[kBN][8];

    const int bh = blockIdx.y;
    const int b = bh >> 3;
    const int h = bh & 7;
    const int q_start = blockIdx.x * kBM;

    const int tid = static_cast<int>(threadIdx.x);  // 0..127
    const int warp_id = tid >> 5;                   // 0..3
    const int lane = tid & 31;
    const int group_id = lane >> 2;
    const int tid_in_grp = lane & 3;

    // 64 cols = 8 uint4s per row!
    const uint4* Q_bh = q_all_h8 + static_cast<size_t>(bh) * seq_len * 8u;
    const uint4* K_bh = k_all_h8 + static_cast<size_t>(bh) * seq_len * 8u;
    const uint4* V_bh = v_all_h8 + static_cast<size_t>(bh) * seq_len * 8u;

    // 128 threads load [64, 8] uint4s = 4 uint4s per thread (16 rows per pass * 4 passes)
    const int ld_r_base = tid >> 3;   // 0..15
    const int ld_c      = tid & 7;    // 0..7
    const int swz_c     = ld_c ^ (ld_r_base & 7);

    // 1. Load Q [64, 64] into sK once, then `ldmatrix.x4` into warp registers `q_frag`
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        const int r = ld_r_base + u * 16;
        const int gq = q_start + r;
        sK[r][swz_c] = (gq < seq_len)
            ? __ldg(&Q_bh[static_cast<size_t>(gq) * 8u + ld_c])
            : make_uint4(0u, 0u, 0u, 0u);
    }
    __syncthreads();

    uint32_t q_frag[4][4];
    const int q_warp_r = warp_id * 16 + (lane & 15);
    const int q_c_half = (lane >> 4);  // 0 or 1
    #pragma unroll
    for (int kd = 0; kd < 4; ++kd) {
        const int qc = kd * 2 + q_c_half;
        ldmatrix_x4(q_frag[kd][0], q_frag[kd][1], q_frag[kd][2], q_frag[kd][3],
                    &sK[q_warp_r][qc ^ (q_warp_r & 7)]);
    }
    __syncthreads();

    float o_acc[8][4] = {};
    float m_row0 = -1e30f, m_row1 = -1e30f;
    float l_row0 = 0.0f,   l_row1 = 0.0f;

    const int k_sub_c = (lane >> 3) & 1;  // 0 for lanes 0..7,16..23; 1 for lanes 8..15,24..31
    const int k_sub_r = ((lane & 16) >> 1) + (lane & 7);
    const int v_sub_r = lane & 15;
    const int v_sub_c = lane >> 4;        // 0 or 1

    for (int kv_base = 0; kv_base < seq_len; kv_base += kBN) {
        // Parallel load of BOTH K_tile [64, 64] and V_tile [64, 64] -> only 2 barriers/iter!
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int r = ld_r_base + u * 16;
            const int gk = kv_base + r;
            if (gk < seq_len) {
                sK[r][swz_c] = __ldg(&K_bh[static_cast<size_t>(gk) * 8u + ld_c]);
                sV[r][swz_c] = __ldg(&V_bh[static_cast<size_t>(gk) * 8u + ld_c]);
            } else {
                sK[r][swz_c] = make_uint4(0u, 0u, 0u, 0u);
                sV[r][swz_c] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        // S_tile [16, 64] = Q @ K^T via 1-MMA
        float s_acc[8][4] = {};
        #pragma unroll
        for (int kd = 0; kd < 4; ++kd) {
            const int kc = kd * 2 + k_sub_c;
            #pragma unroll
            for (int np = 0; np < 4; ++np) {
                const int kn = np * 16 + k_sub_r;
                uint32_t kf[4];
                ldmatrix_x4(kf[0], kf[1], kf[2], kf[3], &sK[kn][kc ^ (kn & 7)]);
                mma_m16n8k16_f32(s_acc[np * 2 + 0],
                                 q_frag[kd][0], q_frag[kd][1], q_frag[kd][2], q_frag[kd][3],
                                 kf[0], kf[1]);
                mma_m16n8k16_f32(s_acc[np * 2 + 1],
                                 q_frag[kd][0], q_frag[kd][1], q_frag[kd][2], q_frag[kd][3],
                                 kf[2], kf[3]);
            }
        }

        // Fast `exp2f` 4-lane quad online softmax
        const bool full_kv = (kv_base + kBN <= seq_len);
        float tmax0 = -1e30f, tmax1 = -1e30f;
        if (full_kv) {
            #pragma unroll
            for (int n = 0; n < 8; ++n) {
                s_acc[n][0] *= kScaleLog2e;
                s_acc[n][1] *= kScaleLog2e;
                s_acc[n][2] *= kScaleLog2e;
                s_acc[n][3] *= kScaleLog2e;
                tmax0 = fmaxf(tmax0, fmaxf(s_acc[n][0], s_acc[n][1]));
                tmax1 = fmaxf(tmax1, fmaxf(s_acc[n][2], s_acc[n][3]));
            }
        } else {
            #pragma unroll
            for (int n = 0; n < 8; ++n) {
                const int col0 = kv_base + n * 8 + tid_in_grp * 2;
                s_acc[n][0] = (col0 < seq_len)     ? (s_acc[n][0] * kScaleLog2e) : -1e30f;
                s_acc[n][1] = (col0 + 1 < seq_len) ? (s_acc[n][1] * kScaleLog2e) : -1e30f;
                s_acc[n][2] = (col0 < seq_len)     ? (s_acc[n][2] * kScaleLog2e) : -1e30f;
                s_acc[n][3] = (col0 + 1 < seq_len) ? (s_acc[n][3] * kScaleLog2e) : -1e30f;
                tmax0 = fmaxf(tmax0, fmaxf(s_acc[n][0], s_acc[n][1]));
                tmax1 = fmaxf(tmax1, fmaxf(s_acc[n][2], s_acc[n][3]));
            }
        }
        tmax0 = fmaxf(tmax0, __shfl_xor_sync(0xffffffffu, tmax0, 1));
        tmax0 = fmaxf(tmax0, __shfl_xor_sync(0xffffffffu, tmax0, 2));
        tmax1 = fmaxf(tmax1, __shfl_xor_sync(0xffffffffu, tmax1, 1));
        tmax1 = fmaxf(tmax1, __shfl_xor_sync(0xffffffffu, tmax1, 2));

        const float m_new0 = fmaxf(m_row0, tmax0);
        const float m_new1 = fmaxf(m_row1, tmax1);
        const float alpha0 = exp2f(m_row0 - m_new0);
        const float alpha1 = exp2f(m_row1 - m_new1);
        m_row0 = m_new0;
        m_row1 = m_new1;

        float tsum0 = 0.0f, tsum1 = 0.0f;
        uint32_t p_frag[4][4];
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int n0 = ks * 2;
            const int n1 = n0 + 1;
            const float p00 = exp2f(s_acc[n0][0] - m_new0);
            const float p01 = exp2f(s_acc[n0][1] - m_new0);
            const float p02 = exp2f(s_acc[n0][2] - m_new1);
            const float p03 = exp2f(s_acc[n0][3] - m_new1);
            const float p10 = exp2f(s_acc[n1][0] - m_new0);
            const float p11 = exp2f(s_acc[n1][1] - m_new0);
            const float p12 = exp2f(s_acc[n1][2] - m_new1);
            const float p13 = exp2f(s_acc[n1][3] - m_new1);
            tsum0 += (p00 + p01) + (p10 + p11);
            tsum1 += (p02 + p03) + (p12 + p13);

            p_frag[ks][0] = pack_half2_bits(p00, p01);
            p_frag[ks][1] = pack_half2_bits(p02, p03);
            p_frag[ks][2] = pack_half2_bits(p10, p11);
            p_frag[ks][3] = pack_half2_bits(p12, p13);
        }
        #pragma unroll
        for (int d = 0; d < 8; ++d) {
            o_acc[d][0] *= alpha0;
            o_acc[d][1] *= alpha0;
            o_acc[d][2] *= alpha1;
            o_acc[d][3] *= alpha1;
        }
        tsum0 += __shfl_xor_sync(0xffffffffu, tsum0, 1);
        tsum0 += __shfl_xor_sync(0xffffffffu, tsum0, 2);
        tsum1 += __shfl_xor_sync(0xffffffffu, tsum1, 1);
        tsum1 += __shfl_xor_sync(0xffffffffu, tsum1, 2);
        l_row0 = fmaf(l_row0, alpha0, tsum0);
        l_row1 = fmaf(l_row1, alpha1, tsum1);

        // O_acc += P_tile @ V_tile via XOR-swizzled `ldmatrix.x4.trans`
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int vr = ks * 16 + v_sub_r;
            #pragma unroll
            for (int dp = 0; dp < 4; ++dp) {
                const int vc = dp * 2 + v_sub_c;
                uint32_t vf[4];
                ldmatrix_x4_trans(vf[0], vf[1], vf[2], vf[3], &sV[vr][vc ^ (vr & 7)]);
                mma_m16n8k16_f32(o_acc[dp * 2 + 0],
                                 p_frag[ks][0], p_frag[ks][1], p_frag[ks][2], p_frag[ks][3],
                                 vf[0], vf[1]);
                mma_m16n8k16_f32(o_acc[dp * 2 + 1],
                                 p_frag[ks][0], p_frag[ks][1], p_frag[ks][2], p_frag[ks][3],
                                 vf[2], vf[3]);
            }
        }
        __syncthreads();
    }

    const float inv_l0 = 1.0f / l_row0;
    const float inv_l1 = 1.0f / l_row1;
    const int q_row0 = q_start + warp_id * 16 + group_id;
    const int q_row1 = q_row0 + 8;

    // Store `uint32_t` (`half2`) directly to token-major `[B*S, 512]`!
    #pragma unroll
    for (int n = 0; n < 8; ++n) {
        const int dh_pair = (n * 8 + tid_in_grp * 2) >> 1;
        if (q_row0 < seq_len) {
            const size_t dst0 = static_cast<size_t>(b * seq_len + q_row0) * (kD / 2) + h * (kDH / 2) + dh_pair;
            attn_out_h2[dst0] = pack_half2_bits(o_acc[n][0] * inv_l0, o_acc[n][1] * inv_l0);
        }
        if (q_row1 < seq_len) {
            const size_t dst1 = static_cast<size_t>(b * seq_len + q_row1) * (kD / 2) + h * (kDH / 2) + dh_pair;
            attn_out_h2[dst1] = pack_half2_bits(o_acc[n][2] * inv_l1, o_acc[n][3] * inv_l1);
        }
    }
#else
    (void)q_all_h8; (void)k_all_h8; (void)v_all_h8; (void)attn_out_h2; (void)seq_len;
#endif
}

// ============================================================================
// Engine 1B & 2B (Default PTX / Universal FP32 SIMT Fallback):
// Double-Buffered 8x8 Register-Blocked NT-GEMM + Online-Softmax FlashAttention
// ============================================================================
constexpr int kSimtBM = 128;
constexpr int kSimtBN = 128;
constexpr int kSimtBK = 8;

template <int Mode>
__device__ __forceinline__ void apply_simt_epilogue_pair(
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

    if (Mode == kEpiQKVHeadMajorH8) {
        const int b = row / seq_len;
        const int s = row % seq_len;
        const int qkv_part = col >> 9;
        const int rem = col & 511;
        const int h = rem >> 6;
        const int dh = rem & 63;
        float* dst_part = out + static_cast<size_t>(qkv_part) * M * kD;
        const size_t idx = (static_cast<size_t>(b * kH + h) * seq_len + s) * kDH + dh;
        *reinterpret_cast<float2*>(dst_part + idx) = make_float2(v0, v1);
    } else if (Mode == kEpiGeluTanhH8) {
        v0 = gelu_tanh_fn(v0);
        v1 = gelu_tanh_fn(v1);
        *reinterpret_cast<float2*>(out + static_cast<size_t>(row) * N + col) = make_float2(v0, v1);
    } else {
        const int b = row / seq_len;
        const float2 g = __ldg(reinterpret_cast<const float2*>(gate_base + static_cast<size_t>(b) * (6 * kD) + col));
        const float* r_ptr = res_in + static_cast<size_t>(row) * N + col;
        float r0, r1;
        if ((reinterpret_cast<uintptr_t>(r_ptr) & 7u) == 0u) {
            const float2 rv = __ldg(reinterpret_cast<const float2*>(r_ptr));
            r0 = rv.x; r1 = rv.y;
        } else {
            r0 = __ldg(&r_ptr[0]); r1 = __ldg(&r_ptr[1]);
        }
        const float o0 = fmaf(g.x, v0, r0);
        const float o1 = fmaf(g.y, v1, r1);
        float* o_ptr = out + static_cast<size_t>(row) * N + col;
        if ((reinterpret_cast<uintptr_t>(o_ptr) & 7u) == 0u) {
            *reinterpret_cast<float2*>(o_ptr) = make_float2(o0, o1);
        } else {
            o_ptr[0] = o0; o_ptr[1] = o1;
        }
    }
}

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
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int warp_r = (warp_id >> 1) * 32;
    const int warp_c = (warp_id & 1) * 64;
    const int lane_r = lane >> 3;
    const int lane_c = lane & 7;

    const int ld_idx = tid >> 1;
    const int ld_k4  = (tid & 1) << 2;

    float acc[8][8] = {};
    const int num_k_tiles = K / kSimtBK;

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
                    apply_simt_epilogue_pair<Mode>(
                        acc[i][sub_j * 4 + 0], acc[i][sub_j * 4 + 1],
                        row, col_base + 0, M, N, seq_len, bias, res_in, gate_base, C);
                    apply_simt_epilogue_pair<Mode>(
                        acc[i][sub_j * 4 + 2], acc[i][sub_j * 4 + 3],
                        row, col_base + 2, M, N, seq_len, bias, res_in, gate_base, C);
                }
            }
        }
    }
}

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
    const int q_local = tid >> 2;
    const int sub = tid & 3;
    const int sub_c4 = sub * 4;
    const int q_row = q_start + q_local;

    const float* Q_bh = q_all + static_cast<size_t>(bh) * seq_len * kDH;
    const float* K_bh = k_all + static_cast<size_t>(bh) * seq_len * kDH;
    const float* V_bh = v_all + static_cast<size_t>(bh) * seq_len * kDH;

    float q_reg[16];
    float o_reg[16] = {};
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
inline void launch_gemm_tc(
    const uint4* A_h8,
    const uint4* B_h8,
    const float* bias,
    const float* res_in,
    const float* gate_base,
    void* C,
    int M,
    int N,
    int K,
    int seq_len) {
    const int grid_m = (M + kTcBM - 1) / kTcBM;
    const int grid_n = N / kTcBN;
    gemm_nt_tc_1mma_db_kernel<Mode><<<grid_m * grid_n, 256>>>(
        A_h8, B_h8, bias, res_in, gate_base, C, M, N, K, seq_len, grid_m, grid_n);
}

template <int Mode>
inline void launch_gemm_simt(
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
    const int grid_m = (M + kSimtBM - 1) / kSimtBM;
    const int grid_n = N / kSimtBN;
    gemm_nt_simt_kernel<Mode><<<grid_m * grid_n, 256>>>(
        A, B, bias, res_in, gate_base, C, M, N, K, seq_len, grid_m, grid_n);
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

    if (use_tc) {
        // Compact FP16-multiplexed workspace for SM 7.5+ Tensor Core path:
        //   d_w_h8:      kTotalWeightU4 uint4s (6.29 MiB: W_qkv, W_o, W_fc1, W_fc2)
        //   d_buf512_h8: M * 64 uint4s         (reused for h1_h8 -> attn_h8 -> h2_h8)
        //   d_scratch_h8: M * 256 uint4s       (reused for head-major Q,K,V [3*M*64] -> fc1_h8 [M*256])
        //   d_mod:       B * 3072 floats
        //   d_x1:        M * 512 floats
        //   d_w_ada_al:  (6*512*512 + 4726272) floats ONLY if weights pointer is unaligned
        const size_t u4_w       = kTotalWeightU4;
        const size_t u4_buf512  = static_cast<size_t>(M) * (kD / 8);
        const size_t u4_scratch = static_cast<size_t>(M) * (kMLP / 8);  // 256*M >= 3*64*M (192*M)!
        const size_t f_mod      = ((static_cast<size_t>(batch_size) * 6 * kD + 3u) & ~size_t(3u));
        const size_t f_x1       = ((static_cast<size_t>(M) * kD + 3u) & ~size_t(3u));
        const size_t f_wal      = weights_aligned ? 0u : ((static_cast<size_t>(kTotalWeights) + 3u) & ~size_t(3u));
        const size_t total_u4   = u4_w + u4_buf512 + u4_scratch + (f_mod + f_x1 + f_wal) / 4u;

        static uint4* s_tc_ws = nullptr;
        static size_t s_tc_cap = 0;
        if (total_u4 > s_tc_cap) {
            if (s_tc_ws) cudaFree(s_tc_ws);
            cudaMalloc(&s_tc_ws, total_u4 * sizeof(uint4));
            s_tc_cap = total_u4;
        }

        size_t off_u4 = 0;
        uint4* d_w_h8       = s_tc_ws + off_u4; off_u4 += u4_w;
        uint4* d_buf512_h8  = s_tc_ws + off_u4; off_u4 += u4_buf512;
        uint4* d_scratch_h8 = s_tc_ws + off_u4; off_u4 += u4_scratch;
        float* d_mod        = reinterpret_cast<float*>(s_tc_ws + off_u4); off_u4 += f_mod / 4u;
        float* d_x1         = reinterpret_cast<float*>(s_tc_ws + off_u4); off_u4 += f_x1 / 4u;

        const float* w_ptr = weights;
        if (!weights_aligned) {
            float* d_w_aligned = reinterpret_cast<float*>(s_tc_ws + off_u4);
            cudaMemcpyAsync(
                d_w_aligned, weights, static_cast<size_t>(kTotalWeights) * sizeof(float),
                cudaMemcpyDeviceToDevice);
            w_ptr = d_w_aligned;
        }

        // 0. Pack W_qkv, W_o, W_fc1, W_fc2 into FP16x8 (`uint4`) once!
        dit_pack_weights_h8_kernel<<<1536, 256>>>(w_ptr, d_w_h8, true);

        const uint4* W_qkv_h8 = d_w_h8;
        const uint4* W_o_h8   = W_qkv_h8 + kU4WQkv;
        const uint4* W_fc1_h8 = W_o_h8   + kU4WO;
        const uint4* W_fc2_h8 = W_fc1_h8 + kU4WFc1;

        const float* W_ada = w_ptr + kOffWAda;
        const float* b_ada = w_ptr + kOffBAda;
        const float* b_qkv = w_ptr + kOffBQkv;
        const float* b_o   = w_ptr + kOffBO;
        const float* b_fc1 = w_ptr + kOffBFc1;
        const float* b_fc2 = w_ptr + kOffBFc2;

        // 1. Fused SiLU(c) + adaLN projection
        silu_adaln_proj_kernel<<<(6 * kD) / 8, 256>>>(c, W_ada, b_ada, d_mod, batch_size);

        // 2. Fused LayerNorm(x) + MSA modulation -> FP16x8 d_buf512_h8
        fused_ln_modulate_kernel<true><<<M, 64>>>(x, d_mod, d_buf512_h8, seq_len, 0, 1);

        // 3. Fused QKV 1-MMA DB NT-GEMM writing head-major FP16 Q, K, V in d_scratch_h8
        launch_gemm_tc<kEpiQKVHeadMajorH8>(
            d_buf512_h8, W_qkv_h8, b_qkv, nullptr, nullptr,
            d_scratch_h8, M, 3 * kD, kD, seq_len);

        // 4. Bidirectional 1-MMA FlashAttention writing token-major FP16 attn in d_buf512_h8
        const uint4* d_Q_h8 = d_scratch_h8;
        const uint4* d_K_h8 = d_scratch_h8 + u4_buf512;
        const uint4* d_V_h8 = d_scratch_h8 + 2 * u4_buf512;
        flash_attn_d64_tc_1mma_kernel<<<dim3((seq_len + 63) / 64, batch_size * kH), 128>>>(
            d_Q_h8, d_K_h8, d_V_h8, reinterpret_cast<uint32_t*>(d_buf512_h8), seq_len);

        // 5. Fused W_o 1-MMA DB NT-GEMM + gated residual -> FP32 d_x1
        launch_gemm_tc<kEpiGatedResF32>(
            d_buf512_h8, W_o_h8, b_o, x, d_mod + 2 * kD,
            d_x1, M, kD, kD, seq_len);

        // 6. Fused LayerNorm(d_x1) + MLP modulation -> FP16x8 d_buf512_h8
        fused_ln_modulate_kernel<true><<<M, 64>>>(d_x1, d_mod, d_buf512_h8, seq_len, 3, 4);

        // 7. Fused MLP FC1 1-MMA DB NT-GEMM + tanh-GELU -> FP16x8 d_scratch_h8
        launch_gemm_tc<kEpiGeluTanhH8>(
            d_buf512_h8, W_fc1_h8, b_fc1, nullptr, nullptr,
            d_scratch_h8, M, kMLP, kD, seq_len);

        // 8. Fused MLP FC2 1-MMA DB NT-GEMM + gated residual -> FP32 output
        launch_gemm_tc<kEpiGatedResF32>(
            d_scratch_h8, W_fc2_h8, b_fc2, d_x1, d_mod + 5 * kD,
            output, M, kD, kMLP, seq_len);
        return;
    }

    // Default PTX / SIMT FP32 fallback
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

    silu_adaln_proj_kernel<<<(6 * kD) / 8, 256>>>(c, W_ada, b_ada, d_mod, batch_size);
    fused_ln_modulate_kernel<false><<<M, 64>>>(x, d_mod, d_buf512, seq_len, 0, 1);
    launch_gemm_simt<kEpiQKVHeadMajorH8>(d_buf512, W_qkv, b_qkv, nullptr, nullptr, d_scratch4x, M, 3 * kD, kD, seq_len);
    flash_attn_d64_simt_kernel<<<dim3((seq_len + 31) / 32, batch_size * kH), 128>>>(
        d_scratch4x, d_scratch4x + sz_512, d_scratch4x + 2 * sz_512, d_buf512, seq_len);
    launch_gemm_simt<kEpiGatedResF32>(d_buf512, W_o, b_o, x, d_mod + 2 * kD, d_x1, M, kD, kD, seq_len);
    fused_ln_modulate_kernel<false><<<M, 64>>>(d_x1, d_mod, d_buf512, seq_len, 3, 4);
    launch_gemm_simt<kEpiGeluTanhH8>(d_buf512, W_fc1, b_fc1, nullptr, nullptr, d_scratch4x, M, kMLP, kD, seq_len);
    launch_gemm_simt<kEpiGatedResF32>(d_scratch4x, W_fc2, b_fc2, d_x1, d_mod + 5 * kD, output, M, kD, kMLP, seq_len);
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
        const cudaError_t e1 = cudaFuncGetAttributes(&attr_gemm, gemm_nt_tc_1mma_db_kernel<kEpiQKVHeadMajorH8>);
        const cudaError_t e2 = cudaFuncGetAttributes(&attr_fa, flash_attn_d64_tc_1mma_kernel);
        has_tc = (e1 == cudaSuccess && e2 == cudaSuccess &&
                  attr_gemm.ptxVersion >= 75 && attr_gemm.sharedSizeBytes >= 16384 &&
                  attr_fa.ptxVersion >= 75 && attr_fa.sharedSizeBytes >= 8192)
                     ? 1
                     : 0;
    }

    run_dit_block_impl(x, c, output, weights, batch_size, seq_len, has_tc == 1);
}
