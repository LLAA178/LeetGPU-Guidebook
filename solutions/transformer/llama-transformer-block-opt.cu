#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace {

constexpr int kD = 512;
constexpr int kNumQHeads = 8;
constexpr int kNumKVHeads = 2;
constexpr int kHeadDim = 64;
constexpr int kQDim = kNumQHeads * kHeadDim;      // 512
constexpr int kKVDim = kNumKVHeads * kHeadDim;    // 128
constexpr int kQKVDim = kQDim + 2 * kKVDim;       // 768 (12 heads of 64)
constexpr int kFfnHidden = 1408;                  // 44 * 32 = 22 * 64
constexpr float kRmsEps = 1e-5f;
constexpr float kAttnScale = 0.125f;              // 1 / sqrt(64)
constexpr unsigned kFullMask = 0xffffffffu;

// Weight buffer offsets (all 2D matrices are (out_dim, in_dim) row-major!)
constexpr size_t kORms1W = 0;
constexpr size_t kOWq = kORms1W + kD;  // W_Q (512x512), W_K (128x512), W_V (128x512) contiguous!
constexpr size_t kOWo = kOWq + static_cast<size_t>(kQKVDim) * kD;
constexpr size_t kORms2W = kOWo + static_cast<size_t>(kD) * kD;
constexpr size_t kOWGate = kORms2W + kD;
constexpr size_t kOWUp = kOWGate + static_cast<size_t>(kFfnHidden) * kD;
constexpr size_t kOWDown = kOWUp + static_cast<size_t>(kFfnHidden) * kD;

// Compact reusable workspace (0 B static .bss!)
float* g_ws = nullptr;
size_t g_ws_cap = 0;

float* ensure_ws(size_t floats_needed) {
    if (floats_needed > g_ws_cap) {
        if (g_ws != nullptr) {
            cudaFree(g_ws);
            g_ws = nullptr;
        }
        cudaMalloc(&g_ws, floats_needed * sizeof(float));
        g_ws_cap = floats_needed;
    }
    return g_ws;
}

__device__ __forceinline__ float silu_safe(float z) {
    if (z < -88.0f) return 0.0f;
    if (z > 88.0f) return z;
    return z / (1.0f + expf(-z));
}

// ============================================================================
// Kernel 1 & 5: Single-Pass Register float4 RMSNorm (D = 512, eps = 1e-5f)
// 1 block of 128 threads per row -> 1 float4 per thread in registers!
// ============================================================================
__global__ __launch_bounds__(128) void rmsnorm_512_kernel(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ y,
    int seq_len,
    bool aligned_io) {
    __shared__ float s_wsum[4];

    const int row = static_cast<int>(blockIdx.x);
    if (row >= seq_len) return;
    const int tid = static_cast<int>(threadIdx.x);  // 0..127
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const float* x_row = x + static_cast<size_t>(row) * kD;
    float* y_row = y + static_cast<size_t>(row) * kD;

    float4 xv, wv;
    if (aligned_io) {
        xv = __ldg(reinterpret_cast<const float4*>(x_row) + tid);
        wv = __ldg(reinterpret_cast<const float4*>(w) + tid);
    } else {
        const int d0 = tid * 4;
        xv = make_float4(__ldg(&x_row[d0]), __ldg(&x_row[d0 + 1]),
                         __ldg(&x_row[d0 + 2]), __ldg(&x_row[d0 + 3]));
        wv = make_float4(__ldg(&w[d0]), __ldg(&w[d0 + 1]),
                         __ldg(&w[d0 + 2]), __ldg(&w[d0 + 3]));
    }

    float sq = xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sq += __shfl_xor_sync(kFullMask, sq, off);
    }
    if (lane == 0) {
        s_wsum[warp_id] = sq;
    }
    __syncthreads();

    const float total_sq = s_wsum[0] + s_wsum[1] + s_wsum[2] + s_wsum[3];
    const float inv_rms = rsqrtf(total_sq * (1.0f / 512.0f) + kRmsEps);

    float4 out4;
    out4.x = (xv.x * inv_rms) * wv.x;
    out4.y = (xv.y * inv_rms) * wv.y;
    out4.z = (xv.z * inv_rms) * wv.z;
    out4.w = (xv.w * inv_rms) * wv.w;
    reinterpret_cast<float4*>(y_row)[tid] = out4;  // y_row is arena-allocated (256B aligned!)
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)

constexpr float kTcScaleA = 4.0f;
constexpr float kTcScaleB = 16.0f;
constexpr float kTcInvAB = 1.0f / (kTcScaleA * kTcScaleB);  // 2^-6 exact

__device__ __forceinline__ uint32_t pack_half2_bits(half2 h) {
    uint32_t u = 0u;
    memcpy(&u, &h, sizeof(uint32_t));
    return u;
}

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
// Kernel 2A (SM 7.5+ Tensor Core): Fused Packed QKV Projection + Split-Half RoPE
// + Direct Head-Major Store!
// - W_QKV is [768, 512] = 12 head blocks of BN=64:
//   hb 0..7 -> Q[hb, seq_len, 64] (with RoPE)
//   hb 8..9 -> K[hb-8, seq_len, 64] (with RoPE)
//   hb 10..11 -> V[hb-10, seq_len, 64] (no RoPE)
// - BM=128 (or 64 for small seq_len), BN=64, BK=32 (30.7 KiB smem, reused for RoPE!)
// ============================================================================
template <int BM>
__global__ __launch_bounds__(256) void fused_qkv_rope_tc_kernel(
    const float* __restrict__ x_norm,
    const float* __restrict__ w_qkv,
    const float* __restrict__ cos_tab,
    const float* __restrict__ sin_tab,
    float* __restrict__ d_Q,
    float* __restrict__ d_K,
    float* __restrict__ d_V,
    int seq_len,
    bool aligned_w) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    constexpr int BN = 64;
    constexpr int BK = 32;
    constexpr int kStride = 40;  // 32 + 8

    union SharedU {
        struct {
            alignas(16) half sA_hi[BM][kStride];
            alignas(16) half sA_lo[BM][kStride];
            alignas(16) half sB_hi[BN][kStride];
            alignas(16) half sB_lo[BN][kStride];
        } g;
        alignas(16) float qk_stage[64][68];  // 17.4 KiB <= g size!
    };
    __shared__ SharedU smem;

    const int tid = static_cast<int>(threadIdx.x);  // 0..255
    const int warp_id = tid >> 5;                   // 0..7
    const int lane = tid & 31;                      // 0..31
    const int warp_m = warp_id >> 1;                // 0..3
    const int warp_n = warp_id & 1;                 // 0..1 (cols 0..31 vs 32..63!)

    constexpr int kWarpRows = BM / 4;               // 32 (BM=128) or 16 (BM=64)
    constexpr int kMmaM = kWarpRows / 16;           // 2 or 1

    const int hb = static_cast<int>(blockIdx.x);    // 0..11
    const int block_m = static_cast<int>(blockIdx.y) * BM;
    const int block_n = hb * BN;

    float acc[kMmaM][4][4];
    #pragma unroll
    for (int im = 0; im < kMmaM; ++im)
        #pragma unroll
        for (int in = 0; in < 4; ++in)
            #pragma unroll
            for (int e = 0; e < 4; ++e)
                acc[im][in][e] = 0.0f;

    const int load_r = tid >> 3;         // 0..31
    const int load_c = (tid & 7) << 2;   // 0..28
    constexpr int kAPasses = BM / 32;

    for (int k0 = 0; k0 < kD; k0 += BK) {
        #pragma unroll
        for (int p = 0; p < kAPasses; ++p) {
            const int r = load_r + p * 32;
            const int gr = block_m + r;
            float4 vx = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (gr < seq_len) {
                vx = __ldg(reinterpret_cast<const float4*>(
                    x_norm + static_cast<size_t>(gr) * kD + k0 + load_c));
            }
            split_scaled_f4(vx, kTcScaleA, &smem.g.sA_hi[r][load_c], &smem.g.sA_lo[r][load_c]);
        }

        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int r = load_r + p * 32;
            const size_t w_off = static_cast<size_t>(block_n + r) * kD + k0 + load_c;
            float4 vw;
            if (aligned_w) {
                vw = __ldg(reinterpret_cast<const float4*>(w_qkv + w_off));
            } else {
                vw = make_float4(__ldg(&w_qkv[w_off]), __ldg(&w_qkv[w_off + 1]),
                                 __ldg(&w_qkv[w_off + 2]), __ldg(&w_qkv[w_off + 3]));
            }
            split_scaled_f4(vw, kTcScaleB, &smem.g.sB_hi[r][load_c], &smem.g.sB_lo[r][load_c]);
        }
        __syncthreads();

        #pragma unroll
        for (int kk = 0; kk < BK; kk += 8) {
            uint32_t b_hi[4], b_lo[4];
            ldmatrix_x4(b_hi[0], b_hi[1], b_hi[2], b_hi[3], &smem.g.sB_hi[warp_n * 32 + lane][kk]);
            ldmatrix_x4(b_lo[0], b_lo[1], b_lo[2], b_lo[3], &smem.g.sB_lo[warp_n * 32 + lane][kk]);

            if (kMmaM == 2) {
                uint32_t a_hi[4], a_lo[4];
                ldmatrix_x4(a_hi[0], a_hi[1], a_hi[2], a_hi[3], &smem.g.sA_hi[warp_m * 32 + lane][kk]);
                ldmatrix_x4(a_lo[0], a_lo[1], a_lo[2], a_lo[3], &smem.g.sA_lo[warp_m * 32 + lane][kk]);
                #pragma unroll
                for (int im = 0; im < kMmaM; ++im) {
                    const uint32_t ah0 = a_hi[im * 2 + 0], ah1 = a_hi[im * 2 + 1];
                    const uint32_t al0 = a_lo[im * 2 + 0], al1 = a_lo[im * 2 + 1];
                    #pragma unroll
                    for (int in = 0; in < 4; ++in) {
                        mma_m16n8k8_f32_f16(acc[im][in][0], acc[im][in][1], acc[im][in][2], acc[im][in][3], ah0, ah1, b_hi[in]);
                        mma_m16n8k8_f32_f16(acc[im][in][0], acc[im][in][1], acc[im][in][2], acc[im][in][3], ah0, ah1, b_lo[in]);
                        mma_m16n8k8_f32_f16(acc[im][in][0], acc[im][in][1], acc[im][in][2], acc[im][in][3], al0, al1, b_hi[in]);
                    }
                }
            } else {
                uint32_t ah0, ah1, al0, al1;
                const uint32_t addr_hi = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.g.sA_hi[warp_m * 16 + (lane & 15)][kk]));
                const uint32_t addr_lo = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.g.sA_lo[warp_m * 16 + (lane & 15)][kk]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n" : "=r"(ah0), "=r"(ah1) : "r"(addr_hi));
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n" : "=r"(al0), "=r"(al1) : "r"(addr_lo));
                #pragma unroll
                for (int in = 0; in < 4; ++in) {
                    mma_m16n8k8_f32_f16(acc[0][in][0], acc[0][in][1], acc[0][in][2], acc[0][in][3], ah0, ah1, b_hi[in]);
                    mma_m16n8k8_f32_f16(acc[0][in][0], acc[0][in][1], acc[0][in][2], acc[0][in][3], ah0, ah1, b_lo[in]);
                    mma_m16n8k8_f32_f16(acc[0][in][0], acc[0][in][1], acc[0][in][2], acc[0][in][3], al0, al1, b_hi[in]);
                }
            }
        }
        __syncthreads();
    }

    float* head_dst = (hb < 8)
                          ? (d_Q + static_cast<size_t>(hb) * seq_len * kHeadDim)
                          : ((hb < 10)
                                 ? (d_K + static_cast<size_t>(hb - 8) * seq_len * kHeadDim)
                                 : (d_V + static_cast<size_t>(hb - 10) * seq_len * kHeadDim));

    const int gid = lane >> 2;
    const int tid4 = lane & 3;

    if (hb >= 10) {
        // V heads: write directly to head-major d_V without RoPE!
        #pragma unroll
        for (int im = 0; im < kMmaM; ++im) {
            const int r0 = block_m + warp_m * kWarpRows + im * 16 + gid;
            const int r1 = r0 + 8;
            #pragma unroll
            for (int in = 0; in < 4; ++in) {
                const int c0 = warp_n * 32 + in * 8 + tid4 * 2;
                if (r0 < seq_len) {
                    *reinterpret_cast<float2*>(head_dst + static_cast<size_t>(r0) * kHeadDim + c0) =
                        make_float2(acc[im][in][0] * kTcInvAB, acc[im][in][1] * kTcInvAB);
                }
                if (r1 < seq_len) {
                    *reinterpret_cast<float2*>(head_dst + static_cast<size_t>(r1) * kHeadDim + c0) =
                        make_float2(acc[im][in][2] * kTcInvAB, acc[im][in][3] * kTcInvAB);
                }
            }
        }
        return;
    }

    // Q and K heads (hb < 10): stage up to 64 rows at a time in smem.qk_stage, apply split-half RoPE!
    constexpr int kChunks = (BM + 63) / 64;
    constexpr int kChunkRows = (BM < 64) ? BM : 64;
    // 256 threads apply RoPE over [kChunkRows, 32] pairs: 8 threads per row (d = (tid & 7) * 4)
    const int rope_r0 = tid >> 3;        // 0..31
    const int rope_d4 = (tid & 7) << 2;  // 0..28

    #pragma unroll
    for (int ch = 0; ch < kChunks; ++ch) {
        if (kMmaM == 1 || (warp_m >> 1) == ch) {
            const int local_wm = (kMmaM == 1) ? warp_m : (warp_m & 1);
            #pragma unroll
            for (int im = 0; im < kMmaM; ++im) {
                const int sr0 = local_wm * kWarpRows + im * 16 + gid;
                const int sr1 = sr0 + 8;
                #pragma unroll
                for (int in = 0; in < 4; ++in) {
                    const int c0 = warp_n * 32 + in * 8 + tid4 * 2;
                    *reinterpret_cast<float2*>(&smem.qk_stage[sr0][c0]) =
                        make_float2(acc[im][in][0] * kTcInvAB, acc[im][in][1] * kTcInvAB);
                    *reinterpret_cast<float2*>(&smem.qk_stage[sr1][c0]) =
                        make_float2(acc[im][in][2] * kTcInvAB, acc[im][in][3] * kTcInvAB);
                }
            }
        }
        __syncthreads();

        #pragma unroll
        for (int rp = 0; rp < kChunkRows / 32; ++rp) {
            const int sr = rope_r0 + rp * 32;
            const int gr = block_m + ch * 64 + sr;
            if (gr < seq_len) {
                const float4 q1 = *reinterpret_cast<const float4*>(&smem.qk_stage[sr][rope_d4]);
                const float4 q2 = *reinterpret_cast<const float4*>(&smem.qk_stage[sr][32 + rope_d4]);
                const size_t cs_off = static_cast<size_t>(gr) * 32 + rope_d4;
                float4 cv, sv;
                if (((reinterpret_cast<uintptr_t>(cos_tab) | reinterpret_cast<uintptr_t>(sin_tab)) & 15u) == 0u) {
                    cv = __ldg(reinterpret_cast<const float4*>(cos_tab + cs_off));
                    sv = __ldg(reinterpret_cast<const float4*>(sin_tab + cs_off));
                } else {
                    cv = make_float4(__ldg(&cos_tab[cs_off]), __ldg(&cos_tab[cs_off + 1]),
                                     __ldg(&cos_tab[cs_off + 2]), __ldg(&cos_tab[cs_off + 3]));
                    sv = make_float4(__ldg(&sin_tab[cs_off]), __ldg(&sin_tab[cs_off + 1]),
                                     __ldg(&sin_tab[cs_off + 2]), __ldg(&sin_tab[cs_off + 3]));
                }
                float4 o1, o2;
                o1.x = q1.x * cv.x - q2.x * sv.x;
                o1.y = q1.y * cv.y - q2.y * sv.y;
                o1.z = q1.z * cv.z - q2.z * sv.z;
                o1.w = q1.w * cv.w - q2.w * sv.w;
                o2.x = q1.x * sv.x + q2.x * cv.x;
                o2.y = q1.y * sv.y + q2.y * cv.y;
                o2.z = q1.z * sv.z + q2.z * cv.z;
                o2.w = q1.w * sv.w + q2.w * cv.w;
                *reinterpret_cast<float4*>(head_dst + static_cast<size_t>(gr) * kHeadDim + rope_d4) = o1;
                *reinterpret_cast<float4*>(head_dst + static_cast<size_t>(gr) * kHeadDim + 32 + rope_d4) = o2;
            }
        }
        if (ch + 1 < kChunks) {
            __syncthreads();
        }
    }
#else
    (void)x_norm; (void)w_qkv; (void)cos_tab; (void)sin_tab;
    (void)d_Q; (void)d_K; (void)d_V; (void)seq_len; (void)aligned_w;
#endif
}

// ============================================================================
// Kernel 3A (SM 7.5+ Tensor Core): Zero-Shuffle 3-MMA Causal GQA FlashAttention (D=64)
// - Br = 64 (4 warps x 16 rows), Bc = 32, D = 64 (18.0 KiB static smem -> 2-3 blocks/SM!)
// - Longest-causal-tile-first scheduling + upper-triangle skip!
// - Writes [seq_len, 512] row-major directly (0 transpose)!
// ============================================================================
__global__ __launch_bounds__(128) void causal_gqa_flash_tc_d64_kernel(
    const float* __restrict__ d_Q,
    const float* __restrict__ d_K,
    const float* __restrict__ d_V,
    float* __restrict__ d_attn_out,
    int seq_len) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    constexpr int Br = 64;
    constexpr int Bc = 32;
    constexpr int kPad = 72;  // 64 + 8 -> 36 banks, 0 ldmatrix / ldmatrix.trans conflicts!

    constexpr float kScaleQ = 4.0f;
    constexpr float kScaleK = 4.0f;
    constexpr float kInvQK = 1.0f / (kScaleQ * kScaleK);  // 1/16 exact
    constexpr float kScaleP = 16.0f;
    constexpr float kScaleV = 8.0f;
    constexpr float kInvPV = 1.0f / (kScaleP * kScaleV);  // 1/128 exact

    __shared__ alignas(16) half sK_hi[Bc][kPad];
    __shared__ alignas(16) half sK_lo[Bc][kPad];
    __shared__ alignas(16) half sV_hi[Bc][kPad];
    __shared__ alignas(16) half sV_lo[Bc][kPad];

    const int tid = static_cast<int>(threadIdx.x);  // 0..127
    const int warp_id = tid >> 5;                   // 0..3
    const int lane = tid & 31;                      // 0..31
    const int gid = lane >> 2;                      // 0..7
    const int tid4 = lane & 3;                      // 0..3

    // Schedule bottom (longest causal) tiles FIRST for wave balance across 40 SMs!
    const int q_tile = static_cast<int>(gridDim.x) - 1 - static_cast<int>(blockIdx.x);
    const int q_head = static_cast<int>(blockIdx.y);
    const int kv_head = q_head >> 2;  // GQA_GROUPS = 4

    const int q_block_row = q_tile * Br;
    const int q_warp_row = q_block_row + warp_id * 16;
    const int r0 = q_warp_row + gid;
    const int r1 = r0 + 8;

    const float* q_head_ptr = d_Q + static_cast<size_t>(q_head) * seq_len * kHeadDim;
    const float* k_head_ptr = d_K + static_cast<size_t>(kv_head) * seq_len * kHeadDim;
    const float* v_head_ptr = d_V + static_cast<size_t>(kv_head) * seq_len * kHeadDim;

    // Preload Q[16, 64] (scaled by 0.125f * kScaleQ) directly into m16k8.row registers!
    uint32_t q_hi[8][2];
    uint32_t q_lo[8][2];
    constexpr float kQPre = kAttnScale * kScaleQ;  // 0.5f exact!

    #pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        const int c = ks * 8 + tid4 * 2;
        float2 qv0 = (r0 < seq_len)
                         ? __ldg(reinterpret_cast<const float2*>(q_head_ptr + static_cast<size_t>(r0) * kHeadDim + c))
                         : make_float2(0.0f, 0.0f);
        float2 qv1 = (r1 < seq_len)
                         ? __ldg(reinterpret_cast<const float2*>(q_head_ptr + static_cast<size_t>(r1) * kHeadDim + c))
                         : make_float2(0.0f, 0.0f);
        qv0.x *= kQPre; qv0.y *= kQPre;
        qv1.x *= kQPre; qv1.y *= kQPre;

        const half2 h0 = __floats2half2_rn(qv0.x, qv0.y);
        const half2 h1 = __floats2half2_rn(qv1.x, qv1.y);
        const float2 f0 = __half22float2(h0);
        const float2 f1 = __half22float2(h1);
        const half2 l0 = __floats2half2_rn(qv0.x - f0.x, qv0.y - f0.y);
        const half2 l1 = __floats2half2_rn(qv1.x - f1.x, qv1.y - f1.y);

        q_hi[ks][0] = pack_half2_bits(h0);
        q_hi[ks][1] = pack_half2_bits(h1);
        q_lo[ks][0] = pack_half2_bits(l0);
        q_lo[ks][1] = pack_half2_bits(l1);
    }

    float o_reg[8][4];
    #pragma unroll
    for (int j = 0; j < 8; ++j)
        #pragma unroll
        for (int e = 0; e < 4; ++e)
            o_reg[j][e] = 0.0f;

    float m0 = -1e30f, m1 = -1e30f;
    float l0 = 0.0f, l1 = 0.0f;

    // Load mapping for [32, 64] = 512 float4s across 128 threads (4 passes of 8 rows x 16 float4s/row)
    const int ld_r0 = tid >> 4;         // 0..7
    const int ld_c4 = (tid & 15) << 2;  // 0..60
    const int r8 = lane & 7;
    const int j4 = lane >> 3;

    const int max_key_row = (q_block_row + Br - 1 < seq_len - 1) ? (q_block_row + Br - 1) : (seq_len - 1);

    for (int kv_start = 0; kv_start <= max_key_row; kv_start += Bc) {
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int r = ld_r0 + p * 8;
            const int gk = kv_start + r;
            float4 vk = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 vv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (gk < seq_len) {
                const size_t off = static_cast<size_t>(gk) * kHeadDim + ld_c4;
                vk = __ldg(reinterpret_cast<const float4*>(k_head_ptr + off));
                vv = __ldg(reinterpret_cast<const float4*>(v_head_ptr + off));
            }
            split_scaled_f4(vk, kScaleK, &sK_hi[r][ld_c4], &sK_lo[r][ld_c4]);
            split_scaled_f4(vv, kScaleV, &sV_hi[r][ld_c4], &sV_lo[r][ld_c4]);
        }
        __syncthreads();

        // Only compute if this warp has at least one causal key in [kv_start, kv_start + Bc)!
        if (kv_start <= q_warp_row + 15) {
            float s_reg[4][4];
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                #pragma unroll
                for (int e = 0; e < 4; ++e)
                    s_reg[j][e] = 0.0f;

            // 1. S = Q @ K^T ([16, 64] @ [64, 32])
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                uint32_t bk_hi[4], bk_lo[4];
                ldmatrix_x4(bk_hi[0], bk_hi[1], bk_hi[2], bk_hi[3], &sK_hi[lane][ks * 8]);
                ldmatrix_x4(bk_lo[0], bk_lo[1], bk_lo[2], bk_lo[3], &sK_lo[lane][ks * 8]);

                const uint32_t ah0 = q_hi[ks][0], ah1 = q_hi[ks][1];
                const uint32_t al0 = q_lo[ks][0], al1 = q_lo[ks][1];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    mma_m16n8k8_f32_f16(s_reg[j][0], s_reg[j][1], s_reg[j][2], s_reg[j][3], ah0, ah1, bk_hi[j]);
                    mma_m16n8k8_f32_f16(s_reg[j][0], s_reg[j][1], s_reg[j][2], s_reg[j][3], ah0, ah1, bk_lo[j]);
                    mma_m16n8k8_f32_f16(s_reg[j][0], s_reg[j][1], s_reg[j][2], s_reg[j][3], al0, al1, bk_hi[j]);
                }
            }

            // Undo Q*K prescale and apply causal + seq_len mask on diagonal/tail tiles
            const bool need_mask = (kv_start + Bc - 1 > q_warp_row) || (kv_start + Bc > seq_len);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                s_reg[j][0] *= kInvQK;
                s_reg[j][1] *= kInvQK;
                s_reg[j][2] *= kInvQK;
                s_reg[j][3] *= kInvQK;
                if (need_mask) {
                    const int kc0 = kv_start + j * 8 + tid4 * 2;
                    const int kc1 = kc0 + 1;
                    if (kc0 > r0 || kc0 >= seq_len) s_reg[j][0] = -1e30f;
                    if (kc1 > r0 || kc1 >= seq_len) s_reg[j][1] = -1e30f;
                    if (kc0 > r1 || kc0 >= seq_len) s_reg[j][2] = -1e30f;
                    if (kc1 > r1 || kc1 >= seq_len) s_reg[j][3] = -1e30f;
                }
            }

            // 2. Online Softmax across 4-lane sub-warp
            float rmax0 = -1e30f, rmax1 = -1e30f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                rmax0 = fmaxf(rmax0, fmaxf(s_reg[j][0], s_reg[j][1]));
                rmax1 = fmaxf(rmax1, fmaxf(s_reg[j][2], s_reg[j][3]));
            }
            rmax0 = fmaxf(rmax0, __shfl_xor_sync(kFullMask, rmax0, 1));
            rmax0 = fmaxf(rmax0, __shfl_xor_sync(kFullMask, rmax0, 2));
            rmax1 = fmaxf(rmax1, __shfl_xor_sync(kFullMask, rmax1, 1));
            rmax1 = fmaxf(rmax1, __shfl_xor_sync(kFullMask, rmax1, 2));

            const float m0_new = fmaxf(m0, rmax0);
            const float m1_new = fmaxf(m1, rmax1);
            const float alpha0 = __expf(m0 - m0_new);
            const float alpha1 = __expf(m1 - m1_new);

            float rsum0 = 0.0f, rsum1 = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                s_reg[j][0] = __expf(s_reg[j][0] - m0_new);
                s_reg[j][1] = __expf(s_reg[j][1] - m0_new);
                s_reg[j][2] = __expf(s_reg[j][2] - m1_new);
                s_reg[j][3] = __expf(s_reg[j][3] - m1_new);
                rsum0 += s_reg[j][0] + s_reg[j][1];
                rsum1 += s_reg[j][2] + s_reg[j][3];
            }
            rsum0 += __shfl_xor_sync(kFullMask, rsum0, 1);
            rsum0 += __shfl_xor_sync(kFullMask, rsum0, 2);
            rsum1 += __shfl_xor_sync(kFullMask, rsum1, 1);
            rsum1 += __shfl_xor_sync(kFullMask, rsum1, 2);

            l0 = l0 * alpha0 + rsum0;
            l1 = l1 * alpha1 + rsum1;
            m0 = m0_new;
            m1 = m1_new;

            #pragma unroll
            for (int d_idx = 0; d_idx < 8; ++d_idx) {
                o_reg[d_idx][0] *= alpha0;
                o_reg[d_idx][1] *= alpha0;
                o_reg[d_idx][2] *= alpha1;
                o_reg[d_idx][3] *= alpha1;
            }

            // 3. O += P @ V ([16, 32] @ [32, 64]) — ZERO shuffles needed!
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const float p00 = s_reg[ks][0] * kScaleP;
                const float p01 = s_reg[ks][1] * kScaleP;
                const float p10 = s_reg[ks][2] * kScaleP;
                const float p11 = s_reg[ks][3] * kScaleP;

                const half2 ph0 = __floats2half2_rn(p00, p01);
                const half2 ph1 = __floats2half2_rn(p10, p11);
                const float2 pf0 = __half22float2(ph0);
                const float2 pf1 = __half22float2(ph1);
                const half2 pl0 = __floats2half2_rn(p00 - pf0.x, p01 - pf0.y);
                const half2 pl1 = __floats2half2_rn(p10 - pf1.x, p11 - pf1.y);

                const uint32_t ph_u0 = pack_half2_bits(ph0);
                const uint32_t ph_u1 = pack_half2_bits(ph1);
                const uint32_t pl_u0 = pack_half2_bits(pl0);
                const uint32_t pl_u1 = pack_half2_bits(pl1);

                #pragma unroll
                for (int dh = 0; dh < 2; ++dh) {
                    uint32_t bv_hi[4], bv_lo[4];
                    ldmatrix_x4_trans(bv_hi[0], bv_hi[1], bv_hi[2], bv_hi[3],
                                      &sV_hi[ks * 8 + r8][dh * 32 + j4 * 8]);
                    ldmatrix_x4_trans(bv_lo[0], bv_lo[1], bv_lo[2], bv_lo[3],
                                      &sV_lo[ks * 8 + r8][dh * 32 + j4 * 8]);
                    #pragma unroll
                    for (int in = 0; in < 4; ++in) {
                        const int oj = dh * 4 + in;
                        mma_m16n8k8_f32_f16(o_reg[oj][0], o_reg[oj][1], o_reg[oj][2], o_reg[oj][3], ph_u0, ph_u1, bv_hi[in]);
                        mma_m16n8k8_f32_f16(o_reg[oj][0], o_reg[oj][1], o_reg[oj][2], o_reg[oj][3], ph_u0, ph_u1, bv_lo[in]);
                        mma_m16n8k8_f32_f16(o_reg[oj][0], o_reg[oj][1], o_reg[oj][2], o_reg[oj][3], pl_u0, pl_u1, bv_hi[in]);
                    }
                }
            }
        }
        __syncthreads();
    }

    // Write [seq_len, 512] row-major directly!
    if (r0 < seq_len) {
        const float inv0 = kInvPV / l0;
        float* dst0 = d_attn_out + static_cast<size_t>(r0) * kD + q_head * kHeadDim;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int c = j * 8 + tid4 * 2;
            *reinterpret_cast<float2*>(dst0 + c) =
                make_float2(o_reg[j][0] * inv0, o_reg[j][1] * inv0);
        }
    }
    if (r1 < seq_len) {
        const float inv1 = kInvPV / l1;
        float* dst1 = d_attn_out + static_cast<size_t>(r1) * kD + q_head * kHeadDim;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int c = j * 8 + tid4 * 2;
            *reinterpret_cast<float2*>(dst1 + c) =
                make_float2(o_reg[j][2] * inv1, o_reg[j][3] * inv1);
        }
    }
#else
    (void)d_Q; (void)d_K; (void)d_V; (void)d_attn_out; (void)seq_len;
#endif
}

// ============================================================================
// Kernel 4A & 7A (SM 7.5+ Tensor Core): Linear NT + Fused Residual Add
// Computes out[seq_len, N] = residual[seq_len, N] + A[seq_len, K] @ W[N, K]^T
// (Covers BOTH W_O [512, 512] AND W_down [512, 1408]!)
// ============================================================================
template <int BM>
__global__ __launch_bounds__(256) void linear_nt_residual_tc_kernel(
    const float* __restrict__ A,
    const float* __restrict__ W,
    const float* __restrict__ residual,
    float* __restrict__ out,
    int seq_len,
    int N,
    int K,
    bool aligned_w,
    bool aligned_res_out) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    constexpr int BN = 64;
    constexpr int BK = 32;
    constexpr int kStride = 40;

    __shared__ alignas(16) half sA_hi[BM][kStride];
    __shared__ alignas(16) half sA_lo[BM][kStride];
    __shared__ alignas(16) half sB_hi[BN][kStride];
    __shared__ alignas(16) half sB_lo[BN][kStride];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = warp_id >> 1;  // 0..3
    const int warp_n = warp_id & 1;   // 0..1

    constexpr int kWarpRows = BM / 4;
    constexpr int kMmaM = kWarpRows / 16;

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

    const int load_r = tid >> 3;
    const int load_c = (tid & 7) << 2;
    constexpr int kAPasses = BM / 32;

    for (int k0 = 0; k0 < K; k0 += BK) {
        #pragma unroll
        for (int p = 0; p < kAPasses; ++p) {
            const int r = load_r + p * 32;
            const int gr = block_m + r;
            float4 va = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (gr < seq_len) {
                va = __ldg(reinterpret_cast<const float4*>(
                    A + static_cast<size_t>(gr) * K + k0 + load_c));
            }
            split_scaled_f4(va, kTcScaleA, &sA_hi[r][load_c], &sA_lo[r][load_c]);
        }

        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int r = load_r + p * 32;
            const size_t w_off = static_cast<size_t>(block_n + r) * K + k0 + load_c;
            float4 vw;
            if (aligned_w) {
                vw = __ldg(reinterpret_cast<const float4*>(W + w_off));
            } else {
                vw = make_float4(__ldg(&W[w_off]), __ldg(&W[w_off + 1]),
                                 __ldg(&W[w_off + 2]), __ldg(&W[w_off + 3]));
            }
            split_scaled_f4(vw, kTcScaleB, &sB_hi[r][load_c], &sB_lo[r][load_c]);
        }
        __syncthreads();

        #pragma unroll
        for (int kk = 0; kk < BK; kk += 8) {
            uint32_t b_hi[4], b_lo[4];
            ldmatrix_x4(b_hi[0], b_hi[1], b_hi[2], b_hi[3], &sB_hi[warp_n * 32 + lane][kk]);
            ldmatrix_x4(b_lo[0], b_lo[1], b_lo[2], b_lo[3], &sB_lo[warp_n * 32 + lane][kk]);

            if (kMmaM == 2) {
                uint32_t a_hi[4], a_lo[4];
                ldmatrix_x4(a_hi[0], a_hi[1], a_hi[2], a_hi[3], &sA_hi[warp_m * 32 + lane][kk]);
                ldmatrix_x4(a_lo[0], a_lo[1], a_lo[2], a_lo[3], &sA_lo[warp_m * 32 + lane][kk]);
                #pragma unroll
                for (int im = 0; im < kMmaM; ++im) {
                    const uint32_t ah0 = a_hi[im * 2 + 0], ah1 = a_hi[im * 2 + 1];
                    const uint32_t al0 = a_lo[im * 2 + 0], al1 = a_lo[im * 2 + 1];
                    #pragma unroll
                    for (int in = 0; in < 4; ++in) {
                        mma_m16n8k8_f32_f16(acc[im][in][0], acc[im][in][1], acc[im][in][2], acc[im][in][3], ah0, ah1, b_hi[in]);
                        mma_m16n8k8_f32_f16(acc[im][in][0], acc[im][in][1], acc[im][in][2], acc[im][in][3], ah0, ah1, b_lo[in]);
                        mma_m16n8k8_f32_f16(acc[im][in][0], acc[im][in][1], acc[im][in][2], acc[im][in][3], al0, al1, b_hi[in]);
                    }
                }
            } else {
                uint32_t ah0, ah1, al0, al1;
                const uint32_t addr_hi = static_cast<uint32_t>(__cvta_generic_to_shared(&sA_hi[warp_m * 16 + (lane & 15)][kk]));
                const uint32_t addr_lo = static_cast<uint32_t>(__cvta_generic_to_shared(&sA_lo[warp_m * 16 + (lane & 15)][kk]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n" : "=r"(ah0), "=r"(ah1) : "r"(addr_hi));
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n" : "=r"(al0), "=r"(al1) : "r"(addr_lo));
                #pragma unroll
                for (int in = 0; in < 4; ++in) {
                    mma_m16n8k8_f32_f16(acc[0][in][0], acc[0][in][1], acc[0][in][2], acc[0][in][3], ah0, ah1, b_hi[in]);
                    mma_m16n8k8_f32_f16(acc[0][in][0], acc[0][in][1], acc[0][in][2], acc[0][in][3], ah0, ah1, b_lo[in]);
                    mma_m16n8k8_f32_f16(acc[0][in][0], acc[0][in][1], acc[0][in][2], acc[0][in][3], al0, al1, b_hi[in]);
                }
            }
        }
        __syncthreads();
    }

    const int gid = lane >> 2;
    const int tid4 = lane & 3;
    #pragma unroll
    for (int im = 0; im < kMmaM; ++im) {
        const int r0 = block_m + warp_m * kWarpRows + im * 16 + gid;
        const int r1 = r0 + 8;
        #pragma unroll
        for (int in = 0; in < 4; ++in) {
            const int c0 = block_n + warp_n * 32 + in * 8 + tid4 * 2;
            if (r0 < seq_len) {
                const size_t off0 = static_cast<size_t>(r0) * N + c0;
                const float v0 = acc[im][in][0] * kTcInvAB + __ldg(&residual[off0]);
                const float v1 = acc[im][in][1] * kTcInvAB + __ldg(&residual[off0 + 1]);
                if (aligned_res_out) {
                    *reinterpret_cast<float2*>(out + off0) = make_float2(v0, v1);
                } else {
                    out[off0] = v0;
                    out[off0 + 1] = v1;
                }
            }
            if (r1 < seq_len) {
                const size_t off1 = static_cast<size_t>(r1) * N + c0;
                const float v2 = acc[im][in][2] * kTcInvAB + __ldg(&residual[off1]);
                const float v3 = acc[im][in][3] * kTcInvAB + __ldg(&residual[off1 + 1]);
                if (aligned_res_out) {
                    *reinterpret_cast<float2*>(out + off1) = make_float2(v2, v3);
                } else {
                    out[off1] = v2;
                    out[off1 + 1] = v3;
                }
            }
        }
    }
#else
    (void)A; (void)W; (void)residual; (void)out;
    (void)seq_len; (void)N; (void)K; (void)aligned_w; (void)aligned_res_out;
#endif
}

// ============================================================================
// Kernel 6A (SM 7.5+ Tensor Core): Paired Gate + Up NT Projection + Fused SwiGLU
// Computes ffn_hid[seq_len, 1408] = silu(h_norm @ W_gate^T) * (h_norm @ W_up^T)
// - BM in {128, 64}, BN_PAIR = 32 (32 gate cols + 32 up cols), BK = 32
// - blockIdx.x = m_tile, blockIdx.y = n_tile keeps W_gate & W_up hot in 4 MiB L2!
// ============================================================================
template <int BM>
__global__ __launch_bounds__(256) void paired_gate_up_nt_tc_kernel(
    const float* __restrict__ h_norm,
    const float* __restrict__ W_gate,
    const float* __restrict__ W_up,
    float* __restrict__ ffn_hid,
    int seq_len,
    bool aligned_w) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    constexpr int BN = 32;
    constexpr int BK = 32;
    constexpr int kStride = 40;

    __shared__ alignas(16) half sA_hi[BM][kStride];
    __shared__ alignas(16) half sA_lo[BM][kStride];
    __shared__ alignas(16) half sBg_hi[BN][kStride];
    __shared__ alignas(16) half sBg_lo[BN][kStride];
    __shared__ alignas(16) half sBu_hi[BN][kStride];
    __shared__ alignas(16) half sBu_lo[BN][kStride];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;  // 0..7
    const int lane = tid & 31;     // 0..31

    // Note: blockIdx.x = m_tile (innermost -> all M-tiles share the same W_gate/W_up tile in L2!)
    const int block_m = static_cast<int>(blockIdx.x) * BM;
    const int block_n = static_cast<int>(blockIdx.y) * BN;

    constexpr int kWarpRows = BM / 8;         // 16 (BM=128)
    const int warp_row = warp_id * kWarpRows; // 16 rows per warp!

    float acc_g[4][4];
    float acc_u[4][4];
    #pragma unroll
    for (int in = 0; in < 4; ++in)
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            acc_g[in][e] = 0.0f;
            acc_u[in][e] = 0.0f;
        }

    const int load_r = tid >> 3;        // 0..31
    const int load_c = (tid & 7) << 2;  // 0..28
    constexpr int kAPasses = BM / 32;   // 4

    for (int k0 = 0; k0 < kD; k0 += BK) {
        #pragma unroll
        for (int p = 0; p < kAPasses; ++p) {
            const int r = load_r + p * 32;
            const int gr = block_m + r;
            float4 vh = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (gr < seq_len) {
                vh = __ldg(reinterpret_cast<const float4*>(
                    h_norm + static_cast<size_t>(gr) * kD + k0 + load_c));
            }
            split_scaled_f4(vh, kTcScaleA, &sA_hi[r][load_c], &sA_lo[r][load_c]);
        }

        // 256 threads load [32, 32] of W_gate AND [32, 32] of W_up!
        // tid < 128? Wait: 32 * 8 = 256 float4s per [32, 32]! So all 256 threads load 1 float4 of W_gate AND 1 float4 of W_up!
        const size_t w_off = static_cast<size_t>(block_n + load_r) * kD + k0 + load_c;
        float4 vwg, vwu;
        if (aligned_w) {
            vwg = __ldg(reinterpret_cast<const float4*>(W_gate + w_off));
            vwu = __ldg(reinterpret_cast<const float4*>(W_up + w_off));
        } else {
            vwg = make_float4(__ldg(&W_gate[w_off]), __ldg(&W_gate[w_off + 1]),
                              __ldg(&W_gate[w_off + 2]), __ldg(&W_gate[w_off + 3]));
            vwu = make_float4(__ldg(&W_up[w_off]), __ldg(&W_up[w_off + 1]),
                              __ldg(&W_up[w_off + 2]), __ldg(&W_up[w_off + 3]));
        }
        split_scaled_f4(vwg, kTcScaleB, &sBg_hi[load_r][load_c], &sBg_lo[load_r][load_c]);
        split_scaled_f4(vwu, kTcScaleB, &sBu_hi[load_r][load_c], &sBu_lo[load_r][load_c]);
        __syncthreads();

        #pragma unroll
        for (int kk = 0; kk < BK; kk += 8) {
            uint32_t ah0, ah1, al0, al1;
            const uint32_t addr_hi = static_cast<uint32_t>(__cvta_generic_to_shared(&sA_hi[warp_row + (lane & 15)][kk]));
            const uint32_t addr_lo = static_cast<uint32_t>(__cvta_generic_to_shared(&sA_lo[warp_row + (lane & 15)][kk]));
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n" : "=r"(ah0), "=r"(ah1) : "r"(addr_hi));
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n" : "=r"(al0), "=r"(al1) : "r"(addr_lo));

            uint32_t bg_hi[4], bg_lo[4], bu_hi[4], bu_lo[4];
            ldmatrix_x4(bg_hi[0], bg_hi[1], bg_hi[2], bg_hi[3], &sBg_hi[lane][kk]);
            ldmatrix_x4(bg_lo[0], bg_lo[1], bg_lo[2], bg_lo[3], &sBg_lo[lane][kk]);
            ldmatrix_x4(bu_hi[0], bu_hi[1], bu_hi[2], bu_hi[3], &sBu_hi[lane][kk]);
            ldmatrix_x4(bu_lo[0], bu_lo[1], bu_lo[2], bu_lo[3], &sBu_lo[lane][kk]);

            #pragma unroll
            for (int in = 0; in < 4; ++in) {
                mma_m16n8k8_f32_f16(acc_g[in][0], acc_g[in][1], acc_g[in][2], acc_g[in][3], ah0, ah1, bg_hi[in]);
                mma_m16n8k8_f32_f16(acc_g[in][0], acc_g[in][1], acc_g[in][2], acc_g[in][3], ah0, ah1, bg_lo[in]);
                mma_m16n8k8_f32_f16(acc_g[in][0], acc_g[in][1], acc_g[in][2], acc_g[in][3], al0, al1, bg_hi[in]);

                mma_m16n8k8_f32_f16(acc_u[in][0], acc_u[in][1], acc_u[in][2], acc_u[in][3], ah0, ah1, bu_hi[in]);
                mma_m16n8k8_f32_f16(acc_u[in][0], acc_u[in][1], acc_u[in][2], acc_u[in][3], ah0, ah1, bu_lo[in]);
                mma_m16n8k8_f32_f16(acc_u[in][0], acc_u[in][1], acc_u[in][2], acc_u[in][3], al0, al1, bu_hi[in]);
            }
        }
        __syncthreads();
    }

    const int gid = lane >> 2;
    const int tid4 = lane & 3;
    const int r0 = block_m + warp_row + gid;
    const int r1 = r0 + 8;
    #pragma unroll
    for (int in = 0; in < 4; ++in) {
        const int c0 = block_n + in * 8 + tid4 * 2;
        if (r0 < seq_len) {
            const float g0 = acc_g[in][0] * kTcInvAB;
            const float g1 = acc_g[in][1] * kTcInvAB;
            const float u0 = acc_u[in][0] * kTcInvAB;
            const float u1 = acc_u[in][1] * kTcInvAB;
            *reinterpret_cast<float2*>(ffn_hid + static_cast<size_t>(r0) * kFfnHidden + c0) =
                make_float2(silu_safe(g0) * u0, silu_safe(g1) * u1);
        }
        if (r1 < seq_len) {
            const float g2 = acc_g[in][2] * kTcInvAB;
            const float g3 = acc_g[in][3] * kTcInvAB;
            const float u2 = acc_u[in][2] * kTcInvAB;
            const float u3 = acc_u[in][3] * kTcInvAB;
            *reinterpret_cast<float2*>(ffn_hid + static_cast<size_t>(r1) * kFfnHidden + c0) =
                make_float2(silu_safe(g2) * u2, silu_safe(g3) * u3);
        }
    }
#else
    (void)h_norm; (void)W_gate; (void)W_up; (void)ffn_hid; (void)seq_len; (void)aligned_w;
#endif
}

// ============================================================================
// Default compute_52 PTX Fast Fallback Engine (Double-Buffered 8x8 SIMT + FlashAttn)
// ============================================================================
__global__ __launch_bounds__(256) void fused_qkv_rope_simt_kernel(
    const float* __restrict__ x_norm,
    const float* __restrict__ w_qkv,
    const float* __restrict__ cos_tab,
    const float* __restrict__ sin_tab,
    float* __restrict__ d_Q,
    float* __restrict__ d_K,
    float* __restrict__ d_V,
    int seq_len,
    bool aligned_w) {
    constexpr int BM = 64;
    constexpr int BN = 64;
    constexpr int BK = 16;

    union SharedSimtQkv {
        struct {
            alignas(16) float As[2][BK][BM + 4];
            alignas(16) float Bs[2][BK][BN + 4];
        } g;
        alignas(16) float qk[64][68];
    };
    __shared__ SharedSimtQkv smem;

    const int tid = static_cast<int>(threadIdx.x);
    const int ty = tid >> 4;  // 0..15 (rows ty*4..ty*4+3)
    const int tx = tid & 15;  // 0..15 (cols tx*4..tx*4+3)

    const int hb = static_cast<int>(blockIdx.x);  // 0..11
    const int block_m = static_cast<int>(blockIdx.y) * BM;
    const int block_n = hb * BN;

    float acc[4][4] = {{0}};
    const int r64 = tid >> 2;        // 0..63
    const int c4 = (tid & 3) << 2;   // 0, 4, 8, 12

    auto fetch_a = [&](int k_base) -> float4 {
        const int gr = block_m + r64;
        if (gr < seq_len) {
            return __ldg(reinterpret_cast<const float4*>(
                x_norm + static_cast<size_t>(gr) * kD + k_base + c4));
        }
        return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    };
    auto fetch_b = [&](int k_base) -> float4 {
        const size_t off = static_cast<size_t>(block_n + r64) * kD + k_base + c4;
        if (aligned_w) {
            return __ldg(reinterpret_cast<const float4*>(w_qkv + off));
        }
        return make_float4(__ldg(&w_qkv[off]), __ldg(&w_qkv[off + 1]),
                           __ldg(&w_qkv[off + 2]), __ldg(&w_qkv[off + 3]));
    };

    float4 la = fetch_a(0), lb = fetch_b(0);
    smem.g.As[0][c4 + 0][r64] = la.x; smem.g.As[0][c4 + 1][r64] = la.y;
    smem.g.As[0][c4 + 2][r64] = la.z; smem.g.As[0][c4 + 3][r64] = la.w;
    smem.g.Bs[0][c4 + 0][r64] = lb.x; smem.g.Bs[0][c4 + 1][r64] = lb.y;
    smem.g.Bs[0][c4 + 2][r64] = lb.z; smem.g.Bs[0][c4 + 3][r64] = lb.w;
    __syncthreads();

    constexpr int kTiles = kD / BK;
    for (int kt = 0; kt < kTiles; ++kt) {
        const int cur = kt & 1, nxt = cur ^ 1;
        if (kt + 1 < kTiles) {
            la = fetch_a((kt + 1) * BK);
            lb = fetch_b((kt + 1) * BK);
        }
        #pragma unroll
        for (int k = 0; k < BK; ++k) {
            const float4 ra = *reinterpret_cast<const float4*>(&smem.g.As[cur][k][ty * 4]);
            const float4 rb = *reinterpret_cast<const float4*>(&smem.g.Bs[cur][k][tx * 4]);
            acc[0][0] = fmaf(ra.x, rb.x, acc[0][0]); acc[0][1] = fmaf(ra.x, rb.y, acc[0][1]);
            acc[0][2] = fmaf(ra.x, rb.z, acc[0][2]); acc[0][3] = fmaf(ra.x, rb.w, acc[0][3]);
            acc[1][0] = fmaf(ra.y, rb.x, acc[1][0]); acc[1][1] = fmaf(ra.y, rb.y, acc[1][1]);
            acc[1][2] = fmaf(ra.y, rb.z, acc[1][2]); acc[1][3] = fmaf(ra.y, rb.w, acc[1][3]);
            acc[2][0] = fmaf(ra.z, rb.x, acc[2][0]); acc[2][1] = fmaf(ra.z, rb.y, acc[2][1]);
            acc[2][2] = fmaf(ra.z, rb.z, acc[2][2]); acc[2][3] = fmaf(ra.z, rb.w, acc[2][3]);
            acc[3][0] = fmaf(ra.w, rb.x, acc[3][0]); acc[3][1] = fmaf(ra.w, rb.y, acc[3][1]);
            acc[3][2] = fmaf(ra.w, rb.z, acc[3][2]); acc[3][3] = fmaf(ra.w, rb.w, acc[3][3]);
        }
        if (kt + 1 < kTiles) {
            smem.g.As[nxt][c4 + 0][r64] = la.x; smem.g.As[nxt][c4 + 1][r64] = la.y;
            smem.g.As[nxt][c4 + 2][r64] = la.z; smem.g.As[nxt][c4 + 3][r64] = la.w;
            smem.g.Bs[nxt][c4 + 0][r64] = lb.x; smem.g.Bs[nxt][c4 + 1][r64] = lb.y;
            smem.g.Bs[nxt][c4 + 2][r64] = lb.z; smem.g.Bs[nxt][c4 + 3][r64] = lb.w;
        }
        __syncthreads();
    }

    float* head_dst = (hb < 8)
                          ? (d_Q + static_cast<size_t>(hb) * seq_len * kHeadDim)
                          : ((hb < 10)
                                 ? (d_K + static_cast<size_t>(hb - 8) * seq_len * kHeadDim)
                                 : (d_V + static_cast<size_t>(hb - 10) * seq_len * kHeadDim));

    if (hb >= 10) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int gr = block_m + ty * 4 + i;
            if (gr < seq_len) {
                *reinterpret_cast<float4*>(head_dst + static_cast<size_t>(gr) * kHeadDim + tx * 4) =
                    make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
            }
        }
        return;
    }

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        *reinterpret_cast<float4*>(&smem.qk[ty * 4 + i][tx * 4]) =
            make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
    }
    __syncthreads();

    const int rope_r0 = tid >> 3;
    const int rope_d4 = (tid & 7) << 2;
    #pragma unroll
    for (int rp = 0; rp < 2; ++rp) {
        const int sr = rope_r0 + rp * 32;
        const int gr = block_m + sr;
        if (gr < seq_len) {
            const float4 q1 = *reinterpret_cast<const float4*>(&smem.qk[sr][rope_d4]);
            const float4 q2 = *reinterpret_cast<const float4*>(&smem.qk[sr][32 + rope_d4]);
            const size_t cs_off = static_cast<size_t>(gr) * 32 + rope_d4;
            float4 cv = make_float4(__ldg(&cos_tab[cs_off]), __ldg(&cos_tab[cs_off + 1]),
                                    __ldg(&cos_tab[cs_off + 2]), __ldg(&cos_tab[cs_off + 3]));
            float4 sv = make_float4(__ldg(&sin_tab[cs_off]), __ldg(&sin_tab[cs_off + 1]),
                                    __ldg(&sin_tab[cs_off + 2]), __ldg(&sin_tab[cs_off + 3]));
            *reinterpret_cast<float4*>(head_dst + static_cast<size_t>(gr) * kHeadDim + rope_d4) =
                make_float4(q1.x * cv.x - q2.x * sv.x, q1.y * cv.y - q2.y * sv.y,
                            q1.z * cv.z - q2.z * sv.z, q1.w * cv.w - q2.w * sv.w);
            *reinterpret_cast<float4*>(head_dst + static_cast<size_t>(gr) * kHeadDim + 32 + rope_d4) =
                make_float4(q1.x * sv.x + q2.x * cv.x, q1.y * sv.y + q2.y * cv.y,
                            q1.z * sv.z + q2.z * cv.z, q1.w * sv.w + q2.w * cv.w);
        }
    }
}

__global__ __launch_bounds__(256) void causal_gqa_flash_simt_d64_kernel(
    const float* __restrict__ d_Q,
    const float* __restrict__ d_K,
    const float* __restrict__ d_V,
    float* __restrict__ d_attn_out,
    int seq_len) {
    // 8 warps = 8 query rows per block, Bc = 16, D = 64 (2 floats/lane!)
    constexpr int Br = 8;
    constexpr int Bc = 16;
    constexpr int kStride = 68;
    __shared__ alignas(16) float sK[Bc][kStride];
    __shared__ alignas(16) float sV[Bc][kStride];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const int q_tile = static_cast<int>(gridDim.x) - 1 - static_cast<int>(blockIdx.x);
    const int q_head = static_cast<int>(blockIdx.y);
    const int kv_head = q_head >> 2;

    const int q_block_row = q_tile * Br;
    const int q_row = q_block_row + warp_id;
    const bool valid_q = (q_row < seq_len);

    const float* k_base = d_K + static_cast<size_t>(kv_head) * seq_len * kHeadDim;
    const float* v_base = d_V + static_cast<size_t>(kv_head) * seq_len * kHeadDim;

    float2 q2 = make_float2(0.0f, 0.0f);
    if (valid_q) {
        q2 = __ldg(reinterpret_cast<const float2*>(
            d_Q + (static_cast<size_t>(q_head) * seq_len + q_row) * kHeadDim + lane * 2));
        q2.x *= kAttnScale;
        q2.y *= kAttnScale;
    }

    float2 o2 = make_float2(0.0f, 0.0f);
    float m = -1e30f;
    float l = 0.0f;

    // 256 threads load [16, 64] = 256 float4s (1 float4 per thread!)
    const int ld_r = tid >> 4;         // 0..15
    const int ld_c4 = (tid & 15) << 2; // 0..60
    const int max_key = (q_block_row + Br - 1 < seq_len - 1) ? (q_block_row + Br - 1) : (seq_len - 1);

    for (int kv_start = 0; kv_start <= max_key; kv_start += Bc) {
        const int gk = kv_start + ld_r;
        float4 vk = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 vv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (gk < seq_len) {
            const size_t off = static_cast<size_t>(gk) * kHeadDim + ld_c4;
            vk = __ldg(reinterpret_cast<const float4*>(k_base + off));
            vv = __ldg(reinterpret_cast<const float4*>(v_base + off));
        }
        *reinterpret_cast<float4*>(&sK[ld_r][ld_c4]) = vk;
        *reinterpret_cast<float4*>(&sV[ld_r][ld_c4]) = vv;
        __syncthreads();

        if (valid_q) {
            const int r_lim = (q_row - kv_start + 1 < Bc) ? (q_row - kv_start + 1) : Bc;
            for (int r = 0; r < r_lim; ++r) {
                const float2 kr = *reinterpret_cast<const float2*>(&sK[r][lane * 2]);
                float dot = fmaf(q2.x, kr.x, q2.y * kr.y);
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    dot += __shfl_xor_sync(kFullMask, dot, off);
                }
                const float m_new = fmaxf(m, dot);
                const float alpha = __expf(m - m_new);
                const float p = __expf(dot - m_new);
                l = fmaf(l, alpha, p);
                const float2 vr = *reinterpret_cast<const float2*>(&sV[r][lane * 2]);
                o2.x = fmaf(p, vr.x, o2.x * alpha);
                o2.y = fmaf(p, vr.y, o2.y * alpha);
                m = m_new;
            }
        }
        __syncthreads();
    }

    if (valid_q) {
        const float inv_l = 1.0f / l;
        *reinterpret_cast<float2*>(d_attn_out + static_cast<size_t>(q_row) * kD + q_head * kHeadDim + lane * 2) =
            make_float2(o2.x * inv_l, o2.y * inv_l);
    }
}

__global__ __launch_bounds__(256) void linear_nt_residual_simt_kernel(
    const float* __restrict__ A,
    const float* __restrict__ W,
    const float* __restrict__ residual,
    float* __restrict__ out,
    int seq_len,
    int N,
    int K,
    bool aligned_w,
    bool aligned_res_out) {
    constexpr int BM = 128;
    constexpr int BN = 128;
    constexpr int BK = 8;

    __shared__ alignas(16) float As[2][BK][BM + 4];
    __shared__ alignas(16) float Bs[2][BK][BN + 4];

    const int tid = static_cast<int>(threadIdx.x);
    const int ty = tid >> 4;
    const int tx = tid & 15;
    const int block_m = static_cast<int>(blockIdx.y) * BM;
    const int block_n = static_cast<int>(blockIdx.x) * BN;

    float acc[8][8] = {{0}};
    const int r128 = tid >> 1;       // 0..127
    const int c4 = (tid & 1) << 2;   // 0 or 4

    auto fetch_a = [&](int k_base) -> float4 {
        const int gr = block_m + r128;
        if (gr < seq_len) {
            return __ldg(reinterpret_cast<const float4*>(
                A + static_cast<size_t>(gr) * K + k_base + c4));
        }
        return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    };
    auto fetch_b = [&](int k_base) -> float4 {
        const int gn = block_n + r128;
        if (gn < N) {
            const size_t off = static_cast<size_t>(gn) * K + k_base + c4;
            if (aligned_w) return __ldg(reinterpret_cast<const float4*>(W + off));
            return make_float4(__ldg(&W[off]), __ldg(&W[off + 1]),
                               __ldg(&W[off + 2]), __ldg(&W[off + 3]));
        }
        return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    };

    float4 la = fetch_a(0), lb = fetch_b(0);
    As[0][c4 + 0][r128] = la.x; As[0][c4 + 1][r128] = la.y;
    As[0][c4 + 2][r128] = la.z; As[0][c4 + 3][r128] = la.w;
    Bs[0][c4 + 0][r128] = lb.x; Bs[0][c4 + 1][r128] = lb.y;
    Bs[0][c4 + 2][r128] = lb.z; Bs[0][c4 + 3][r128] = lb.w;
    __syncthreads();

    const int k_tiles = K / BK;
    for (int kt = 0; kt < k_tiles; ++kt) {
        const int cur = kt & 1, nxt = cur ^ 1;
        if (kt + 1 < k_tiles) {
            la = fetch_a((kt + 1) * BK);
            lb = fetch_b((kt + 1) * BK);
        }
        #pragma unroll
        for (int k = 0; k < BK; ++k) {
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
        if (kt + 1 < k_tiles) {
            As[nxt][c4 + 0][r128] = la.x; As[nxt][c4 + 1][r128] = la.y;
            As[nxt][c4 + 2][r128] = la.z; As[nxt][c4 + 3][r128] = la.w;
            Bs[nxt][c4 + 0][r128] = lb.x; Bs[nxt][c4 + 1][r128] = lb.y;
            Bs[nxt][c4 + 2][r128] = lb.z; Bs[nxt][c4 + 3][r128] = lb.w;
        }
        __syncthreads();
    }

    #pragma unroll
    for (int sm = 0; sm < 2; ++sm) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int gr = block_m + sm * 64 + ty * 4 + i;
            if (gr < seq_len) {
                const int ii = sm * 4 + i;
                #pragma unroll
                for (int sn = 0; sn < 2; ++sn) {
                    const int gc = block_n + sn * 64 + tx * 4;
                    if (gc < N) {
                        const int jj = sn * 4;
                        const size_t off = static_cast<size_t>(gr) * N + gc;
                        const float v0 = acc[ii][jj + 0] + __ldg(&residual[off + 0]);
                        const float v1 = acc[ii][jj + 1] + __ldg(&residual[off + 1]);
                        const float v2 = acc[ii][jj + 2] + __ldg(&residual[off + 2]);
                        const float v3 = acc[ii][jj + 3] + __ldg(&residual[off + 3]);
                        if (aligned_res_out) {
                            *reinterpret_cast<float4*>(out + off) = make_float4(v0, v1, v2, v3);
                        } else {
                            out[off + 0] = v0; out[off + 1] = v1;
                            out[off + 2] = v2; out[off + 3] = v3;
                        }
                    }
                }
            }
        }
    }
}

__global__ __launch_bounds__(256) void paired_gate_up_nt_simt_kernel(
    const float* __restrict__ h_norm,
    const float* __restrict__ W_gate,
    const float* __restrict__ W_up,
    float* __restrict__ ffn_hid,
    int seq_len,
    bool aligned_w) {
    constexpr int BM = 128;
    constexpr int BN = 64;
    constexpr int BK = 8;

    __shared__ alignas(16) float As[2][BK][BM + 4];
    __shared__ alignas(16) float Bgs[2][BK][BN + 4];
    __shared__ alignas(16) float Bus[2][BK][BN + 4];

    const int tid = static_cast<int>(threadIdx.x);
    const int ty = tid >> 4;
    const int tx = tid & 15;
    const int block_m = static_cast<int>(blockIdx.x) * BM;
    const int block_n = static_cast<int>(blockIdx.y) * BN;

    float acc_g[8][4] = {{0}};
    float acc_u[8][4] = {{0}};

    const int a_r = tid >> 1;        // 0..127
    const int a_c = (tid & 1) << 2;  // 0 or 4
    const bool is_up = (tid >= 128);
    const int b_tid = tid & 127;
    const int b_r = b_tid >> 1;       // 0..63
    const int b_c = (b_tid & 1) << 2; // 0 or 4

    auto fetch_a = [&](int k_base) -> float4 {
        const int gr = block_m + a_r;
        if (gr < seq_len) {
            return __ldg(reinterpret_cast<const float4*>(
                h_norm + static_cast<size_t>(gr) * kD + k_base + a_c));
        }
        return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    };
    auto fetch_b = [&](int k_base) -> float4 {
        const float* W = is_up ? W_up : W_gate;
        const size_t off = static_cast<size_t>(block_n + b_r) * kD + k_base + b_c;
        if (aligned_w) return __ldg(reinterpret_cast<const float4*>(W + off));
        return make_float4(__ldg(&W[off]), __ldg(&W[off + 1]),
                           __ldg(&W[off + 2]), __ldg(&W[off + 3]));
    };

    float4 la = fetch_a(0), lb = fetch_b(0);
    As[0][a_c + 0][a_r] = la.x; As[0][a_c + 1][a_r] = la.y;
    As[0][a_c + 2][a_r] = la.z; As[0][a_c + 3][a_r] = la.w;
    float (&dst0)[BK][BN + 4] = is_up ? Bus[0] : Bgs[0];
    dst0[b_c + 0][b_r] = lb.x; dst0[b_c + 1][b_r] = lb.y;
    dst0[b_c + 2][b_r] = lb.z; dst0[b_c + 3][b_r] = lb.w;
    __syncthreads();

    constexpr int kTiles = kD / BK;
    for (int kt = 0; kt < kTiles; ++kt) {
        const int cur = kt & 1, nxt = cur ^ 1;
        if (kt + 1 < kTiles) {
            la = fetch_a((kt + 1) * BK);
            lb = fetch_b((kt + 1) * BK);
        }
        #pragma unroll
        for (int k = 0; k < BK; ++k) {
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
        if (kt + 1 < kTiles) {
            As[nxt][a_c + 0][a_r] = la.x; As[nxt][a_c + 1][a_r] = la.y;
            As[nxt][a_c + 2][a_r] = la.z; As[nxt][a_c + 3][a_r] = la.w;
            float (&dstn)[BK][BN + 4] = is_up ? Bus[nxt] : Bgs[nxt];
            dstn[b_c + 0][b_r] = lb.x; dstn[b_c + 1][b_r] = lb.y;
            dstn[b_c + 2][b_r] = lb.z; dstn[b_c + 3][b_r] = lb.w;
        }
        __syncthreads();
    }

    const int gc = block_n + tx * 4;
    #pragma unroll
    for (int sm = 0; sm < 2; ++sm) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int gr = block_m + sm * 64 + ty * 4 + i;
            if (gr < seq_len) {
                const int ii = sm * 4 + i;
                *reinterpret_cast<float4*>(ffn_hid + static_cast<size_t>(gr) * kFfnHidden + gc) =
                    make_float4(silu_safe(acc_g[ii][0]) * acc_u[ii][0],
                                silu_safe(acc_g[ii][1]) * acc_u[ii][1],
                                silu_safe(acc_g[ii][2]) * acc_u[ii][2],
                                silu_safe(acc_g[ii][3]) * acc_u[ii][3]);
            }
        }
    }
}

inline bool has_sm75_llama_ptx() {
    static int cached = -1;
    if (cached < 0) {
        cudaFuncAttributes attr{};
        const cudaError_t err = cudaFuncGetAttributes(
            &attr, reinterpret_cast<const void*>(causal_gqa_flash_tc_d64_kernel));
        cached = (err == cudaSuccess && attr.ptxVersion >= 75) ? 1 : 0;
    }
    return cached == 1;
}

inline bool is_16b(const void* p) {
    return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u;
}

inline size_t align64(size_t n) {
    return (n + 63u) & ~static_cast<size_t>(63u);
}

}  // namespace

extern "C" void solve(
    const float* x,
    float* output,
    const float* weights,
    const float* cos,
    const float* sin,
    int seq_len) {
    if (seq_len <= 0) return;

    // Workspace layout (256-byte aligned sub-buffers, reused across attention & FFN!):
    // - buf_a    : [seq_len, 512]   (holds x_norm, then attn_out, then h_norm)
    // - buf_hid  : [seq_len, 512]   (holds hidden = x + attn_proj)
    // - buf_big  : max(seq_len * 768, seq_len * 1408) (holds Q+K+V during attn, then ffn_hid!)
    const size_t S = static_cast<size_t>(seq_len);
    const size_t sz_d = align64(S * kD);
    const size_t sz_q = align64(S * kQDim);
    const size_t sz_kv = align64(S * kKVDim);
    const size_t sz_qkv = sz_q + 2u * sz_kv;
    const size_t sz_ffn = align64(S * kFfnHidden);
    const size_t sz_big = (sz_qkv > sz_ffn) ? sz_qkv : sz_ffn;

    float* ws = ensure_ws(sz_d * 2u + sz_big);
    float* buf_a = ws;
    float* buf_hid = buf_a + sz_d;
    float* buf_big = buf_hid + sz_d;
    float* d_Q = buf_big;
    float* d_K = d_Q + sz_q;
    float* d_V = d_K + sz_kv;
    float* d_ffn = buf_big;

    const float* rms1_w = weights + kORms1W;
    const float* w_qkv = weights + kOWq;
    const float* w_o = weights + kOWo;
    const float* rms2_w = weights + kORms2W;
    const float* w_gate = weights + kOWGate;
    const float* w_up = weights + kOWUp;
    const float* w_down = weights + kOWDown;

    const bool aligned_w = is_16b(weights);
    const bool aligned_x = is_16b(x);
    const bool aligned_out = is_16b(output);

    // 1. Pre-Attention RMSNorm (x -> buf_a)
    rmsnorm_512_kernel<<<seq_len, 128>>>(x, rms1_w, buf_a, seq_len, aligned_x && aligned_w);

    if (has_sm75_llama_ptx()) {
        // 2. Fused Packed QKV + RoPE + Head-Major Store
        if (seq_len >= 96) {
            fused_qkv_rope_tc_kernel<128><<<dim3(12u, static_cast<unsigned>((seq_len + 127) / 128)), 256>>>(
                buf_a, w_qkv, cos, sin, d_Q, d_K, d_V, seq_len, aligned_w);
        } else {
            fused_qkv_rope_tc_kernel<64><<<dim3(12u, static_cast<unsigned>((seq_len + 63) / 64)), 256>>>(
                buf_a, w_qkv, cos, sin, d_Q, d_K, d_V, seq_len, aligned_w);
        }

        // 3. Causal GQA FlashAttention (writes [seq_len, 512] row-major into buf_a)
        causal_gqa_flash_tc_d64_kernel<<<dim3(static_cast<unsigned>((seq_len + 63) / 64), kNumQHeads), 128>>>(
            d_Q, d_K, d_V, buf_a, seq_len);

        // 4. W_O Projection + Residual 1 (buf_hid = x + buf_a @ W_O^T)
        if (seq_len >= 96) {
            linear_nt_residual_tc_kernel<128><<<dim3(kD / 64, static_cast<unsigned>((seq_len + 127) / 128)), 256>>>(
                buf_a, w_o, x, buf_hid, seq_len, kD, kD, aligned_w, aligned_x);
        } else {
            linear_nt_residual_tc_kernel<64><<<dim3(kD / 64, static_cast<unsigned>((seq_len + 63) / 64)), 256>>>(
                buf_a, w_o, x, buf_hid, seq_len, kD, kD, aligned_w, aligned_x);
        }

        // 5. Pre-FFN RMSNorm (buf_hid -> buf_a)
        rmsnorm_512_kernel<<<seq_len, 128>>>(buf_hid, rms2_w, buf_a, seq_len, aligned_w);

        // 6. Paired Gate + Up + Fused SwiGLU (buf_a -> d_ffn [seq_len, 1408])
        paired_gate_up_nt_tc_kernel<128><<<dim3(static_cast<unsigned>((seq_len + 127) / 128), kFfnHidden / 32), 256>>>(
            buf_a, w_gate, w_up, d_ffn, seq_len, aligned_w);

        // 7. W_down Projection + Residual 2 (output = buf_hid + d_ffn @ W_down^T)
        if (seq_len >= 96) {
            linear_nt_residual_tc_kernel<128><<<dim3(kD / 64, static_cast<unsigned>((seq_len + 127) / 128)), 256>>>(
                d_ffn, w_down, buf_hid, output, seq_len, kD, kFfnHidden, aligned_w, aligned_out);
        } else {
            linear_nt_residual_tc_kernel<64><<<dim3(kD / 64, static_cast<unsigned>((seq_len + 63) / 64)), 256>>>(
                d_ffn, w_down, buf_hid, output, seq_len, kD, kFfnHidden, aligned_w, aligned_out);
        }
        return;
    }

    // Default compute_52 PTX path: Double-buffered SIMT + Vectorized FlashAttention
    fused_qkv_rope_simt_kernel<<<dim3(12u, static_cast<unsigned>((seq_len + 63) / 64)), 256>>>(
        buf_a, w_qkv, cos, sin, d_Q, d_K, d_V, seq_len, aligned_w);

    causal_gqa_flash_simt_d64_kernel<<<dim3(static_cast<unsigned>((seq_len + 7) / 8), kNumQHeads), 256>>>(
        d_Q, d_K, d_V, buf_a, seq_len);

    linear_nt_residual_simt_kernel<<<dim3(kD / 128, static_cast<unsigned>((seq_len + 127) / 128)), 256>>>(
        buf_a, w_o, x, buf_hid, seq_len, kD, kD, aligned_w, aligned_x);

    rmsnorm_512_kernel<<<seq_len, 128>>>(buf_hid, rms2_w, buf_a, seq_len, aligned_w);

    paired_gate_up_nt_simt_kernel<<<dim3(static_cast<unsigned>((seq_len + 127) / 128), kFfnHidden / 64), 256>>>(
        buf_a, w_gate, w_up, d_ffn, seq_len, aligned_w);

    linear_nt_residual_simt_kernel<<<dim3(kD / 128, static_cast<unsigned>((seq_len + 127) / 128)), 256>>>(
        d_ffn, w_down, buf_hid, output, seq_len, kD, kFfnHidden, aligned_w, aligned_out);
}
