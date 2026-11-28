#include <cuda_runtime.h>
#include <cmath>
#include <cstddef>
#include <cstdint>

#ifndef ADDER_MODE
// Mode 0 (default): kThreads=128 (4 warps/block, 20.2 KiB smem -> 3 blocks = 384 threads/SM),
//                   3-step chunked warp staging + 30-lane coalesced 120B/80B warp stores
// Mode 1          : kThreads=64 (2 warps/block, 32.0 KiB smem),
//                   full 110-float warp staging + float4 stores
#define ADDER_MODE 0
#endif

namespace {

constexpr int kVocabSize = 10;
constexpr int kPromptLen = 31;
constexpr int kOutputDigits = 11;
constexpr int kMaxKeyPos = kPromptLen + kOutputDigits - 1;  // 41 (positions 0..40)
constexpr int kRowOutFloats = kOutputDigits * kVocabSize;   // 110
constexpr float kRmsEps = 1e-6f;
constexpr float kInvEmbedConst = 1e-3f;                     // 1.0f / 1000.0f
constexpr float kOmega = 0.33069396353576769f;              // 2 * pi / 19
constexpr float kAttnScale = 52.91764988494996f;            // (1/sqrt(2)) * S^2
constexpr unsigned kFullMask = 0xffffffffu;

#if ADDER_MODE == 1
__device__ __forceinline__ void st_cs_f32(float* ptr, float v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    asm volatile("st.global.cs.f32 [%0], %1;" :: "l"(ptr), "f"(v));
#else
    *ptr = v;
#endif
}

__device__ __forceinline__ void st_cs_v4(float4* ptr, float4 v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    asm volatile("st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};"
                 :: "l"(ptr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w));
#else
    *ptr = v;
#endif
}
#endif

__device__ __forceinline__ float silu_fast_exact(float x) {
    if (x < -88.0f) {
        return 0.0f;
    }
    if (x > 24.0f) {
        return x;
    }
    return x / (1.0f + __expf(-x));
}

template <int kThreads>
__device__ __forceinline__ void init_adder_tables_smem(
    const float* __restrict__ weights,
    float2 s_embed[kVocabSize],
    float s_v0[kVocabSize],
    float* s_scratch,  // reuses s_warp_buf[0] (needs only 30 floats = 120 B) before warps use it!
    float2 s_k_rot[kMaxKeyPos][kVocabSize],
    float2 s_q_scaled[kOutputDigits][kVocabSize],
    float s_mlp_norm[6],
    int tid) {
    float2* s_q_unit = reinterpret_cast<float2*>(s_scratch);           // 10 float2s = 20 floats
    float* s_k_unit0 = s_scratch + 2 * kVocabSize;                     // 10 floats
    if (tid < kVocabSize) {
        const float ew0 = __ldg(&weights[0]);
        const float ew1 = __ldg(&weights[1]);
        const float qw0 = __ldg(&weights[2]);
        const float qw1 = __ldg(&weights[3]);
        const float vw = __ldg(&weights[4]);

        const float fd = static_cast<float>(tid);
        const float e0 = ew0 - ew1 * (fd * fd);
        const float e1 = -fd;
        s_embed[tid] = make_float2(e0, e1);

        const float inv_h = rsqrtf(0.5f * (e0 * e0 + e1 * e1) + kRmsEps);
        const float hn0 = e0 * inv_h;
        const float hn1 = e1 * inv_h;
        s_v0[tid] = hn1 * vw;

        const float q0r = hn0 * qw0;
        const float q1r = hn0 * qw1;
        const float inv_q = rsqrtf(0.5f * (q0r * q0r + q1r * q1r) + kRmsEps);
        s_q_unit[tid] = make_float2(q0r * inv_q, q1r * inv_q);

        const float inv_k = rsqrtf(0.5f * (hn0 * hn0) + kRmsEps);
        s_k_unit0[tid] = hn0 * inv_k;

        if (tid < 5) {
            s_mlp_norm[tid] = __ldg(&weights[5 + tid]);
        }
    }
    __syncthreads();

    // Populate all 41 * 10 = 410 key RoPE entries and 11 * 10 = 110 scaled query RoPE entries
    for (int idx = tid; idx < kMaxKeyPos * kVocabSize; idx += kThreads) {
        const int pos = idx / kVocabSize;
        const int d = idx - pos * kVocabSize;
        float sa, ca;
        sincosf(static_cast<float>(pos) * kOmega, &sa, &ca);

        const float k0 = s_k_unit0[d];
        s_k_rot[pos][d] = make_float2(k0 * ca, k0 * sa);

        if (pos >= kPromptLen - 1) {
            const int step = pos - (kPromptLen - 1);  // 0..10 (positions 30..40)
            const float2 qu = s_q_unit[d];
            const float qr0 = (qu.x * ca - qu.y * sa) * kAttnScale;
            const float qr1 = (qu.x * sa + qu.y * ca) * kAttnScale;
            s_q_scaled[step][d] = make_float2(qr0, qr1);
        }
    }
    __syncthreads();
}

#define ADDER_ATTN_STEP(pos_idx, tok_expr)                               \
    do {                                                                 \
        const int _tok = static_cast<int>(tok_expr);                     \
        const float2 _kr = s_k_rot[(pos_idx)][_tok];                     \
        const float _v0 = s_v0[_tok];                                    \
        const float _sc = fmaf(qr.x, _kr.x, qr.y * _kr.y);               \
        if (_sc > m) {                                                   \
            const float _rescale = __expf(m - _sc);                      \
            m = _sc;                                                     \
            sum_exp = fmaf(sum_exp, _rescale, 1.0f);                     \
            acc_v0 = fmaf(acc_v0, _rescale, _v0);                        \
        } else {                                                         \
            const float _p = __expf(_sc - m);                            \
            sum_exp += _p;                                               \
            acc_v0 = fmaf(_p, _v0, acc_v0);                              \
        }                                                                \
    } while (0)

#if ADDER_MODE == 1

constexpr int kThreadsMode1 = 64;
constexpr int kWarpsMode1 = kThreadsMode1 / 32;  // 2
constexpr int kWarpOutStride1 = 111;             // odd -> bank-conflict-free across 32 lanes

__global__ __launch_bounds__(kThreadsMode1) void adder_transformer_opt_mode1_kernel(
    const int* __restrict__ prompts,
    float* __restrict__ output,
    const float* __restrict__ weights,
    int batch_size) {
    __shared__ __align__(16) float s_warp_buf[kWarpsMode1][32 * kWarpOutStride1];
    __shared__ float2 s_k_rot[kMaxKeyPos][kVocabSize];       // 3,280 B (20 banks/pos -> 0 conflicts!)
    __shared__ float2 s_q_scaled[kOutputDigits][kVocabSize]; //   880 B
    __shared__ float2 s_embed[kVocabSize];                   //    80 B
    __shared__ float s_v0[kVocabSize];                       //    40 B
    __shared__ float s_mlp_norm[6];                          //    24 B -> 32,720 B <= 32 KiB!

    const int tid = static_cast<int>(threadIdx.x);
    init_adder_tables_smem<kThreadsMode1>(
        weights, s_embed, s_v0, s_warp_buf[0], s_k_rot, s_q_scaled, s_mlp_norm, tid);

    const float gw0 = s_mlp_norm[0];
    const float gw1 = s_mlp_norm[1];
    const float gw0_shift = gw0 - gw1 * kInvEmbedConst;
    const float carry_w = s_mlp_norm[2];
    const float nw0 = s_mlp_norm[3];
    const float nw1 = s_mlp_norm[4];

    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int b_warp = static_cast<int>(blockIdx.x) * kThreadsMode1 + warp_id * 32;
    if (b_warp >= batch_size) {
        return;
    }

    const int valid_lanes = (b_warp + 32 <= batch_size) ? 32 : (batch_size - b_warp);
    int* s_prompt_warp = reinterpret_cast<int*>(s_warp_buf[warp_id]);
    const int* g_prompt_warp = prompts + static_cast<size_t>(b_warp) * kPromptLen;
    const int total_prompt_ints = valid_lanes * kPromptLen;

    // 100% coalesced linear load of [valid_lanes, 31] prompt tokens
    if (valid_lanes == 32 && ((reinterpret_cast<uintptr_t>(g_prompt_warp) & 15u) == 0u)) {
        const int4* g_p4 = reinterpret_cast<const int4*>(g_prompt_warp);
        int4* s_p4 = reinterpret_cast<int4*>(s_prompt_warp);
        // 32 * 31 = 992 ints = 248 exact int4s!
        for (int idx4 = lane; idx4 < 248; idx4 += 32) {
            s_p4[idx4] = __ldg(&g_p4[idx4]);
        }
    } else {
        for (int idx = lane; idx < total_prompt_ints; idx += 32) {
            s_prompt_warp[idx] = __ldg(&g_prompt_warp[idx]);
        }
    }
    __syncwarp(kFullMask);

    // Pack 31 prompt tokens (each in 0..9) into 4 uint32_t registers (0 bytes of smem/lmem!)
    uint32_t pack0 = 0u, pack1 = 0u, pack2 = 0u, pack3 = 0u;
    int last_tok = 0;
    if (lane < valid_lanes) {
        const int* my_p = s_prompt_warp + lane * kPromptLen;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            pack0 |= (static_cast<uint32_t>(my_p[k] & 0xF) << (4 * k));
        }
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            pack1 |= (static_cast<uint32_t>(my_p[8 + k] & 0xF) << (4 * k));
        }
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            pack2 |= (static_cast<uint32_t>(my_p[16 + k] & 0xF) << (4 * k));
        }
        #pragma unroll
        for (int k = 0; k < 7; ++k) {
            pack3 |= (static_cast<uint32_t>(my_p[24 + k] & 0xF) << (4 * k));
        }
        last_tok = static_cast<int>((pack3 >> 24) & 0xFu);  // token at index 30
    }
    __syncwarp(kFullMask);

    float* my_out_smem = s_warp_buf[warp_id] + lane * kWarpOutStride1;
    uint32_t gen0 = 0u;  // generated tokens for positions 31..38 (steps 0..7)
    uint32_t gen1 = 0u;  // generated tokens for positions 39..40 (steps 8..9)

    if (lane < valid_lanes) {
        for (int step = 0; step < kOutputDigits; ++step) {
            const float2 qr = s_q_scaled[step][last_tok];

            // Position 0 initializes online softmax accumulators without branch
            const int tok0 = static_cast<int>(pack0 & 0xFu);
            const float2 kr0 = s_k_rot[0][tok0];
            float m = fmaf(qr.x, kr0.x, qr.y * kr0.y);
            float sum_exp = 1.0f;
            float acc_v0 = s_v0[tok0];

            #pragma unroll
            for (int k = 1; k < 8; ++k) {
                ADDER_ATTN_STEP(k, (pack0 >> (4 * k)) & 0xFu);
            }
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                ADDER_ATTN_STEP(8 + k, (pack1 >> (4 * k)) & 0xFu);
            }
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                ADDER_ATTN_STEP(16 + k, (pack2 >> (4 * k)) & 0xFu);
            }
            #pragma unroll
            for (int k = 0; k < 7; ++k) {
                ADDER_ATTN_STEP(24 + k, (pack3 >> (4 * k)) & 0xFu);
            }
            #pragma unroll
            for (int g = 0; g < 8; ++g) {
                if (g < step) {
                    ADDER_ATTN_STEP(31 + g, (gen0 >> (4 * g)) & 0xFu);
                }
            }
            #pragma unroll
            for (int g = 8; g < 10; ++g) {
                if (g < step) {
                    ADDER_ATTN_STEP(31 + g, (gen1 >> (4 * (g - 8))) & 0xFu);
                }
            }

            const float attn0 = acc_v0 / sum_exp;
            const float2 qe = s_embed[last_tok];
            const float h0 = qe.x;
            float h1 = qe.y + attn0;

            const float inv_rms2 = rsqrtf(0.5f * (h0 * h0 + h1 * h1) + kRmsEps);
            const float hn2_0 = h0 * inv_rms2;
            const float hn2_1 = h1 * inv_rms2;

            const float c_term = hn2_1 * gw1;
            const float g0 = fmaf(hn2_0, gw0, c_term);
            const float g1 = fmaf(hn2_0, gw0_shift, c_term);
            const float diff_silu = silu_fast_exact(g1) - silu_fast_exact(g0);
            h1 = fmaf(carry_w, diff_silu * hn2_0, h1);

            const float inv_rms_final = rsqrtf(0.5f * (h0 * h0 + h1 * h1) + kRmsEps);
            const float out0 = (h0 * inv_rms_final) * nw0;
            const float out1 = (h1 * inv_rms_final) * nw1;

            float* step_smem = my_out_smem + step * kVocabSize;
            float best_val = -1e30f;
            int best_tok = 0;
            #pragma unroll
            for (int d = 0; d < kVocabSize; ++d) {
                const float2 ed = s_embed[d];
                const float lg = fmaf(out0, ed.x, out1 * ed.y);
                step_smem[d] = lg;
                if (lg > best_val) {
                    best_val = lg;
                    best_tok = d;
                }
            }

            if (step < 8) {
                gen0 |= (static_cast<uint32_t>(best_tok) << (4 * step));
            } else if (step < 10) {
                gen1 |= (static_cast<uint32_t>(best_tok) << (4 * (step - 8)));
            }
            last_tok = best_tok;
        }
    }
    __syncwarp(kFullMask);

    // 100% coalesced linear flush of [valid_lanes, 110] floats (880 float4s on full warps!)
    float* g_out_warp = output + static_cast<size_t>(b_warp) * kRowOutFloats;
    const float* s_w = s_warp_buf[warp_id];
    if (valid_lanes == 32 && ((reinterpret_cast<uintptr_t>(g_out_warp) & 15u) == 0u)) {
        float4* g_out4 = reinterpret_cast<float4*>(g_out_warp);
        // 32 * 110 = 3,520 floats = 880 float4s!
        for (int idx4 = lane; idx4 < 880; idx4 += 32) {
            const int flat = idx4 << 2;
            // Fast exact quotient for flat / 110 (0 <= flat <= 3519): (flat * 9533u) >> 20 is exact!
            const int s0 = static_cast<int>((static_cast<uint32_t>(flat) * 9533u) >> 20);
            const int r0 = flat - s0 * kRowOutFloats;
            float4 v;
            v.x = s_w[s0 * kWarpOutStride1 + r0];
            v.y = s_w[s0 * kWarpOutStride1 + r0 + 1];
            // Note: kRowOutFloats = 110 is divisible by 2, so r0 is ALWAYS even (0, 2, ..., 108)!
            // When r0 <= 106, all 4 elements belong to sequence s0; when r0 == 108, .z/.w belong to s0 + 1!
            if (r0 <= 106) {
                v.z = s_w[s0 * kWarpOutStride1 + r0 + 2];
                v.w = s_w[s0 * kWarpOutStride1 + r0 + 3];
            } else {
                v.z = s_w[(s0 + 1) * kWarpOutStride1 + 0];
                v.w = s_w[(s0 + 1) * kWarpOutStride1 + 1];
            }
            st_cs_v4(&g_out4[idx4], v);
        }
    } else {
        const int total_out = valid_lanes * kRowOutFloats;
        for (int flat = lane; flat < total_out; flat += 32) {
            const int s0 = static_cast<int>((static_cast<uint32_t>(flat) * 9533u) >> 20);
            const int r0 = flat - s0 * kRowOutFloats;
            st_cs_f32(&g_out_warp[flat], s_w[s0 * kWarpOutStride1 + r0]);
        }
    }
}

#else  // ADDER_MODE == 0

constexpr int kThreadsMode0 = 128;
constexpr int kWarpsMode0 = kThreadsMode0 / 32;  // 4
constexpr int kChunkStride0 = 31;                // 3 steps = 30 floats, odd stride 31 -> 0 bank conflicts!

__global__ __launch_bounds__(kThreadsMode0) void adder_transformer_opt_mode0_kernel(
    const int* __restrict__ prompts,
    float* __restrict__ output,
    const float* __restrict__ weights,
    int batch_size) {
    __shared__ __align__(16) float s_warp_buf[kWarpsMode0][32 * kChunkStride0];
    __shared__ float2 s_k_rot[kMaxKeyPos][kVocabSize];       // 3,280 B
    __shared__ float2 s_q_scaled[kOutputDigits][kVocabSize]; //   880 B
    __shared__ float2 s_embed[kVocabSize];                   //    80 B
    __shared__ float s_v0[kVocabSize];                       //    40 B
    __shared__ float s_mlp_norm[6];                          //    24 B -> 20,176 B total (3 blocks/SM!)

    const int tid = static_cast<int>(threadIdx.x);
    init_adder_tables_smem<kThreadsMode0>(
        weights, s_embed, s_v0, s_warp_buf[0], s_k_rot, s_q_scaled, s_mlp_norm, tid);

    const float gw0 = s_mlp_norm[0];
    const float gw1 = s_mlp_norm[1];
    const float gw0_shift = gw0 - gw1 * kInvEmbedConst;
    const float carry_w = s_mlp_norm[2];
    const float nw0 = s_mlp_norm[3];
    const float nw1 = s_mlp_norm[4];

    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int b_warp = static_cast<int>(blockIdx.x) * kThreadsMode0 + warp_id * 32;
    if (b_warp >= batch_size) {
        return;
    }

    const int valid_lanes = (b_warp + 32 <= batch_size) ? 32 : (batch_size - b_warp);
    int* s_prompt_warp = reinterpret_cast<int*>(s_warp_buf[warp_id]);
    const int* g_prompt_warp = prompts + static_cast<size_t>(b_warp) * kPromptLen;
    const int total_prompt_ints = valid_lanes * kPromptLen;

    if (valid_lanes == 32 && ((reinterpret_cast<uintptr_t>(g_prompt_warp) & 15u) == 0u)) {
        const int4* g_p4 = reinterpret_cast<const int4*>(g_prompt_warp);
        int4* s_p4 = reinterpret_cast<int4*>(s_prompt_warp);
        for (int idx4 = lane; idx4 < 248; idx4 += 32) {
            s_p4[idx4] = __ldg(&g_p4[idx4]);
        }
    } else {
        for (int idx = lane; idx < total_prompt_ints; idx += 32) {
            s_prompt_warp[idx] = __ldg(&g_prompt_warp[idx]);
        }
    }
    __syncwarp(kFullMask);

    uint32_t pack0 = 0u, pack1 = 0u, pack2 = 0u, pack3 = 0u;
    int last_tok = 0;
    if (lane < valid_lanes) {
        const int* my_p = s_prompt_warp + lane * kPromptLen;
        #pragma unroll
        for (int k = 0; k < 8; ++k) pack0 |= (static_cast<uint32_t>(my_p[k] & 0xF) << (4 * k));
        #pragma unroll
        for (int k = 0; k < 8; ++k) pack1 |= (static_cast<uint32_t>(my_p[8 + k] & 0xF) << (4 * k));
        #pragma unroll
        for (int k = 0; k < 8; ++k) pack2 |= (static_cast<uint32_t>(my_p[16 + k] & 0xF) << (4 * k));
        #pragma unroll
        for (int k = 0; k < 7; ++k) pack3 |= (static_cast<uint32_t>(my_p[24 + k] & 0xF) << (4 * k));
        last_tok = static_cast<int>((pack3 >> 24) & 0xFu);
    }
    __syncwarp(kFullMask);

    uint32_t gen0 = 0u, gen1 = 0u;
    float* s_w = s_warp_buf[warp_id];
    float* my_chunk_smem = s_w + lane * kChunkStride0;

    for (int step = 0; step < kOutputDigits; ++step) {
        const int sub_step = step % 3;
        if (lane < valid_lanes) {
            const float2 qr = s_q_scaled[step][last_tok];
            const int tok0 = static_cast<int>(pack0 & 0xFu);
            const float2 kr0 = s_k_rot[0][tok0];
            float m = fmaf(qr.x, kr0.x, qr.y * kr0.y);
            float sum_exp = 1.0f;
            float acc_v0 = s_v0[tok0];

            #pragma unroll
            for (int k = 1; k < 8; ++k) ADDER_ATTN_STEP(k, (pack0 >> (4 * k)) & 0xFu);
            #pragma unroll
            for (int k = 0; k < 8; ++k) ADDER_ATTN_STEP(8 + k, (pack1 >> (4 * k)) & 0xFu);
            #pragma unroll
            for (int k = 0; k < 8; ++k) ADDER_ATTN_STEP(16 + k, (pack2 >> (4 * k)) & 0xFu);
            #pragma unroll
            for (int k = 0; k < 7; ++k) ADDER_ATTN_STEP(24 + k, (pack3 >> (4 * k)) & 0xFu);
            #pragma unroll
            for (int g = 0; g < 8; ++g) {
                if (g < step) ADDER_ATTN_STEP(31 + g, (gen0 >> (4 * g)) & 0xFu);
            }
            #pragma unroll
            for (int g = 8; g < 10; ++g) {
                if (g < step) ADDER_ATTN_STEP(31 + g, (gen1 >> (4 * (g - 8))) & 0xFu);
            }

            const float attn0 = acc_v0 / sum_exp;
            const float2 qe = s_embed[last_tok];
            const float h0 = qe.x;
            float h1 = qe.y + attn0;

            const float inv_rms2 = rsqrtf(0.5f * (h0 * h0 + h1 * h1) + kRmsEps);
            const float hn2_0 = h0 * inv_rms2;
            const float hn2_1 = h1 * inv_rms2;

            const float c_term = hn2_1 * gw1;
            const float g0 = fmaf(hn2_0, gw0, c_term);
            const float g1 = fmaf(hn2_0, gw0_shift, c_term);
            const float diff_silu = silu_fast_exact(g1) - silu_fast_exact(g0);
            h1 = fmaf(carry_w, diff_silu * hn2_0, h1);

            const float inv_rms_final = rsqrtf(0.5f * (h0 * h0 + h1 * h1) + kRmsEps);
            const float out0 = (h0 * inv_rms_final) * nw0;
            const float out1 = (h1 * inv_rms_final) * nw1;

            float* dst = my_chunk_smem + sub_step * kVocabSize;
            float best_val = -1e30f;
            int best_tok = 0;
            #pragma unroll
            for (int d = 0; d < kVocabSize; ++d) {
                const float2 ed = s_embed[d];
                const float lg = fmaf(out0, ed.x, out1 * ed.y);
                dst[d] = lg;
                if (lg > best_val) {
                    best_val = lg;
                    best_tok = d;
                }
            }
            if (step < 8) {
                gen0 |= (static_cast<uint32_t>(best_tok) << (4 * step));
            } else if (step < 10) {
                gen1 |= (static_cast<uint32_t>(best_tok) << (4 * (step - 8)));
            }
            last_tok = best_tok;
        }

        if (sub_step == 2 || step == kOutputDigits - 1) {
            __syncwarp(kFullMask);
            const int chunk_start_step = step - sub_step;
            const int chunk_floats = (sub_step + 1) * kVocabSize;  // 30 or 20
            float* g_base = output + static_cast<size_t>(b_warp) * kRowOutFloats + chunk_start_step * kVocabSize;
            for (int s = 0; s < valid_lanes; ++s) {
                if (lane < chunk_floats) {
                    g_base[static_cast<size_t>(s) * kRowOutFloats + lane] =
                        s_w[s * kChunkStride0 + lane];
                }
            }
            __syncwarp(kFullMask);
        }
    }
}

#endif

#undef ADDER_ATTN_STEP

}  // namespace

extern "C" void solve(const int* prompts, float* output, const float* weights, int batch_size) {
    if (batch_size <= 0) {
        return;
    }
#if ADDER_MODE == 1
    const int blocks = (batch_size + kThreadsMode1 - 1) / kThreadsMode1;
    adder_transformer_opt_mode1_kernel<<<blocks, kThreadsMode1>>>(prompts, output, weights, batch_size);
#else
    const int blocks = (batch_size + kThreadsMode0 - 1) / kThreadsMode0;
    adder_transformer_opt_mode0_kernel<<<blocks, kThreadsMode0>>>(prompts, output, weights, batch_size);
#endif
}
