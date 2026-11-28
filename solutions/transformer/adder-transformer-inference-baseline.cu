#include <cuda_runtime.h>
#include <cmath>

namespace {

constexpr int kVocabSize = 10;
constexpr int kPromptLen = 31;
constexpr int kOutputDigits = 11;
constexpr int kMaxLen = kPromptLen + kOutputDigits;  // 42
constexpr float kRmsEps = 1e-6f;
constexpr float kEmbedConst = 1000.0f;
constexpr float kOmega = 0.33069396353576769f;       // 2 * pi / 19
constexpr float kAttnScale = 52.91764988494996f;     // (1/sqrt(2)) * S^2

__device__ __forceinline__ void unit_rms_norm2(float x0, float x1, float& y0, float& y1) {
    const float inv_rms = rsqrtf(0.5f * (x0 * x0 + x1 * x1) + kRmsEps);
    y0 = x0 * inv_rms;
    y1 = x1 * inv_rms;
}

__device__ __forceinline__ float silu_exact(float x) {
    if (x < -88.0f) {
        return 0.0f;
    }
    if (x > 88.0f) {
        return x;
    }
    return x / (1.0f + expf(-x));
}

__global__ __launch_bounds__(256) void adder_transformer_baseline_kernel(
    const int* __restrict__ prompts,
    float* __restrict__ output,
    const float* __restrict__ weights,
    int batch_size) {
    const int b = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (b >= batch_size) {
        return;
    }

    int seq[kMaxLen];
    const int* prompt_row = prompts + static_cast<size_t>(b) * kPromptLen;
    for (int i = 0; i < kPromptLen; ++i) {
        seq[i] = prompt_row[i];
    }

    const float ew0 = weights[0];
    const float ew1 = weights[1];
    const float qw0 = weights[2];
    const float qw1 = weights[3];
    const float vw = weights[4];
    const float gw0 = weights[5];
    const float gw1 = weights[6];
    const float carry_w = weights[7];
    const float nw0 = weights[8];
    const float nw1 = weights[9];

    for (int step = 0; step < kOutputDigits; ++step) {
        const int cur_len = kPromptLen + step;
        const int q_pos = cur_len - 1;
        const int last_tok = seq[q_pos];

        // Query at last valid position
        const float qe0 = ew0 - ew1 * static_cast<float>(last_tok * last_tok);
        const float qe1 = -static_cast<float>(last_tok);
        float qhn0, qhn1;
        unit_rms_norm2(qe0, qe1, qhn0, qhn1);

        float q0, q1;
        unit_rms_norm2(qhn0 * qw0, qhn0 * qw1, q0, q1);
        const float q_ang = static_cast<float>(q_pos) * kOmega;
        const float q_cos = cosf(q_ang);
        const float q_sin = sinf(q_ang);
        const float qr0 = q0 * q_cos - q1 * q_sin;
        const float qr1 = q0 * q_sin + q1 * q_cos;

        // Uncached causal attention over 0..cur_len-1 (2-pass softmax)
        float scores[kMaxLen];
        float vals[kMaxLen];
        float max_score = -1e30f;
        for (int t = 0; t < cur_len; ++t) {
            const int d = seq[t];
            const float e0 = ew0 - ew1 * static_cast<float>(d * d);
            const float e1 = -static_cast<float>(d);
            float hn0, hn1;
            unit_rms_norm2(e0, e1, hn0, hn1);

            float k0, k1;
            unit_rms_norm2(hn0, 0.0f, k0, k1);
            const float ang = static_cast<float>(t) * kOmega;
            const float ca = cosf(ang);
            const float sa = sinf(ang);
            const float kr0 = k0 * ca;
            const float kr1 = k0 * sa;

            const float sc = (qr0 * kr0 + qr1 * kr1) * kAttnScale;
            scores[t] = sc;
            vals[t] = hn1 * vw;
            if (sc > max_score) {
                max_score = sc;
            }
        }

        float sum_exp = 0.0f;
        float attn0 = 0.0f;
        for (int t = 0; t < cur_len; ++t) {
            const float p = expf(scores[t] - max_score);
            scores[t] = p;
            sum_exp += p;
        }
        for (int t = 0; t < cur_len; ++t) {
            attn0 += (scores[t] / sum_exp) * vals[t];
        }

        // O projection + residual
        const float h0 = qe0;
        float h1 = qe1 + attn0;

        // Pre-MLP unit RMSNorm + SwiGLU carry MLP
        float hn2_0, hn2_1;
        unit_rms_norm2(h0, h1, hn2_0, hn2_1);
        const float g0 = hn2_0 * gw0 + hn2_1 * gw1;
        const float g1 = hn2_0 * (gw0 - gw1 / kEmbedConst) + hn2_1 * gw1;
        const float mix0 = silu_exact(g0) * hn2_0;
        const float mix1 = silu_exact(g1) * hn2_0;
        h1 += carry_w * (mix1 - mix0);

        // Final RMSNorm + tied embedding output logits
        const float rms = sqrtf(0.5f * (h0 * h0 + h1 * h1) + kRmsEps);
        const float out0 = (h0 / rms) * nw0;
        const float out1 = (h1 / rms) * nw1;

        float* out_row = output + (static_cast<size_t>(b) * kOutputDigits + step) * kVocabSize;
        float best_val = -1e30f;
        int best_tok = 0;
        for (int d = 0; d < kVocabSize; ++d) {
            const float ed0 = ew0 - ew1 * static_cast<float>(d * d);
            const float ed1 = -static_cast<float>(d);
            const float lg = out0 * ed0 + out1 * ed1;
            out_row[d] = lg;
            if (lg > best_val) {
                best_val = lg;
                best_tok = d;
            }
        }
        seq[cur_len] = best_tok;
    }
}

}  // namespace

extern "C" void solve(const int* prompts, float* output, const float* weights, int batch_size) {
    if (batch_size <= 0) {
        return;
    }
    const int blocks = (batch_size + 255) / 256;
    adder_transformer_baseline_kernel<<<blocks, 256>>>(prompts, output, weights, batch_size);
}
