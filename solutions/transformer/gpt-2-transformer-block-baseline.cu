// GPT-2 Transformer Block — Unfused Step-by-Step CUDA Baseline
//
// Implements a GPT-2 124M pre-norm Transformer block (d_model=768, n_heads=12,
// d_head=64, ffn_dim=3072, non-causal scaled dot-product attention, tanh-GELU)
// using clean, unfused tiled GEMM, LayerNorm, transpose, Softmax, and residual
// kernels with explicit intermediate global-memory buffers.

#include <cuda_runtime.h>
#include <math.h>
#include <stddef.h>

namespace {

constexpr int kD = 768;
constexpr int kH = 12;
constexpr int kDH = 64;
constexpr int kFFN = 3072;
constexpr float kEps = 1e-5f;
constexpr float kAttnScale = 0.125f;  // 1 / sqrt(64)

// Packed weight offsets (all 2D weight matrices are row-major (in_dim, out_dim))
constexpr size_t kOffLn1W  = 0;
constexpr size_t kOffLn1B  = kOffLn1W + kD;                  // 768
constexpr size_t kOffWQkv  = kOffLn1B + kD;                  // 1,536
constexpr size_t kOffBQkv  = kOffWQkv + kD * (3 * kD);       // 1,771,008
constexpr size_t kOffWAttn = kOffBQkv + 3 * kD;              // 1,773,312
constexpr size_t kOffBAttn = kOffWAttn + kD * kD;            // 2,363,136
constexpr size_t kOffLn2W  = kOffBAttn + kD;                 // 2,363,904
constexpr size_t kOffLn2B  = kOffLn2W + kD;                  // 2,364,672
constexpr size_t kOffWFc   = kOffLn2B + kD;                  // 2,365,440
constexpr size_t kOffBFc   = kOffWFc + kD * kFFN;            // 4,724,736
constexpr size_t kOffWProj = kOffBFc + kFFN;                 // 4,727,808
constexpr size_t kOffBProj = kOffWProj + kFFN * kD;          // 7,087,104

__global__ __launch_bounds__(256) void layernorm_affine_kernel(
    const float* __restrict__ inp,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    float* __restrict__ out) {
    __shared__ float s_buf[256];

    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const float* row_in = inp + static_cast<size_t>(row) * kD;
    float* row_out = out + static_cast<size_t>(row) * kD;

    float sum = 0.0f;
    for (int d = tid; d < kD; d += 256) {
        sum += row_in[d];
    }
    s_buf[tid] = sum;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) s_buf[tid] += s_buf[tid + s];
        __syncthreads();
    }
    const float mean = s_buf[0] * (1.0f / static_cast<float>(kD));
    __syncthreads();

    float sq = 0.0f;
    for (int d = tid; d < kD; d += 256) {
        const float diff = row_in[d] - mean;
        sq += diff * diff;
    }
    s_buf[tid] = sq;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) s_buf[tid] += s_buf[tid + s];
        __syncthreads();
    }
    const float rstd = rsqrtf(s_buf[0] * (1.0f / static_cast<float>(kD)) + kEps);

    for (int d = tid; d < kD; d += 256) {
        row_out[d] = (row_in[d] - mean) * rstd * gamma[d] + beta[d];
    }
}

// Tiled 16x16 NN-GEMM: C[M, N] = A[M, K] @ B[K, N] + bias[N]
__global__ __launch_bounds__(256) void gemm_nn_tiled_kernel(
    const float* __restrict__ A,
    const float* __restrict__ B,
    const float* __restrict__ bias,
    float* __restrict__ C,
    int M,
    int N,
    int K) {
    __shared__ float sA[16][16];
    __shared__ float sB[16][16 + 1];

    const int tx = threadIdx.x & 15;
    const int ty = threadIdx.x >> 4;
    const int row = blockIdx.y * 16 + ty;
    const int col = blockIdx.x * 16 + tx;

    float acc = 0.0f;
    for (int k0 = 0; k0 < K; k0 += 16) {
        sA[ty][tx] = (row < M && (k0 + tx) < K) ? A[static_cast<size_t>(row) * K + k0 + tx] : 0.0f;
        sB[ty][tx] = ((k0 + ty) < K && col < N) ? B[static_cast<size_t>(k0 + ty) * N + col] : 0.0f;
        __syncthreads();

        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            acc = fmaf(sA[ty][k], sB[k][tx], acc);
        }
        __syncthreads();
    }

    if (row < M && col < N) {
        C[static_cast<size_t>(row) * N + col] = acc + bias[col];
    }
}

__global__ __launch_bounds__(256) void split_transpose_qkv_kernel(
    const float* __restrict__ qkv,
    float* __restrict__ q,
    float* __restrict__ k,
    float* __restrict__ v,
    int seq_len) {
    const int total = seq_len * kD;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total) {
        const int s = idx / kD;
        const int d = idx % kD;
        const int h = d / kDH;
        const int dh = d % kDH;

        const size_t dst = (static_cast<size_t>(h) * seq_len + s) * kDH + dh;
        const size_t src = static_cast<size_t>(s) * (3 * kD);
        q[dst] = qkv[src + d];
        k[dst] = qkv[src + kD + d];
        v[dst] = qkv[src + 2 * kD + d];
    }
}

__global__ __launch_bounds__(256) void attn_scores_kernel(
    const float* __restrict__ q,
    const float* __restrict__ k,
    float* __restrict__ scores,
    int seq_len) {
    __shared__ float sQ[16][16];
    __shared__ float sK[16][16 + 1];

    const int h = blockIdx.z;
    const int tx = threadIdx.x & 15;
    const int ty = threadIdx.x >> 4;
    const int row = blockIdx.y * 16 + ty;
    const int col = blockIdx.x * 16 + tx;

    const float* q_h = q + static_cast<size_t>(h) * seq_len * kDH;
    const float* k_h = k + static_cast<size_t>(h) * seq_len * kDH;

    float acc = 0.0f;
    for (int d0 = 0; d0 < kDH; d0 += 16) {
        sQ[ty][tx] = (row < seq_len) ? q_h[static_cast<size_t>(row) * kDH + d0 + tx] : 0.0f;
        const int k_row = blockIdx.x * 16 + ty;
        sK[ty][tx] = (k_row < seq_len) ? k_h[static_cast<size_t>(k_row) * kDH + d0 + tx] : 0.0f;
        __syncthreads();

        #pragma unroll
        for (int d = 0; d < 16; ++d) {
            acc = fmaf(sQ[ty][d], sK[tx][d], acc);
        }
        __syncthreads();
    }

    if (row < seq_len && col < seq_len) {
        scores[(static_cast<size_t>(h) * seq_len + row) * seq_len + col] = acc * kAttnScale;
    }
}

__global__ __launch_bounds__(256) void softmax_inplace_kernel(
    float* __restrict__ scores,
    int seq_len) {
    __shared__ float s_red[256];

    const int row_idx = blockIdx.x;
    const int tid = threadIdx.x;
    float* row = scores + static_cast<size_t>(row_idx) * seq_len;

    float vmax = -1e30f;
    for (int j = tid; j < seq_len; j += 256) {
        vmax = fmaxf(vmax, row[j]);
    }
    s_red[tid] = vmax;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) s_red[tid] = fmaxf(s_red[tid], s_red[tid + s]);
        __syncthreads();
    }
    const float row_max = s_red[0];
    __syncthreads();

    float vsum = 0.0f;
    for (int j = tid; j < seq_len; j += 256) {
        const float e = expf(row[j] - row_max);
        row[j] = e;
        vsum += e;
    }
    s_red[tid] = vsum;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) s_red[tid] += s_red[tid + s];
        __syncthreads();
    }
    const float inv_sum = 1.0f / s_red[0];
    for (int j = tid; j < seq_len; j += 256) {
        row[j] *= inv_sum;
    }
}

__global__ __launch_bounds__(256) void attn_pv_concat_kernel(
    const float* __restrict__ probs,
    const float* __restrict__ v,
    float* __restrict__ attn_out,
    int seq_len) {
    __shared__ float sP[16][16];
    __shared__ float sV[16][16];

    const int h = blockIdx.z;
    const int tx = threadIdx.x & 15;
    const int ty = threadIdx.x >> 4;
    const int row = blockIdx.y * 16 + ty;
    const int dh = blockIdx.x * 16 + tx;

    const float* p_h = probs + static_cast<size_t>(h) * seq_len * seq_len;
    const float* v_h = v + static_cast<size_t>(h) * seq_len * kDH;

    float acc = 0.0f;
    for (int j0 = 0; j0 < seq_len; j0 += 16) {
        sP[ty][tx] = (row < seq_len && (j0 + tx) < seq_len)
                         ? p_h[static_cast<size_t>(row) * seq_len + j0 + tx]
                         : 0.0f;
        sV[ty][tx] = ((j0 + ty) < seq_len && dh < kDH)
                         ? v_h[static_cast<size_t>(j0 + ty) * kDH + dh]
                         : 0.0f;
        __syncthreads();

        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            acc = fmaf(sP[ty][j], sV[j][tx], acc);
        }
        __syncthreads();
    }

    if (row < seq_len && dh < kDH) {
        attn_out[static_cast<size_t>(row) * kD + h * kDH + dh] = acc;
    }
}

__global__ __launch_bounds__(256) void gelu_tanh_kernel(
    float* __restrict__ z,
    int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        const float v = z[idx];
        const float inner = 0.7978845608028654f * (v + 0.044715f * v * v * v);
        z[idx] = 0.5f * v * (1.0f + tanhf(inner));
    }
}

__global__ __launch_bounds__(256) void residual_add_kernel(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ out,
    int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        out[idx] = a[idx] + b[idx];
    }
}

}  // namespace

extern "C" void solve(
    const float* x,
    float* output,
    const float* weights,
    int seq_len) {
    if (!x || !output || !weights || seq_len <= 0) return;

    const size_t sz_act    = static_cast<size_t>(seq_len) * kD;
    const size_t sz_qkv    = static_cast<size_t>(seq_len) * 3 * kD;
    const size_t sz_scores = static_cast<size_t>(kH) * seq_len * seq_len;
    const size_t sz_ffn    = static_cast<size_t>(seq_len) * kFFN;

    const size_t total_floats = 3 * sz_act + 2 * sz_qkv + sz_scores + sz_ffn;
    float* ws = nullptr;
    cudaMalloc(&ws, total_floats * sizeof(float));

    size_t off = 0;
    float* d_norm   = ws + off; off += sz_act;
    float* d_proj   = ws + off; off += sz_act;
    float* d_hidden = ws + off; off += sz_act;
    float* d_qkv    = ws + off; off += sz_qkv;
    float* d_q      = ws + off; off += sz_act;
    float* d_k      = ws + off; off += sz_act;
    float* d_v      = ws + off; off += sz_act;
    float* d_scores = ws + off; off += sz_scores;
    float* d_fc     = ws + off; off += sz_ffn;

    // 1. LayerNorm 1
    layernorm_affine_kernel<<<seq_len, 256>>>(
        x, weights + kOffLn1W, weights + kOffLn1B, d_norm);

    // 2. QKV projection + split/transpose to (H, seq_len, DH)
    gemm_nn_tiled_kernel<<<dim3((3 * kD + 15) / 16, (seq_len + 15) / 16), 256>>>(
        d_norm, weights + kOffWQkv, weights + kOffBQkv, d_qkv, seq_len, 3 * kD, kD);
    split_transpose_qkv_kernel<<<(static_cast<int>(sz_act) + 255) / 256, 256>>>(
        d_qkv, d_q, d_k, d_v, seq_len);

    // 3. Multi-head attention (non-causal)
    attn_scores_kernel<<<dim3((seq_len + 15) / 16, (seq_len + 15) / 16, kH), 256>>>(
        d_q, d_k, d_scores, seq_len);
    softmax_inplace_kernel<<<kH * seq_len, 256>>>(d_scores, seq_len);
    attn_pv_concat_kernel<<<dim3(kDH / 16, (seq_len + 15) / 16, kH), 256>>>(
        d_scores, d_v, d_norm, seq_len);

    // 4. Attention output projection + residual 1
    gemm_nn_tiled_kernel<<<dim3(kD / 16, (seq_len + 15) / 16), 256>>>(
        d_norm, weights + kOffWAttn, weights + kOffBAttn, d_proj, seq_len, kD, kD);
    residual_add_kernel<<<(static_cast<int>(sz_act) + 255) / 256, 256>>>(
        x, d_proj, d_hidden, static_cast<int>(sz_act));

    // 5. LayerNorm 2
    layernorm_affine_kernel<<<seq_len, 256>>>(
        d_hidden, weights + kOffLn2W, weights + kOffLn2B, d_norm);

    // 6. FFN FC1 + tanh-GELU
    gemm_nn_tiled_kernel<<<dim3(kFFN / 16, (seq_len + 15) / 16), 256>>>(
        d_norm, weights + kOffWFc, weights + kOffBFc, d_fc, seq_len, kFFN, kD);
    gelu_tanh_kernel<<<(static_cast<int>(sz_ffn) + 255) / 256, 256>>>(
        d_fc, static_cast<int>(sz_ffn));

    // 7. FFN W_proj + residual 2
    gemm_nn_tiled_kernel<<<dim3(kD / 16, (seq_len + 15) / 16), 256>>>(
        d_fc, weights + kOffWProj, weights + kOffBProj, d_proj, seq_len, kD, kFFN);
    residual_add_kernel<<<(static_cast<int>(sz_act) + 255) / 256, 256>>>(
        d_hidden, d_proj, output, static_cast<int>(sz_act));

    cudaFree(ws);
}
