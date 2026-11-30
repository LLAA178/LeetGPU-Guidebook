// Diffusion Transformer Block — Unfused Step-by-Step CUDA Baseline
//
// Implements a complete Diffusion Transformer (DiT) block with adaptive layer
// normalization (adaLN-Zero) conditioning using straightforward, unfused CUDA
// kernels and explicit intermediate global-memory tensors:
//   1. silu(c) -> W_ada GEMM -> mod [B, 6, 512]
//   2. LayerNorm(x) + (1 + scale_msa) / shift_msa modulation -> h1 [B*S, 512]
//   3. h1 @ W_qkv^T + b_qkv -> transpose to Q, K, V [B*H, S, 64]
//   4. Materialized scores = (Q @ K^T) / sqrt(64) -> row-wise Softmax -> P @ V
//      -> transpose back to attn [B*S, 512]
//   5. attn @ W_o^T + b_o -> gated residual x1 = x + gate_msa * proj_o
//   6. LayerNorm(x1) + (1 + scale_mlp) / shift_mlp modulation -> h2 [B*S, 512]
//   7. h2 @ W_fc1^T + b_fc1 -> GELU(tanh) -> fc1 @ W_fc2^T + b_fc2
//   8. Gated residual output = x1 + gate_mlp * mlp

#include <cuda_runtime.h>
#include <math.h>
#include <stddef.h>

namespace {

constexpr int kD = 512;
constexpr int kH = 8;
constexpr int kDH = 64;
constexpr int kMLP = 2048;
constexpr float kEps = 1e-6f;
constexpr float kAttnScale = 0.125f;  // 1 / sqrt(64)

// Packed weight offsets (all 2D weight matrices are row-major (out_dim, in_dim))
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

__global__ __launch_bounds__(256) void silu_kernel(
    const float* __restrict__ c,
    float* __restrict__ c_silu,
    int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float v = c[idx];
        c_silu[idx] = v / (1.0f + expf(-v));
    }
}

// Tiled 16x16 GEMM: C[M, N] = A[M, K] @ B[N, K]^T + bias[N]
__global__ __launch_bounds__(256) void gemm_nt_tiled_kernel(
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
        // Load B[blockIdx.x * 16 + ty, k0 + tx] into sB[ty][tx]
        const int b_row = blockIdx.x * 16 + ty;
        sB[ty][tx] = (b_row < N && (k0 + tx) < K) ? B[static_cast<size_t>(b_row) * K + k0 + tx] : 0.0f;
        __syncthreads();

        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            acc = fmaf(sA[ty][k], sB[tx][k], acc);
        }
        __syncthreads();
    }

    if (row < M && col < N) {
        C[static_cast<size_t>(row) * N + col] = acc + (bias ? bias[col] : 0.0f);
    }
}

__global__ __launch_bounds__(256) void layernorm_modulate_kernel(
    const float* __restrict__ inp,
    const float* __restrict__ mod,
    float* __restrict__ out,
    int seq_len,
    int shift_slice,
    int scale_slice) {
    __shared__ float s_buf[256];

    const int m = blockIdx.x;
    const int b = m / seq_len;
    const int tid = threadIdx.x;
    const float* row_in = inp + static_cast<size_t>(m) * kD;
    float* row_out = out + static_cast<size_t>(m) * kD;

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
        float diff = row_in[d] - mean;
        sq += diff * diff;
    }
    s_buf[tid] = sq;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) s_buf[tid] += s_buf[tid + s];
        __syncthreads();
    }
    const float rstd = rsqrtf(s_buf[0] * (1.0f / static_cast<float>(kD)) + kEps);

    const float* shift = mod + static_cast<size_t>(b) * (6 * kD) + shift_slice * kD;
    const float* scale = mod + static_cast<size_t>(b) * (6 * kD) + scale_slice * kD;
    for (int d = tid; d < kD; d += 256) {
        float norm = (row_in[d] - mean) * rstd;
        row_out[d] = norm * (1.0f + scale[d]) + shift[d];
    }
}

__global__ __launch_bounds__(256) void split_transpose_qkv_kernel(
    const float* __restrict__ qkv,
    float* __restrict__ q,
    float* __restrict__ k,
    float* __restrict__ v,
    int batch_size,
    int seq_len) {
    const int total = batch_size * seq_len * kD;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total) {
        const int d = idx % kD;
        const int m = idx / kD;
        const int s = m % seq_len;
        const int b = m / seq_len;
        const int h = d / kDH;
        const int dh = d % kDH;

        const size_t dst = (static_cast<size_t>(b * kH + h) * seq_len + s) * kDH + dh;
        const size_t src_base = static_cast<size_t>(m) * (3 * kD);
        q[dst] = qkv[src_base + d];
        k[dst] = qkv[src_base + kD + d];
        v[dst] = qkv[src_base + 2 * kD + d];
    }
}

__global__ __launch_bounds__(256) void attn_scores_kernel(
    const float* __restrict__ q,
    const float* __restrict__ k,
    float* __restrict__ scores,
    int seq_len) {
    __shared__ float sQ[16][16];
    __shared__ float sK[16][16 + 1];

    const int bh = blockIdx.z;
    const int tx = threadIdx.x & 15;
    const int ty = threadIdx.x >> 4;
    const int row = blockIdx.y * 16 + ty;
    const int col = blockIdx.x * 16 + tx;

    const float* q_bh = q + static_cast<size_t>(bh) * seq_len * kDH;
    const float* k_bh = k + static_cast<size_t>(bh) * seq_len * kDH;

    float acc = 0.0f;
    for (int d0 = 0; d0 < kDH; d0 += 16) {
        sQ[ty][tx] = (row < seq_len) ? q_bh[static_cast<size_t>(row) * kDH + d0 + tx] : 0.0f;
        const int k_row = blockIdx.x * 16 + ty;
        sK[ty][tx] = (k_row < seq_len) ? k_bh[static_cast<size_t>(k_row) * kDH + d0 + tx] : 0.0f;
        __syncthreads();

        #pragma unroll
        for (int d = 0; d < 16; ++d) {
            acc = fmaf(sQ[ty][d], sK[tx][d], acc);
        }
        __syncthreads();
    }

    if (row < seq_len && col < seq_len) {
        scores[(static_cast<size_t>(bh) * seq_len + row) * seq_len + col] = acc * kAttnScale;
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
        float e = expf(row[j] - row_max);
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

__global__ __launch_bounds__(256) void attn_pv_transpose_kernel(
    const float* __restrict__ probs,
    const float* __restrict__ v,
    float* __restrict__ attn_out,
    int seq_len) {
    __shared__ float sP[16][16];
    __shared__ float sV[16][16];

    const int bh = blockIdx.z;
    const int b = bh / kH;
    const int h = bh % kH;
    const int tx = threadIdx.x & 15;
    const int ty = threadIdx.x >> 4;
    const int row = blockIdx.y * 16 + ty;
    const int dh = blockIdx.x * 16 + tx;

    const float* p_bh = probs + static_cast<size_t>(bh) * seq_len * seq_len;
    const float* v_bh = v + static_cast<size_t>(bh) * seq_len * kDH;

    float acc = 0.0f;
    for (int j0 = 0; j0 < seq_len; j0 += 16) {
        sP[ty][tx] = (row < seq_len && (j0 + tx) < seq_len)
                         ? p_bh[static_cast<size_t>(row) * seq_len + j0 + tx]
                         : 0.0f;
        sV[ty][tx] = ((j0 + ty) < seq_len && dh < kDH)
                         ? v_bh[static_cast<size_t>(j0 + ty) * kDH + dh]
                         : 0.0f;
        __syncthreads();

        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            acc = fmaf(sP[ty][j], sV[j][tx], acc);
        }
        __syncthreads();
    }

    if (row < seq_len && dh < kDH) {
        const size_t dst = static_cast<size_t>(b * seq_len + row) * kD + h * kDH + dh;
        attn_out[dst] = acc;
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

__global__ __launch_bounds__(256) void gated_residual_kernel(
    const float* __restrict__ res,
    const float* __restrict__ proj,
    const float* __restrict__ mod,
    float* __restrict__ out,
    int total_elems,
    int seq_len,
    int gate_slice) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total_elems) {
        const int d = idx % kD;
        const int m = idx / kD;
        const int b = m / seq_len;
        const float g = mod[static_cast<size_t>(b) * (6 * kD) + gate_slice * kD + d];
        out[idx] = res[idx] + g * proj[idx];
    }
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

    const int M = batch_size * seq_len;
    const size_t sz_csilu = static_cast<size_t>(batch_size) * kD;
    const size_t sz_mod   = static_cast<size_t>(batch_size) * 6 * kD;
    const size_t sz_act   = static_cast<size_t>(M) * kD;
    const size_t sz_qkv   = static_cast<size_t>(M) * 3 * kD;
    const size_t sz_scores = static_cast<size_t>(batch_size * kH) * seq_len * seq_len;
    const size_t sz_mlp   = static_cast<size_t>(M) * kMLP;

    const size_t total_floats =
        sz_csilu + sz_mod + 3 * sz_act + 2 * sz_qkv + sz_scores + sz_mlp;

    float* ws = nullptr;
    cudaMalloc(&ws, total_floats * sizeof(float));

    size_t off = 0;
    float* d_csilu  = ws + off; off += sz_csilu;
    float* d_mod    = ws + off; off += sz_mod;
    float* d_h      = ws + off; off += sz_act;
    float* d_proj   = ws + off; off += sz_act;
    float* d_x1     = ws + off; off += sz_act;
    float* d_qkv    = ws + off; off += sz_qkv;
    float* d_q      = ws + off; off += sz_act;
    float* d_k      = ws + off; off += sz_act;
    float* d_v      = ws + off; off += sz_act;
    float* d_scores = ws + off; off += sz_scores;
    float* d_fc1    = ws + off; off += sz_mlp;

    const float* W_ada = weights + kOffWAda;
    const float* b_ada = weights + kOffBAda;
    const float* W_qkv = weights + kOffWQkv;
    const float* b_qkv = weights + kOffBQkv;
    const float* W_o   = weights + kOffWO;
    const float* b_o   = weights + kOffBO;
    const float* W_fc1 = weights + kOffWFc1;
    const float* b_fc1 = weights + kOffBFc1;
    const float* W_fc2 = weights + kOffWFc2;
    const float* b_fc2 = weights + kOffBFc2;

    // 1. adaLN modulation: mod = silu(c) @ W_ada^T + b_ada
    silu_kernel<<<(static_cast<int>(sz_csilu) + 255) / 256, 256>>>(
        c, d_csilu, static_cast<int>(sz_csilu));
    gemm_nt_tiled_kernel<<<dim3((6 * kD + 15) / 16, (batch_size + 15) / 16), 256>>>(
        d_csilu, W_ada, b_ada, d_mod, batch_size, 6 * kD, kD);

    // 2. LayerNorm(x) + MSA modulation
    layernorm_modulate_kernel<<<M, 256>>>(x, d_mod, d_h, seq_len, 0, 1);

    // 3. QKV projection + head-major transpose
    gemm_nt_tiled_kernel<<<dim3((3 * kD + 15) / 16, (M + 15) / 16), 256>>>(
        d_h, W_qkv, b_qkv, d_qkv, M, 3 * kD, kD);
    split_transpose_qkv_kernel<<<(static_cast<int>(sz_act) + 255) / 256, 256>>>(
        d_qkv, d_q, d_k, d_v, batch_size, seq_len);

    // 4. Bidirectional Multi-Head Self-Attention
    attn_scores_kernel<<<dim3((seq_len + 15) / 16, (seq_len + 15) / 16, batch_size * kH), 256>>>(
        d_q, d_k, d_scores, seq_len);
    softmax_inplace_kernel<<<batch_size * kH * seq_len, 256>>>(d_scores, seq_len);
    attn_pv_transpose_kernel<<<dim3(kDH / 16, (seq_len + 15) / 16, batch_size * kH), 256>>>(
        d_scores, d_v, d_h, seq_len);

    // 5. Output projection + gated residual x1 = x + gate_msa * proj_o
    gemm_nt_tiled_kernel<<<dim3(kD / 16, (M + 15) / 16), 256>>>(
        d_h, W_o, b_o, d_proj, M, kD, kD);
    gated_residual_kernel<<<(static_cast<int>(sz_act) + 255) / 256, 256>>>(
        x, d_proj, d_mod, d_x1, static_cast<int>(sz_act), seq_len, 2);

    // 6. LayerNorm(x1) + MLP modulation
    layernorm_modulate_kernel<<<M, 256>>>(d_x1, d_mod, d_h, seq_len, 3, 4);

    // 7. MLP FC1 + GELU(approximate="tanh")
    gemm_nt_tiled_kernel<<<dim3(kMLP / 16, (M + 15) / 16), 256>>>(
        d_h, W_fc1, b_fc1, d_fc1, M, kMLP, kD);
    gelu_tanh_kernel<<<(static_cast<int>(sz_mlp) + 255) / 256, 256>>>(
        d_fc1, static_cast<int>(sz_mlp));

    // 8. MLP FC2 + gated residual output = x1 + gate_mlp * proj_fc2
    gemm_nt_tiled_kernel<<<dim3(kD / 16, (M + 15) / 16), 256>>>(
        d_fc1, W_fc2, b_fc2, d_proj, M, kD, kMLP);
    gated_residual_kernel<<<(static_cast<int>(sz_act) + 255) / 256, 256>>>(
        d_x1, d_proj, d_mod, output, static_cast<int>(sz_act), seq_len, 5);

    cudaFree(ws);
}
