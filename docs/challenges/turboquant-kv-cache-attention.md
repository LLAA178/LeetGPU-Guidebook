### [turboquant-kv-cache-attention](https://leetgpu.com/challenges/turboquant-kv-cache-attention)

**官方 T4 实测**（2026-11-30）：优化版通过全部测试，耗时 **0.40 ms**，提交时位于第 **83.3** 百分位。
*环境: CUDA*

一句话：把用 TurboQuant 压缩存储的键向量（码本索引 `K_idx` 加 1-bit 残差符号 `qjl_signs` 和模长 `gamma`）反量化后，与全精度查询矩阵 `Q` 计算原始点积注意力分数 `scores[B, S]`。

题目要求对每个键向量 $s \in [0, S)$ 做两步反量化再和查询 $Q_b$ 做点积：
1. 均方误差（MSE）部分：先查码本得到 $\hat{Y}_s = \text{codebook}[K_{\text{idx}}[s]]$，再乘以正交旋转矩阵 $\Pi$ 得到 $\tilde{K}_{\text{mse}, s} = \hat{Y}_s \Pi$。
2. 残差修正（QJL）部分：用随机高斯投影矩阵 $S_{\text{mat}}$ 和残差模长 $\gamma_s$ 重建 $\tilde{K}_{\text{res}, s} = \frac{\sqrt{\pi/2}}{D} \gamma_s \sigma_s S_{\text{mat}}$。
3. 合并后算内积：$\text{scores}_{b, s} = Q_b \cdot (\tilde{K}_{\text{mse}, s} + \tilde{K}_{\text{res}, s})^T$。

举个小例子：当 $B=2, S=3, D=2, C=4$，且 $\Pi = I, S_{\text{mat}} = I, \gamma = \mathbf{0}$ 时，残差项为 0，只需按 `K_idx` 从码本 `[-0.75, -0.25, 0.25, 0.75]` 查出对应值组成 $\tilde{K}$，再与 $Q$ 做矩阵乘即可得到 $2 \times 3$ 的分数矩阵。

> baseline

最直接的做法是按题意分两步：先分配一块 $S \times D$ 的临时显存，逐元素反量化出完整的 $\tilde{K}$，再用第二个 kernel 计算 $Q \tilde{K}^T$。

```CUDA
__global__ void dequantize_k_kernel(const unsigned char* __restrict__ K_idx,
                                    const signed char* __restrict__ qjl_signs,
                                    const float* __restrict__ gamma,
                                    const float* __restrict__ Pi,
                                    const float* __restrict__ S_mat,
                                    const float* __restrict__ codebook,
                                    float* __restrict__ K_tilde,
                                    int S,
                                    int D) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= S * D) return;
  int s = idx / D;
  int d = idx % D;

  float mse = 0.0f, res = 0.0f;
  for (int k = 0; k < D; ++k) {
    mse += codebook[K_idx[s * D + k]] * Pi[k * D + d];
    res += static_cast<float>(qjl_signs[s * D + k]) * S_mat[k * D + d];
  }
  float scale = (1.2533141373155002512f / static_cast<float>(D)) * gamma[s];
  K_tilde[s * D + d] = mse + scale * res;
}
```

> 优化点
- **结合律重排消掉 $O(S \cdot D^2)$ 反量化**：朴素做法要对全部 $S$ 条键向量（典型值 $S = 32768$）各做两次 $D \times D$ 矩阵乘，还要把 $S \times D$ 的 $\tilde{K}$ 写回显存再读出来。把括号换个位置：
  $$\text{scores} = Q (\hat{Y}\Pi)^T + \text{diag}(c\gamma) \cdot Q (\sigma S_{\text{mat}})^T = (Q \Pi^T)\hat{Y}^T + (c \cdot Q S_{\text{mat}}^T) (\text{diag}(\gamma)\sigma)^T$$
  只需先算 $Q_\Pi = Q \Pi^T$ 和 $Q_S = \frac{\sqrt{\pi/2}}{D} Q S_{\text{mat}}^T$，计算量从 $O(S \cdot D^2)$ 降到 $O(B \cdot D^2)$（$B \le 32$，减少约 1000 倍），同时彻底省掉 $S \times D$ 临时矩阵的显存分配与读写。
- **静态设备缓冲区避免 `cudaMalloc` 开销**：题目约束 $B \le 32, D \le 256$，$Q_\Pi$ 和 $Q_S$ 合计最多 64 KB，直接放在静态 `__device__` 数组中（超界时再回退 `cudaMalloc`），零分配延迟且在两个 kernel 之间驻留 L2 缓存。
- **按 $S$ 维分块与寄存器分块（register tiling）**：主 kernel 每个线程块（128 线程）负责 `32 x 64` 的 `(b, s)` 输出块，每个线程在寄存器里维护 `4 x 4` 累加器。码本、$\gamma$ 以及当前 `BK = 16` 维度的反量化结果放入 shared memory（片上共享内存），每加载一份 `K_idx` 和 `qjl_signs` 就能被全部 32 个查询复用。
- **合并访存与 128-bit 向量加载**：`K_idx` 和 `qjl_signs` 用 `uint2` 一次合并读取（coalesced load）8 个字节并在寄存器内位运算解包；shared memory 行宽做 4 元素对齐填充，内层循环直接用 `float4` 读取，输出写回同样走 `float4` 向量存储。

> optimized

```CUDA
__global__ void project_q_kernel(const float* __restrict__ Q,
                                 const float* __restrict__ Pi,
                                 const float* __restrict__ S_mat,
                                 float* __restrict__ Q_pi_ext,
                                 float* __restrict__ Q_s_ext,
                                 int B,
                                 int D) {
  int k = blockIdx.x;
  if (k >= D) return;
  float* Q_pi = (Q_pi_ext != nullptr) ? Q_pi_ext : g_Q_pi;
  float* Q_s = (Q_s_ext != nullptr) ? Q_s_ext : g_Q_s;
  // 每个 block 缓存 Pi[k, :] 与 S_mat[k, :]，按 warp（32 线程束）归约计算 Q_pi[:, k] 和 Q_s[:, k]
  ...
}

__global__ void __launch_bounds__(128, 4)
turboquant_score_tiled_kernel(const unsigned char* __restrict__ K_idx,
                              const signed char* __restrict__ qjl_signs,
                              const float* __restrict__ gamma,
                              const float* __restrict__ codebook,
                              const float* __restrict__ Q_pi_ext,
                              const float* __restrict__ Q_s_ext,
                              float* __restrict__ scores,
                              int B,
                              int S,
                              int D,
                              int C) {
  // 1. 预加载 codebook 与当前 64 个 token 的 gamma 到 shared memory
  // 2. 沿 D 维按 kBK=16 分块：uint2 解包 K_idx/qjl_signs 并乘上 gamma，float4 加载 Q_pi/Q_s
  // 3. 4x4 寄存器外积累加 acc[i][j] += qpi[i] * y[j] + qs[i] * sig[j]
  // 4. float4 合并写回 scores[b, s]
  ...
}
```

结合律重排把计算瓶颈从 $O(S D^2)$ 的逐 token 旋转反量化转化成了 $O(B S D)$ 的高复用分块矩阵乘，配合 `uint2` / `float4` 向量访存与无寄存器溢出（0 bytes spill）的 4x4 寄存器分块，在标准评测形状下相比 baseline 实测提速超过 50 倍。

完整代码：
- [baseline 实现](../../solutions/transformer/turboquant_kv_cache_attention_baseline.cu)
- [optimized 实现](../../solutions/transformer/turboquant_kv_cache_attention_opt.cu)
