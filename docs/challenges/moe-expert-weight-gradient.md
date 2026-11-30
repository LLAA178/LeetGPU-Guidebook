### [MoE Expert Weight Gradient](https://leetgpu.com/challenges/moe-expert-weight-gradient)

**官方 T4 实测**（2026-11-30）：优化版通过全部测试，耗时 **6.78 ms**，提交时位于第 **66.7** 百分位。
*环境: CUDA*

给定按专家连续排列的路由激活矩阵 `X`（形状 `[M_total, K]`）、上游梯度矩阵 `dY`（形状 `[M_total, N]`）以及长度为 `G + 1` 的分组边界数组 `group_offsets`，为全部 `G` 个专家同时计算权重梯度 `dW[g] = X[start:end]^T @ dY[start:end]`（其中 `start = group_offsets[g], end = group_offsets[g + 1]`，未分到词元的空专家整块置零），写入形状为 `[G, K, N]` 的 `dW`。

用官方样例（`G = 3, M_total = 3, K = 2, N = 2`，`X = [[1, 2], [3, -1], [0, 4]]`，`dY = [[1, 0], [2, 1], [-1, 3]]`，`group_offsets = [0, 2, 2, 3]`）走一遍：
1. **专家 0（区间 `[0, 2)`，共 2 行）**：将第 0 行外积 `[[1], [2]] @ [[1, 0]] = [[1, 0], [2, 0]]` 与第 1 行外积 `[[3], [-1]] @ [[2, 1]] = [[6, 3], [-2, -1]]` 相加，得到 `dW[0] = [[7, 3], [0, -1]]`。
2. **专家 1（区间 `[2, 2)`，共 0 行）**：起止边界相等代表无词元路由至该专家，直接将 `dW[1]` 全部写为 `[[0, 0], [0, 0]]` 以覆盖未初始化的脏数据。
3. **专家 2（区间 `[2, 3)`，共 1 行）**：由第 2 行计算外积 `[[0], [4]] @ [[-1, 3]]`，得到 `dW[2] = [[0, 0], [-4, 12]]`。

> baseline

基础版按 `(N, K, G)` 启动三维线程网格，每个 `16 × 16` 线程块负责单个专家 `g` 的一块权重梯度：沿词元区间 `[m_start, m_end)` 每次加载 `16` 行 `X` 与 `dY` 到共享内存（shared memory，线程块内高速片上内存）累加外积，空专家跳过循环直接向 `dW` 写出 `0`：

```cuda
// 按 [m_start, m_end) 分块遍历当前专家的词元，累加 X^T @ dY
float acc = 0.0f;
for (int m0 = m_start; m0 < m_end; m0 += 16) {
    sX[ty][tx] = (m0 + tx < m_end && k < K) ? X[(m0 + tx) * K + k] : 0.0f;
    sY[ty][tx] = (m0 + ty < m_end && n < N) ? dY[(m0 + ty) * N + n] : 0.0f;
    __syncthreads();
    for (int mm = 0; mm < 16; ++mm) acc = fmaf(sX[ty][mm], sY[mm][tx], acc);
    __syncthreads();
}
if (k < K && n < N) dW[(size_t(g) * K + k) * N + n] = acc;
```

> optimized：设备端长专家优先调度 + 残差放大 3-MMA 张量核心与硬件转置加载

在官方性能规模 `G = 64, M_total = 32,768, K = 1,024, N = 512`（Zipf 偏斜路由，最热专家近 `5,000` 行且含 2 个空专家，共 `34.36 GFLOP` 与 `335.5 MB` 必读必写显存）下，优化版消除了负载长尾、重复显存清零与外积转置开销：
- **设备端按词元数降序重排专家（零主机同步、零 `cudaMemset`）**：线程块启动时在片上并行统计 `group_offsets` 各组长度，把词元最多的热门专家优先映射到前序线程块执行，让大量中短专家在尾波自动填满全部流式多处理器（SM），空专家排在末尾直接通过 `float4` 向量化写零返回，既消除了大专家排在网格末尾时的单波次空转，也省去了预先清零 `134.2 MB` 输出张量的额外显存带宽。
- **双缓冲残差放大双半精度张量核心 + `ldmatrix.trans` 硬件片上转置**：由于 `X[m, k]` 与 `dY[m, n]` 均沿输出维连续存储，优化版以 `float4` 合并预取下一批 `16` 个词元，在寄存器内将每个单精度数拆成主部 `hi = half(x)` 与放大 `2048` 倍的残差 `lo = half((x - float(hi)) * 2048)`（避开半精度次正规数精度损失，使单精度累加还原后达到约 22 位有效尾数精度，远优于 `1e-4` 容差要求），顺向写入 `18 KiB` 双缓冲共享内存；计算时直接调用 `ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16` 在片上读取的同时由硬件完成 `8 × 8` 转置，喂入 `mma.sync.aligned.m16n8k8` 张量核心（Tensor Core）执行三次乘加累加。当运行在未开启张量核心指令集的编译模式下时，核函数通过运行时属性检测自动切至无需任何共享内存转置的 `128 × 128 × 8` 双缓冲 `8 × 8` 单精度外积流水核函数。

```cuda
// 顺向写入放大 2048 倍的残差半精度对，再由 ldmatrix.x4.trans 硬件转置喂入 3-MMA 张量核心
ldmatrix_tr_x4(ah[0][0], ah[0][1], ah[1][0], ah[1][1], &smem.gemm.sXh[cur][m_sub][warp_k + tile_idx * 8]);
ldmatrix_tr_x4(al[0][0], al[0][1], al[1][0], al[1][1], &smem.gemm.sXl[cur][m_sub][warp_k + tile_idx * 8]);
ldmatrix_tr_x4(bh[0], bh[1], bh[2], bh[3],             &smem.gemm.sYh[cur][m_sub][warp_n + tile_idx * 8]);
ldmatrix_tr_x4(bl[0], bl[1], bl[2], bl[3],             &smem.gemm.sYl[cur][m_sub][warp_n + tile_idx * 8]);
```

本地 Tesla T4 每次计时前刷空 `16 MiB` 二级缓存，在官方偏斜负载规模 `G = 64, M_total = 32,768, K = 1,024, N = 512` 下取 15 轮中位数：基础版耗时 `55.18 ms`（`0.62 TFLOPS`），默认编译架构下的双缓冲单精度外积路径降至 `7.67 ms`（`4.48 TFLOPS`，最快单轮 `4.95 ms`），原生 `sm_75` 残差拆分 Tensor Core 优化版进一步降至 **`4.89 ms`**（最快单轮 **`3.62 ms`**，等效单精度算力达 **`7.03 TFLOPS`**，相比基础版提速 **`11.29x`**）。

完整代码：[分块基线实现](../../solutions/matmul/moe-expert-weight-gradient-baseline.cu) · [长专家优先调度与双缓冲 3-MMA Tensor Core 优化实现](../../solutions/matmul/moe-expert-weight-gradient-opt.cu)
