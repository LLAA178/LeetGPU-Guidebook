### [Fused MoE SwiGLU Layer](https://leetgpu.com/challenges/fused-moe-swiglu-layer)

**官方 T4 实测**（2026-11-30）：优化版通过全部测试，耗时 **9.85 ms**，提交时位于第 **85.7** 百分位。
*环境: CUDA*

对输入激活矩阵 `x`（形状 `[T, H]`）中的每个词元 `t`，按 `topk_ids[t, 0..K-1]` 指定的 `K` 个专家分别计算门控前馈子层 `h = silu(x[t] @ w_gate[e]) * (x[t] @ w_up[e])` 与下投影 `h @ w_down[e]`，再乘上对应的路由权重 `topk_weights[t, k]` 加权求和写入 `output[t]`（形状 `[T, H]`）。

用官方样例（`T = 2, H = 2, I = 2, E = 2, K = 1`，`x = [[1, 0], [0, 1]]`，`topk_ids = [[0], [1]]`，`topk_weights = [[1.0], [0.5]]`，`w_gate` 与 `w_down` 均为单位阵，`w_up[0] = I_2`、`w_up[1] = 2 I_2`）走一遍：
1. **词元 0 路由至专家 0（权重 `1.0`）**：`gate = [1, 0]`、`up = [1, 0]`，经 `silu(1) = 1 / (1 + e^-1) ≈ 0.731059` 与 `silu(0) = 0` 后得中间激活 `[0.731059, 0]`，右乘 `w_down[0]` 并乘权重 `1.0` 得到 `output[0] ≈ [0.731059, 0]`。
2. **词元 1 路由至专家 1（权重 `0.5`）**：`gate = [0, 1]`、`up = [0, 2]`，逐元素算 `silu(gate) * up` 得 `[0, 1.462117]`，右乘 `w_down[1]` 再乘权重 `0.5`，写出 `output[1] ≈ [0, 0.731059]`。

> baseline

基础版拆成两个按路由对 `(t, k)` 展开的核函数：第一阶段为全部 `T * K` 条路由记录分别读取对应专家的 `w_gate[e]` 与 `w_up[e]` 计算 `silu(gate) * up` 存入中间缓冲区；第二阶段对每个词元的 `K` 条专家结果分别右乘 `w_down[e]` 并按 `topk_weights` 加权累加回 `output`：

```cuda
// 第一阶段逐个路由对 (t, k) 读取对应专家的门控与上投影矩阵做内积
float gate = 0.0f, up = 0.0f;
for (int h = 0; h < H; ++h) {
    const float xv = x_row[h];
    gate = fmaf(xv, g_mat[h * I + col], gate);
    up   = fmaf(xv, u_mat[h * I + col], up);
}
hidden[m * I + col] = (gate / (1.0f + expf(-gate))) * up;
```

> optimized：片上计数重排聚合 + 门控上投影成对 3-MMA 张量核心融合 + 无原子逆映射归并

在官方评测规模 `T = 4,096, H = 1,024, I = 1,408, E = 16, K = 2`（共 `8,192` 条词元—专家对，总计 `70.87 GFLOP` 乘加与 `276.8 MB` 专家权重）下，若散乱访问各专家权重会导致每次词元计算都重新从显存拉取整套权重矩阵。优化版将全流程组织为四步零同步高吞吐流水：
- **单块片上计数排序与逆映射构建**：启动单个 `256` 线程块在片上共享内存（shared memory）中完成专家直方图统计、前缀和偏移 `offsets[0..E]` 以及重排下标 `sorted_tok` 的构建（耗时不足 `10` 微秒），把发往同一专家的所有词元聚成连续分块，同时记录逆向槽位表 `inv_pos[t * K + k]` 供末尾无锁归并使用。
- **门控与上投影成对融合双缓冲 3-MMA Tensor Core**：第一阶段分组矩阵乘在单个线程块内同时计算 `w_gate[e]` 与 `w_up[e]`——每步仅间接读取并拆分一次源词元激活 `x[sorted_tok[m], :]` 为主部 `hi` 与放大 `2048` 倍的残差 `lo` 半精度对，借由 `ldmatrix.x4` 与硬件片上转置指令 `ldmatrix.x4.trans` 同时驱动两组 `mma.sync.aligned.m16n8k8` 张量核心（Tensor Core）三次乘加累加，在寄存器尾部直接融合 `silu(gate) * up` 写出，省掉一半源激活访存与重复拆分指令（未启用张量核心编译时自动切至零溢出的 `128 × 64 × 8` 双缓冲单精度成对流水核函数）。
- **下投影融合路由缩放与无原子向量化归并**：第二阶段用双缓冲 3-MMA 张量核心完成 `hidden @ w_down[e]` 并在寄存器尾部直接乘上路由权重 `sorted_wt[m]`；最后按 `inv_pos` 以 `float4` 向量化聚拢每个词元的 `K` 路输出一次写回 `output`，全程零全局原子累加冲突且自动跳过空专家。

```cuda
// 单次加载并拆分源词元激活片段 ah/al，同时喂给门控 bgh/bgl 与上投影 buh/bul 两组 3-MMA 累加器
#pragma unroll
for (int j = 0; j < 4; ++j) {
    mma_m16n8k8_acc(acc_gh[j], ah[ks][0], ah[ks][1], bgh[j]);
    mma_m16n8k8_acc(acc_gl[j], ah[ks][0], ah[ks][1], bgl[j]);
    mma_m16n8k8_acc(acc_gl[j], al[ks][0], al[ks][1], bgh[j]);
    mma_m16n8k8_acc(acc_uh[j], ah[ks][0], ah[ks][1], buh[j]);
    mma_m16n8k8_acc(acc_ul[j], ah[ks][0], ah[ks][1], bul[j]);
    mma_m16n8k8_acc(acc_ul[j], al[ks][0], al[ks][1], buh[j]);
}
```

本地 Tesla T4 每次计时前刷空 `16 MiB` 二级缓存，在官方性能规模 `T = 4,096, H = 1,024, I = 1,408, E = 16, K = 2` 下取 15 轮中位数：基础版耗时 `742.42 ms`（`0.10 TFLOPS`），默认编译架构下的双缓冲单精度分组流水路径降至 `17.94 ms`（`3.95 TFLOPS`，最快单轮 `12.13 ms`），原生 `sm_75` 成对 3-MMA Tensor Core 优化版进一步降至 **`13.41 ms`**（最快单轮 **`7.84 ms`**，等效单精度算力 **`5.29 TFLOPS`**，相比基础版提速 **`55.38x`**，与双精度参考实现的最大误差仅 `5.84e-7`）。

完整代码：[逐对基线实现](../../solutions/matmul/fused-moe-swiglu-layer-baseline.cu) · [计数重排与成对双缓冲 3-MMA Tensor Core 优化实现](../../solutions/matmul/fused-moe-swiglu-layer-opt.cu)
