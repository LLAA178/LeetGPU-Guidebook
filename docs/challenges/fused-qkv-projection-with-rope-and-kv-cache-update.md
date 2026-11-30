### [Fused QKV Projection with RoPE and KV Cache Update](https://leetgpu.com/challenges/fused-qkv-projection-with-rope-and-kv-cache-update)

**官方 T4 实测**（2026-11-30）：优化版通过全部测试，耗时 **0.56 ms**，提交时位于第 **88.9** 百分位。
*环境: CUDA*

对解码阶段的输入隐状态 `x`（形状 `[B, d_model]`）乘上打包权重 `W_qkv`（形状 `[d_model, (H_q + 2 * H_kv) * D]`）得到查询、键、值三路向量，对查询与键施加前后对半旋转位置编码（RoPE，Rotary Position Embedding），再将旋转后的查询写入 `Q_out`、将旋转后的键与未经旋转的值原地写入分页键值缓存 `K_cache` 和 `V_cache` 在 `positions[b]` 处的槽位，其余历史槽位保持原值不变。

用官方例子（`B = 1, d_model = 2, H_q = 1, H_kv = 1, D = 2, S_max = 2`）走一遍计算过程：输入 `x = [[1, 0]]`，`W_qkv` 第一行为 `[1, 0, 0, 1, 1, 1]`、第二行为 `[0, 1, 1, 0, 2, 2]`，`positions = [1]`，查表得 `cos_sin_cache[1] = [0.5403023, 0.8414710]`（前半段 `c = 0.5403023`，后半段 `s = 0.8414710`）。
1. **线性投影切分三路头向量**：矩阵乘 `qkv = x @ W_qkv = [1, 0, 0, 1, 1, 1]`，按顺序切出 `q = [1, 0]`、`k = [0, 1]`、`v = [1, 1]`。
2. **前后对半旋转与定点入库**：按公式 `[t1 * c - t2 * s, t2 * c + t1 * s]` 旋转得 `Q_out[0, 0] = [0.5403023, 0.8414710]`、`RoPE(k) = [-0.8414710, 0.5403023]`；随后仅覆盖槽位 `positions[0] = 1`，即 `K_cache[0, 0, 1] = [-0.8414710, 0.5403023]`、`V_cache[0, 0, 1] = [1, 1]`，槽位 `0` 的原有缓存数据原封不动。

> baseline

基线版拆成两次核函数启动：先用 `cudaMallocAsync` 分配形状 `[B, (H_q + 2 * H_kv) * D]` 的临时缓冲区算出完整 `qkv` 投影并落盘显存，再启动第二个核函数重读 `qkv`、查表完成对半旋转并分别写回 `Q_out`、`K_cache` 与 `V_cache`：

```cuda
// 第一步：逐元素遍历 d_model 做点积，将未旋转的 qkv 中间张量写回全局显存
for (int k = 0; k < d_model; ++k) acc = fmaf(x_row[k], W_qkv[k * N_total + col], acc);
qkv[idx] = acc;
// 第二步：重读 qkv 前后半段 t1、t2，对 Q/K 施加旋转并写入 positions[b] 槽位
dst[j] = t1 * c - t2 * s;
dst[j + half_D] = t2 * c + t1 * s;
```

> optimized：前后半头配对分块 + 自适应双引擎（3-MMA Tensor Core / 双缓冲寄存器分块）单核全融合

观察官方计时规模（`B = 64, d_model = 4096, H_q = 32, H_kv = 8, D = 128, S_max = 2048`）：总输出列数 `N_total = 6,144`，输入 `x` 仅占 `1.05 MB`（可常驻二级缓存 L2 cache），权重 `W_qkv` 高达 `100.66 MB`，总计算量 `3.22 GFLOP` 属于典型的权重带宽受限解码算子。基线版不仅每个输出标量重复从显存扫描 `x` 和 `W_qkv`，还额外产生中间缓冲区分配与二次读写。

优化版将矩阵乘、对半旋转与缓存定点更新压进**单次核函数启动、零临时显存分配**，并通过 `cudaFuncGetAttributes` 在首次调用时自动匹配编译架构：
- **前后半头配对分块（Paired-Half Tiling）**：每个线程块在行向上一次覆盖 `BM = 64` 条序列（令 `100.66 MB` 的 `W_qkv` 在整个核函数内仅从全局显存顺序读取 **1 遍**），列向上把同一个注意力头的前半段 `j` 与后半段 `j + D/2` 配对装入同一个线程块。累加结束时，配对的 `(t1, t2)` 已经同时留在片上，当场读取 `cos_sin_cache[positions[b]]` 完成旋转并以 `st.global.cs.v4.f32` 流式向量指令直写目标槽位。
- **SM 7.5+ 缩放残差三次 Tensor Core 引擎**：启用张量核心编译时，将每个 `float32` 拆成主分量 `hi = half(x)` 与放大 `2048` 倍的残差 `lo = half((x - float(hi)) * 2048)`（避开 `0.02` 量级小权重在半精度次正规数区间的有效位流失），用硬件转置加载指令 `ldmatrix.m8n8.x4.trans` 配合高低累加器分离的三次 `mma.sync.m16n8k8` 指令，在零内层浮点流水线停顿下还原近单精度精度（实测最大绝对误差仅 `5.48e-5`，远低于 `1e-4` 阈值）。
- **通用高占用双缓冲单精度分块引擎**：在未启用 `sm_75` 的默认虚拟架构编译下，自动路由至 `BM = 64, BN = 32`（`192` 个线程块铺满全部流式多处理器）的双缓冲 `4 × 4` 寄存器分块核函数，尾部用线程束异或洗牌 `__shfl_xor_sync(..., 4)` 直接在寄存器内交换前后半段完成 RoPE，零共享内存二次中转；任意非对齐或小头维尺寸则由按头分块通用融合核兜底：

```cuda
// 高低累加器分离的 3-MMA 拆分：消除内层循环跨单元停顿，尾部一次合成 22 位有效尾数精度
mma_m16n8k8_f16(acc[i][j][0], ..., a_hi[i][0], a_hi[i][1], b_hi[j], acc[i][j][0], ...);
mma_m16n8k8_f16(acc_lo[i][j][0], ..., a_hi[i][0], a_hi[i][1], b_lo[j], acc_lo[i][j][0], ...);
mma_m16n8k8_f16(acc_lo[i][j][0], ..., a_lo[i][0], a_lo[i][1], b_hi[j], acc_lo[i][j][0], ...);
```

在 Tesla T4 上针对官方计时规模 `B = 64, d_model = 4096, H_q = 32, H_kv = 8, D = 128, S_max = 2048` 实测（每次计时前以 `16 MiB` 刷空二级缓存，取 15 轮中位数，全路径零寄存器溢出）：两阶段基线耗时 `20.70 ms`；默认虚拟架构编译下的双缓冲单精度融合路径降至 **`1.03 ms`**（提速 **`20.2x`**）；启用 `sm_75` Tensor Core 编译后进一步降至 **`0.42 ms`**（提速 **`49.2x`**，有效显存带宽达 **`245.3 GB/s`**，等效算力 `7.65 TFLOPS`）。

完整代码：[两阶段投影旋转基线](../../solutions/transformer/fused-qkv-rope-kv-cache-update-baseline.cu) · [前后半头配对双引擎全融合优化](../../solutions/transformer/fused-qkv-rope-kv-cache-update-opt.cu)
