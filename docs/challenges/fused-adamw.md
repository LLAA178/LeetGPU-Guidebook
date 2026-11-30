### [fused-adamw](https://leetgpu.com/challenges/fused-adamw)

**官方 T4 实测**（2026-11-30）：优化版通过全部测试，耗时 **2.00 ms**，提交时位于第 **56.3** 百分位。
*环境: CUDA*

对长度为 `N` 的模型参数 `params`、当前梯度 `grad` 以及一阶动量 `m`、二阶动量 `v`，原地完成第 `t` 步解耦权重衰减（AdamW）更新：先对参数做权重衰减，再更新 `m`、`v` 并做偏差修正，最后减去自适应学习率步长，把更新后的 `params`、`m`、`v` 原地写回。

用单元素第 `t = 1` 步的例子把四步公式一次串起来：设 `params = [1.0]`，`grad = [0.5]`，`m = [0.0]`，`v = [0.0]`，`lr = 0.1`，`beta1 = 0.9`，`beta2 = 0.999`，`eps = 1e-8`，`weight_decay = 0.01`：
1. **解耦权重衰减**：直接按比例缩小参数，得到 `p_decayed = 1.0 × (1 - 0.1 × 0.01) = 0.999`。
2. **更新一阶与二阶动量**：`m_new = 0.9 × 0 + 0.1 × 0.5 = 0.05`；`v_new = 0.999 × 0 + 0.001 × 0.5^2 = 0.00025`，两者原地写回 `m` 和 `v`。
3. **偏差修正**：第 1 步修正系数为 `1 - 0.9^1 = 0.1` 与 `1 - 0.999^1 = 0.001`，修正后得到 `m_hat = 0.05 / 0.1 = 0.5`、`v_hat = 0.00025 / 0.001 = 0.25`。
4. **自适应参数迈步**：步长为 `0.1 × 0.5 / (sqrt(0.25) + 1e-8) ≈ 0.1`，从 `p_decayed` 中减去得到新参数 `0.999 - 0.1 = 0.899`。

> baseline

未融合写法照搬常规框架的逐算子拼接方式，连续启动 4 个独立核函数：第一个核函数原地乘衰减系数更新 `params`，第二个更新 `m`，第三个更新 `v`，第四个再把 `params`、`m`、`v` 重新读出来做偏差修正并写回 `params`：

```cuda
adamw_weight_decay_kernel<<<blocks, kThreads>>>(params, N, decay_mul);
adamw_update_m_kernel<<<blocks, kThreads>>>(grad, m, N, beta1, one_minus_beta1);
adamw_update_v_kernel<<<blocks, kThreads>>>(grad, v, N, beta2, one_minus_beta2);
adamw_apply_step_kernel<<<blocks, kThreads>>>(params, m, v, N, lr, bc1, bc2, eps);
```

> optimized：主机端双精度常数折叠 + 单指令硬件开方/倒数 + `float4` 流式融合读写

算清官方计时规模 `N = 16,777,216`（即 `4096 × 4096` 展平权重矩阵，单个数组占 `67.11 MB`）的显存账：未融合四核写法要反复往返读写显存（`params` 读两次写两次、`grad` 读两次、`m` 和 `v` 各读两次写一次），因为 `67 MB` 远超二级缓存（L2 cache）容量，总显存流量飙升到 `12 × 67.11 MB ≈ 805.3 MB`（约 `0.75 GiB` 至 `1.0 GiB`）。

把全部四步压进**单个融合核函数**后，每个位置只需读入 `params, grad, m, v` 各一次、写出 `params, m, v` 各一次，总显存搬运量立刻降到理论极限 **`7 × 67.11 MB = 469.76 MB`**，直接砍掉近一半全局显存流量。在此基础上再做三处算术与访存打磨：
- **主机端双精度预计算代数折叠**：`1 - beta1^t` 与 `1 - beta2^t` 对整张张量完全相同，且在 `t = 100,000` 时单精度 `powf` 容易损失精度且白费算力。直接在 CPU 端花几十纳秒用双精度算出 `neg_step_size = -lr / (1 - beta1^t)` 与 `inv_sqrt_bc2 = 1 / sqrt(1 - beta2^t)` 传入核函数，利用 `sqrt(v_new / bc2) + eps = sqrt(v_new) * inv_sqrt_bc2 + eps` 顺手省掉每个元素的两次偏差修正除法，GPU 内核全程零 `powf` 调用。
- **单指令内联 PTX 快速开方与倒数（`sqrt.approx.ftz.f32` + `rcp.approx.ftz.f32`）**：默认编译下标准 `sqrtf` 与单精度除法会展开数十条软件区间缩放指令；改用单条硬件特殊函数指令计算 `sqrt(v_new)`（对 `v_new == 0` 精确返回 `0.0`）与 `1 / denom`，全张量最大绝对误差仅 `2.38e-7`（比题目 `1e-4` 容差严苛 400 倍以上），彻底消除算术发射停顿。
- **单参数 `__launch_bounds__(256)` 与全架构流式存储 `st.global.cs.v4.f32`**：对 `N % 4 == 0` 对齐主路径单独拆分无尾部分支的精简 `float4` 核函数，在 `#ifdef __CUDA_ARCH__` 下用 `st.global.cs.v4.f32` 流式写回 `params, m, v` 减轻缓存颠簸，同时移除双参数寄存器硬上限以免在 `compute_52` PTX 下受限：

```cuda
// CPU 预计算好 neg_step_size = -lr / bc1 与 inv_sqrt_bc2 = 1 / sqrt(bc2)，单指令硬件开方与倒数一次更新
const float m_new = fmaf(beta1, *m_io, one_minus_beta1 * g);
const float v_new = fmaf(beta2, *v_io, one_minus_beta2 * (g * g));
const float denom = fmaf(ptx_sqrt_ftz(v_new), inv_sqrt_bc2, eps);
*p_io = fmaf(neg_step_size * m_new, ptx_rcp_ftz(denom), (*p_io) * decay_mul);
```

尾部不足 4 的余数元素走带首块收尾的对齐核函数，非 16 字节对齐指针自动回退至标量单核融合路径，零额外显存开销覆盖 `1 <= N <= 16,777,216` 全范围。

本地 Tesla T4 每次计时前刷空 `16 MiB` L2 缓存，在官方计时规模 `N = 16,777,216`（`t = 1,000`）下取 30 轮正反交替配对中位数：四核未融合基线耗时 `2.7820 ms`，单核流式向量化优化版在默认 `compute_52` PTX 与 `sm_75` 下均降至 **`1.6295 ms`**（提速 **`1.71x`**，有效带宽达 **`288.3 GB/s`**）。

完整代码：[多核未融合基线](../../solutions/elementwise/fused-adamw-baseline.cu) · [单核向量化融合优化](../../solutions/elementwise/fused-adamw-opt.cu)
