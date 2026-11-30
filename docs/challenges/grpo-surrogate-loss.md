### [grpo-surrogate-loss](https://leetgpu.com/challenges/grpo-surrogate-loss)

**官方 T4 实测**（2026-11-30）：优化版通过全部测试，耗时 **0.25 ms**，提交时位于第 **47.4** 百分位。
*环境: CUDA*

对 `B` 个提示各自采样的 `G` 条回复按组归一化奖励得到相对优势 `A_{b,g}`，广播到每条回复的 `S` 个词元上，结合新旧策略对数概率 `log_pi`、`log_pi_old` 计算裁剪代理目标并减去参考策略 `log_ref` 的 KL 散度惩罚项 `beta * (exp(d) - d - 1)`，最后将全部 `B * G * S` 个词元的平均值的相反数写入 `output[0]`。

用官方样例（`B = 1, G = 2, S = 2, clip_eps = 0.2, beta = 0.01`，`rewards = [[10.0, 0.0]]`，`log_pi = [[[0.1, 0.2], [-0.5, -0.4]]]`，`log_pi_old` 与 `log_ref` 全 `0`）走一遍：

- **组内优势归一化**：均值 `mu = 5.0`，总体标准差 `sigma = 5.0`，两条回复的相对优势分别为 `A_0 = (10 - 5) / (5 + 1e-8) ≈ +1.0`、`A_1 = (0 - 5) / (5 + 1e-8) ≈ -1.0`。
- **词元裁剪代理与 KL 惩罚**：第 0 条回复的两个词元概率比 `r = [e^0.1, e^0.2] ≈ [1.10517, 1.22140]`，裁剪到 `[0.8, 1.2]` 后与 `A_0 = +1` 相乘取较小值得到 `[1.10517, 1.20000]`；第 1 条回复的 `r = [e^(-0.5), e^(-0.4)] ≈ [0.60653, 0.67032]`，裁剪后为 `[0.8, 0.8]`，与 `A_1 = -1` 相乘取较小值得到 `[-0.8, -0.8]`。再各自减去 `0.01 * (e^(-log_pi) + log_pi - 1)`，四个词元项分别为 `1.10512`、`1.19981`、`-0.80149`、`-0.80092`，求平均后取反得到 `output[0] ≈ -0.17563`。

> baseline

按公式顺序拆成三次核函数启动：第一个核函数按提示行计算 `advantages[B, G]` 并写入全局数组；第二个核函数用网格跨步循环遍历 `B * G * S` 个词元，用双精度累加每个线程块的部分和；第三个单块核函数汇总所有块和并乘以 `-1 / (B * G * S)` 写入 `output[0]`。

```cuda
// 第 2 个 kernel：逐词元读取优势与三张对数概率表，累加局部双精度和
size_t bg = idx / static_cast<size_t>(S);
float adv = advantages[bg];
float r = expf(log_pi[idx] - log_pi_old[idx]);
float r_hat = fminf(fmaxf(r, clip_lo), clip_hi);
float surr = fminf(r * adv, r_hat * adv);
float d = log_ref[idx] - log_pi[idx];
float kl = expf(d) - d - 1.0f;
acc += static_cast<double>(surr - beta * kl);
```

> optimized：单核片上组归一化 + 整回复对齐 `float4` 流式展开 + 单侧裁剪与硬件指数化简

在官方性能测试规模 `B = 64, G = 16, S = 4,096` 下，`rewards` 整张表仅 `4 KiB`，而三张对数概率张量共 `50.33 MB`（`4,194,304` 个词元）。在默认编译环境下，每个词元两次软件 `expf` 区间规约、跨回复下标计算以及内层双精度累加都会显著拖慢吞吐。优化版将全套计算压缩进**单次核函数启动**：

- **第 0 线程束片上秒算组优势**：题目约束 `G <= 32`，一整组奖励恰好装进单个线程束（warp，锁步执行的 32 个线程）寄存器。由第 0 线程束用两条 5 步蝴蝶洗牌指令 `__shfl_xor_sync` 算出 `mu_b` 与 `sigma_b`，将 `s_adv[0..G-1]` 写入共享内存（shared memory）。
- **整回复边界对齐 `float4` 4 路展开与单侧代数裁剪**：按整条回复 `g` 划分线程块任务，在同一条回复的全部 `S` 个词元上，`adv = s_adv[g]` 与符号位 `adv >= 0` 完全恒定驻留寄存器，彻底免除热循环内的下标移位除法与共享内存重读；同时利用恒等式 $\min(rA, \operatorname{clip}(r, 1-\varepsilon, 1+\varepsilon)A) \equiv (A \ge 0 ? \min(r, 1+\varepsilon) : \max(r, 1-\varepsilon)) \cdot A$ 将五步双侧裁剪化简为单条极值指令，再把常数项 `+beta` 整体提取到最终标量输出，配合硬件特殊函数单元直通 `__expf`（最大误差不足 `1e-4` 容差的 `2.3%`）将单词元算术压至 10 条指令。
- **整回复单精度四路累加与末块原子收尾**：每条回复内部用 4 个独立单精度累加器 `s0..s3` 无停顿吸收 `4,096` 个词元项，每跑完一整条回复才做 1 次双精度折叠，最后由末块汇总全部块和直接覆写 `output[0]`。

```cuda
// 整条回复共享寄存器常量 adv，单侧极值化简裁剪 + 硬件 __expf + 提取常数项 -beta
const float r = fast_exp_bounded(lp - lpo);
const float r_bound = pos_adv ? fminf(r, clip_hi) : fmaxf(r, clip_lo);
const float d = lref - lp;
const float term = fmaf(neg_beta, fast_exp_bounded(d) - d, r_bound * adv);
```

消除八百多万次软件指数函数膨胀与跨回复寻址后，`50.33 MB` 三路张量读取在默认编译架构下亦可直接跑满显存带宽。在官方评测规模 `B = 64, G = 16, S = 4,096` 下，本地 Tesla T4 刷空二级缓存实测中位耗时从基线 `0.19 ms` 降至 **`0.18 ms`**（`0.1905 ms -> 0.1782 ms`，等效显存带宽 **`282.5 GB/s`**）。

完整代码：[`grpo-surrogate-loss-baseline.cu`](../../solutions/reduction/grpo-surrogate-loss-baseline.cu) · [`grpo-surrogate-loss-opt.cu`](../../solutions/reduction/grpo-surrogate-loss-opt.cu)
