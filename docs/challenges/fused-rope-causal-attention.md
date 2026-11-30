### [fused-rope-causal-attention](https://leetgpu.com/challenges/fused-rope-causal-attention)
*环境: CUDA*

一句话：把旋转位置编码（RoPE，采用 Llama / GPT-NeoX 的前半段与后半段配对旋转 `rotate-half` 布局）直接融合进分组查询因果注意力（GQA Causal Attention）里——在计算注意力分数之前，按位置用预计算好的 `cos`/`sin` 表在线旋转每一行 `Q` 和 `K`（`V` 不旋转），每个查询头 `h` 共享对应的键值头 `g = h / (num_q_heads / num_kv_heads)`，只对自身及之前的位置（`j <= i`）做缩放点积与按行 softmax，再对 `V` 加权求和。

举个小例子（`num_q_heads=1, num_kv_heads=1, seq_len=3, head_dim=4`）：前半段维度 `0, 1` 分别与后半段维度 `2, 3` 配对。对位置 `p` 的向量 `x`，旋转后的前半段为 `x[d] * cos[p, d] - x[d+2] * sin[p, d]`，后半段为 `x[d+2] * cos[p, d] + x[d] * sin[p, d]`。第 0 个 token 只看自己，输出等于 `V[0]`；第 2 个 token 看位置 0、1、2，按旋转后点积的 softmax 权重混合 `V[0..2]`。

> baseline

每个 warp（线程束，GPU 上同步执行的 32 个线程）负责一个 `(q_head, row)` 查询行：先按 `rotate-half` 规则把当前行的 `Q` 旋转并预乘 `1 / sqrt(head_dim)` 缓存在寄存器里，再顺序遍历 `j = 0..row` 的每一行 `K` 和 `V`，边在线旋转 `K[g, j]` 边做点积，用 Online Softmax（在线 softmax，边扫描边维护当前最大值和指数和，省去把 `seq_len × seq_len` 分数矩阵写回显存的开销）流式更新输出。

```CUDA
for (int j = 0; j <= row; ++j) {
    float dot = 0.0f;
    for (int i = 0; i < 4; ++i) {
        const int d = lane + i * 32;
        if (d < head_dim) {
            float kr = (d < half_dim)
                ? fmaf(k_row[d], cos_k[d], -k_row[d + half_dim] * sin_k[d])
                : fmaf(k_row[d], cos_k[d - half_dim], k_row[d - half_dim] * sin_k[d - half_dim]);
            dot = fmaf(q_rot[i], kr, dot);
        }
    }
    const float score = warp_reduce_sum(dot);
    const float m_new = fmaxf(m, score);
    const float alpha = (m > -FLT_MAX) ? expf(m - m_new) : 0.0f;
    const float weight = expf(score - m_new);
    l = l * alpha + weight;
    m = m_new;
    // 用 weight 和 alpha 流式更新 o_acc
}
```

> optimized

baseline 里每个 warp 每次只算一行 `Q`，同一份 `K`、`V`、`cos`、`sin` 会被不同查询行和不同查询头反复从全局显存读取，而且全部走标量 FP32 指令。优化版针对基准形状 `head_dim = 64` 实现了 **FlashAttention 风格分块 + 在线融合 RoPE + 3-MMA FP16 拆分 Tensor Core** 内核（并在低架构 PTX 下提供完整 SIMT 回退，对任意偶数 `head_dim != 64` 提供通用路径）：

- **零额外访存的在线融合 RoPE**：
  - `Q` 在加载进寄存器时同步读取配对的前后半段（`col` 与 `col + 32`）以及 `cos`/`sin`，直接在寄存器内完成旋转、预乘 `(1 / sqrt(64)) * log2(e)` 并拆分成 FP16 高低位（`q_hi` / `q_lo`），全程常驻寄存器，不占共享内存。
  - `K` 在每个 `Bc = 32` 分块协作搬运进共享内存时，用 `float4` 成对读取前后半段与 `cos`/`sin`，在寄存器内完成旋转和 FP16 拆分后再写入 `sK_hi` / `sK_lo`；`V` 不旋转，直接转置拆分写入 `sV_hi` / `sV_lo`。整块共享内存仅占 `18.0 KB`，单 SM 可并发 2 个 block。
- **3-MMA FP16 拆分保精度**：把每个 FP32 拆成高位与残差两份 FP16（`x = x_hi + x_lo`），用三条 `mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32` 指令累加 `hi·hi + hi·lo + lo·hi` 到 FP32，把误差压到 `2.3e-6` 量级，远低于 `atol = 1e-5` 的容差。
- **纯寄存器 Online Softmax + `exp2f`**：每个 warp 负责 16 行 `Q`（`Br = 64`，4 个 warp 共 128 线程），`QK^T` 得到的 `s_reg` 直接在 4 线程子束内归约并用 `exp2f` 计算权重，生成的 `p_hi/p_lo` 恰好符合 `P @ V` 的 MMA 输入布局，省去中间分数表共享内存；下三角满块走无分支快速路径。
- **逆序分块调度 + GQA 访存局部性**：网格设为 `(num_q_heads, ceil(seq_len / 64))`，沿 `blockIdx.y` 逆序映射 `q_block_idx`，让计算量最重的尾部因果分块先执行；同时把共享同一 `kv_head` 的多个 `q_head` 排在相邻 `blockIdx.x` 上，提高 `K`/`V`/`cos`/`sin` 在二级缓存中的复用率。核心 kernel 编译实现 0 字节寄存器溢出。

```CUDA
// K 分块加载时在线融合 rotate-half RoPE 并拆分写入 sK_hi / sK_lo
const float4 k1 = *reinterpret_cast<const float4*>(&K_head[k_off1]);
const float4 k2 = *reinterpret_cast<const float4*>(&K_head[k_off2]);
const float4 c  = *reinterpret_cast<const float4*>(&cos_table[cs_off]);
const float4 s  = *reinterpret_cast<const float4*>(&sin_table[cs_off]);
const float rk1x = fmaf(k1.x, c.x, -k2.x * s.x);
const float rk2x = fmaf(k2.x, c.x,  k1.x * s.x);
// ... 拆分后送入 3-MMA 计算 Q @ K^T 和 P @ V
```

> 省了哪一步与实测效果
- **省去独立的 RoPE 读写趟**：传统做法需要先跑一遍 RoPE kernel 把旋转后的 `Q`、`K` 写回显存再做注意力；在线融合后 `Q`、`K` 只读一次原始显存，无中间张量落盘。
- **本地实测**：在官方基准规模（`num_q_heads=16, num_kv_heads=4, seq_len=4096, head_dim=64`）下，清 L2 缓存成对测速的中位耗时从 baseline 的 `159.017 ms` 降到优化版的 `4.689 ms`（提速约 **`33.9x`**）；在全部功能用例与边界用例（含奇数 `head_dim/2`、单 token、全零输入与非对齐序列长度）上相对 FP64 CPU 参考实现的最大绝对误差为 `2.325e-06`（PTX 回退路径为 `5.624e-07`），NaN 哨兵校验均为 0。
- **平台实测（LeetGPU T4）**：全部测试一次通过，耗时 **`4.91 ms`**（提交时第 **`92.9`** 百分位）。

完整代码：
- baseline：[`solutions/transformer/fused_rope_causal_attention_baseline.cu`](../../solutions/transformer/fused_rope_causal_attention_baseline.cu)
- optimized：[`solutions/transformer/fused_rope_causal_attention_opt.cu`](../../solutions/transformer/fused_rope_causal_attention_opt.cu)
