### [row-wise-argmax](https://leetgpu.com/challenges/row-wise-argmax)

**官方 T4 实测**（2026-11-30）：优化版通过全部测试，耗时 **0.53 ms**，提交时位于第 **76.9** 百分位。
*环境: CUDA*

对形状为 `[B, V]` 的二维浮点矩阵 `logits`，按行找出最大元素所在的列下标写入长度为 `B` 的整型数组 `output`；当同一行出现并列最大值时，固定返回更小的列下标。

用单行 4 个元素 `[-2.0, -0.5, -0.5, -3.0]` 看清并列消歧规则：从左往右依次检查列 `0..3`，列 `0` 记下当前最优值 `-2.0`（下标 `0`）；走到列 `1` 时 `-0.5 > -2.0`，最优记录更新为 `(-0.5, 1)`；走到列 `2` 时遇到相同的 `-0.5`，由于列 `2` 比已记录的列 `1` 靠后，直接跳过保持下标 `1`；列 `3` 的 `-3.0` 更小同样跳过，最终该行输出 `1`。

> baseline

每行互不干扰，基线版直接让 1 个线程块（block，256 个线程）负责 1 行。每个线程按步长 `256` 扫过本行，维护局部最优对 `(best_val, best_idx)`，再用线程束洗牌指令 `__shfl_down_sync` 在 32 线程组成的线程束（warp）内归约，最后通过片上共享内存（shared memory）汇总 8 个 warp 的候选结果写出最小获胜下标：

```cuda
float best_val = -INFINITY;
int best_idx = -1;
for (int col = tid; col < V; col += kThreads) {
    float v = row_logits[col];
    if (best_idx < 0 || v > best_val || (v == best_val && col < best_idx)) {
        best_val = v;
        best_idx = col;
    }
}
// 随后做 warp 内洗牌归约 + 共享内存跨 warp 归约，带并列取小下标判断写出 output[row]
```

> optimized：升序严格大于向量化热循环 + 8 路预取零同步单块快路径 + 窄批次 Split-V 切分

在官方计时规模 `B = 256, V = 128,000`（总数据量 `131.07 MB`）下，每元素仅做一次比较，算子性能完全取决于全局显存读取并发度（MLP）与片上归约开销。优化版针对热循环比较指令、长行在途请求并发度以及不同批次大小的流式多处理器（SM）饱和度做了分级精细设计：

- **升序扫描免除热循环并列分支**：单个线程按列下标严格递增的顺序从左往右读取 `float4`（单条 128 位指令一次读取 4 个连续 `float`）。只要先用该线程读到的首个元素初始化 `(best_val, best_idx)`，后续遇到的任何相等元素列号必然更大，永远无法击败已有下标。因此内层 `float4` 展开循环只需做纯粹的严格大于比较 `v > best_val`，把完整的并列消歧条件 `(val_b > val_a) || (val_b == val_a && idx_b < idx_a)` 留到末尾仅执行寥寥数次的跨线程洗牌归约阶段。
- **高批次 8 路 `float4` 展开零原子单块快路径（`B >= 160`）**：当行数 `B >= 160` 足以铺满全卡 40 个流式多处理器时，启用专用的单块单行 8 路 `float4` 预取核函数，连续挂起 8 条 128 位只读加载指令拉满显存控制器在途并发度，并在块内单次同步后直接写出最终列下标，省掉跨块全局缓冲区读写、`__threadfence()` 内存栅栏与原子退役开销。
- **窄批次 Split-V 切分词表（`B < 160` 且 `V >= 16,384`）**：当批次行数较少不足以占满全卡时，沿词表维均匀切分分片，每个分片块把局部胜出的 `(val, idx)` 写入紧凑静态设备端数组（零 `cudaMalloc` 开销），每行最后完成的分片块通过原子计数直接在片内归约写出最终列下标；而窄词表 `V <= 1,024` 则走零共享内存的“单线程束单行”快路径，非对齐输入自动回退标量分支：

```cuda
// 线程首个 float4 初始化后，8 路预取挂起并发访存，内循环仅需判断严格大于 '>'
init_vec4_first(__ldg(&row_v4[v_idx]), v_idx << 2, &best_val, &best_idx);
for (v_idx += kThreads; v_idx + 7 * kThreads < vec_cols; v_idx += 8 * kThreads) {
    const float4 v0 = __ldg(&row_v4[v_idx]);
    const float4 v1 = __ldg(&row_v4[v_idx + kThreads]);
    // ... 连续预取 v2..v7 后依次调用 scan_vec4_strict 比较更新 (best_val, best_idx)
}
```

Tesla T4（CUDA 12.4）每次计时前刷空 L2 缓存，在官方计时规模 `B = 256, V = 128,000`（`131.07 MB`）下取 20 轮中位数：优化版耗时 **`0.4321 ms`**（有效显存读取带宽达 **`303.3 GB/s`**，逼近 T4 硬件理论峰值），并通过全部多尺寸、并列最大值取最小列下标与非对齐地址测试。

完整代码：[单块标量基线](../../solutions/reduction/row-wise-argmax-baseline.cu) · [8 路向量化分级自适应优化](../../solutions/reduction/row-wise-argmax-opt.cu)
