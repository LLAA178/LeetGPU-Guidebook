### [moe-token-dispatch](https://leetgpu.com/challenges/moe-token-dispatch)

**官方 T4 实测**（2026-11-30）：优化版通过全部测试，耗时 **0.31 ms**，提交时位于第 **71.4** 百分位。
*环境: CUDA*

给定形状为 `[T, D]` 的词元特征矩阵 `x` 和长度为 `T` 的目标专家编号数组 `expert_idx`（取值在 `0 .. E-1`），把路由到同一位专家 `e` 的所有词元按原始下标升序依次排入输出张量 `dispatched_x`（形状 `[E, capacity, D]`）的前 `token_counts[e]` 个槽位，并写出每位专家收到的词元总数 `token_counts[e]`。

拿官方样例 `T = 4, D = 3, E = 2, capacity = 4`、`x = [[1,0,0], [0,1,0], [0,0,1], [1,1,0]]`、`expert_idx = [0, 1, 0, 1]` 演示：
- 专家 `0` 依次收到原始位置 `0` 和 `2` 的词元，`token_counts[0] = 2`，`dispatched_x[0, 0..1]` 按原顺序填入 `[1, 0, 0]` 和 `[0, 0, 1]`；
- 专家 `1` 依次收到原始位置 `1` 和 `3` 的词元，`token_counts[1] = 2`，`dispatched_x[1, 0..1]` 按原顺序填入 `[0, 1, 0]` 和 `[1, 1, 0]`，超出 `token_counts[e]` 的空闲槽位保持不变，无需重复清零。

> baseline：按专家顺序扫描收集

直接对全局计数器做原子递增会打乱词元到达的先后顺序，因此基础版给每位专家 `e` 分配一个线程块，从 `t = 0` 到 `T - 1` 顺序检查 `expert_idx[t] == e`，命中时把整行特征拷入当前槽位并推进 `slot`：

```cuda
__global__ void moe_token_dispatch_baseline_kernel(
    const float* __restrict__ x,
    const int* __restrict__ expert_idx,
    float* __restrict__ dispatched_x,
    int* __restrict__ token_counts,
    int T, int D, int capacity) {
    const int e = blockIdx.x;
    int slot = 0;
    for (int t = 0; t < T; ++t) {
        if (expert_idx[t] == e) {
            for (int d = threadIdx.x; d < D; d += blockDim.x) {
                dispatched_x[(size_t(e) * capacity + slot) * D + d] = x[size_t(t) * D + d];
            }
            ++slot;
        }
    }
    if (threadIdx.x == 0) token_counts[e] = slot;
}
```

在官方评测规模 `T = 16,384, D = 512, E = 8, capacity = 16,384` 下，这种写法全场只启动 `E = 8` 个线程块，且每个线程块都在外层串行循环 `16,384` 步。

> optimized：位平面投票 / 同值掩码零原子保序排位 + 打包槽位无循环 `float4` 流式直写

把“按原序确定每个词元的目标槽位”与“搬运高维特征”拆成两步轻量流水，并且严格只写出实际命中的 `T` 行槽位（跳过 `dispatched_x` 中未使用的 `(E - 1) * T` 行空闲容量）：

- **跨架构零原子束内保序排位与槽位打包**：第 1 个轻量 kernel 按每块 `1,024` 个词元切分 `expert_idx`（`T = 16,384` 时仅 `64 KB`）。块内 8 个线程束各自维护互不干扰的私有计数行 `s_warp_hist[warp][E]`：在 SM 7.0 及以上架构使用单指令 `__match_any_sync(0xffffffffu, e)`，在低编译目标下则通过 6 位比特平面投票交集 `__ballot_sync` 仅用 7 条指令算出完全一致的同专家位掩码。利用低位置 `1` 个数 `__popc` 直接得到严格升序的束内局部名次，并将 `(e << 24) | local_slot` 紧凑打包写入二级缓存驻留表，最后由末个完成块做一次跨块前缀和写出全部偏移与 `token_counts[0..E-1]`。
- **均衡单波无循环整词元 `float4` 流式直写**：第 2 个 kernel 按每词元 1 个线程束无循环直发（`T = 16,384` 时精确启动 `2,048` 个线程块，消除网格跨步循环带来的首尾块 2:1 负载失衡）；仅由第 0 号通道一次读取打包字解出 `(e, slot)` 并向全束广播，省去二次重读 `expert_idx`。当 `D = 512` 时，32 个通道各发起 4 条 `float4` 合并加载读入 `2 KiB` 源特征，并通过带缓存流式提示的 16 字节向量存储 `st.global.cs.v4.f32` 直写目标槽位。

```cuda
// 兼容全编译目标的 6 位比特平面投票交集（SM 7.0+ 自动走单指令 __match_any_sync）
const unsigned int valid_mask = __ballot_sync(kFullMask, e >= 0);
unsigned int m = valid_mask;
#pragma unroll
for (int bit = 0; bit < 6; ++bit) {
    const unsigned int bset = __ballot_sync(kFullMask, ((e >> bit) & 1) != 0);
    m &= (((e >> bit) & 1) != 0) ? bset : ~bset;
}
```

在官方评测规模 `T = 16,384, D = 512, E = 8, capacity = 16,384` 下（每次计时前刷空 L2 缓存，取 15 轮中位数），实测耗时从基线的 `2.76 ms` 降至 **`0.24 ms`**（`2.7577 ms -> 0.2439 ms`，提速 **`11.3x`**，折合有效显存带宽 **`275.4 GB/s`**）。

完整代码：[按专家顺序扫描基线](../../solutions/reduction/moe-token-dispatch-baseline.cu) · [位掩码保序排位加无循环流式直写优化版](../../solutions/reduction/moe-token-dispatch-opt.cu)
