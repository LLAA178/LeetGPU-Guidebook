### [connected-components](https://leetgpu.com/challenges/connected-components)

**官方 T4 实测**（2026-11-30）：优化版通过全部测试，耗时 **1.72 ms**，提交时位于第 **57.1** 百分位。
*环境: CUDA*

给定包含 `N` 个顶点（编号 `0` 到 `N - 1`）和 `M` 条无向边 `(src[e], dst[e])` 的无向图，计算每个顶点所属连通分量中的最小顶点编号并写入 `labels[0..N-1]`。

拿官方样例 `N = 5`、`M = 3`、`src = [0, 1, 3]`、`dst = [1, 2, 4]` 走一遍：边 `0-1` 与 `1-2` 把顶点 `{0, 1, 2}` 连成一个连通分量，其中最小编号为 `0`；边 `3-4` 把 `{3, 4}` 连成另一个连通分量，最小编号为 `3`，最终输出 `labels = [0, 0, 0, 3, 3]`。

> baseline

直接复用输出数组 `labels` 原地构建并查集（Union-Find，用父指针森林维护元素连通分组的数据结构）：第一步将 `labels[i]` 初始化为自身编号 `i`；第二步对每条无向边查找两端所在树，并始终通过 `atomicMin(&labels[hi], lo)` 把较大编号挂向较小编号（保证任意节点满足 `labels[x] <= x` 且只减不增，天然无环且连通分量的树根必为该分量的最小顶点编号）；第三步每个顶点沿父指针追到根节点并写回 `labels[i]`。

```cuda
while (p1 != p2) {
  int hi = (p1 > p2) ? p1 : p2, lo = (p1 > p2) ? p2 : p1;
  int cur = v_labels[hi];
  if (cur < hi) { p1 = cur; p2 = lo; continue; }
  int prev = atomicMin(&labels[hi], lo);
  if (prev == hi) break;
  p1 = prev; p2 = lo;
}
```

> optimized：Afforest `1.0 * N` 子图采样 + 一级只读快速跳过与二级缓存下探分离 + 流式边加载与 `int4` 条件展平

官方性能测试规模为 `N = 1,000,000`、`M = 5,000,000` 的随机图：边数组 `src` 与 `dst` 合计占 `40 MB`，而顶点标签数组 `labels` 仅占 `3.81 MiB`——恰好装进 Tesla T4 的 `4.0 MiB` 二级缓存！与此同时，C++ `volatile` 指针在 Turing 架构下会编译为 `ld.global.cv` 指令，每次读取都会使流式多处理器内匹配的一级缓存行失效，严重拖慢巨型连通分量根节点的重复查询。优化版在**零额外全局显存**的前提下从算法采样与缓存一致性语义两方面做了精细重构：

- **Afforest `1.0 * N` 精简子图采样与连通单调性一级缓存跳过**：先仅扫描前 `N`（`100` 万）条边（平均度 `2.0` 已足以凝聚约八成顶点的巨型连通分量骨架，同时比 `1.5 * N` 采样减少三分之一的未展平原子争用），随即执行一次全树展平把巨型连通分量顶点的 `labels[u]` 直接压到根；处理剩余 `400` 万条边时，利用并查集父指针只减不增的连通单调性（一旦 `labels[u]` 与 `labels[v]` 曾相等，两端必已连通），入口处使用只读非一致性一级缓存指令 `ld.global.nc.s32` 读取 `labels[u]` 与 `labels[v]`，绝大部分边直接命中一级缓存并即刻跳过。
- **二级缓存一致性下探 `ld.global.cg.s32` 与非易失流式边加载**：仅当入口快速检查未命中时，内层树根追逐才使用二级缓存级加载 `ld.global.cg.s32` 获取最新父指针，既保证并发合并的可见性，又绝不冲刷一级只读缓存中的热根节点；同时边表 `src`、`dst` 采用非 `volatile` 的 `ld.global.cs.v4.s32` 流式 128 位加载，既允许编译器将两条 `int4` 访存并行流水化，又避免 `40 MB` 一次性边流把 `3.81 MiB` 的 `labels` 挤出二级缓存。
- **长链按需折叠与 `int4` 条件写回**：当下探步数达到 4 步时顺手用 `atomicMin` 折叠起点以消除退化长链；最终路径展平采用 `int4` 配合一级只读缓存追根，且仅当 4 个顶点中至少有一个尚未直指根节点时才触发写回。

```cuda
// 一级只读缓存 (.nc) 快速跳过已连通边；未命中时再用二级缓存 (.cg) 追逐活跃父指针
int p1 = load_nc_i32(&labels[u]);
int p2 = load_nc_i32(&labels[v]);
if (p1 == p2) return;
```

通过 `1.0 * N` 采样降低首阶段原子争用、分离 `.nc` 一级缓存跳过与 `.cg` 二级缓存下探、并用流式 `int4` 锁住二级缓存后，五百万条边的连通分量求解速度大幅提升。在官方性能测试规模 `N = 1,000,000, M = 5,000,000` 下（每次计时前刷空二级缓存，取 20 轮中位数），Tesla T4 实测中位耗时从基线的 `3.55 ms` 降至 **`0.709 ms`**（默认编译模式） / **`0.826 ms`**（`sm_75` 模式，提速高达 **`4.30x–5.01x`**，处理吞吐达 `7.05 Gedges/s`）。

完整代码：[`connected-components-baseline.cu`](../../solutions/reduction/connected-components-baseline.cu) · [`connected-components-opt.cu`](../../solutions/reduction/connected-components-opt.cu)
