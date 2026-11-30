# 算力修仙笔记：LeetGPU 题解
网址：https://leetgpu.com/challenges
主页：https://leetgpu.com/EpicSamurai464

按题目记录 CUDA 解法、优化思路和部分完整实现。

## CUDA Best Practices

- [章节笔记](docs/cuda-best-practices/README.md)
- [实验文档](docs/cuda-best-practices/experiments/README.md)

## 索引

[简单 · 13 题](#简单题导览)　·　[中等 · 63 题](#中等题导览)　·　[困难 · 15 题](#困难题导览)

<a name="简单题"></a>

### 简单题导览

| 数组与矩阵 | 卷积、激活与其他 |
| --- | --- |
| <a name="vector-addition"></a>[Vector Addition](docs/challenges/vector-addition.md) | <a name="1d-convolution"></a>[1D Convolution](docs/challenges/1d-convolution.md) |
| <a name="matrix-copy"></a>[Matrix Copy](docs/challenges/matrix-copy.md) | <a name="color-inversion"></a>[Color Inversion](docs/challenges/color-inversion.md) |
| <a name="matrix-transpose"></a>[Matrix Transpose](docs/challenges/matrix-transpose.md) | <a name="relu"></a>[ReLU](docs/challenges/relu.md) |
| <a name="matrix-multiplication"></a>[Matrix Multiplication](docs/challenges/matrix-multiplication.md) | <a name="leaky-relu"></a>[Leaky ReLU](docs/challenges/leaky-relu.md) |
| <a name="reverse-array"></a>[Reverse Array](docs/challenges/reverse-array.md) | [Gaussian Error Gated Linear Unit](docs/challenges/gaussian-error-gated-linear-unit.md) |
| <a name="value-clipping"></a>[Value Clipping](docs/challenges/value-clipping.md) | <a name="rainbow-table"></a>[Rainbow Table](docs/challenges/rainbow-table.md) |
| [Interleave Arrays](docs/challenges/interleave-arrays.md) | |

<a name="中等题"></a>

### 中等题导览

| 矩阵、线性代数与量化 | 注意力与序列模型 |
| --- | --- |
| <a name="general-matrix-multiplication"></a>[General Matrix Multiplication](docs/challenges/general-matrix-multiplication.md) | [Softmax Attention](docs/challenges/softmax-attention.md) |
| [Batched Matrix Multiplication](docs/challenges/batched-matrix-multiplication.md) | [Grouped Query Attention](docs/challenges/grouped-query-attention.md) |
| [FP16 Batched Matrix Multiplication](docs/challenges/fp16-batched-matrix-multiplication.md) | [Attention With Linear Biases](docs/challenges/attention-with-linear-biases.md) |
| [Grouped GEMM](docs/challenges/grouped-gemm.md) | [Attention With Sinks](docs/challenges/attention-with-sinks.md) |
| [Sparse Matrix Vector Multiplication](docs/challenges/sparse-matrix-vector-multiplication.md) | [Decaying Causal Attention](docs/challenges/decaying-causal-attention.md) |
| [Sparse Matrix Dense Matrix Multiplication](docs/challenges/sparse-matrix-dense-matrix-multiplication.md) | [Variable Length Causal Attention](docs/challenges/variable-length-causal-attention.md) |
| [LoRA Linear](docs/challenges/lora-linear.md) | <a name="rotary-positional-embedding"></a>[Rotary Positional Embedding](docs/challenges/rotary-positional-embedding.md) |
| <a name="int8-quantized-matmul"></a>[INT8 Quantized Matmul](docs/challenges/int8-quantized-matmul.md) | [Token Embedding Layer](docs/challenges/token-embedding-layer.md) |
| <a name="weight-dequantization"></a>[Weight Dequantization](docs/challenges/weight-dequantization.md) | [Linear Recurrence](docs/challenges/linear-recurrence.md) |
| <a name="dot-product"></a>[Dot Product](docs/challenges/dot-product.md) | [SSM Selective Scan](docs/challenges/ssm-selective-scan.md) |
| <a name="hadamard-transform"></a>[Hadamard Transform](docs/challenges/hadamard-transform.md) | [Speculative Decoding Verification](docs/challenges/speculative-decoding-verification.md) |
| [INT4 Weight-Only Quantized MatMul](docs/challenges/int4-weight-only-quantized-matmul.md) | [Adder Transformer Inference](docs/challenges/adder-transformer-inference.md) |
| [Matrix Power](docs/challenges/matrix-power.md) | [INT8 KV-Cache Attention](docs/challenges/int8-kv-cache-attention.md) |
| [Multi-LoRA Batched Linear](docs/challenges/multi-lora-batched-linear.md) | [Split-KV Attention Reduction](docs/challenges/split-kv-attention-reduction.md) |
| [Subarray Sum](docs/challenges/subarray-sum.md) | [SwiGLU MLP Block](docs/challenges/swiglu-mlp-block.md) |

| 归约、扫描与选择 | 空间算子与邻域计算 |
| --- | --- |
| <a name="reduction"></a>[Reduction](docs/challenges/reduction.md) | [2D Convolution](docs/challenges/2d-convolution.md) |
| <a name="count-array-element"></a>[Count Array Element](docs/challenges/count-array-element.md) | [3D Convolution](docs/challenges/3d-convolution.md) |
| <a name="count-2d-array-element"></a>[Count 2D Array Element](docs/challenges/count-2d-array-element.md) | [Causal Depthwise Conv1D](docs/challenges/causal-depthwise-conv1d.md) |
| [Histogramming](docs/challenges/histogramming.md) | [2D Max Pooling](docs/challenges/2d-max-pooling.md) |
| [Prefix Sum](docs/challenges/prefix-sum.md) | [Gaussian Blur](docs/challenges/gaussian-blur.md) |
| [Parallel Reverse Scan GAE](docs/challenges/parallel-reverse-scan-gae.md) | [2D Jacobi Stencil](docs/challenges/2d-jacobi-stencil.md) |
| [Stream Compaction](docs/challenges/stream-compaction.md) | [2D Subarray Sum](docs/challenges/2d-subarray-sum.md) |
| <a name="parallel-merge"></a>[Parallel Merge](docs/challenges/parallel-merge.md) | [3D Subarray Sum](docs/challenges/3d-subarray-sum.md) |
| [Max Subarray Sum](docs/challenges/max-subarray-sum.md) | [Nearest Neighbor](docs/challenges/nearest-neighbor.md) |
| [Top-K Selection](docs/challenges/top-k-selection.md) |  |
| [Top-p Sampling](docs/challenges/top-p-sampling.md) |  |
| [Integral Image](docs/challenges/integral-image.md) | |

| 归一化与概率 | 训练与优化 |
| --- | --- |
| <a name="batch-normalization"></a>[Batch Normalization](docs/challenges/batch-normalization.md) | [Ordinary Least Squares](docs/challenges/ordinary-least-squares.md) |
| [Layer Normalization](docs/challenges/layer-normalization.md) | [Muon Optimizer](docs/challenges/muon-optimizer.md) |
| <a name="rms-normalization"></a>[RMS Normalization](docs/challenges/rms-normalization.md) | [Distillation KL Divergence](docs/challenges/distillation-kl-divergence.md) |
| [Fused Residual Add And RMS Norm](docs/challenges/fused-residual-add-and-rms-norm.md) | [PPO Clipped Surrogate Loss](docs/challenges/ppo-clipped-surrogate-loss.md) |
| <a name="softmax"></a>[Softmax](docs/challenges/softmax.md) | [Categorical Cross Entropy Loss](docs/challenges/categorical-cross-entropy-loss.md) |
| [Fused LayerNorm Linear GELU](docs/challenges/fused-layernorm-linear-gelu.md) | |
| [Group Normalization](docs/challenges/group-normalization.md) | |

<a name="困难题"></a>

### 困难题导览

| 注意力与 Transformer | 图、排序与模拟 |
| --- | --- |
| <a name="multi-head-attention"></a>[Multi Head Attention](docs/challenges/multi-head-attention.md) | [Bfs Shortest Path](docs/challenges/bfs-shortest-path.md) |
| [Multi Head Cross Attention](docs/challenges/multi-head-cross-attention.md) | [All Pairs Shortest Paths](docs/challenges/all-pairs-shortest-paths.md) |
| [Causal Self Attention](docs/challenges/causal-self-attention.md) | [Radix Sort](docs/challenges/radix-sort.md) |
| [Sliding Window Self Attention](docs/challenges/sliding-window-self-attention.md) | [Sorting](docs/challenges/sorting.md) |
| [Linear Self Attention](docs/challenges/linear-self-attention.md) | [K Means Clustering](docs/challenges/k-means-clustering.md) |
| <a name="gpt-2-transformer-block"></a>[GPT-2 Transformer Block](docs/challenges/gpt-2-transformer-block.md) | [Multi Agent Simulation](docs/challenges/multi-agent-simulation.md) |
| [Fused RMSNorm and W8A8 Linear](docs/challenges/fused-rmsnorm-and-w8a8-linear.md) | |
| [Llama Transformer Block](docs/challenges/llama-transformer-block.md) | |
| [Fused RoPE Causal Attention](docs/challenges/fused-rope-causal-attention.md) | |
