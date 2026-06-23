# 第七章 LLM 推理基础

> 原课程: CSE 585 Advanced Scalable Systems for Agentic AI, UMich, Winter 2026
> 主讲: Shiqi He (2026-02-10), 改编自 Jae-Won Chung 原始讲义
> 阅读: Orca (OSDI 2022), vLLM (SOSP 2023)
> 中译稿 — 深度系统推理扩展版

**导航**: [上一章: 后训练与推理](ch06_后训练与推理.md) | [下一章: 推理优化进阶](ch08_推理优化进阶.md)

## 一、本章概要

**核心问题**: 大语言模型完成训练后, 如何高效地部署并服务于海量用户请求? 推理服务面临的根本挑战与训练截然不同——训练追求的是在固定计算预算下最小化 loss, 而推理追求的是在**延迟约束**下最大化**吞吐量**。

**动机**: 一次典型的 LLM 推理请求涉及两个截然不同的阶段——**Prefill**(预填充)与 **Decode**(解码)。前者一次性处理全部输入 tokens, 是计算密集型的; 后者逐 token 生成输出, 每次只处理一个新 token, 却是访存密集型的。这两个阶段的行为差异如此巨大, 以至于对 GPU 的利用方式从根本上不同——理解这种差异, 是设计任何高效推理系统的前提。

**三篇核心工作**:
- **KV Cache**: 不是一个"优化技巧", 而是 decoder-only 自回归推理的**逻辑必然**——它消除了 Prefill 阶段已计算过的 tokens 在 Decode 阶段被重复计算的问题。
- **Orca** (Yu et al., OSDI 2022): 提出**迭代级调度**, 允许不同长度的请求在同一批次中共存, 请求可以在迭代边界动态加入和离开批次。这是第一个系统地解决 LLM 推理批处理问题的系统。
- **vLLM** (Kwon et al., SOSP 2023): 提出 **PagedAttention**, 将操作系统的虚拟内存思想引入 KV Cache 管理——以页为单位管理 KV Cache, 通过块表和写时复制消除碎片化和冗余。

**深度推理主线**: 本章将建立从算术强度(Arithmetic Intensity)到 Roofline 模型的分析框架, 严格推导为什么 Prefill 是计算受限 (compute-bound) 而 Decode 是访存受限 (memory-bound) ——这个结论不是直觉猜测, 而是可从 FLOPs 和内存带宽数值中精确计算的。基于这一分析, 我们将理解为什么 Decode 阶段必须通过增大批量来摊销内存访问, 以及为什么 KV Cache 是限制批量的核心瓶颈。

---

## 二、自回归推理: Prefill 与 Decode 的起源

### 2.1 自回归生成的基本流程

LLM 推理的核心机制是**自回归生成** (autoregressive generation)。给定输入序列(prompt), 模型每次生成一个 token, 并将该 token 追加到输入末尾, 重复此过程直到生成结束标记(EOS)或达到最大长度限制。

让我们通过一个具体例子来理解这个过程。假设我们要生成句子 *"This is the best steak I've ever had in my life"*, 并假设 prompt 是前 8 个 tokens: *"This is the best steak I've ever"*。

#### Step 1: Prefill — 处理 prompt (S=8)

输入 8 个 tokens, 经过完整的 LLM 前向传播。以 Llama 风格的 decoder-only 架构为例, 每一层包含:
- **Causal Attention**: 每个 token 只能关注自身及之前的 tokens(因果掩码)
- **Position-wise MLP**: 对每个位置的 hidden state 独立进行相同的变换(因此称为 position-wise)

前向传播后, 最后一个位置的输出经过 LM Head(线性层 + softmax)产生词表上的概率分布。从这个分布中采样得到第一个生成 token——假设是 "had"。

#### Step 2-6: Decode — 逐 token 生成 (S=1 each)

- **"had"**: 将 "had" 追加到序列末尾(S=9), 重新执行完整前向传播, 生成 "in"
- **"in"**: 追加, S=10, 生成 "my"
- **"my"**: 追加, S=11, 生成 "life"
- 依此类推, 直到生成 EOS

**关键观察**: 在 Step 2 中, 当我们用 S=9 的序列重新执行前向传播时, 前 8 个 tokens 的中间激活值(activations)与 Step 1 中**完全相同**。这是因果注意力 (causal attention) 的直接推论: token $$i$$ 的表示只依赖于位置 $$1, 2, \ldots, i$$ 的信息, 而与后续位置无关。因此, 新增的 token "had" 不会改变前面 8 个位置的任何中间表示。

这意味着: **每次 Decode 步骤我们都在重新计算已经计算过的内容**。对于生成长度为 $$N$$ 的序列, 如果不做任何缓存, 总计算量将是:

$$
\text{FLOPs}_{\text{naive}} = \sum_{k=S_{\text{prompt}}}^{S_{\text{prompt}} + N} \text{FLOPs}(k)
$$

其中 $$\text{FLOPs}(k)$$ 是序列长度为 $$k$$ 时的单次前向传播计算量。这个计算量随 $$N^2$$ 增长, 因为 attention 的计算复杂度是 $$O(S^2 \cdot d)$$。

### 2.2 为什么 Prefill 和 Decode 的矩阵乘法形状不同

让我们仔细观察矩阵乘法的维度变化:

**Prefill 阶段** (以 S=8 为例):
- 输入矩阵: `bf16[8, 4096]` —— 8 个 tokens, 每个有 4096 维的 embedding
- MLP 权重: `bf16[4096, 14336]` —— Llama 的中间层维度(实际使用 SwiGLU, 中间维度约为 4 倍 hidden dim)
- MLP 输出: `bf16[8, 4096]`
- Attention 的 QKV 投影: `bf16[8, 4096] × bf16[4096, 4096]` → `bf16[8, 4096]`
- Attention 计算: `Q × K^T = bf16[8, 4096] × bf16[4096, 8]` → `bf16[8, 8]`, 然后 `A × V`

**Decode 阶段** (以 S=1 为例):
- 输入矩阵: `bf16[1, 4096]` —— 只有 1 个新 token
- MLP 权重: `bf16[4096, 14336]`
- MLP 输出: `bf16[1, 4096]`
- Attention 的 QKV 投影: `bf16[1, 4096] × bf16[4096, 4096]` → `bf16[1, 4096]`
- Attention 计算: `Q × K^T = bf16[1, 4096] × bf16[4096, S+1]` → `bf16[1, S+1]`

注意 Decode 阶段 Attention 中的批量维度 = 1(只有一个新 token 的 Query), 但 Key 和 Value 的序列长度是 $$S+1$$(全部已见 tokens)。这就是 KV Cache 发挥作用的地方。

---

## 三、KV Cache: 消除冗余计算

### 3.1 为什么需要 KV Cache

回顾 2.1 节的观察: 新增 token 不会改变之前 tokens 的激活值。这自然引出一个问题: 我们能否避免在每个 Decode 步骤中重新计算所有历史 tokens 的 Key 和 Value?

答案是肯定的——而且这几乎是强制性的。注意力机制的计算可分解为:

$$
\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{Q K^T}{\sqrt{d_k}}\right) V
$$

其中:
- $$Q \in \mathbb{R}^{S_q \times d_k}$$: Query 矩阵(对于 Decode, $$S_q = 1$$)
- $$K \in \mathbb{R}^{S_{kv} \times d_k}$$: Key 矩阵(对 Decode, 需要所有历史 tokens 的 Key)
- $$V \in \mathbb{R}^{S_{kv} \times d_v}$$: Value 矩阵(对 Decode, 需要所有历史 tokens 的 Value)

**因果注意力的关键性质**: 对于 token 位置 $$i$$, 它的 Key 和 Value 向量仅由该位置的 hidden state 决定, 与后续位置无关。因此:
- 在 Prefill 阶段计算所有 prompt tokens 的 K 和 V, 存入 KV Cache
- 在 Decode 阶段, 仅计算新 token 的 Q、K、V, 然后将 $$Q_{\text{new}}$$ 与缓存中的全部 $$K_{\text{cached}}$$ 做注意力计算

这样, 每个 Decode 步骤只需计算 1 个新 token 的前向传播——而非 $$S+1$$ 个 tokens——同时仍然能够正确访问所有历史 tokens 的 Key 和 Value。

**KV Cache 的内存增长公式**:

对于每个 token, KV Cache 的存储量为:

$$
\text{KV Cache per token} = 2 \times n_{\text{layers}} \times n_{\text{kv\_heads}} \times d_{\text{head}} \times \text{bytes\_per\_elem}
$$

其中 $$2$$ 表示 Key 和 Value 两组张量, $$\text{bytes\_per\_elem} = 2$$ (bf16 精度)。

对于一批 $$B$$ 个请求, 每个请求平均有 $$S$$ 个 tokens 时, 总 KV Cache 为:

$$
\text{KV Cache}_{\text{total}} = B \times S \times 2 \times n_{\text{layers}} \times n_{\text{kv\_heads}} \times d_{\text{head}} \times 2
$$

更重要的是, 随着每个 Decode 步骤的推进, 每个请求的序列长度 $$S$$ 线性增长, 因此 **KV Cache 在推理过程中持续增长**。

### 3.2 Llama-70B 的 KV Cache 内存分析

让我们以 **Llama 3.1 70B** 为例进行具体数值计算。Llama 3.1 70B 的关键参数:
- $$n_{\text{layers}} = 80$$
- $$n_{\text{kv\_heads}} = 8$$(使用分组查询注意力 GQA, KV heads 仅为 Query heads 的 1/8)
- $$d_{\text{head}} = 128$$
- $$d_{\text{model}} = 8192$$
- bf16 精度: $$\text{bytes\_per\_elem} = 2$$

**单个 token 的 KV Cache**:

$$
\begin{aligned}
\text{KV Cache}_{\text{per token}} &= 2 \times 80 \times 8 \times 128 \times 2 \\
&= 320 \text{ KiB}
\end{aligned}
$$

**4096 tokens 的 KV Cache**(相当于一个长 prompt + 生成的输出):

$$
\begin{aligned}
\text{KV Cache}_{4096} &= 4096 \times 320 \text{ KiB} \\
&= 1.25 \text{ GiB}
\end{aligned}
$$

对比不同规模的 Llama 3.1 模型:

| 模型 | 层数 | KV Heads | d_head | Per-token KV | 4096 tokens 的 KV |
|:---|:---:|:---:|:---:|:---:|:---:|
| Llama 3.1 8B | 32 | 8 | 128 | 128 KiB | 0.50 GiB |
| Llama 3.1 70B | 80 | 8 | 128 | 320 KiB | 1.25 GiB |
| Llama 3.1 405B | 126 | 8 | 128 | 504 KiB | 1.97 GiB |

### 3.3 为什么 KV Cache 是推理系统的核心瓶颈

从上述计算中, 我们得到一个令人警醒的结论: **对单个请求而言, 1.25 GiB 的 KV Cache 看似不大。但当同时服务 100 个请求时, 这就是 125 GiB 的 GPU 显存——超出了单个 H100(80 GB HBM3)或 H200(141 GB HBM3e)的容量。**

更糟糕的是, 传统系统在为每个请求预分配 KV Cache 时必须指定一个最大长度(通常为 2048 或 4096 tokens)。这些预分配的内存在整个请求生命周期中都被占用, 即使实际生成的输出远少于最大长度。这种**内部碎片化**是传统推理系统内存利用率低下的直接原因。

KV Cache 的瓶颈地位还体现在它与 Decode 阶段访存受限特性的相互作用上。Decode 阶段需要更大的批量来摊销内存访问——但更大的批量意味着更多的 KV Cache, 很快耗尽 GPU 显存。这个矛盾是推理系统设计中最核心的张力。

---

## 四、性能指标体系

### 4.1 面向用户的延迟指标

推理系统需要同时满足两类目标: **面向用户的延迟**和 **面向服务提供商的吞吐量**。

**Time To First Token (TTFT)**:

$$
TTFT = T_s + T_p
$$

即用户发出请求到收到第一个生成 token 的时间。其中 $$T_s$$ 是调度延迟(scheduling delay), $$T_p$$ 是 Prefill 延迟。TTFT + 排队延迟(queuing delay)构成了用户感知的等待时间。

对于交互式应用(如聊天), TTFT 应控制在数百毫秒以内。如果用户输入一个 prompt 后需要等待数秒才能看到第一个字, 体验将大幅下降。

**Time Per Output Token (TPOT)**:

$$
TPOT = \frac{T_d}{N_d}
$$

即 Decode 阶段生成每个 token 的平均时间。$$T_d$$ 是 Decode 阶段的总时间, $$N_d$$ 是生成的 token 数。

**Time Between Tokens (TBT)**:

$$
TBT = [T_d^1, T_d^2, \ldots, T_d^i, \ldots]
$$

即每个生成 token 之间的时间间隔序列。注意 TPOT 是 TBT 的平均值, 但仅仅看平均值是不够的: TBT 的方差(尤其尾部延迟, tail latency)对用户体验影响极大。如果大部分 tokens 生成很快但偶尔有一个 token 耗时数秒, 用户会感知到明显的"卡顿"(stutter)。

**Time To Last Token (TTLT)**:

$$
TTLT = T_s + T_p + T_d
$$

即从请求到达到最后一个 token 生成的完整端到端延迟。

### 4.2 延迟的SLA与人类阅读速度

对于面向用户的交互场景, 业界有一条经验法则: **6 tokens/秒**约等于人类的舒适阅读速度。这意味着 TPOT 在 150-200ms 之内即可保证流畅的用户体验——不需要无限快, 但需要稳定。

### 4.3 吞吐量

除了延迟, 推理系统的另一核心指标是**吞吐量**:

$$
\text{Throughput} = \frac{\text{reqs}}{\text{s}}
$$

即系统每秒能完成的请求数。

**延迟与吞吐量的张力**: 这两个目标通常相互矛盾。增大批量(batch size)可以提升 GPU 利用率和吞吐量, 但也会增加单个请求在批次中的等待时间, 从而增加延迟。推理系统的设计本质上是**在延迟约束下最大化吞吐量**。

---

## 五、算术强度与 Roofline 分析

### 5.1 系统分析框架: 计算量 vs. 访存量

要理解为什么 Prefill 和 Decode 对 GPU 的利用方式截然不同, 我们需要一个系统的分析框架。考虑 Position-wise MLP 中的矩阵乘法:

$$
\text{Output} = \text{Input} \times \text{Weight}
$$

其中 $$\text{Input} \in \mathbb{R}^{B \times D}$$, $$\text{Weight} \in \mathbb{R}^{D \times F}$$, $$\text{Output} \in \mathbb{R}^{B \times F}$$。
- $$B$$: 批量大小(总 token 数)
- $$D$$: 输入/隐藏维度
- $$F$$: MLP 中间维度(F 通常 $$= 4D$$ 或类似值)

**计算量(FLOPs)**:

一个矩阵乘法的 FLOPs 为 $$2BDF$$(每对输入-权重的乘加算作 2 FLOPs)。以 $$B=128, D=4096, F=16384$$ 为例:

$$
\text{FLOPs} = 2 \times 128 \times 4096 \times 16384 \approx 1.6 \times 10^{10} \text{ FLOPs} = 16 \text{ GFLOPs}
$$

**访存量(Bytes)**:

从 HBM 读取的数据:
- Input: $$2BD = 2 \times 128 \times 4096 = 1 \text{ MB}$$ (bf16)
- Weight: $$2DF = 2 \times 4096 \times 16384 = 128 \text{ MB}$$ (bf16)
- Output: $$2BF = 2 \times 128 \times 16384 = 4 \text{ MB}$$ (bf16)

总计约 $$0.13 \times 10^9 \text{ Bytes} = 130 \text{ MB}$$。

### 5.2 算术强度 (Arithmetic Intensity)

**定义**: 算术强度 = 计算量 / 访存量 (FLOPs / Byte)。

它是用来判断一个操作是受计算限制还是受访存限制的关键指标。

对于上述矩阵乘法:

$$
\text{Arithmetic Intensity} = \frac{2BDF}{2BD + 2DF + 2BF}
$$

当 $$B \ll D, F$$ 时, 权重加载主导访存量, 算术强度近似于:

$$
AI \approx \frac{2BDF}{2DF} = B
$$

以 $$B=128$$ 为例, 精确计算:

$$
AI = \frac{2 \times 128 \times 4096 \times 16384}{2 \times 128 \times 4096 + 2 \times 4096 \times 16384 + 2 \times 128 \times 16384} = \frac{16 \times 10^9}{1.3 \times 10^8} \approx 123 \text{ FLOPs/Byte}
$$

近似值为 $$B = 128$$, 与精确值非常接近。

### 5.3 Roofline 模型

Roofline 模型将硬件的能力表示为算术强度的函数:

- **斜率上升区域**(Memory-Bound): 当算术强度低于硬件比值时, 性能受限于内存带宽。
- **水平平台区域**(Compute-Bound): 当算术强度高于硬件比值时, 性能受限于计算吞吐量。

硬件的**临界算术强度**(Ridge Point)为:

$$
AI_{\text{ridge}} = \frac{\text{Peak Compute Throughput}}{\text{Peak Memory Bandwidth}}
$$

对于 NVIDIA H100 (bf16 张量核心):

$$
AI_{\text{ridge}} = \frac{989.5 \times 10^{12} \text{ FLOPs/s}}{3.35 \times 10^{12} \text{ Bytes/s}} = 295 \text{ FLOPs/Byte}
$$

(注意: H100 的 bf16 峰值算力是 1979 TFLOPs/s, 但实际可用约为 50%, 即 989.5 TFLOPs/s。不同精度、稀疏操作、以及具体的矩阵形状会影响可达的峰值。)

### 5.4 深度推理: 为什么 Prefill 是 Compute-Bound、Decode 是 Memory-Bound

现在我们可以给出精确的分析。

**Prefill 阶段**:

回忆 Prefill 阶段的批量维度 $$B$$ 等于所有输入 tokens 的总数。对于一个有 295 个 prompt tokens 的请求, $$B = 295$$。此时算术强度:

$$
AI_{\text{prefill}} \approx B = 295 \text{ FLOPs/Byte}
$$

与 H100 的临界算术强度 295 非常接近——这意味着 Prefill 已经接近甚至进入计算受限区域。实践中, Prefill 的批量通常来自单个请求的输入 tokens, 而现代 LLM 的 prompt 长度常在数百至数千 tokens(甚至上百 K), 因此 Prefill **几乎总是计算受限**。

**数值直觉**: 单个请求的 295 个输入 tokens 就足以让 GPU 从访存受限转变为计算受限。这意味着**要优化 Prefill, 应该关注 GPU 的计算效率——充分利用 Tensor Core、减少低效的 kernel launch 开销等**。

**Decode 阶段**:

Decode 阶段的批量维度 $$B$$ 等于同时处理的请求数(因为每个请求只生成 1 个新 token)。要进入计算受限区域, 需要:

$$
B > AI_{\text{ridge}} = 295
$$

即**需要同时运行约 295 个并发的 Decode 请求**, GPU 才能达到计算受限。但在实际系统中, 同时维持 295 个活跃请求面临两个障碍:
1. **KV Cache 容量**: 每个请求的 KV Cache 持续增长(见 3.2 节)。100 个请求各 4096 tokens 的 KV Cache 需 125 GiB, 已超 H100 的 80 GB 显存。
2. **请求到达的不确定性**: 请求到达是随机的, 不一定总有足够多的并发请求来填充批次。

因此, **Decode 几乎总是访存受限**。这意味着 GPU 的大量计算单元处于闲置状态, 瓶颈在于从 HBM 读取权重和 KV Cache 的速度。

**系统设计的核心推论**:

| 特性 | Prefill | Decode |
|:---|:---|:---|
| 批量维度 B | 所有请求的输入 token 总数 | 并发请求数 |
| 典型算术强度 | 高(接近或超过 Ridge Point) | 低(远低于 Ridge Point) |
| 瓶颈类型 | Compute-Bound | Memory-Bound |
| 优化策略 | 提升计算效率(Tensor Core, kernel fusion) | 增大批量或减少访存(量化, KV Cache 压缩) |
| 并行化选择 | 张量并行(TP)可能有益 | 增大批量是关键, 受 KV Cache 限制 |

**关于并行化的补充**: 在推理中,
- **数据并行 (DP)**: 部署更多推理副本——简单但无法减少单个请求的延迟。
- **张量并行 (TP)**: 将模型切分到多 GPU, 可以加速单个请求。但通信可能成为新瓶颈, 尤其当批量较小时(Decode 阶段)通信开销相对于计算的比例更大。
- **流水线并行 (PP)**: 对于推理而言, token 级别的生成和解码长度不确定使得流水线调度异常复杂, 不常用。

---

## 六、Orca: 迭代级调度与选择性批处理

### 6.1 问题: 为什么 LLM 推理的批处理不平凡

在传统深度学习推理中, 批处理是"无脑优化": 所有请求的输入形状相同, 模型参数加载一次, 然后批量计算。但对于 LLM 推理:

1. **输入长度不同**: 不同用户发送的 prompt 长度差异巨大(从一句话到整篇论文)。
2. **输出长度不同**: 生成的长度不可预测——有人获得一个词就满意了, 有人需要生成一整段代码。
3. **请求可能在任意时刻到达和完成**: 不像训练中每个 batch 同步开始同步结束。

如果使用传统的静态批处理(所有请求同时开始、同时结束), 会遭遇严重的"straggler"问题: 批次中生成最短的请求已经完成, 却必须等待生成最长的请求; 同时, 新到达的请求必须等待当前批次完全结束后才能加入。

### 6.2 Orca 的核心思想: 迭代级调度

Orca 的关键洞察是: **LLM 推理可以在每次迭代(即每轮 Decode)的边界进行调度决策**。

具体来说, Orca 的调度流程:

1. **每个 Decode 迭代运行一次**前向传播。
2. 迭代完成后, **检查每个请求**: 是否已生成 EOS 或达到最大长度?
   - 已完成的请求**退出**批次, 释放其 KV Cache。
   - 未完成的请求**保留**在批次中, 继续参与下一轮迭代。
3. **检查等待队列**: 是否有新到达的请求等待处理?
   - 如果有空闲槽位(即批次有空位), 新请求可以在下一轮迭代时**加入**。
4. 回到步骤 1。

这种方案称为**选择性批处理(Selective Batching)**或**连续批处理(Continuous Batching)**。

### 6.3 如何批处理不同长度的序列

对于 **Position-wise MLP**: 由于 MLP 是逐位置(position-wise)操作的, 不同长度的序列可以直接将 tokens 展平(flatten)到批量维度。例如三个请求的输入长度分别为 3, 4, 5, 则展平后的批量维度 $$B = 12$$。

对于 **Causal Attention**: 不同长度的序列不能简单展平——因为每个序列的注意力只在该序列内部进行。Orca 利用 GPU 的并行性, **在每个序列内部独立执行注意力操作**, 并行调度这些独立的注意力核。

### 6.4 系统的收益

与传统静态批处理相比, Orca 的优势:
- **更高的 GPU 利用率**: 请求完成即退出, 新请求可立即加入, 减少了 GPU 空闲的"气泡"(bubble)。
- **更低的排队延迟**: 请求不需要等待当前批次完成。
- **更高的吞吐量**: 通过持续填充批次, 维持高批量水平。

实验数据显示, Orca 在 NVIDIA A100-40GB 上以数十的批量运行, 相比于静态批处理的基线, 吞吐量获得了数量级的提升。

---

## 七、vLLM: PagedAttention — KV Cache 的虚拟内存

### 7.1 问题: KV Cache 的内存碎片化

回顾 3.3 节的讨论: KV Cache 是限制 Decode 批量的首要因素。更具体地说, 问题不仅仅是 KV Cache 总量大, 还在于**分配方式导致的严重碎片化**。

在传统实现中, 每个请求的 KV Cache 被分配为**连续的内存块**, 大小等于 `max_seq_len × per_token_kv_size`。这导致两种浪费:

**内部碎片化(Internal Fragmentation)**: 预分配了最大长度的空间, 但实际生成的 tokens 远少于最大值。例如为一个可能生成 2048 tokens 的请求预分配了 2048 个槽位, 但它只生成了 48 个 tokens 就结束了——2048 - 48 = 2000 个槽位白白占用。

**外部碎片化(External Fragmentation)**: 不同请求完成和到达的时间不同, 连续内存块的分配和释放产生不可用的小间隙, 类似于 C 语言中 `malloc` 和 `free` 导致的堆碎片。

**保留内存(Reserved Memory)**: 预分配的内存在整个请求生命周期中都被占用, 即使大部分槽位尚未被写入。

### 7.2 PagedAttention 的设计: 让 KV Cache 像虚拟内存一样工作

vLLM 的核心洞察是: **KV Cache 管理的问题在操作系统领域早已被解决——通过虚拟内存和分页(paging)**。

**PagedAttention** 将每个请求的 KV Cache 划分为固定大小的**块(block)**, 每个块存储固定数量 tokens 的 Key 和 Value(例如一个块 = 16 tokens)。这些块不需要在物理上连续——就像操作系统将一个进程的虚拟地址空间映射到分散的物理页帧一样。

**块表(Block Table)**: 每个请求维护一个块表, 记录该请求的逻辑 token 位置到物理 KV Cache 块的映射:

```
逻辑 token 位置 0-15  → 物理块 #3
逻辑 token 位置 16-31 → 物理块 #7
逻辑 token 位置 32-47 → 物理块 #12
...
```

当请求生成新 token 时:
- 如果当前块未满: 直接将 KV 值写入当前块的下一位置。
- 如果当前块已满: 从空闲块池中分配一个新块, 更新块表。

### 7.3 为什么分页消除了碎片化

**消除内部碎片**: 因为按需分配块, 请求只需为其实际生成的 tokens 付费——而不是预分配的最大长度。一个只生成了 48 tokens 的请求消耗 3 个块(而非 128 个块), 节省了 $$125 / 128 \approx 97.7\%$$ 的内存。

**消除外部碎片**: 因为所有块大小相同, 任何空闲块都可以分配给任何请求。这与操作系统中固定大小页帧消除外部碎片的原理完全相同。

**消除保留内存浪费**: 只有在 tokens 实际生成时对应的块才被分配, 不存在预留给未来的空槽位。

### 7.4 写时复制 (Copy-on-Write)

vLLM 的另一个关键优化是**写时复制**。在许多应用场景中(如并行采样、束搜索 beam search), 一个请求可能需要从同一个前缀派生出多个分支。例如:
- 从一个共享的 prompt 生成多个不同的候选回复(parallel sampling)
- 束搜索中多个束共享同一前缀

在这种情况下, 这些分支的前缀的 KV Cache 是完全相同的。PagedAttention 利用写时复制: 多个逻辑序列共享同一组物理块来存储共享前缀的 KV Cache, 只有当某一分支需要修改(写入)一个块时, 才复制该块。这类似于 `fork()` 系统调用中父子进程共享内存页的机制。

### 7.5 系统效果

vLLM 在吞吐量方面大幅超越基线系统。在 2023 年的原始论文中, vLLM 在相同的延迟约束下实现了 2-4 倍的吞吐量提升。这一提升的关键在于:
- **更大的有效批量**: 通过消除碎片化, 相同显存可以容纳更多并发请求——这意味着 Decode 阶段的批量更大, GPU 利用率更高。
- **更低的内存浪费**: 按需分配 + 写时复制大幅度降低了 KV Cache 的总内存占用量。

vLLM 的设计理念后来被几乎所有主流 LLM 推理框架采纳(SGLang、TensorRT-LLM、LMDeploy 等), 成为 LLM 推理系统的标准组件。

---

## 八、LLM 推理系统评估方法论

### 8.1 评估的复杂性

LLM 推理系统领域发展极快(几乎每周都有新工作发布), 但评估方法论的滞后导致了很多论文间的不可比性。CSE 585 的课程特别强调了以下几点评估陷阱:

### 8.2 实现公平性 (Implementation Fairness)

不同系统的基线实现质量差异巨大。如果一个论文的"基线"使用的是未经优化的朴素实现, 而提出方法使用了精心调优的内核, 那么报告的提升大部分来自实现质量差异, 而非算法创新。

**教训**: 当看到两个系统比较时, 关注是否有 microbenchmark 或 ablation study 来隔离算法收益和实现差异。

### 8.3 参数调优 (Parameter Tuning)

推理系统有大量配置参数(最大批次大小、块大小、调度策略参数等)。一个性能关键的参数未调优, 很容易使基线的性能下降 30-50%。

**教训**: 检查论文是否记录了所有关键配置参数, 是否对基线进行了公平的参数调优。

### 8.4 工作负载多样性 (Workload Diversity)

在单一数据集或合成 trace 上评估是不够的。真实推理负载具有多样性: 聊天请求(短 prompt, 短回复)、代码补全(中 prompt, 中回复)、文档摘要(长 prompt, 短回复)、创意写作(短 prompt, 长回复)等。不同工作负载对 prompt 长度、输出长度、到达率的分布影响巨大。

**教训**: 检查系统是否在多种应用场景下被评估, 以及结论是否在不同负载分布下一致。

### 8.5 性能分布而非单一均值

仅报告平均延迟或吞吐量会掩盖关键信息。**真实用户感知的是尾部延迟(tail latency)**, 而非平均值。一个系统可能平均 TPOT 为 50ms, 但 P99 尾延迟为 2 秒, 这意味着 1% 的用户体验极差。

**教训**: 优秀的评估应呈现完整的延迟分布(CDF 图, 或至少 P50 / P90 / P99 / P99.9 分位数), 而非仅报告平均值。

### 8.6 推测解码 (Speculative Decoding) 的评估陷阱

推测解码是一种加速 Decode 的技术: 用一个小型"草稿模型"(draft model)快速预测多个候选 tokens, 然后让大模型一次性验证这些 tokens。如果验证通过, 一次前向传播即可生成多个 tokens。

这给评估带来了新的复杂性:
- **TBT 变得误导**: 失败验证导致仅生成 1 个 token(延迟高), 成功验证一次性生成多个 tokens(延迟低), 因此 TBT 分布高度双峰。
- **TPOT 可能矛盾**: 某个系统平均 TPOT 低, 但原因可能是验证成功率, 与底层系统效率无关。
- **TTFT 受负面影响**: 运行草稿模型增加了 Prefill/Decode 之外的额外计算。

### 8.7 指标选择的思考

一个好的评估应该:
1. 选择的指标被广泛理解和使用;
2. 如果引入新指标, 解释其与用户感知体验的关系;
3. 不要过度依赖归一化指标(Normalized Latency, TPOT), 同时也要检查原始性能特征(调度延迟 $$T_s$$、TBT 方差等), 归一化可能掩盖关键的用户体验问题。

---

## 九、总结与展望

### 9.1 本章核心要点

1. **自回归推理的两阶段**: Prefill(一次性处理所有输入 tokens, 计算受限)和 Decode(逐 token 生成, 访存受限)构成了 LLM 推理的基本节奏。两阶段的性能特性截然不同, 决定了优化策略的根本差异。

2. **KV Cache 是推理系统的核心数据结构**: 它消除了 Prefill 已完成 tokens 的重复计算, 但其内存占用量 $$O(B \times L \times n_{\text{layers}} \times n_{\text{kv\_heads}} \times d_{\text{head}})$$ 随序列长度和并发数线性增长, 成为限制批量的首要瓶颈。

3. **算术强度分析提供了严格的推理框架**: 通过计算 FLOPs 和访存量的比值, 我们可以精确判断一个操作为何是计算受限或访存受限, 从而选择正确的优化方向。Decode 阶段的低算术强度意味着唯一的出路是增大批量或减少访存。

4. **Orca 和 vLLM 代表了两代推理系统的范式**: Orca 通过迭代级调度解决了动态请求的批处理问题; vLLM 通过 PagedAttention 将虚拟内存的思想引入 KV Cache 管理, 解决了内存碎片化问题。这两项工作共同奠定了现代 LLM 推理系统的基础。

### 9.2 后续方向

本章聚焦于推理系统的**基础机制**。在后续章节中, 我们将探讨更高级的推理优化, 包括:
- **异构工作负载管理**: 如何处理 Prefill 和 Decode 在同一 GPU 上的资源争抢？
- **解耦式推理(Disaggregation)**: 将 Prefill 和 Decode 分到不同的 GPU 甚至不同的机器上执行。
- **量化与压缩**: 如何通过 INT4/INT8 量化降低权重和 KV Cache 的内存占用？
- **推测解码的高级形式**: 多草稿模型、树状验证等。
- **长上下文推理**: 当序列长度扩展到 128K、1M tokens 时, KV Cache 如何不爆炸？

---

**参考阅读**:

- *Orca: A Distributed Serving System for Transformer-Based Generative Models* (Yu et al., OSDI 2022)
- *vLLM: Efficient Memory Management for Large Language Model Serving with PagedAttention* (Kwon et al., SOSP 2023)
- *How to Scale Your Model* (Google DeepMind, 2024) — 关于算术强度和 Roofline 模型的优秀参考
- *The Ultra-Scale Playbook* (Hugging Face, 2024) — GPU 集群上训练和推理的系统性指南

---

---
<!-- chapter-nav -->
<div style="display:flex; justify-content:space-between; align-items:center; padding:1em 0;">
  <div><a href="ch06_后训练与推理.md">← ch06_后训练与推理</a></div>
  <div><a href="index.md">↑ 目录</a></div>
  <div><a href="ch08_推理分离与调度.md">ch08_推理分离与调度 →</a></div>
</div>
