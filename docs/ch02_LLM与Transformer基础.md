layout: default
title: 第2章 LLM与Transformer基础
prev: ch01_大规模语言模型导论.md
next: ch03_分布式训练基础.md
---

# 第2章 LLM与Transformer基础

> 译自 CSE 585 Advanced Scalable Systems for Agentic AI, Jan 15 2026 讲义 (Shiqi He, Jae-Won Chung)，并加以扩展。
> 本章覆盖 Transformer 架构、大规模语言模型核心概念、缩放定律、混合专家模型与 AI Agent 架构基础。

---

## 2.1 从 Transformer 到 LLM：范式转移

### 2.1.1 我们如何走到今天？

2017 年，Google 的研究者在论文《Attention is All You Need》中提出了 Transformer 模型。这篇论文的标题本身就是一个宣言："注意力就是你所需要的全部"。在这之前，序列建模（尤其是机器翻译）的主流架构是带有注意力机制的循环神经网络（RNN）或长短期记忆网络（LSTM），以及卷积序列模型。Transformer 完全抛弃了循环结构，仅依赖自注意力机制来捕捉序列中任意两个位置之间的依赖关系。

这个看似激进的架构选择被证明是变革性的。Transformer 不仅克服了 RNN 无法并行计算序列的致命缺陷，还为模型规模的无限制扩展打开了大门——因为没有循环连接，整个序列可以同时处理，这使得在 GPU/TPU 上高效训练成为可能。

### 2.1.2 GPT：生成式预训练的诞生

2018 年，OpenAI 发布了 GPT-1（Generative Pre-trained Transformer），提出了一种全新的范式：

1. **预训练（Pre-training）**：在一个大规模无标注文本语料上进行自监督训练——让模型预测下一个 token；
2. **微调（Fine-tuning）**：在特定任务的小规模标注数据集上对模型进行微调。

传统方法需要为每个下游任务构造庞大的标注数据集并从头训练模型。GPT 范式意味着"预训练一次，复用于多个下游任务"。这一思想在 NLP 领域引发了多米诺效应。

GPT-1 拥有 1.17 亿参数，在约 5GB 文本上训练。它使用 **decoder-only** 架构——只保留了 Transformer 的解码器部分。这是一个关键的架构选择，其优势包括：

- **多轮生成**：自回归生成天然支持多轮对话；
- **下一 token 预测**：训练目标极其简单且自监督——不需要人工标注；
- **简单且更经济**：相比 encoder-decoder 结构，decoder-only 的参数利用效率更高；
- **更好的规模扩展性**：实践中，decoder-only 模型在参数扩展时表现出的性能提升更稳定。

当然，encoder-decoder 结构仍有其优势——尤其是在需要双向上下文理解的长文本理解任务中（如 T5 系列模型）。

### 2.1.3 从 GPT-1 到 ChatGPT：一条演化之路

| 模型 | 年份 | 参数规模 | 关键创新 |
|------|------|----------|----------|
| GPT-1 | 2018 | 117M | 预训练+微调范式 |
| GPT-2 | 2019 | 1.5B | 规模扩大12.8倍，零样本能力初现 |
| GPT-3 | 2020 | 175B | Few-shot prompting，不再需要微调 |
| InstructGPT | 2022 | 175B | RLHF 对齐，遵循指令 |
| ChatGPT | 2022 | - | 对话格式化，大规模部署 |
| GPT-4 | 2023 | 未公开 | 多模态，更强的推理能力 |

GPT-2 在参数规模（1.5B）和数据量（40GB 互联网文本）上分别扩展了 12.8 倍和 8 倍，展现出令人瞩目的零样本（zero-shot）能力——模型在没有见过特定任务训练样本的情况下也能完成任务。这引发了 OpenAI 对安全性的审慎考量，一度采取闭源策略。

GPT-3 进一步将参数扩展到 1750 亿，并引入了 **上下文学习（in-context learning）** 范式：不需要微调，只需在 prompt 中放入少量示例（few-shot），模型就能理解任务并生成合理的输出。这本是一次范式变革——从"预训练+微调"走向"预训练+提示工程"。

---

## 2.2 Transformer 架构深度解析

本节对 Transformer 的核心组件进行系统性的技术拆解，并深入分析其计算与内存特性。

### 2.2.1 整体流程：从文本到预测

Transformer 处理文本的流水线分为三步：

**步骤一：Tokenization（分词）**

将原始文本切分为词元（token）序列。例如：

$$
\text{"That's impossible"} \xrightarrow{\text{Tokenizer}} [\text{That}, \text{'s}, \text{impossible}]
$$

每个 token 被映射为词表中的唯一整数 ID：

$$
[\text{That}, \text{'s}, \text{impossible}] \rightarrow [1983, 122, 51293]
$$

现代 LLM 使用的分词方法包括 BPE（Byte-Pair Encoding，GPT 系列）和 SentencePiece（LLaMA 系列）。好的分词策略需要在词表大小（影响嵌入矩阵参数量）和 token 语义完整性之间取得平衡。

**步骤二：Embedding（嵌入）**

整数 token ID 通过嵌入矩阵 $$W_e \in \mathbb{R}^{|V| \times d}$$ 映射为稠密向量，其中 $$|V|$$ 是词表大小，$$d$$ 是模型维度。每个 token 变为一个 $$d$$ 维向量：

$$
[1983, 122, 51293] \xrightarrow{\text{Embed}} \begin{bmatrix} 0.12 & -1.42 & \dots & 0.98 \\ -0.07 & 0.23 & \dots & -1.33 \\ 1.10 & -0.41 & \dots & 0.61 \end{bmatrix} \in \mathbb{R}^{3 \times d}
$$

**步骤三：Transformer 前向传播**

Token 嵌入经过若干层 Transformer block 的处理。每个 block 包含：
- 多头自注意力（Multi-Head Self-Attention）层
- 残差连接（Residual Connection）和层归一化（Layer Normalization）
- 位置逐元素的前馈网络（Feed-Forward Network, FFN）

最后，输出嵌入通过线性投影层映射回词表空间，经 softmax 得到下一个 token 的概率分布。

### 2.2.2 自注意力机制（Self-Attention）

自注意力是 Transformer 的核心创新。其基本思想是：序列中的每个 token 都通过"查询"其他所有 token，得到一个重要性加权和。

**数学形式**

对于输入序列 $$X \in \mathbb{R}^{n \times d}$$（$$n$$ 为序列长度，$$d$$ 为隐藏维度），首先通过三个可学习的投影矩阵生成查询（Query）、键（Key）和值（Value）：

$$
Q = XW_Q, \quad K = XW_K, \quad V = XW_V
$$

其中 $$W_Q, W_K, W_V \in \mathbb{R}^{d \times d_k}$$。然后计算注意力分数：

$$
\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V
$$

**关键设计点**：

- **缩放因子 $$\frac{1}{\sqrt{d_k}}$$**：当 $$d_k$$ 较大时，点积 $$QK^T$$ 的值会很大，导致 softmax 进入梯度极小的饱和区。除以 $$\sqrt{d_k}$$ 保持了梯度稳定性。
- **注意力矩阵**：$$A = \text{softmax}(\frac{QK^T}{\sqrt{d_k}}) \in \mathbb{R}^{n \times n}$$，其第 $$i$$ 行是 token $$i$$ 对所有 token 的注意力权重分布。

**计算与内存分析**

注意力机制的计算复杂度为 $$O(n^2 d)$$，内存需求为 $$O(n^2)$$（存储注意力矩阵）。这是 LLM 推理中最大的瓶颈之一：

- 对于序列长度 $$n = 2048$$，注意力矩阵大小为 $$2048^2 \approx 4.2\text{M}$$ 个元素（半精度下约 8.4MB）；
- 对于 $$n = 128K$$（如 GPT-4 Turbo），注意力矩阵达到 $$128K^2 \approx 1.64 \times 10^{10}$$ 个元素，半精度下约 32.8GB——单层注意力矩阵就已超出单块 H100 的显存。

因此，长上下文的注意力计算是系统优化的核心战场，催生了 FlashAttention（利用分块和重计算减少 HBM 访问）、Ring Attention（跨设备分布式注意力）等技术。

### 2.2.3 注意力类型：因果注意力 vs 双向注意力

Transformer 中有两种注意力模式：

**因果注意力（Causal Attention / Decoder）**

Token $$i$$ 只能关注位置 $$j \leq i$$（包括自身）的 token。实现方式是在 softmax 前对 $$j > i$$ 的位置施加 $$-\infty$$ 的 mask：

$$
\text{CausalAttn}(Q, K, V)_i = \text{softmax}\left(\frac{Q_i K_{\leq i}^T}{\sqrt{d_k}}\right) V_{\leq i}
$$

这保证了自回归生成的因果性——未来的 token 不会泄露给当前预测。

**双向注意力（Bidirectional Attention / Encoder）**

Token $$i$$ 可以关注序列中的所有 token（包括位置 $$j > i$$ 的未来 token）。常用于 encoder 或需要双向理解的任务（如翻译中的源语言编码）。

**为什么 decoder-only 最终胜出？**

这是一个值得深入思考的架构选择问题。Decoder-only 的主导地位并非因为它在所有维度上绝对优越，而是其特性与 LLM 时代的核心需求高度契合：

1. **训练目标统一**：下一 token 预测作为唯一的训练目标，简洁且自监督。Encoder-decoder 需要设计不同的训练目标或添加额外的 encoder 预训练任务。
2. **参数利用效率**：在 encoder-decoder 中，encoder 和 decoder 各持有一份参数，encoder 的参数在自回归解码时不直接参与生成。Decoder-only 的所有参数都参与每一次前向传播。
3. **规模扩展的平滑性**：实践中发现，decoder-only 模型在扩展参数和数据时表现出更可预测的性能提升（见 2.5 节缩放定律），而 encoder-decoder 模型的扩展曲线有时会出现波动。
4. **In-context learning 的优势**：decoder-only 的统一序列表示天然支持灵活的前缀（prefix）填充——所有上下文（指令、示例、查询）都以统一的 token 序列呈现。这在 encoder-decoder 中需要更复杂的处理（encoder 处理源、decoder 处理目标）。
5. **工程简洁性**：Decoder-only 的代码实现更简单，分布式训练时只需要对一种架构做优化。

### 2.2.4 多头注意力（Multi-Head Attention）

单一注意力函数可能只捕捉一种类型的依赖关系。多头注意力将 $$Q, K, V$$ 投影到 $$h$$ 个不同的子空间，在每个子空间中独立计算注意力，最后拼接结果：

$$
\text{MultiHead}(Q, K, V) = \text{Concat}(\text{head}_1, \dots, \text{head}_h)W_O
$$

$$
\text{head}_i = \text{Attention}(QW_Q^i, KW_K^i, VW_V^i)
$$

其中投影矩阵维度为 $$W_Q^i, W_K^i, W_V^i \in \mathbb{R}^{d \times d_h}$$，通常 $$d_h = d/h$$。输出投影 $$W_O \in \mathbb{R}^{d \times d}$$ 将拼接结果投影回原始维度。

**多头注意力的意义**：

- **多样性**：不同头可以学习不同的注意力模式——例如一个头关注句法结构，另一个头关注语义关联；
- **并行性**：每个头的计算完全独立，可以在 GPU 上并行执行；
- **表达能力**：多头机制类似于卷积网络中的多通道，增加了模型的表示容量。

### 2.2.5 位置编码（Positional Encoding）

注意力机制本身是位置不变的（permutation-invariant）——如果不加入位置信息，改变序列中 token 的顺序不会改变注意力输出（除了输出顺序）。因此，Transformer 需要显式注入位置信息。

**原始 Transformer 的正弦位置编码**：

$$
PE_{(pos, 2i)} = \sin\left(\frac{pos}{10000^{2i/d}}\right)
$$

$$
PE_{(pos, 2i+1)} = \cos\left(\frac{pos}{10000^{2i/d}}\right)
$$

其中 $$pos$$ 是位置，$$i$$ 是维度索引。这种设计的巧妙之处在于：位置 $$pos + k$$ 的编码可以通过位置 $$pos$$ 编码的线性变换得到，使得模型更容易学习相对位置关系。

**现代变体**：

- **可学习位置嵌入**：GPT 系列直接将位置编码作为可学习参数；
- **RoPE（Rotary Position Embedding）**：LLaMA 系列使用旋转位置编码，通过对 $$Q$$ 和 $$K$$ 施加旋转矩阵来编码相对位置，在长文本外推方面表现优异；
- **ALiBi（Attention with Linear Biases）**：直接在注意力分数上施加线性偏置，无需显式位置编码，在长度外推方面具有天然优势。

### 2.2.6 前馈网络（Feed-Forward Network, FFN）

每个注意力层之后是一个位置独立的前馈网络（即对每个 token 位置独立应用相同的 MLP）：

$$
\text{FFN}(x) = \text{GELU}(xW_1 + b_1)W_2 + b_2
$$

或使用门控变体（LLaMA 系列使用 SwiGLU）：

$$
\text{FFN}_{\text{SwiGLU}}(x) = (\text{SiLU}(xW_{\text{gate}}) \odot xW_{\text{up}})W_{\text{down}}
$$

FFN 的中间维度通常是 $$d$$ 的 4 倍（如 GPT-3 中 $$d = 12288$$，FFN 中间维度为 $$4 \times 12288 = 49152$$）。这意味着：

- **FFN 占总参数量的约 2/3**：$$2 \times d \times 4d = 8d^2$$ per layer（忽略偏置），而注意力层约为 $$4d^2$$（Q、K、V、O 四个投影矩阵）；
- **FFN 的计算量也占主导**：在短序列场景下尤为明显。

在现代 Transformer 中，每个 block 的完整计算流程为：

$$
\begin{aligned}
x' &= \text{LayerNorm}(x) \\
x &= x + \text{MultiHeadAttention}(x') \\
x' &= \text{LayerNorm}(x) \\
x &= x + \text{FFN}(x')
\end{aligned}
$$

层归一化（LayerNorm）在注意力之前（Pre-LN）而非之后（Post-LN），这是 GPT-2 之后的标准做法，有利于训练稳定性。残差连接则是训练深层网络的关键——它允许梯度直接流向前层，缓解了梯度消失问题。

---

## 2.3 LLM 关键概念与技术细节

### 2.3.1 自回归生成：逐 token 构建未来

LLM 的核心工作机制是**自回归生成（autoregressive generation）**。给定前缀 token 序列 $$x_{1:t-1}$$，模型预测下一个 token 的条件概率分布：

$$
P(x_t \vert  x_{1:t-1}) = \text{softmax}(W_{\text{lm}} \cdot h_{t-1})
$$

其中 $$h_{t-1}$$ 是该位置的最后一层隐藏状态，$$W_{\text{lm}} \in \mathbb{R}^{|V| \times d}$$ 是 LM head 投影矩阵。

生成过程是一个迭代循环：

1. 输入当前 token 序列（开始时仅为 [BOS] 开始符）；
2. 一次前向传播，输出下一个 token 的概率分布；
3. 从分布中采样（或贪心选取概率最大的）一个 token；
4. 将该 token 拼接到输入序列末尾；
5. 重复步骤 2-4，直到生成特殊 token [EOS] 或达到长度上限。

```
输入: [BOS]            → 模型 → "这"
输入: [BOS, 这]        → 模型 → "不"
输入: [BOS, 这, 不]    → 模型 → "可能"
输入: [BOS, ..., 可能]  → 模型 → [EOS] ✓
```

**自回归生成的计算特性**：

- **预填充阶段（Prefill）**：处理输入 prompt，并行计算所有 token 的 KV cache。此阶段计算密集型（compute-bound）。
- **解码阶段（Decode）**：每次只生成一个 token，每次前向传播只处理 1 个 token（串行依赖）。此阶段内存密集型（memory-bound）——大部分时间花在从显存读取 KV cache 和模型权重上。

这个特性使得 LLM 推理成为典型的显存带宽瓶颈问题。KV cache 的大小为：

$$
\text{KV Cache Size} = 2 \times \text{num_layers} \times \text{num_heads} \times \text{head_dim} \times n \times \text{dtype_size}
$$

对于 LLaMA-70B（80 层，64 头，头维 128），在 4096 长度的上下文下，KV cache 在半精度下约需 20GB。这就是为什么 LLM 推理需要大显存 GPU 的根本原因。

### 2.3.2 Tokenization：文本的离散化

Tokenization 是将连续文本转换为离散符号的过程。在现代 LLM 中，这通常通过子词（subword）分词算法实现。

**BPE（Byte-Pair Encoding）**

GPT 系列使用的 BPE 算法通过迭代地合并出现频率最高的相邻 token 对来构建词表。从字符级开始，逐步构建更大粒度的子词单元。例如，"lower" 可能被分解为 ["low", "er"]。

**SentencePiece**

LLaMA 等模型使用的 SentencePiece 将输入视为原始字节流，直接处理 Unicode。它支持 BPE 和 Unigram 两种模式，且通过将空格视为普通字符，规避了不同语言间的空格处理差异。

**Tokenization 的系统性影响**：

- 词表大小 $$|V|$$ 直接决定了 LM head 的参数量（$$|V| \times d$$）。例如 GPT-3 的词表大小为 50257，而 LLaMA-3 扩展到了 128K；
- 分词效率（每个 token 代表的平均字符数 / 信息量）影响同等上下文窗口下的有效信息容量；
- 不同语言的分词效率差异很大——中文每个 token 通常包含约 1.5 个汉字，而英文可能达到 4-5 个字符——这意味着中文在相同的 token 预算下处于劣势。

### 2.3.3 Prompt 格式化：Chat Template

ChatGPT 本质上仍然是一个预测下一个 token 的文本生成模型。使其表现"对话能力"的关键是 prompt 的格式化。

现代对话模型在训练阶段将对话模板嵌入模型行为中。例如 OpenAI GPT 系列的 chat template 类似于：

```
<|start|>system<|message|>You are ChatGPT, a large language model
trained by OpenAI. Knowledge cutoff: 2024-06
Current date: 2025-08-28<|end|>
<|start|>user<|message|>Write a poem about systems.<|end|>
<|start|>assistant<|message|>
```

这种特殊 token 标记的格式化将多轮对话统一为单一的 token 序列，使模型能够区分"系统指令"、"用户消息"和"助手回复"三个语义角色。不同的模型有不同的 chat template（如 LLaMA 的 `[INST]...[/INST]`），这需要在推理时正确设置。

### 2.3.4 RLHF：将语言模型对齐到人类偏好

预训练让模型学会了"预测下一个 token"，但这并不保证模型会以友好、有帮助、无害的方式生成文本。**基于人类反馈的强化学习（Reinforcement Learning from Human Feedback, RLHF）** 旨在弥合这一差距。

RLHF 包含三个步骤：

**步骤 1：收集人类偏好数据**

对同一 prompt 的多个模型回复，人类标注者指出他们更偏好哪一个。这形成了偏好三元组 $$(x, y_w, y_l)$$，其中 $$x$$ 是 prompt，$$y_w$$ 是更受偏好的回复，$$y_l$$ 是不受偏好的回复。

**步骤 2：训练奖励模型（Reward Model, RM）**

奖励模型 $$r_\phi(x, y)$$ 被训练来预测人类偏好。训练目标基于 Bradley-Terry 模型：

$$
\mathcal{L}_{\text{RM}} = -\mathbb{E}_{(x, y_w, y_l)} \left[\log \sigma(r_\phi(x, y_w) - r_\phi(x, y_l))\right]
$$

其中 $$\sigma$$ 是 sigmoid 函数。这等价于最大化偏好回复与不被偏好回复之间的奖励差距。

**步骤 3：使用 PPO 进行强化学习**

在奖励模型的指导下，使用近端策略优化（Proximal Policy Optimization, PPO）对 LLM 进行微调。同时加入 KL 惩罚项，防止模型偏离预训练分布过远：

$$
\mathcal{L}_{\text{RL}} = \mathbb{E}_{x} \left[r_\phi(x, y) - \beta \cdot \text{KL}(\pi_\theta(y\vert x) \| \pi_{\text{ref}}(y\vert x))\right]
$$

其中 $$\pi_\theta$$ 是正在优化的策略（LLM），$$\pi_{\text{ref}}$$ 是参考策略（冻结的预训练模型），$$\beta$$ 控制 KL 惩罚的强度。

---

## 2.4 缩放定律与模型规模

### 2.4.1 Kaplan 缩放定律

随着 GPT-1（117M 参数，5GB 数据）到 GPT-2（1.5B 参数，40GB 数据）的扩展，一个核心问题浮现：**我们应该继续扩大参数和数据规模吗？最优比例是什么？**

2020 年，OpenAI 的 Kaplan 等人发表了《Scaling Laws for Neural Language Models》，通过网格搜索不同参数规模和数据规模的组合，系统研究了模型性能与规模之间的关系。

Kaplan 缩放定律的核心结论是：

$$
L(N, D) = \left(\frac{N_c}{N}\right)^{\alpha_N} + \left(\frac{D_c}{D}\right)^{\alpha_D}
$$

其中 $$L$$ 是交叉熵损失（越低越好），$$N$$ 是模型参数量，$$D$$ 是训练数据量。幂律关系表明：

- **损失随模型规模增大而按幂律下降**（$$\alpha_N \approx 0.076$$）；
- **损失随数据量增大而按幂律下降**（$$\alpha_D \approx 0.095$$）；
- **参数和数据应该大致等比扩展**——给定一定的计算预算 $$C$$，存在最优的 $$(N, D)$$ 分配。

这个结论促使了大模型的军备竞赛：更多的参数 + 更多的数据 = 更好的性能，而且尚未看到这条曲线显著放缓的迹象。

### 2.4.2 Chinchilla 缩放定律与"过度训练"

2022 年，Google DeepMind 的 Hoffmann 等人提出了 **Chinchilla 缩放定律**，修正了 Kaplan 的结论：

**应该更多地扩展数据，而非盲目增加参数！**

Chinchilla 的核心发现是：Kaplan 的分析低估了数据的重要性。对于给定的计算预算，最优的配置是每个参数对应约 20 个训练 token（而 Kaplan 等建议的比例约为 1:1）。Chinchilla 模型本身（70B 参数，1.4T token）在同等计算预算下优于更大的 Gopher 模型（280B 参数，300B token）。

**过度训练（Overtraining）策略**：

Chinchilla 之后，社区发现了 Chinchilla-optimal 之外的另一个有效策略——"过度训练"：

- 在 Chinchilla 最优比例之外继续给模型喂入更多数据；
- 虽然从训练效率角度不再是数据最优（给定计算预算，可以以更好的参数/数据比例达到更低的训练损失）；
- 但最终得到的是一个**较小的模型**，却具有**不逊色于更大模型的质量**；
- 而较小的模型在推理阶段更经济——更低的延迟、更少的显存、更高的吞吐。

LLaMA 系列（Meta）就是这一策略的代表：LLaMA-7B 在 1T token 上训练，远远超过了 Chinchilla 建议的数据量（约 140B token）。结果是一个 7B 的模型在多个基准上超越了大得多的模型。这是一个从**推理经济性**出发做出的战略性设计选择。

### 2.4.3 GPT-3 与上下文学习

GPT-3（175B 参数，400B token）不仅规模空前，还引入了一个新的范式：**Few-shot prompting**（少样本提示）。

此前（GPT-1/GPT-2）的范式是：预训练 $$\rightarrow$$ 在下游任务上微调。GPT-3 表明：如果模型足够大（$$\gtrsim$$ 100B），可以直接用 prompt 中的几个示例让模型理解任务，完全跳过微调步骤。

```
# Few-shot 示例嵌入在 Prompt 中
Translate English to French:
sea otter => loutre de mer
peppermint => menthe poivree
plush girafe => girafe peluche
cheese =>
```

这彻底改变了 NLP 的使用方式——从"训练一个专门的模型"变为"写一个好的 prompt"。同时也催生了 prompt engineering、in-context learning 等新的研究方向。

---

## 2.5 混合专家模型（Mixture of Experts, MoE）

### 2.5.1 MoE 的基本思想

传统的稠密（dense）Transformer 中，每个 token 都经过所有参数的处理。这意味着推理的计算量与参数量成正比——参数越多，推理越慢。

混合专家模型（MoE）的核心思想是：**用稀疏激活换取更多总参数**。将 FFN 层拆分为多个"专家"（expert）子网络，每个 token 只激活一部分专家。

MoE 的关键组件：

- **专家（Expert）**：每个专家是一个独立的 FFN，拥有自己的参数。一个 MoE 层有 $$E$$ 个专家，但每个 token 只激活 $$k$$ 个（通常 $$k = 1$$ 或 $$k = 2$$）。
- **路由器（Router/Gate）**：一个可学习的门控网络 $$G(x) = \text{softmax}(xW_g)$$，输出在 $$E$$ 个专家上的概率分布。通常取 top-$$k$$ 概率对应的专家。
- **负载均衡（Load Balancing）**：路由器的简单 top-$$k$$ 选择容易导致专家使用不均衡——某些专家被频繁使用而其他专家闲置。需要通过额外的负载均衡损失来鼓励均匀路由。

MoE 层的计算可以表示为：

$$
y = \sum_{i \in \text{top-}k(G(x))} G(x)_i \cdot E_i(x)
$$

其中 $$E_i(\cdot)$$ 是第 $$i$$ 个专家的输出。

### 2.5.2 为什么 MoE 提升效率？

MoE 的核心优势来自**条件计算（conditional computation）**：

1. **总参数量巨大，但每个 token 的计算量可控**：如果 $$E = 8$$ 且 $$k = 2$$，总 FFN 参数量是稠密模型的 8 倍，但每个 token 只计算 2 个专家的 FFN。在实际实现中，Mixtral 8x7B（总参数 46.7B，每个 token 激活约 12.9B）的性能匹配甚至超过了同为 13B 的最强稠密模型，而推理速度接近 13B 模型。

2. **训练时，MoE 的 FLOPs 效率极高**：同样的训练计算量可以训练更大的 MoE 模型（更多总参数），获得更好的性能。这等价于用稀疏性换取模型容量。

3. **推理时，MoE 只需要足够的显存来存储全部参数**，但计算量只与激活的参数对应。这意味着 MoE 模型在单卡或多卡推理时是**显存密集**而非**计算密集**的。

**MoE 的系统性挑战**：

- **通信**：在多 GPU 部署时，不同专家分布在不同设备上，token 的跨设备路由（all-to-all communication）成为通信瓶颈；
- **负载均衡**：训练和推理中都需要精心设计的负载均衡策略，否则专家使用极度不均衡，浪费容量；
- **显存**：所有专家参数都需要加载，即使很多不会被激活——这对单卡推理的显存要求很高。

### 2.5.3 MoE 的代表性工作

| 模型 | 总参数 | 激活参数 | 专家数 | 特点 |
|------|--------|----------|--------|------|
| Switch Transformer (Google, 2021) | 1.6T | - | 2048 | Top-1 路由，极大规模 |
| GLaM (Google, 2021) | 1.2T | 97B | 64 | 每 token 激活 2 专家 |
| Mixtral 8x7B (Mistral, 2024) | 46.7B | 12.9B | 8 | 开源，性能匹敌 70B 稠密模型 |
| DeepSeek-V2 (2024) | 236B | 21B | 160 | DeepSeekMoE，细粒度专家 |

---

## 2.6 AI Agent 架构

### 2.6.1 什么是 AI Agent？

复杂任务需要多次推理和行动：观察当前环境、记住过去的行动、根据不同情况使用不同工具调整策略。这是 LLM 从"被动回答"走向"主动代理"的关键一步。

AI Agent 需要三种核心能力：

1. **推理（Reasoning）**：分解复杂问题，进行多步推理；
2. **多模态处理（Multimodality）**：理解和处理图像、音频、代码等多模态信息；
3. **工具使用（Tool Use）**：调用外部工具——搜索引擎、计算器、代码解释器、数据库查询等。

### 2.6.2 Agent 的三大组件

**组件 1：结构化计划（Structured Plan）**

将复杂任务分解为更小、更可管理的子任务。例如 GAIA 基准测试中的典型问题："2020 年诺贝尔物理学奖得主中姓氏最短的那位，其博士论文发表在哪一年？"——这需要多步推理和外部信息检索。

**组件 2：记忆（Memory）**

- **短期记忆**：当前对话的上下文窗口（有限容量，通常 4K-128K token）；
- **长期记忆**：跨会话的持久化知识存储，如向量数据库（RAG 检索增强生成）或结构化知识图谱。

**组件 3：工具访问（Tool Access）**

通过 **Model Context Protocol（MCP）** 等标准化接口，Agent 可以调用外部工具。MCP 定义了模型与外部工具间交互的协议，使 Agent 可以访问 Web 搜索、文件系统、API 调用等资源。

### 2.6.3 Agent 工作流模式

Agent 可以从简单到复杂组织为多种工作流：

| 模式 | 描述 | 代表方法 |
|------|------|----------|
| 单路径（Single-path） | 线性推理链 | Chain of Thought (CoT) |
| 多路径（Multi-path） | 多条推理链投票 | CoT-Self-Consistency (CoT-SC) |
| 单跳（Single-hop） | 推理与行动交替 | Reasoning and Acting (ReAct) |
| 多跳（Multi-hop） | 树状探索 | Tree of Thought (ToT) |

每个组件都有多种可选实现，Agent 框架需要灵活组合这些选项以适应不同的任务场景。

### 2.6.4 ReAct：推理与行动的融合

ReAct（Reasoning + Acting）是最具代表性的 Agent 框架之一。其核心循环为：

```
Thought → Action → Observation → Thought → Action → ... → Final Answer
```

- **Thought（思考）**：LLM 分析当前状态，决定下一步做什么；
- **Action（行动）**：调用工具（搜索、计算等）；
- **Observation（观察）**：接收工具返回的结果；
- 循环直到 LLM 认为可以给出最终答案。

ReAct 将推理链与工具调用交织在一起，使 Agent 能够根据中间结果调整策略，而不是执行一个固定的计划。

### 2.6.5 单 Agent vs 多 Agent

**单 Agent 对话**：一个 LLM 作为中枢，负责规划、推理、调用工具，维护自身状态。OpenHands（前身为 OpenDevin）是一个典型的开源平台，提供了沙盒化代码执行环境、浏览器交互、文件操作等工具。

**多 Agent 对话**：多个专业化的 Agent 协同工作。例如：
- 一个"科学家 Agent"负责分析问题和提出假设；
- 一个"工程师 Agent"负责编写代码和实验；
- 一个"管理者 Agent"负责协调和资源分配。

多 Agent 架构借鉴了组织行为学中的分工协作思想，每个 Agent 可以有不同的 prompt、不同的工具集和不同的 LLM 后端。这种方法在 SWE-bench（软件工程基准测试）等复杂任务上展现出显著优势。

---

## 2.7 注意力机制的计算与内存深度分析

本节对注意力机制的计算复杂度和内存访问模式进行定量分析，以理解 Transformer 的系统瓶颈来源。

### 2.7.1 计算复杂度分解

令 $$n$$ 为序列长度，$$d$$ 为模型维度，$$b$$ 为 batch size。一趟 Transformer 前向传播的计算量分布如下（单位：FLOPs）：

| 组件 | 计算量 | 占主导的条件 |
|------|--------|-------------|
| QKV 投影 | $$3bnd^2$$ | $$n \ll d$$ 时主导 |
| 注意力分数 | $$2bn^2d$$ | $$n \gg d$$ 时主导 |
| 注意力输出投影 | $$bnd^2$$ | $$n \ll d$$ 时主导 |
| FFN（含门控） | $$\sim 8bnd^2$$ | 通常占 2/3 |

可以看到：

- **短序列（$$n \lesssim d$$）**：FFN 和线性投影占据计算的主导地位（$$O(nd^2)$$）；
- **长序列（$$n \gtrsim d$$）**：注意力计算主导（$$O(n^2d)$$），且增长速度是二次的。

对于 GPT-3（$$d = 12288$$），当序列长度超过约 12K 时，注意力计算开始主导总 FLOPs。对于现代推理服务器的实际上下文长度（通常 2K-8K），FFN 和线性投影仍是计算的主要部分。

### 2.7.2 算术强度分析（Arithmetic Intensity）

算术强度定义为 FLOPs 与内存访问量（Bytes）之比。它决定了操作是 compute-bound 还是 memory-bound。

对于注意力矩阵的计算 $$QK^T$$：
- FLOPs: $$2n^2 d$$（乘加各一次）
- 最小内存访问（忽略 KV cache）：$$2nd$$（Q 和 K）+ $$n^2$$（输出）
- 算术强度 $$\approx \frac{2n^2d}{2nd + n^2} \approx \min(n, 2d)$$

实际中，$$n$$ 通常在 1K-8K 范围内，而 GPU 的计算/内存带宽比（H100: $$\sim$$ 989 TFLOPS / 3.35 TB/s $$\approx$$ 295 FLOPs/Byte）意味着需要算术强度远高于这个阈值才能充分利用 GPU 的计算能力。大多数注意力操作的算术强度远低于此阈值——因此注意力计算在 GPU 上通常是 **memory-bound**。

### 2.7.3 内存墙与 FlashAttention

标准的注意力实现需要将完整的 $$n \times n$$ 注意力矩阵写入 HBM（高带宽内存），然后读取回来做 softmax 和与 $$V$$ 的乘法。这个往返过程极为低效：

- 计算复杂度 $$O(n^2 d)$$；
- HBM 访问量 $$O(n^2)$$；
- **算术强度极低**（随 $$n$$ 增大而进一步恶化）。

**FlashAttention**（Dao et al., 2022）通过以下技术大幅降低了 HBM 访问：

1. **分块（Tiling）**：将 $$Q, K, V$$ 分块，每次只在 SRAM（片上共享内存）中处理一个小块，避免将完整的注意力矩阵写入 HBM；
2. **重计算（Recomputation）**：在前向传播时不存储注意力矩阵，反向传播时重新计算——用少量额外 FLOPs 换取大量内存带宽节省；
3. **Online Softmax**：在分块过程中增量计算 softmax，无需一次性读取全行。

FlashAttention 实现了通常 2-4 倍的加速，并使长上下文模型（如 128K token）在经济上可行。其后续版本 FlashAttention-2 和 FlashAttention-3 进一步优化了 GPU 线程块调度和异步数据传输。

---

## 2.8 系统挑战全景

### 2.8.1 预训练：极致规模化

预训练面临的系统挑战包括：

- **计算**：单个训练任务可能使用 10 万+ GPU（如 LLaMA-4 预训练消耗 740 万 GPU 小时，OpenAI GPT OSS 消耗 210 万 GPU 小时）；
- **通信**：10 万 GPU 需要跨节点甚至跨数据中心通信，通信效率和容错成为关键瓶颈；
- **能耗**：单块 H100 功耗约 100-700W（取决于负载），10 万块即 10-70MW——建设专用供电设施需要经年累月，但训练需求是即时的；
- **故障率**：假设单块 GPU 在任意时刻的故障概率为 0.01%，那么 10 万块 GPU 中至少一块故障的概率为 $$1 - (1 - 0.0001)^{100000} \approx 0.99995$$——几乎必然有 GPU 会在训练过程中故障。这迫使训练框架必须实现弹性容错机制。

### 2.8.2 推理服务：延迟与吞吐的平衡

LLM 推理有独特的计算特征：

- **首个 token 生成（Prefill）**：计算操作多于内存操作——compute-bound；
- **后续 token 生成（Decode）**：计算操作少于内存访问——memory-bound，显存管理是关键；
- **每 1% 的效率提升都有巨大价值**：为 ChatGPT 级别的流量节省 1% 的 GPU 成本意味着千万级别的年度成本降低。

### 2.8.3 基础设施

- **数据中心供电**：获取电力是第一大挑战，数据中心级别的电力波动管理极为复杂；
- **网络**：训练过程中的突发性大量通信，任何一个慢节点都会拖慢整个训练任务；
- **硬件异构性**：GPU、TPU、MTIA 等多种加速器并存——一方面单一类型供给不足，另一方面单一供应源带来风险；
- **多数据中心训练**：将以上所有挑战推向了新的难度级别。

### 2.8.4 展望

ML 的进步催生了系统可扩展性挑战，而可扩展系统的建设反过来加速了 ML 的进步。这是一个正向飞轮：更好的模型 $$\rightarrow$$ 更大的系统需求 $$\rightarrow$$ 更好的系统 $$\rightarrow$$ 更大的模型 $$\rightarrow$$ ……。

从 Transformer 到 LLM，从稠密模型到 MoE，从单模型到 AI Agent——每一个架构演进都在推动系统设计的边界。理解 Transformer 的架构原理和计算特性，是进入这个领域的第一把钥匙。

---

## 本章小结

本章从 Transformer 的架构原理出发，系统性地介绍了大规模语言模型的核心概念：

1. **Transformer 架构**的三要素：自注意力、多头注意力和前馈网络，以及它们各自的数学形式和计算特性；
2. **Decoder-only 的架构选择**：为什么 GPT 系列采用 decoder-only，以及这一选择如何契合 LLM 时代的核心需求；
3. **自回归生成**的工作机制和计算特征：prefill 阶段 compute-bound，decode 阶段 memory-bound；
4. **缩放定律**：从 Kaplan 到 Chinchilla 再到过度训练策略，理解模型规模与性能之间的关系；
5. **混合专家模型（MoE）**：通过稀疏激活用更少的计算量获得更多的总参数，以及其系统实现的挑战；
6. **AI Agent 架构**：Agent 的三大组件（规划、记忆、工具使用）、ReAct 循环、单/多 Agent 架构。

这些概念构成了理解和构建大规模 AI 系统的基础。在后续章节中，我们将深入分布式训练和推理的系统设计与优化技术。

---
<!-- chapter-nav -->
<div style="display:flex; justify-content:space-between; align-items:center; padding:1em 0;">
  <div><a href="ch01_导论与数据中心基础.md">← ch01_导论与数据中心基础</a></div>
  <div><a href="index.md">↑ 目录</a></div>
  <div><a href="ch03_分布式训练基础.md">ch03_分布式训练基础 →</a></div>
</div>
