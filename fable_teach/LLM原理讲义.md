# LLM 原理讲义:从 0 构建并训练一个大模型

> 对象:研究生(有线性代数、概率论、Python 基础,了解神经网络与反向传播)
> 课时:2 次课,各约 90 分钟;另加 1 次课后实验
> 主线:**LLM 只做一件事——根据前文预测下一个 token。** 架构、数据、训练、对齐,都是为了把这件事做大、做稳、做得有用。

## 目录

- [0. 课程安排与学习目标](#0-课程安排与学习目标)
- [1. 语言模型是什么](#1-语言模型是什么)
- [2. Tokenizer:把文本变成数字](#2-tokenizer把文本变成数字)
- [3. Embedding 与位置编码](#3-embedding-与位置编码)
- [4. Transformer 核心](#4-transformer-核心)
- [5. 预训练](#5-预训练)
- [6. 微调与对齐](#6-微调与对齐)
- [7. 推理](#7-推理)
- [8. 评估与局限](#8-评估与局限)
- [9. 动手实验](#9-动手实验)
- [10. 思考题](#10-思考题)
- [11. 参考资料](#11-参考资料)

---

## 0. 课程安排与学习目标

### 全流程总览

| 阶段 | 做什么 | 产出 | 类比 |
|---|---|---|---|
| 1. 数据 | 收集、清洗、去重 | 海量纯文本 | 备教材 |
| 2. 分词 | 文本 → token ID(BPE) | 词表 + 编码器 | 识字 |
| 3. 架构 | 搭 Decoder-only Transformer | 随机初始化的网络 | 一张白纸的大脑 |
| 4. 预训练 | 下一个 token 预测,自监督 | 基座模型(会续写) | 通读天下书 |
| 5. 指令微调 (SFT) | 用问答/对话数据训练 | 对话模型(会回答) | 学做题 |
| 6. 对齐 | RLHF / DPO,偏好优化 | 有用且安全的模型 | 学规矩 |
| 7. 评估 | loss/困惑度、基准、人工评测 | 质量结论 | 考试 |
| 8. 推理部署 | 采样、KV cache、量化 | 可用的服务 | 上岗 |

### 课时分配

| 课次 | 内容 | 时间 |
|---|---|---|
| 第 1 次课 | 第 1–4 节:模型是什么 | 语言模型 10' + Tokenizer 10' + Embedding 10' + Transformer 40' + 答疑 20' |
| 第 2 次课 | 第 5–8 节:怎么训出来、怎么用 | 预训练 30' + 微调对齐 20' + 推理 15' + 评估局限 10' + 答疑 15' |
| 课后 | 第 9 节:动手训练一个字符级 GPT | 2–3 小时 |

### 学完应该能回答

1. 一句话输入模型后,到输出下一个词的概率,中间经过了哪些张量变换,形状各是什么?
2. 为什么训练可以并行、推理却只能一个一个 token 生成?
3. 预训练、SFT、RLHF 三个阶段,目标函数和数据各有什么不同?
4. 给定模型配置(层数、维度、词表),能估算出参数量。

---

## 1. 语言模型是什么

### 1.1 定义

语言模型给一段文本赋予概率。用链式法则把联合概率拆开:

$$
P(x_1, x_2, \dots, x_T) = \prod_{t=1}^{T} P(x_t \mid x_1, \dots, x_{t-1})
$$

所以只要有一个能算"给定前文,下一个 token 的概率分布"的模型,就拥有了完整的语言模型。

### 1.2 生成就是反复采样

```
输入:  "今天天气"
模型输出下一个 token 的分布:  真 0.41 | 很 0.33 | 不 0.12 | ...
采样得到 "真" → 拼回输入 → "今天天气真" → 再预测 → ...
```

这个过程叫**自回归 (autoregressive)**:自己的输出成为自己下一步的输入。

### 1.3 为什么是 Transformer

| 方法 | 怎么建模前文 | 主要问题 |
|---|---|---|
| n-gram | 只看前 n−1 个词,查统计表 | 上下文太短,数据稀疏 |
| RNN / LSTM | 把前文压进一个隐状态,逐步传递 | 长程信息衰减;必须串行,难以并行训练 |
| Transformer | 每个位置直接"看"所有前文位置 | 计算量随序列长度平方增长(可接受) |

Transformer 胜出的两个原因:任意两个位置之间的路径长度为 1(长程依赖容易学),并且训练时所有位置可以并行计算(吃得下海量数据)。

> **一句话总结**:语言模型 = 下一个 token 的条件概率分布;生成 = 反复采样。

---

## 2. Tokenizer:把文本变成数字

### 2.1 为什么用子词

| 粒度 | 词表大小 | 序列长度 | 问题 |
|---|---|---|---|
| 字符级 | 很小(几十到几千) | 很长 | 模型要自己从字母拼出语义,浪费上下文 |
| 词级 | 极大(几十万以上) | 短 | 未登录词 (OOV) 无法处理 |
| 子词级 (BPE) | 适中(数万到十几万) | 适中 | 折中方案,当前主流 |

### 2.2 BPE 算法

从字节(或字符)出发,反复执行:

1. 统计语料中所有相邻 token 对的出现次数;
2. 把出现最多的那一对合并成一个新 token,加入词表;
3. 重复,直到词表达到目标大小。

```python
from collections import Counter

def train_bpe(ids: list[int], num_merges: int):
    merges = {}                      # (a, b) -> new_id
    next_id = 256                    # 0~255 留给原始字节
    for _ in range(num_merges):
        pairs = Counter(zip(ids, ids[1:]))
        if not pairs:
            break
        top = max(pairs, key=pairs.get)
        merges[top] = next_id
        # 把序列中所有 top 对替换为 next_id
        out, i = [], 0
        while i < len(ids):
            if i < len(ids) - 1 and (ids[i], ids[i + 1]) == top:
                out.append(next_id); i += 2
            else:
                out.append(ids[i]); i += 1
        ids, next_id = out, next_id + 1
    return merges

ids = list("aaabdaaabac".encode("utf-8"))
print(train_bpe(ids, 3))
```

编码时按训练时的合并顺序依次应用;解码时把每个 token 还原成字节再拼接。

### 2.3 需要让学生记住的事实

- 模型看到的不是字,也不是词,而是 token。GPT-2 的词表是 50257 个 token。
- 高频词通常是 1 个 token,生僻词会被切成多个。
- 中文一个汉字常对应 1–2 个 token(取决于具体 tokenizer)。
- 特殊 token(如文本结束符、对话角色标记)也在词表里,第 6 节的对话模板会用到。

**课堂演示**:用 `tiktoken` 现场切分一句话。

```python
import tiktoken
enc = tiktoken.get_encoding("gpt2")
ids = enc.encode("Large language models predict the next token.")
print(ids, [enc.decode([i]) for i in ids])
```

> **一句话总结**:Tokenizer 是文本与整数序列之间的可逆映射,BPE 靠"合并高频相邻对"自动学出词表。

---

## 3. Embedding 与位置编码

### 3.1 Token Embedding

Embedding 是一张形状为 `(vocab_size, n_embd)` 的可训练查找表。输入 token ID,取出对应那一行向量。

```
token IDs   形状 (B, T)          B = batch 大小,T = 序列长度
   ↓ 查表
向量        形状 (B, T, C)       C = n_embd,即模型的隐藏维度
```

训练后,语义相近的 token 向量也相近,这不是人为设计的,而是预测任务逼出来的。

### 3.2 位置编码

注意力机制本身对输入顺序不敏感:"狗咬人"和"人咬狗"如果不加位置信息,得到的是同一组向量的不同排列。因此必须注入位置。

| 方案 | 做法 | 代表模型 |
|---|---|---|
| 可学习绝对位置 | 再建一张 `(block_size, n_embd)` 的表,与 token 向量相加 | GPT-2 |
| 正弦位置编码 | 用固定的 sin/cos 函数生成 | 原始 Transformer |
| RoPE(旋转位置编码) | 在注意力里按位置旋转 Q、K 向量,编码相对位置 | 当代多数开源 LLM |

```python
tok_emb = wte(idx)                       # (B, T, C)
pos_emb = wpe(torch.arange(T))           # (T, C),广播到 (B, T, C)
x = tok_emb + pos_emb
```

> **一句话总结**:Embedding 回答"这个 token 是什么",位置编码回答"它在哪"。

---

## 4. Transformer 核心

这是全课重点。整体结构如下:

```
token IDs (B, T)
   │
   ▼
Token Embedding + 位置编码                (B, T, C)
   │
   ▼
┌──────────────── Block × N ───────────────┐
│  x = x + Attention(LayerNorm(x))         │   token 之间交换信息
│  x = x + MLP(LayerNorm(x))               │   每个位置各自加工信息
└──────────────────────────────────────────┘
   │
   ▼
LayerNorm → Linear(C → vocab_size)        (B, T, vocab_size)  称为 logits
   │
   ▼
softmax → 每个位置上"下一个 token"的概率分布
```

### 4.1 自注意力

**直觉**:每个 token 发出一个问题 (Query),其他 token 各自亮出一张名片 (Key)。问题与名片越匹配,就从那个 token 取越多的内容 (Value)。

$$
\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V
$$

逐步看形状(单头,省略 batch 维):

| 步骤 | 运算 | 形状 |
|---|---|---|
| 输入 | x | (T, C) |
| 线性映射 | Q = xW_Q,K = xW_K,V = xW_V | 各为 (T, d) |
| 打分 | QKᵀ / √d | (T, T),第 i 行是位置 i 对所有位置的关注度 |
| 掩码 | 把上三角(未来位置)填为 −∞ | (T, T) |
| 归一化 | 按行 softmax | (T, T),每行和为 1 |
| 汇总 | 权重 × V | (T, d) |

除以 √d 的原因:点积的方差随维度增大,不缩放会让 softmax 输出接近 one-hot,梯度几乎为 0。

### 4.2 因果掩码

位置 t 只能看到位置 1..t。原因是训练目标就是预测下一个 token,如果能看到右边,就等于看到了答案。

```
        今 天 天 气
  今  [ ✓  ✗  ✗  ✗ ]
  天  [ ✓  ✓  ✗  ✗ ]
  天  [ ✓  ✓  ✓  ✗ ]
  气  [ ✓  ✓  ✓  ✓ ]
```

### 4.3 多头注意力

把 C 维拆成 h 个头,每个头的维度是 C/h,各自独立做注意力,最后拼接。不同的头可以学到不同的关系,例如一个头关注语法依存,另一个头关注指代。

### 4.4 MLP 层

$$
\text{MLP}(x) = W_2 \cdot \text{GELU}(W_1 x)
$$

先把维度扩大到 4C,过激活函数,再压回 C。注意力负责在位置之间"搬运"信息,MLP 负责在每个位置"加工"信息。模型约三分之二的参数在 MLP 里。

### 4.5 残差连接与 LayerNorm

- **残差**:`x = x + f(x)`。梯度可以沿着加法通路直接回传到浅层,上百层的网络才训练得动。可以把残差通路理解为一条"信息高速路",每个子层只是往上面读写。
- **LayerNorm**:把每个位置的向量归一化到均值 0、方差 1,让各层输入的数值范围稳定。现代模型把它放在子层之前 (Pre-Norm)。

### 4.6 完整代码

下面约 60 行代码就是一个完整的 GPT 模型(改写自 nanoGPT 的结构)。

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class CausalSelfAttention(nn.Module):
    def __init__(self, n_embd, n_head, block_size):
        super().__init__()
        self.n_head = n_head
        self.qkv = nn.Linear(n_embd, 3 * n_embd)
        self.proj = nn.Linear(n_embd, n_embd)
        mask = torch.tril(torch.ones(block_size, block_size))
        self.register_buffer("mask", mask.view(1, 1, block_size, block_size))

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        # (B, T, C) -> (B, n_head, T, head_dim)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        att = (q @ k.transpose(-2, -1)) / math.sqrt(k.size(-1))    # (B, h, T, T)
        att = att.masked_fill(self.mask[:, :, :T, :T] == 0, float("-inf"))
        att = F.softmax(att, dim=-1)
        y = (att @ v).transpose(1, 2).contiguous().view(B, T, C)   # 拼回 (B, T, C)
        return self.proj(y)

class Block(nn.Module):
    def __init__(self, n_embd, n_head, block_size):
        super().__init__()
        self.ln1 = nn.LayerNorm(n_embd)
        self.attn = CausalSelfAttention(n_embd, n_head, block_size)
        self.ln2 = nn.LayerNorm(n_embd)
        self.mlp = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd), nn.GELU(), nn.Linear(4 * n_embd, n_embd)
        )

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x

class GPT(nn.Module):
    def __init__(self, vocab_size, block_size, n_layer, n_head, n_embd):
        super().__init__()
        self.block_size = block_size
        self.wte = nn.Embedding(vocab_size, n_embd)
        self.wpe = nn.Embedding(block_size, n_embd)
        self.blocks = nn.ModuleList(
            [Block(n_embd, n_head, block_size) for _ in range(n_layer)]
        )
        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size, bias=False)
        self.lm_head.weight = self.wte.weight          # 权重共享

    def forward(self, idx, targets=None):
        B, T = idx.shape
        x = self.wte(idx) + self.wpe(torch.arange(T, device=idx.device))
        for block in self.blocks:
            x = block(x)
        logits = self.lm_head(self.ln_f(x))            # (B, T, vocab_size)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss
```

### 4.7 参数量估算(以 GPT-2 small 为例)

配置:12 层,12 头,C = 768,词表 50257,上下文 1024。

| 部分 | 计算 | 参数量 |
|---|---|---|
| Token Embedding | 50257 × 768 | 约 3860 万 |
| 位置 Embedding | 1024 × 768 | 约 79 万 |
| 每层注意力 | 4 × 768²(Q、K、V、输出投影) | 约 236 万 |
| 每层 MLP | 2 × 768 × 3072 | 约 472 万 |
| 12 层合计 | 12 × (236 + 472) 万 | 约 8500 万 |
| 输出层 | 与 Token Embedding 共享权重 | 0 |
| **总计** | | **约 1.24 亿** |

经验公式:每层参数量约为 12C²,总量约为 12 · N · C² 加上 Embedding。

> **一句话总结**:Transformer = 注意力(位置间通信)+ MLP(位置内计算),用残差和归一化堆叠 N 层。

---

## 5. 预训练

### 5.1 训练目标

对每个位置,用模型输出的分布与真实的下一个 token 计算交叉熵:

$$
\mathcal{L} = -\frac{1}{T}\sum_{t=1}^{T} \log P_\theta(x_{t+1} \mid x_1, \dots, x_t)
$$

数据的构造方式是把序列错开一位:

```
原文 token:  [今, 天, 天, 气, 真, 好]
输入 x:      [今, 天, 天, 气, 真]
目标 y:      [天, 天, 气, 真, 好]
```

两个关键点:

- **自监督**:标签就是文本自身的下一个 token,不需要人工标注,所以互联网上的全部文本都能当训练数据。
- **一次前向,T 个样本**:因果掩码保证位置 t 只看到前文,所以一段长度为 T 的文本同时提供 T 个预测任务,全部并行计算。这叫 teacher forcing。

### 5.2 训练与推理的区别

| | 训练 | 推理 |
|---|---|---|
| 输入 | 完整的真实文本 | 只有提示词,后文未知 |
| 计算方式 | 所有位置并行,一次前向 | 每次生成 1 个 token,循环多次 |
| 用到的输出 | 每个位置的 logits 都参与 loss | 只取最后一个位置的 logits |

这是学生最容易混淆的地方,建议画图讲。

### 5.3 训练循环

```python
def get_batch(data, block_size, batch_size):
    ix = torch.randint(len(data) - block_size - 1, (batch_size,))
    x = torch.stack([data[i : i + block_size] for i in ix])
    y = torch.stack([data[i + 1 : i + 1 + block_size] for i in ix])
    return x, y

def get_lr(step, max_lr=3e-4, warmup=200, max_steps=5000, min_lr=3e-5):
    if step < warmup:                                    # 线性预热
        return max_lr * (step + 1) / warmup
    ratio = (step - warmup) / (max_steps - warmup)       # 余弦衰减
    return min_lr + 0.5 * (max_lr - min_lr) * (1 + math.cos(math.pi * ratio))

model = GPT(vocab_size=65, block_size=256, n_layer=6, n_head=6, n_embd=384)
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.1)

for step in range(5000):
    for g in optimizer.param_groups:
        g["lr"] = get_lr(step)
    x, y = get_batch(train_data, 256, 64)
    _, loss = model(x, y)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)   # 梯度裁剪
    optimizer.step()
```

### 5.4 常用技巧

| 技巧 | 解决什么问题 |
|---|---|
| AdamW | 自适应学习率 + 解耦的权重衰减,是训练 Transformer 的默认优化器 |
| 学习率预热 | 训练初期参数随机、梯度不稳,先用小学习率 |
| 余弦衰减 | 后期逐步减小步长,收敛更细 |
| 梯度裁剪 | 防止偶发的大梯度把训练打崩 |
| 混合精度 | 用 16 位浮点计算,省显存、提速度 |
| 梯度累积 | 显存放不下大 batch 时,多个小 batch 累积梯度后再更新 |

### 5.5 一个好用的检查点

随机初始化的模型应该对所有 token 给出近似均匀的分布,所以初始 loss 应约等于 ln(词表大小):

- 字符级莎士比亚,词表 65:ln(65) ≈ 4.17
- GPT-2 词表 50257:ln(50257) ≈ 10.82

如果初始 loss 远高于这个值,说明初始化有问题。

### 5.6 规模感

| 模型 | 参数量 | 训练数据 | 硬件 |
|---|---|---|---|
| 课堂实验(字符级 GPT) | 约 1000 万 | 约 100 万字符 | 笔记本 |
| GPT-2 small | 1.24 亿 | 约 40 GB 文本 | 数张 GPU,数天 |
| 当代主流大模型 | 百亿至千亿以上 | 万亿级 token | 数千至数万张 GPU,数周至数月 |

**Scaling law**:loss 随参数量、数据量、算力的增大而平滑下降,并且三者需要同步放大。Chinchilla 论文给出的经验比例是每个参数约对应 20 个训练 token。

### 5.7 数据工程

真实项目里,数据处理的工作量往往超过写模型代码:

- 来源:网页、书籍、代码、论文;
- 清洗:去除模板文字、乱码、低质量内容;
- 去重:完全重复和近似重复都要处理,否则模型会背诵;
- 过滤:有害内容、隐私信息、版权问题。

> **一句话总结**:预训练 = 用海量文本做"下一个 token 预测"的自监督学习,得到一个会续写的基座模型。

---

## 6. 微调与对齐

### 6.1 为什么基座模型不够用

基座模型只会续写。输入"法国的首都是哪里?",它可能续写出"德国的首都是哪里?意大利的首都是哪里?",因为在训练数据里问题后面常常跟着更多问题。

### 6.2 指令微调 (SFT)

用"指令—回答"形式的数据继续训练。目标函数与预训练**完全相同**(仍是下一个 token 预测),区别只在数据:

```
<|user|>
法国的首都是哪里?
<|assistant|>
法国的首都是巴黎。<|end|>
```

- 角色标记是词表中的特殊 token,这套格式叫对话模板 (chat template)。
- 通常只对 assistant 回答部分计算 loss。
- 数据量比预训练小几个数量级(数万到数百万条)。

### 6.3 LoRA:低成本微调

**思路**:冻结原权重 W,只训练一个低秩的增量。

$$
W' = W + BA, \quad B \in \mathbb{R}^{d \times r},\; A \in \mathbb{R}^{r \times d},\; r \ll d
$$

以 d = 768、r = 8 为例:原矩阵有 768² ≈ 59 万个参数,LoRA 只需训练 2 × 768 × 8 ≈ 1.2 万个,约为 2%。

| | 全量微调 | LoRA |
|---|---|---|
| 训练的参数 | 全部 | 通常不到 1% |
| 显存需求 | 高 | 低 |
| 产出 | 一份完整的新模型 | 一个几十 MB 的适配器,可随时装卸 |
| 适用场景 | 数据多、需要大幅改变模型行为 | 领域适配、风格调整、资源有限 |

### 6.4 对齐:RLHF 与 DPO

SFT 教模型"模仿示范答案",对齐阶段教模型"人更喜欢哪种答案"。

| | RLHF | DPO |
|---|---|---|
| 数据 | 人对多个回答的排序 | 成对的(更好回答,更差回答) |
| 流程 | 先训练一个奖励模型,再用强化学习 (PPO) 优化 | 直接在偏好对上用一个分类式的损失优化 |
| 特点 | 流程长,调参难 | 不需要奖励模型和强化学习,简单稳定 |

三阶段对比:

| 阶段 | 数据 | 学到什么 |
|---|---|---|
| 预训练 | 海量无标注文本 | 语言与世界知识 |
| SFT | 指令—回答对 | 以助手的形式回答 |
| 对齐 | 人类偏好 | 回答得有用、得体、安全 |

> **一句话总结**:预训练给能力,SFT 给形式,对齐给分寸。

---

## 7. 推理

### 7.1 生成循环

```python
@torch.no_grad()
def generate(model, idx, max_new_tokens, temperature=1.0, top_k=None):
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -model.block_size:]          # 截断到上下文长度
        logits, _ = model(idx_cond)
        logits = logits[:, -1, :] / temperature        # 只取最后一个位置
        if top_k is not None:
            v, _ = torch.topk(logits, top_k)
            logits[logits < v[:, [-1]]] = float("-inf")
        probs = F.softmax(logits, dim=-1)
        next_id = torch.multinomial(probs, num_samples=1)
        idx = torch.cat([idx, next_id], dim=1)
    return idx
```

### 7.2 采样策略

| 参数 | 作用 | 调大的效果 |
|---|---|---|
| temperature | logits 除以该值再 softmax | 分布更平,输出更多样、更随机 |
| top-k | 只在概率最高的 k 个 token 中采样 | 候选更多 |
| top-p | 只在累计概率达到 p 的最小 token 集合中采样 | 候选更多 |

temperature 趋近 0 时等价于贪心解码(总是选概率最高的)。

### 7.3 KV cache

朴素实现里,每生成一个 token 都要把全部前文重新算一遍。但由于因果掩码,前面位置的 K 和 V 不会因为后面新增 token 而改变,可以缓存。

| | 每步计算量 | 生成 T 个 token 的总量 |
|---|---|---|
| 无缓存 | 重算全部 t 个位置 | 约 O(T³) |
| 有 KV cache | 只算新位置,与缓存的 K/V 做注意力 | 约 O(T²) |

代价是缓存占用显存,随上下文长度线性增长。

### 7.4 量化

把权重从 16 位浮点压到 8 位或 4 位整数。以 70 亿参数的模型为例:

| 精度 | 权重占用 |
|---|---|
| FP16 | 约 14 GB |
| 8 位 | 约 7 GB |
| 4 位 | 约 4 GB |

精度越低,质量损失越大,4 位通常是可接受的下限。

> **一句话总结**:推理 = 循环采样;采样参数控制随机性,KV cache 和量化控制成本。

---

## 8. 评估与局限

### 8.1 评估

| 方法 | 衡量什么 | 局限 |
|---|---|---|
| 验证集 loss / 困惑度 | 预测下一个 token 的能力。困惑度 = exp(loss) | 与实际任务表现不完全对应 |
| 基准测试 | 知识问答、推理、代码等任务的正确率 | 可能被训练数据污染 |
| 人工评测 / 模型对战 | 真实使用体验 | 成本高,主观 |

困惑度的直觉:困惑度为 k,相当于模型在每一步平均面对 k 个等可能的选项。

### 8.2 局限与应对

| 局限 | 原因 | 应对 |
|---|---|---|
| 幻觉 | 模型的目标是生成"像样"的文本,而不是"正确"的文本 | RAG(检索增强)、引用来源、人工核查 |
| 知识截止 | 参数在训练结束时冻结 | RAG、联网搜索 |
| 上下文有限 | 注意力计算量随长度平方增长 | 分块、摘要、检索 |
| 不会行动 | 模型只输出文本 | 工具调用、Agent |

这一节是通往后续课程(RAG、Agent、应用工程)的接口。

---

## 9. 动手实验

### 实验一:用 nanoGPT 训练字符级 GPT

```bash
git clone https://github.com/karpathy/nanoGPT.git
cd nanoGPT
uv venv && source .venv/bin/activate
uv pip install torch numpy transformers datasets tiktoken wandb tqdm

# 1. 准备数据(莎士比亚全集,约 100 万字符)
python data/shakespeare_char/prepare.py

# 2. 训练
#    有 GPU:
python train.py config/train_shakespeare_char.py
#    Mac(Apple Silicon):
python train.py config/train_shakespeare_char.py --device=mps --compile=False
#    仅 CPU(缩小模型):
python train.py config/train_shakespeare_char.py --device=cpu --compile=False \
  --eval_iters=20 --log_interval=1 --block_size=64 --batch_size=12 \
  --n_layer=4 --n_head=4 --n_embd=128 --max_iters=2000 --lr_decay_iters=2000 --dropout=0.0

# 3. 采样
python sample.py --out_dir=out-shakespeare-char
```

**观察并记录**:

1. 初始 loss 是否接近 ln(65) ≈ 4.17?
2. 训练 loss 与验证 loss 的曲线。两者何时开始分叉(过拟合)?
3. 在第 0、500、2000、5000 步各采样一次,生成文本如何从乱码变成像样的剧本?

**对比实验**(每次只改一项):

| 改动 | 预期观察 |
|---|---|
| 层数 6 → 2 | 最终 loss 变高,文本更不连贯 |
| block_size 256 → 32 | 长程结构(如角色对话轮次)变差 |
| 去掉位置编码 | loss 明显变差,词序混乱 |
| 学习率 ×10 | 训练不稳定或发散 |

### 实验二(进阶):换成中文语料

把 `input.txt` 换成一部中文小说,重新运行 `prepare.py`。注意字符级词表会变成几千个,观察初始 loss 的变化。

### 实验三(进阶):走完整流程

用 [minimind](https://github.com/jingyaogong/minimind) 依次完成:训练 tokenizer → 预训练 → SFT → LoRA 微调。对比预训练模型与 SFT 模型对同一个问题的回答。

---

## 10. 思考题

1. 为什么注意力打分要除以 √d?不除会怎样?
2. 如果去掉因果掩码再训练,训练 loss 会怎样?这个模型能用来生成吗?
3. 一个 L 层、维度 C 的模型,把 C 翻倍和把 L 翻倍,参数量各增加多少?
4. 训练时一段长度为 T 的文本提供了 T 个监督信号,推理时为什么不能一次生成 T 个 token?
5. SFT 的损失函数与预训练相同,为什么模型行为会发生明显变化?
6. LoRA 假设权重的更新量是低秩的,这个假设在什么情况下可能不成立?
7. temperature 设为 0 时每次输出都相同,这在哪些应用中是优点,哪些应用中是缺点?
8. 模型输出了一个不存在的论文引用,从训练目标的角度解释原因。

---

## 11. 参考资料

**论文**

- Vaswani et al., *Attention Is All You Need*, 2017(Transformer)
- Radford et al., *Language Models are Unsupervised Multitask Learners*, 2019(GPT-2)
- Hoffmann et al., *Training Compute-Optimal Large Language Models*, 2022(Chinchilla)
- Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models*, 2021
- Ouyang et al., *Training language models to follow instructions with human feedback*, 2022(RLHF)
- Rafailov et al., *Direct Preference Optimization*, 2023(DPO)
- Su et al., *RoFormer: Enhanced Transformer with Rotary Position Embedding*, 2021(RoPE)

**课程与代码**

- Andrej Karpathy,*Neural Networks: Zero to Hero* 系列视频(micrograd → makemore → nanoGPT)
- [nanoGPT](https://github.com/karpathy/nanoGPT):最简洁的 GPT 训练代码
- [minbpe](https://github.com/karpathy/minbpe):最小的 BPE 实现
- [minimind](https://github.com/jingyaogong/minimind):中文的从 0 训练全流程项目
- Sebastian Raschka,*Build a Large Language Model (From Scratch)*
