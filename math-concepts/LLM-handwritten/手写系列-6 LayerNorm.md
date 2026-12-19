# 如何手写 LayerNorm

先说结论:

```text
对每个 token 的向量:减去均值 → 除以标准差 → 再乘 γ 加 β
```

> 不管前面的层把数值搞得多大多小,
> 每个子层看到的输入,尺度永远是一样的。

上一篇:[手写系列-5 残差连接](手写系列-5%20残差连接.md)

---

# Step 1：先看问题

上一篇最后留了个尾巴:残差一直往上加,向量越来越长。

```text
第 1 层   向量长度 8.7
第 50 层  向量长度 45.8
```

对后面的层来说:

```text
输入尺度每层都在变
    ↓
同一个学习率,对有的层太大,对有的层太小
    ↓
训练不稳
```

需要一个东西,在进入每个子层之前把尺度"拉齐"。

---

# Step 2：手算一遍

一个 token 的向量(4 维):

```python
x = [2, 4, 6, 8]
```

| 步骤 | 计算 | 结果 |
|---|---|---|
| 1. 均值 | (2 + 4 + 6 + 8) / 4 | 5 |
| 2. 方差 | (9 + 1 + 1 + 9) / 4 | 5 |
| 3. 标准差 | √5 | 2.236 |
| 4. 减均值、除标准差 | (x − 5) / 2.236 | [−1.342, −0.447, 0.447, 1.342] |

结果的性质:

```text
均值 = 0
方差 = 1
```

公式:

```math
\text{LayerNorm}(x) = \gamma \cdot \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}} + \beta
```

| 符号 | 含义 |
|---|---|
| μ、σ² | 这一个向量自己的均值和方差(方差除以 N,不是 N−1) |
| ε | 很小的数(默认 1e-5),防止除以 0 |
| γ、β | 可学习参数,形状 (C,),初始为 1 和 0 |

---

# Step 3：它有什么用——两个不变性

| 输入 | 输出 |
|---|---|
| [2, 4, 6, 8] | [−1.342, −0.447, 0.447, 1.342] |
| [20, 40, 60, 80](放大 10 倍) | [−1.342, −0.447, 0.447, 1.342] |
| [102, 104, 106, 108](整体加 100) | [−1.342, −0.447, 0.447, 1.342] |

三个输入,输出相同。

```text
整体放大多少倍  → 被"除以标准差"抹掉
整体平移多少    → 被"减均值"抹掉
```

留下来的只有:

> 各个维度之间的相对大小,也就是向量的"形状"。

所以前面的层不管把数值放大了多少,这一层都不受影响。

---

# Step 4：在哪个维度上做

输入形状:

```python
(B, T, C)
```

LayerNorm 只在最后一维 C 上算均值和方差:

```text
每个 token 的 C 个数,自己归一化自己
不看同一句话里的其他 token
不看 batch 里的其他样本
```

和 BatchNorm 对比:

| | BatchNorm | LayerNorm |
|---|---|---|
| 在谁身上求均值 | 同一个特征,跨 batch 里的所有样本 | 同一个 token,跨它自己的所有特征 |
| 依赖 batch 吗 | 依赖 | 不依赖 |
| 训练和推理行为一致吗 | 不一致(推理用训练时攒的统计量) | 一致 |
| batch = 1 时 | 出问题 | 没影响 |
| 主要用在 | CNN | Transformer |

LLM 用 LayerNorm 的原因:

```text
句子长度不一样
生成时经常一次只算一条
    ↓
不能依赖 batch 的统计量
```

做量化的可以这样类比:

> LayerNorm ≈ 对每个 token 的 C 个特征做一次 z-score 标准化。

---

# Step 5：γ 和 β 是干嘛的

强行把每个向量都变成均值 0、方差 1,可能限制模型的表达。

所以再给两个可学习参数:

```python
out = gamma * normalized + beta
```

| 参数 | 初始值 | 作用 |
|---|---|---|
| γ | 全 1 | 每个维度各自放大或缩小 |
| β | 全 0 | 每个维度各自平移 |

初始时等于什么都没做;需要的话,模型可以自己学出别的尺度。

参数量:2C。C = 768 时是 1536 个,相对整个模型可以忽略。

---

# Step 6：手写实现

```python
import torch
import torch.nn as nn

class MyLayerNorm(nn.Module):
    def __init__(self, C, eps=1e-5):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(C))
        self.beta = nn.Parameter(torch.zeros(C))
        self.eps = eps

    def forward(self, x):                            # (..., C)
        mean = x.mean(dim=-1, keepdim=True)          # (..., 1)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        return self.gamma * (x - mean) / torch.sqrt(var + self.eps) + self.beta

x = torch.tensor([2.0, 4.0, 6.0, 8.0])
print(MyLayerNorm(4)(x))          # [-1.3416, -0.4472, 0.4472, 1.3416]
print(nn.LayerNorm(4)(x))         # 和官方实现一致
print(MyLayerNorm(4)(x * 10))     # 放大 10 倍,结果不变
print(MyLayerNorm(4)(x + 100))    # 平移 100,结果不变

x = torch.randn(2, 3, 8)          # (B, T, C)
print(torch.allclose(MyLayerNorm(8)(x), nn.LayerNorm(8)(x), atol=1e-6))    # True
```

`keepdim=True` 让均值的形状是 `(..., 1)`,才能和 `(..., C)` 广播相减,见 [LLM Broadcasting 解释](../LLM-pytorch/LLM%20Broadcasting%20解释.md)。

---

# Step 7：和残差拼成一个 Block

```python
class Block(nn.Module):
    def __init__(self, C, attn, mlp):
        super().__init__()
        self.ln1, self.attn = nn.LayerNorm(C), attn
        self.ln2, self.mlp = nn.LayerNorm(C), mlp

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x
```

注意 LayerNorm 的位置:

```text
x ──┬─────────────────────(+)──→
    │                      ↑
    └── LayerNorm ── f ────┘
```

它在支路上,不在主干上。这叫 **Pre-Norm**。

| | Post-Norm | Pre-Norm |
|---|---|---|
| 写法 | x = LN(x + f(x)) | x = x + f(LN(x)) |
| 主干上有没有 LN | 有,每层都过一次 | 没有,主干保持干净 |
| 深层训练 | 较难,通常需要仔细的 warmup | 较稳 |
| 谁在用 | 原始 Transformer (2017) | GPT-2 及之后的多数 LLM |
| 额外要求 | 无 | 所有 Block 之后要再加一个最终的 LayerNorm(`ln_f`) |

Pre-Norm 保住了上一篇说的那条"直达通路":主干上只有加法。

---

# Step 8：实验——LayerNorm 到底稳住了什么

在上一篇的 50 层残差网络上加 Pre-Norm:

```python
import torch
import torch.nn as nn

def run(use_ln, depth=50, C=64):
    torch.manual_seed(0)
    layers = [nn.Linear(C, C) for _ in range(depth)]
    lns = [nn.LayerNorm(C) for _ in range(depth)]
    x = torch.randn(8, C)
    for i, (layer, ln) in enumerate(zip(layers, lns)):
        z = ln(x) if use_ln else x
        if i in (0, 49):
            print(f"  第{i+1}层 子层输入长度 {z.norm(dim=-1).mean():.2f}", end="")
        x = x + torch.tanh(layer(z))
    print(f"  残差流最终长度 {x.norm(dim=-1).mean():.2f}")

for use_ln in (False, True):
    print("LayerNorm =", use_ln)
    run(use_ln)
```

我这里跑出来的结果:

| | 第 1 层子层看到的输入长度 | 第 50 层子层看到的输入长度 | 残差流最终长度 |
|---|---|---|---|
| 只有残差 | 约 8 | 约 45 | 45.8 |
| 残差 + Pre-Norm | 8.00 | 8.00 | 27.8 |

两个观察:

1. 加了 LayerNorm 后,每个子层看到的输入长度恒为 8(= √64,因为 64 个方差为 1 的数)。
2. 残差流本身仍然在变长。LayerNorm 没有去"压"主干,它只保证每个子层**读**到的东西尺度一致。

这也解释了为什么 Pre-Norm 最后需要 `ln_f`:主干出来的向量没人归一化过,进输出层之前要补一次。

---

# 补充:RMSNorm

较新的开源 LLM(如 LLaMA)常用 RMSNorm:

```python
x / sqrt(mean(x ** 2) + eps) * gamma
```

| | LayerNorm | RMSNorm |
|---|---|---|
| 减均值 | 是 | 否 |
| 除以 | 标准差 | 均方根 |
| 参数 | γ、β | 只有 γ |

少算一步,效果相近。

---

# 可以自己做的 debug 实验

> 把 nanoGPT 里所有 LayerNorm 换成 `nn.Identity()`,
> 学习率不变,loss 曲线会怎样?把学习率调小 10 倍呢?

---

# 一句话总结

> LayerNorm = 对每个 token 的向量做 z-score,再给一组可学的缩放和平移;
> 残差负责让信息和梯度通得过,LayerNorm 负责让每一层读到的数值尺度稳定。
