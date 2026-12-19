# math-concepts

学 LLM 原理时写下的笔记:每篇只讲一个概念,直觉先行,用具体数字手算,能跑的都配了实验代码。

> 和 [fable_teach 讲义](../fable_teach/LLM原理讲义.md) 的关系:讲义告诉你 LLM 全流程"有什么",这里弄懂每一步"为什么"。
> 两者的详细对比见 [总结-20261219](总结-20261219.md)。

---

## 学习路线

| 顺序 | 目录 | 内容 |
|---|---|---|
| 0 | [LLM-phase-1/](LLM-phase-1/) | 学习计划:[数学最小集](LLM-phase-1/Stage%200%20—%20数学最小集%20的详细学习计划.md)、[从基础数学到手写 LLM](LLM-phase-1/基础数学到手写LLM.md)、[学会调试模型](LLM-phase-1/学会调试LLM模型的学习计划.md) |
| 1 | [linear-algebra/](linear-algebra/)、[calculus/](calculus/)、[exp/](exp/)、[probability/](probability/) | 数学基础:向量与矩阵、导数与梯度、指数对数、概率与交叉熵 |
| 2 | [LLM-phase-2-NeuralNetwork/](LLM-phase-2-NeuralNetwork/) | 神经网络:神经元、激活函数、反向传播(编号 1–7 按顺序读) |
| 3 | [LLM-pytorch/](LLM-pytorch/) | PyTorch:`nn.Module`、broadcasting、einsum |
| 4 | [LLM-handwritten/](LLM-handwritten/) | 手写系列 1–21:从线性回归一路写到 LoRA、量化、评估(主线) |
| 5 | [LLM-phase-4-nanoGPT/](LLM-phase-4-nanoGPT/) | 实战:读 nanoGPT,[13 个故意写错的调试案例](LLM-phase-4-nanoGPT/debug_cases/README.md) |

---

## 手写系列(主线)

每篇配一个可运行的脚本,笔记里的数字都来自脚本的实际输出。

| # | 笔记 | 实验代码(`LLM-handwritten/code/`) |
|---|---|---|
| 1 | [Linear regression](LLM-handwritten/手写系列-1%20Linear%20regression.md) | `01_linear_regression.py` |
| 2 | [MLP](LLM-handwritten/手写系列-2%20MLP.md) | `02_mlp.py` |
| 3 | [single-head attention](LLM-handwritten/手写系列-3%20single-head%20attention.md) | `03_single_head_attention.py` |
| 4 | [multi-head attention](LLM-handwritten/手写系列-4%20multi-head%20attention.md) | `04_multi_head_attention.py` |
| 5 | [残差连接](LLM-handwritten/手写系列-5%20残差连接.md) | `05_residual_gradient.py`、`05_residual_stream_sum.py` |
| 6 | [LayerNorm](LLM-handwritten/手写系列-6%20LayerNorm.md) | `06_layernorm_handwritten.py`、`06_prenorm_experiment.py` |
| 7 | [位置编码](LLM-handwritten/手写系列-7%20位置编码.md) | `07_attention_no_position.py`、`07_sinusoidal_pe.py` |
| 8 | [RoPE](LLM-handwritten/手写系列-8%20RoPE.md) | `08_rope.py` |
| 9 | [优化器 SGD到AdamW](LLM-handwritten/手写系列-9%20优化器%20SGD到AdamW.md) | `09_optimizers_from_scratch.py` |
| 10 | [学习率调度与梯度裁剪](LLM-handwritten/手写系列-10%20学习率调度与梯度裁剪.md) | `10_lr_schedule_and_warmup.py` |
| 11 | [权重初始化](LLM-handwritten/手写系列-11%20权重初始化.md) | `11_weight_init.py` |
| 12 | [Tokenizer与BPE](LLM-handwritten/手写系列-12%20Tokenizer与BPE.md) | `12_bpe_from_scratch.py` |
| 13 | [采样 贪心 top-k top-p](LLM-handwritten/手写系列-13%20采样%20贪心%20top-k%20top-p.md) | `13_sampling.py` |
| 14 | [参数量估算](LLM-handwritten/手写系列-14%20参数量估算.md) | `14_param_count.py` |
| 15 | [训练与推理的区别 与 KV cache](LLM-handwritten/手写系列-15%20训练与推理的区别%20与%20KV%20cache.md) | `15_kv_cache.py` |
| 16 | [SVD与低秩近似](LLM-handwritten/手写系列-16%20SVD与低秩近似.md) | `16_svd_low_rank.py` |
| 17 | [LoRA](LLM-handwritten/手写系列-17%20LoRA.md) | `17_lora.py` |
| 18 | [SFT与对话模板](LLM-handwritten/手写系列-18%20SFT与对话模板.md) | `18_sft_chat_template.py` |
| 19 | [DPO](LLM-handwritten/手写系列-19%20DPO.md) | `19_dpo.py` |
| 20 | [量化](LLM-handwritten/手写系列-20%20量化.md) | `20_quantization.py` |
| 21 | [模型评估](LLM-handwritten/手写系列-21%20模型评估.md) | `21_evaluation.py` |

公共模块:`tiny_gpt.py`(最小 GPT,14、15、17–21 使用)、`toy_capitals.py`(国家首都玩具任务,18–21 使用)。

### 怎么跑

```bash
cd LLM-handwritten/code
./run.sh                      # 列出所有脚本
./run.sh 05_residual_gradient.py
```

`run.sh` 用 `uv` 调用仓库里 `exercises/` 的环境(需要 torch、numpy)。

18–21 第一次运行会预训练一个小模型,大约 1 分钟,结果缓存在 `code/.cache/`(不进 git),之后直接读取。

---

## 概念索引

想查某个概念时从这里找。

### 数学

| 概念 | 笔记 |
|---|---|
| 向量、点积 | [理解点积-dot product](linear-algebra/理解点积-dot%20product.md)、[矩阵投影 projection vs 点积 projection](linear-algebra/矩阵投影%20projection%20vs%20点积%20projection.md)、[LLM 中为什么 embedding 是向量](linear-algebra/LLM%20中为什么%20embedding%20是向量.md) |
| 矩阵乘法 = 空间变换 | [[重要]矩阵=空间变换几何直觉详解](linear-algebra/%5B重要%5D矩阵=空间变换几何直觉详解.md)、[矩阵乘法几何直觉](linear-algebra/矩阵乘法几何直觉.md)、[如何理解矩阵乘法是空间变换](linear-algebra/如何理解矩阵乘法是空间变换.md)、[为什么矩阵乘法必须是 MxP 和 PxN](linear-algebra/为什么矩阵乘法必须是%20MxP%20和%20PxN.md)、[矩阵表达数据和关系](linear-algebra/矩阵表达数据和关系.md) |
| 张量与 shape | [张量 一眼看懂 shape 在空间上代表什么](linear-algebra/张量%20一眼看懂%20shape%20在空间上代表什么.md)、[理解LLM里面的线代维度 (batch, seq_len, hidden_dim)](linear-algebra/理解LLM里面的线代维度%20%28batch,%20seq_len,%20hidden_dim%29.md)、[张量 Multi-head attention](linear-algebra/张量%20Multi-head%20attention.md) |
| 行列式、逆、秩 | [解释矩阵行列式det](linear-algebra/det/解释矩阵行列式det.md)、[解释矩阵的逆](linear-algebra/解释矩阵的逆.md)、[解释矩阵的秩](linear-algebra/解释矩阵的秩.md) |
| 特征值、特征向量 | [矩阵特征值解释](linear-algebra/eigenvalue/矩阵特征值解释.md)、[矩阵特征值-求解全部特征值](linear-algebra/eigenvalue/矩阵特征值-求解全部特征值.md)、[特征分解和幂迭代](linear-algebra/eigenvalue/pagerank-explain/特征分解和幂迭代.md)、[特征值-特征向量以及他们在LLM的角色](linear-algebra/特征值-特征向量以及他们在LLM的角色.md) |
| SVD、低秩近似 | [手写-16](LLM-handwritten/手写系列-16%20SVD与低秩近似.md) |
| 导数、梯度 | [导数概念回顾](calculus/导数概念回顾.md)、[LLM 微积分入门](calculus/LLM%20微积分入门.md)、[LLM 梯度介绍](calculus/LLM%20梯度介绍.md)、[LLM 梯度介绍2](calculus/LLM%20梯度介绍2.md) |
| 链式法则 | [链式法则求导](calculus/链式法则求导.md)、[LLM链式法则介绍](calculus/LLM链式法则介绍.md) |
| 指数、对数、e | [exp-intro](exp/exp-intro.md)、[为什么自然对数一定要用 e](exp/为什么自然对数一定要用%20e.md)、[讲解对数把幂运算变成乘法](exp/讲解对数把幂运算变成乘法.md)、[指数和对数的导数公式(claude)](exp/指数和对数的导数公式%28claude%29.md) |
| sigmoid | [sigmoid函数](exp/sigmoid函数.md)、[sigmoid求导](exp/sigmoid求导.md)、[Sigmoid 函数的由来与应用](calculus/Sigmoid%20函数的由来与应用.md) |
| 旋转矩阵、欧拉公式 | [解释二维旋转矩阵](三角函数/解释二维旋转矩阵.md)、[学习欧拉公式](三角函数/学习欧拉公式.md) |
| 方差 | [方差公式来源](probability/方差公式来源.md) |
| 条件概率、最大似然 | [1-为什么语言模型是条件概率的连乘](probability/1-为什么语言模型是条件概率的连乘.md)、[2-为什么最小化交叉熵就是最大似然](probability/2-为什么最小化交叉熵就是最大似然.md)、[1-条件概率vs贝叶斯推理](probability/qna/1-条件概率vs贝叶斯推理.md) |
| 熵、交叉熵、KL、困惑度 | [3-熵、交叉熵、KL散度是什么关系](probability/3-熵、交叉熵、KL散度是什么关系.md)、[4-困惑度为k是什么意思](probability/4-困惑度为k是什么意思.md)、[理解LLM的cross-entropy](calculus/理解LLM的cross-entropy.md) |

### 神经网络与训练

| 概念 | 笔记 |
|---|---|
| 线性回归、MLP | [手写-1](LLM-handwritten/手写系列-1%20Linear%20regression.md)、[手写-2](LLM-handwritten/手写系列-2%20MLP.md) |
| 激活函数 | [3-给初学者解释神经网络的激活函数](LLM-phase-2-NeuralNetwork/3-给初学者解释神经网络的激活函数.md) |
| 反向传播 | [5-为什么反向传播可以高效算出每一层的贡献(链式法则直觉版)](LLM-phase-2-NeuralNetwork/5-为什么反向传播可以高效算出每一层的贡献%28链式法则直觉版%29.md)、[6-最小反向传播例子](LLM-phase-2-NeuralNetwork/6-最小反向传播例子.md)、[7-多参数反向传播例子](LLM-phase-2-NeuralNetwork/7-多参数反向传播例子.md) |
| 损失函数:MSE、BCE、交叉熵 | [介绍MSE (均方误差) 损失](calculus/介绍MSE%20%28均方误差%29%20损失.md)、[解释BCE](exp/解释BCE.md)、[BCE Loss + Sigmoid](LLM-phase-2-NeuralNetwork/BCE%20Loss%20+%20Sigmoid.md)、[理解LLM的cross-entropy](calculus/理解LLM的cross-entropy.md) |
| 优化器:SGD、Adam、AdamW | [手写-9](LLM-handwritten/手写系列-9%20优化器%20SGD到AdamW.md) |
| 学习率调度、warmup、梯度裁剪 | [手写-10](LLM-handwritten/手写系列-10%20学习率调度与梯度裁剪.md) |
| 权重初始化 | [手写-11](LLM-handwritten/手写系列-11%20权重初始化.md) |
| PyTorch 用法 | [介绍pytorch基础概念和工具](LLM-pytorch/介绍pytorch基础概念和工具.md)、[nn.Module 和 nn.Linear区别](LLM-pytorch/nn.Module%20和%20nn.Linear区别.md)、[LLM Broadcasting 解释](LLM-pytorch/LLM%20Broadcasting%20解释.md)、[理解 pytorch einsum](LLM-pytorch/理解%20pytorch%20einsum.md)、[PyTorch 基础技巧](LLM-pytorch/PyTorch%20基础技巧.md) |

### Transformer

| 概念 | 笔记 |
|---|---|
| Tokenizer、BPE | [手写-12](LLM-handwritten/手写系列-12%20Tokenizer与BPE.md) |
| Embedding | [LLM 中为什么 embedding 是向量](linear-algebra/LLM%20中为什么%20embedding%20是向量.md)、[LLM embedding矩阵转换是否准备给attention打分](linear-algebra/LLM%20embedding矩阵转换是否准备给attention打分.md) |
| Attention、QKᵀ | [手写-3](LLM-handwritten/手写系列-3%20single-head%20attention.md)、[手写-4](LLM-handwritten/手写系列-4%20multi-head%20attention.md)、[理解LLM Transformer QK^T](linear-algebra/理解LLM%20Transformer%20QK^T.md)、[Attention QK维度解析](linear-algebra/Attention%20QK维度解析.md) |
| softmax、temperature | [Attention Softmax 学习](calculus/Attention%20Softmax%20学习.md)、[理解LLM softmax的temperature](calculus/理解LLM%20softmax的temperature.md)、[LLM softmax涉及哪些数学知识](LLM-phase-1/LLM%20softmax涉及哪些数学知识.md) |
| 残差连接、LayerNorm | [手写-5](LLM-handwritten/手写系列-5%20残差连接.md)、[手写-6](LLM-handwritten/手写系列-6%20LayerNorm.md) |
| 位置编码、RoPE | [手写-7](LLM-handwritten/手写系列-7%20位置编码.md)、[手写-8](LLM-handwritten/手写系列-8%20RoPE.md) |
| 输出层与词表 | [Attention与最终预测词汇表](linear-algebra/Attention与最终预测词汇表.md) |
| 上下文长度与记忆 | [Attention与GPT记忆](linear-algebra/Attention与GPT记忆.md)、[Attention与长文处理](linear-algebra/Attention与长文处理.md) |
| 参数量估算 | [手写-14](LLM-handwritten/手写系列-14%20参数量估算.md) |

### 推理、微调与评估

| 概念 | 笔记 |
|---|---|
| 采样:贪心、top-k、top-p | [手写-13](LLM-handwritten/手写系列-13%20采样%20贪心%20top-k%20top-p.md) |
| 训练与推理的区别、KV cache | [手写-15](LLM-handwritten/手写系列-15%20训练与推理的区别%20与%20KV%20cache.md) |
| LoRA | [手写-16](LLM-handwritten/手写系列-16%20SVD与低秩近似.md)、[手写-17](LLM-handwritten/手写系列-17%20LoRA.md) |
| SFT、对话模板 | [手写-18](LLM-handwritten/手写系列-18%20SFT与对话模板.md) |
| DPO、RLHF | [手写-19](LLM-handwritten/手写系列-19%20DPO.md) |
| 量化 | [手写-20](LLM-handwritten/手写系列-20%20量化.md) |
| 评估、困惑度、数据污染 | [手写-21](LLM-handwritten/手写系列-21%20模型评估.md)、[4-困惑度为k是什么意思](probability/4-困惑度为k是什么意思.md) |
| LLM 是不是"超级输入法" | [2-输入法与贝叶斯定理](probability/qna/2-输入法与贝叶斯定理.md)、[3-LLM是超级版输入法吗](probability/qna/3-LLM是超级版输入法吗.md) |
| 调试模型 | [debug_cases](LLM-phase-4-nanoGPT/debug_cases/README.md) |

---

## 其他目录

| 目录 | 内容 |
|---|---|
| [](LLM-phase-3-DeepLearning/) | 深度学习知识点汇总(1 篇) |
| [](machine-learning/) | 机器学习基础知识点(1 篇) |
| [](market-making/) | 做市的数学:随机过程、HJB(与 LLM 主线无关) |
| [](timeseries/) | 时间序列模型:AR、MA、ARIMA、GARCH、Kalman(与 LLM 主线无关) |
| [](三角函数/) | 三角函数、欧拉公式、旋转矩阵(RoPE 的前置) |
| [](图形学/) | 二维空间里点的移动(1 篇) |
