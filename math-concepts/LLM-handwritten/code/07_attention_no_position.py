"""手写系列-7 Step 1:没有位置信息时,attention 分不清词序。

对比 "狗 咬 人 。" 和 "人 咬 狗 。":
- 不加位置编码:最后一个位置的输出完全相同
- 加上位置编码:输出不同

运行:
    ./run.sh 07_attention_no_position.py
"""
import math
import torch
import torch.nn as nn

torch.manual_seed(0)
C = 8
vocab = {"狗": 0, "咬": 1, "人": 2, "。": 3}
wte = nn.Embedding(len(vocab), C)       # token embedding
wpe = nn.Embedding(16, C)               # 可学习的位置 embedding
Wq, Wk, Wv = (nn.Linear(C, C, bias=False) for _ in range(3))


def causal_attention(x):                # x: (T, C),单头,带因果 mask
    T = x.size(0)
    q, k, v = Wq(x), Wk(x), Wv(x)
    att = q @ k.T / math.sqrt(C)
    att = att.masked_fill(torch.tril(torch.ones(T, T)) == 0, float("-inf"))
    return torch.softmax(att, dim=-1) @ v


def encode(sentence, use_pos):
    idx = torch.tensor([vocab[w] for w in sentence.split()])
    x = wte(idx)
    if use_pos:
        x = x + wpe(torch.arange(len(idx)))
    return causal_attention(x)


a, b = "狗 咬 人 。", "人 咬 狗 。"
for use_pos in (False, True):
    out_a, out_b = encode(a, use_pos), encode(b, use_pos)
    print(f"\n===== 位置编码 = {use_pos} =====")
    print(f"'{a}' 最后位置:", out_a[-1].detach().numpy().round(3))
    print(f"'{b}' 最后位置:", out_b[-1].detach().numpy().round(3))
    print("两句的最后位置输出相同?", torch.allclose(out_a[-1], out_b[-1], atol=1e-6))
