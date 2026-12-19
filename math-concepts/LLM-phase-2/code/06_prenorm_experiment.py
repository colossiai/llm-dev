"""手写系列-6 Step 8:LayerNorm 到底稳住了什么。

在 50 层残差网络上对比"只有残差"和"残差 + Pre-Norm":
- 每个子层看到的输入长度
- 残差流(主干)本身的长度

运行(在本目录下):
    uv run --project ../../../exercises python 06_prenorm_experiment.py
"""
import torch
import torch.nn as nn


def run(use_ln: bool, depth: int = 50, C: int = 64):
    torch.manual_seed(0)
    layers = [nn.Linear(C, C) for _ in range(depth)]
    lns = [nn.LayerNorm(C) for _ in range(depth)]
    x = torch.randn(8, C)
    rows = []
    for layer, ln in zip(layers, lns):
        z = ln(x) if use_ln else x          # 子层读到的输入
        x = x + torch.tanh(layer(z))        # 写回主干
        rows.append((z.norm(dim=-1).mean().item(), x.norm(dim=-1).mean().item()))
    return rows


if __name__ == "__main__":
    show = (1, 10, 25, 50)
    for use_ln in (False, True):
        rows = run(use_ln)
        print(f"\n===== LayerNorm = {use_ln} =====")
        print("层      子层输入长度    残差流长度")
        for i in show:
            z, s = rows[i - 1]
            print(f"{i:>3}    {z:>8.2f}        {s:>8.2f}")
    print(f"\n参考:64 个方差为 1 的数,向量长度 = sqrt(64) = {64 ** 0.5:.2f}")
