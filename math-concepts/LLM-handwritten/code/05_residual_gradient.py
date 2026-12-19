"""手写系列-5 Step 5:50 层网络,有残差 vs 没残差。

看两件事:
1. 各层权重收到的梯度大小(没有残差时,离输出越远越小)
2. 残差流里向量的平均长度(有残差时,越往后越长)

运行(在本目录下):
    uv run --project ../../../exercises python 05_residual_gradient.py
"""
import torch
import torch.nn as nn


def run(residual: bool, depth: int = 50, C: int = 64):
    torch.manual_seed(0)
    layers = [nn.Linear(C, C) for _ in range(depth)]
    x = torch.randn(8, C)
    norms = []
    for layer in layers:
        h = torch.tanh(layer(x))
        x = x + h if residual else h
        norms.append(x.norm(dim=-1).mean().item())
    x.pow(2).mean().backward()
    grads = [layer.weight.grad.norm().item() for layer in layers]
    return grads, norms


if __name__ == "__main__":
    show = (1, 10, 25, 50)
    for residual in (False, True):
        grads, norms = run(residual)
        print(f"\n===== residual = {residual} =====")
        print("层      梯度大小        向量平均长度")
        for i in show:
            print(f"{i:>3}    {grads[i - 1]:.3e}      {norms[i - 1]:.2f}")
