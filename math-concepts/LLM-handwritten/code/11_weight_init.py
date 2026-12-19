"""手写系列-11:权重初始化。

1. 一层 Linear:输出的标准差 = sqrt(fan_in) * 权重标准差 * 输入标准差
2. 50 层 tanh 网络:三种初始化下,激活值随深度怎么变
3. 50 层 ReLU 网络:Xavier 不够,要用 Kaiming
4. logits 的尺度决定初始 loss:为什么应该约等于 ln(词表大小)
5. 残差网络:为什么输出投影要再除以 sqrt(2 * 层数)

运行:
    ./run.sh 11_weight_init.py
"""
import math
import torch
import torch.nn.functional as F


def deep_net(std_fn, act, depth=50, n=256):
    """每层 x = act(x @ W),返回若干层的激活值标准差。"""
    x = torch.randn(1000, n)
    stds = {}
    for layer in range(1, depth + 1):
        W = torch.randn(n, n) * std_fn(n)
        x = act(x @ W)
        if layer in (1, 5, 10, 25, 50):
            stds[layer] = x.std().item()
    return stds


def show(title, rows):
    print(f"{title:<28}" + "".join(f"{'第' + str(k) + '层':>12}" for k in (1, 5, 10, 25, 50)))
    for name, stds in rows:
        print(f"{name:<28}" + "".join(f"{v:>13.3e}" for v in stds.values()))


if __name__ == "__main__":
    torch.manual_seed(0)

    print("--- 1. 一层 Linear,fan_in = 768,输入标准差 = 1 ---")
    n = 768
    x = torch.randn(10000, n)
    for name, std in (("std = 1.0", 1.0), ("std = 0.02 (GPT-2)", 0.02), ("std = 1/sqrt(n)", 1 / math.sqrt(n))):
        y = x @ (torch.randn(n) * std)
        print(f"{name:<20} 权重标准差 {std:.4f}   输出标准差 实测 {y.std().item():7.3f}   公式 {math.sqrt(n) * std:7.3f}")

    print("\n--- 2. 50 层 tanh 网络(n = 256):激活值的标准差 ---")
    show("初始化", [
        ("std = 0.5/sqrt(n)  偏小", deep_net(lambda n: 0.5 / math.sqrt(n), torch.tanh)),
        ("std = 1/sqrt(n)    Xavier", deep_net(lambda n: 1 / math.sqrt(n), torch.tanh)),
        ("std = 3/sqrt(n)    偏大", deep_net(lambda n: 3 / math.sqrt(n), torch.tanh)),
    ])
    x = torch.tanh(torch.randn(1000, 256) @ (torch.randn(256, 256) * 3 / math.sqrt(256)))
    print(f"偏大时第 1 层:|激活值| > 0.99 的比例 = {(x.abs() > 0.99).float().mean().item():.1%}(tanh 饱和,梯度接近 0)")

    print("\n--- 3. 50 层 ReLU 网络(n = 256):激活值的标准差 ---")
    show("初始化", [
        ("std = 1/sqrt(n)    Xavier", deep_net(lambda n: 1 / math.sqrt(n), torch.relu)),
        ("std = sqrt(2/n)    Kaiming", deep_net(lambda n: math.sqrt(2 / n), torch.relu)),
    ])

    print("\n--- 4. logits 的尺度 → 初始 loss(词表 V = 65,ln 65 = %.3f)---" % math.log(65))
    V = 65
    targets = torch.randint(0, V, (20000,))
    for sigma in (0.0, 0.1, 1.0, 3.0, 10.0):
        logits = torch.randn(20000, V) * sigma
        loss = F.cross_entropy(logits, targets).item()
        print(f"logits 标准差 {sigma:>5}   初始 loss = {loss:7.3f}   相当于困惑度 {math.exp(loss):12.1f}")

    print("\n--- 5. 残差流:12 个 Block(24 个子层),每个子层往主干加一个增量 ---")
    N, C = 12, 768
    for name, std in (("投影 std = 1/sqrt(C)", 1 / math.sqrt(C)),
                      ("投影 std = 1/sqrt(C) / sqrt(2N)", 1 / math.sqrt(C) / math.sqrt(2 * N))):
        x = torch.randn(1000, C)
        start = x.std().item()
        for _ in range(2 * N):
            h = torch.randn(1000, C)                       # 子层内部的输出,标准差约 1
            x = x + h @ (torch.randn(C, C) * std)          # 经过输出投影后写回主干
        print(f"{name:<34} 主干标准差:开始 {start:.3f} → 结束 {x.std().item():.3f}")
    print(f"参考:sqrt(1 + 24) = {math.sqrt(25):.3f},sqrt(1 + 1) = {math.sqrt(2):.3f}")
