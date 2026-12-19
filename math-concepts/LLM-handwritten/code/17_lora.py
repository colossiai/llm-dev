"""手写系列-17:手写 LoRA。

1. 手写 LoRALinear:冻结原权重,只训练两个小矩阵 A、B
2. 初始化:B = 0,所以一开始输出和原模型完全相同
3. 实验:真实的权重变化是秩 2 时,不同的 r 能学到什么程度
4. 反例:真实变化是满秩时,LoRA 学不全
5. 合并:训练完把 BA 加回 W,推理没有额外开销
6. 给 GPT-2 small 规模的模型套上 LoRA,数一数要训练多少参数

运行:
    ./run.sh 17_lora.py
"""
import math
import torch
import torch.nn as nn

from tiny_gpt import GPT


class LoRALinear(nn.Module):
    """包住一个现成的 nn.Linear:输出 = 原输出 + (alpha / r) · x A^T B^T"""

    def __init__(self, base: nn.Linear, r: int, alpha: float):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False                                   # 冻结原权重
        self.A = nn.Parameter(torch.randn(r, base.in_features) / math.sqrt(base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, r))      # B 从 0 开始
        self.scale = alpha / r

    def delta(self):                                                  # ΔW,形状同 base.weight
        return self.scale * self.B @ self.A

    def forward(self, x):
        return self.base(x) + self.scale * (x @ self.A.T) @ self.B.T  # 不需要真的拼出 d×d 的 ΔW

    @torch.no_grad()
    def merge(self):
        """把 ΔW 加进原权重,返回一个普通的 Linear。"""
        self.base.weight += self.delta()
        return self.base


def trainable(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


def fit(layer, X, Y, steps=1500, lr=1e-2):
    opt = torch.optim.Adam([p for p in layer.parameters() if p.requires_grad], lr=lr)
    for _ in range(steps):
        loss = ((layer(X) - Y) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return ((layer(X) - Y) ** 2).mean().item()


def make_task(d, true_rank, seed=0):
    """'预训练'权重 W0,新任务的真实权重 = W0 + 一个秩为 true_rank 的变化。"""
    g = torch.Generator().manual_seed(seed)
    W0 = torch.randn(d, d, generator=g) / math.sqrt(d)
    dW = torch.randn(d, true_rank, generator=g) @ torch.randn(true_rank, d, generator=g) / d
    X = torch.randn(2000, d, generator=g)
    return W0, dW, X, X @ (W0 + dW).T


def pretrained_linear(W0):
    layer = nn.Linear(W0.size(1), W0.size(0), bias=False)
    with torch.no_grad():
        layer.weight.copy_(W0)
    return layer


if __name__ == "__main__":
    torch.manual_seed(0)
    d = 64

    print(f"--- 1. 参数量(d = {d})---")
    full = d * d
    print(f"{'':<12}{'可训练参数':>12}{'占全量的比例':>14}")
    print(f"{'全量微调':<12}{full:>14,}{1:>16.1%}")
    for r in (1, 2, 4, 8):
        n = trainable(LoRALinear(nn.Linear(d, d, bias=False), r, alpha=r))
        print(f"{'LoRA r=' + str(r):<12}{n:>14,}{n / full:>16.1%}")

    print("\n--- 2. 初始化:B = 0 → 一开始什么都没改 ---")
    W0, dW, X, Y = make_task(d, true_rank=2)
    base = pretrained_linear(W0)
    before = base(X)
    lora = LoRALinear(base, r=4, alpha=4)
    print("套上 LoRA 后输出和原来相同?", torch.allclose(lora(X), before))
    print(f"新任务上的初始 loss(还没训练)= {((lora(X) - Y) ** 2).mean().item():.4f}")

    print("\n--- 3. 真实变化是秩 2:不同的 r 能学到什么程度 ---")
    print(f"{'方法':<12}{'可训练参数':>12}{'训练后 loss':>14}{'学到的 ΔW 的秩':>16}")
    layer = pretrained_linear(W0)
    for p in layer.parameters():
        p.requires_grad = True
    loss = fit(layer, X, Y)
    learned = layer.weight.detach() - W0
    S = torch.linalg.svdvals(learned)
    print(f"{'全量微调':<12}{d * d:>14,}{loss:>16.2e}{int((S > 0.01 * S[0]).sum()):>14}")
    print("   全量微调学到的 ΔW 的前 5 个奇异值:", " ".join(f"{s:.3f}" for s in S[:5].tolist()))
    for r in (1, 2, 4, 8):
        lora = LoRALinear(pretrained_linear(W0), r, alpha=r)
        loss = fit(lora, X, Y)
        S = torch.linalg.svdvals(lora.delta().detach())
        print(f"{'LoRA r=' + str(r):<12}{trainable(lora):>14,}{loss:>16.2e}{int((S > 0.01 * S[0]).sum()):>14}")

    print("\n--- 4. 反例:真实变化是满秩(秩 64)---")
    W0f, dWf, Xf, Yf = make_task(d, true_rank=64, seed=1)
    print(f"还没训练时的 loss = {((Xf @ W0f.T - Yf) ** 2).mean().item():.4f}")
    for r in (2, 8, 32):
        lora = LoRALinear(pretrained_linear(W0f), r, alpha=r)
        print(f"LoRA r={r:<3} 训练后 loss = {fit(lora, Xf, Yf):.4f}")

    print("\n--- 5. 合并:把 BA 加回 W ---")
    lora = LoRALinear(pretrained_linear(W0), 2, alpha=2)
    fit(lora, X, Y)
    out_lora = lora(X)
    merged = lora.merge()
    print("合并后是普通的", type(merged).__name__, " 输出和合并前相同?", torch.allclose(merged(X), out_lora, atol=1e-5))
    print(f"要保存的适配器:A {tuple(lora.A.shape)} + B {tuple(lora.B.shape)} = {lora.A.numel() + lora.B.numel()} 个数;"
          f"完整权重是 {d * d} 个数")

    print("\n--- 6. 给 GPT-2 small 规模的模型套 LoRA(r = 8,套在每层注意力的 c_attn 上)---")
    model = GPT(vocab_size=50257, block_size=1024, n_layer=12, n_head=12, n_embd=768)
    total = sum(p.numel() for p in model.parameters())
    for p in model.parameters():
        p.requires_grad = False                                       # 先全部冻结
    for block in model.blocks:
        block.attn.c_attn = LoRALinear(block.attn.c_attn, r=8, alpha=16)
    n = trainable(model)
    print(f"模型总参数 {total:,}   可训练参数 {n:,}   占 {n / total:.2%}")
    print(f"每层:A 是 8×768,B 是 2304×8,共 {8 * 768 + 2304 * 8:,};12 层 = {12 * (8 * 768 + 2304 * 8):,}")
    print(f"适配器文件大小(FP32)≈ {n * 4 / 1e6:.1f} MB;完整模型 ≈ {total * 4 / 1e6:.0f} MB")
    x = torch.randint(0, 50257, (1, 8))
    print("套上 LoRA 后模型还能正常前向:", tuple(model(x).shape))
