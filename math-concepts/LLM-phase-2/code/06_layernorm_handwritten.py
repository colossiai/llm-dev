"""手写系列-6 Step 2、3、6:手算 LayerNorm,并和 nn.LayerNorm 对比。

运行(在本目录下):
    uv run --project ../../../exercises python 06_layernorm_handwritten.py
"""
import torch
import torch.nn as nn


class MyLayerNorm(nn.Module):
    def __init__(self, C, eps=1e-5):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(C))
        self.beta = nn.Parameter(torch.zeros(C))
        self.eps = eps

    def forward(self, x):                                    # (..., C)
        mean = x.mean(dim=-1, keepdim=True)                  # (..., 1)
        var = x.var(dim=-1, keepdim=True, unbiased=False)    # 除以 N,不是 N-1
        return self.gamma * (x - mean) / torch.sqrt(var + self.eps) + self.beta


if __name__ == "__main__":
    torch.manual_seed(0)
    x = torch.tensor([2.0, 4.0, 6.0, 8.0])

    print("--- Step 2:手算 ---")
    mean = x.mean()
    var = ((x - mean) ** 2).mean()
    print(f"均值 {mean.item()}  方差 {var.item()}  标准差 {var.sqrt().item():.3f}")
    print("归一化:", ((x - mean) / var.sqrt()).numpy().round(3))

    print("\n--- Step 3:两个不变性 ---")
    ln = MyLayerNorm(4)
    for name, v in (("原始 x", x), ("x * 10", x * 10), ("x + 100", x + 100)):
        print(f"{name:<8}", ln(v).detach().numpy().round(3))

    print("\n--- Step 6:和官方实现对比 ---")
    print("官方    ", nn.LayerNorm(4)(x).detach().numpy().round(3))
    y = torch.randn(2, 3, 8)                                 # (B, T, C)
    print("(B,T,C) 输入结果一致?", torch.allclose(MyLayerNorm(8)(y), nn.LayerNorm(8)(y), atol=1e-6))
    print("C=768 时的参数量:", sum(p.numel() for p in nn.LayerNorm(768).parameters()))
