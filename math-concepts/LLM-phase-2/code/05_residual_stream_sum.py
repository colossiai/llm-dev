"""手写系列-5 Step 6:验证"最终输出 = 最初输入 + 每一层增量之和"。

运行(在本目录下):
    uv run --project ../../../exercises python 05_residual_stream_sum.py
"""
import torch
import torch.nn as nn

torch.manual_seed(0)
fs = [nn.Linear(4, 4) for _ in range(3)]

x0 = torch.randn(4)
x, deltas = x0, []
for i, f in enumerate(fs, 1):
    d = torch.tanh(f(x))          # 这一层写入残差流的增量(一笔"分录")
    deltas.append(d)
    x = x + d
    print(f"第{i}层增量: {d.detach().numpy().round(3)}")

print("x0            :", x0.numpy().round(3))
print("最终 x        :", x.detach().numpy().round(3))
print("x0 + 增量之和 :", (x0 + sum(deltas)).detach().numpy().round(3))
print("两者相等?     :", torch.allclose(x, x0 + sum(deltas)))
