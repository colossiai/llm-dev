"""手写系列-7 Step 4、5:正弦位置编码的手算和两个性质。

1. C=4 时前几个位置的编码(对照笔记里的手算表)
2. 两个位置编码的点积只取决于距离,不取决于绝对位置
3. PE(pos + k) 可以由 PE(pos) 旋转得到,旋转角只和 k 有关

运行:
    ./run.sh 07_sinusoidal_pe.py
"""
import math
import torch


def sinusoidal_pe(max_len, C, base=10000.0):
    pos = torch.arange(max_len).unsqueeze(1).float()             # (max_len, 1)
    freq = base ** (-torch.arange(0, C, 2).float() / C)          # (C/2,) 每对维度一个频率
    pe = torch.zeros(max_len, C)
    pe[:, 0::2] = torch.sin(pos * freq)                          # 偶数维
    pe[:, 1::2] = torch.cos(pos * freq)                          # 奇数维
    return pe


if __name__ == "__main__":
    print("--- 1. C=4 的手算表 ---")
    pe = sinusoidal_pe(4, 4)
    for p in range(4):
        print(f"pos={p}:", pe[p].numpy().round(3))

    print("\n--- 2. 点积只取决于距离 ---")
    pe = sinusoidal_pe(200, 64)
    for p, q in ((0, 3), (10, 13), (100, 103), (0, 10), (50, 60), (0, 50)):
        print(f"PE({p:>3}) · PE({q:>3}) = {(pe[p] @ pe[q]).item():7.3f}   距离 {q - p}")

    print("\n--- 3. 平移 k 个位置 = 旋转一个只和 k 有关的角度 ---")
    C, k = 4, 5
    pe = sinusoidal_pe(50, C)
    freq = 10000.0 ** (-torch.arange(0, C, 2).float() / C)
    R = torch.zeros(C, C)
    for i, w in enumerate(freq):                                 # 每对维度一个 2x2 旋转块
        c, s = math.cos(k * w), math.sin(k * w)
        R[2 * i:2 * i + 2, 2 * i:2 * i + 2] = torch.tensor([[c, s], [-s, c]])
    for p in (0, 7, 30):
        print(f"PE({p}+{k}) == R_k · PE({p}) ?", torch.allclose(pe[p + k], R @ pe[p], atol=1e-5))
