"""手写系列-8:手写 RoPE(旋转位置编码)。

1. 二维手算:打分只取决于相对位置 m - n
2. 高维实现:两两配对,每对一个频率
3. 验证:旋转不改变向量长度;整体平移位置,打分矩阵不变

运行:
    ./run.sh 08_rope.py
"""
import math
import torch


def rotate_2d(v, angle):
    c, s = math.cos(angle), math.sin(angle)
    R = torch.tensor([[c, -s], [s, c]])
    return R @ v


def rope(x, positions, base=10000.0):
    """x: (T, d),d 为偶数;positions: (T,)。返回按位置旋转后的 x。"""
    d = x.size(-1)
    freq = base ** (-torch.arange(0, d, 2).float() / d)      # (d/2,)
    angle = positions.float().unsqueeze(1) * freq            # (T, d/2)
    cos, sin = angle.cos(), angle.sin()
    x1, x2 = x[:, 0::2], x[:, 1::2]                          # 每对的两个分量
    out = torch.empty_like(x)
    out[:, 0::2] = x1 * cos - x2 * sin
    out[:, 1::2] = x1 * sin + x2 * cos
    return out


if __name__ == "__main__":
    print("--- 1. 二维手算 ---")
    q, k, theta = torch.tensor([1.0, 2.0]), torch.tensor([3.0, 1.0]), 0.5
    print("不加位置时 q · k =", (q @ k).item())
    for m, n in ((1, 0), (5, 4), (101, 100), (0, 0), (3, 0), (0, 3)):
        score = rotate_2d(q, m * theta) @ rotate_2d(k, n * theta)
        print(f"q 在位置 {m:>3},k 在位置 {n:>3}  (m-n = {m - n:>2})  打分 = {score.item():.3f}")

    print("\n--- 2. 高维:旋转不改变长度 ---")
    torch.manual_seed(0)
    T, d = 6, 8
    q, k = torch.randn(T, d), torch.randn(T, d)
    pos = torch.arange(T)
    print("旋转前长度:", q.norm(dim=-1).numpy().round(3))
    print("旋转后长度:", rope(q, pos).norm(dim=-1).numpy().round(3))

    print("\n--- 3. 整体平移位置,打分矩阵不变 ---")
    s0 = rope(q, pos) @ rope(k, pos).T
    s1 = rope(q, pos + 1000) @ rope(k, pos + 1000).T
    print("位置 0..5 的打分矩阵第一行   :", s0[0].numpy().round(3))
    print("位置 1000..1005 的打分矩阵第一行:", s1[0].numpy().round(3))
    print("两个打分矩阵相同?", torch.allclose(s0, s1, atol=1e-3))

    print("\n--- 4. 对比:同一对 q、k,距离不同,打分不同 ---")
    q1, k1 = q[:1], k[:1]
    for dist in (0, 1, 2, 5, 20):
        s = rope(q1, torch.tensor([dist])) @ rope(k1, torch.tensor([0])).T
        print(f"距离 {dist:>2}  打分 = {s.item():.3f}")
