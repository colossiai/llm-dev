"""手写系列-3:手写 single-head attention。

1. 笔记里的打分表:缩放 → softmax,核对笔记的数字
2. 用笔记的 X 完整跑一遍,打印每一步的形状
3. 验证:每行权重和为 1;输出 = 对 V 的加权平均;和 PyTorch 官方实现一致
4. 为什么除以 sqrt(d_k):维度越高,不缩放的 softmax 越接近 one-hot
5. 预告:加上因果 mask

运行:
    ./run.sh 03_single_head_attention.py
"""
import numpy as np
import torch
import torch.nn.functional as F


def softmax(x):
    x = x - np.max(x, axis=-1, keepdims=True)       # 减去最大值,防止 exp 溢出
    e = np.exp(x)
    return e / e.sum(axis=-1, keepdims=True)


def attention(X, WQ, WK, WV, mask=None):
    Q, K, V = X @ WQ, X @ WK, X @ WV                # 各 (T, d)
    scores = Q @ K.T / np.sqrt(K.shape[-1])         # (T, T)
    if mask is not None:
        scores = np.where(mask, scores, -np.inf)    # 不许看的位置填 -inf
    weights = softmax(scores)                       # (T, T),每行和为 1
    return weights @ V, weights, (Q, K, V)


if __name__ == "__main__":
    np.set_printoptions(precision=3, suppress=True)
    tokens = ["I", "love", "AI"]

    print("--- 1. 笔记里的打分表 ---")
    scores = np.array([[5.0, 2.0, 7.0], [1.0, 9.0, 4.0], [3.0, 5.0, 8.0]])
    print("原始打分 QK^T:\n", scores)
    print("除以 sqrt(4) = 2:\n", scores / 2)
    print("按行 softmax:\n", softmax(scores / 2))
    print("每行之和:", softmax(scores / 2).sum(axis=-1))

    print("\n--- 2. 用笔记的 X 完整跑一遍 ---")
    X = np.array([[1.0, 0, 1, 0], [0, 2, 0, 1], [1, 1, 1, 1]])      # (3, 4)
    rng = np.random.default_rng(0)
    WQ, WK, WV = (rng.normal(size=(4, 4)) for _ in range(3))
    out, weights, (Q, K, V) = attention(X, WQ, WK, WV)
    print(f"X {X.shape} → Q {Q.shape}, K {K.shape}, V {V.shape}")
    print(f"Q @ K.T → 打分 {(Q @ K.T).shape} → 权重 {weights.shape} → 输出 {out.shape}")
    print("注意力权重(第 i 行 = token i 看每个 token 的比例):")
    for name, row in zip(tokens, weights):
        print(f"  {name:<5}", row)

    print("\n--- 3. 验证 ---")
    print("每行权重之和:", weights.sum(axis=-1))
    manual = sum(weights[0, j] * V[j] for j in range(3))
    print("输出(I)             :", out[0])
    print("Σ 权重 × V,手动加权 :", manual, " 一致?", np.allclose(out[0], manual))
    ref = F.scaled_dot_product_attention(torch.tensor(Q), torch.tensor(K), torch.tensor(V)).numpy()
    print("和 F.scaled_dot_product_attention 一致?", np.allclose(out, ref))

    print("\n--- 4. 为什么除以 sqrt(d_k) ---")
    print(f"{'d_k':>5}{'打分的标准差':>14}{'不缩放:最大权重':>18}{'缩放后:最大权重':>18}")
    for d in (4, 16, 64, 256, 1024):
        q, k = rng.normal(size=(200, d)), rng.normal(size=(8, d))      # 200 个 query,各看 8 个 key
        s = q @ k.T
        print(f"{d:>5}{s.std():>16.2f}{softmax(s).max(axis=-1).mean():>22.3f}"
              f"{softmax(s / np.sqrt(d)).max(axis=-1).mean():>22.3f}")
    print("8 个 key 完全均匀时最大权重是 0.125;接近 1 表示几乎只看一个(one-hot)")

    print("\n--- 5. 预告:因果 mask(每个 token 只能看自己和前面)---")
    mask = np.tril(np.ones((3, 3), dtype=bool))
    _, w_masked, _ = attention(X, WQ, WK, WV, mask)
    for name, row in zip(tokens, w_masked):
        print(f"  {name:<5}", row)
