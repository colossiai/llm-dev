"""手写系列-16:SVD 与低秩近似。

1. 秩 1 矩阵 = 一列 × 一行(外积)
2. SVD:任何矩阵 = 若干个秩 1 矩阵之和,按重要性排好序
3. 奇异值和特征值的关系
4. 截断:只留前 r 项,误差正好是丢掉的奇异值
5. 有结构的矩阵 vs 纯随机矩阵:低秩是"结构"的体现
6. 金融例子:3 个因子驱动的 50 只股票收益率

运行:
    ./run.sh 16_svd_low_rank.py
"""
import torch


def low_rank_approx(A, r):
    """只保留前 r 个奇异值。"""
    U, S, Vh = torch.linalg.svd(A, full_matrices=False)
    return U[:, :r] * S[:r] @ Vh[:r]              # 等价于 U_r @ diag(S_r) @ Vh_r


def energy(S, r):
    """前 r 个奇异值占的"能量"比例(奇异值平方和)。"""
    return (S[:r] ** 2).sum().item() / (S ** 2).sum().item()


if __name__ == "__main__":
    torch.manual_seed(0)
    torch.set_printoptions(precision=3, sci_mode=False, linewidth=120)

    print("--- 1. 秩 1 矩阵:一列 × 一行 ---")
    u = torch.tensor([[1.0], [2.0], [3.0]])                  # (3, 1)
    v = torch.tensor([[1.0, 2.0, 3.0, 4.0]])                 # (1, 4)
    A = u @ v
    print(A)
    print(f"3×4 = 12 个数,但只需要 3 + 4 = 7 个数就能描述;秩 = {torch.linalg.matrix_rank(A).item()}")
    print("每一行都是 [1, 2, 3, 4] 的倍数")

    print("\n--- 2. SVD:A = U Σ V^T = Σ σ_i · u_i · v_i^T ---")
    A = torch.tensor([[4.0, 0.0], [3.0, -5.0]])
    U, S, Vh = torch.linalg.svd(A)
    print("A =\n", A)
    print("奇异值 σ =", S)
    layer1 = S[0] * U[:, :1] @ Vh[:1]
    layer2 = S[1] * U[:, 1:2] @ Vh[1:2]
    print("第 1 层 σ1·u1·v1^T =\n", layer1)
    print("第 2 层 σ2·u2·v2^T =\n", layer2)
    print("两层相加 == A ?", torch.allclose(layer1 + layer2, A, atol=1e-5))

    print("\n--- 3. 奇异值² = A^T A 的特征值 ---")
    eig = torch.linalg.eigvalsh(A.T @ A).flip(0)
    print("A^T A 的特征值:", eig, "  开方:", eig.sqrt(), "  奇异值:", S)

    print("\n--- 4. 截断误差 = 丢掉的奇异值 ---")
    A = torch.randn(6, 5)
    S = torch.linalg.svdvals(A)
    print("奇异值:", S)
    for r in (1, 2, 3, 4, 5):
        err = torch.linalg.norm(A - low_rank_approx(A, r)).item()
        theory = (S[r:] ** 2).sum().sqrt().item()
        print(f"保留前 {r} 个   ||A - A_r|| = {err:.4f}   丢掉的奇异值的平方和开方 = {theory:.4f}")

    print("\n--- 5. 有结构 vs 纯随机(都是 200×100 的矩阵)---")
    structured = torch.randn(200, 5) @ torch.randn(5, 100) + 0.1 * torch.randn(200, 100)   # 秩 5 + 小噪声
    random = torch.randn(200, 100)
    for name, M in (("秩 5 结构 + 噪声", structured), ("纯随机", random)):
        S = torch.linalg.svdvals(M)
        print(f"{name}")
        print("   前 8 个奇异值:", " ".join(f"{s:7.1f}" for s in S[:8].tolist()))
        print("   保留前 r 个时占的能量:", "  ".join(f"r={r}: {energy(S, r):.1%}" for r in (1, 5, 10, 50)))
    full, lr = 200 * 100, 5 * (200 + 100)
    print(f"存储:完整矩阵 {full:,} 个数;秩 5 分解 5×(200+100) = {lr:,} 个数,是原来的 {lr / full:.1%}")

    print("\n--- 6. 金融例子:250 天 × 50 只股票的收益率,由 3 个因子驱动 ---")
    factors = torch.randn(250, 3) * torch.tensor([0.010, 0.005, 0.003])     # 市场、行业、风格 三个因子的日收益
    betas = torch.randn(3, 50) * 0.5 + torch.tensor([[1.0], [0.0], [0.0]])  # 每只股票对三个因子的暴露
    returns = factors @ betas + 0.002 * torch.randn(250, 50)                # 加上个股自己的噪声
    S = torch.linalg.svdvals(returns - returns.mean(dim=0))
    print("前 6 个奇异值:", " ".join(f"{s:.4f}" for s in S[:6].tolist()))
    print("解释的方差比例:", "  ".join(f"前{r}个: {energy(S, r):.1%}" for r in (1, 2, 3, 4, 10)))
    print("前 3 个明显大,第 4 个起断崖式变小 → 数据背后只有 3 个主要因子")
