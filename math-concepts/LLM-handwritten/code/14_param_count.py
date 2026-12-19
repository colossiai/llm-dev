"""手写系列-14:参数量估算。

1. 逐项数 GPT-2 small 的参数,和真实模型对比
2. 参数都在哪:embedding / 注意力 / MLP 各占多少
3. 经验公式:每层约 12 C^2
4. 层数翻倍 vs 宽度翻倍
5. 参数量 → 占多少内存

运行:
    ./run.sh 14_param_count.py
"""
from tiny_gpt import GPT


def count_params(V, T, L, C, tied=True):
    """按结构逐项计算。返回各部分的参数量。"""
    attn = (C * 3 * C + 3 * C) + (C * C + C)          # c_attn(Q、K、V)+ c_proj,含偏置
    mlp = (C * 4 * C + 4 * C) + (4 * C * C + C)       # 扩到 4C,再压回 C
    ln = 2 * C                                        # γ 和 β
    parts = {
        "token embedding  V×C": V * C,
        "位置 embedding   T×C": T * C,
        "注意力  × L": attn * L,
        "MLP     × L": mlp * L,
        "LayerNorm(每层 2 个 + 最后 1 个)": ln * (2 * L + 1),
        "输出层": 0 if tied else V * C,
    }
    return parts


def human(n):
    return f"{n / 1e9:.2f} B" if n >= 1e9 else f"{n / 1e6:.2f} M"


if __name__ == "__main__":
    V, T, L, C = 50257, 1024, 12, 768

    print("--- 1. GPT-2 small:词表 50257,上下文 1024,12 层,C = 768 ---")
    parts = count_params(V, T, L, C)
    total = sum(parts.values())
    for name, n in parts.items():
        print(f"{name:<34}{n:>14,}   {n / total:6.1%}")
    print(f"{'合计':<34}{total:>14,}")
    model = GPT(V, T, L, 12, C)
    real = sum(p.numel() for p in model.parameters())
    print(f"{'真实模型 sum(p.numel())':<34}{real:>14,}   一致? {real == total}")

    print("\n--- 2. 一个 Block 里面 ---")
    attn = (C * 3 * C + 3 * C) + (C * C + C)
    mlp = (C * 4 * C + 4 * C) + (4 * C * C + C)
    print(f"注意力  Q、K、V 三个矩阵 3C² + 输出投影 C²   = {attn:>10,}   ≈ 4C² = {4 * C * C:,}")
    print(f"MLP     C→4C 是 4C²,4C→C 又是 4C²           = {mlp:>10,}   ≈ 8C² = {8 * C * C:,}")
    print(f"LayerNorm 两个,各 2C                          = {4 * C:>10,}")
    print(f"一个 Block 合计 {attn + mlp + 4 * C:,}   ≈ 12C² = {12 * C * C:,}   MLP 占 {mlp / (attn + mlp + 4 * C):.1%}")

    print("\n--- 3. 经验公式:总量 ≈ 12·L·C² + V·C ---")
    print(f"{'模型':<14}{'L':>4}{'C':>6}{'精确值':>16}{'经验公式':>16}{'误差':>8}{'embedding 占比':>16}")
    for name, l, c in (("GPT-2 small", 12, 768), ("GPT-2 medium", 24, 1024),
                       ("GPT-2 large", 36, 1280), ("GPT-2 xl", 48, 1600)):
        exact = sum(count_params(V, T, l, c).values())
        approx = 12 * l * c * c + V * c
        print(f"{name:<14}{l:>4}{c:>6}{exact:>16,}{approx:>16,}{approx / exact - 1:>8.2%}{V * c / exact:>14.1%}")

    print("\n--- 4. 层数翻倍 vs 宽度翻倍(只看 Block 部分)---")
    base = 12 * 12 * 768 ** 2
    print(f"基准      L=12, C=768    {human(base)}")
    print(f"层数翻倍  L=24, C=768    {human(12 * 24 * 768 ** 2)}   ×{12 * 24 * 768 ** 2 / base:.0f}")
    print(f"宽度翻倍  L=12, C=1536   {human(12 * 12 * 1536 ** 2)}   ×{12 * 12 * 1536 ** 2 / base:.0f}")

    print("\n--- 5. 字符级莎士比亚(nanoGPT 配置:词表 65,上下文 256,6 层,C = 384)---")
    parts = count_params(65, 256, 6, 384)
    total_char = sum(parts.values())
    real_char = sum(p.numel() for p in GPT(65, 256, 6, 6, 384).parameters())
    print(f"公式 {total_char:,}   真实 {real_char:,}   一致? {total_char == real_char}")
    print(f"其中 embedding 只有 {65 * 384 + 256 * 384:,},占 {(65 * 384 + 256 * 384) / total_char:.1%}")

    print("\n--- 6. 参数量 → 内存 ---")
    print(f"{'模型':<16}{'参数量':>12}{'FP32':>12}{'FP16':>12}{'4 bit':>12}{'训练时(FP32×4)':>18}")
    for name, n in (("字符级 GPT", total_char), ("GPT-2 small", total), ("7B 模型", 7e9), ("70B 模型", 70e9)):
        gb = lambda b: f"{n * b / 1e9:.2f} GB" if n * b >= 1e9 else f"{n * b / 1e6:.0f} MB"
        print(f"{name:<16}{human(n):>12}{gb(4):>12}{gb(2):>12}{gb(0.5):>12}{gb(16):>18}")
    print("训练时 ×4:参数本身 + 梯度 + Adam 的 m 和 v(不含激活值占用的内存)")
