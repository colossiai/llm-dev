"""
12 - 去掉 LayerNorm 会怎样?

【bug 是什么】
  正确: 每个子层之前先做 LayerNorm, 最后输出前再做一次:
      x = x + self.attn(self.ln1(x))
      x = x + self.ffn(self.ln2(x))
      ...
      x = self.ln_f(x)
  这里故意把所有 LayerNorm 换成"什么都不做"(nn.Identity), 残差连接保留:
      x = x + self.attn(x)            # 🐞 没有 ln1
      x = x + self.ffn(x)             # 🐞 没有 ln2

【❓ 先别往下看 —— 先预测(写在纸上)】
  1. 默认的 3 层、lr=3e-3, 去掉 LayerNorm 后 loss 会差很多吗?
  2. 加深到 6 层呢?
  3. 层数不变, 只把学习率调大到 1e-2 呢?有 LayerNorm 的版本还稳吗?

【怎么跑】
  uv run --project ../../../exercises python 12_no_layernorm.py --epochs 1000 [--plot]

【对应笔记】
  math-concepts/LLM-handwritten/手写系列-6 LayerNorm.md
"""

import shared


def fmt(v):
    if v != v:
        return "nan"
    return f"{v:.4f}" if v < 100 else f"{v:.1e}"


def main():
    args = shared.parse_args()
    data, vocab_size, encode, decode = shared.make_data()

    shared.set_seed()
    m_ok = shared.build_model(vocab_size)                           # 正确: 有 LayerNorm
    ok = shared.train(m_ok, data, epochs=args.epochs)

    shared.set_seed()
    m_bad = shared.build_model(vocab_size, use_layernorm=False)     # 🐞 去掉 LayerNorm
    bad = shared.train(m_bad, data, epochs=args.epochs)

    shared.report(ok, bad, m_ok, m_bad, encode, decode,
                  title="12 去掉 LayerNorm (3 层, lr=3e-3)", plot=args.plot)

    # ---- 探针: 把条件变苛刻一点 ----
    probe_epochs = min(args.epochs, 1000)
    print(f"\n--- 探针: 加深 / 加大学习率 (各训练 {probe_epochs} 步) ---")
    print(f"{'层数':>4} | {'lr':>6} | {'✅ 有 LN 最终':>12} | {'🐞 无 LN 最终':>12} | {'🐞 无 LN 途中最大':>16}")
    for n_layers, lr in ((3, 3e-3), (6, 3e-3), (3, 1e-2), (3, 3e-2)):
        row = []
        for use_layernorm in (True, False):
            shared.set_seed()
            m = shared.build_model(vocab_size, n_layers=n_layers, use_layernorm=use_layernorm)
            row.append(shared.train(m, data, epochs=probe_epochs, lr=lr))
        finite = [v for v in row[1] if v == v]
        print(f"{n_layers:>6} | {lr:>6} | {fmt(row[0][-1]):>14} | {fmt(row[1][-1]):>14} | {fmt(max(finite)):>18}")


if __name__ == "__main__":
    main()


# ============================================================
# ✅ 现象解释(答案) —— 验证完预测再看
# ============================================================
# 现象(实测, --epochs 1000):
#   - 默认配置(3 层, lr=3e-3): 几乎没差别。loss 0.108 vs 0.100, 生成一样正常。
#     你可能预测"会崩", 结果没崩。
#   - 探针: 条件稍微变苛刻, 无 LayerNorm 的版本就爆炸, 有 LayerNorm 的始终稳定:
#         层数   lr      有 LN     无 LN
#           3   3e-3    0.108     0.100
#           6   3e-3    0.088     2500      (途中最高 48 万)
#           3   1e-2    0.101     400       (途中最高 130 万)
#           3   3e-2    0.116     6.6e11
#     (探查时还试过 12 层 lr=3e-3: 无 LN 直接 nan。太慢, 没放进脚本。)
#
# 为什么:
#   残差流是一路"加"出来的: x = x + 子层输出。没有 LayerNorm 时, 没有任何东西限制 x 的大小。
#     - x 变大 → 子层的输入变大 → 子层的输出也变大 → 加回去后 x 更大。层数越多, 这个放大越厉害。
#     - 学习率大时, 一步更新就可能把权重推到让 x 暴涨的位置, 然后 logits 巨大、loss 爆炸。
#   LayerNorm 把每个子层的输入重新拉回"均值 0、方差 1": 不管残差流本身涨到多大,
#   子层看到的输入尺度始终不变(手写系列-6 里量过: 残差流范数从 8 涨到 27.8, 子层输入一直是 8.00)。
#
#   → 教训①: LayerNorm 的价值不是"让 loss 更低", 而是"让训练对层数和学习率不敏感"。
#     在浅模型 + 小学习率上它显得多余, 这正是它容易被误删的原因。
#   → 教训②(和 07/08/10 同一课): 默认配置下"没现象"不代表这个部件没用。
#     要判断一个部件是否必要, 得把条件往难的方向推(更深、更大的学习率)再看。
#   → 调试提示: loss 先正常下降、然后突然涨到几百上千或 nan, 而且换小学习率就好了,
#     先检查归一化层有没有漏掉或者放错位置。
