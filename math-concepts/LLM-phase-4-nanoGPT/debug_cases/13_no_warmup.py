"""
13 - 没有 warmup 会怎样?

【"bug" 是什么】
  warmup: 训练的前 N 步, 学习率从 0 线性升到目标值, 而不是一上来就用全速:
      lr_t = lr * min(1, (step + 1) / warmup_steps)
  这里对比:
      ✅ 有 warmup (前 100 步)
      🐞 没有 warmup (第 0 步就是完整的 lr)

  注意: shared.py 的基线本来就没有 warmup。所以这个案例问的其实是:
  "基线缺了 warmup, 是不是一直带着一个 bug 在跑?"

【❓ 先别往下看 —— 先预测(写在纸上)】
  1. 默认配置(3 层 Pre-Norm, lr=3e-3)下, 没有 warmup 的最终 loss 会更差吗?
  2. 前 100 步, 谁的 loss 降得快?
  3. 把学习率调大到明显过头, warmup 能把训练救回来吗?

【怎么跑】
  uv run --project ../../../exercises python 13_no_warmup.py --epochs 1000 [--plot]

【对应笔记】
  math-concepts/LLM-handwritten/手写系列-10 学习率调度与梯度裁剪.md
"""

import shared

WARMUP_STEPS = 100


def main():
    args = shared.parse_args()
    data, vocab_size, encode, decode = shared.make_data()

    shared.set_seed()
    m_ok = shared.build_model(vocab_size)
    ok = shared.train(m_ok, data, epochs=args.epochs, warmup_steps=WARMUP_STEPS)   # 有 warmup

    shared.set_seed()
    m_bad = shared.build_model(vocab_size)
    bad = shared.train(m_bad, data, epochs=args.epochs)                            # 🐞 没有 warmup

    shared.report(ok, bad, m_ok, m_bad, encode, decode,
                  title="13 没有 warmup (3 层 Pre-Norm, lr=3e-3)", plot=args.plot)

    probe_epochs = min(args.epochs, 600)

    def run(seed, warmup_steps, **kwargs):
        lr = kwargs.pop("lr")
        shared.set_seed(seed)
        m = shared.build_model(vocab_size, **kwargs)
        return shared.train(m, data, epochs=probe_epochs, lr=lr, warmup_steps=warmup_steps)

    # ---- 探针 1: 换几个随机种子、换成更怕不稳定的 Post-Norm ----
    print(f"\n--- 探针 1: 多个种子的最终 loss (各训练 {probe_epochs} 步) ---")
    print(f"{'配置':<28} | {'种子':>4} | {'✅ 有 warmup':>11} | {'🐞 无 warmup':>11}")
    for name, kwargs in (("3 层 Pre-Norm  lr=3e-3", dict(lr=3e-3)),
                         ("3 层 Pre-Norm  lr=1e-2", dict(lr=1e-2)),
                         ("6 层 Post-Norm lr=3e-3", dict(lr=3e-3, n_layers=6, post_norm=True))):
        for seed in (42, 1, 2):
            a = run(seed, WARMUP_STEPS, **dict(kwargs))[-1]
            b = run(seed, 0, **dict(kwargs))[-1]
            print(f"{name:<26} | {seed:>6} | {a:>13.4f} | {b:>13.4f}")

    # ---- 探针 2: 学习率明显过大时, warmup 救得回来吗 ----
    print("\n--- 探针 2: 12 层 Post-Norm, lr=1e-2 (对这个模型来说过大) ---")
    print(f"{'step':>6} | {'当时的 lr(有 warmup)':>18} | {'✅ 有 warmup':>11} | {'🐞 无 warmup':>11}")
    kwargs = dict(lr=1e-2, n_layers=12, post_norm=True)
    a = run(42, WARMUP_STEPS, **dict(kwargs))
    b = run(42, 0, **dict(kwargs))
    for step in (0, 25, 50, 100, 200, 400, probe_epochs - 1):
        lr_now = 1e-2 * min(1.0, (step + 1) / WARMUP_STEPS)
        print(f"{step:>6} | {lr_now:>20.4f} | {a[step]:>13.4f} | {b[step]:>13.4f}")


if __name__ == "__main__":
    main()


# ============================================================
# ✅ 现象解释(答案) —— 验证完预测再看
# ============================================================
# 现象(实测, --epochs 1000; 可能和你预测的相反):
#   - 默认配置: 没有 warmup 完全没问题。最终 loss 0.108 vs 有 warmup 的 0.103, 生成一样正常。
#     前 100 步反而是没有 warmup 的降得快(第 99 步 0.149 vs 0.557) —— 有 warmup 的那边
#     学习率还没升上来。
#   - 探针 1: 3 种配置 × 3 个种子, 有无 warmup 的差别都比"换一个种子"的差别小,
#     谁好谁坏没有规律。
#   - 探针 2 (12 层 Post-Norm, lr=1e-2, 学习率明显过大):
#         step   当时的 lr   有 warmup   无 warmup
#           25    0.0026      1.394       3.123
#           50    0.0051      0.841       3.133
#          100    0.0100      1.213       3.153
#          200    0.0100      2.948       3.110
#          599    0.0100      3.110       3.115
#     有 warmup 的那边, 在学习率还小的时候正常学习(loss 降到 0.84);
#     学习率升到 0.01 之后, 照样崩回 3.11。
#
# 所以基线没有 warmup 不算 bug。为什么:
#   warmup 要防的是"训练刚开始那几步太猛":
#     - Adam 的二阶动量在最初几步只见过很少的梯度, 估计不准, 步长可能偏大;
#     - 刚初始化的模型, 梯度方向变化剧烈, 一上来就全速容易冲进坏的区域, 之后出不来。
#   这些风险在"模型大、层数深、学习率激进、Post-Norm"时才严重。
#   本基线是 3 层 Pre-Norm + 保守的学习率, 开局本来就稳, warmup 没有东西可防。
#
#   → 教训①: warmup 是保险, 不是加速器。它不会让最终结果更好, 只是降低开局翻车的概率;
#     买了保险没出事, 看起来就像白花钱(前 100 步学得更慢)。
#   → 教训②: warmup 救不了一个本身过大的学习率。探针 2 里它只是把崩溃推迟到了
#     学习率升上来之后。如果去掉 warmup 就崩, 加上 warmup 后又在 warmup 结束时崩,
#     该调的是学习率本身。
#   → 教训③(和 07/08/10/12 同一课): 小模型上看不出作用 ≠ 没用。
#
# 诚实说明: 手写系列-10 的实验里, Post-Norm + lr=0.01 时 warmup 明显有用(loss 2.680 vs 0.199)。
#   那是另一个模型和任务; 本案例没有复现出"warmup 起决定作用"的配置, 两者的差异原因没有查清。
#   我没有为了得到一个"warmup 有效"的结果继续调参数。
