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
  3. 换成 4 层 Post-Norm, 把学习率从 0.01 逐步调到 0.04: warmup 在哪个学习率上才起决定作用?
  4. 如果开头 20 步被过大的学习率带坏了, 之后把学习率降下来, 模型还能恢复吗?

【怎么跑】(探针要训练 40 多个小模型, CPU 上大约 10 分钟)
  uv run --project ../../../exercises python 13_no_warmup.py --epochs 1000 [--plot]

【对应笔记】
  math-concepts/LLM-handwritten/手写系列-10 学习率调度与梯度裁剪.md
"""

import torch
import torch.nn.functional as F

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
    seeds = (42, 1, 2)
    post = dict(n_layers=4, post_norm=True)          # 换成更怕不稳定的 Post-Norm, 4 层

    def final_loss(losses):
        return sum(losses[-20:]) / 20                # 最后 20 步的平均

    def run(seed, warmup_steps, lr, **model_kwargs):
        shared.set_seed(seed)
        m = shared.build_model(vocab_size, **model_kwargs)
        losses = shared.train(m, data, epochs=probe_epochs, lr=lr, warmup_steps=warmup_steps)
        return final_loss(losses), m

    def fmt(values):
        return "  ".join(f"{v:5.2f}" for v in values)

    # ---- 探针 1: 扫学习率, 找 warmup 起作用的区间 ----
    print(f"\n--- 探针 1: 扫学习率 (各训练 {probe_epochs} 步, 3 个种子的最终 loss) ---")
    print(f"{'结构':<16} | {'lr':>5} | {'✅ 有 warmup':<20} | {'🐞 无 warmup':<20}")
    for name, kwargs in (("3 层 Pre-Norm", {}), ("4 层 Post-Norm", post)):
        for lr in (1e-2, 2e-2, 4e-2):
            a = [run(s, WARMUP_STEPS, lr, **kwargs)[0] for s in seeds]
            b = [run(s, 0, lr, **kwargs)[0] for s in seeds]
            print(f"{name:<14} | {lr:>5} | {fmt(a):<21} | {fmt(b):<21}", flush=True)

    # ---- 探针 2: 开头被大学习率带坏之后, 还能恢复吗 ----
    print("\n--- 探针 2: 4 层 Post-Norm, 先用 lr=0.02 (无 warmup) 跑 N 步, 再降到 lr=0.003 跑 "
          f"{probe_epochs} 步 ---")
    for n_bad in (0, 5, 20, 100):
        finals = []
        for s in seeds:
            shared.set_seed(s)
            m = shared.build_model(vocab_size, **post)
            if n_bad:
                shared.train(m, data, epochs=n_bad, lr=2e-2)
            finals.append(final_loss(shared.train(m, data, epochs=probe_epochs, lr=3e-3)))
        print(f"  先用大学习率跑 {n_bad:>3} 步 → 之后的最终 loss: {fmt(finals)}", flush=True)

    # ---- 探针 3: 坏掉的模型内部是什么样 ----
    print("\n--- 探针 3: 4 层 Post-Norm lr=0.02, 最后一层输出里不同位置向量的平均余弦相似度 ---")
    shared.set_seed()
    x, _ = shared.get_batch(data, shared.BATCH_SIZE, shared.MAX_SEQ_LEN)
    for name, warmup_steps in (("✅ 有 warmup", WARMUP_STEPS), ("🐞 无 warmup", 0)):
        loss, m = run(42, warmup_steps, 2e-2, **post)
        with torch.no_grad():
            h = m.tok_emb(x) + m.pos_emb(torch.arange(x.size(1)))
            for block in m.blocks:
                h = block(h)
            hn = F.normalize(h, dim=-1)
            sim = hn @ hn.transpose(1, 2)
            T = sim.size(1)
            similarity = ((sim.sum((1, 2)) - T) / (T * (T - 1))).mean().item()
        print(f"  {name}: 最终 loss {loss:.2f}   位置相似度 {similarity:.3f}")

    p = torch.bincount(data, minlength=vocab_size).float()
    p /= p.sum()
    print(f"\n参照: 只按字符出现频率猜(完全不看上文)的 loss = {-(p * p.log()).sum().item():.3f}")


if __name__ == "__main__":
    main()



# ============================================================
# ✅ 现象解释(答案) —— 验证完预测再看
# ============================================================
# 现象(实测, --epochs 1000):
#   - 默认配置(3 层 Pre-Norm, lr=3e-3): 没有 warmup 完全没问题。最终 loss 0.108 vs 0.103,
#     生成一样正常。前 100 步反而是没有 warmup 的降得快(第 99 步 0.149 vs 0.557)。
#     所以基线没有 warmup 不算 bug。
#
#   - 探针 1 (3 个种子的最终 loss):
#         结构             lr     有 warmup            无 warmup
#         3 层 Pre-Norm   0.01   0.09 0.08 0.08       0.10 0.09 0.10
#         3 层 Pre-Norm   0.02   0.09 0.08 0.09       0.09 0.08 0.09
#         3 层 Pre-Norm   0.04   0.09 0.09 0.10       0.10 0.14 0.15
#         4 层 Post-Norm  0.01   0.12 0.10 0.22       0.18 0.22 0.09     ← 太小: 都行
#         4 层 Post-Norm  0.02   0.15 1.54 1.09       3.11 3.11 3.11     ← 只有这一档看得出
#         4 层 Post-Norm  0.04   3.11 3.06 3.11       3.11 3.11 3.11     ← 太大: 都不行
#     warmup 只在一个很窄的学习率区间里起决定作用:
#       比它小, 不加也稳; 比它大, 加了也救不回来。
#     Pre-Norm 在试过的范围内没有出现这样的区间。
#
#   - 探针 2: 开头的损伤能不能恢复
#         先用 lr=0.02 跑   0 步, 再用 lr=0.003 → 0.08 0.09 0.09
#                           5 步               → 0.08 0.08 0.08   (还能恢复)
#                          20 步               → 1.70 3.03 1.87   (基本回不来)
#                         100 步               → 3.10 2.99 3.11   (回不来)
#     只要开头 20 步走错, 之后把学习率降到一个本来完全没问题的值, 也训不回来了。
#
#   - 探针 3: 坏掉的模型, 不同位置的向量相似度是 1.000(好的是 0.090)。
#     所有位置变成了同一个向量 → 每个位置输出同一个分布 → loss 停在 3.11,
#     也就是"只按字符频率猜"的水平(3.114)。和 11 号案例(去掉残差)掉进的是同一个状态。
#
# 为什么:
#   刚初始化的模型, 梯度大而且方向不可靠; Adam 的二阶动量在最初几步只见过很少的梯度,
#   步长也估不准。这时候用全速学习率, 几步之内就可能把模型推进"所有位置输出都一样"
#   的状态。探针 2 说明这个状态很难爬出来: 它不是"学得慢", 而是掉进了一个坑。
#   warmup 做的事很简单: 在最危险的开头几步把步子压小, 等模型离开初始状态再加速。
#
#   → 教训①: warmup 是保险, 不是加速器。它不会让最终结果更好(默认配置下还略慢),
#     只是扩大了"能用的学习率"的范围。
#   → 教训②: 它扩大的范围有限。探针 1 里只多出了 0.02 这一档, 而且 3 个种子里
#     只有 1 个训到了 0.15, 另外两个停在 1 以上。学习率再大(0.04), 加了也没用。
#   → 教训③: 训练开头的错误可能是不可逆的。loss 从一开始就停在某个"什么都没学到"的
#     水平不动, 先怀疑开头几步, 而不是等它慢慢降。
#   → 教训④(和 07/08/10/12 同一课): 在默认配置上看不出作用 ≠ 没用。要把条件往难的方向推。
#
# 和手写系列-10 的关系(之前看起来矛盾, 已查清):
#   手写系列-10 里 Post-Norm + lr=0.01 时 warmup 明显有用, 而本案例最初在 lr=0.003 和 0.01 上
#   都看不出作用。原因不是模型不同, 而是任务不同: 两个任务"warmup 起作用的学习率区间"
#   位置不一样。那边的算术任务在 0.01, 这里的背文本任务在 0.02。把两个模型互换任务
#   验证过: 起决定作用的是任务, 不是模型。详见 result.md。
#
# 诚实说明: 每个配置只有 3 个种子, 种子之间波动很大(同一配置可以是 0.15 和 1.54)。
#   "区间在 0.02 附近"这个结论只对这个模型、这段文本、batch 16 成立。
#   为什么算术任务的区间比背文本的低, 没有查清。
