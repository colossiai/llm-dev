"""
11 - 去掉残差连接会怎样?

【bug 是什么】
  正确: 每个子层的输出是"加"回主干的:
      x = x + self.attn(self.ln1(x))
      x = x + self.ffn(self.ln2(x))
  这里故意把 "x +" 去掉, 每层的输出直接替换掉输入:
      x = self.attn(self.ln1(x))      # 🐞 没有 "x +"
      x = self.ffn(self.ln2(x))

【❓ 先别往下看 —— 先预测(写在纸上)】
  1. 只有 3 层, 去掉残差还能训练吗?loss 会降到和正确版一样吗?
  2. 加深到 6 层呢?会比 3 层更好还是更差?
  3. 学不好的原因是什么?是第 1 层收不到梯度(梯度消失), 还是别的?

【怎么跑】
  uv run --project ../../../exercises python 11_no_residual.py --epochs 1000 [--plot]

【对应笔记】
  math-concepts/LLM-handwritten/手写系列-5 残差连接.md
"""

import math

import torch
import torch.nn.functional as F

import shared


def first_layer_grad_norm(vocab_size, data, n_layers, use_residual):
    """训练开始前, 做一次反向传播, 看第 1 层注意力权重收到的梯度有多大。"""
    shared.set_seed()
    model = shared.build_model(vocab_size, n_layers=n_layers, use_residual=use_residual)
    x, y = shared.get_batch(data, shared.BATCH_SIZE, shared.MAX_SEQ_LEN)
    logits = model(x)
    F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1)).backward()
    return model.blocks[0].attn.W_qkv.weight.grad.norm().item()


@torch.no_grad()
def position_similarity(model, x):
    """每一层输出里, 同一句话不同位置的向量有多像(平均余弦相似度)。
    0 ≈ 各位置互不相同; 1 = 所有位置变成了同一个向量。"""
    h = model.tok_emb(x) + model.pos_emb(torch.arange(x.size(1)))
    sims = []
    for block in [None] + list(model.blocks):
        if block is not None:
            h = block(h)
        hn = F.normalize(h, dim=-1)
        s = hn @ hn.transpose(1, 2)                      # (B, T, T)
        T = s.size(1)
        sims.append(((s.sum((1, 2)) - T) / (T * (T - 1))).mean().item())   # 去掉对角线后求平均
    return sims


def main():
    args = shared.parse_args()
    data, vocab_size, encode, decode = shared.make_data()

    shared.set_seed()
    m_ok = shared.build_model(vocab_size)                          # 正确: 有残差
    ok = shared.train(m_ok, data, epochs=args.epochs)

    shared.set_seed()
    m_bad = shared.build_model(vocab_size, use_residual=False)     # 🐞 去掉残差
    bad = shared.train(m_bad, data, epochs=args.epochs)

    shared.report(ok, bad, m_ok, m_bad, encode, decode,
                  title="11 去掉残差连接 (3 层)", plot=args.plot)

    # ---- 探针 1: 加深之后 ----
    probe_epochs = min(args.epochs, 1000)
    print(f"\n--- 探针 1: 层数加深 (各训练 {probe_epochs} 步, 看最终 loss) ---")
    print(f"{'层数':>4} | {'✅ 有残差':>9} | {'🐞 无残差':>9}")
    for n_layers in (3, 6):
        finals = []
        for use_residual in (True, False):
            shared.set_seed()
            m = shared.build_model(vocab_size, n_layers=n_layers, use_residual=use_residual)
            finals.append(shared.train(m, data, epochs=probe_epochs)[-1])
        print(f"{n_layers:>6} | {finals[0]:>11.4f} | {finals[1]:>11.4f}")

    # ---- 探针 2: 第 1 层的梯度 ----
    print("\n--- 探针 2: 训练开始前, 第 1 层注意力权重的梯度范数 ---")
    print(f"{'层数':>4} | {'✅ 有残差':>11} | {'🐞 无残差':>11}")
    for n_layers in (3, 6):
        g_ok = first_layer_grad_norm(vocab_size, data, n_layers, True)
        g_bad = first_layer_grad_norm(vocab_size, data, n_layers, False)
        print(f"{n_layers:>6} | {g_ok:>13.3f} | {g_bad:>13.3f}")

    # ---- 探针 3: 不同位置的向量有多像 ----
    print("\n--- 探针 3: 每层输出里, 不同位置的向量的平均余弦相似度 (3 层, 训练 300 步后) ---")
    print("        (0 ≈ 各位置互不相同; 1 = 所有位置变成同一个向量)")
    shared.set_seed()
    x, _ = shared.get_batch(data, shared.BATCH_SIZE, shared.MAX_SEQ_LEN)
    for name, use_residual in (("✅ 有残差", True), ("🐞 无残差", False)):
        shared.set_seed()
        m = shared.build_model(vocab_size, use_residual=use_residual)
        shared.train(m, data, epochs=300)
        sims = position_similarity(m, x)
        print(f"  {name}: embedding {sims[0]:.3f} → " + " → ".join(f"第{i}层 {v:.3f}" for i, v in enumerate(sims[1:], 1)))

    # ---- 参照: 两个"什么都没学到"的 loss 水平 ----
    p = torch.bincount(data, minlength=vocab_size).float()
    p /= p.sum()
    print(f"\n参照: 均匀瞎猜 ln({vocab_size}) = {math.log(vocab_size):.3f}; "
          f"只按字符出现频率猜(完全不看上文) = {-(p * p.log()).sum().item():.3f}")


if __name__ == "__main__":
    main()


# ============================================================
# ✅ 现象解释(答案) —— 验证完预测再看
# ============================================================
# 现象(实测, --epochs 1000):
#   - 3 层: 正确版 loss 0.108, 无残差 1.085(差 10 倍), 生成是拼错的碎片
#     ('the quicbuickow ju f kow kox ...')。前 200 步 loss 几乎不动(停在 3.12), 之后才慢慢降。
#   - 6 层: 无残差的 loss 停在 3.097 不动。这个数等于"完全不看上文、只按字符频率猜"的
#     水平(3.114): 模型一点上下文都没用上。
#
# 为什么(和你预测的可能不一样):
#   常见的回答是"梯度消失"。但探针 2 显示, 第 1 层收到的梯度并不小, 反而更大
#   (3 层: 1.043 vs 0.089)。所以在这个模型上, 问题不在反向, 而在**前向**。
#
#   探针 3 给出了真正的原因: 没有残差时, 不同位置的向量逐层变得越来越像
#       ✅ 有残差: 0.022 → 0.052 → 0.040 → 0.022   (各位置始终互不相同)
#       🐞 无残差: 0.017 → 0.168 → 0.429 → 0.760   (越往后越像同一个向量)
#   注意力的输出是"对前面所有位置做加权平均"。没有 "x +", 每个位置自己原来的信息
#   (我是哪个字符、在第几位)就被这个平均值**替换**掉了。平均几次之后, 各位置都差不多,
#   最后一层分不清"现在在哪", 只能对所有位置输出同一个分布 —— 也就是字符频率。
#
#   有残差时, 注意力的输出是**加**到原来的向量上: 原信息一直保留, 每层只是往上添东西。
#   这就是"残差流"那个说法: 主干是一本只增不改的账本, 子层只负责往里记变动。
#
#   → 教训①: 残差连接有两个作用。反向: 给梯度一条不被连乘的直通路(深层 MLP 里这是主因,
#     见手写系列-5 的 50 层实验)。前向: 保住每个位置自己的信息, 不被注意力平均掉。
#     在这个浅的 Transformer 上, 起决定作用的是后者。
#   → 教训②: "学不动"不一定是梯度消失。先量一下梯度再下结论 —— 这里梯度明明很大,
#     模型照样学不动。
#
# 诚实说明: 探针 3 是在一批数据、3 层、训练 300 步后量的, 说明的是方向。
#   6 层时相似度更快地趋近 1; 这一点在探查时看到过, 但没有放进本脚本。
