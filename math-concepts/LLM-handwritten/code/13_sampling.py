"""手写系列-13:采样策略(贪心、temperature、top-k、top-p)。

1. 一个 6 个 token 的例子:四种策略各自把分布变成什么样
2. 抽 10000 次,实际频率和理论概率对一下
3. top-k 的 k 是固定的,top-p 会自适应:尖的分布和平的分布对比
4. 长尾问题:5 万词表下,尾部每个 token 概率都很小,但加起来很大
5. 贪心会原地打转:用一个字符级 bigram 模型演示

运行:
    ./run.sh 13_sampling.py
"""
from collections import Counter, defaultdict

import torch
import torch.nn.functional as F


# ---------- 四个手写函数:输入 logits,输出"处理后的 logits" ----------
def apply_temperature(logits, T):
    return logits / T


def apply_top_k(logits, k):
    kth = torch.topk(logits, k).values[..., -1, None]        # 第 k 大的值
    return logits.masked_fill(logits < kth, float("-inf"))   # 比它小的全部禁掉


def apply_top_p(logits, p):
    sorted_logits, order = torch.sort(logits, descending=True)
    cum = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
    remove = cum - F.softmax(sorted_logits, dim=-1) >= p     # 在它之前的累计已经 >= p 的,去掉
    sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
    return torch.empty_like(logits).scatter(-1, order, sorted_logits)   # 放回原来的位置


def sample(logits, temperature=1.0, top_k=None, top_p=None, greedy=False):
    if greedy:
        return torch.argmax(logits, dim=-1)
    logits = apply_temperature(logits, temperature)
    if top_k is not None:
        logits = apply_top_k(logits, top_k)
    if top_p is not None:
        logits = apply_top_p(logits, top_p)
    return torch.multinomial(F.softmax(logits, dim=-1), 1).squeeze(-1)


def fmt(probs):
    return "  ".join(f"{p:6.3f}" for p in probs.tolist())


TOKENS = ["好", "不错", "热", "冷", "蓝", "桌子"]
LOGITS = torch.tensor([3.0, 2.5, 1.5, 0.5, -1.0, -2.0])

CORPUS = ("语言模型根据前文预测下一个词。大语言模型是很大的语言模型。"
          "训练语言模型需要很多文本。语言模型把文本切成词元。"
          "模型预测下一个词元,再把词元拼回文本。"
          "注意力机制让模型看到前文。大模型的训练需要很多算力。")

if __name__ == "__main__":
    torch.manual_seed(0)

    print('--- 1. 前文 "今天天气真",下一个 token 的分布 ---')
    print(f"{'':<22}" + "  ".join(f"{t:>5}" for t in TOKENS))
    print(f"{'logits':<22}" + fmt(LOGITS))
    rows = [
        ("原始 softmax", LOGITS),
        ("temperature = 0.5", apply_temperature(LOGITS, 0.5)),
        ("temperature = 2.0", apply_temperature(LOGITS, 2.0)),
        ("top-k, k = 2", apply_top_k(LOGITS, 2)),
        ("top-p, p = 0.9", apply_top_p(LOGITS, 0.9)),
    ]
    for name, lg in rows:
        print(f"{name:<22}" + fmt(F.softmax(lg, dim=-1)))
    print(f"{'贪心':<22}永远选 {TOKENS[torch.argmax(LOGITS)]}")
    probs = F.softmax(LOGITS, dim=-1)
    print("累计概率(从大到小):", fmt(torch.cumsum(probs, dim=-1)))

    print("\n--- 2. 各抽 10000 次的实际频率 ---")
    print(f"{'':<22}" + "  ".join(f"{t:>5}" for t in TOKENS))
    batch = LOGITS.expand(10000, -1)
    for name, kw in (("贪心", dict(greedy=True)), ("直接采样", {}),
                     ("temperature = 0.5", dict(temperature=0.5)),
                     ("top-k, k = 2", dict(top_k=2)), ("top-p, p = 0.9", dict(top_p=0.9))):
        ids = sample(batch, **kw)
        freq = torch.bincount(ids, minlength=6).float() / 10000
        print(f"{name:<22}" + fmt(freq))

    print("\n--- 3. top-k 固定,top-p 自适应 ---")
    sharp = torch.tensor([8.0, 2.0, 1.5, 1.0, 0.5, 0.0, -0.5, -1.0, -1.5, -2.0])
    flat = torch.tensor([1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1])
    for name, lg in (("尖的分布(模型很确定)", sharp), ("平的分布(很多词都行)", flat)):
        p = F.softmax(lg, dim=-1)
        kept_k = int(torch.isfinite(apply_top_k(lg, 5)).sum())
        kept_p = int(torch.isfinite(apply_top_p(lg, 0.9)).sum())
        print(f"{name}  最大概率 {p.max().item():.3f}   top-k(5) 留下 {kept_k} 个   top-p(0.9) 留下 {kept_p} 个")

    print("\n--- 4. 长尾:词表 50000,假设概率和排名成反比(1/rank)---")
    V = 50000
    p = 1.0 / torch.arange(1, V + 1).float()
    p = p / p.sum()
    print(f"第 1 名的概率 {p[0].item():.4f}   第 1000 名的概率 {p[999].item():.6f}")
    for k in (10, 50, 1000):
        tail = 1 - p[:k].sum().item()
        print(f"前 {k:>4} 名之外的尾部:单个最大只有 {p[k].item():.6f},加起来却有 {tail:.1%}")
    print("真实模型的分布比 1/rank 集中得多,尾部没这么大。但即使尾部总共只占一点点:")
    for tail in (0.01, 0.02, 0.05):
        print(f"  尾部共占 {tail:.0%} → 连续生成 100 个 token,至少抽到一次尾部的概率 = {1 - (1 - tail) ** 100:.1%}")

    print("\n--- 5. 贪心会原地打转(字符级 bigram 模型)---")
    counts = defaultdict(Counter)
    for a, b in zip(CORPUS, CORPUS[1:]):
        counts[a][b] += 1

    def generate(start, n, greedy):
        out, cur = start, start
        for _ in range(n):
            chars, cnt = zip(*counts[cur].items())
            w = torch.tensor(cnt, dtype=torch.float)
            idx = int(torch.argmax(w)) if greedy else int(torch.multinomial(w / w.sum(), 1))
            cur = chars[idx]
            out += cur
        return out

    print("贪心    :", generate("语", 40, greedy=True))
    for i in range(3):
        print(f"采样 {i + 1}  :", generate("语", 40, greedy=False))
