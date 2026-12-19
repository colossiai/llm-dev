"""手写系列-21:怎么评估一个模型。

1. loss 和困惑度:训练集 vs 验证集,过拟合长什么样
2. 同一个模型,换一种打分方式,分数就不一样:精确匹配 vs 选择题
3. 数据污染:考题进了训练集,分数就不再说明能力
4. 测试集太小:分数自带多大的误差

运行:
    ./run.sh 21_evaluation.py
"""
import copy
import math
import random
import torch

import toy_capitals as tc


@torch.no_grad()
def answer_loss(model, pairs):
    """回答部分的平均 loss(每个 token 的平均负对数概率)。"""
    total, count = 0.0, 0
    for c, k in pairs:
        prompt, response = tc.chat_example(c, k + "。")
        total += -tc.sequence_logprob(model, prompt, response).item()
        count += len(response)
    return total / count


@torch.no_grad()
def multiple_choice(model, pairs, n_options=4, seed=0, pool=tc.PAIRS):
    """选择题:给 n 个候选首都,选模型认为概率最高的那个。干扰项从 pool 里抽。"""
    rng = random.Random(seed)
    correct = 0
    for c, k in pairs:
        others = [k2 for _, k2 in pool if k2 != k]
        options = [k] + rng.sample(others, n_options - 1)
        prompt, _ = tc.chat_example(c, "")
        scores = []
        for opt in options:
            response = tc.encode(opt + "。") + [tc.END]
            scores.append(tc.sequence_logprob(model, prompt, response).item())
        correct += scores.index(max(scores)) == 0
    return correct / len(pairs)


if __name__ == "__main__":
    torch.manual_seed(0)
    base = tc.get_pretrained()

    print("\n--- 1. 训练集 loss vs 验证集 loss(SFT 用 20 国,另外 10 国当验证集)---")
    print(f"{'SFT 步数':>8}{'训练 loss':>10}{'验证 loss':>10}{'训练困惑度':>10}{'验证困惑度':>10}{'验证正确率':>10}")
    checkpoints = {}
    for steps in (20, 60, 150, 300, 1000):
        m = tc.sft(copy.deepcopy(base), tc.SEEN, steps=steps)
        checkpoints[steps] = m
        tr, va = answer_loss(m, tc.SEEN), answer_loss(m, tc.HELD)
        print(f"{steps:>8}{tr:>12.4f}{va:>11.4f}{math.exp(tr):>13.3f}{math.exp(va):>13.3f}{tc.exact_match(m, tc.HELD):>12.0%}")
    print(f"参考:完全瞎猜的 loss = ln({tc.VOCAB}) = {math.log(tc.VOCAB):.2f},困惑度 = {tc.VOCAB}")

    model = checkpoints[60]

    print("\n--- 2. 同一个模型(SFT 60 步),不同的打分方式(验证集 10 国)---")
    print(f"精确匹配(生成的回答必须一字不差)       {tc.exact_match(model, tc.HELD):.0%}")
    print(f"4 选 1(比较 4 个候选的概率)            {multiple_choice(model, tc.HELD):.0%}   瞎猜基线 25%")
    print(f"30 选 1                                {multiple_choice(model, tc.HELD, n_options=30):.0%}   瞎猜基线 3%")
    torch.manual_seed(0)
    scratch = tc.sft(tc.new_model(), tc.SEEN, steps=300, lr=1e-3)        # 没预训练,对这 10 国一无所知
    print("一个对这 10 国一无所知的模型(不预训练,只 SFT):")
    print(f"精确匹配                               {tc.exact_match(scratch, tc.HELD):.0%}")
    mc = [multiple_choice(scratch, tc.HELD, seed=s, pool=tc.HELD) for s in range(20)]
    print(f"4 选 1,干扰项来自这 10 国(换 20 组)   平均 {sum(mc) / len(mc):.0%},最低 {min(mc):.0%},最高 {max(mc):.0%}")
    mc = [multiple_choice(scratch, tc.HELD, seed=s) for s in range(20)]
    print(f"4 选 1,干扰项来自全部 30 国(换 20 组) 平均 {sum(mc) / len(mc):.0%},最低 {min(mc):.0%},最高 {max(mc):.0%}")

    print("\n--- 3. 数据污染:把 10 道'考题'也放进训练集 ---")
    torch.manual_seed(0)
    leaked = tc.sft(tc.new_model(), tc.PAIRS, steps=400, lr=1e-3)        # 没预训练,但训练时见过全部 30 道题

    def knows_fact(m, pairs):                                            # 换一种问法:给出"X的首都是",看能否续写
        ok = 0
        for c, k in pairs:
            out = tc.decode(tc.generate(m, tc.encode(f"{c}的首都是"), len(k) + 1))
            ok += out == k + "。"
        return ok / len(pairs)

    print(f"{'':<26}{'考题正确率':>10}{'换一种问法':>12}")
    print(f"{'预训练 + SFT(没见过考题)':<19}{tc.exact_match(model, tc.HELD):>12.0%}{knows_fact(model, tc.HELD):>14.0%}")
    print(f"{'只 SFT,但见过考题':<19}{tc.exact_match(leaked, tc.HELD):>14.0%}{knows_fact(leaked, tc.HELD):>14.0%}")
    print("'换一种问法' = 不用对话模板,直接给 '挪威的首都是' 让模型续写")

    print("\n--- 4. 测试集太小:分数的误差 ---")
    print("同一个预训练模型、同样的 SFT 流程,只换'哪 10 国当测试集',测试正确率:")
    accs = []
    for s in range(8):
        shuffled = random.Random(s).sample(tc.PAIRS, 30)
        accs.append(tc.exact_match(tc.sft(copy.deepcopy(base), shuffled[:20]), shuffled[20:]))
    print("  " + "  ".join(f"{a:.0%}" for a in accs) + f"   (最低 {min(accs):.0%},最高 {max(accs):.0%})")
    print("理论:正确率 p、题目数 n,标准误差 = sqrt(p(1-p)/n),95% 区间约 ±1.96 倍")
    print(f"{'题目数 n':>8}{'p=0.9 时的 ±':>14}{'p=0.7 时的 ±':>14}")
    for n in (10, 100, 1000, 10000):
        print(f"{n:>8}{1.96 * math.sqrt(0.9 * 0.1 / n):>14.1%}{1.96 * math.sqrt(0.7 * 0.3 / n):>14.1%}")
