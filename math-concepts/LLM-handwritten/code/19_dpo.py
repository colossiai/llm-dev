"""手写系列-19:手写 DPO(Direct Preference Optimization,直接偏好优化)。

1. 手算 DPO loss:一对(更好的回答,更差的回答)
2. 最小例子:一个提示、4 个候选回答,看概率怎么被偏好数据推动
3. beta 的作用:越大,越不许离开参考模型
4. 用在序列上:让"只答首都名"的 SFT 模型,改成"用完整句子回答"

运行:
    ./run.sh 19_dpo.py
"""
import copy
import math
import random
import torch
import torch.nn.functional as F

import toy_capitals as tc


def dpo_loss(logp_w, logp_l, ref_logp_w, ref_logp_l, beta):
    """
    logp_w / logp_l         当前模型给"更好 / 更差"回答的对数概率
    ref_logp_w / ref_logp_l 参考模型(冻结)给的对数概率
    """
    margin = (logp_w - ref_logp_w) - (logp_l - ref_logp_l)     # 相对参考模型,"好的"比"差的"多涨了多少
    return -F.logsigmoid(beta * margin), margin


if __name__ == "__main__":
    torch.manual_seed(0)

    print("--- 1. 手算 ---")
    for name, lw, ll in (("训练开始(和参考模型一样)", -2.0, -1.0),
                         ("好的涨了 1,差的没变", -1.0, -1.0),
                         ("好的涨了 1,差的降了 1", -1.0, -2.0),
                         ("反了:好的降了 1,差的涨了 1", -3.0, 0.0)):
        loss, margin = dpo_loss(torch.tensor(lw), torch.tensor(ll), torch.tensor(-2.0), torch.tensor(-1.0), beta=1.0)
        print(f"{name:<28} margin = {margin.item():+.1f}   loss = -log σ(margin) = {loss.item():.3f}")
    print(f"参考:ln 2 = {math.log(2):.3f}")

    print("\n--- 2. 最小例子:1 个提示,4 个候选回答 ---")
    names = ["回答A", "回答B", "回答C", "回答D"]
    ref_logits = torch.tensor([2.0, 1.0, 0.5, 0.0])            # 参考模型最喜欢 A
    ref_logp = F.log_softmax(ref_logits, dim=-1)
    print("偏好数据:人更喜欢 C,不喜欢 A")
    w, l = 2, 0

    def train_toy(beta, target_loss=0.05, lr=0.1, max_steps=100000):
        logits = ref_logits.clone().requires_grad_(True)       # 从参考模型出发
        opt = torch.optim.SGD([logits], lr=lr)
        for step in range(max_steps):
            logp = F.log_softmax(logits, dim=-1)
            loss, margin = dpo_loss(logp[w], logp[l], ref_logp[w], ref_logp[l], beta)
            if loss.item() < target_loss:
                break
            opt.zero_grad()
            loss.backward()
            opt.step()
        p = F.softmax(logits.detach(), dim=-1)
        kl = (p * (p.log() - ref_logp)).sum().item()           # KL(当前 ‖ 参考)
        return p, margin.item(), kl, step

    print(f"{'':<16}" + "".join(f"{n:>8}" for n in names))
    print(f"{'参考模型':<14}" + "".join(f"{v:>9.3f}" for v in F.softmax(ref_logits, -1).tolist()))
    p, margin, kl, _ = train_toy(beta=1.0)
    print(f"{'DPO 之后':<13}" + "".join(f"{v:>9.3f}" for v in p.tolist()))
    print("C 涨了,A 跌了;没出现在偏好数据里的 B 和 D,相对比例不变:",
          f"B/D 之前 {math.exp(1.0 - 0.0):.3f},之后 {(p[1] / p[3]).item():.3f}")

    print("\n--- 3. beta:训练到同样的 loss(0.05),模型离参考模型多远 ---")
    print(f"{'beta':>6}{'需要的 margin':>14}{'P(C)':>8}{'P(A)':>8}{'KL(当前‖参考)':>16}")
    for beta in (0.1, 0.5, 1.0, 5.0):
        p, margin, kl, _ = train_toy(beta)
        print(f"{beta:>6}{margin:>14.2f}{p[2].item():>9.3f}{p[0].item():>8.3f}{kl:>14.3f}")
    print("loss = -log σ(beta × margin):beta 越大,很小的 margin 就能让 loss 变小,模型动得越少")

    print("\n--- 4. 序列上的 DPO:想把'巴黎。'改成'法国的首都是巴黎。' ---")
    base = tc.get_pretrained()
    ref = tc.sft(copy.deepcopy(base), tc.SEEN)                 # 参考模型 = SFT 模型,只答首都名
    for p_ in ref.parameters():
        p_.requires_grad = False

    def pair(c, k):                                            # (提示, 更好的回答, 更差的回答)
        prompt, chosen = tc.chat_example(c, tc.fact(c, k))     # 更好:完整句子
        _, rejected = tc.chat_example(c, k + "。")             # 更差:只有首都名
        return prompt, chosen, rejected

    prompt, chosen, rejected = pair("法国", "巴黎")
    print("提示      :", tc.decode(prompt))
    print("更好的回答:", tc.decode(chosen))
    print("更差的回答:", tc.decode(rejected))
    print("序列的对数概率 = 回答里每个 token 的对数概率之和(和 SFT 的 loss mask 是同一批位置)")

    def report(model, step, loss):
        model.eval()
        with torch.no_grad():
            lw = tc.sequence_logprob(model, prompt, chosen).item()
            ll = tc.sequence_logprob(model, prompt, rejected).item()
        full = sum(tc.answer(model, c) == tc.fact(c, k) + "<|end|>" for c, k in tc.SEEN)
        short = sum(tc.answer(model, c) == k + "。<|end|>" for c, k in tc.SEEN)
        print(f"{step:>5}{loss:>9.4f}{lw:>10.2f}{ll:>10.2f}{short:>8}/20{full:>8}/20    {tc.answer(model, '法国')}")
        model.train()

    for beta in (1.0, 0.1):
        print(f"\nbeta = {beta}")
        print(f"{'step':>5}{'loss':>9}{'logP(好)':>9}{'logP(差)':>9}{'答对(短)':>9}{'答对(完整)':>9}    法国的回答")
        policy = copy.deepcopy(ref)
        for p_ in policy.parameters():
            p_.requires_grad = True
        opt = torch.optim.AdamW(policy.parameters(), lr=1e-5)
        rng = random.Random(0)
        loss_value = math.log(2)
        for step in range(201):
            if step in (0, 50, 100, 200):
                report(policy, step, loss_value)
            losses = []
            for c, k in rng.sample(tc.SEEN, 8):
                p, w_, l_ = pair(c, k)
                with torch.no_grad():
                    rw, rl = tc.sequence_logprob(ref, p, w_), tc.sequence_logprob(ref, p, l_)
                loss, _ = dpo_loss(tc.sequence_logprob(policy, p, w_), tc.sequence_logprob(policy, p, l_), rw, rl, beta)
                losses.append(loss)
            loss = torch.stack(losses).mean()
            loss_value = loss.item()
            opt.zero_grad()
            loss.backward()
            opt.step()
