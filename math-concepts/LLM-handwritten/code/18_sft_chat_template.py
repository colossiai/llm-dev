"""手写系列-18:SFT(指令微调)与对话模板。

1. 对话模板:一段对话变成什么样的 token 序列
2. loss mask:只对 assistant 的回答部分算 loss
3. 基座模型只会续写:问它问题,它接着出问题
4. SFT 之后:同一个问题,开始回答了
5. 知识从哪来:有预训练 vs 没预训练,在 SFT 没见过的国家上对比

运行:
    ./run.sh 18_sft_chat_template.py
"""
import copy
import torch
import torch.nn.functional as F

import toy_capitals as tc

if __name__ == "__main__":
    torch.manual_seed(0)

    print("--- 1. 对话模板 ---")
    prompt, response = tc.chat_example("法国", "巴黎。")
    print("文本形式 :", tc.decode(prompt + response))
    print("token ids:", prompt + response)
    print(f"特殊 token 各占一个编号:<|user|>={tc.USER}  <|assistant|>={tc.ASSISTANT}  <|end|>={tc.END}  <|pad|>={tc.PAD}")
    print(f"提示部分 {len(prompt)} 个 token,回答部分 {len(response)} 个 token")

    print("\n--- 2. loss mask:哪些位置算 loss ---")
    x, y = tc.sft_tensors(prompt, response)
    n = len(prompt) + len(response) + 1
    print(f"{'位置':<4}{'输入 x':<14}{'标签 y':<14}算 loss?")
    for i in range(n):
        label = "(忽略 -100)" if y[i] == tc.IGNORE else tc.ITOS[y[i]]
        print(f"{i:<6}{tc.ITOS[x[i]]:<16}{label:<16}{'是' if y[i] != tc.IGNORE else ''}")
    print(f"……后面 {tc.BLOCK - n} 个位置都是 <|pad|>,标签全是 -100")

    base = tc.get_pretrained()
    logits = base(x[None])[0]
    auto = F.cross_entropy(logits, y, ignore_index=tc.IGNORE)
    keep = y != tc.IGNORE
    manual = -F.log_softmax(logits, dim=-1)[keep, y[keep]].mean()
    print(f"F.cross_entropy(ignore_index=-100) = {auto.item():.4f}   只对回答位置手动求平均 = {manual.item():.4f}")

    print("\n--- 3. 基座模型:只会续写 ---")
    print("它确实有知识。给它 '法国的首都是' →", tc.decode(tc.generate(base, tc.encode("法国的首都是"), 3)))
    print("但给它一个问题 '法国的首都是哪里?' →", tc.decode(tc.generate(base, tc.encode(tc.question("法国")), 18)))
    print("套上对话模板也没用 →", tc.answer(base, "法国"))

    print("\n--- 4. SFT 之后(20 个国家,60 步)---")
    tuned = tc.sft(copy.deepcopy(base), tc.SEEN)
    for c in ("法国", "日本", "埃及"):
        print(f"<|user|>{tc.question(c)}<|assistant|> → {tc.answer(tuned, c)}")

    print("\n--- 5. 知识从哪来:在 SFT 没见过的 10 个国家上测试 ---")
    torch.manual_seed(0)
    scratch = tc.sft(tc.new_model(), tc.SEEN, steps=300, lr=1e-3)      # 不预训练,直接 SFT
    print(f"{'':<22}{'SFT 见过的 20 国':>14}{'没见过的 10 国':>14}")
    print(f"{'预训练 + SFT':<20}{tc.exact_match(tuned, tc.SEEN):>16.0%}{tc.exact_match(tuned, tc.HELD):>18.0%}")
    print(f"{'不预训练,只 SFT':<19}{tc.exact_match(scratch, tc.SEEN):>16.0%}{tc.exact_match(scratch, tc.HELD):>18.0%}")
    print("没见过的国家,两个模型各自怎么答:")
    for c, k in tc.HELD:
        print(f"  {c:<5} 正确答案 {k:<5} 预训练+SFT: {tc.answer(tuned, c):<16} 只 SFT: {tc.answer(scratch, c)}")

    print("\n--- 6. SFT 步数的影响(同一个预训练模型)---")
    for steps in (20, 60, 300, 1000):
        m = tc.sft(copy.deepcopy(base), tc.SEEN, steps=steps)
        print(f"SFT {steps:>4} 步   见过的 {tc.exact_match(m, tc.SEEN):>4.0%}   没见过的 {tc.exact_match(m, tc.HELD):>4.0%}")
