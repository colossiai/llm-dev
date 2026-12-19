"""一个"国家 → 首都"的玩具任务,供 18 ~ 21 号脚本共用。

提供:
    - 字符级 tokenizer(含 <|user|> 等特殊 token)
    - 预训练语料:事实句("法国的首都是巴黎。")和问题列表("法国的首都是哪里?德国的首都是哪里?")
    - SFT 数据:<|user|>问题<|assistant|>回答<|end|>
    - 预训练 / SFT / 生成 / 打分 的函数

预训练要花一分钟左右,结果缓存在 .cache/ 下,之后的脚本直接读取。
"""
import os
import random
import torch
import torch.nn.functional as F

from tiny_gpt import GPT

PAIRS = [("法国", "巴黎"), ("德国", "柏林"), ("日本", "东京"), ("英国", "伦敦"), ("意大利", "罗马"),
         ("西班牙", "马德里"), ("俄罗斯", "莫斯科"), ("埃及", "开罗"), ("泰国", "曼谷"), ("韩国", "首尔"),
         ("美国", "华盛顿"), ("加拿大", "渥太华"), ("澳大利亚", "堪培拉"), ("巴西", "巴西利亚"), ("印度", "新德里"),
         ("希腊", "雅典"), ("葡萄牙", "里斯本"), ("奥地利", "维也纳"), ("荷兰", "阿姆斯特丹"), ("瑞典", "斯德哥尔摩"),
         ("挪威", "奥斯陆"), ("芬兰", "赫尔辛基"), ("丹麦", "哥本哈根"), ("波兰", "华沙"), ("土耳其", "安卡拉"),
         ("越南", "河内"), ("古巴", "哈瓦那"), ("秘鲁", "利马"), ("智利", "圣地亚哥"), ("肯尼亚", "内罗毕")]
SEEN, HELD = PAIRS[:20], PAIRS[20:]          # SFT 只用前 20 个国家;后 10 个留作测试

SPECIAL = ["<|user|>", "<|assistant|>", "<|end|>", "<|pad|>"]
CHARS = sorted(set("".join(c + k for c, k in PAIRS) + "的首都是哪里?。"))
ITOS = SPECIAL + CHARS
STOI = {s: i for i, s in enumerate(ITOS)}
USER, ASSISTANT, END, PAD = 0, 1, 2, 3
VOCAB = len(ITOS)
BLOCK = 40
IGNORE = -100                                # F.cross_entropy 默认忽略的标签值


def encode(s):
    return [STOI[ch] for ch in s]


def decode(ids):
    return "".join(ITOS[i] for i in ids)


def fact(c, k):
    return f"{c}的首都是{k}。"


def question(c):
    return f"{c}的首都是哪里?"


def new_model():
    return GPT(vocab_size=VOCAB, block_size=BLOCK, n_layer=4, n_head=4, n_embd=128)


# ---------- 预训练:纯文本续写 ----------
def pretrain_batch(B, rng):
    rows = []
    for _ in range(B):
        ids, use_fact = [], rng.random() < 0.7             # 70% 事实句,30% 问题列表
        while len(ids) < BLOCK + 9:
            c, k = rng.choice(PAIRS)
            ids += encode(fact(c, k) if use_fact else question(c))
        start = rng.randrange(0, 8)
        rows.append(ids[start:start + BLOCK + 1])
    t = torch.tensor(rows)
    return t[:, :-1], t[:, 1:]                             # 输入和目标错开一位


def pretrain(seed=0, steps=1000, lr=1e-3, log=None):
    torch.manual_seed(seed)
    rng = random.Random(seed)
    model = new_model()
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    for step in range(steps):
        for g in opt.param_groups:
            g["lr"] = lr * min(1.0, (step + 1) / 100)      # warmup
        x, y = pretrain_batch(32, rng)
        loss = F.cross_entropy(model(x).reshape(-1, VOCAB), y.reshape(-1))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if log and (step % 200 == 0 or step == steps - 1):
            log(f"  预训练 step {step:>4}  loss = {loss.item():.3f}")
    return model


def get_pretrained(log=print):
    """读取缓存的预训练模型;没有就训练一个并存下来。"""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".cache", "capitals_pretrained_v2.pt")
    model = new_model()
    if os.path.exists(path):
        model.load_state_dict(torch.load(path))
        log(f"(读取缓存的预训练模型 {os.path.relpath(path)})")
    else:
        log("(第一次运行:预训练一个小模型,大约 1 分钟,之后会读缓存)")
        model = pretrain(log=log)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(model.state_dict(), path)
    return model.eval()


# ---------- SFT:对话模板 + 只对回答部分算 loss ----------
def chat_example(c, answer):
    """返回 (提示部分的 ids, 回答部分的 ids)。"""
    prompt = [USER] + encode(question(c)) + [ASSISTANT]
    response = encode(answer) + [END]
    return prompt, response


def sft_tensors(prompt, response, mask_prompt=True):
    """一条样本的输入 x 和标签 y(长度 BLOCK,不足的用 PAD 补齐)。"""
    ids = prompt + response
    x = torch.full((BLOCK,), PAD)
    y = torch.full((BLOCK,), IGNORE)
    x[:len(ids) - 1] = torch.tensor(ids[:-1])
    labels = ([IGNORE] * (len(prompt) - 1) if mask_prompt else prompt[1:]) + response
    y[:len(labels)] = torch.tensor(labels)
    return x, y


def sft(model, pairs, steps=60, lr=3e-4, seed=0, answer_fn=lambda c, k: k + "。"):
    rng = random.Random(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    model.train()
    for _ in range(steps):
        batch = [sft_tensors(*chat_example(c, answer_fn(c, k))) for c, k in rng.choices(pairs, k=16)]
        x, y = torch.stack([b[0] for b in batch]), torch.stack([b[1] for b in batch])
        loss = F.cross_entropy(model(x).reshape(-1, VOCAB), y.reshape(-1), ignore_index=IGNORE)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model.eval()


# ---------- 生成与打分 ----------
@torch.no_grad()
def generate(model, ids, max_new=20):
    idx = torch.tensor([ids])
    for _ in range(min(max_new, BLOCK - len(ids))):
        nxt = model(idx)[:, -1].argmax(dim=-1, keepdim=True)     # 贪心
        idx = torch.cat([idx, nxt], dim=1)
        if nxt.item() == END:
            break
    return idx[0].tolist()[len(ids):]


def sequence_logprob(model, prompt, response):
    """log P(回答 | 提示) = 回答里每个 token 的对数概率之和。保留梯度,DPO 要用。"""
    ids = torch.tensor([prompt + response])
    logp = F.log_softmax(model(ids[:, :-1]), dim=-1)[0]          # 位置 i 预测第 i+1 个 token
    pos = torch.arange(len(prompt) - 1, len(prompt) - 1 + len(response))
    return logp[pos, torch.tensor(response)].sum()


def answer(model, c):
    prompt, _ = chat_example(c, "")
    return decode(generate(model, prompt))


def exact_match(model, pairs, answer_fn=lambda c, k: k + "。"):
    return sum(answer(model, c) == answer_fn(c, k) + "<|end|>" for c, k in pairs) / len(pairs)
