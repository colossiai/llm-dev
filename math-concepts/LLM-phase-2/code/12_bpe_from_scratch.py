"""手写系列-12:手写 BPE tokenizer(训练 / 编码 / 解码)。

1. 经典小例子 "aaabdaaabac":一步步看合并过程
2. 在一小段中文上训练,看汉字和词是怎么被"拼"出来的
3. 编码没见过的字:不会出现"未登录词"
4. 词表大小与序列长度的取舍

纯 Python,不依赖 torch。运行:
    ./run.sh 12_bpe_from_scratch.py
"""
from collections import Counter


def count_pairs(ids):
    return Counter(zip(ids, ids[1:]))


def merge(ids, pair, new_id):
    """把 ids 里所有相邻的 pair 换成 new_id。"""
    out, i = [], 0
    while i < len(ids):
        if i < len(ids) - 1 and (ids[i], ids[i + 1]) == pair:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


class BPE:
    def __init__(self):
        self.merges = {}                                   # (a, b) -> 新 id,按学到的先后顺序
        self.vocab = {i: bytes([i]) for i in range(256)}   # id -> 字节串,0~255 是原始字节

    def train(self, text, num_merges, verbose=False):
        ids = list(text.encode("utf-8"))
        for step in range(num_merges):
            pairs = count_pairs(ids)
            if not pairs:
                break
            pair = max(pairs, key=pairs.get)               # 出现最多的相邻对
            if pairs[pair] < 2:                            # 没有重复的对了,再合并没有意义
                break
            new_id = 256 + step
            ids = merge(ids, pair, new_id)
            self.merges[pair] = new_id
            self.vocab[new_id] = self.vocab[pair[0]] + self.vocab[pair[1]]
            if verbose:
                print(f"第{step + 1}次合并: {self.show(pair[0])} + {self.show(pair[1])} → {self.show(new_id)}"
                      f"  (出现 {pairs[pair]} 次)  序列长度 {len(ids)}")
        return ids

    def encode(self, text):
        ids = list(text.encode("utf-8"))
        while len(ids) >= 2:
            pairs = count_pairs(ids)
            # 在当前出现的对里,找"最早学到"的那条合并规则
            pair = min(pairs, key=lambda p: self.merges.get(p, float("inf")))
            if pair not in self.merges:
                break
            ids = merge(ids, pair, self.merges[pair])
        return ids

    def decode(self, ids):
        return b"".join(self.vocab[i] for i in ids).decode("utf-8", errors="replace")

    def show(self, i):
        return repr(self.vocab[i].decode("utf-8", errors="replace"))

    def pieces(self, ids):
        return " | ".join(self.vocab[i].decode("utf-8", errors="replace") for i in ids)


CORPUS = (
    "语言模型根据前文预测下一个词。大语言模型是很大的语言模型。"
    "训练语言模型需要很多文本。语言模型把文本切成词元。"
    "模型预测下一个词元,再把词元拼回文本。"
    "注意力机制让模型看到前文。大模型的训练需要很多算力。"
) * 20


if __name__ == "__main__":
    print('--- 1. 经典例子 "aaabdaaabac" ---')
    text = "aaabdaaabac"
    bpe = BPE()
    print("原始字节:", list(text.encode("utf-8")), f" 长度 {len(text)}")
    ids = bpe.train(text, num_merges=3, verbose=True)
    print("训练后的序列:", ids)
    print("解码回来    :", bpe.decode(ids), " 可逆?", bpe.decode(bpe.encode(text)) == text)

    print("\n--- 2. 在一小段中文上训练 ---")
    raw = CORPUS.encode("utf-8")
    print(f"语料 {len(CORPUS)} 个字符 = {len(raw)} 个字节(每个汉字 3 个字节)")
    print('"语" 的 UTF-8 字节:', list("语".encode("utf-8")))
    bpe = BPE()
    bpe.train(CORPUS, num_merges=60)
    print("前 12 条合并规则学到的 token:")
    print("  ", [bpe.show(256 + i) for i in range(12)])
    print("最后 12 条合并规则学到的 token:")
    n = len(bpe.merges)
    print("  ", [bpe.show(256 + i) for i in range(n - 12, n)])
    sent = "大语言模型预测下一个词元。"
    ids = bpe.encode(sent)
    print(f'编码 "{sent}"')
    print(f"   {len(sent)} 个字符 / {len(sent.encode('utf-8'))} 个字节 → {len(ids)} 个 token")
    print("   切分:", bpe.pieces(ids))
    print("   ids :", ids)

    print("\n--- 3. 没见过的字 ---")
    sent = "模型喜欢猫。"
    ids = bpe.encode(sent)
    print(f'编码 "{sent}" → {len(ids)} 个 token')
    print("   ids :", ids)
    print("   其中小于 256 的是原始字节:没见过的字退回到字节,不会报错")
    print("   解码回来:", bpe.decode(ids), " 可逆?", bpe.decode(ids) == sent)
    print("   单独解码半个汉字:", repr(bpe.decode(ids[2:3])), "(一个字节不是合法的 UTF-8)")

    print("\n--- 4. 词表大小 vs 序列长度 ---")
    print(f"{'合并次数':>8}{'词表大小':>10}{'语料的 token 数':>16}{'压缩比':>8}")
    for num in (0, 10, 30, 60, 120):
        b = BPE()
        ids = b.train(CORPUS, num_merges=num)
        print(f"{num:>10}{256 + len(b.merges):>12}{len(ids):>18}{len(raw) / len(ids):>10.2f}")
