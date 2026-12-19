"""一个最小的 GPT(结构同 nanoGPT / GPT-2),供 14、15 号脚本共用。

把手写系列前面的零件拼在一起:
    embedding + 位置编码(7)→ N 个 Block [多头注意力(3、4)+ MLP(2)+ 残差(5)+ LayerNorm(6)]
    → 最终 LayerNorm → 输出层

注意力层支持 KV cache(手写系列-15)。
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalSelfAttention(nn.Module):
    def __init__(self, C, n_head, block_size):
        super().__init__()
        self.n_head = n_head
        self.c_attn = nn.Linear(C, 3 * C)                    # 一次算出 Q、K、V
        self.c_proj = nn.Linear(C, C)                        # 输出投影
        self.register_buffer("mask", torch.tril(torch.ones(block_size, block_size)))   # buffer 不算参数

    def split_heads(self, t):                                # (B, T, C) → (B, h, T, C/h)
        B, T, C = t.shape
        return t.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)

    def forward(self, x, cache=None):
        B, T, C = x.shape
        q, k, v = (self.split_heads(t) for t in self.c_attn(x).split(C, dim=2))
        if cache is not None:                                # x 只有新来的 token
            if "k" in cache:
                k = torch.cat([cache["k"], k], dim=2)        # 接上以前存的 K、V
                v = torch.cat([cache["v"], v], dim=2)
            cache["k"], cache["v"] = k, v
        att = q @ k.transpose(-2, -1) / math.sqrt(k.size(-1))    # (B, h, T_q, T_k)
        T_k = k.size(2)                                      # 行:这次新来的 T 个位置;列:全部 T_k 个位置
        att = att.masked_fill(self.mask[T_k - T:T_k, :T_k] == 0, float("-inf"))
        y = F.softmax(att, dim=-1) @ v
        return self.c_proj(y.transpose(1, 2).reshape(B, T, C))


class Block(nn.Module):
    def __init__(self, C, n_head, block_size):
        super().__init__()
        self.ln_1 = nn.LayerNorm(C)
        self.attn = CausalSelfAttention(C, n_head, block_size)
        self.ln_2 = nn.LayerNorm(C)
        self.mlp = nn.Sequential(nn.Linear(C, 4 * C), nn.GELU(), nn.Linear(4 * C, C))

    def forward(self, x, cache=None):
        x = x + self.attn(self.ln_1(x), cache)
        x = x + self.mlp(self.ln_2(x))
        return x


class GPT(nn.Module):
    def __init__(self, vocab_size, block_size, n_layer, n_head, n_embd):
        super().__init__()
        self.block_size = block_size
        self.wte = nn.Embedding(vocab_size, n_embd)
        self.wpe = nn.Embedding(block_size, n_embd)
        self.blocks = nn.ModuleList([Block(n_embd, n_head, block_size) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size, bias=False)
        self.lm_head.weight = self.wte.weight                # 权重共享:输出层和 embedding 是同一个矩阵
        self.apply(self._init_weights)                       # GPT-2 的初始化,见手写系列-11
        for name, p in self.named_parameters():
            if name.endswith("c_proj.weight"):               # 写回残差流的投影,再除以 sqrt(2 × 层数)
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * n_layer))

    @staticmethod
    def _init_weights(module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, caches=None, pos_offset=0):
        T = idx.size(1)
        pos = torch.arange(pos_offset, pos_offset + T, device=idx.device)
        x = self.wte(idx) + self.wpe(pos)
        for i, block in enumerate(self.blocks):
            x = block(x, None if caches is None else caches[i])
        return self.lm_head(self.ln_f(x))                    # (B, T, vocab_size)
