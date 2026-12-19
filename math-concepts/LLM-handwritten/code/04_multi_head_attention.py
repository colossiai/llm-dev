"""手写系列-4:手写 multi-head attention。

1. 跟着笔记走一遍,打印每一步的形状
2. 验证:multi-head = 把 single-head 各做一遍再拼起来
3. 每个 head 有自己的一张注意力图
4. 和 nn.MultiheadAttention 对比

运行:
    ./run.sh 04_multi_head_attention.py
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def mha(x, Wq, Wk, Wv, Wo, num_heads, verbose=False):
    B, S, D = x.shape
    head_dim = D // num_heads
    log = print if verbose else (lambda *a: None)

    Q, K, V = x @ Wq, x @ Wk, x @ Wv
    log(f"Q = x @ Wq                 {tuple(Q.shape)}   (batch, seq, d_model)")

    Q = Q.view(B, S, num_heads, head_dim)
    log(f"view 切成多个 head         {tuple(Q.shape)}   (batch, seq, heads, head_dim)")
    Q = Q.transpose(1, 2)
    log(f"transpose(1, 2)            {tuple(Q.shape)}   (batch, heads, seq, head_dim)")
    K = K.view(B, S, num_heads, head_dim).transpose(1, 2)
    V = V.view(B, S, num_heads, head_dim).transpose(1, 2)

    scores = Q @ K.transpose(-2, -1) / head_dim ** 0.5
    log(f"Q @ K^T / sqrt(head_dim)   {tuple(scores.shape)}   (batch, heads, seq, seq)")
    weights = F.softmax(scores, dim=-1)
    out = weights @ V
    log(f"weights @ V                {tuple(out.shape)}   (batch, heads, seq, head_dim)")

    out = out.transpose(1, 2)
    log(f"transpose 回来             {tuple(out.shape)}   (batch, seq, heads, head_dim)")
    out = out.reshape(B, S, D)
    log(f"reshape 拼接               {tuple(out.shape)}   (batch, seq, d_model)")
    concat = out
    out = out @ Wo
    log(f"@ Wo                       {tuple(out.shape)}")
    return out, weights, concat


def single_head(x, Wq, Wk, Wv):
    """手写系列-3 的 single-head attention(带 batch 维)。"""
    Q, K, V = x @ Wq, x @ Wk, x @ Wv
    scores = Q @ K.transpose(-2, -1) / K.size(-1) ** 0.5
    return F.softmax(scores, dim=-1) @ V


if __name__ == "__main__":
    torch.manual_seed(0)
    torch.set_printoptions(precision=3, sci_mode=False)
    B, S, D, H = 2, 4, 8, 2
    hd = D // H
    x = torch.randn(B, S, D)
    Wq, Wk, Wv, Wo = (torch.randn(D, D) for _ in range(4))

    print(f"--- 1. 形状(batch={B}, seq_len={S}, d_model={D}, num_heads={H}, head_dim={hd})---")
    out, weights, concat = mha(x, Wq, Wk, Wv, Wo, H, verbose=True)

    print("\n--- 2. multi-head = 每个 head 单独做 single-head,再拼接 ---")
    heads = []
    for h in range(H):
        cols = slice(h * hd, (h + 1) * hd)                   # 这个 head 用的是权重矩阵的哪几列
        heads.append(single_head(x, Wq[:, cols], Wk[:, cols], Wv[:, cols]))
        print(f"head {h}: 用 Wq/Wk/Wv 的第 {cols.start}~{cols.stop - 1} 列,输出 {tuple(heads[-1].shape)}")
    print("拼接后和 mha(乘 Wo 之前)一致?", torch.allclose(torch.cat(heads, dim=-1), concat, atol=1e-5))

    print("\n--- 3. 每个 head 各有一张注意力图(第 0 个样本)---")
    for h in range(H):
        print(f"head {h}:\n{weights[0, h]}")
    print("每行之和:", [round(v, 3) for v in weights[0].sum(dim=-1).flatten().tolist()])

    print("\n--- 4. 和 nn.MultiheadAttention 对比 ---")
    ref = nn.MultiheadAttention(D, H, bias=False, batch_first=True)
    with torch.no_grad():
        # 官方实现算的是 x @ W.T,所以把我们的矩阵转置后填进去
        ref.in_proj_weight.copy_(torch.cat([Wq.T, Wk.T, Wv.T], dim=0))
        ref.out_proj.weight.copy_(Wo.T)
        ref_out, _ = ref(x, x, x)
    print("输出一致?", torch.allclose(out, ref_out, atol=1e-4))
