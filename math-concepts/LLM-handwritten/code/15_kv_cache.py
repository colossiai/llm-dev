"""手写系列-15:训练 vs 推理,以及 KV cache。

1. 训练:一次前向 = T 个预测(位置 t 的输出,和"只喂前 t 个 token"的最后一个输出完全相同)
2. 反例:去掉因果 mask,上面的性质就不成立了
3. 推理:朴素生成 vs 带 KV cache 的生成,结果相同
4. 计时:生成越长,差距越大
5. cache 占多少内存

运行:
    ./run.sh 15_kv_cache.py
"""
import time
import torch

from tiny_gpt import GPT


@torch.no_grad()
def generate_naive(model, idx, n):
    """每一步都把整个序列重新算一遍,只用最后一个位置的输出。"""
    work = 0
    for _ in range(n):
        logits = model(idx)                              # 重算全部 t 个位置
        work += idx.size(1)
        next_id = logits[:, -1].argmax(dim=-1, keepdim=True)
        idx = torch.cat([idx, next_id], dim=1)
    return idx, work


@torch.no_grad()
def generate_cached(model, idx, n):
    """提示词算一遍并存下每层的 K、V;之后每一步只算新来的那一个 token。"""
    caches = [{} for _ in model.blocks]                  # 每层一个 cache
    logits = model(idx, caches=caches)                   # 先把提示词过一遍,填满 cache
    work = idx.size(1)
    for _ in range(n):
        next_id = logits[:, -1].argmax(dim=-1, keepdim=True)
        idx = torch.cat([idx, next_id], dim=1)
        logits = model(next_id, caches=caches, pos_offset=idx.size(1) - 1)   # 只喂 1 个 token
        work += 1
    return idx, work, caches


if __name__ == "__main__":
    torch.manual_seed(0)
    V = 65
    model = GPT(vocab_size=V, block_size=1024, n_layer=6, n_head=6, n_embd=384).eval()

    print("--- 1. 训练:一次前向同时给出 T 个位置的预测 ---")
    x = torch.randint(0, V, (1, 8))
    with torch.no_grad():
        full = model(x)                                  # (1, 8, V):一次算出 8 个位置
        print(f"输入 {tuple(x.shape)} → 输出 {tuple(full.shape)}")
        for t in (1, 4, 8):
            prefix = model(x[:, :t])[:, -1]              # 只喂前 t 个,取最后一个位置
            same = torch.allclose(full[:, t - 1], prefix, atol=1e-4)
            print(f"完整序列里位置 {t} 的输出 == 只喂前 {t} 个 token 的最后输出?  {same}")

    print("\n--- 2. 反例:去掉因果 mask ---")
    with torch.no_grad():
        for b in model.blocks:
            b.attn.mask.fill_(1.0)                       # 所有位置都能互相看
        full_nomask = model(x)
        prefix = model(x[:, :4])[:, -1]
        print("去掉 mask 后,位置 4 的输出 == 只喂前 4 个的最后输出? ",
              torch.allclose(full_nomask[:, 3], prefix, atol=1e-4), "(位置 4 偷看了后面的 token)")
        for b in model.blocks:
            b.attn.mask.copy_(torch.tril(torch.ones_like(b.attn.mask)))   # 恢复

    print("\n--- 3. 朴素生成 vs KV cache:结果一样吗 ---")
    prompt = torch.randint(0, V, (1, 10))
    a, work_a = generate_naive(model, prompt, 50)
    b, work_b, caches = generate_cached(model, prompt, 50)
    print("生成的 60 个 token 完全相同?", torch.equal(a, b))
    print(f"处理的'位置次数':朴素 {work_a}   带 cache {work_b}")
    k = caches[0]["k"]
    print(f"第 0 层 cache 里 K 的形状 {tuple(k.shape)}   (batch, heads, 已见过的 token 数, head_dim)")

    print("\n--- 4. 计时(提示词 10 个 token,贪心生成 N 个)---")
    print(f"{'N':>5}{'朴素(秒)':>12}{'cache(秒)':>12}{'加速':>8}{'朴素处理的位置数':>18}{'cache 处理的位置数':>20}")
    for n in (50, 200, 500):
        t0 = time.perf_counter(); _, wa = generate_naive(model, prompt, n); ta = time.perf_counter() - t0
        t0 = time.perf_counter(); _, wb, _ = generate_cached(model, prompt, n); tb = time.perf_counter() - t0
        print(f"{n:>5}{ta:>14.2f}{tb:>14.2f}{ta / tb:>9.1f}x{wa:>18,}{wb:>20,}")

    print("\n--- 5. cache 占多少内存:2 × 层数 × 序列长度 × C 个数 ---")
    print(f"{'模型':<26}{'层数':>4}{'C':>6}{'上下文':>8}{'cache 大小':>14}")
    for name, L, C, T, bytes_per in (("本脚本的模型 (FP32)", 6, 384, 1024, 4),
                                      ("GPT-2 small (FP32)", 12, 768, 1024, 4),
                                      ("假想的大模型 (FP16)", 32, 4096, 8192, 2),
                                      ("同上,上下文 128k", 32, 4096, 131072, 2)):
        size = 2 * L * T * C * bytes_per
        text = f"{size / 1e9:.2f} GB" if size >= 1e9 else f"{size / 1e6:.1f} MB"
        print(f"{name:<26}{L:>4}{C:>6}{T:>8}{text:>14}")
    real = sum(c["k"].numel() + c["v"].numel() for c in caches) * 4
    print(f"实测:上面第 3 步结束时(60 个 token)cache 共 {real / 1e6:.2f} MB,"
          f"公式 2×6×60×384×4 字节 = {2 * 6 * 60 * 384 * 4 / 1e6:.2f} MB")
