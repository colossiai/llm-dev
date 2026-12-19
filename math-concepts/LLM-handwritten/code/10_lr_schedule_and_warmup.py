"""手写系列-10:学习率调度(warmup + 余弦衰减)、梯度裁剪、warmup 实验。

1. 手写 get_lr,打印学习率随步数的变化
2. 手写梯度裁剪
3. 实验:同一个小 Transformer,学习率 0.01,加不加 warmup 的区别
   (第 3 部分要训练 4 个小模型,CPU 上大约需要 1 分钟)
4. 扫学习率:warmup 在哪个区间才起决定作用(Post-Norm,3 个种子,约 2 分钟)

运行:
    ./run.sh 10_lr_schedule_and_warmup.py
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------- 1. 学习率调度 ----------
def get_lr(step, max_lr=3e-4, warmup=200, max_steps=5000, min_lr=3e-5):
    if step < warmup:                                        # 线性预热:从 0 爬到 max_lr
        return max_lr * (step + 1) / warmup
    if step >= max_steps:
        return min_lr
    ratio = (step - warmup) / (max_steps - warmup)           # 0 → 1
    return min_lr + 0.5 * (max_lr - min_lr) * (1 + math.cos(math.pi * ratio))


# ---------- 2. 梯度裁剪 ----------
def clip_grad_norm(grads, max_norm):
    """grads: 张量列表。总长度超过 max_norm 就整体等比例缩小,方向不变。"""
    total = math.sqrt(sum((g ** 2).sum().item() for g in grads))
    scale = min(1.0, max_norm / (total + 1e-6))
    return [g * scale for g in grads], total


# ---------- 3. warmup 实验 ----------
V, T, C = 16, 32, 64          # 词表、序列长度、隐藏维度


def make_batch(B, gen):
    """任务:x[t] = (x[t-1] + x[t-2]) mod 16,预测下一个 token。"""
    x = torch.zeros(B, T + 1, dtype=torch.long)
    x[:, :2] = torch.randint(0, V, (B, 2), generator=gen)
    for t in range(2, T + 1):
        x[:, t] = (x[:, t - 1] + x[:, t - 2]) % V
    return x[:, :-1], x[:, 1:]


class TinyGPT(nn.Module):
    def __init__(self, n_layer, pre_norm):
        super().__init__()
        self.wte, self.wpe = nn.Embedding(V, C), nn.Embedding(T, C)
        self.blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(C, 4, 4 * C, dropout=0.0, batch_first=True, norm_first=pre_norm)
            for _ in range(n_layer)
        ])
        self.head = nn.Linear(C, V)

    def forward(self, x):
        mask = nn.Transformer.generate_square_subsequent_mask(x.size(1))
        h = self.wte(x) + self.wpe(torch.arange(x.size(1)))
        for block in self.blocks:
            h = block(h, src_mask=mask)
        return self.head(h)


def train(pre_norm, warmup, lr=1e-2, steps=300, seed=0):
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    model = TinyGPT(n_layer=4, pre_norm=pre_norm)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    losses = []
    for step in range(steps):
        cur = lr * min(1.0, (step + 1) / warmup) if warmup else lr
        for group in opt.param_groups:
            group["lr"] = cur
        x, y = make_batch(32, gen)
        loss = F.cross_entropy(model(x).reshape(-1, V), y.reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return losses


if __name__ == "__main__":
    print("--- 1. 学习率调度:warmup 200 步,余弦衰减到 5000 步 ---")
    for step in (0, 49, 99, 199, 200, 1000, 2600, 4000, 4999, 6000):
        lr = get_lr(step)
        print(f"step {step:>5}   lr = {lr:.2e}   {'#' * round(lr / 3e-4 * 40)}")

    print("\n--- 2. 梯度裁剪 ---")
    grads = [torch.tensor([3.0, 4.0])]
    for max_norm in (10.0, 1.0):
        clipped, total = clip_grad_norm(grads, max_norm)
        print(f"原梯度 {grads[0].numpy()} 长度 {total:.1f}   max_norm={max_norm}   裁剪后 {clipped[0].numpy().round(3)}")

    print(f"\n--- 3. warmup 实验:学习率 0.01,训练 300 步(瞎猜的 loss = ln 16 = {math.log(V):.2f})---")
    print(f"{'结构':<12}{'warmup':>8}{'第 1 步':>10}{'第 50 步':>10}{'第 150 步':>10}{'最后 20 步平均':>14}")
    for pre_norm in (False, True):
        for warmup in (0, 100):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                ls = train(pre_norm, warmup)
            name = "Pre-Norm" if pre_norm else "Post-Norm"
            print(f"{name:<12}{warmup:>8}{ls[0]:>10.3f}{ls[49]:>10.3f}{ls[149]:>10.3f}{sum(ls[-20:]) / 20:>14.3f}", flush=True)

    print("\n--- 4. 扫学习率:Post-Norm,3 个种子,最后 20 步的平均 loss ---")
    print(f"{'学习率':>8}   {'不加 warmup':<22}{'warmup 100 步':<22}")
    for lr in (1e-3, 3e-3, 1e-2, 2e-2):
        row = []
        for warmup in (0, 100):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                finals = [sum(train(False, warmup, lr=lr, seed=seed)[-20:]) / 20 for seed in (0, 1, 2)]
            row.append("  ".join(f"{v:.2f}" for v in finals))
        print(f"{lr:>8}   {row[0]:<24}{row[1]:<24}", flush=True)
