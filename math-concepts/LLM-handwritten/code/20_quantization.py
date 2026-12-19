"""手写系列-20:手写量化(把浮点权重压成几个 bit 的整数)。

1. 手算:4 个权重,量化到 4 bit
2. bit 数越少,误差越大
3. 对模型的影响:把一个训练好的小模型量化到不同精度,看 loss 和正确率
4. 离群值问题:一个特别大的权重会拖累整个矩阵;按行量化可以缓解
5. 省多少内存

运行:
    ./run.sh 20_quantization.py
"""
import copy
import random
import torch
import torch.nn.functional as F

import toy_capitals as tc


def quantize(w, bits, dim=None):
    """对称均匀量化。dim=None:整个张量共用一个 scale;dim=1:每一行各用一个 scale。
    返回 (整数, scale)。"""
    levels = 2 ** (bits - 1) - 1                                # 4 bit → 整数范围 -7 ~ 7
    max_abs = w.abs().max() if dim is None else w.abs().amax(dim=dim, keepdim=True)
    scale = max_abs / levels                                    # 一格代表多大
    q = torch.round(w / scale).clamp(-levels, levels)           # 四舍五入到最近的格子
    return q, scale


def dequantize(q, scale):
    return q * scale


def fake_quant(w, bits, dim=None):
    """量化再还原:得到"被量化弄脏了"的浮点权重,用来测影响。"""
    return dequantize(*quantize(w, bits, dim))


def rel_err(w, w_hat):
    return (torch.linalg.norm(w - w_hat) / torch.linalg.norm(w)).item()


def quantized_copy(model, bits, dim=None):
    m = copy.deepcopy(model)
    with torch.no_grad():
        for p in m.parameters():
            if p.dim() >= 2:                                    # 只量化权重矩阵和 embedding
                p.copy_(p.half().float() if bits == 16 else fake_quant(p, bits, dim))
    return m


if __name__ == "__main__":
    torch.manual_seed(0)
    torch.set_printoptions(precision=3, sci_mode=False)

    print("--- 1. 手算:量化到 4 bit(整数范围 -7 ~ 7)---")
    w = torch.tensor([0.10, -0.42, 0.27, 0.80])
    q, scale = quantize(w, 4)
    print(f"原始权重        {[round(v, 2) for v in w.tolist()]}")
    print(f"scale = 最大绝对值 / 7 = 0.80 / 7 = {scale.item():.4f}")
    print(f"w / scale       {[round(v, 2) for v in (w / scale).tolist()]}")
    print(f"四舍五入(存这个){[int(v) for v in q.tolist()]}")
    print(f"还原 = 整数×scale {[round(v, 3) for v in dequantize(q, scale).tolist()]}")
    print(f"误差            {[round(v, 3) for v in (dequantize(q, scale) - w).tolist()]}   (最大不超过半格 = {scale.item() / 2:.4f})")

    base = tc.get_pretrained()
    model = tc.sft(copy.deepcopy(base), tc.SEEN)                # 一个训练好的小模型
    W = model.blocks[0].mlp[0].weight.detach()                  # 取其中一个权重矩阵

    print(f"\n--- 2. 一个真实的权重矩阵 {tuple(W.shape)}:bit 数 vs 误差 ---")
    print(f"{'bit':>4}{'整数范围':>12}{'相对误差':>10}")
    for bits in (8, 6, 4, 3, 2):
        lv = 2 ** (bits - 1) - 1
        print(f"{bits:>4}{f'-{lv} ~ {lv}':>14}{rel_err(W, fake_quant(W, bits)):>12.2%}")

    print("\n--- 3. 量化整个模型:loss 和正确率 ---")
    rng = random.Random(123)
    x, y = tc.pretrain_batch(64, rng)                           # 一批固定的续写数据

    @torch.no_grad()
    def evaluate(bits, dim=None):
        """续写 loss 用预训练模型测,问答正确率用 SFT 之后的模型测。"""
        b = base if bits is None else quantized_copy(base, bits, dim)
        m = model if bits is None else quantized_copy(model, bits, dim)
        loss = F.cross_entropy(b(x).reshape(-1, tc.VOCAB), y.reshape(-1)).item()
        return loss, tc.exact_match(m, tc.SEEN), tc.exact_match(m, tc.HELD)

    print(f"{'精度':<16}{'续写 loss':>10}{'问答正确率(见过)':>16}{'问答正确率(没见过)':>18}")
    loss, a, b = evaluate(None)
    print(f"{'FP32(原始)':<15}{loss:>11.4f}{a:>16.0%}{b:>20.0%}")
    for bits in (16, 8, 6, 4, 3, 2):
        loss, a, b = evaluate(bits)
        name = "FP16" if bits == 16 else f"{bits} bit"
        print(f"{name:<17}{loss:>11.4f}{a:>16.0%}{b:>20.0%}")
    print("按行量化(每一行各用一个 scale):")
    for bits in (4, 3, 2):
        loss, a, b = evaluate(bits, dim=1)
        print(f"{str(bits) + ' bit 按行':<15}{loss:>11.4f}{a:>16.0%}{b:>20.0%}")

    print("\n--- 4. 离群值:一个大权重拖累整个矩阵(4 bit)---")
    M = torch.randn(64, 64) * 0.02
    print(f"正常矩阵                 相对误差 {rel_err(M, fake_quant(M, 4)):.1%}")
    M_out = M.clone()
    M_out[0, 0] = 1.0                                           # 塞进一个比别人大 50 倍的权重
    print(f"加一个离群值,整体量化     相对误差 {rel_err(M_out[1:], fake_quant(M_out, 4)[1:]):.1%}(只看其余 63 行)")
    print(f"加一个离群值,按行量化     相对误差 {rel_err(M_out[1:], fake_quant(M_out, 4, dim=1)[1:]):.1%}(只看其余 63 行)")
    print(f"整体量化时 scale = {quantize(M_out, 4)[1].item():.4f},而正常权重的标准差只有 0.02 → 几乎全被四舍五入成 0")

    print("\n--- 5. 内存(只算权重)---")
    n = sum(p.numel() for p in model.parameters())
    print(f"本脚本的小模型:{n:,} 个参数")
    print(f"{'精度':<8}{'每个参数':>10}{'本模型':>12}{'7B 模型':>12}")
    for name, bytes_per in (("FP32", 4), ("FP16", 2), ("8 bit", 1), ("4 bit", 0.5)):
        print(f"{name:<9}{str(bytes_per) + ' 字节':>10}{n * bytes_per / 1e6:>10.2f} MB{7e9 * bytes_per / 1e9:>10.1f} GB")
