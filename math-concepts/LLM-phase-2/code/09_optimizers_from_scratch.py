"""手写系列-9:手写 SGD / Momentum / Adam / AdamW。

1. 在一个"狭长山谷"上对比三种优化器
2. Adam 的第一步:步长和梯度大小无关
3. 手写实现和 torch.optim 对比
4. Adam + L2 与 AdamW 的区别

运行:
    ./run.sh 09_optimizers_from_scratch.py
"""
import torch

# ---------- 狭长山谷:loss = 0.5 * (x^2 + 100 * y^2) ----------
# x 方向平缓(曲率 1),y 方向陡峭(曲率 100)
CURV = torch.tensor([1.0, 100.0])


def loss_fn(w):
    return 0.5 * (CURV * w * w).sum()


def grad_fn(w):
    return CURV * w


# ---------- 三个手写优化器:每个都是"给梯度,返回新的 w" ----------
class SGD:
    def __init__(self, lr):
        self.lr = lr

    def step(self, w, g):
        return w - self.lr * g


class Momentum:
    def __init__(self, lr, mu=0.9):
        self.lr, self.mu, self.v = lr, mu, 0.0

    def step(self, w, g):
        self.v = self.mu * self.v + g              # 速度 = 旧速度衰减 + 新梯度
        return w - self.lr * self.v


class Adam:
    def __init__(self, lr, b1=0.9, b2=0.999, eps=1e-8, weight_decay=0.0, decoupled=True):
        self.lr, self.b1, self.b2, self.eps = lr, b1, b2, eps
        self.wd, self.decoupled = weight_decay, decoupled
        self.m, self.v, self.t = 0.0, 0.0, 0

    def step(self, w, g):
        if self.wd and not self.decoupled:
            g = g + self.wd * w                    # Adam + L2:衰减混进梯度
        self.t += 1
        self.m = self.b1 * self.m + (1 - self.b1) * g          # 梯度的 EMA(方向)
        self.v = self.b2 * self.v + (1 - self.b2) * g * g      # 梯度平方的 EMA(波动)
        m_hat = self.m / (1 - self.b1 ** self.t)               # 偏差修正
        v_hat = self.v / (1 - self.b2 ** self.t)
        if self.wd and self.decoupled:
            w = w - self.lr * self.wd * w          # AdamW:衰减直接作用在权重上
        return w - self.lr * m_hat / (v_hat.sqrt() + self.eps)


def run(opt, steps):
    w = torch.tensor([10.0, 1.0])
    for _ in range(steps):
        w = opt.step(w, grad_fn(w))
    return w, loss_fn(w).item()


if __name__ == "__main__":
    print("--- 1. 狭长山谷,起点 (10, 1),初始 loss = 100 ---")
    print(f"{'优化器':<22}{'50 步后 loss':>14}{'200 步后 loss':>16}    200 步后的 (x, y)")
    for name, make in (
        ("SGD lr=0.019", lambda: SGD(0.019)),
        ("SGD lr=0.021 (过大)", lambda: SGD(0.021)),
        ("Momentum lr=0.019", lambda: Momentum(0.019)),
        ("Adam lr=0.3", lambda: Adam(0.3)),
    ):
        _, l50 = run(make(), 50)
        w, l200 = run(make(), 200)
        print(f"{name:<22}{l50:>14.3e}{l200:>16.3e}    ({w[0].item():.4f}, {w[1].item():.4f})")

    print("\n--- 2. Adam 第一步的步长与梯度大小无关 ---")
    for g in (0.001, 4.0, 1000.0):
        opt = Adam(lr=0.1)
        w = opt.step(torch.tensor(0.0), torch.tensor(g))
        print(f"梯度 = {g:>8}   SGD 会走 {0.1 * g:>8.4f}   Adam 走了 {-w.item():.4f}")

    print("\n--- 3. 和 torch.optim 对比(同样的 10 步)---")
    for name, mine, make_ref in (
        ("Momentum", Momentum(0.01), lambda p: torch.optim.SGD(p, lr=0.01, momentum=0.9)),
        ("Adam", Adam(0.01), lambda p: torch.optim.Adam(p, lr=0.01)),
        ("AdamW", Adam(0.01, weight_decay=0.1), lambda p: torch.optim.AdamW(p, lr=0.01, weight_decay=0.1)),
        ("Adam+L2", Adam(0.01, weight_decay=0.1, decoupled=False),
         lambda p: torch.optim.Adam(p, lr=0.01, weight_decay=0.1)),
    ):
        w = torch.tensor([10.0, 1.0])
        p = torch.nn.Parameter(w.clone())
        ref = make_ref([p])
        for _ in range(10):
            w = mine.step(w, grad_fn(w))
            ref.zero_grad()
            loss_fn(p).backward()
            ref.step()
        print(f"{name:<9} 手写 {w.numpy().round(5)}   官方 {p.detach().numpy().round(5)}   一致? {torch.allclose(w, p.detach(), atol=1e-5)}")

    print("\n--- 4. Adam+L2 vs AdamW:权重衰减对两个参数是否一视同仁 ---")
    print("两个参数初始都是 1.0;梯度是正负交替的纯噪声(平均为 0),一个幅度 100,一个幅度 0.01")
    print("没有真实信号,所以权重的变化全部来自权重衰减。跑 500 步:")
    scale = torch.tensor([100.0, 0.01])
    for name, make in (("不加衰减", lambda: Adam(0.01)),
                       ("Adam+L2", lambda: Adam(0.01, weight_decay=0.1, decoupled=False)),
                       ("AdamW", lambda: Adam(0.01, weight_decay=0.1))):
        opt, w = make(), torch.tensor([1.0, 1.0])
        for t in range(500):
            w = opt.step(w, scale * (1.0 if t % 2 == 0 else -1.0))
        print(f"{name:<8} 梯度幅度大的参数 → {w[0].item():.3f}   梯度幅度小的参数 → {w[1].item():.3f}")
    print(f"参考:AdamW 理论值 (1 - lr*wd)^500 = {(1 - 0.01 * 0.1) ** 500:.3f}")
