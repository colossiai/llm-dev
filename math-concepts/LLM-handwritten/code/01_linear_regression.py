"""手写系列-1:手写 Linear Regression。

1. 笔记第 2~5 节的手算:一次预测、loss、一步梯度下降
2. 笔记第 6 节:纯 Python 训练循环,学出 y = 2x + 1
3. 手写的梯度公式 vs PyTorch autograd
4. 笔记第 7 节:矩阵形式 y = XW + b

运行:
    ./run.sh 01_linear_regression.py
"""
import torch

data = [(1, 3), (2, 5), (3, 7), (4, 9)]          # 真实规律:y = 2x + 1


def grads(w, b):
    """MSE 对 w、b 的梯度(手推公式)。返回 loss, dw, db。"""
    n = len(data)
    loss = dw = db = 0.0
    for x, y in data:
        error = (w * x + b) - y
        loss += error ** 2
        dw += 2 * error * x                       # d(error^2)/dw = 2 * error * x
        db += 2 * error                           # d(error^2)/db = 2 * error
    return loss / n, dw / n, db / n


if __name__ == "__main__":
    print("--- 1. 手算:w = 0.5, b = 1, x = 4, 真实 y = 9 ---")
    w, b, x, y = 0.5, 1.0, 4, 9
    y_hat = w * x + b
    print(f"预测 ŷ = {w}×{x} + {b} = {y_hat}")
    print(f"误差 = {y_hat - y}   loss = {(y_hat - y) ** 2}")
    dw = 2 * (y_hat - y) * x
    print(f"dLoss/dw = 2 × ({y_hat - y}) × {x} = {dw}(负数 → 应该增大 w)")
    print(f"走一步(lr = 0.01):w = {w} - 0.01 × ({dw}) = {w - 0.01 * dw}")

    print("\n--- 2. 纯 Python 训练循环 ---")
    w, b, lr = 0.0, 0.0, 0.01
    for epoch in range(1000):
        loss, dw, db = grads(w, b)
        w -= lr * dw
        b -= lr * db
        if epoch % 200 == 0 or epoch == 999:
            print(f"epoch {epoch:>4}   loss = {loss:8.5f}   w = {w:.4f}   b = {b:.4f}")
    print("笔记里 1000 轮后只是'接近' 2 和 1;把 lr 调到 0.05 再跑 1000 轮:")
    w2, b2 = 0.0, 0.0
    for _ in range(1000):
        _, dw, db = grads(w2, b2)
        w2, b2 = w2 - 0.05 * dw, b2 - 0.05 * db
    print(f"   w = {w2:.4f}   b = {b2:.4f}")

    print("\n--- 3. 手写梯度 vs autograd(在 w = 0.5, b = 1 处)---")
    _, dw, db = grads(0.5, 1.0)
    X = torch.tensor([[float(x)] for x, _ in data])            # (4, 1)
    Y = torch.tensor([[float(y)] for _, y in data])            # (4, 1)
    wt = torch.tensor(0.5, requires_grad=True)
    bt = torch.tensor(1.0, requires_grad=True)
    ((X * wt + bt - Y) ** 2).mean().backward()
    print(f"手写     dw = {dw:.4f}   db = {db:.4f}")
    print(f"autograd dw = {wt.grad.item():.4f}   db = {bt.grad.item():.4f}")

    print("\n--- 4. 矩阵形式 y = XW + b ---")
    W = torch.tensor([[2.0]])                                  # (1, 1)
    print("X 形状", tuple(X.shape), " W 形状", tuple(W.shape), " XW 形状", tuple((X @ W).shape))
    print("XW     =", (X @ W).flatten().tolist())
    print("XW + 1 =", (X @ W + 1).flatten().tolist(), " 和真实 y 一致?", torch.equal(X @ W + 1, Y))
