"""手写系列-2:手写 MLP(Linear → ReLU → Linear)+ MSE + 反向传播 + SGD。

1. 笔记第 2、3 节的手算:W1 x、ReLU
2. 为什么需要激活函数:两个线性层叠起来还是一个线性层
3. 手写反向传播,和 PyTorch autograd 对比
4. 训练:线性模型学不会 XOR,MLP 可以

运行:
    ./run.sh 02_mlp.py
"""
import numpy as np
import torch


def relu(z):
    return np.maximum(0, z)


def forward(X, p):
    """X: (N, 2)。返回预测和反向传播要用的中间量。"""
    z1 = X @ p["W1"] + p["b1"]          # (N, H)
    h = relu(z1)                        # (N, H)
    y = h @ p["W2"] + p["b2"]           # (N, 1)
    return y, (X, z1, h)


def backward(y, T, cache, p):
    """从 loss 往回,一层一层套链式法则。"""
    X, z1, h = cache
    N = X.shape[0]
    dy = 2 * (y - T) / N                # dLoss/dy          (N, 1)
    dW2 = h.T @ dy                      # dLoss/dW2         (H, 1)
    db2 = dy.sum(axis=0)
    dh = dy @ p["W2"].T                 # 传回隐藏层        (N, H)
    dz1 = dh * (z1 > 0)                 # 过 ReLU:负的位置梯度为 0
    dW1 = X.T @ dz1                     # dLoss/dW1         (2, H)
    db1 = dz1.sum(axis=0)
    return {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2}


def init(H, rng):
    return {"W1": rng.normal(0, 1, (2, H)), "b1": np.zeros(H),
            "W2": rng.normal(0, 1, (H, 1)), "b2": np.zeros(1)}


if __name__ == "__main__":
    np.set_printoptions(precision=4, suppress=True)

    print("--- 1. 笔记里的手算 ---")
    x = np.array([[2.0], [3.0]])
    W1 = np.array([[1.0, 2.0], [3.0, 4.0]])
    print("W1 @ x =", (W1 @ x).flatten(), "(笔记:[8, 18])")
    print("ReLU([-3, 2, -1, 5]) =", relu(np.array([-3, 2, -1, 5])))

    print("\n--- 2. 没有激活函数:两层线性 = 一层线性 ---")
    rng = np.random.default_rng(0)
    A, B, v = rng.normal(size=(4, 2)), rng.normal(size=(1, 4)), rng.normal(size=(2, 1))
    print("W2 @ (W1 @ x) =", (B @ (A @ v)).flatten())
    print("(W2 @ W1) @ x =", ((B @ A) @ v).flatten(), " ← 同一个数,(W2 @ W1) 就是一个 1×2 的矩阵")
    print("中间加 ReLU    =", (B @ relu(A @ v)).flatten(), " ← 不一样了,合并不成一个矩阵")

    X = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    T = np.array([[0.0], [1.0], [1.0], [0.0]])                 # XOR

    print("\n--- 3. 手写反向传播 vs autograd ---")
    p = init(4, np.random.default_rng(1))
    y, cache = forward(X, p)
    g = backward(y, T, cache, p)
    tp = {k: torch.tensor(v, requires_grad=True) for k, v in p.items()}
    ty = torch.relu(torch.tensor(X) @ tp["W1"] + tp["b1"]) @ tp["W2"] + tp["b2"]
    ((ty - torch.tensor(T)) ** 2).mean().backward()
    for k in p:
        same = np.allclose(g[k], tp[k].grad.numpy())
        print(f"d{k:<3} 形状 {str(g[k].shape):<7} 和 autograd 一致? {same}")

    print("\n--- 4. 训练 XOR(输入 [0,0] [0,1] [1,0] [1,1],目标 0 1 1 0)---")
    # 线性模型:y = X @ w + b
    w, b = np.zeros((2, 1)), 0.0
    for _ in range(2000):
        dy = 2 * (X @ w + b - T) / 4
        w, b = w - 0.1 * X.T @ dy, b - 0.1 * dy.sum()
    print("线性模型  预测", (X @ w + b).flatten(), f" loss = {((X @ w + b - T) ** 2).mean():.4f}")

    p = init(8, np.random.default_rng(1))
    for step in range(2001):
        y, cache = forward(X, p)
        if step in (0, 100, 500, 2000):
            print(f"MLP step {step:>4}  预测 {y.flatten()}  loss = {((y - T) ** 2).mean():.4f}")
        g = backward(y, T, cache, p)
        for k in p:
            p[k] -= 0.1 * g[k]                                  # SGD
