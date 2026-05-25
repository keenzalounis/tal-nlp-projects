from __future__ import annotations

import math
import random
from typing import Dict, List, Tuple

Vector = List[float]
Matrix = List[List[float]]
Params = Dict[str, object]


def dot(u: Vector, v: Vector) -> float:
    return sum(ui * vi for ui, vi in zip(u, v))


def matvec(W: Matrix, x: Vector) -> Vector:
    return [dot(row, x) for row in W]


def relu(z: Vector) -> Vector:
    return [max(0.0, zi) for zi in z]


def relu_prime(z: Vector) -> Vector:
    return [1.0 if zi > 0.0 else 0.0 for zi in z]


def sigmoid(s: float) -> float:
    if s >= 0.0:
        e = math.exp(-s)
        return 1.0 / (1.0 + e)
    e = math.exp(s)
    return e / (1.0 + e)


def make_params(d: int = 2, m: int = 2, seed: int = 7) -> Params:
    rng = random.Random(seed)
    return {
        "W1": [[rng.uniform(-0.2, 0.2) for _ in range(d)] for _ in range(m)],
        "b1": [0.0 for _ in range(m)],
        "w2": [rng.uniform(-0.2, 0.2) for _ in range(m)],
        "b2": 0.0,
    }


def forward_one(x: Vector, params: Params) -> Tuple[float, Dict[str, object]]:
    W1 = params["W1"]
    b1 = params["b1"]
    w2 = params["w2"]
    b2 = params["b2"]
    z = [zi + bi for zi, bi in zip(matvec(W1, x), b1)]
    h = relu(z)
    s = dot(w2, h) + b2
    p = sigmoid(s)
    return p, {"x": x, "z": z, "h": h, "p": p}


def backward_one(x: Vector, y: int, cache: Dict[str, object], params: Params) -> Params:
    z = cache["z"]
    h = cache["h"]
    p = cache["p"]
    w2 = params["w2"]
    ds = p - y
    grad_w2 = [ds * hj for hj in h]
    grad_b2 = ds
    rp = relu_prime(z)
    dz = [ds * w2j * rpj for w2j, rpj in zip(w2, rp)]
    grad_W1 = [[dzj * xk for xk in x] for dzj in dz]
    grad_b1 = dz
    return {"W1": grad_W1, "b1": grad_b1, "w2": grad_w2, "b2": grad_b2}


def sgd_step(params: Params, grads: Params, lr: float) -> None:
    W1 = params["W1"]
    b1 = params["b1"]
    w2 = params["w2"]
    gW1 = grads["W1"]
    gb1 = grads["b1"]
    gw2 = grads["w2"]
    for j in range(len(W1)):
        for k in range(len(W1[j])):
            W1[j][k] -= lr * gW1[j][k]
        b1[j] -= lr * gb1[j]
        w2[j] -= lr * gw2[j]
    params["b2"] -= lr * grads["b2"]


def loss_dataset(X: List[Vector], y: List[int], params: Params) -> float:
    total = 0.0
    for xi, yi in zip(X, y):
        p, _ = forward_one(xi, params)
        p = min(max(p, 1e-12), 1.0 - 1e-12)
        total += -(yi * math.log(p) + (1 - yi) * math.log(1.0 - p))
    return total / len(y)


def predict(X: List[Vector], params: Params) -> List[int]:
    return [1 if forward_one(xi, params)[0] >= 0.5 else 0 for xi in X]


def train(X: List[Vector], y: List[int], epochs: int = 2000, lr: float = 0.1) -> Params:
    params = make_params()
    rng = random.Random(13)
    indices = list(range(len(y)))
    for _ in range(epochs):
        rng.shuffle(indices)
        for i in indices:
            p, cache = forward_one(X[i], params)
            grads = backward_one(X[i], y[i], cache, params)
            sgd_step(params, grads, lr)
    return params


def main() -> None:
    X = [[-1.0, -1.0], [-1.0, 1.0], [1.0, -1.0], [1.0, 1.0]]
    y = [0, 1, 1, 1]
    initial = make_params()
    initial_loss = loss_dataset(X, y, initial)
    params = train(X, y)
    final_loss = loss_dataset(X, y, params)
    preds = predict(X, params)
    print(f"TOY initial_loss: {initial_loss:.6f}")
    print(f"TOY final_loss: {final_loss:.6f}")
    print(f"TOY predictions: {preds}")


if __name__ == "__main__":
    main()
