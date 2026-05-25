from __future__ import annotations

import argparse
import random
from typing import List, Sequence, Tuple

import numpy as np

from bpe import build_word_freq, encode_sentence, train_bpe
from data import load_tsv
from metrics import accuracy, confusion_matrix, macro_f1
from pretokenize import pretokenize
from vectorize import build_vocab, vectorize_corpus


def dense_matrix(X_sparse: Sequence[dict], d: int) -> np.ndarray:
    X = np.zeros((len(X_sparse), d), dtype=np.float32)
    for i, row in enumerate(X_sparse):
        for idx, count in row.items():
            if 0 <= idx < d:
                X[i, idx] = count
    return X


def build_features(data_dir: str, merges: int, vocab_size: int):
    train_texts, train_y = load_tsv(f"{data_dir}/train.tsv")
    dev_texts, dev_y = load_tsv(f"{data_dir}/dev.tsv")
    test_texts, test_y = load_tsv(f"{data_dir}/test.tsv")
    train_words = [pretokenize(t) for t in train_texts]
    dev_words = [pretokenize(t) for t in dev_texts]
    test_words = [pretokenize(t) for t in test_texts]
    merges_list = train_bpe(build_word_freq(train_words), merges=merges)
    train_toks = [encode_sentence(words, merges_list) for words in train_words]
    dev_toks = [encode_sentence(words, merges_list) for words in dev_words]
    test_toks = [encode_sentence(words, merges_list) for words in test_words]
    vocab = build_vocab(train_toks, vocab_size=vocab_size)
    X_train = dense_matrix(vectorize_corpus(train_toks, vocab), len(vocab))
    X_dev = dense_matrix(vectorize_corpus(dev_toks, vocab), len(vocab))
    X_test = dense_matrix(vectorize_corpus(test_toks, vocab), len(vocab))
    return X_train, np.array(train_y, dtype=np.float32), X_dev, np.array(dev_y, dtype=np.float32), X_test, np.array(test_y, dtype=np.float32)


def sigmoid(x: np.ndarray) -> np.ndarray:
    out = np.empty_like(x, dtype=np.float32)
    pos = x >= 0
    neg = ~pos
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    ex = np.exp(x[neg])
    out[neg] = ex / (1.0 + ex)
    return out


def init_params(d: int, m: int, rng: np.random.Generator):
    scale = np.sqrt(2.0 / max(1, d))
    return {
        "W1": rng.normal(0.0, scale, size=(m, d)).astype(np.float32),
        "b1": np.zeros(m, dtype=np.float32),
        "w2": rng.normal(0.0, scale, size=m).astype(np.float32),
        "b2": np.float32(0.0),
    }


def forward(X: np.ndarray, params: dict):
    Z = X @ params["W1"].T + params["b1"]
    H = np.maximum(Z, 0.0)
    s = H @ params["w2"] + params["b2"]
    p = sigmoid(s)
    return p, {"X": X, "Z": Z, "H": H, "p": p}


def backward(y: np.ndarray, params: dict, cache: dict, l2: float):
    X = cache["X"]
    Z = cache["Z"]
    H = cache["H"]
    p = cache["p"]
    B = float(len(y))
    ds = (p - y) / B
    grad_w2 = H.T @ ds + l2 * params["w2"]
    grad_b2 = np.sum(ds)
    dH = ds[:, None] * params["w2"][None, :]
    dZ = dH * (Z > 0.0)
    grad_W1 = dZ.T @ X + l2 * params["W1"]
    grad_b1 = np.sum(dZ, axis=0)
    return {"W1": grad_W1, "b1": grad_b1, "w2": grad_w2, "b2": grad_b2}


def batch_loss(y: np.ndarray, p: np.ndarray, params: dict, l2: float) -> float:
    p = np.clip(p, 1e-12, 1.0 - 1e-12)
    ce = -np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p))
    reg = 0.5 * l2 * (np.sum(params["W1"] * params["W1"]) + np.sum(params["w2"] * params["w2"]))
    return float(ce + reg)


def predict(X: np.ndarray, params: dict) -> List[int]:
    p, _ = forward(X, params)
    return [1 if pi >= 0.5 else 0 for pi in p]


def train_model(X_train, y_train, X_dev, y_dev, hidden_size, lr, epochs, batch_size, l2, seed):
    rng = np.random.default_rng(seed)
    params = init_params(X_train.shape[1], hidden_size, rng)
    best_params = {k: np.array(v, copy=True) for k, v in params.items()}
    best_score = -1.0
    best_loss = float("inf")
    best_epoch = 0
    n = len(y_train)
    for epoch in range(1, epochs + 1):
        order = rng.permutation(n)
        for start in range(0, n, batch_size):
            idx = order[start:start + batch_size]
            p, cache = forward(X_train[idx], params)
            grads = backward(y_train[idx], params, cache, l2)
            for key in ("W1", "b1", "w2", "b2"):
                params[key] = params[key] - lr * grads[key]
        dev_pred = predict(X_dev, params)
        dev_score = macro_f1(y_dev.astype(int).tolist(), dev_pred)
        dev_p, _ = forward(X_dev, params)
        dev_loss = batch_loss(y_dev, dev_p, params, l2)
        if dev_score > best_score or (dev_score == best_score and dev_loss < best_loss):
            best_score = dev_score
            best_loss = dev_loss
            best_epoch = epoch
            best_params = {k: np.array(v, copy=True) for k, v in params.items()}
    return best_params, best_epoch


def tune(X_train, y_train, X_dev, y_dev, hidden_grid, lr_grid, epochs, batch_size, l2, seed):
    best = None
    for hidden_size in hidden_grid:
        for lr in lr_grid:
            params, epoch = train_model(X_train, y_train, X_dev, y_dev, hidden_size, lr, epochs, batch_size, l2, seed)
            pred = predict(X_dev, params)
            score = macro_f1(y_dev.astype(int).tolist(), pred)
            if best is None or score > best[0]:
                best = (score, hidden_size, lr, epoch, params)
    return best[1], best[2], best[3], best[4]


def print_metrics(name: str, y_true: np.ndarray, y_pred: List[int]) -> None:
    yt = y_true.astype(int).tolist()
    tp, fp, tn, fn = confusion_matrix(yt, y_pred)
    print(f"{name} accuracy: {accuracy(yt, y_pred):.6f}")
    print(f"{name} macro_f1: {macro_f1(yt, y_pred):.6f}")
    print(f"{name} confusion: TP={tp} FP={fp} TN={tn} FN={fn}")


def parse_grid(s: str, cast):
    return [cast(x.strip()) for x in s.split(",") if x.strip()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--feature_set", default="subword", choices=["subword"])
    ap.add_argument("--merges", type=int, default=200)
    ap.add_argument("--vocab_size", type=int, default=500)
    ap.add_argument("--hidden_size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--l2", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--tune", action="store_true")
    ap.add_argument("--hidden_grid", default="16,32,64")
    ap.add_argument("--lr_grid", default="0.1,0.05,0.01")
    args = ap.parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    X_train, y_train, X_dev, y_dev, X_test, y_test = build_features(args.data, args.merges, args.vocab_size)
    if args.tune:
        hidden, lr, best_epoch, params = tune(X_train, y_train, X_dev, y_dev, parse_grid(args.hidden_grid, int), parse_grid(args.lr_grid, float), args.epochs, args.batch_size, args.l2, args.seed)
    else:
        hidden = args.hidden_size
        lr = args.lr
        params, best_epoch = train_model(X_train, y_train, X_dev, y_dev, hidden, lr, args.epochs, args.batch_size, args.l2, args.seed)
    print("IMPLEMENTATION: numpy")
    print(f"HIDDEN_SIZE: {hidden}")
    print(f"LEARNING_RATE: {lr}")
    print(f"BEST_EPOCH: {best_epoch}")
    print_metrics("DEV", y_dev, predict(X_dev, params))
    print_metrics("TEST", y_test, predict(X_test, params))


if __name__ == "__main__":
    main()
