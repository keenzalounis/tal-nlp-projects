from __future__ import annotations

import argparse
import random
from typing import List

import numpy as np
import torch
from torch import nn

from bpe import build_word_freq, encode_sentence, train_bpe
from data import load_tsv
from metrics import accuracy, confusion_matrix, macro_f1
from pretokenize import pretokenize
from vectorize import build_vocab, vectorize_corpus


def dense_matrix(X_sparse, d: int) -> np.ndarray:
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


class MLP(nn.Module):
    def __init__(self, d: int, m: int):
        super().__init__()
        self.lin1 = nn.Linear(d, m)
        self.lin2 = nn.Linear(m, 1)

    def forward(self, x):
        z = self.lin1(x)
        h = torch.relu(z)
        s = self.lin2(h).squeeze(-1)
        return s


def predict(model: nn.Module, X: torch.Tensor, batch_size: int) -> List[int]:
    model.eval()
    preds: List[int] = []
    with torch.no_grad():
        for start in range(0, X.shape[0], batch_size):
            logits = model(X[start:start + batch_size])
            p = torch.sigmoid(logits)
            preds.extend((p >= 0.5).long().cpu().tolist())
    return preds


def train_model(X_train, y_train, X_dev, y_dev, hidden_size: int, lr: float, epochs: int, batch_size: int, seed: int):
    torch.manual_seed(seed)
    model = MLP(X_train.shape[1], hidden_size)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    best_score = -1.0
    best_epoch = 0
    n = X_train.shape[0]
    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(n)
        for start in range(0, n, batch_size):
            idx = order[start:start + batch_size]
            x_batch = X_train[idx]
            y_batch = y_train[idx]
            optimizer.zero_grad()
            logits = model(x_batch)
            loss = criterion(logits, y_batch)
            loss.backward()
            optimizer.step()
        dev_pred = predict(model, X_dev, batch_size)
        dev_score = macro_f1(y_dev.long().cpu().tolist(), dev_pred)
        if dev_score > best_score:
            best_score = dev_score
            best_epoch = epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model, best_epoch


def tune(X_train, y_train, X_dev, y_dev, hidden_grid, lr_grid, epochs, batch_size, seed):
    best = None
    for hidden_size in hidden_grid:
        for lr in lr_grid:
            model, epoch = train_model(X_train, y_train, X_dev, y_dev, hidden_size, lr, epochs, batch_size, seed)
            pred = predict(model, X_dev, batch_size)
            score = macro_f1(y_dev.long().cpu().tolist(), pred)
            if best is None or score > best[0]:
                best = (score, hidden_size, lr, epoch, model)
    return best[1], best[2], best[3], best[4]


def print_metrics(name: str, y_true: torch.Tensor, y_pred: List[int]) -> None:
    yt = y_true.long().cpu().tolist()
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
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--tune", action="store_true")
    ap.add_argument("--hidden_grid", default="16,32,64")
    ap.add_argument("--lr_grid", default="0.1,0.05,0.01")
    args = ap.parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    X_train_np, y_train_np, X_dev_np, y_dev_np, X_test_np, y_test_np = build_features(args.data, args.merges, args.vocab_size)
    X_train = torch.tensor(X_train_np, dtype=torch.float32)
    y_train = torch.tensor(y_train_np, dtype=torch.float32)
    X_dev = torch.tensor(X_dev_np, dtype=torch.float32)
    y_dev = torch.tensor(y_dev_np, dtype=torch.float32)
    X_test = torch.tensor(X_test_np, dtype=torch.float32)
    y_test = torch.tensor(y_test_np, dtype=torch.float32)
    if args.tune:
        hidden, lr, best_epoch, model = tune(X_train, y_train, X_dev, y_dev, parse_grid(args.hidden_grid, int), parse_grid(args.lr_grid, float), args.epochs, args.batch_size, args.seed)
    else:
        hidden = args.hidden_size
        lr = args.lr
        model, best_epoch = train_model(X_train, y_train, X_dev, y_dev, hidden, lr, args.epochs, args.batch_size, args.seed)
    print("IMPLEMENTATION: pytorch")
    print(f"HIDDEN_SIZE: {hidden}")
    print(f"LEARNING_RATE: {lr}")
    print(f"BEST_EPOCH: {best_epoch}")
    print_metrics("DEV", y_dev, predict(model, X_dev, args.batch_size))
    print_metrics("TEST", y_test, predict(model, X_test, args.batch_size))


if __name__ == "__main__":
    main()
