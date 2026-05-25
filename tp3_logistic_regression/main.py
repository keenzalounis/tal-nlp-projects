from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List


ROOT_DIR = Path(__file__).resolve().parent
for extra_dir in (ROOT_DIR / "code_tp2", ROOT_DIR / "code_tp1"):
    if str(extra_dir) not in sys.path:
        sys.path.insert(0, str(extra_dir))


from data import load_tsv
from pretokenize import pretokenize
from bpe import build_word_freq, train_bpe, encode_sentence
from vectorize import build_vocab, vectorize_corpus
from models import MajorityBaseline, LexiconHeuristic
from metrics import accuracy, macro_f1, confusion_matrix
from naive_bayes import NaiveBayesMultinomial, tune_alpha
from logistic_regression import LogisticRegressionBinary, tune_l2


def _pretokenize_corpus(texts: List[str]) -> List[List[str]]:
    return [pretokenize(t) for t in texts]


def _bpe_encode_corpus(pre_sents: List[List[str]], merges_list):
    return [encode_sentence(words, merges_list) for words in pre_sents]


def _print_metrics(split_name: str, y_true: List[int], y_pred: List[int]) -> None:
    tp, fp, tn, fn = confusion_matrix(y_true, y_pred)
    print(f"{split_name} accuracy: {accuracy(y_true, y_pred):.6f}")
    print(f"{split_name} macro_f1: {macro_f1(y_true, y_pred):.6f}")
    print(f"{split_name} confusion: TP={tp} FP={fp} TN={tn} FN={fn}")


def _parse_float_grid(s: str, arg_name: str) -> List[float]:
    values: List[float] = []
    for part in s.split(","):
        part = part.strip()
        if part:
            values.append(float(part))
    if not values:
        raise ValueError(f"{arg_name} must contain at least one float")
    return values


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=str, required=True, help="Path to data directory containing train/dev/test.tsv")
    ap.add_argument("--model", type=str, required=True, choices=["majority", "lexicon", "nb", "lr"])
    ap.add_argument("--merges", type=int, default=200)
    ap.add_argument("--vocab_size", type=int, default=5000)

    ap.add_argument("--alpha", type=float, default=1.0, help="Additive smoothing alpha (NB only)")
    ap.add_argument("--tune_alpha", action="store_true", help="Tune alpha on dev (NB only)")
    ap.add_argument(
        "--alpha_grid",
        type=str,
        default="0.1,0.5,1.0,2.0",
        help="Comma-separated alpha values (NB tuning)",
    )

    ap.add_argument("--lr", type=float, default=0.1, help="Learning rate (LR only)")
    ap.add_argument("--epochs", type=int, default=200, help="Number of epochs (LR only)")
    ap.add_argument("--l2", type=float, default=0.0, help="L2 regularization strength (LR only)")
    ap.add_argument("--tune_l2", action="store_true", help="Tune L2 on dev (LR only)")
    ap.add_argument(
        "--l2_grid",
        type=str,
        default="0.0,1e-4,1e-3,1e-2",
        help="Comma-separated L2 values (LR tuning)",
    )

    args = ap.parse_args()

    train_texts, train_y = load_tsv(f"{args.data}/train.tsv")
    dev_texts, dev_y = load_tsv(f"{args.data}/dev.tsv")
    test_texts, test_y = load_tsv(f"{args.data}/test.tsv")

    train_words = _pretokenize_corpus(train_texts)
    dev_words = _pretokenize_corpus(dev_texts)
    test_words = _pretokenize_corpus(test_texts)

    word_freq = build_word_freq(train_words)
    merges_list = train_bpe(word_freq, merges=args.merges)

    train_bpe_toks = _bpe_encode_corpus(train_words, merges_list)
    dev_bpe_toks = _bpe_encode_corpus(dev_words, merges_list)
    test_bpe_toks = _bpe_encode_corpus(test_words, merges_list)

    vocab = build_vocab(train_bpe_toks, vocab_size=args.vocab_size)
    X_train = vectorize_corpus(train_bpe_toks, vocab)
    X_dev = vectorize_corpus(dev_bpe_toks, vocab)
    X_test = vectorize_corpus(test_bpe_toks, vocab)

    if args.model == "majority":
        model = MajorityBaseline()
        model.fit(train_y)
        dev_pred = model.predict(X_dev)
        test_pred = model.predict(X_test)

    elif args.model == "lexicon":
        model = LexiconHeuristic(pos_words=["great", "good"], neg_words=["bad", "boring"])
        model.fit(merges_list, vocab)
        dev_pred = model.predict(X_dev)
        test_pred = model.predict(X_test)

    elif args.model == "nb":
        d = len(vocab)

        if args.tune_alpha:
            grid = _parse_float_grid(args.alpha_grid, "--alpha_grid")
            best_alpha, model = tune_alpha(
                X_train=X_train,
                y_train=train_y,
                X_dev=X_dev,
                y_dev=dev_y,
                vocab_size=d,
                alphas=grid,
                scorer=macro_f1,
            )
        else:
            model = NaiveBayesMultinomial(vocab_size=d, alpha=args.alpha)
            model.fit(X_train, train_y)

        dev_pred = model.predict(X_dev)
        test_pred = model.predict(X_test)

    else:
        d = len(vocab)

        if args.tune_l2:
            grid = _parse_float_grid(args.l2_grid, "--l2_grid")
            best_l2, model = tune_l2(
                X_train=X_train,
                y_train=train_y,
                X_dev=X_dev,
                y_dev=dev_y,
                vocab_size=d,
                learning_rate=args.lr,
                epochs=args.epochs,
                l2_values=grid,
                scorer=macro_f1,
            )
        else:
            model = LogisticRegressionBinary(
                vocab_size=d,
                learning_rate=args.lr,
                epochs=args.epochs,
                l2=args.l2,
            )
            model.fit(
                X_train=X_train,
                y_train=train_y,
                X_dev=X_dev,
                y_dev=dev_y,
                scorer=macro_f1,
            )

        dev_pred = model.predict(X_dev)
        test_pred = model.predict(X_test)

    _print_metrics("DEV", dev_y, dev_pred)
    _print_metrics("TEST", test_y, test_pred)


if __name__ == "__main__":
    main()
