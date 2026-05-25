# naive_bayes.py
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence, Tuple, Union

from vectorize import Vector

try:
    import numpy as np
except ImportError:  # numpy is optional
    np = None  # type: ignore


def _iter_nonzero_counts(x: Vector) -> Iterable[Tuple[int, int]]:
    """Yield (token_id, count) pairs for non-zero entries.

    Must support:
      - sparse dict {id: count}
      - dense numpy array (optional)

    IMPORTANT: Only yield entries with count > 0.
    """
    if isinstance(x, dict):
        for idx, count in x.items():
            if count > 0:
                yield int(idx), int(count)
        return

    if np is not None and isinstance(x, np.ndarray):
        for idx in x.nonzero()[0]:
            count = int(x[idx])
            if count > 0:
                yield int(idx), count
        return

    for idx, count in enumerate(x):  # type: ignore[arg-type]
        if count > 0:
            yield int(idx), int(count)


LogTheta = Union["np.ndarray", List[List[float]]]


@dataclass
class NaiveBayesMultinomial:
    """Multinomial Naive Bayes on bag-of-token counts.

    Parameters
    ----------
    vocab_size: int
        d = |V|, including the <unk> token.
    alpha: float
        additive smoothing, must be > 0.

    Learned attributes after fit()
    -----------------------------
    log_prior: list[float] of length 2
        log P(Y=y)
    log_theta: 2 x vocab_size table
        log P(token=k | Y=y)
    """

    vocab_size: int
    alpha: float = 1.0

    log_prior: Optional[List[float]] = None
    log_theta: Optional[LogTheta] = None

    def fit(self, X_train: Sequence[Vector], y_train: Sequence[int]) -> None:
        """Estimate parameters from training data only."""
        if self.alpha <= 0:
            raise ValueError("alpha must be > 0")
        if self.vocab_size <= 0:
            raise ValueError("vocab_size must be > 0")
        if len(X_train) != len(y_train):
            raise ValueError("X_train and y_train must have the same length")
        if len(y_train) == 0:
            raise ValueError("training set must not be empty")

        class_counts = [0, 0]
        token_counts = [[0 for _ in range(self.vocab_size)] for _ in range(2)]
        token_totals = [0, 0]

        for x, y in zip(X_train, y_train):
            if y not in (0, 1):
                raise ValueError("labels must be 0 or 1")

            class_counts[y] += 1
            for idx, count in _iter_nonzero_counts(x):
                if not 0 <= idx < self.vocab_size:
                    raise ValueError(f"token id {idx} is outside vocab_size={self.vocab_size}")
                token_counts[y][idx] += count
                token_totals[y] += count

        n_examples = len(y_train)
        self.log_prior = [
            math.log(class_counts[y] / n_examples) if class_counts[y] > 0 else float("-inf")
            for y in (0, 1)
        ]

        self.log_theta = []
        for y in (0, 1):
            denom = token_totals[y] + self.alpha * self.vocab_size
            self.log_theta.append(
                [
                    math.log((token_counts[y][idx] + self.alpha) / denom)
                    for idx in range(self.vocab_size)
                ]
            )

    def score_one(self, x: Vector, y: int) -> float:
        """Compute score(y) = log P(Y=y) + sum_k c_k * log theta_{y,k}."""
        if y not in (0, 1):
            raise ValueError("y must be 0 or 1")
        if self.log_prior is None or self.log_theta is None:
            raise ValueError("model must be fitted before scoring")

        score = self.log_prior[y]
        for idx, count in _iter_nonzero_counts(x):
            if not 0 <= idx < self.vocab_size:
                raise ValueError(f"token id {idx} is outside vocab_size={self.vocab_size}")
            score += count * self.log_theta[y][idx]
        return score

    def predict_one(self, x: Vector) -> int:
        """Return predicted label in {0,1}. Tie-break deterministically."""
        score_0 = self.score_one(x, 0)
        score_1 = self.score_one(x, 1)
        return 1 if score_1 >= score_0 else 0

    def predict(self, X: Sequence[Vector]) -> List[int]:
        return [self.predict_one(x) for x in X]


def tune_alpha(
    X_train: Sequence[Vector],
    y_train: Sequence[int],
    X_dev: Sequence[Vector],
    y_dev: Sequence[int],
    vocab_size: int,
    alphas: Sequence[float],
    scorer,
) -> Tuple[float, NaiveBayesMultinomial]:
    """Select alpha by maximizing scorer(y_dev, y_pred) on dev.

    Tie-break: smallest alpha.

    Parameters
    ----------
    scorer: function
        scorer(y_true, y_pred) -> float, e.g. macro_f1.

    Returns
    -------
    best_alpha, best_model
        best_model is already fitted on TRAIN.
    """
    if not alphas:
        raise ValueError("alphas must contain at least one value")

    best_alpha: Optional[float] = None
    best_score: Optional[float] = None
    best_model: Optional[NaiveBayesMultinomial] = None

    for alpha in sorted(alphas):
        model = NaiveBayesMultinomial(vocab_size=vocab_size, alpha=alpha)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_dev)
        score = scorer(y_dev, y_pred)

        if best_score is None or score > best_score:
            best_alpha = alpha
            best_score = score
            best_model = model

    if best_alpha is None or best_model is None:
        raise ValueError("could not tune alpha")

    return best_alpha, best_model
