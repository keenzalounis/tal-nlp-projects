from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple


THIS_DIR = Path(__file__).resolve().parent
CODE_TP1_DIR = THIS_DIR / "code_tp1"
if CODE_TP1_DIR.is_dir() and str(CODE_TP1_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_TP1_DIR))


from vectorize import Vector

try:
    import numpy as np
except ImportError:
    np = None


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

    for idx, count in enumerate(x):
        if count > 0:
            yield int(idx), int(count)


def sigmoid(z: float) -> float:
    """Numerically stable sigmoid."""
    if z >= 0.0:
        exp_neg_z = math.exp(-z)
        return 1.0 / (1.0 + exp_neg_z)
    exp_z = math.exp(z)
    return exp_z / (1.0 + exp_z)


def clip_probability(p: float, eps: float = 1e-12) -> float:
    return min(max(p, eps), 1.0 - eps)


@dataclass
class LogisticRegressionBinary:
    """Binary logistic regression trained with batch gradient descent.

    Parameters
    ----------
    vocab_size: int
        d = |V|, including the <unk> token.
    learning_rate: float
        Gradient-descent step size.
    epochs: int
        Number of full passes over the training set.
    l2: float
        L2 regularization strength (weights only, not the bias).

    Learned attributes after fit()
    -----------------------------
    w: list[float] of length vocab_size
        Weight vector.
    b: float
        Bias term.
    best_epoch: Optional[int]
        Epoch selected on dev, if dev monitoring is used.
    """

    vocab_size: int
    learning_rate: float = 0.1
    epochs: int = 200
    l2: float = 0.0

    w: Optional[List[float]] = None
    b: float = 0.0
    best_epoch: Optional[int] = None

    def score_one(self, x: Vector) -> float:
        """Compute z = w^T x + b for one sentence vector."""
        if self.w is None:
            raise ValueError("model must be fitted before scoring")

        score = self.b
        for idx, count in _iter_nonzero_counts(x):
            if not 0 <= idx < self.vocab_size:
                raise ValueError(f"token id {idx} is outside vocab_size={self.vocab_size}")
            score += self.w[idx] * count
        return score

    def predict_proba_one(self, x: Vector) -> float:
        """Return P(Y=1 | x) = sigmoid(score_one(x))."""
        return sigmoid(self.score_one(x))

    def predict_one(self, x: Vector) -> int:
        """Return predicted label in {0,1}.

        Recommended deterministic tie-break:
          predict 1 if p >= 0.5
        """
        return 1 if self.predict_proba_one(x) >= 0.5 else 0

    def predict(self, X: Sequence[Vector]) -> List[int]:
        return [self.predict_one(x) for x in X]

    def loss(self, X: Sequence[Vector], y: Sequence[int]) -> float:
        """Average binary cross-entropy with L2 regularization.

        Required objective:
          J_lambda(w,b)
            = -(1/N) sum_i [ y_i log p_i + (1-y_i) log (1-p_i) ]
              + (l2 / 2) * ||w||^2

        Important:
          - clip probabilities before taking logs
          - regularize w only, not b
        """
        if self.w is None:
            raise ValueError("model must be fitted before computing loss")
        if len(X) != len(y):
            raise ValueError("X and y must have the same length")
        if len(y) == 0:
            raise ValueError("dataset must not be empty")

        total = 0.0
        for x, yi in zip(X, y):
            if yi not in (0, 1):
                raise ValueError("labels must be 0 or 1")
            p = clip_probability(self.predict_proba_one(x))
            total += -(yi * math.log(p) + (1 - yi) * math.log(1.0 - p))

        reg = 0.5 * self.l2 * sum(wi * wi for wi in self.w)
        return total / len(y) + reg

    def gradients(self, X: Sequence[Vector], y: Sequence[int]) -> Tuple[List[float], float]:
        """Return gradients of the average regularized loss.

        Expected formulas:
          dJ/dw = (1/N) sum_i (p_i - y_i) x_i + l2 * w
          dJ/db = (1/N) sum_i (p_i - y_i)
        """
        if self.w is None:
            raise ValueError("model must be fitted before computing gradients")
        if len(X) != len(y):
            raise ValueError("X and y must have the same length")
        if len(y) == 0:
            raise ValueError("dataset must not be empty")

        grad_w = [0.0 for _ in range(self.vocab_size)]
        grad_b = 0.0
        n = len(y)

        for x, yi in zip(X, y):
            if yi not in (0, 1):
                raise ValueError("labels must be 0 or 1")
            diff = self.predict_proba_one(x) - yi
            grad_b += diff
            for idx, count in _iter_nonzero_counts(x):
                if not 0 <= idx < self.vocab_size:
                    raise ValueError(f"token id {idx} is outside vocab_size={self.vocab_size}")
                grad_w[idx] += diff * count

        inv_n = 1.0 / n
        for idx in range(self.vocab_size):
            grad_w[idx] = grad_w[idx] * inv_n + self.l2 * self.w[idx]
        grad_b *= inv_n

        return grad_w, grad_b

    def fit(
        self,
        X_train: Sequence[Vector],
        y_train: Sequence[int],
        X_dev: Optional[Sequence[Vector]] = None,
        y_dev: Optional[Sequence[int]] = None,
        scorer=None,
    ) -> None:
        """Train with batch gradient descent.

        Required behavior:
          1) initialize w = 0, b = 0
          2) for each epoch:
               - compute gradients on TRAIN
               - update w and b
               - if dev is provided, evaluate on DEV
          3) if dev monitoring is used, keep the best checkpoint

        Best-checkpoint tie-break (as in the TP sheet):
          - higher dev score is better
          - if tied, smaller dev loss is better
          - if still tied, earlier epoch is better
        """
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be > 0")
        if self.epochs < 0:
            raise ValueError("epochs must be >= 0")
        if self.l2 < 0:
            raise ValueError("l2 must be >= 0")
        if self.vocab_size <= 0:
            raise ValueError("vocab_size must be > 0")
        if len(X_train) != len(y_train):
            raise ValueError("X_train and y_train must have the same length")
        if len(y_train) == 0:
            raise ValueError("training set must not be empty")
        if (X_dev is None) != (y_dev is None):
            raise ValueError("X_dev and y_dev must be provided together")
        if X_dev is not None and y_dev is not None and len(X_dev) != len(y_dev):
            raise ValueError("X_dev and y_dev must have the same length")

        self.w = [0.0 for _ in range(self.vocab_size)]
        self.b = 0.0
        self.best_epoch = None

        use_dev = X_dev is not None and y_dev is not None and scorer is not None
        best_score: Optional[float] = None
        best_loss: Optional[float] = None
        best_w: Optional[List[float]] = None
        best_b = 0.0

        for epoch in range(1, self.epochs + 1):
            grad_w, grad_b = self.gradients(X_train, y_train)
            for idx in range(self.vocab_size):
                self.w[idx] -= self.learning_rate * grad_w[idx]
            self.b -= self.learning_rate * grad_b

            if use_dev:
                y_pred = self.predict(X_dev)
                dev_score = scorer(y_dev, y_pred)
                dev_loss = self.loss(X_dev, y_dev)

                if (
                    best_score is None
                    or dev_score > best_score
                    or (dev_score == best_score and best_loss is not None and dev_loss < best_loss)
                ):
                    best_score = dev_score
                    best_loss = dev_loss
                    best_w = list(self.w)
                    best_b = self.b
                    self.best_epoch = epoch

        if use_dev and best_w is not None:
            self.w = best_w
            self.b = best_b


def tune_l2(
    X_train: Sequence[Vector],
    y_train: Sequence[int],
    X_dev: Sequence[Vector],
    y_dev: Sequence[int],
    vocab_size: int,
    learning_rate: float,
    epochs: int,
    l2_values: Sequence[float],
    scorer,
) -> Tuple[float, LogisticRegressionBinary]:
    """Select L2 by maximizing scorer(y_dev, y_pred) on dev.

    Tie-break: smallest L2.

    Returns
    -------
    best_l2, best_model
        best_model is already fitted on TRAIN and should contain the
        best dev checkpoint for that L2 value.
    """
    if not l2_values:
        raise ValueError("l2_values must contain at least one value")

    best_l2: Optional[float] = None
    best_score: Optional[float] = None
    best_model: Optional[LogisticRegressionBinary] = None

    for l2 in sorted(l2_values):
        model = LogisticRegressionBinary(
            vocab_size=vocab_size,
            learning_rate=learning_rate,
            epochs=epochs,
            l2=l2,
        )
        model.fit(
            X_train=X_train,
            y_train=y_train,
            X_dev=X_dev,
            y_dev=y_dev,
            scorer=scorer,
        )
        y_pred = model.predict(X_dev)
        score = scorer(y_dev, y_pred)

        if best_score is None or score > best_score:
            best_l2 = l2
            best_score = score
            best_model = model

    if best_l2 is None or best_model is None:
        raise ValueError("could not tune l2")

    return best_l2, best_model
