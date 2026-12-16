"""Performance and robustness metrics.

All accuracies are fractions in [0, 1].
ELA and RLA follow Saez et al. 2016 [8]; lower is better for both.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import balanced_accuracy_score, f1_score


def balanced_accuracy(y_true, y_pred) -> float:
    return float(balanced_accuracy_score(y_true, y_pred))


def macro_f1(y_true, y_pred) -> float:
    # zero_division set explicitly: a class never predicted scores F1 = 0
    return float(f1_score(y_true, y_pred, average="macro", zero_division=0))


def rla(a_x: float, a_0: float) -> float:
    """Relative Loss of Accuracy: (A_0 - A_x) / A_0."""
    if a_0 <= 0:
        raise ValueError("clean accuracy A_0 must be > 0")
    return (a_0 - a_x) / a_0


def ela(a_x: float, a_0: float) -> float:
    """Equalized Loss of Accuracy: (1 - A_x) / A_0  (= RLA_x + ELA_0)."""
    if a_0 <= 0:
        raise ValueError("clean accuracy A_0 must be > 0")
    return (1.0 - a_x) / a_0


def degradation_auc(noise_levels, scores, normalize: bool = True) -> float:
    """Area under the score-vs-noise curve (trapezoid rule).

    With normalize=True the area is divided by the width of the noise range,
    so the result is the average score over the range and stays in [0, 1].
    """
    x = np.asarray(noise_levels, dtype=float)
    s = np.asarray(scores, dtype=float)
    if x.shape != s.shape or x.size < 2:
        raise ValueError("need matching arrays with at least two points")
    order = np.argsort(x)
    x, s = x[order], s[order]
    area = float(np.trapezoid(s, x))
    return area / (x[-1] - x[0]) if normalize else area
