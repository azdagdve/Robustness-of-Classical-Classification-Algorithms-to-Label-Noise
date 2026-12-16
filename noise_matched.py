"""Matched class-dependent noise for the full benchmark.

noise.py (used by the pilot) is left unchanged. This module adds the
"matched" class-dependent rule, where the flipped fraction equals the nominal
rate x for binary data too (see DESIGN.md, section Noise).

Binary (K = 2):
    majority = class with more training labels (tie: smaller label index)
    r_maj = x / (pi_maj + 0.5 * pi_min),  r_min = 0.5 * r_maj
    exactly round(r_maj * n_maj) majority labels -> minority class
    exactly round(r_min * n_min) minority labels -> majority class
    For x <= 0.4 this keeps r_maj + r_min < 1 (Natarajan et al. condition).
    Rounding twice, the flipped count is within 1 of x * n, so the
    effective noise is within 1/n of x.
Multi-class (K > 2):
    unchanged pilot rule (noise.add_class_dependent_noise): class c flips to
    (c + 1) mod K with exactly round(x * n_c) labels per class.
"""

from __future__ import annotations

import numpy as np

from noise import _check, add_class_dependent_noise, add_symmetric_noise

MINORITY_FACTOR = 0.5


def matched_binary_rates(y, rate: float):
    """Return (majority, minority, r_maj, r_min) for binary labels 0/1."""
    y = _check(y, rate)
    counts = np.bincount(y, minlength=2)
    if len(counts) != 2:
        raise ValueError("binary labels must be 0/1")
    majority = 0 if counts[0] >= counts[1] else 1   # tie: smaller index
    minority = 1 - majority
    n = counts.sum()
    pi_maj, pi_min = counts[majority] / n, counts[minority] / n
    r_maj = rate / (pi_maj + MINORITY_FACTOR * pi_min)
    r_min = MINORITY_FACTOR * r_maj
    if r_maj > 1:
        raise ValueError(f"rate {rate} needs majority flip rate {r_maj:.3f} > 1")
    return majority, minority, r_maj, r_min


def add_class_dependent_noise_matched(y, rate: float, rng: np.random.Generator,
                                      n_classes: int | None = None) -> np.ndarray:
    y = _check(y, rate)
    k = int(n_classes if n_classes is not None else y.max() + 1)
    if k > 2:
        return add_class_dependent_noise(y, rate, rng, n_classes=k)
    if k < 2:
        raise ValueError("need at least two classes")
    y_noisy = y.copy()
    majority, minority, r_maj, r_min = matched_binary_rates(y, rate)
    for c, r, target in ((majority, r_maj, minority), (minority, r_min, majority)):
        members = np.flatnonzero(y == c)
        n_flip = int(round(r * len(members)))
        if n_flip:
            idx = rng.choice(members, size=n_flip, replace=False)
            y_noisy[idx] = target
    return y_noisy


NOISE_FUNCTIONS = {
    "symmetric": add_symmetric_noise,
    "class_dependent": add_class_dependent_noise_matched,
}


def noisy_train_labels(y, train_idx, noise_type: str, rate: float,
                       rng: np.random.Generator, n_classes: int) -> np.ndarray:
    """Corrupt only the training part; y itself is never modified."""
    y_train = np.asarray(y)[np.asarray(train_idx)]  # copy
    return NOISE_FUNCTIONS[noise_type](y_train, rate, rng, n_classes=n_classes)


def minority_share(y_clean, y_labels) -> float:
    """Share of the class that is smallest in y_clean (tie: smaller index), measured in y_labels."""
    counts = np.bincount(np.asarray(y_clean))
    present = np.flatnonzero(counts > 0)
    minority = present[np.argmin(counts[present])]
    return float(np.mean(np.asarray(y_labels) == minority))
