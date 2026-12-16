"""Label-noise injection for the label-noise benchmark.

Labels are expected as integers 0..K-1 (use LabelEncoder first).
Every function returns a NEW array; the input is never modified.

Symmetric noise (NCAR) [1], [8]
    Exactly round(rate * n) examples, chosen uniformly at random, get a new
    label drawn uniformly from the OTHER classes.

Class-dependent noise (NAR) [1], [2], [7]
    Each class c has its own flip rate rho_c and one fixed target class.
    Exactly round(rho_c * n_c) examples of class c are flipped to the target.
    * Multi-class (K > 2): rho_c = rate for every class, target = (c + 1) mod K
      (a fixed "next class index" transition matrix, pairwise as in [2]).
    * Binary (K = 2): the majority class flips with rate * 1.0 and the minority
      class with rate * BINARY_MINORITY_FACTOR (0.5), each to the other class.
      Rule: rho_+ + rho_- < 1 [7] holds for every rate up to 0.66.
      NOTE: in binary data the overall flipped fraction is therefore below
      `rate`; use effective_noise_rate() to report the actual fraction.
"""

from __future__ import annotations

import numpy as np

BINARY_MINORITY_FACTOR = 0.5


def _check(y: np.ndarray, rate: float) -> np.ndarray:
    y = np.asarray(y)
    if not np.issubdtype(y.dtype, np.integer):
        raise TypeError("labels must be integers 0..K-1 (use LabelEncoder)")
    if not 0.0 <= rate <= 1.0:
        raise ValueError(f"rate must be in [0, 1], got {rate}")
    return y


def add_symmetric_noise(y, rate: float, rng: np.random.Generator,
                        n_classes: int | None = None) -> np.ndarray:
    """Flip exactly round(rate * len(y)) labels to a uniformly chosen other class."""
    y = _check(y, rate)
    k = int(n_classes if n_classes is not None else y.max() + 1)
    if k < 2:
        raise ValueError("need at least two classes")
    y_noisy = y.copy()
    n_flip = int(round(rate * len(y)))
    if n_flip == 0:
        return y_noisy
    idx = rng.choice(len(y), size=n_flip, replace=False)
    # offset in 1..k-1 guarantees the new label differs from the true one
    offset = rng.integers(1, k, size=n_flip)
    y_noisy[idx] = (y[idx] + offset) % k
    return y_noisy


def class_flip_plan(y, rate: float, n_classes: int | None = None):
    """Return {class: (flip_rate, target_class)} for class-dependent noise."""
    y = _check(y, rate)
    k = int(n_classes if n_classes is not None else y.max() + 1)
    if k < 2:
        raise ValueError("need at least two classes")
    if k == 2:
        counts = np.bincount(y, minlength=2)
        majority = int(np.argmax(counts))
        minority = 1 - majority
        return {majority: (rate, minority),
                minority: (rate * BINARY_MINORITY_FACTOR, majority)}
    return {c: (rate, (c + 1) % k) for c in range(k)}


def add_class_dependent_noise(y, rate: float, rng: np.random.Generator,
                              n_classes: int | None = None) -> np.ndarray:
    """Flip exactly round(rho_c * n_c) labels of each class c to its fixed target."""
    y = _check(y, rate)
    y_noisy = y.copy()
    for c, (rho, target) in class_flip_plan(y, rate, n_classes).items():
        members = np.flatnonzero(y == c)
        n_flip = int(round(rho * len(members)))
        if n_flip == 0:
            continue
        idx = rng.choice(members, size=n_flip, replace=False)
        y_noisy[idx] = target
    return y_noisy


NOISE_FUNCTIONS = {
    "symmetric": add_symmetric_noise,
    "class_dependent": add_class_dependent_noise,
}


def noisy_train_labels(y, train_idx, noise_type: str, rate: float,
                       rng: np.random.Generator, n_classes: int):
    """Corrupt ONLY the training part of a split.

    Returns only the noisy training labels. The caller takes the test labels
    from the original y, which this function never modifies.
    """
    y = np.asarray(y)
    y_train = y[np.asarray(train_idx)]  # fancy indexing -> a copy
    return NOISE_FUNCTIONS[noise_type](y_train, rate, rng, n_classes=n_classes)


def effective_noise_rate(y_clean, y_noisy) -> float:
    """Fraction of labels that actually differ."""
    return float(np.mean(np.asarray(y_clean) != np.asarray(y_noisy)))
