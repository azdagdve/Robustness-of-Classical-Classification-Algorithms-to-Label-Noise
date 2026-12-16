import numpy as np
import pytest

from noise import add_class_dependent_noise
from noise_matched import (add_class_dependent_noise_matched, matched_binary_rates,
                           minority_share, noisy_train_labels)

RATES = [0.0, 0.1, 0.2, 0.3, 0.4]
MINORITY_SHARES = [0.05, 0.1, 0.3, 0.5]


def binary_y(n, minority_share_, seed=0):
    y = np.zeros(n, dtype=int)
    y[: int(round(minority_share_ * n))] = 1
    return np.random.default_rng(seed).permutation(y)


@pytest.mark.parametrize("rate", RATES)
@pytest.mark.parametrize("share", MINORITY_SHARES)
@pytest.mark.parametrize("n", [101, 600, 1000])
def test_binary_effective_noise_matches_rate(rate, share, n):
    y = binary_y(n, share)
    y_noisy = add_class_dependent_noise_matched(y, rate, np.random.default_rng(1))
    eff = np.mean(y != y_noisy)
    assert abs(eff - rate) <= 1 / n + 1e-12


@pytest.mark.parametrize("rate", RATES[1:])
@pytest.mark.parametrize("share", MINORITY_SHARES)
def test_binary_exact_per_class_counts_and_ratio(rate, share):
    y = binary_y(1000, share)
    maj, mino, r_maj, r_min = matched_binary_rates(y, rate)
    assert maj == 0 and mino == 1
    assert r_min == pytest.approx(0.5 * r_maj)
    assert r_maj + r_min < 1                     # Natarajan et al. condition
    y_noisy = add_class_dependent_noise_matched(y, rate, np.random.default_rng(2))
    flipped_maj = ((y == maj) & (y_noisy != y)).sum()
    flipped_min = ((y == mino) & (y_noisy != y)).sum()
    assert flipped_maj == round(r_maj * (y == maj).sum())
    assert flipped_min == round(r_min * (y == mino).sum())
    # flips always go to the other class
    assert np.all(y_noisy[(y == maj) & (y_noisy != y)] == mino)


def test_tie_uses_smaller_index_as_majority():
    y = np.array([0, 1] * 50)
    maj, mino, _, _ = matched_binary_rates(y, 0.2)
    assert (maj, mino) == (0, 1)


def test_balanced_binary_rates_at_40_percent():
    y = np.array([0, 1] * 500)
    _, _, r_maj, r_min = matched_binary_rates(y, 0.4)
    assert r_maj == pytest.approx(0.4 / 0.75)
    assert r_min == pytest.approx(0.2 / 0.75)


@pytest.mark.parametrize("rate", RATES)
def test_multiclass_identical_to_pilot_rule(rate):
    y = np.random.default_rng(3).integers(0, 5, size=777)
    a = add_class_dependent_noise_matched(y, rate, np.random.default_rng(4))
    b = add_class_dependent_noise(y, rate, np.random.default_rng(4))
    assert np.array_equal(a, b)


def test_input_not_modified_and_reproducible():
    y = binary_y(500, 0.3)
    before = y.copy()
    a = add_class_dependent_noise_matched(y, 0.4, np.random.default_rng(5))
    b = add_class_dependent_noise_matched(y, 0.4, np.random.default_rng(5))
    assert np.array_equal(y, before) and np.array_equal(a, b)


@pytest.mark.parametrize("noise_type", ["symmetric", "class_dependent"])
def test_only_training_labels_corrupted(noise_type):
    y = binary_y(1000, 0.3)
    before = y.copy()
    idx = np.random.default_rng(6).permutation(1000)
    tr, te = idx[:800], idx[800:]
    y_tr = noisy_train_labels(y, tr, noise_type, 0.4, np.random.default_rng(7), 2)
    assert np.array_equal(y, before)
    assert np.array_equal(y[te], before[te])
    assert abs(np.mean(y_tr != y[tr]) - 0.4) <= 1 / 800


def test_minority_share():
    y = binary_y(1000, 0.3)
    assert minority_share(y, y) == pytest.approx(0.3)
    y_noisy = add_class_dependent_noise_matched(y, 0.4, np.random.default_rng(8))
    # majority flips at twice the minority rate, so the minority share grows
    assert minority_share(y, y_noisy) > 0.3


def test_rejects_impossible_rate():
    y = binary_y(1000, 0.5)
    with pytest.raises(ValueError):
        matched_binary_rates(y, 0.9)
