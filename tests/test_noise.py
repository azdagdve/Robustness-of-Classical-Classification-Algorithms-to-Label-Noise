import numpy as np
import pytest

from noise import (add_class_dependent_noise, add_symmetric_noise,
                   class_flip_plan, effective_noise_rate, noisy_train_labels)

RATES = [0.0, 0.1, 0.2, 0.3, 0.4]


def multiclass_y(n=1000, k=4, seed=0):
    return np.random.default_rng(seed).integers(0, k, size=n)


def binary_y(n=1000, seed=0):
    # imbalanced 70 / 30
    y = np.zeros(n, dtype=int)
    y[: int(0.3 * n)] = 1
    return np.random.default_rng(seed).permutation(y)


@pytest.mark.parametrize("rate", RATES)
@pytest.mark.parametrize("make_y", [multiclass_y, binary_y])
def test_symmetric_exact_count_and_never_true_label(rate, make_y):
    y = make_y()
    y_noisy = add_symmetric_noise(y, rate, np.random.default_rng(1))
    changed = y != y_noisy
    assert changed.sum() == round(rate * len(y))  # exact count, every flip is a real change


@pytest.mark.parametrize("rate", RATES)
def test_symmetric_targets_spread_over_other_classes(rate):
    if rate == 0:
        return
    y = multiclass_y(n=20000)
    y_noisy = add_symmetric_noise(y, rate, np.random.default_rng(2))
    changed = y != y_noisy
    offsets = (y_noisy[changed] - y[changed]) % 4
    assert set(np.unique(offsets)) == {1, 2, 3}


@pytest.mark.parametrize("rate", RATES)
def test_class_dependent_multiclass_exact_per_class(rate):
    y = multiclass_y()
    y_noisy = add_class_dependent_noise(y, rate, np.random.default_rng(3))
    for c in range(4):
        members = y == c
        flipped = members & (y != y_noisy)
        assert flipped.sum() == round(rate * members.sum())
        # always flips to the fixed neighbour class (c + 1) mod K
        assert np.all(y_noisy[flipped] == (c + 1) % 4)


@pytest.mark.parametrize("rate", RATES)
def test_class_dependent_binary_rates(rate):
    y = binary_y()
    y_noisy = add_class_dependent_noise(y, rate, np.random.default_rng(4))
    n_major, n_minor = (y == 0).sum(), (y == 1).sum()
    assert ((y == 0) & (y != y_noisy)).sum() == round(rate * n_major)
    assert ((y == 1) & (y != y_noisy)).sum() == round(0.5 * rate * n_minor)
    plan = class_flip_plan(y, rate)
    assert plan[0][0] + plan[1][0] < 1  # rho_+ + rho_- < 1 [7]


@pytest.mark.parametrize("fn", [add_symmetric_noise, add_class_dependent_noise])
def test_input_not_modified(fn):
    y = multiclass_y()
    before = y.copy()
    fn(y, 0.4, np.random.default_rng(5))
    assert np.array_equal(y, before)


@pytest.mark.parametrize("fn", [add_symmetric_noise, add_class_dependent_noise])
def test_reproducible_with_same_seed(fn):
    y = multiclass_y()
    a = fn(y, 0.3, np.random.default_rng(6))
    b = fn(y, 0.3, np.random.default_rng(6))
    assert np.array_equal(a, b)


@pytest.mark.parametrize("noise_type", ["symmetric", "class_dependent"])
def test_only_training_part_is_corrupted(noise_type):
    y = multiclass_y()
    y_before = y.copy()
    idx = np.random.default_rng(7).permutation(len(y))
    train_idx, test_idx = idx[:800], idx[800:]
    y_train_noisy = noisy_train_labels(y, train_idx, noise_type, 0.4,
                                       np.random.default_rng(8), n_classes=4)
    assert np.array_equal(y, y_before)              # full label vector untouched
    assert np.array_equal(y[test_idx], y_before[test_idx])  # test labels clean
    assert effective_noise_rate(y[train_idx], y_train_noisy) == pytest.approx(0.4, abs=0.01)


def test_rejects_non_integer_labels():
    with pytest.raises(TypeError):
        add_symmetric_noise(np.array(["a", "b"]), 0.1, np.random.default_rng(0))
