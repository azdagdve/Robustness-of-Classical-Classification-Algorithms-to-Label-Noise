import numpy as np
import pytest

from metrics import balanced_accuracy, degradation_auc, ela, macro_f1, rla


def test_balanced_accuracy_and_macro_f1():
    y_true = [0, 0, 0, 1]
    y_pred = [0, 0, 0, 0]
    assert balanced_accuracy(y_true, y_pred) == pytest.approx(0.5)
    # class 1 never predicted -> its F1 is 0 (zero_division=0), no warning
    assert macro_f1(y_true, y_pred) == pytest.approx((6 / 7 + 0) / 2)


def test_rla_and_ela_definitions():
    assert rla(0.8, 0.8) == 0
    assert rla(0.6, 0.8) == pytest.approx(0.25)
    assert ela(0.6, 0.8) == pytest.approx(0.5)
    # ELA_x = RLA_x + ELA_0  [8]
    assert ela(0.6, 0.8) == pytest.approx(rla(0.6, 0.8) + ela(0.8, 0.8))


def test_ela_penalises_weak_classifier_that_rla_calls_robust():
    # weak: 0.55 -> 0.54 ; strong: 0.95 -> 0.90
    assert rla(0.54, 0.55) < rla(0.90, 0.95)
    assert ela(0.54, 0.55) > ela(0.90, 0.95)


def test_degradation_auc():
    levels = [0, 0.1, 0.2, 0.3, 0.4]
    assert degradation_auc(levels, [0.8] * 5) == pytest.approx(0.8)
    assert degradation_auc(levels, [0.8, 0.7, 0.6, 0.5, 0.4]) == pytest.approx(0.6)
    assert degradation_auc(levels, [0.8] * 5, normalize=False) == pytest.approx(0.32)
    # unsorted input gives the same answer
    assert degradation_auc(levels[::-1], [0.4, 0.5, 0.6, 0.7, 0.8]) == pytest.approx(0.6)


def test_bad_inputs():
    with pytest.raises(ValueError):
        ela(0.5, 0.0)
    with pytest.raises(ValueError):
        degradation_auc([0], [1])
