"""Binary, slice and fairness-gap metrics on small hand-checked examples."""
import numpy as np
import pytest

from src.eval.metrics import compute_binary_metrics
from src.eval.slices import compute_slice_metrics, demographic_parity_gaps, group_indices


def test_confusion_and_error_rates():
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    p = np.array([0.1, 0.2, 0.6, 0.7, 0.3, 0.8, 0.9, 0.95])
    m = compute_binary_metrics(y, p, threshold=0.5)
    assert m.confusion == {"tn": 2, "fp": 2, "fn": 1, "tp": 3}
    assert m.fpr == pytest.approx(2 / 4)
    assert m.fnr == pytest.approx(1 / 4)
    assert 0.0 <= m.f1_macro <= 1.0


def test_threshold_changes_predictions():
    y = np.array([0, 0, 1, 1])
    p = np.array([0.4, 0.6, 0.7, 0.9])
    assert compute_binary_metrics(y, p, threshold=0.5).fpr == pytest.approx(0.5)
    assert compute_binary_metrics(y, p, threshold=0.65).fpr == pytest.approx(0.0)


def test_perfect_classifier():
    y = np.array([0, 0, 1, 1])
    p = np.array([0.0, 0.1, 0.9, 1.0])
    m = compute_binary_metrics(y, p)
    assert m.f1_macro == pytest.approx(1.0)
    assert m.auc == pytest.approx(1.0)
    assert m.fpr == 0.0 and m.fnr == 0.0


def test_auc_is_undefined_for_a_single_class():
    m = compute_binary_metrics(np.array([0, 0, 0]), np.array([0.1, 0.2, 0.3]))
    assert m.auc is None or np.isnan(m.auc)


def test_group_indices_marks_missing_values():
    assert group_indices(["a", "", "b", "a", None]) == {"a": [0, 3], "(missing)": [1, 4], "b": [2]}


def test_fpr_gap_between_groups():
    y = np.zeros(20, dtype=int)
    clean = compute_slice_metrics(y, np.full(20, 0.1))
    flagged = compute_slice_metrics(y, np.r_[np.full(5, 0.9), np.full(15, 0.1)])
    gaps = demographic_parity_gaps({"group_a": clean, "group_b": flagged}, min_n=20)
    assert gaps["fpr_gap"] == pytest.approx(0.25)
    assert gaps["worst_fpr_group"] == "group_b"
    assert gaps["n_groups"] == 2


def test_fpr_gap_ignores_small_groups():
    y = np.zeros(5, dtype=int)
    small = compute_slice_metrics(y, np.full(5, 0.9))
    large = compute_slice_metrics(np.zeros(30, dtype=int), np.full(30, 0.1))
    assert demographic_parity_gaps({"small": small, "large": large}, min_n=20) is None
