"""Calibration error, binary projection, paraphrase robustness and bootstrap intervals."""
import numpy as np
import pytest

from src.eval.bootstrap_ci import bootstrap_ci
from src.eval.calibration import calibration_bins
from src.eval.projection import project_to_binary
from src.eval.robustness import robustness_summary


def test_ece_is_zero_when_confidence_matches_frequency():
    # 10 items at 0.2 with 2 positives, 10 items at 0.8 with 8 positives
    p = np.r_[np.full(10, 0.2), np.full(10, 0.8)]
    y = np.r_[[1, 1] + [0] * 8, [1] * 8 + [0, 0]]
    out = calibration_bins(y, p, n_bins=10)
    assert out["ece"] == pytest.approx(0.0)
    assert out["mce"] == pytest.approx(0.0)


def test_ece_of_an_overconfident_model():
    # Always says 0.9, but only half are positive: gap of 0.4 everywhere
    p = np.full(10, 0.9)
    y = np.array([1, 0] * 5)
    out = calibration_bins(y, p, n_bins=10)
    assert out["ece"] == pytest.approx(0.4)
    assert out["mce"] == pytest.approx(0.4)
    assert sum(b["count"] for b in out["bins"]) == 10


def test_probability_of_one_lands_in_the_last_bin():
    out = calibration_bins(np.array([1]), np.array([1.0]), n_bins=10)
    assert out["bins"][-1]["count"] == 1


def test_projection_methods():
    scores = np.array([[0.7, 0.1, 0.2], [0.1, 0.6, 0.9]])
    np.testing.assert_allclose(project_to_binary(scores, "any"), [0.7, 0.9])
    np.testing.assert_allclose(project_to_binary(scores, "indices", [1]), [0.1, 0.6])
    np.testing.assert_allclose(project_to_binary(np.array([[0.3, 0.7]]), "binary"), [0.7])


@pytest.mark.parametrize(
    "scores, method, indices",
    [
        (np.array([[0.2, 0.3, 0.5]]), "binary", None),
        (np.array([[0.2, 0.8]]), "indices", None),
        (np.array([[0.2, 0.8]]), "indices", [5]),
        (np.array([0.2, 0.8]), "any", None),
        (np.array([[0.2, 0.8]]), "unknown", None),
    ],
)
def test_projection_rejects_invalid_input(scores, method, indices):
    with pytest.raises(ValueError):
        project_to_binary(scores, method, indices)


def test_flip_rate_counts_label_changes_only():
    original = np.array([0.9, 0.9, 0.2, 0.2])
    variant = np.array([0.6, 0.3, 0.4, 0.7])
    summary = robustness_summary(original, variant, threshold=0.5)
    assert summary.flip_rate == pytest.approx(0.5)
    assert summary.mean_abs_delta == pytest.approx((0.3 + 0.6 + 0.2 + 0.5) / 4)
    assert summary.n == 4


def test_flip_rate_requires_matching_shapes():
    with pytest.raises(ValueError):
        robustness_summary(np.zeros(3), np.zeros(4), threshold=0.5)


def test_bootstrap_interval_is_reproducible_and_contains_the_estimate():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200)
    p = np.clip(y * 0.6 + rng.random(200) * 0.4, 0, 1)
    accuracy = lambda yt, pp: float(((pp >= 0.5) == yt).mean())  # noqa: E731
    first = bootstrap_ci(y, p, accuracy, n_boot=500, seed=7)
    second = bootstrap_ci(y, p, accuracy, n_boot=500, seed=7)
    assert first == second
    assert first.low <= first.point <= first.high
