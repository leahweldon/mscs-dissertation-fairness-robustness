"""Effect sizes and multiple-comparison correction against known values."""
import numpy as np
import pytest
from scipy import stats

from src.eval.effect_sizes import cohens_d, cramers_v, eta_squared_oneway, interpret_d
from src.eval.multiple_comparison_correction import benjamini_hochberg


def test_cohens_d_matches_the_pooled_formula():
    x = np.array([2.0, 4.0, 6.0, 8.0])
    y = np.array([1.0, 2.0, 3.0, 4.0])
    pooled = np.sqrt((3 * np.var(x, ddof=1) + 3 * np.var(y, ddof=1)) / 6)
    assert cohens_d(x, y) == pytest.approx((x.mean() - y.mean()) / pooled)
    assert cohens_d(y, x) == pytest.approx(-cohens_d(x, y))


def test_cohens_d_edge_cases():
    assert np.isnan(cohens_d(np.array([1.0]), np.array([1.0, 2.0])))
    assert np.isnan(cohens_d(np.array([1.0, 1.0]), np.array([1.0, 1.0])))


@pytest.mark.parametrize("d, label", [(0.1, "negligible"), (-0.3, "small"), (0.6, "medium"), (1.2, "large")])
def test_effect_size_labels(d, label):
    assert interpret_d(d) == label


def test_cramers_v_bounds():
    assert cramers_v(np.array([[10, 0], [0, 10]])) == pytest.approx(1.0)
    assert cramers_v(np.array([[10, 10], [10, 10]])) == pytest.approx(0.0)


def test_eta_squared_matches_anova():
    groups = [np.array([1.0, 2.0, 3.0]), np.array([4.0, 5.0, 6.0]), np.array([7.0, 8.0, 9.0])]
    f, _ = stats.f_oneway(*groups)
    df_between, df_within = 2, 6
    expected = f * df_between / (f * df_between + df_within)
    assert eta_squared_oneway(groups) == pytest.approx(expected)


def test_benjamini_hochberg_matches_hand_calculation():
    p = np.array([0.01, 0.04, 0.03, 0.20])
    reject, adjusted = benjamini_hochberg(p, alpha=0.05)
    # sorted: 0.01, 0.03, 0.04, 0.20 -> 0.04, 0.06, 0.0533, 0.20 -> monotone: 0.04, 0.0533, 0.0533, 0.20
    np.testing.assert_allclose(adjusted, [0.04, 0.16 / 3, 0.16 / 3, 0.20])
    assert reject.tolist() == [True, False, False, False]
