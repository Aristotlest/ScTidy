"""R 4.6 ``stats::wilcox.test`` two-sample port (sctidy._r_stats.r_wilcox_test_p).

Reference values are R 4.6.2 ``wilcox.test(x, y)$p.value`` and
``wilcox.test(x, y, exact = FALSE)$p.value`` (printed with %.17g). R >= 4.5 uses
the conditional exact distribution under ties when both samples have < 50
observations; scipy's exact method does not, so these cases pin that rule.
"""
import numpy as np
import pytest

from sctidy._r_stats import r_wilcox_test_p

CASES = [
    # x, y, default (exact rule), exact = FALSE
    ([0, 0, 1, 2, 2, 3], [0, 1, 1, 3, 4, 4, 5], 0.24941724941724941, 0.24583426698023336),
    ([1.2, 3.4, 0.5, 2.2], [4.1, 5.5, 3.9, 6.0, 2.8], 0.031746031746031744, 0.037336415920662905),
    ([0] * 30 + list(range(1, 26)), [0] * 10 + list(range(3, 43)), 2.7716464101648769e-06, 2.7716464101648769e-06),
    ([0.5, 1, 1.5, 1.5], [1, 2.5, 3, 3.5, 3.5], 0.079365079365079361, 0.082477887473209568),
]


@pytest.mark.parametrize('x, y, default, asymptotic', CASES)
def test_matches_r_4_6(x, y, default, asymptotic):
    assert r_wilcox_test_p(x, y) == pytest.approx(default, rel=1e-12)
    assert r_wilcox_test_p(x, y, exact=False) == pytest.approx(asymptotic, rel=1e-12)


def test_tied_small_samples_use_exact_distribution():
    x, y = CASES[0][:2]
    assert r_wilcox_test_p(x, y) != pytest.approx(r_wilcox_test_p(x, y, exact=False), rel=1e-6)


def test_symmetric_in_group_order_and_constant_input():
    rng = np.random.default_rng(0)
    x, y = np.round(rng.normal(0, 1, 12), 1), np.round(rng.normal(1, 1, 15), 1)
    assert r_wilcox_test_p(x, y) == pytest.approx(r_wilcox_test_p(y, x), rel=1e-12)
    # R 4.6: constant input gives 1 on the exact branch and NaN on the asymptotic branch.
    assert r_wilcox_test_p([1.0, 1.0], [1.0, 1.0, 1.0]) == 1.0
    assert np.isnan(r_wilcox_test_p([1.0, 1.0], [1.0, 1.0, 1.0], exact=False))
    assert np.isnan(r_wilcox_test_p([0.0] * 60, [0.0] * 55))
