"""mgcv dimension semantics, with unimplemented numerical scope explicit."""
import numpy as np
import pytest
from sctidy._r.gam_cs import CardinalCS, fit_cs

@pytest.mark.parametrize('k', [0, 1, 2, np.int64(2)])
def test_small_integer_k_warns_and_matches_three(k):
    x = np.linspace(0, 1, 80)
    y = np.sin(6*x) + .02*np.cos(23*x)
    with pytest.warns(UserWarning, match='increased to 3'):
        cs, m = fit_cs(x, y, k=k)
    _, ref = fit_cs(x, y, k=3)
    assert len(cs.knots) == 3
    np.testing.assert_array_equal(m.coef, ref.coef)
    with pytest.warns(UserWarning, match='increased to 3'):
        assert len(CardinalCS(x, k).knots) == 3

@pytest.mark.parametrize('k', [True, np.bool_(False), 2.0, 3.5, None, '10'])
def test_dimension_type_is_not_silently_coerced(k):
    with pytest.raises(ValueError, match='integer'):
        fit_cs(np.arange(80.), np.sin(np.arange(80.)), k=k)

def test_default_is_ten():
    x=np.linspace(0,1,80); y=np.sin(6*x)+.02*np.cos(23*x)
    assert len(fit_cs(x,y)[0].knots)==10

def test_unique_and_residual_constraints_precede_kernel_scope():
    with pytest.raises(ValueError, match='unique'):
        fit_cs(np.arange(100.), np.sin(np.arange(100.)), k=101)
    with pytest.raises(ValueError, match='residual degrees'):
        fit_cs(np.arange(100.), np.sin(np.arange(100.)), k=100)
    with pytest.raises(ValueError, match='3 through 99'):
        fit_cs(np.arange(160.), np.sin(np.arange(160.)), k=100)

@pytest.mark.parametrize('k', [-100, -5, -1, np.int64(-2)])
def test_negative_integer_is_r_default_sentinel(k):
    x=np.linspace(0,1,80); y=np.sin(6*x)+.02*np.cos(23*x)
    cs,m=fit_cs(x,y,k=k)
    _,ref=fit_cs(x,y,k=10)
    assert len(cs.knots)==10
    np.testing.assert_array_equal(m.coef,ref.coef)
