"""R RNG port (``sctidy._r.random``) shared by the spatial plotting module.

Constants come from R ``set.seed`` + ``sample``/``sample.int`` with the RNGkind
defaults (Mersenne-Twister, Inversion, Rejection); they were verified identical
in R 4.4.3 (env1119, ``Rscript --vanilla``) on 2026-11-26.  Moved from the
Seurat 6 batch 2 tests (version unification U1, 2026-11-26) because
``_r_random`` stays in the package.
"""
import numpy as np
import pytest

from sctidy.spatial import spatial_plots as ssp
from sctidy._r.random import (
    _RUnif,
    _r_sample,
    _revsort,
    _sample_int,
    _sample_int_fast,
    _sample_int_replace,
    _sample_prob,
    _sample_prob_replace,
)


def test_r_sample_constants():
    # set.seed(42); sample(10)
    assert list(_r_sample(10, 10, 42) + 1) == [1, 5, 10, 8, 2, 4, 6, 9, 7, 3]
    # set.seed(123); sample(5:9, 3, prob = c(0.1, 0.4, 0, 0.3, 0.2))
    got = _sample_prob(_RUnif(123), np.array([0.1, 0.4, 0, 0.3, 0.2]), 3)
    assert list(np.arange(5, 10)[got]) == [6, 9, 8]
    # set.seed(7); sample(4, 6, replace = TRUE, prob = 1:4)
    assert list(_sample_prob_replace(_RUnif(7), np.array([1., 2, 3, 4]), 6) + 1) == [1, 4, 4, 4, 4, 2]
    # set.seed(1); sample(20, 1, prob = rep(1, 20))
    assert list(_sample_prob(_RUnif(1), np.ones(20), 1) + 1) == [7]
    # set.seed(s); sample(500, 1, prob = (1:500) / 500) for s = 1, 7, 123 (R 4.6, r46): more than
    # 200 large weights, where the with-replacement sampler would need Walker's alias method.
    assert [int(_sample_prob(_RUnif(s), np.arange(1, 501) / 500, 1)[0]) + 1 for s in (1, 7, 123)] == [429, 53, 422]
    # set.seed(9); sample.int(1000, 5, replace = TRUE)
    assert list(_sample_int_replace(_RUnif(9), 1000, 5) + 1) == [187, 565, 262, 827, 408]


def test_r_rng_shared_with_spatial_module():
    assert ssp._r_sample is _r_sample and ssp._RUnif is _RUnif


def test_revsort_and_sampler_errors():
    vals, perm = _revsort(np.array([0.2, 0.5, 0.1, 0.5]), np.arange(4))
    assert list(vals) == sorted([0.2, 0.5, 0.1, 0.5], reverse=True)
    assert sorted(perm) == [0, 1, 2, 3]
    with pytest.raises(ValueError, match='too few positive'):
        _sample_prob(_RUnif(1), np.array([1.0, 0.0, 0.0]), 2)
    with pytest.raises(ValueError, match='negative'):
        _sample_prob(_RUnif(1), np.array([1.0, -1.0]), 1)
    with pytest.raises(NotImplementedError, match='Walker'):
        _sample_prob_replace(_RUnif(1), np.ones(300), 5)


def test_sample_int_fast_equals_sample_int():
    # The numba kernel (RCTD chooseSigma draws) must give the same indices and leave the
    # stream at the same position as the pure-Python do_sample port.
    for seed, n, k in [(1, 1, 1), (2, 7, 7), (3, 65535, 10), (4, 65536, 65536), (5, 70000, 40000),
                       (6, 2**20 + 3, 1000), (7, 300, 0), (8, 20000001, 4)]:
        a, b = _RUnif(seed), _RUnif(seed)
        np.testing.assert_array_equal(_sample_int_fast(a, n, k), _sample_int(b, n, k))
        np.testing.assert_array_equal(a.peek(5), b.peek(5))
    # set.seed(42); sample(10) through the fast path
    assert list(_sample_int_fast(_RUnif(42), 10, 10) + 1) == [1, 5, 10, 8, 2, 4, 6, 9, 7, 3]
    with pytest.raises(ValueError):
        _sample_int_fast(_RUnif(1), 3, 4)
