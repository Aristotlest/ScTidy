"""Vendored threshold_minimum equals scikit-image 0.26.0 (oracle only when installed)."""
import numpy as np
import pytest

from sctidy._vendor.scrublet._threshold import threshold_minimum


def _cases():
    rng = np.random.default_rng(0)
    for i in range(60):
        x = np.concatenate([rng.normal(0.1, 0.05, rng.integers(50, 2000)),
                            rng.normal(rng.uniform(0.3, 0.8), 0.1, rng.integers(20, 800))])
        yield x.astype(np.float32) if i % 3 == 0 else x
    yield rng.integers(-5, 40, 500)


def test_native_bimodal_and_failure():
    rng = np.random.default_rng(1)
    x = np.concatenate([rng.normal(0, 1, 2000), rng.normal(8, 1, 2000)])
    assert 2 < threshold_minimum(x) < 6
    with pytest.raises(RuntimeError, match='two maxima'):
        threshold_minimum(np.ones(10))


def test_equals_scikit_image():
    filters = pytest.importorskip('skimage.filters')
    for x in _cases():
        try:
            expected = filters.threshold_minimum(x)
        except RuntimeError as exc:
            with pytest.raises(RuntimeError, match=str(exc)[:20]):
                threshold_minimum(x)
            continue
        assert threshold_minimum(x) == expected
