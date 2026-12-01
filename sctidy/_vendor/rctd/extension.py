"""Bounded spacexr get_Q quadrature and natural-spline rows (GPL-3.0).

Pinned source: prob_model.R, revision 9f5dc33c8060f946c6072a138b70e189636e1435.
No distribution substitution: gamma=.004, N_Y=5000, ht_pdf_norm verbatim.
"""
from functools import lru_cache

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.special import gammaln, logsumexp, ndtr

MAX_COUNT = 1000
# At most 900 distinct high counts per sigma; two complete sigma working sets.
# Each spline holds 4 * 438 + 439 float64 values (17,528 bytes).
SPLINE_CACHE_ROWS = 1800


def log_density(z, sigma):
    x = np.abs(np.asarray(z) / sigma)
    a = 4 / 9 * np.exp(-4.5) / np.sqrt(2 * np.pi)
    norm = 1 / (2 * (a / (3 - 7 / 3) - ndtr(-3)) + 1)
    # Avoid evaluating the tail pole inside the Gaussian core.
    tail = np.maximum(x - 7 / 3, 2 / 3)
    return np.log(norm / sigma) + np.where(
        x < 3, -.5 * x**2 - .5 * np.log(2 * np.pi),
        np.log(a) - 2 * np.log(tail))


def official_row(count, sigma, x, *, step=.004):
    """Log of the exact pinned finite quadrature, in bounded temporary batches."""
    z = np.arange(-round(20 / step), round(20 / step) + 1) * step
    base = count * z + log_density(z, sigma / 100) - gammaln(count + 1)
    out = np.empty(len(x))
    for start in range(0, len(x), 16):
        v = x[start:start + 16]
        terms = -np.exp(z)[:, None] * v + base[:, None]
        out[start:start + 16] = logsumexp(terms, axis=0) + count * np.log(v) + np.log(step)
    if not np.isfinite(out).all():
        raise RuntimeError('RCTD official quadrature produced nonfinite log probabilities')
    return out


@lru_cache(maxsize=SPLINE_CACHE_ROWS)
def extended_spline(count, sigma):
    """Generate only an observed row, evicting least-recently-used rows.

    No dependence on the number of observations: repeated counts share a row.
    1800 rows retain two entire sigma working sets, including all 900 distinct
    counts 101..1000. Sigma search may recompute older rows after eviction;
    storage is bounded, but cold runtime is deliberately not promised constant.
    """
    from . import tables
    x = tables()[1]
    return CubicSpline(x, official_row(count, sigma, x), bc_type='natural')
