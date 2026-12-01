# Modified 2026-11-08: function-level closure extraction for ScTidy isolated prototype.
# Original algorithm bodies preserved; scope adapters are documented in MANIFEST.json.
# SPDX-License-Identifier: GPL-3.0-or-later
#
# This module is a Python port of code from R limma. Original R copyrights:
#   chooseLowessSpan.R         Copyright (C) 2020-2024 Gordon Smyth
#   weightedLowess.R, src/weighted_lowess.c
#                              Copyright (C) 2014-2020 Aaron Lun
#   loessFit.R                 Copyright (C) 2003-2015 Gordon Smyth
#   qqt.R (qqt)                Copyright (C) 2002      Gordon Smyth
#   qqt.R (qqf)                Copyright (C) 2012      Belinda Phipson
#   ebayes.R (trigamma_inverse helper)
#                              Copyright (C) 2002-2004 Gordon Smyth
#   zscore.R                   Copyright (C) 2003-2020 Gordon Smyth
#   zscoreHyper.R              Copyright (C) 2012      Gordon Smyth
#   tricubeMovingAverage.R     Copyright (C) 2014-2015 Gordon Smyth,
#                                                      Yifang Hu
#   convest.R                  Copyright (C) 2004-2020 Egil Ferkingstad,
#                                                      Mette Langaas,
#                                                      Gordon Smyth,
#                                                      Marcus Davy
#   propTrueNull.R             Copyright (C) 2012      Belinda Phipson,
#                                                      Gordon Smyth
#   detectionPValues.R         Copyright (C) 2016      Gordon Smyth
#   logsumexp.R (logcosh, logsumexp)
#                              Copyright (C) 2007-2018 Gordon Smyth
#   bwss.R (bwss, bwss_matrix) Copyright (C) 2002      Gordon Smyth
#   utility.R (is_numeric, block_diag)
#                              Copyright (C) 2003-2004 Gordon Smyth
#   combine.R (make_unique)    Copyright (C) 2003-2016 Gordon Smyth
#
# _r_lowess() is a port of base R's lowess (not from limma), which limma's
# loessFit, voom and vooma call:
#   stats/src/lowess.c         Copyright (C) 1996 Robert Gentleman and Ross
#                              Ihaka; (C) 1999-2025 The R Core Team;
#                              GPL (>= 2)
#   stats/R/lowess.R           Copyright (C) 1995-2016 The R Core Team;
#                              GPL (>= 2)
#
# logmdigamma() is a port of the same-named function from the R statmod
# package (not from limma):
#   statmod::logmdigamma       Copyright (C) Gordon Smyth, Lizhong Chen;
#                              GPL-2 | GPL-3
# Python port: Copyright (C) 2026 John Mulvey
"""
Utility functions for pylimma.

Internal helper functions used throughout the package.
"""

from __future__ import annotations

import math
import numbers
import warnings
import numpy as np
import pandas as pd
from scipy import optimize as _scipy_optimize
from scipy import sparse as _scipy_sparse
from scipy import stats as _scipy_stats
from scipy.special import betaln, digamma, polygamma

def trigamma_inverse(x: np.ndarray | float) -> np.ndarray | float:
    """
    Solve trigamma(y) = x for y.

    Uses Newton iteration on the inverse of trigamma. Port of R limma's
    trigammaInverse function (Gordon Smyth, 2002-2004).

    Parameters
    ----------
    x : array_like
        Values at which to evaluate the inverse trigamma function.
        Must be positive for valid results.

    Returns
    -------
    ndarray or float
        The value y such that trigamma(y) = x.

    Notes
    -----
    - Returns NaN for negative inputs (with warning)
    - For very large x (> 1e7), uses asymptotic approximation 1/sqrt(x)
    - For very small x (< 1e-6), uses asymptotic approximation 1/x
    """
    x = np.asarray(x)
    # R: if(!is.numeric(x)) stop(...); logical, character and complex are not numeric
    if x.dtype.kind not in "iuf":
        raise TypeError("Non-numeric argument to mathematical function")
    scalar_input = x.ndim == 0
    x = np.atleast_1d(x).astype(np.float64)

    y = np.empty_like(x)

    # Handle special cases (order matters - check sequentially)
    na_mask = np.isnan(x)
    neg_mask = ~na_mask & (x < 0)
    large_mask = ~na_mask & ~neg_mask & (x > 1e7)
    small_mask = ~na_mask & ~neg_mask & (x < 1e-6)
    normal_mask = ~(na_mask | neg_mask | large_mask | small_mask)

    # Propagate NaN
    y[na_mask] = np.nan

    # Negative values -> NaN with warning
    if np.any(neg_mask):
        import warnings

        warnings.warn("NaNs produced", RuntimeWarning)
        y[neg_mask] = np.nan

    # Asymptotic approximations
    y[large_mask] = 1.0 / np.sqrt(x[large_mask])
    with np.errstate(divide="ignore"):  # R's 1/0 is Inf without a warning
        y[small_mask] = 1.0 / x[small_mask]

    # Newton iteration for normal range
    if np.any(normal_mask):
        x_norm = x[normal_mask]
        # Initial guess: 1/trigamma(y) is approximately y - 0.5 for moderate y
        y_iter = 0.5 + 1.0 / x_norm

        # R: repeat { iter <- iter+1; ...; if(converged) break;
        #   if(iter > 50) { warning("Iteration limit exceeded"); break } }
        iteration = 0
        while True:
            iteration += 1
            tri = polygamma(1, y_iter)  # trigamma
            psigamma2 = polygamma(2, y_iter)  # tetragamma
            dif = tri * (1.0 - tri / x_norm) / psigamma2
            y_iter = y_iter + dif
            if np.max(-dif / y_iter) < 1e-8:
                break
            if iteration > 50:
                import warnings

                warnings.warn("Iteration limit exceeded")
                break

        y[normal_mask] = y_iter

    if scalar_input:
        return float(y[0])
    return y


def logmdigamma(x: np.ndarray | float) -> np.ndarray | float:
    """
    Compute log(x) - digamma(x).

    This function is used in the moment estimation of scaled F-distributions.
    Imported from statmod in R limma.

    Parameters
    ----------
    x : array_like
        Input values. Should be positive.

    Returns
    -------
    ndarray or float
        log(x) - digamma(x)
    """
    x = np.asarray(x)
    return np.log(x) - digamma(x)


def _r_scalar(value):
    """A one-element array, list, tuple or Series as its element (R has no
    scalars: a length-1 vector is one); anything else unchanged."""
    if isinstance(value, (np.ndarray, list, tuple, pd.Series)) and np.size(value) == 1:
        return np.asarray(value).item()
    return value


def _whole_count(value, name: str) -> int:
    """A count argument (nrot, nsim, ...) as a whole number of at least 1.
    R fails obscurely below 1 or silently truncates a fraction (nrot gave
    meaningless p-values: random numbers recycled into a smaller rotation
    matrix, the fraction in the denominators); clear errors instead.
    Whole-number floats such as 1e4 (and one-element arrays) are accepted."""
    value = _r_scalar(value)
    if (
        not isinstance(value, numbers.Real)
        or isinstance(value, (bool, np.bool_))
        or not math.isfinite(value)
        or value != int(value)
    ):
        raise ValueError(f"{name} must be a whole number")
    count = int(value)
    if count < 1:
        raise ValueError(f"{name} must be at least 1")
    return count


def _block_labels(block, n: int) -> np.ndarray:
    """A block factor as an array, one label per array. R's block code has
    no check for missing labels and fails obscurely (chol in gls.series,
    model.matrix in duplicateCorrelation), so a missing label (None, NaN,
    pandas NA) raises a clear error."""
    block = np.asarray(block)
    if len(block) != n:
        raise ValueError("Length of block does not match number of arrays")
    if pd.isna(block).any():
        raise ValueError("block contains missing values; give every array a block label")
    return block


def _r_qf(p, df1: float, df2: float, lower_tail: bool = True) -> np.ndarray:
    """R's qf(p, df1, df2, lower.tail) (nmath qf.c), which takes infinite
    degrees of freedom (scipy's f.ppf gives NaN) and uses the chi-squared
    limits for a large df: qchisq(p, df1, lower.tail) / df1 when df1 <= df2
    and df2 > 4e5 (1 when df1 is infinite too), df2 / qchisq(p, df2,
    !lower.tail) when df1 > 4e5."""
    from scipy import stats

    # R recycles p, df1 and df2 against each other
    p, df1, df2 = np.broadcast_arrays(*(np.asarray(v, dtype=np.float64) for v in (p, df1, df2)))
    large_df2 = (df1 <= df2) & (df2 > 4e5)
    large_df1 = ~large_df2 & (df1 > 4e5)
    chi_lower, chi_upper = (stats.chi2.ppf, stats.chi2.isf)[:: 1 if lower_tail else -1]
    f_quantile = stats.f.ppf if lower_tail else stats.f.isf
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(
            large_df2,
            np.where(np.isinf(df1), 1.0, chi_lower(p, df1) / df1),
            np.where(large_df1, df2 / chi_upper(p, df2), f_quantile(p, df1, df2)),
        )


def _as_matrix(values) -> np.ndarray:
    """R's ``as.matrix`` of a vector or matrix: a vector is one column."""
    values = np.asarray(values)
    return values.reshape(-1, 1) if values.ndim == 1 else values


def _as_dense_array(x, dtype=None) -> np.ndarray:
    """In-memory dense ndarray, as R's as.matrix() for a sparse Matrix.

    scipy.sparse matrices, anndata backed or lazy datasets (``to_memory``)
    and dask arrays (``compute``) are loaded and densified first; a plain
    np.asarray would turn them into a 0-d object array. Masked cells of a
    numpy masked array become NaN (R's NA); np.asarray would drop the mask
    and use the hidden values. Only a callable ``to_memory`` / ``compute``
    marks a lazy array: pandas exposes columns as attributes, so a sample
    named "compute" is a Series, not a method.
    """
    for method in ("to_memory", "compute"):
        load = getattr(x, method, None)
        if callable(load):
            x = load()
    if _scipy_sparse.issparse(x):
        x = x.toarray()
    if isinstance(x, np.ma.MaskedArray):
        x = np.ma.filled(x.astype(np.float64), np.nan)
    return np.asarray(x, dtype=dtype)


def _r_trimmed_mean(x: np.ndarray, trim: float) -> float:
    """R's mean(x, trim=trim): the plain mean when trim <= 0, the median
    when trim >= 0.5, otherwise floor(n * trim) values dropped at each end."""
    n = len(x)
    if trim <= 0:
        return float(np.mean(x))
    if trim >= 0.5:
        return float(np.median(x))
    lo = int(np.floor(n * trim))
    return float(np.mean(np.sort(x)[lo : n - lo]))


def choose_lowess_span(
    n: int | np.ndarray = 1000,
    small_n: int = 50,
    min_span: float = 0.3,
    power: float = 1 / 3,
) -> float | np.ndarray:
    """
    Choose optimal span for LOWESS smoothing of variance trends.

    Larger spans are used for small datasets and smaller spans for larger
    datasets.

    Parameters
    ----------
    n : int or array_like, default 1000
        Number of data points; an array gives a span for each value, as
        R's ``pmin``.
    small_n : int, default 50
        Threshold below which maximum smoothing is used.
    min_span : float, default 0.3
        Minimum span for large datasets.
    power : float, default 1/3
        Power for scaling between small and large datasets.

    Returns
    -------
    float or ndarray
        Recommended LOWESS span parameter (an array for array ``n``).
    """
    # numpy arithmetic as R's doubles: n = 0 gives Inf, clamped to 1, and a
    # negative n NaN
    with np.errstate(divide="ignore", invalid="ignore"):
        span = np.minimum(min_span + (1 - min_span) * np.divide(small_n, n) ** power, 1.0)
    return float(span) if np.ndim(span) == 0 else span


def _seq_sum(values: np.ndarray) -> float:
    """Left-to-right sum, as a C loop adds. np.sum adds pairwise, which
    changes the last bits; in lowess fits through two points the
    robustness weights then follow that noise."""
    return float(np.cumsum(values)[-1]) if values.size else 0.0


def _r_lowest(x, y, xs, nleft, nright, userw, rw):
    """Port of lowest() in R's stats/src/lowess.c: the local fit at ``xs``
    over ``x[nleft:nright+1]`` (0-based), widened to the right to take in
    ties. Returns the fitted value, or None when all weights are zero.
    ``rw`` holds the robustness weights, used if ``userw``. Products are
    written out as in C (``t * t * t``, not ``t**3``, which calls pow())."""
    n = len(x)
    x_range = x[n - 1] - x[0]
    h = max(xs - x[nleft], x[nright] - xs)
    h9 = 0.999 * h
    h1 = 0.001 * h

    # C scans j = nleft, nleft+1, ... and stops at the first point right of
    # xs farther than h9; x is sorted, so that point lies at or before the
    # first x > xs + 2h, and the exact test runs on that segment only
    seg = slice(nleft, min(n, int(np.searchsorted(x, xs + 2 * h, side="right")) + 1))
    r = np.abs(x[seg] - xs)
    beyond = (r > h9) & (x[seg] > xs)
    nrt = nleft + (int(np.argmax(beyond)) if beyond.any() else r.size) - 1
    window = slice(nleft, nrt + 1)
    r = r[: nrt - nleft + 1]
    t = r / h
    cube = 1.0 - t * t * t
    tricube = cube * cube * cube
    weights = np.where(r <= h9, np.where(r <= h1, 1.0, tricube), 0.0)
    if userw:
        weights = weights * rw[window]
    a = _seq_sum(weights)
    if a <= 0.0:
        return None

    # weighted least squares, with the weights summing to 1
    weights = weights / a
    xw = x[window]
    if h > 0.0:
        a = _seq_sum(weights * xw)
        b = xs - a
        # C: w[j]*fsquare(x[j]-a), the square first
        c = _seq_sum(weights * ((xw - a) * (xw - a)))
        if np.sqrt(c) > 0.001 * x_range:
            # points are spread out enough to compute a slope
            b /= c
            weights = weights * (b * (xw - a) + 1.0)
    return _seq_sum(weights * y[window])


def _r_clowess(x, y, f, nsteps, delta):
    """Port of clowess() in R's stats/src/lowess.c: lowess on ``x`` sorted
    ascending, fitting every point more than ``delta`` beyond the last
    fitted one and interpolating linearly in between. Returns the fitted
    values in the same order."""
    n = len(x)
    if n < 2:
        return y.copy()
    ys = np.empty(n)
    rw = np.empty(n)
    # at least two, at most n points (f * n can overflow to inf)
    ns = max(2, int(min(n, f * n + 1e-7)))

    # robustness iterations
    for iteration in range(1, nsteps + 2):
        nleft, nright = 0, ns - 1
        last = -1  # index of the previous fitted point
        i = 0  # index of the current point
        while True:
            # move the window right while that brings the radius down
            if nright < n - 1 and x[i] - x[nleft] > x[nright + 1] - x[i]:
                nleft += 1
                nright += 1
                continue

            fitted = _r_lowest(x, y, x[i], nleft, nright, iteration > 1, rw)
            # all weights zero: copy over the value
            ys[i] = y[i] if fitted is None else fitted

            if last < i - 1:
                # skipped points: interpolate
                skipped = np.arange(last + 1, i)
                alpha = (x[skipped] - x[last]) / (x[i] - x[last])
                ys[skipped] = alpha * ys[i] + (1.0 - alpha) * ys[last]

            # ties with the fitted point take its value; the next point fitted
            # is the last one within delta of it
            last = i
            tie_end = int(np.searchsorted(x, x[last], side="right")) - 1
            ys[last + 1 : tie_end + 1] = ys[last]
            last = tie_end
            beyond_cut = int(np.searchsorted(x, x[i] + delta, side="right"))
            i = max(last + 1, beyond_cut - 1)
            if last >= n - 1:
                break

        residuals = y - ys
        # overall scale estimate
        scale = _seq_sum(np.abs(residuals)) / n
        # compute robustness weights, except the last time
        if iteration > nsteps:
            break
        abs_res = np.abs(residuals)
        ordered = np.sort(abs_res)
        m1 = n // 2
        if n % 2 == 0:
            cmad = 3.0 * (ordered[m1] + ordered[n - m1 - 1])
        else:
            cmad = 6.0 * ordered[m1]
        if cmad < 1e-7 * scale:
            # effectively zero
            break
        q = abs_res / cmad
        bisquare = (1.0 - q * q) * (1.0 - q * q)
        rw = np.where(abs_res <= 0.999 * cmad, bisquare, 0.0)
        rw[abs_res <= 0.001 * cmad] = 1.0
    return ys


def _r_lowess(x, y, f=2 / 3, iter=3, delta=None):
    """R's ``stats::lowess(x, y, f, iter, delta)``: returns ``x`` sorted
    (a stable sort, as R's ``order()``) and the fitted values in that order.
    ``delta`` defaults to 1% of the range of ``x``, as in R."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.shape != y.shape:
        raise ValueError("'x' and 'y' lengths differ")
    if x.size == 0:
        raise ValueError("invalid input")
    if delta is None:
        delta = 0.01 * (np.max(x) - np.min(x))
    if not (np.isfinite(f) and f > 0):
        raise ValueError("'f' must be finite and > 0")
    # R: asInteger(iter) truncates before the check, so -0.5 runs as 0; it
    # is NA beyond the int range
    if not (np.isfinite(iter) and 0 <= int(iter) <= np.iinfo(np.int32).max):
        raise ValueError("'iter' must be finite and >= 0")
    if not (np.isfinite(delta) and delta >= 0):
        raise ValueError("'delta' must be finite and > 0")
    order = np.argsort(x, kind="stable")
    x_sorted = x[order]
    # as C: 0/0 in the weights where h = 0 is never used; NaN in y propagates
    with np.errstate(divide="ignore", invalid="ignore"):
        return x_sorted, _r_clowess(x_sorted, y[order], f, int(iter), delta)


def _r_approx_rule2(x, y, xout):
    """R's ``approx(x, y, xout, rule=2, ties=mean)$y`` (and ``approxfun``):
    linear interpolation, constant beyond the ends. As in R, pairs with NA
    are dropped, y is averaged over tied x with R's mean() (second pass only
    for a finite mean) and each value is approx1()'s
    ``y[i] + (y[j] - y[i]) * ((v - x[i]) / (x[j] - x[i]))``."""
    keep = ~(np.isnan(x) | np.isnan(y))
    y = y[keep]
    x_unique, tie_group, ties = np.unique(x[keep], return_inverse=True, return_counts=True)
    if x_unique.size < 2:
        raise ValueError("need at least two non-NA values to interpolate")
    y_mean = np.bincount(tie_group, weights=y) / ties
    with np.errstate(invalid="ignore"):
        correction = np.bincount(tie_group, weights=y - y_mean[tie_group]) / ties
        y_mean = np.where(np.isfinite(y_mean), y_mean + correction, y_mean)

        v = np.asarray(xout, dtype=np.float64)
        i = np.clip(np.searchsorted(x_unique, v, side="right") - 1, 0, x_unique.size - 2)
        j = i + 1
        t = (v - x_unique[i]) / (x_unique[j] - x_unique[i])
        values = y_mean[i] + (y_mean[j] - y_mean[i]) * t
    values = np.where(v == x_unique[i], y_mean[i], values)
    values = np.where(v == x_unique[j], y_mean[j], values)
    values = np.where(v < x_unique[0], y_mean[0], values)
    return np.where(v > x_unique[-1], y_mean[-1], values)


_LOWESS_THRESHOLD = 1e-7


def _lowess_find_seeds(x: np.ndarray, delta: float) -> np.ndarray:
    """Port of find_seeds() in limma's weighted_lowess.c.

    Returns the indices of the anchor points: the first and last points plus
    every point more than ``delta`` beyond the previous anchor.
    """
    npts = len(x)
    seeds = [0]
    last_pt = 0
    for pt in range(1, npts - 1):
        if x[pt] - x[last_pt] > delta:
            seeds.append(pt)
            last_pt = pt
    seeds.append(npts - 1)
    return np.asarray(seeds, dtype=np.int64)


def _lowess_find_limits(seeds, x, w, spanweight):
    """Port of find_limits() in limma's weighted_lowess.c."""
    npts = len(x)
    starts = np.empty(len(seeds), dtype=np.int64)
    ends = np.empty(len(seeds), dtype=np.int64)
    dists = np.empty(len(seeds), dtype=np.float64)
    for k, curpt in enumerate(seeds):
        left = right = int(curpt)
        curw = w[curpt]
        at_end = curpt == npts - 1
        at_start = curpt == 0
        mdist = 0.0
        while curw < spanweight and (not at_end or not at_start):
            if at_end:
                left -= 1
                curw += w[left]
                if left == 0:
                    at_start = True
                mdist = max(mdist, x[curpt] - x[left])
            elif at_start:
                right += 1
                curw += w[right]
                if right == npts - 1:
                    at_end = True
                mdist = max(mdist, x[right] - x[curpt])
            else:
                ldist = x[curpt] - x[left - 1]
                rdist = x[right + 1] - x[curpt]
                if ldist < rdist:
                    left -= 1
                    curw += w[left]
                    if left == 0:
                        at_start = True
                    mdist = max(mdist, ldist)
                else:
                    right += 1
                    curw += w[right]
                    if right == npts - 1:
                        at_end = True
                    mdist = max(mdist, rdist)
        # Extend the window to include ties at either end.
        while left > 0 and x[left] == x[left - 1]:
            left -= 1
        while right < npts - 1 and x[right] == x[right + 1]:
            right += 1
        starts[k], ends[k], dists[k] = left, right, mdist
    return starts, ends, dists


def _lowess_fit_point(x, y, w, rw, curpt, left, right, dist):
    """Port of lowess_fit() in limma's weighted_lowess.c."""
    xs, ys = x[left : right + 1], y[left : right + 1]
    if dist < _LOWESS_THRESHOLD:
        work = w[left : right + 1] * rw[left : right + 1]
        return np.sum(ys * work) / np.sum(work)
    work = (1 - (np.abs(x[curpt] - xs) / dist) ** 3) ** 3 * w[left : right + 1] * rw[left : right + 1]
    allweight = np.sum(work)
    xmean = np.sum(work * xs) / allweight
    ymean = np.sum(work * ys) / allweight
    var = np.sum((xs - xmean) ** 2 * work)
    if var < _LOWESS_THRESHOLD:
        return ymean
    slope = np.sum((xs - xmean) * (ys - ymean) * work) / var
    return slope * x[curpt] + (ymean - slope * xmean)


def _weighted_lowess_sorted(x, y, w, span, iterations, delta):
    """Port of the C entry point weighted_lowess() in limma's weighted_lowess.c.

    ``x`` must be sorted ascending (``y`` and ``w`` in the same order).
    Returns (fitted, robustness_weights), both in sorted order.
    """
    npts = len(x)
    if npts < 2:
        raise ValueError("need at least two points")
    if iterations <= 0:
        raise ValueError("number of robustness iterations should be positive")

    totalweight = np.sum(w)
    spanweight = totalweight * span
    subrange = (x[npts - 1] - x[0]) / npts
    seeds = _lowess_find_seeds(x, delta)
    starts, ends, dists = _lowess_find_limits(seeds, x, w, spanweight)

    fitted = np.empty(npts, dtype=np.float64)
    robustness = np.ones(npts, dtype=np.float64)
    for _ in range(iterations):
        fitted[0] = _lowess_fit_point(x, y, w, robustness, 0, starts[0], ends[0], dists[0])
        last_pt = 0
        for k in range(1, len(seeds)):
            pt = seeds[k]
            fitted[pt] = _lowess_fit_point(x, y, w, robustness, pt, starts[k], ends[k], dists[k])
            if pt - last_pt > 1:
                between = slice(last_pt + 1, pt)
                current = x[pt] - x[last_pt]
                if current > _LOWESS_THRESHOLD * subrange:
                    slope = (fitted[pt] - fitted[last_pt]) / current
                    fitted[between] = slope * x[between] + (fitted[pt] - slope * x[pt])
                else:
                    fitted[between] = 0.5 * (fitted[pt] + fitted[last_pt])
            last_pt = pt

        # Weighted median of the absolute residuals.
        abs_resid = np.abs(y - fitted)
        resid_scale = np.mean(abs_resid)
        order = np.argsort(abs_resid, kind="stable")
        sorted_resid = abs_resid[order]
        cumulative = np.cumsum(w[order])
        halfweight = totalweight / 2
        cmad = 0.0
        for pt in range(npts):
            if cumulative[pt] == halfweight:
                cmad = 3 * (sorted_resid[pt] + sorted_resid[pt + 1])
                break
            if cumulative[pt] > halfweight:
                cmad = 6 * sorted_resid[pt]
                break

        if cmad <= _LOWESS_THRESHOLD * resid_scale:
            break
        robustness = np.where(abs_resid < cmad, (1 - (abs_resid / cmad) ** 2) ** 2, 0.0)

    return fitted, robustness


def loess_fit(
    y: np.ndarray,
    x: np.ndarray,
    weights: np.ndarray | None = None,
    span: float = 0.3,
    iterations: int = 4,
    min_weight: float = 1e-5,
    max_weight: float = 1e5,
    equal_weights_as_null: bool = True,
    method: str = "weightedLowess",
) -> dict:
    """
    Fast lowess fit for univariate x and y allowing for weights.

    Port of R limma's ``loessFit``. Uses base R's ``lowess()`` algorithm when
    ``weights`` is None (or all equal and ``equal_weights_as_null``), and
    :func:`weighted_lowess` otherwise.

    Parameters
    ----------
    y : array_like
        Response values.
    x : array_like
        Predictor values.
    weights : array_like, optional
        Observation weights.
    span : float, default 0.3
        Smoothing parameter (fraction of total weight used for each fit).
    iterations : int, default 4
        Number of fitting iterations (1 = no robustness iterations).
    min_weight, max_weight : float
        Bounds applied to the weights.
    equal_weights_as_null : bool, default True
        Treat weights that are all equal as if ``weights`` were None.
    method : {"weightedLowess"}, default "weightedLowess"
        Only R's default method is ported.

    Returns
    -------
    dict
        fitted : ndarray
        residuals : ndarray

    Notes
    -----
    R's ``method="locfit"`` and ``method="loess"`` delegate to the locfit
    package and ``stats::loess``; they are not ported and raise
    NotImplementedError.
    """
    if method != "weightedLowess":
        if method in ("locfit", "loess"):
            raise NotImplementedError(f"loess_fit method={method!r} is not ported")
        raise ValueError("method must be one of 'weightedLowess', 'locfit', 'loess'")

    y = np.asarray(y, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    n = len(y)
    if len(x) != n:
        raise ValueError("y and x have different lengths")
    fitted = np.full(n, np.nan)
    residuals = np.full(n, np.nan)

    obs = np.isfinite(y) & np.isfinite(x)
    x_obs = x[obs]
    y_obs = y[obs]
    n_obs = len(y_obs)
    if n_obs == 0:
        return {"fitted": fitted, "residuals": residuals}

    if span < 1 / n_obs:
        fitted[obs] = y_obs
        residuals[obs] = 0
        return {"fitted": fitted, "residuals": residuals}

    min_weight = max(min_weight, 0.0)

    if weights is not None:
        # R: length(weights) != n, and weights[obs] by position, so any shape
        # with n values (an n x 1 matrix) is accepted
        weights = np.asarray(weights, dtype=np.float64).ravel(order="F")
        if weights.size != n:
            raise ValueError("y and weights have different lengths")
        w_obs = np.nan_to_num(weights[obs], nan=0.0)
        w_obs = np.minimum(np.maximum(w_obs, min_weight), max_weight)
        if equal_weights_as_null and w_obs.max() - w_obs.min() < 1e-15:
            weights = None

    if weights is None:
        # R: lowess(x=xobs, y=yobs, f=span, iter=iterations-1)
        order = np.argsort(x_obs, kind="stable")
        fitted_obs = np.empty(n_obs)
        fitted_obs[order] = _r_lowess(x_obs, y_obs, f=span, iter=iterations - 1)[1]
        fitted[obs] = fitted_obs
        residuals[obs] = y_obs - fitted_obs
        return {"fitted": fitted, "residuals": residuals}

    n_weighted_obs = n_obs if min_weight > 0 else int(np.sum(w_obs > 0))
    if n_weighted_obs < 4 + 1 / span:
        if n_weighted_obs == 1:
            fitted_obs = np.full(n_obs, y_obs[w_obs > 0][0])
        else:
            # lm.wfit(cbind(1, x), y, w): the slope is aliased (NA in R) when
            # the positively weighted x values are all equal.
            positive = w_obs > 0
            xw = x_obs[positive]
            if np.all(xw == xw[0]):
                fitted_obs = np.full(n_obs, np.sum(w_obs * y_obs) / np.sum(w_obs))
            else:
                design = np.column_stack([np.ones(n_obs), x_obs])
                sqrt_w = np.sqrt(w_obs)
                coef = np.linalg.lstsq(design * sqrt_w[:, None], y_obs * sqrt_w, rcond=None)[0]
                fitted_obs = design @ coef
        fitted[obs] = fitted_obs
        residuals[obs] = y_obs - fitted_obs
        return {"fitted": fitted, "residuals": residuals}

    fit = weighted_lowess(x_obs, y_obs, weights=w_obs, span=span, iterations=iterations, npts=200)
    fitted[obs] = fit["fitted"]
    residuals[obs] = fit["residuals"]
    return {"fitted": fitted, "residuals": residuals}


def weighted_lowess(
    x: np.ndarray,
    y: np.ndarray,
    weights: np.ndarray | None = None,
    delta: float | None = None,
    npts: int = 200,
    span: float = 0.3,
    iterations: int = 4,
    output_style: str = "loess",
) -> dict:
    """
    Weighted lowess smoother.

    Port of R limma's ``weightedLowess`` and its C routine
    ``weighted_lowess.c``. Fits a degree-1 lowess curve at anchor points
    spaced by ``delta`` and interpolates linearly between them. Prior weights
    act as frequency weights in both the span calculation and the local
    regression.

    Parameters
    ----------
    x, y : array_like
        Covariate and response.
    weights : array_like, optional
        Non-negative prior weights. Default all 1.
    delta : float, optional
        Anchor-point spacing. If None, chosen so that about ``npts`` anchors
        span the covariate range.
    npts : int, default 200
        Target number of anchor points when ``delta`` is None.
    span : float, default 0.3
        Proportion of the total weight included in each local fit.
    iterations : int, default 4
        Number of fitting iterations (1 = no robustness iterations).
    output_style : {"loess", "lowess"}, default "loess"
        ``"loess"``: ``{"fitted", "residuals", "weights", "delta"}`` in the
        original point order. ``"lowess"``: ``{"x", "y", "delta"}`` sorted
        by ``x``.

    Returns
    -------
    dict
        Schema depends on ``output_style``.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if len(y) != len(x):
        raise ValueError("x and y should have same length")
    if weights is None:
        weights = np.ones(len(y))
    else:
        weights = np.asarray(weights, dtype=np.float64)
        if len(weights) != len(y):
            raise ValueError("weights should have same length as x and y")
    iterations = int(iterations)
    output_style = output_style.lower()
    if output_style not in ("loess", "lowess"):
        raise ValueError(f"output_style must be 'loess' or 'lowess', got {output_style!r}")

    order = np.argsort(x, kind="stable")
    x_sorted = x[order]
    if delta is None:
        npts = int(npts + 0.5)
        if npts < 1:
            raise ValueError("number of points should be a positive integer")
        if npts >= len(x):
            delta = 0.0
        else:
            dx = np.sort(np.diff(x_sorted))
            cumrange = np.cumsum(dx)
            numclusters = np.arange(npts)
            delta = np.min(cumrange[len(dx) - numclusters - 1] / (npts - numclusters))
    delta = float(delta)

    fitted_sorted, robustness_sorted = _weighted_lowess_sorted(
        x_sorted, y[order], weights[order], span, iterations, delta
    )

    if output_style == "lowess":
        return {"x": x_sorted, "y": fitted_sorted, "delta": delta}
    fitted = np.empty(len(x))
    fitted[order] = fitted_sorted
    robustness = np.empty(len(x))
    robustness[order] = robustness_sorted
    return {"fitted": fitted, "residuals": y - fitted, "weights": robustness, "delta": delta}


def p_adjust(p: np.ndarray, method: str = "BH") -> np.ndarray:
    """
    Adjust p-values for multiple testing.

    Wrapper around statsmodels multipletests for convenience.

    Parameters
    ----------
    p : array_like
        Raw p-values.
    method : str, default "BH"
        Correction method. Options: "BH" (Benjamini-Hochberg), "BY"
        (Benjamini-Yekutieli), "holm", "hochberg", "hommel",
        "bonferroni", "none".

    Returns
    -------
    ndarray
        Adjusted p-values.
    """
    from statsmodels.stats.multitest import multipletests

    p = np.asarray(p, dtype=np.float64)
    m = method.lower()

    if m == "none":
        return p.copy()

    valid_methods = {"bh", "fdr", "by", "bonferroni", "holm", "hommel", "hochberg"}
    if m not in valid_methods:
        raise ValueError(
            f"method '{method}' not recognized. Valid methods: "
            "'BH', 'BY', 'holm', 'hochberg', 'hommel', 'bonferroni', 'none'"
        )

    valid = ~np.isnan(p)
    if not np.any(valid):
        return p.copy()

    adjusted = np.full_like(p, np.nan)
    pv = p[valid]

    if m == "hochberg":
        # Port of R's p.adjust(method="hochberg"): step-up procedure.
        # R code: pmin(1, cummin((n - i + 1L) * p[o]))[ro]
        # where o = order(p, decreasing=TRUE), i = n:1.
        n = pv.size
        o = np.argsort(-pv, kind="stable")
        ro = np.argsort(o, kind="stable")
        multipliers = np.arange(1, n + 1, dtype=np.float64)
        adj_sorted = np.minimum.accumulate(multipliers * pv[o])
        adj_valid = np.minimum(adj_sorted[ro], 1.0)
    else:
        method_map = {
            "bh": "fdr_bh",
            "fdr": "fdr_bh",
            "by": "fdr_by",
            "bonferroni": "bonferroni",
            "holm": "holm",
            "hommel": "hommel",
        }
        _, adj_valid, _, _ = multipletests(pv, method=method_map[m])

    adjusted[valid] = adj_valid
    return adjusted


_LOG_TAIL_SCIPY_FLOOR = -700.0


def _log_betainc(a, b, log_x, log1m_x) -> np.ndarray:
    """log I_x(a, b), the regularised incomplete beta function, on the log
    scale: x^a (1 - x)^b / (a B(a, b)) times the continued fraction of
    Numerical Recipes' ``betacf`` (modified Lentz). The fraction converges
    for x < (a + 1) / (a + b + 2), which holds in the far tails it is used
    for. ``log_x`` and ``log1m_x`` are log(x) and log(1 - x)."""
    a, b, log_x, log1m_x = np.broadcast_arrays(
        *(np.asarray(v, dtype=np.float64) for v in (a, b, log_x, log1m_x))
    )
    x = np.exp(log_x)
    tiny = 1e-300

    def nonzero(v):
        return np.where(np.abs(v) < tiny, tiny, v)

    c = np.ones_like(x)
    d = 1 / nonzero(1 - (a + b) * x / (a + 1))
    h = d.copy()
    for m in range(1, 10000):
        even = m * (b - m) * x / ((a - 1 + 2 * m) * (a + 2 * m))
        d = 1 / nonzero(1 + even * d)
        c = nonzero(1 + even / c)
        h *= d * c
        odd = -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 1 + 2 * m))
        d = 1 / nonzero(1 + odd * d)
        c = nonzero(1 + odd / c)
        h *= d * c
        if np.all(np.abs(d * c - 1) < 1e-15):
            break
    return a * log_x + b * log1m_x - np.log(a) - betaln(a, b) + np.log(h)


def _t_logsf(t: np.ndarray, df: np.ndarray | float) -> np.ndarray:
    """R's ``pt(t, df, lower.tail = FALSE, log.p = TRUE)`` for t >= 0,
    accurate where the tail probability underflows: P(T > t) is
    I_x(df/2, 1/2) / 2 with x = df / (df + t^2), and for df = Inf the
    normal tail, as R."""
    t, df = np.broadcast_arrays(np.asarray(t, dtype=np.float64), np.asarray(df, dtype=np.float64))
    with np.errstate(divide="ignore"):
        out = np.array(_scipy_stats.t.logsf(t, df), dtype=np.float64)
        normal = np.isposinf(df)
        out[normal] = _scipy_stats.norm.logsf(t[normal])
    far = ~(out > _LOG_TAIL_SCIPY_FLOOR) & (t > 0) & np.isfinite(t) & ~normal
    if np.any(far):
        # log(t^2 / df), so that x = 1 / (1 + t^2 / df) and 1 - x do not overflow
        log_ratio = 2 * np.log(t[far]) - np.log(df[far])
        out[far] = np.log(0.5) + _log_betainc(
            df[far] / 2, 0.5, -np.logaddexp(0, log_ratio), -np.logaddexp(0, -log_ratio)
        )
    return out


def _f_logsf(f, df1, df2):
    """R's ``pf(f, df1, df2, lower.tail = FALSE, log.p = TRUE)``, accurate
    where the tail underflows: P(F > f) is I_x(df2/2, df1/2) with
    x = df2 / (df2 + df1 * f). Returns a float for scalar input."""
    f, df1, df2 = np.broadcast_arrays(*(np.asarray(v, dtype=np.float64) for v in (f, df1, df2)))
    with np.errstate(divide="ignore"):
        out = np.array(_scipy_stats.f.logsf(f, df1, df2), dtype=np.float64)
    far = ~(out > _LOG_TAIL_SCIPY_FLOOR) & (f > 0) & np.isfinite(f) & np.isfinite(df2)
    if np.any(far):
        # log(df1 * f / df2), so that x and 1 - x do not overflow
        log_ratio = np.log(df1[far]) + np.log(f[far]) - np.log(df2[far])
        out[far] = _log_betainc(
            df2[far] / 2, df1[far] / 2, -np.logaddexp(0, log_ratio), -np.logaddexp(0, -log_ratio)
        )
    return out if out.ndim else float(out)


def _inverse_log_tail(log_p, guess, log_tail, upper=True) -> np.ndarray:
    """Quantiles q with ``log_tail(q) == log_p``, R's q*(..., log.p = TRUE).

    ``guess`` is scipy's quantile from ``exp(log_p)``. It is kept where it
    reproduces ``log_p``; scipy's own round trip agrees to ~5e-11
    (relative) and its failures (underflow below exp(-745), quantiles capped
    at 1e100) are off by far more, so 1e-8 is a chosen cut-off between the
    two. Elsewhere q is found by solving for log q; it is Inf or 0, as in R,
    when the quantile is beyond the doubles.
    """
    log_p = np.asarray(log_p, dtype=np.float64)
    quantiles = np.array(guess, dtype=np.float64)
    with np.errstate(invalid="ignore"):
        inexact = ~(np.abs(log_tail(quantiles) - log_p) <= 1e-8 * np.abs(log_p))
    redo = inexact & np.isfinite(log_p) & (log_p < np.log(0.5))
    if np.any(redo):
        bounds = np.log(np.finfo(np.float64).tiny), np.log(np.finfo(np.float64).max)
        # log_tail decreases in q for an upper tail and increases for a lower tail
        sign = 1.0 if upper else -1.0
        for i in np.flatnonzero(redo):
            def gap(log_q, target=log_p[i]):
                return sign * (float(log_tail(np.exp(log_q))) - target)

            if gap(bounds[1]) > 0:
                quantiles[i] = np.inf
            elif gap(bounds[0]) < 0:
                quantiles[i] = 0.0
            else:
                log_q = _scipy_optimize.brentq(gap, *bounds, xtol=1e-14, rtol=1e-15)
                quantiles[i] = np.exp(log_q)
    return quantiles


def _t_isf_log(log_p: np.ndarray, df: float) -> np.ndarray:
    """
    R's ``qt(log_p, df, lower.tail = FALSE, log.p = TRUE)``: the t quantile
    for a log upper-tail probability, accurate where scipy's ``t.isf``
    underflows or caps (see ``_inverse_log_tail``).

    Parameters
    ----------
    log_p : ndarray
        Log of tail probability (i.e., logsf values, all <= 0)
    df : float
        Degrees of freedom (scalar, common to all values)

    Returns
    -------
    ndarray
        Quantiles (positive values since we're dealing with upper tail)
    """
    log_p = np.asarray(log_p, dtype=np.float64)
    return _inverse_log_tail(
        log_p, _scipy_stats.t.isf(np.exp(log_p), df), lambda q: _t_logsf(q, df)
    )

