# Modified 2026-11-08: function-level closure extraction for scTidy isolated prototype.
# Original algorithm bodies preserved; scope adapters are documented in MANIFEST.json.
# Note 2026-11-26: the upstream decide_tests() docstring removed here (see
# diffs/decide_tests.diff) cites limma 3.66.0, the release pylimma 0.3.0 ports. scTidy
# validates against limma 4.0.0 (and 3.62.2), where decideTests.default fails identically
# ("object 'ngenes' not found" for method="hierarchical" with genewise.p.value and an
# adjust.method other than "none").
# SPDX-License-Identifier: GPL-3.0-or-later
#
# This module is a Python port of code from R limma. Original R copyrights:
#   decidetests.R              Copyright (C) 2004-2017 Gordon Smyth
# Python port: Copyright (C) 2026 John Mulvey
"""
Multiple testing decisions for pylimma.

Implements decision procedures for classifying genes as differentially expressed:
- decide_tests(): classify genes as up/down/not significant
- classify_tests_f(): F-test based classification for multiple contrasts
"""

from __future__ import annotations

import numbers
import numpy as np
from scipy import stats
from .utils import _r_qf, _r_scalar

def classify_tests_f(
    fit: dict | np.ndarray,
    cor_matrix: np.ndarray | None = None,
    df: float | np.ndarray = np.inf,
    p_value: float = 0.01,
    fstat_only: bool = False,
) -> np.ndarray | tuple[np.ndarray, int, float]:
    """
    Use F-tests to classify vectors of t-statistics into outcomes.

    This function performs an overall F-test for each gene, and optionally
    classifies which contrasts are significant using a step-down procedure.

    Parameters
    ----------
    fit : dict
        Fit object containing t-statistics and coefficient covariance.
        Must have keys: 't', and optionally 'cov_coefficients', 'df_prior',
        'df_residual'.
    p_value : float, default 0.01
        P-value threshold for significance.
    fstat_only : bool, default False
        If True, return only the F-statistics (with df1, df2 as attributes).
        If False, return a classification matrix (-1, 0, 1).

    Returns
    -------
    ndarray or tuple
        If fstat_only=True: tuple of (F-statistics, df1, df2)
        If fstat_only=False: matrix of test results (-1=down, 0=not sig, 1=up);
        a float array with NaN where R returns NA, otherwise integer.

    Notes
    -----
    The F-statistic is computed as a quadratic form in the t-statistics,
    adjusted for correlation between coefficients. When the coefficients
    are uncorrelated, this reduces to the mean of squared t-statistics.

    With several coefficients, a ``p_value`` outside 0..1, a ``df`` of 0 or
    NaN and a ``cor_matrix`` with missing values or no positive eigenvalue
    raise a ValueError, where R fails with obscure errors. See
    ``docs/validation/known_differences.rst``.
    """
    # R's classifyTestsF accepts either an MArrayLM-like list or a
    # bare t-statistic matrix. Support both here.
    if isinstance(fit, dict):
        tstat = np.asarray(fit["t"])
    else:
        tstat = np.asarray(fit)
        fit = None
    if tstat.ndim == 1:
        tstat = tstat.reshape(-1, 1)
    n_genes, n_tests = tstat.shape
    p_value = _r_scalar(p_value)

    # df resolution: explicit kwarg takes precedence, otherwise derive
    # from df_prior + df_residual on the fit (matches R decidetests.R:190
    # and the df=Inf default). Keep df as a vector when supplied - scipy
    # broadcasts it over the gene axis.
    if fit is not None and np.isinf(np.asarray(df)).all():
        if "df_prior" in fit and "df_residual" in fit:
            df = fit["df_prior"] + fit["df_residual"]

    # Single coefficient case
    if n_tests == 1:
        fstat = tstat[:, 0] ** 2
        if fstat_only:
            return fstat, 1, df
        p = 2 * stats.t.sf(np.abs(tstat[:, 0]), df)
        result = np.sign(tstat[:, 0]) * (p < p_value)
        return _as_results(result.reshape(-1, 1))

    # R's qf with such a p.value gives NaN, then fails in an if() ("missing
    # value where TRUE/FALSE needed"); one coefficient never reaches qf
    if not fstat_only and not (isinstance(p_value, numbers.Real) and 0 <= p_value <= 1):
        raise ValueError(f"p_value must be between 0 and 1, not {p_value!r}")

    # Multiple coefficients: build the correlation matrix from the
    # explicit cor_matrix kwarg, otherwise derive it from the fit's
    # cov_coefficients (R falls back to diag(n_tests)/sqrt(n_tests)
    # when neither is available).
    if cor_matrix is not None:
        cor_matrix = np.asarray(cor_matrix, dtype=np.float64)
    elif fit is not None and fit.get("cov_coefficients") is not None:
        cov = np.asarray(fit["cov_coefficients"], dtype=np.float64)
        # R's cov.coefficients covers only the estimable coefficients
        # (rank x rank); pylimma pads non-estimable ones with NaN. Use the
        # estimable block as R does, but keep every t-statistic column: a
        # gene whose t-statistics include NA is classified NA below, as in R.
        estimable = ~np.isnan(np.diag(cov))
        cov = cov[np.ix_(estimable, estimable)]
        diag_vals = np.diag(cov)
        if diag_vals.size and np.min(diag_vals) == 0:
            cov = cov.copy()
            zero_mask = diag_vals == 0
            cov[np.diag_indices_from(cov)] = np.where(zero_mask, 1.0, diag_vals)
        std = np.sqrt(np.diag(cov))
        std[std == 0] = 1
        cor_matrix = cov / np.outer(std, std)

    if cor_matrix is not None:
        # R's eigen() fails for missing values, and an all-zero matrix gives
        # 0/0 in the rank rule
        if not np.isfinite(cor_matrix).all():
            raise ValueError("cor_matrix must not contain missing or infinite values")
        eigvals, eigvecs = np.linalg.eigh(cor_matrix)
        if not eigvals[-1] > 0:
            raise ValueError("cor_matrix has no positive eigenvalue")
        r = int(np.sum(eigvals / eigvals[-1] > 1e-8))
        Q = eigvecs[:, -r:] / np.sqrt(eigvals[-r:]) / np.sqrt(r)
    else:
        r = n_tests
        Q = np.eye(r) / np.sqrt(r)

    df2 = df
    # R's tstat %*% Q is non-conformable when the correlation matrix covers
    # fewer coefficients than there are t-statistic columns.
    conformable = Q.shape[0] == n_tests

    if fstat_only:
        if not conformable:
            raise ValueError("non-conformable arguments: cor_matrix does not match the number of tests")
        return np.sum((tstat @ Q) ** 2, axis=1), r, df2

    # Classification using step-down procedure, with per-gene thresholds
    # R: qf(p.value, r, df, lower.tail=FALSE), with its chi-squared limits
    # for an infinite or large df
    df2_arr = np.broadcast_to(np.asarray(df2, dtype=np.float64), (n_genes,))
    qF = _r_qf(p_value, r, df2_arr, lower_tail=False)

    result = np.zeros((n_genes, n_tests), dtype=float)

    for i in range(n_genes):
        x = tstat[i, :]
        if np.any(np.isnan(x)):
            result[i, :] = np.nan  # R sets to NA, not 0
            continue
        if not conformable:
            raise ValueError("non-conformable arguments: cor_matrix does not match the number of tests")
        # R: if(... > qF[i]) fails when df makes qF NaN
        if np.isnan(qF[i]):
            raise ValueError(f"df must be positive: no F threshold for gene {i} (df = {df2_arr[i]})")

        # Check if overall F-test is significant
        if (x @ Q @ Q.T @ x) > qF[i]:
            # Order by absolute t-statistic
            # R: order(abs(x), decreasing=TRUE) keeps ties in their original order
            order = np.argsort(-np.abs(x), kind="stable")
            result[i, order[0]] = int(np.sign(x[order[0]]))

            # Step-down: check if adding each coefficient improves the F
            for j in range(1, n_tests):
                bigger = order[:j]
                x_adj = x.copy()
                # Set larger coefficients to same magnitude as current
                x_adj[bigger] = np.sign(x[bigger]) * np.abs(x[order[j]])

                if (x_adj @ Q @ Q.T @ x_adj) > qF[i]:
                    result[i, order[j]] = int(np.sign(x[order[j]]))
                else:
                    break

    return result


def _as_results(results: np.ndarray) -> np.ndarray:
    """Integer matrix unless R's result contains NA."""
    return results if np.isnan(results).any() else results.astype(int)

