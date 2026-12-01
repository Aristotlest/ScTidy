# Modified 2026-11-08: function-level closure extraction for ScTidy isolated prototype.
# Original algorithm bodies preserved; scope adapters are documented in MANIFEST.json.
# SPDX-License-Identifier: GPL-3.0-or-later
#
# This module is a Python port of code from R limma. Original R copyrights:
#   ebayes.R                   Copyright (C) 2003-2025 Gordon Smyth
# Python port: Copyright (C) 2026 John Mulvey
"""
Empirical Bayes moderation for pylimma.

Implements the core eBayes statistics from limma:
- e_bayes(): compute moderated t-statistics, p-values, B-statistics
"""

from __future__ import annotations

import warnings
from copy import deepcopy
import numpy as np
from scipy import stats
from .classes import MArrayLM, _resolve_fit_input
from .lmfit import is_fullrank
from .squeeze_var import squeeze_var
from .utils import _as_matrix, _t_isf_log, _t_logsf

def _classify_tests_f(
    fit: dict,
    fstat_only: bool = True,
) -> np.ndarray:
    """
    Compute F-statistics from t-statistics.

    Internal wrapper that calls classify_tests_f from decide_tests module.
    """
    from .decide_tests import classify_tests_f

    return classify_tests_f(fit, p_value=0.01, fstat_only=fstat_only)


def _tmixture_vector(
    tstat: np.ndarray,
    stdev_unscaled: np.ndarray,
    df: np.ndarray | float,
    proportion: float,
    v0_lim: tuple[float, float] | None = None,
) -> float:
    """
    Estimate scale factor in mixture of two t-distributions.

    tstat is assumed to follow sqrt(1+v0/v1)*t(df) with probability `proportion`
    and t(df) otherwise. v1 is stdev_unscaled^2 and v0 is to be estimated.

    Parameters
    ----------
    tstat : ndarray
        t-statistics
    stdev_unscaled : ndarray
        Unscaled standard errors
    df : ndarray or float
        Degrees of freedom
    proportion : float
        Expected proportion of differentially expressed genes
    v0_lim : tuple, optional
        Limits for v0

    Returns
    -------
    float
        Estimated prior variance
    """
    # Remove missing values
    valid = ~np.isnan(tstat)
    if not np.all(valid):
        tstat = tstat[valid]
        stdev_unscaled = stdev_unscaled[valid]
        if isinstance(df, np.ndarray):
            df = df[valid]

    n_genes = len(tstat)
    n_target = int(np.ceil(proportion / 2 * n_genes))
    if n_target < 1:
        return np.nan

    # Ensure p at least matches selected proportion
    p = max(n_target / n_genes, proportion)

    # Work with absolute t-statistics
    tstat = np.abs(tstat)

    # Method requires equal df - adjust t-statistics to max df.
    # Copy to avoid mutating caller's df array (line below writes into df).
    df = np.atleast_1d(df).astype(np.float64, copy=True)
    if len(df) == 1:
        df = np.full(n_genes, df[0])
    max_df = np.max(df)

    needs_adjustment = df < max_df
    if np.any(needs_adjustment):
        # Convert via p-value on log scale (R parity: uses log.p=TRUE throughout)
        tail_p = _t_logsf(tstat[needs_adjustment], df[needs_adjustment])
        tstat[needs_adjustment] = _t_isf_log(tail_p, max_df)
        df[needs_adjustment] = max_df

    # Select top statistics. Use stable descending sort to match R's
    # order(..., decreasing=TRUE) (ebayes.R:143); default quicksort +
    # [::-1] has a reversed tie order which diverges on ties.
    order = np.argsort(-tstat, kind="stable")[:n_target]
    tstat = tstat[order]
    v1 = stdev_unscaled[order] ** 2

    # Compare to order statistics
    r = np.arange(1, n_target + 1)
    p0 = 2 * stats.t.sf(tstat, max_df)
    p_target = ((r - 0.5) / n_genes - (1 - p) * p0) / p

    v0 = np.zeros(n_target)
    pos = p_target > p0
    if np.any(pos):
        q_target = stats.t.isf(p_target[pos] / 2, max_df)
        v0[pos] = v1[pos] * ((tstat[pos] / q_target) ** 2 - 1)

    if v0_lim is not None:
        v0 = np.clip(v0, v0_lim[0], v0_lim[1])

    return float(np.mean(v0))


def _tmixture_matrix(
    tstat: np.ndarray,
    stdev_unscaled: np.ndarray,
    df: np.ndarray | float,
    proportion: float,
    v0_lim: tuple[float, float] | None = None,
) -> np.ndarray:
    """
    Estimate prior variance for each coefficient.

    Parameters
    ----------
    tstat : ndarray
        t-statistics (n_genes, n_coefs)
    stdev_unscaled : ndarray
        Unscaled standard errors (n_genes, n_coefs)
    df : ndarray or float
        Degrees of freedom
    proportion : float
        Expected proportion of DE genes
    v0_lim : tuple, optional
        Limits for v0

    Returns
    -------
    ndarray
        Prior variance for each coefficient
    """
    n_coefs = tstat.shape[1]
    v0 = np.zeros(n_coefs)
    for j in range(n_coefs):
        v0[j] = _tmixture_vector(tstat[:, j], stdev_unscaled[:, j], df, proportion, v0_lim)
    return v0


def e_bayes(
    data,
    proportion: float = 0.01,
    stdev_coef_lim: tuple[float, float] = (0.1, 4.0),
    trend: bool | np.ndarray = False,
    span: float | None = None,
    robust: bool = False,
    winsor_tail_p: tuple[float, float] = (0.05, 0.1),
    legacy: bool | None = None,
    key: str = "pylimma",
) -> dict | None:
    """
    Empirical Bayes moderation of t-statistics.

    Computes moderated t-statistics, p-values, and B-statistics (log-odds
    of differential expression) by empirical Bayes shrinkage of the
    gene-wise sample variances towards a common prior.

    Parameters
    ----------
    data : AnnData or dict
        Either an AnnData object with fit results in adata.uns[key],
        or a dict returned by lm_fit() or contrasts_fit().
    proportion : float, default 0.01
        Expected proportion of differentially expressed genes.
    stdev_coef_lim : tuple, default (0.1, 4.0)
        Lower and upper limits for the prior standard deviation of
        coefficients (length 2, as R).
    trend : bool or array_like, default False
        If True, allow prior variance to depend on mean expression
        (Amean from the fit). If a numeric array, use that as the
        covariate for the mean-variance trend.
    span : float, optional
        Span for lowess smoothing when fitting the mean-variance trend.
        Only used when trend is True. If None, an appropriate span is
        chosen automatically.
    robust : bool, default False
        If True, use robust estimation of hyperparameters. Outlier
        variances are Winsorized and the prior df is estimated robustly.
    winsor_tail_p : tuple, default (0.05, 0.1)
        Winsorization proportions for robust estimation. The first value
        is for the lower tail, the second for the upper tail.
    legacy : bool, optional
        If True, use the original limma hyperparameter estimation method.
        If False, use the newer method which handles unequal residual df
        better. If None (default), auto-detect based on whether all
        residual df are equal.
    key : str, default "pylimma"
        Key for fit results in adata.uns (AnnData input only).

    Returns
    -------
    dict or None
        If input is dict, returns updated dict with moderated statistics.
        If input is AnnData, updates adata.uns[key] in place and returns None.
        A fit whose coefficients and stdev_unscaled are vectors comes back
        with them and the statistics as one column (R returns vectors;
        ``docs/validation/known_differences.rst``).

    Notes
    -----
    **AnnData views.** Results are written into the AnnData. If it is a
    view (e.g. ``adata[:, mask]``), anndata first turns it into a
    standalone copy, with an ``ImplicitModificationWarning``, and the
    results land on that copy rather than on the parent. Assign the view
    to a variable first (``sub = adata[:, mask]``) or pass
    ``adata[:, mask].copy()``; a bare ``fn(adata[:, mask])`` call
    discards the results.

    The moderated statistics added to the fit are:

    - t: moderated t-statistics
    - p_value: two-sided p-values
    - lods: B-statistics (log-odds of differential expression)
    - s2_prior: prior variance
    - df_prior: prior degrees of freedom
    - s2_post: posterior variance
    - df_total: total degrees of freedom
    - F: moderated F-statistic (if multiple contrasts)
    - F_p_value: F-statistic p-value (if multiple contrasts)

    References
    ----------
    Smyth, G. K. (2004). Linear models and empirical Bayes methods for
    assessing differential expression in microarray experiments.
    Statistical Applications in Genetics and Molecular Biology, 3(1), Article 3.
    """
    fit, adata, adata_key = _resolve_fit_input(data, key)
    is_anndata = adata is not None
    # R's tmixture.matrix: stop("v0.lim must have length 2"), checked here
    # before the computation
    if np.size(stdev_coef_lim) != 2:
        raise ValueError("stdev_coef_lim must have length 2")

    # Deep-copy so e_bayes(fit) shares no arrays with the caller's
    # lm_fit/contrasts_fit output. Matches R's copy-on-modify:
    # `fit <- eBayes(fit)` returns a new list whether or not the
    # caller rebinds the original name.
    fit = MArrayLM(deepcopy(dict(fit)))

    coefficients, stdev_unscaled, sigma, df_residual = _fit_slots(fit)

    # Get covariate for trend estimation. R: is.logical(trend)
    if isinstance(trend, (bool, np.bool_)):
        if trend:
            covariate = fit.get("Amean")
            if covariate is None:
                raise ValueError("Need Amean component in fit to estimate trend")
        else:
            covariate = None
    else:
        # trend is a numeric array
        trend = np.asarray(trend, dtype=np.float64)
        if len(trend) != len(sigma):
            raise ValueError(
                "If trend is numeric then it should have length equal to the number of genes"
            )
        covariate = trend

    # Squeeze variances
    sv = squeeze_var(
        sigma**2,
        df_residual,
        covariate=covariate,
        span=span,
        robust=robust,
        winsor_tail_p=winsor_tail_p,
        legacy=legacy,
    )
    s2_prior = sv["var_prior"]
    s2_post = sv["var_post"]
    df_prior = sv["df_prior"]

    # Moderated t-statistics
    t_stat = coefficients / stdev_unscaled / np.sqrt(s2_post)[:, np.newaxis]

    # Total degrees of freedom (capped at pooled df)
    df_total = df_residual + df_prior
    df_pooled = np.nansum(df_residual)
    df_total = np.minimum(df_total, df_pooled)

    # P-values
    p_value = 2 * stats.t.sf(np.abs(t_stat), df_total[:, np.newaxis])

    # B-statistic (log-odds of DE)
    var_prior_lim = tuple(np.ravel(stdev_coef_lim) ** 2 / np.median(s2_prior))
    var_prior = _tmixture_matrix(t_stat, stdev_unscaled, df_total, proportion, var_prior_lim)

    if np.any(np.isnan(var_prior)):
        nan_mask = np.isnan(var_prior)
        s2_flat = np.atleast_1d(s2_prior).astype(np.float64).ravel()
        var_prior[nan_mask] = np.resize(1.0 / s2_flat, int(nan_mask.sum()))
        warnings.warn("Estimation of var_prior failed - set to default value")

    # Compute log-odds
    r = stdev_unscaled**2 + var_prior
    r = r / stdev_unscaled**2
    t2 = t_stat**2

    # Handle infinite df_prior (can be scalar or array in robust eBayes)
    inf_df = np.atleast_1d(df_prior > 1e6)
    if np.any(inf_df):
        # Some or all genes have infinite prior df - use limiting formula
        kernel = t2 * (1 - 1 / r) / 2
        if np.any(~inf_df):
            # Some genes have finite prior df - apply standard formula to those
            finite_mask = ~inf_df
            t2_f = t2[finite_mask]
            r_f = r[finite_mask]
            df_total_f = df_total[finite_mask]
            kernel[finite_mask] = (
                (1 + df_total_f[:, np.newaxis])
                / 2
                * np.log(
                    (t2_f + df_total_f[:, np.newaxis]) / (t2_f / r_f + df_total_f[:, np.newaxis])
                )
            )
    else:
        # All genes have finite prior df - use standard formula
        kernel = (
            (1 + df_total[:, np.newaxis])
            / 2
            * np.log((t2 + df_total[:, np.newaxis]) / (t2 / r + df_total[:, np.newaxis]))
        )

    # numpy division so that proportion = 1 gives Inf lods, as in R, rather
    # than Python's ZeroDivisionError.
    with np.errstate(divide="ignore"):
        prior_odds = np.divide(proportion, 1 - proportion)
    lods = np.log(prior_odds) - np.log(r) / 2 + kernel

    # Update fit
    fit["df_prior"] = df_prior
    fit["s2_prior"] = s2_prior
    fit["var_prior"] = var_prior
    # R's eBayes records the user-supplied DE proportion (ebayes.R:15);
    # stored for reproducibility/inspection - not read by downstream
    # pylimma code but part of the MArrayLM slot contract.
    fit["proportion"] = proportion
    fit["s2_post"] = s2_post
    fit["t"] = t_stat
    fit["df_total"] = df_total
    fit["p_value"] = p_value
    fit["lods"] = lods

    # F-statistic (if design is full rank)
    # For single coefficient, F = t^2 with df1 = 1 (handled by classify_tests_f)
    design = fit.get("design")
    if design is not None:
        if is_fullrank(design):
            f_stat, df1, df2 = _classify_tests_f(fit)
            fit["F"] = f_stat
            # df2 is a per-gene vector when df_residual varies
            # (NAs, ndups>1). Broadcast pf() over genes and fall back
            # to the chi-squared limit element-wise where df2 is Inf.
            df2_arr = np.asarray(df2, dtype=np.float64)
            if df2_arr.ndim == 0:
                if np.isinf(df2_arr):
                    fit["F_p_value"] = stats.chi2.sf(f_stat * df1, df1)
                else:
                    fit["F_p_value"] = stats.f.sf(f_stat, df1, df2_arr)
            else:
                mask_inf = np.isinf(df2_arr)
                df2_safe = np.where(mask_inf, 1.0, df2_arr)
                fp = stats.f.sf(f_stat, df1, df2_safe)
                if mask_inf.any():
                    fp = np.where(mask_inf, stats.chi2.sf(f_stat * df1, df1), fp)
                fit["F_p_value"] = fp

    if not isinstance(fit, MArrayLM):
        fit = MArrayLM(fit)

    if is_anndata:
        # Plain dict for h5ad compatibility; see lm_fit.
        data.uns[key] = dict(fit)
        return None
    return fit


def _fit_slots(fit) -> tuple:
    """The coefficients, stdev_unscaled, sigma and df_residual of a fit, with
    R's eBayes / treat checks: the slots exist, then no residual df, then no
    finite sigma (R's max() of an empty fit is -Inf, so an empty fit fails
    the second), then coefficients and stdev_unscaled of different shapes
    (R fails with "non-conformable arrays"). A vector of coefficients or
    stdev_unscaled is one column, as treat's as.matrix, and is stored so in
    ``fit``, so all its slots keep one shape; both are read as numbers."""
    names = ("coefficients", "stdev_unscaled", "sigma", "df_residual")
    missing = [name for name in names if fit.get(name) is None]
    if missing:
        raise ValueError(f"{', '.join(missing)} not found in fit object")
    for name in ("coefficients", "stdev_unscaled"):
        if np.ndim(fit[name]) == 1:
            fit[name] = _as_matrix(fit[name])
    coefficients, stdev_unscaled, sigma, df_residual = (fit[name] for name in names)
    coefficients = np.asarray(coefficients, dtype=np.float64)
    stdev_unscaled = np.asarray(stdev_unscaled, dtype=np.float64)
    df_residual = np.asarray(df_residual)
    if df_residual.size and np.max(df_residual) == 0:
        raise ValueError("No residual degrees of freedom in linear model fits")
    if not np.any(np.isfinite(sigma)):
        raise ValueError("No finite residual standard deviations")
    if coefficients.shape != stdev_unscaled.shape:
        raise ValueError(
            f"fit's coefficients {coefficients.shape} and stdev_unscaled "
            f"{stdev_unscaled.shape} have different dimensions"
        )
    return coefficients, stdev_unscaled, sigma, df_residual

