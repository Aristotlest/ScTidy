# Modified 2026-11-08: function-level closure extraction for scTidy isolated prototype.
# Original algorithm bodies preserved; scope adapters are documented in MANIFEST.json.
# SPDX-License-Identifier: GPL-3.0-or-later
#
# This module is a Python port of code from R limma. Original R copyrights:
#   contrasts.R                Copyright (C) 2002-2024 Gordon Smyth
#   contrastAsCoef.R           Copyright (C) 2013-2025 Gordon Smyth
#   modelmatrix.R              Copyright (C) 2003-2005 Gordon Smyth
# Python port: Copyright (C) 2026 John Mulvey
"""
Contrast matrices and contrast fitting for pylimma.

Implements:
- model_matrix(): create design matrices from formula strings
- make_contrasts(): create contrast matrices from expressions
- contrasts_fit(): apply contrasts to a fitted model
- contrast_as_coef(): re-express contrasts as coefficients
"""

from __future__ import annotations

import warnings
from copy import deepcopy
import numpy as np
import pandas as pd
from .classes import MArrayLM, _resolve_fit_input

def contrasts_fit(
    data,
    contrasts: np.ndarray | pd.DataFrame | None = None,
    coefficients: int | str | list | None = None,
    key: str = "pylimma",
) -> dict | None:
    """
    Apply contrast matrix to a fitted model.

    Transforms coefficients and standard errors to reflect contrasts of
    interest rather than the original model parameterisation.

    Parameters
    ----------
    data : AnnData or dict
        Either an AnnData object with fit results in adata.uns[key],
        or a dict returned by lm_fit().
    contrasts : ndarray or DataFrame, optional
        Contrast matrix of shape (n_original_coefs, n_contrasts).
        Each column defines a contrast. If DataFrame, column names are
        preserved as contrast names.
    coefficients : int, str, or list, optional
        Alternative to `contrasts`. Specifies which coefficients to keep
        in the revised fit object. Can be indices (int), names (str), or
        a list of either. This is a simpler way to subset coefficients
        without defining a full contrast matrix.

        .. warning::
           Integer indices are **0-based** (Python convention). R's
           ``contrasts.fit(fit, coefficients=c(2, 3))`` uses 1-based
           indices; the equivalent pylimma call is
           ``contrasts_fit(fit, coefficients=[1, 2])``. Prefer string
           names when porting R code to avoid silent off-by-one errors.
    key : str, default "pylimma"
        Key for fit results in adata.uns (AnnData input only).

    Returns
    -------
    dict or None
        If input is dict, returns updated dict with transformed coefficients.
        If input is AnnData, updates adata.uns[key] in place and returns None.

    Notes
    -----
    **AnnData views.** Results are written into the AnnData. If it is a
    view (e.g. ``adata[:, mask]``), anndata first turns it into a
    standalone copy, with an ``ImplicitModificationWarning``, and the
    results land on that copy rather than on the parent. Assign the view
    to a variable first (``sub = adata[:, mask]``) or pass
    ``adata[:, mask].copy()``; a bare ``fn(adata[:, mask])`` call
    discards the results.

    Exactly one of `contrasts` or `coefficients` must be provided. A
    ``cov_coefficients`` that is not one row and column per coefficient
    raises, where R fails in ``chol() %*% contrasts`` (see
    :doc:`/validation/known_differences`).

    With `coefficients`, the result is ``fit[:, coefficients]``, as in R:
    existing test statistics are kept for the selected columns, F is
    regenerated from them, and cov_coefficients, contrasts and var_prior are
    subset.

    The transformation preserves the relationship between coefficients and
    their standard errors. For orthogonal designs, the standard errors
    transform simply. For non-orthogonal designs, the correlation structure
    is accounted for.

    With `contrasts`, any previous test statistics (t, p-values, etc.) are
    removed since they are no longer valid after the transformation. The
    ``contrasts`` slot stores the matrix as supplied.

    References
    ----------
    Smyth, G. K. (2004). Linear models and empirical Bayes methods for
    assessing differential expression in microarray experiments.
    Statistical Applications in Genetics and Molecular Biology, 3(1), Article 3.
    """
    # R: NULL$coefficients is NULL, so a missing fit fails this check
    if data is None:
        raise ValueError("fit must contain coefficients component")
    fit, _adata, _adata_key = _resolve_fit_input(data, key)
    is_anndata = _adata is not None

    # R contrasts.R:11
    if (contrasts is None) == (coefficients is None):
        raise ValueError("Must specify exactly one of contrasts or coefficients")

    # R contrasts.R:14: if coefficients are input, just subset (fit[, coefficients])
    if coefficients is not None:
        if np.ndim(coefficients) == 0:
            coefficients = [coefficients]
        return _return_fit(MArrayLM(fit)[:, list(coefficients)], data, key, is_anndata)

    if fit.get("coefficients") is None:
        raise ValueError("fit must contain coefficients component")
    if fit.get("stdev_unscaled") is None:
        raise ValueError("fit must contain stdev_unscaled component")

    # Remove test statistics in case e_bayes() has previously been run
    # Deep-copy so the result shares no arrays with the caller's fit (R's
    # copy-on-modify)
    fit = MArrayLM(
        deepcopy(
            {k: v for k, v in fit.items() if k not in ("t", "p_value", "lods", "F", "F_p_value")}
        )
    )
    fit_coef = np.asarray(fit["coefficients"], dtype=np.float64)
    stdev_unscaled = np.asarray(fit["stdev_unscaled"], dtype=np.float64)
    n_coef = fit_coef.shape[1]
    contrast_names = None

    # Extract contrast names if DataFrame, then convert to array.
    # Capture row names too so we can replicate R's row/col name check.
    contrast_rownames = None
    if isinstance(contrasts, pd.DataFrame):
        # pandas' default RangeIndex means unnamed rows or columns, as a
        # matrix without dimnames in R (no row name check)
        if not isinstance(contrasts.columns, pd.RangeIndex):
            contrast_names = list(contrasts.columns)
        if not isinstance(contrasts.index, pd.RangeIndex):
            contrast_rownames = list(contrasts.index)
        contrasts = contrasts.values

    # R contrasts.R:31: `if(!is.numeric(contrasts)) stop("contrasts
    # must be a numeric matrix")`. Reject logical / character inputs
    # before the float coercion silently turns booleans into 0/1 and
    # parses string digits.
    contrasts_raw = np.asarray(contrasts)
    if contrasts_raw.dtype == np.bool_ or not np.issubdtype(contrasts_raw.dtype, np.number):
        raise ValueError("contrasts must be a numeric matrix")
    contrasts = contrasts_raw.astype(np.float64, copy=False)
    if contrasts.ndim == 1:
        contrasts = contrasts.reshape(-1, 1)
    if contrasts.shape[0] != n_coef:
        raise ValueError(
            f"Number of rows in contrasts ({contrasts.shape[0]}) must match "
            f"number of coefficients ({n_coef})"
        )
    if np.any(np.isnan(contrasts)):
        raise ValueError("NAs not allowed in contrasts")

    # R contrasts.R:35-40: rn = rownames(contrasts), cn = colnames(
    # fit$coefficients); rename "(Intercept)" -> "Intercept" in both
    # then warn if they don't match.
    fit_coef_names = fit.get("coef_names")
    if contrast_rownames is not None and fit_coef_names is not None:
        rn = list(contrast_rownames)
        cn = list(fit_coef_names)
        if rn and rn[0] == "(Intercept)":
            rn[0] = "Intercept"
        if cn and cn[0] == "(Intercept)":
            cn[0] = "Intercept"
        if rn != cn:
            warnings.warn("row names of contrasts don't match col names of coefficients")

    fit["contrasts"] = contrasts
    n_contrasts = contrasts.shape[1]
    if contrast_names is None:
        contrast_names = [f"contrast{i}" for i in range(n_contrasts)]
    fit["contrast_names"] = contrast_names

    # Special case of contrast matrix with 0 columns
    if not n_contrasts:
        return _return_fit(fit[:, []], data, key, is_anndata)

    # Correlation matrix of estimable coefficients. pylimma keeps a p x p
    # cov_coefficients with NaN rows for non-estimable coefficients where R
    # keeps the estimable rank x rank block in pivot order.
    cov_coefficients = fit.get("cov_coefficients")
    if cov_coefficients is None:
        warnings.warn("cov.coefficients not found in fit - assuming coefficients are orthogonal")
        cov_coefficients = np.diag(np.mean(stdev_unscaled**2, axis=0))
        cormatrix = np.eye(n_coef)
    else:
        cov_coefficients = np.asarray(cov_coefficients, dtype=np.float64)
        # R fails in chol(cov) %*% contrasts ("non-conformable arguments")
        if cov_coefficients.shape != (n_coef, n_coef):
            raise ValueError(
                f"cov_coefficients has shape {cov_coefficients.shape}, but the fit has "
                f"{n_coef} coefficients"
            )
        estimable = ~np.isnan(np.diag(cov_coefficients))
        if not estimable.all():
            if fit.get("pivot") is None:
                raise ValueError("cor.coef not full rank but pivot column not found in fit")
            est = np.asarray(fit["pivot"])[: estimable.sum()]
            cov_coefficients = cov_coefficients[np.ix_(est, est)]
        cormatrix = _cov2cor(cov_coefficients)

    # If design matrix was singular, reduce to estimable coefficients
    r = cormatrix.shape[0]
    if r < n_coef:
        est = np.asarray(fit["pivot"])[:r]
        if np.any(np.delete(contrasts, est, axis=0) != 0):
            raise ValueError("trying to take contrast of non-estimable coefficient")
        contrasts = contrasts[est, :]
        fit_coef = fit_coef[:, est]
        stdev_unscaled = stdev_unscaled[:, est]
        n_coef = r

    # Remove coefficients that don't appear in any contrast
    all_zero = np.where(np.sum(np.abs(contrasts), axis=1) == 0)[0]
    if all_zero.size:
        keep = np.setdiff1d(np.arange(n_coef), all_zero)
        contrasts = contrasts[keep, :]
        fit_coef = fit_coef[:, keep]
        stdev_unscaled = stdev_unscaled[:, keep]
        cov_coefficients = cov_coefficients[np.ix_(keep, keep)]
        cormatrix = cormatrix[np.ix_(keep, keep)]
        n_coef = keep.size

    # Replace NA coefficients with large (but finite) standard deviations
    # to allow zero contrast entries to clobber NA coefficients
    na_coef = np.isnan(fit_coef).any()
    if na_coef:
        na_mask = np.isnan(fit_coef)
        fit_coef = fit_coef.copy()
        stdev_unscaled = stdev_unscaled.copy()
        fit_coef[na_mask] = 0
        stdev_unscaled[na_mask] = 1e30

    new_coefficients = fit_coef @ contrasts

    # Test whether design was orthogonal (R contrasts.R:100-104)
    if cormatrix.size < 2:
        orthog = True
    else:
        orthog = bool(np.all(np.abs(cormatrix[np.tril_indices(n_coef, -1)]) < 1e-14))

    # New correlation matrix; R's chol() fails on a 0 x 0 matrix
    if cov_coefficients.size == 0:
        raise ValueError("'a' must have dims > 0")
    chol_cov = np.linalg.cholesky(cov_coefficients).T
    fit["cov_coefficients"] = (chol_cov @ contrasts).T @ (chol_cov @ contrasts)

    # New standard deviations
    if orthog:
        new_stdev = np.sqrt(stdev_unscaled**2 @ contrasts**2)
    else:
        chol_cor = np.linalg.cholesky(cormatrix).T
        ruc = np.einsum("ab,gb,bc->gac", chol_cor, stdev_unscaled, contrasts)
        new_stdev = np.sqrt(np.sum(ruc**2, axis=1))

    # Replace NAs if necessary
    if na_coef:
        large = new_stdev > 1e20
        new_coefficients[large] = np.nan
        new_stdev[large] = np.nan

    fit["coefficients"] = new_coefficients
    fit["stdev_unscaled"] = new_stdev
    return _return_fit(fit, data, key, is_anndata)


def _cov2cor(cov: np.ndarray) -> np.ndarray:
    """R's stats::cov2cor."""
    inv_sd = np.sqrt(1 / np.diag(cov))
    cor = inv_sd[:, None] * cov * inv_sd[None, :]
    np.fill_diagonal(cor, 1.0)
    return cor


def _return_fit(fit, data, key, is_anndata):
    """Return an MArrayLM, or store it in adata.uns[key] and return None."""
    if is_anndata:
        # Plain dict for h5ad compatibility; see lm_fit.
        data.uns[key] = dict(fit)
        return None
    return fit

