# Modified 2026-11-08: function-level closure extraction for ScTidy isolated prototype.
# Original algorithm bodies preserved; scope adapters are documented in MANIFEST.json.
# SPDX-License-Identifier: GPL-3.0-or-later
#
# This module is a Python port of code from R limma. Original R copyrights:
#   voom.R                    Copyright (C) 2011-2026 Gordon Smyth, Charity Law
#   vooma.R                   Copyright (C) 2012-2024 Gordon Smyth, Charity Law,
#                                                     Mengbo Li
#   voomaLmFit.R              Copyright (C) 2023-2024 Mengbo Li, Gordon Smyth
#   voomWithQualityWeights.R  Copyright (C) 2014-2025 Matt Ritchie, Cynthia Liu,
#                                                     Gordon Smyth
# Python port: Copyright (C) 2026 John Mulvey
"""
voom: Transform RNA-seq counts for linear modelling.

Implements voom and related functions from R limma for RNA-seq analysis:
- voom(): Transform counts to log-CPM with precision weights
- voom_with_quality_weights(): voom combined with sample quality weights
- vooma(): voom-like weights for non-count expression data
"""

from __future__ import annotations

import warnings
import numpy as np
import pandas as pd
from .classes import EList, _eawp_design, _is_anndata, _shape_error, get_eawp, put_eawp
from .lmfit import _parse_design, lm_fit
from .utils import _r_approx_rule2, _r_lowess, choose_lowess_span

def _voom_design(design, sample_data, n_samples: int) -> tuple[np.ndarray, list[str] | None]:
    """The design of the voom family, parsed as lm_fit's; R
    names the default intercept-only design "GrandMean"."""
    if design is None:
        return np.ones((n_samples, 1)), ["GrandMean"]
    return _parse_design(design, data=sample_data, n_samples=n_samples)


def _named_design(design: np.ndarray, names: list[str] | None):
    """Output form of a parsed design: a DataFrame when column names are
    known (R keeps colnames(design) on v$design, so lm_fit(v) recovers
    coefficient names), otherwise the bare matrix. Either is a copy, so the
    output shares no memory with the caller's design."""
    if names is None:
        return design.copy()
    return pd.DataFrame(design, columns=names, copy=True)


def _fitted_values(fit, design: np.ndarray) -> np.ndarray:
    """Fitted values of a linear-model fit, genes x samples: R's
    coefficients %*% t(design), over the first ``rank`` pivoted columns
    when the design is rank deficient (voom.R, voomaLmFit.R)."""
    rank = fit["rank"]
    if rank < design.shape[1]:
        j = fit["pivot"][:rank]
        return fit["coefficients"][:, j] @ design[:, j].T
    return fit["coefficients"] @ design.T


def _draw_voom_trend(*args, **kwargs):
    """Prototype scope adapter: plotting is deliberately excluded."""
    raise NotImplementedError("plotting is excluded from this prototype")


def _normalize_between_arrays(y: np.ndarray, method: str = "none") -> np.ndarray:
    """Prototype scope adapter: no between-array normalization is provided."""
    if method != "none":
        raise NotImplementedError("prototype supports normalize_method='none' only")
    return y


def voom(
    counts,
    design: np.ndarray | None = None,
    lib_size: np.ndarray | None = None,
    offset: np.ndarray | None = None,
    offset_prior: np.ndarray | None = None,
    normalize_method: str = "none",
    block: np.ndarray | None = None,
    correlation: float | None = None,
    weights: np.ndarray | None = None,
    span: float = 0.5,
    adaptive_span: bool = True,
    plot: bool = False,
    save_plot: bool = False,
    *,
    out_layer: str = "voom_E",
    weights_layer: str = "voom_weights",
    key: str = "voom",
    layer: str | None = None,
):
    """
    Transform RNA-seq counts for linear modelling with mean-variance weighting.

    Transforms count data to log2-counts per million (log-CPM), estimates the
    mean-variance relationship, and computes observation weights that can be
    used in weighted linear models via lm_fit().

    Parameters
    ----------
    counts : ndarray
        Matrix of counts, shape (n_genes, n_samples). Must be non-negative
        with no NA values.
    design : ndarray, optional
        Design matrix, shape (n_samples, n_coefficients). If None, uses an
        intercept-only model.
    lib_size : ndarray, optional
        Library sizes for each sample (or one value for all; another
        length raises, where R recycles it). If None, computed as column
        sums of counts.
    offset : ndarray, optional
        Offset matrix, shape (n_genes, n_samples). If provided without
        offset_prior, offset_prior is computed as offset - rowMeans(offset).
        Even for AnnData input a 2-D
        matrix is genes x samples (the transpose of ``adata.layers``).
    offset_prior : ndarray, optional
        Pre-centered offset matrix, shape (n_genes, n_samples). Applied as:
        lib_size_matrix = exp(log(lib_size_matrix) + offset_prior).
        Takes precedence over offset if both are provided.
        Even for AnnData input a 2-D
        matrix is genes x samples (the transpose of ``adata.layers``).
    normalize_method : str, default "none"
        Normalization method. Currently only "none" is supported.
    block : ndarray, optional
        Factor indicating blocking structure for samples.
    correlation : float, optional
        Intra-block correlation (required if block is specified).
    weights : ndarray, optional
        Prior weights for samples or observations. Even for AnnData input a 2-D
        matrix is genes x samples (the transpose of ``adata.layers``).
    span : float, default 0.5
        LOWESS span for trend fitting (used if adaptive_span=False).
    adaptive_span : bool, default True
        If True, choose span adaptively based on number of genes.
    save_plot : bool, default False
        If True, include trend data in output for plotting.

    Returns
    -------
    dict
        E : ndarray
            Log2-CPM expression matrix, shape (n_genes, n_samples).
        weights : ndarray
            Precision weights, shape (n_genes, n_samples).
        design : ndarray
            Design matrix used for fitting.
        lib_size : ndarray
            Library sizes.
        span : float, optional
            LOWESS span used (only if adaptive_span=True).
        voom_xy : dict, optional
            Trend data for plotting (only if save_plot=True).
        voom_line : dict, optional
            LOWESS fit for plotting (only if save_plot=True).
        offset_prior : ndarray, optional
            The offset_prior matrix used (only if offset or offset_prior provided).

    Notes
    -----
    **AnnData views.** Results are written into the AnnData. If it is a
    view (e.g. ``adata[:, mask]``), anndata first turns it into a
    standalone copy, with an ``ImplicitModificationWarning``, and the
    results land on that copy rather than on the parent. Assign the view
    to a variable first (``sub = adata[:, mask]``) or pass
    ``adata[:, mask].copy()``; a bare ``fn(adata[:, mask])`` call
    discards the results.

    The voom method [1]_ transforms count data to log2-CPM, then estimates
    the mean-variance trend from the residual standard deviations of a
    preliminary linear model fit. The trend is used to compute precision
    weights for each observation.

    References
    ----------
    .. [1] Law CW, Chen Y, Shi W, Smyth GK (2014). voom: precision weights
           unlock linear model analysis tools for RNA-seq read counts.
           Genome Biology 15:R29.
    """
    # Polymorphic input: ndarray / dict / EList / AnnData (R limma's voom.EList
    # and .default branches are collapsed here via get_eawp).
    original_input = counts
    eawp = get_eawp(counts, layer=layer)
    counts = np.asarray(eawp["exprs"], dtype=np.float64)
    # EList-specific warn-and-proceed: R's voom calls as.matrix(EList)
    # (voom.R:32) which drops every slot except E. pylimma keeps the more
    # useful behaviour of honouring EList['design'] and EList['weights']
    # but warns so users porting R code know the divergence is there.
    # See ``docs/validation/known_differences.rst``.
    _input_is_elist = isinstance(original_input, EList)
    if design is None:
        design = _eawp_design(eawp)
        if design is not None and _input_is_elist:
            warnings.warn(
                "pylimma's voom is using 'design' from the EList's design "
                "slot. R's voom would silently discard it via "
                "as.matrix(EList). To match R behaviour, pass "
                "design=el['design'] explicitly (or clear the slot).",
                UserWarning,
            )
    if weights is None and eawp.get("weights") is not None:
        if _input_is_elist:
            warnings.warn(
                "pylimma's voom is using prior weights from the EList's "
                "weights slot. R's voom would silently discard them via "
                "as.matrix(EList). To match R, pass "
                "weights=el['weights'] explicitly.",
                UserWarning,
            )
        weights = np.asarray(eawp["weights"], dtype=np.float64)

    # Check counts
    n_genes, n_samples = counts.shape
    if n_genes < 2:
        raise ValueError("Need at least two genes to fit a mean-variance trend")
    if np.any(np.isnan(counts)):
        raise ValueError("NA counts not allowed")
    if np.min(counts) < 0:
        raise ValueError("Negative counts not allowed")

    # Parse design. Handles formula strings (via patsy + adata.obs when
    # input is AnnData), ndarray / DataFrame / patsy DesignMatrix, or
    # None (intercept-only). Matches lm_fit's dispatch.
    sample_data = original_input.obs if _is_anndata(original_input) else None
    design, design_names = _voom_design(design, sample_data, n_samples)

    # Check lib_size
    if lib_size is None:
        lib_size = np.sum(counts, axis=0)
    # a copy: lib_size is returned (R's copy-on-modify)
    lib_size = np.array(lib_size, dtype=np.float64)
    # R's matrix(lib.size, byrow=TRUE) recycles any other length
    if lib_size.size not in (1, n_samples):
        raise ValueError(
            f"lib_size must have one value per sample ({n_samples}) or a single value, "
            f"not {lib_size.size}"
        )

    lib_size_matrix = np.broadcast_to(lib_size.reshape(-1), (n_genes, n_samples)).copy()

    # Handle offset parameters
    if offset is not None:
        offset = np.asarray(offset, dtype=np.float64)
        if offset.shape != counts.shape:
            raise _shape_error("offset", offset.shape, counts.shape, "counts and offset must have equal dimensions")
        if offset_prior is None:
            offset_prior = offset - np.mean(offset, axis=1, keepdims=True)
        else:
            warnings.warn("Ignoring offset in favor of offset_prior. Should not set both.")
            offset = None

    if offset_prior is not None:
        offset_prior = np.asarray(offset_prior, dtype=np.float64)
        if offset_prior.shape != counts.shape:
            raise _shape_error(
                "offset_prior", offset_prior.shape, counts.shape, "counts and offset_prior must have equal dimensions"
            )
        lib_size_matrix = np.exp(np.log(lib_size_matrix) + offset_prior)

    # Choose span based on number of genes
    if adaptive_span:
        span = choose_lowess_span(n_genes, small_n=50, min_span=0.3, power=1 / 3)

    # Compute log2-counts-per-million
    # y = log2((counts+0.5)/(lib.size.matrix+1)*1e6)
    y = np.log2((counts + 0.5) / (lib_size_matrix + 1) * 1e6)
    y = _normalize_between_arrays(y, method=normalize_method)

    # Fit linear model
    fit = lm_fit(y, design, block=block, correlation=correlation, weights=weights)

    # Compute Amean if not present
    if fit.get("Amean") is None:
        fit["Amean"] = np.nanmean(y, axis=1)

    # If no replication found, set all weights to 1
    n_with_reps = np.sum(fit["df_residual"] > 0)
    if n_with_reps < 2:
        if n_with_reps == 0:
            warnings.warn("The experimental design has no replication. Setting weights to 1.")
        elif n_with_reps == 1:
            warnings.warn("Only one gene with any replication. Setting weights to 1.")
        return put_eawp(
            {
                "E": y,
                "weights": np.ones_like(y),
                "design": _named_design(design, design_names),
                "lib_size": lib_size,
                "targets": {"lib_size": lib_size},
            },
            original_input,
            out_layer=out_layer,
            weights_layer=weights_layer,
            uns_key=key,
        )

    # Fit lowess trend to sqrt-standard-deviations by log-count-size
    # sx = fit$Amean + mean(log2(lib.size+1)) - log2(1e6)
    sx = fit["Amean"] + np.mean(np.log2(lib_size + 1)) - np.log2(1e6)
    sy = np.sqrt(fit["sigma"])

    # Exclude all-zero genes
    all_zero = np.sum(counts, axis=1) == 0
    if np.any(all_zero):
        sx_fit = sx[~all_zero]
        sy_fit = sy[~all_zero]
    else:
        sx_fit = sx
        sy_fit = sy

    # R: l <- lowess(sx, sy, f=span)
    x_sorted, y_sorted = _r_lowess(sx_fit, sy_fit, f=span)

    # Compute fitted values from linear model
    fitted_values = _fitted_values(fit, design)

    # Convert to fitted counts
    # fitted.cpm = 2^fitted.values
    # fitted.count = 1e-6 * fitted.cpm * (lib.size.matrix+1)
    # fitted.logcount = log2(fitted.count)
    fitted_cpm = 2**fitted_values
    fitted_count = 1e-6 * fitted_cpm * (lib_size_matrix + 1)
    fitted_logcount = np.log2(fitted_count)

    # Apply trend to individual observations
    # w = 1/f(fitted.logcount)^4
    # R: f <- approxfun(l, rule=2, ties=list("ordered", mean))
    trend_values = _r_approx_rule2(x_sorted, y_sorted, fitted_logcount)
    w = 1 / trend_values**4

    # Build output
    out = {
        "E": y,
        "weights": w,
        "design": _named_design(design, design_names),
        "lib_size": lib_size,
    }

    if adaptive_span:
        out["span"] = span

    if plot:
        _draw_voom_trend(
            sx_fit,
            sy_fit,
            x_sorted,
            y_sorted,
            xlab="log2( count size + 0.5 )",
            ylab="Sqrt( standard deviation )",
            title="voom: Mean-variance trend",
        )

    if save_plot:
        out["voom_xy"] = {
            "x": sx_fit,
            "y": sy_fit,
            "xlab": "log2( count size + 0.5 )",
            "ylab": "Sqrt( standard deviation )",
        }
        out["voom_line"] = {
            "x": x_sorted,
            "y": y_sorted,
        }

    if offset_prior is not None:
        out["offset_prior"] = offset_prior

    return put_eawp(
        out,
        original_input,
        out_layer=out_layer,
        weights_layer=weights_layer,
        uns_key=key,
    )

