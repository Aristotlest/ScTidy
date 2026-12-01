"""Group-aware count filtering using edgeR filterByExpr's published rule.

SPDX-License-Identifier: GPL-3.0-only
Behavior checked against edgeR 5.0.0 filterByExpr.default (GPL >= 2),
including its max.n.samples cap on required sample support.
Required sample support comes from a group (smallest group size) or, as in
edgeR filterByExpr with a design, from 1/max(hat(design)).
"""
import numpy as np
import pandas as pd
from numbers import Real
from .tmm import validate_counts


def required_sample_support(min_group_size, *, large_n, min_prop, max_n_samples):
    """edgeR 5.0 MinSampleSize: relax above large_n, then cap at max_n_samples."""
    required = float(min_group_size)
    if required > large_n:
        required = large_n + (required-large_n)*min_prop
    return float(min(required, max_n_samples))


def design_min_sample_size(design):
    """edgeR filterByExpr with a design: 1/max(hat(design)).

    R's stats::hat adds an intercept column and uses the LINPACK dqrdc2 QR
    (tolerance 1e-7); the same QR port as edgeR's QL hat values is used here.
    """
    from .edger._kernels import qr_hat
    x = np.asarray(design, dtype=float)
    if x.ndim != 2 or x.shape[0] == 0 or not np.all(np.isfinite(x)):
        raise ValueError('design must be a finite two-dimensional matrix')
    h = qr_hat(np.ascontiguousarray(np.column_stack([np.ones(x.shape[0]), x])), 1e-7)
    return 1/float(np.max(h))


def filter_by_expr(counts, *, group=None, design=None, min_count=10, min_total_count=15,
                   large_n=10, min_prop=0.7, max_n_samples=40):
    """Return a named boolean mask using original count-library sizes.

    A Series group (or DataFrame design) is aligned by sample ID; other inputs
    are positional. Give exactly one of ``group`` and ``design``. Required
    sample support is the smallest group size, or 1/max(hat(design)) for a
    design, relaxed above large_n
    and capped at max_n_samples (edgeR >= 5.0; ``np.inf`` disables the cap).
    Unlike the bulk wrapper, an all-False mask is a valid filtering result.
    No custom library sizes or TMM-adjusted libraries are used.
    """
    values = validate_counts(counts)
    if (group is None) == (design is None):
        raise ValueError('give exactly one of group or design')
    if design is not None:
        if isinstance(design, pd.DataFrame):
            if not design.index.is_unique or set(design.index) != set(counts.columns):
                raise ValueError('design DataFrame must have exactly the count sample IDs')
            design = design.reindex(counts.columns)
        design = np.asarray(design, dtype=float)
        if design.ndim != 2 or design.shape[0] != values.shape[1]:
            raise ValueError('design must have one row per count sample')
        min_size = design_min_sample_size(design)
    if isinstance(group, pd.Series):
        if not group.index.is_unique or set(group.index) != set(counts.columns):
            raise ValueError('group Series must have exactly the count sample IDs')
        group = group.reindex(counts.columns).to_numpy()
    if group is not None:
        labels = np.asarray(group)
        if labels.ndim != 1 or len(labels) != values.shape[1] or pd.isna(labels).any():
            raise ValueError('group must be nonmissing and aligned with count samples')
        min_size = float(pd.Series(labels).value_counts().min())
    for value, name in [(min_count, 'min_count'), (min_total_count, 'min_total_count'),
                        (large_n, 'large_n'), (min_prop, 'min_prop')]:
        if (isinstance(value, (bool, np.bool_)) or not isinstance(value, Real)
                or not np.isfinite(value) or value < 0):
            raise ValueError(f'{name} must be finite and nonnegative')
    if large_n <= 0 or min_prop > 1:
        raise ValueError('large_n must be positive and min_prop must be in [0, 1]')
    if (isinstance(max_n_samples, (bool, np.bool_)) or not isinstance(max_n_samples, Real)
            or np.isnan(max_n_samples) or max_n_samples <= 0):
        raise ValueError('max_n_samples must be positive (np.inf disables the cap)')
    required = required_sample_support(min_size, large_n=large_n, min_prop=min_prop,
                                       max_n_samples=max_n_samples)
    libraries = values.sum(axis=0)
    cutoff = min_count/np.median(libraries)*1e6
    supported = (values/libraries*1e6 >= cutoff).sum(axis=1) >= required-1e-14
    total = values.sum(axis=1) >= min_total_count-1e-14
    return pd.Series(supported & total, index=counts.index, name='passed_filter')
