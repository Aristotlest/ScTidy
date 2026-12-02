"""Validate cells x regulons AUC tables and apply explicit thresholds; no IO, estimation or writes.

AUC input is an in-memory cells x regulons DataFrame (e.g. from
``sc_regulon_inference.run_pyscenic_aucell``); this module has no file readers.
"""
import numbers

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype, is_bool_dtype, is_complex_dtype
from sctidy._threads import single_threaded


def _ids(values, name):
    idx = pd.Index(values)
    if not len(idx) or not idx.is_unique or any(not isinstance(x, str) or not x.strip() for x in idx):
        raise ValueError(f'{name} must contain unique nonblank string IDs')
    return idx


def _positive_int(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Integral) or value < 1:
        raise ValueError(f'{name} must be a positive integer')


def _numeric(values, name, nonnegative=False):
    if not is_numeric_dtype(values.dtype) or is_bool_dtype(values.dtype) or is_complex_dtype(values.dtype):
        raise TypeError(f'{name} must have a real numeric dtype (not bool or strings)')
    a = values.to_numpy(dtype=float, na_value=np.nan, copy=True)
    if np.isinf(a).any() or (nonnegative and (a < 0).any()):
        raise ValueError(f'{name} must be finite or NA' + (' and nonnegative' if nonnegative else ''))
    return a


def _auc(auc):
    if not isinstance(auc, pd.DataFrame):
        raise TypeError('auc must be a cells x regulons DataFrame')
    _ids(auc.index, 'cell index')
    _ids(auc.columns, 'regulon columns')
    return np.column_stack([_numeric(auc[c], 'AUC', True) for c in auc.columns])


@single_threaded
def binarize_pyscenic_activity(auc, thresholds, *, missing_threshold='error'):
    """Apply exact signed-name thresholds using strict >; return nullable Int8.

    Parameters
    ----------
    auc : required
        Cells x regulons ``pandas.DataFrame`` of AUC values with unique nonblank string cell IDs
        (index) and regulon names (columns).
    thresholds : required
        Numeric ``pandas.Series`` indexed by regulon; the index must contain exactly the set of
        ``auc`` columns.
    missing_threshold : default 'error'
        Handling of NA thresholds: ``'error'`` raises; ``'na'`` returns NA for that regulon.

    Returns
    -------
    ``pandas.DataFrame`` (cells x regulons, same index and columns as ``auc``) of nullable ``Int8``
    values: 1 if AUC exceeds the threshold, 0 otherwise, NA where the AUC or threshold is missing.

    Examples
    --------
    >>> from sctidy.sc_regulon_io import binarize_pyscenic_activity
    >>> binary_activity = binarize_pyscenic_activity(auc_matrix, thresholds, missing_threshold='na')
    """
    a = _auc(auc)
    if not isinstance(missing_threshold, str) or missing_threshold not in ('error', 'na'):
        raise ValueError("missing_threshold must be 'error' or 'na'")
    if not isinstance(thresholds, pd.Series):
        raise TypeError('thresholds must be a numeric Series indexed by regulon')
    _ids(thresholds.index, 'threshold index')
    if set(thresholds.index) != set(auc.columns):
        raise ValueError('threshold index must match the exact regulon set')
    t = _numeric(thresholds.reindex(auc.columns), 'thresholds')
    if np.isnan(t).any() and missing_threshold == 'error':
        raise ValueError('missing thresholds; explicitly use missing_threshold="na"')
    result = pd.DataFrame(index=auc.index.copy())
    for j, c in enumerate(auc.columns):
        v = pd.array((a[:, j] > t[j]).astype('int8'), dtype='Int8')
        v[np.isnan(a[:, j]) | np.isnan(t[j])] = pd.NA
        result[c] = v
    result.columns = auc.columns.copy()
    return result

