"""Private facet and group-order helpers shared by plots of several domains (core layer).

Pure pandas, no plotting backend. Each helper was moved here verbatim from the module that
first defined it; that module still re-exports it under its old private name.
"""
import numbers

import numpy as np
import pandas as pd


def _r_levels(series):
    """Group/facet order of R dplyr::group_by and ggplot facets on a column.

    factor -> observed levels in level order; numeric -> ascending; character ->
    C-locale (code point) order, as dplyr>=1.1 and ggplot2 under LC_COLLATE=C.
    """
    if isinstance(series.dtype, pd.CategoricalDtype):
        present = set(series.dropna())
        return [c for c in series.cat.categories if c in present]
    return sorted(pd.unique(series.dropna()))


def _facet_name(facet_column):
    if not isinstance(facet_column, str) or not facet_column.strip():
        raise ValueError('facet_column must be None or one nonempty metadata column name')


def _facet_labels(meta, facet_column):
    """Validate one categorical scalar facet column; return (string labels, categories or None)."""
    _facet_name(facet_column)
    if facet_column not in meta.columns:
        raise ValueError(f'facet_column was not found in metadata: {facet_column}')
    raw = meta[facet_column]
    if isinstance(raw, pd.DataFrame):
        raise ValueError('facet_column must contain categorical scalar labels')
    categorical = isinstance(raw.dtype, pd.CategoricalDtype)
    values = raw.astype(object).to_numpy()
    missing = pd.isna(values)
    if any(not isinstance(v, (str, numbers.Number, np.generic)) for v in values[~missing]):
        raise ValueError('facet_column must contain categorical scalar labels')
    if missing.any():
        raise ValueError('facet_column labels must be nonmissing and nonblank')
    labels = pd.Series([str(v) for v in values], index=raw.index, dtype=object)
    if labels.str.strip().eq('').any():
        raise ValueError('facet_column labels must be nonmissing and nonblank')
    return labels, ([str(c) for c in raw.cat.categories] if categorical else None)


def _facet_levels(categories, observed):
    observed = list(dict.fromkeys(observed))
    if categories is None:
        return observed
    present = set(observed)
    return [c for c in categories if c in present]


_FACET_NAME_ERROR = 'facet_column must name one existing metadata column.'


_FACET_LABEL_ERROR = 'facet_column must contain non-missing, non-blank categorical labels.'


def _facet_factor(metadata, facet_column):
    """R facet_column contract shared by the pySCENIC and Monocle2 plots.

    One existing column of nonmissing, nonblank scalar labels. Returns string
    categorical labels on metadata.index; levels are the present categories of
    a categorical column (R droplevels) or first-appearance order (R unique).
    """
    if (not isinstance(facet_column, str) or not facet_column.strip()
            or not isinstance(metadata, pd.DataFrame) or facet_column not in metadata.columns):
        raise ValueError(_FACET_NAME_ERROR)
    raw = metadata[facet_column]
    if isinstance(raw, pd.DataFrame):
        raise ValueError(_FACET_LABEL_ERROR)
    values = raw.astype(object).to_numpy()
    if any(not isinstance(v, (str, numbers.Number, np.generic)) or pd.isna(v) for v in values):
        raise ValueError(_FACET_LABEL_ERROR)
    labels = [str(v) for v in values]
    if any(not x.strip() for x in labels):
        raise ValueError(_FACET_LABEL_ERROR)
    if isinstance(raw.dtype, pd.CategoricalDtype):
        present = set(raw.dropna())
        levels = list(dict.fromkeys(str(c) for c in raw.cat.categories if c in present))
    else:
        levels = list(dict.fromkeys(labels))
    return pd.Series(pd.Categorical(labels, categories=levels, ordered=True),
                     index=metadata.index, name='facet_value')
