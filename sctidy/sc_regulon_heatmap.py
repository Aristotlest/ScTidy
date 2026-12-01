"""Shared private validators for the pySCENIC and Monocle2 plots.

The R-parity AUC heatmap of plot_pyscenic_auc_ggplot.R is
``sc_regulon_auc_plotting.prepare_pyscenic_auc`` + ``plot_pyscenic_auc``;
the former duplicate ``prepare_pyscenic_auc_heatmap`` was removed. This module
hosts ``_facet_factor`` and ``_positive_int``.
"""
import numbers

import numpy as np
import pandas as pd



def _positive_int(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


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
