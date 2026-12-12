"""Render precomputed two-score correlations with plotnine; no scoring or saving."""
import numbers
import numpy as np
import pandas as pd
from sctidy.core._threads import single_threaded


@single_threaded
def plot_gene_score_correlation(result, *, sample_level=False, plot_n_columns=None):
    """Gray observations, red visual linear trend, and rho+p or linear R²+p.

    Spearman's red line is a visual linear trend, not a Spearman model. A
    sample-level point is one sample mean, not one cell. Undefined groups have
    NA annotations and no fitted line. Statistics are read from the calculation
    result and are not recomputed. No file is written. A result computed with
    ``facet_column`` is faceted by R ``unique(c(groupby, facet_column))``.

    Parameters
    ----------
    result : required
        Result dict of ``correlate_gene_scores`` or ``calculate_gene_score_correlation``.
    sample_level : default False
        Bool; plot sample means (``sample_scores`` / ``sample_correlation``, requires
        ``sample_column`` in the calculation) instead of cells.
    plot_n_columns : default None
        Positive integer number of facet columns, or ``None`` for the plotnine default.

    Returns
    -------
    plotnine ``ggplot``, or ``None`` if the requested summary table is empty.

    Examples
    --------
    >>> from sctidy.stats.gene_score_correlation_plotting import plot_gene_score_correlation
    >>> fig = plot_gene_score_correlation(correlation, plot_n_columns=3)
    """
    from plotnine import (ggplot, aes, geom_point, geom_smooth, geom_text,
                          facet_wrap, labs, scale_y_continuous, theme_bw, theme, element_blank)
    if type(sample_level) is not bool:
        raise ValueError('sample_level must be bool')
    if plot_n_columns is not None and (isinstance(plot_n_columns, (bool, np.bool_)) or
            not isinstance(plot_n_columns, numbers.Integral) or plot_n_columns < 1):
        raise ValueError('plot_n_columns must be a positive integer or None')
    if not isinstance(result, dict) or not isinstance(result.get('parameters'), dict):
        raise ValueError('result must be a computed gene-score correlation dict')
    params = result['parameters']
    names = params['score_names']
    group = params['groupby']
    facet = params.get('facet_column')
    if facet is not None and group in (None, facet):
        group, facet = facet, None  # single panel variable: reuse the one-key path
    method = params['correlation_method']
    data = result.get('sample_scores' if sample_level else 'cell_scores')
    summary = result.get('sample_correlation' if sample_level else 'correlation')
    if not isinstance(data, pd.DataFrame) or not isinstance(summary, pd.DataFrame):
        raise ValueError('requested level is absent; sample_level requires sample_column during calculation')
    if summary.empty:
        return None
    # Normalize private plotting columns without changing arbitrary user names.
    points = pd.DataFrame({'x': data[names[0]].to_numpy(dtype=float, na_value=np.nan),
                           'y': data[names[1]].to_numpy(dtype=float, na_value=np.nan)})
    labels = summary.copy(deep=True)
    if group is not None:
        points['facet'] = data[group].reset_index(drop=True)
        labels['facet'] = summary[group].reset_index(drop=True)
        points = points.loc[points['facet'].notna()]
    if facet is not None:
        points['_facet'] = data[facet].reset_index(drop=True).loc[points.index]
        labels['_facet'] = summary[facet].reset_index(drop=True)
        points = points.loc[points['_facet'].notna()]
    points = points.loc[np.isfinite(points[['x', 'y']]).all(axis=1)].copy()
    statistic = 'correlation' if method == 'spearman' else 'r_squared'
    prefix = 'rho' if method == 'spearman' else 'R²'
    def number(value):
        return 'NA' if pd.isna(value) else f'{value:.3f}'        # R formatC / is.na -> "NA"
    labels['text'] = [f'{prefix} = {number(value)}\n' +
                      ('p = NA' if pd.isna(p) else 'p < 0.001' if p < .001 else f'p = {p:.3f}')
                      for value, p in zip(labels[statistic], labels['p_value'])]
    labels['x'] = -np.inf
    labels['y'] = np.inf
    if group is None:
        fit_data = points if labels['correlation'].notna().any() else points.iloc[:0]
    elif facet is not None:
        valid = labels.loc[labels['correlation'].notna(), ['facet', '_facet']].astype(object)
        valid = pd.MultiIndex.from_frame(valid)
        keys = pd.MultiIndex.from_frame(points[['facet', '_facet']].astype(object))
        fit_data = points.loc[keys.isin(valid)]
    else:
        fit_data = points.loc[points['facet'].isin(labels.loc[labels['correlation'].notna(), 'facet'])]
    plot = ggplot(points, aes('x', 'y')) + geom_point(color='#999999', alpha=.5, size=1)
    if not fit_data.empty:
        plot += geom_smooth(data=fit_data, method='lm', se=False, color='red', size=.8)
    plot += geom_text(data=labels, mapping=aes('x', 'y', label='text'), inherit_aes=False,
                      ha='left', va='top', size=9)
    # Reserve headroom for two annotation lines rather than covering data points.
    plot += scale_y_continuous(expand=(.05, 0, .30, 0))
    caption = ('Spearman p; red line: visual linear trend' if method == 'spearman' else
               'Pearson p; R²: linear fit')
    caption += ('; sample means weighted equally; no repeated-measures adjustment' if sample_level else
                '; cell-level p is nominal (cells are not biological replicates)')
    plot += (labs(x=names[0], y=names[1], subtitle='Each point is a sample mean' if sample_level else None,
                  caption=caption) + theme_bw() + theme(panel_grid=element_blank()))
    if group is not None and facet is not None:
        plot += facet_wrap(['facet', '_facet'], ncol=plot_n_columns)
    elif group is not None:
        plot += facet_wrap('facet', ncol=plot_n_columns)
    return plot
