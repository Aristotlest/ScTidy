"""Plotnine views of Mfuzz results: cluster profiles and the FPC scan.

No clustering, standardization or file I/O beyond what ``run_mfuzz`` performs;
plots are returned undrawn, as in the other plotting modules.
"""
from collections.abc import Mapping, Sequence
from numbers import Integral, Real

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype
from sctidy.plotting._plotnine_compat import free_facet_wrap
from sctidy.plotting._rplot_scales import R_GREY50, scale_color_r_gradientn
from sctidy.core._threads import single_threaded
from sctidy.stats.timecourse_analysis import calculate_fpc, run_mfuzz
from sctidy.core._boundary import sctidy_io

def _number(value, name, minimum, exclusive=False):
    if (isinstance(value, (bool, np.bool_)) or not isinstance(value, Real)
            or not np.isfinite(value) or (value <= minimum if exclusive else value < minimum)):
        raise ValueError(f'{name} must be finite and >= {minimum}' if not exclusive
                         else f'{name} must be finite and > {minimum}')
    return float(value)


def _integer(value, name, minimum):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f'{name} must be an integer >= {minimum}')
    return int(value)


def _colors(colors):
    if (isinstance(colors, (str, bytes)) or not isinstance(colors, Sequence)
            or len(colors) < 2 or any(not isinstance(c, str) or not c.strip() for c in colors)):
        raise ValueError('colors must be a sequence of at least two colour strings')
    return list(colors)


@single_threaded
def plot_mfuzz_clusters(result, *, facet_n_columns=5, colors=('#1ABC9C', '#457B9D', '#FCD581', '#E63946'),
                        line_width=0.5):
    """Standardized profiles of core genes, faceted by cluster and coloured by membership.

    ``result`` is the dict returned by ``run_mfuzz``; core genes are those with
    ``is_core`` in its ``clusters`` table, matching the R core-gene tables. Lines
    are ordered by membership so high-membership profiles draw last; facets keep
    empty clusters (``drop = FALSE``), labelled ``Cluster k (n = core genes)``.

    Parameters
    ----------
    result : required
        Output of ``run_mfuzz`` with ``standardized`` (genes x timepoints), ``clusters``
        (``cluster``, ``membership``, ``is_core`` on the same index) and ``cluster_summary``
        (``cluster``, ``n_core_genes``).
    facet_n_columns : default 5
        Number of facet columns; positive integer.
    colors : default ('#1ABC9C', '#457B9D', '#FCD581', '#E63946')
        Low-to-high membership colours passed to the R-equivalent Lab gradient scale.
    line_width : default 0.5
        Profile line width; finite and >= 0.

    Returns
    -------
    plotnine ggplot object (not drawn).

    Examples
    --------
    >>> from sctidy.stats.timecourse_plotting import plot_mfuzz_clusters
    >>> plot = plot_mfuzz_clusters(mfuzz_result, facet_n_columns=3)
    """
    if not isinstance(result, Mapping):
        raise TypeError('result must be the dict returned by run_mfuzz')
    missing = [key for key in ('standardized', 'clusters', 'cluster_summary') if key not in result]
    if missing:
        raise ValueError('result is missing: ' + ', '.join(missing))
    standardized = result['standardized']
    clusters = result['clusters']
    summary = result['cluster_summary']
    if (not isinstance(standardized, pd.DataFrame) or standardized.shape[0] < 1
            or standardized.shape[1] < 1 or not standardized.index.is_unique
            or not standardized.columns.is_unique):
        raise ValueError('standardized must be a non-empty DataFrame with unique genes and columns')
    if any(is_bool_dtype(dtype) or not is_numeric_dtype(dtype) for dtype in standardized.dtypes):
        raise ValueError('standardized must hold real numeric values')
    values = standardized.to_numpy(dtype=float, na_value=np.nan)
    if not np.all(np.isfinite(values)):
        raise ValueError('standardized must hold finite values')
    if (not isinstance(clusters, pd.DataFrame)
            or not {'cluster', 'membership', 'is_core'} <= set(clusters)
            or not clusters.index.equals(standardized.index)):
        raise ValueError('clusters must have cluster/membership/is_core on the standardized index')
    if (not isinstance(summary, pd.DataFrame)
            or not {'cluster', 'n_core_genes'} <= set(summary)
            or not summary['cluster'].is_unique):
        raise ValueError('cluster_summary must have unique cluster IDs and n_core_genes')
    facet_n_columns = _integer(facet_n_columns, 'facet_n_columns', 1)
    line_width = _number(line_width, 'line_width', 0)
    colors = _colors(colors)
    membership = clusters['membership'].to_numpy(dtype=float, na_value=np.nan)
    if not np.all(np.isfinite(membership)) or np.any(membership < 0) or np.any(membership > 1):
        raise ValueError('clusters membership must be finite and within [0, 1]')
    core = clusters['is_core']
    if pd.isna(core).any():
        raise ValueError('clusters is_core must not contain missing values')
    core = core.to_numpy(dtype=bool)
    levels = summary['cluster'].to_numpy()
    assigned = clusters['cluster'].to_numpy()
    if not np.isin(assigned, levels).all():
        raise ValueError('clusters IDs must appear in cluster_summary')
    labels = {int(level): f'Cluster {level} (n = {int(count)})'
              for level, count in zip(levels, summary['n_core_genes'].to_numpy())}
    frame = standardized.loc[core].rename_axis('gene').reset_index()
    frame.insert(0, 'cluster', pd.Categorical([labels[int(value)] for value in assigned[core]],
                                             categories=[labels[int(level)] for level in levels],
                                             ordered=True))
    frame.insert(1, 'membership', membership[core])
    long = frame.drop(columns=['gene']).assign(
        gene=frame['gene'].to_numpy(copy=True)).melt(
        id_vars=['gene', 'cluster', 'membership'], var_name='condition', value_name='value')
    long['condition'] = pd.Categorical(long['condition'], categories=list(standardized.columns),
                                       ordered=True)
    long = long.sort_values('membership', kind='stable').reset_index(drop=True)
    from plotnine import aes, element_text, geom_line, ggplot, labs, theme, theme_classic
    return (ggplot(long, aes(x='condition', y='value', group='gene', color='membership'))
            + geom_line(size=line_width)
            + scale_color_r_gradientn(colors, name='Membership')
            + free_facet_wrap('~cluster', ncol=facet_n_columns, drop=False)
            + labs(x='', y='Standardized expression')
            + theme_classic(base_size=11)
            + theme(axis_text_x=element_text(angle=45, hjust=1)))


@sctidy_io
@single_threaded
def plot_mfuzz_fpc(expression, *, max_cluster_count, m=None, min_std=0.0, random_seed=123):
    """Fuzzy partition coefficient across cluster counts 2..``max_cluster_count``.

    Runs ``run_mfuzz`` once per cluster count with identical inputs and reports
    FPC = sum(u^2) / N on each full membership matrix, plus the 1/c all-equal
    lower bound. FPC tends to decrease with c, so its maximum is marked by a
    dashed line but is not by itself a choice of c.

    Parameters
    ----------
    expression : required
        pandas DataFrame, genes (rows) x ordered timepoints (columns); as in ``run_mfuzz``.
    max_cluster_count : required
        Largest cluster count tried, starting from 2; integer >= 2.
    m : default None
        Fuzzifier passed to every ``run_mfuzz`` call; ``None`` estimates it per cluster count.
    min_std : default 0.0
        Gene SD filter passed to every ``run_mfuzz`` call.
    random_seed : default 123
        Seed passed to every ``run_mfuzz`` call; identical across cluster counts.

    Returns
    -------
    dict with ``table`` (``cluster_count``, ``fpc``, ``fpc_lower_bound = 1/c``) and ``plot``
    (plotnine ggplot object, not drawn).

    Examples
    --------
    >>> from sctidy.stats.timecourse_plotting import plot_mfuzz_fpc
    >>> fpc_scan = plot_mfuzz_fpc(timecourse_df, max_cluster_count=8)
    >>> fpc_scan['table']
    """
    max_cluster_count = _integer(max_cluster_count, 'max_cluster_count', 2)
    counts = list(range(2, max_cluster_count + 1))
    fpc = np.array([calculate_fpc(run_mfuzz(expression, n_clusters=count, m=m, min_std=min_std,
                                            random_seed=random_seed)['membership'])
                    for count in counts], dtype=float)
    table = pd.DataFrame({'cluster_count': counts, 'fpc': fpc,
                          'fpc_lower_bound': [1. / count for count in counts]})
    from plotnine import (aes, geom_line, geom_point, geom_vline, ggplot, labs,
                          scale_x_continuous, theme_classic)
    plot = (ggplot(table, aes('cluster_count', 'fpc'))
            + geom_line(size=1)
            + geom_point(shape='o', size=3, fill='black', colour='black')
            + geom_line(aes(y='fpc_lower_bound'), linetype='dotted', colour=R_GREY50)
            + geom_vline(xintercept=counts[int(np.argmax(fpc))], linetype='dashed',
                         colour='red')
            + scale_x_continuous(breaks=counts)
            + labs(x='Number of clusters', y='Fuzzy partition coefficient (FPC)')
            + theme_classic(base_size=12))
    return {'table': table, 'plot': plot}
