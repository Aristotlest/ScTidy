"""Plot precomputed regulon x group summaries without recalculating modules."""
import numbers
import warnings
import numpy as np
import pandas as pd
from sctidy._r.hclust import DIST_METHODS, LINKAGE_METHODS, r_dist, r_hclust, r_linkage_name
from sctidy.core._threads import single_threaded
from sctidy._utils.checks import _whole_number as _whole  # noqa: F401  (shared helper)
from sctidy.core.plot_data import _plot_data_decorator as plot_data


def _names(value, name):
    if isinstance(value, (str, bytes)):
        raise ValueError(f'{name} must be a sequence of unique nonempty strings')
    result = list(value)
    if not result or any(not isinstance(x, str) or not x.strip() for x in result) or len(set(result)) != len(result):
        raise ValueError(f'{name} must contain unique nonempty strings')
    return result


def _module_palette(color_palette):
    """R ``.psm_palette_colors``: coolwarm, an exact ``hcl.pals()`` name -> 11
    ``hcl.colors``, or >= 2 colours validated by ``col2rgb``; '#RRGGBB' out.
    Semi-transparent colours are rejected (boundary of the Lab ramp port)."""
    from sctidy.plotting._rplot_scales import R_HCL_PALS, r_col2hex, r_hcl_pal_colors
    if isinstance(color_palette, str):
        if color_palette == 'coolwarm':
            return ['#3B4CC0', '#F7F7F7', '#B40426']
        if color_palette not in R_HCL_PALS:
            raise ValueError(f'Unknown `color_palette`: {color_palette}. Use `coolwarm`, a palette '
                             'from `grDevices::hcl.pals()`, or a vector of at least two colors.')
        return r_hcl_pal_colors(11, color_palette)
    try:
        colors = list(color_palette)
    except TypeError:
        colors = []
    if len(colors) < 2 or any(not isinstance(x, str) for x in colors):
        raise ValueError('`color_palette` must be `coolwarm`, a `grDevices::hcl.pals()` name, or '
                         'a vector of at least two colors.')
    colors = [r_col2hex(x) for x in colors]
    if any(len(c) == 9 for c in colors):
        raise ValueError('semi-transparent palette colours are not supported')
    return colors


@plot_data
@single_threaded
def prepare_pyscenic_modules_heatmap(module_result, *, regulon_names=None,
        group_order=None, cluster_number=None, cluster_columns=False,
        column_distance_method='euclidean', column_hclust_method='complete',
        max_plot_entries=2_000_000):
    """Select/reorder the DataFrame returned by analyze_pyscenic_modules.

    Data half of R ``plot_pyscenic_modules_ggplot``. Native column names map
    to R's ``df``: mean_auc/mean_auc_z/rss/delta_auc/module/row_order ->
    hc_mean_auc/hc_mean_z/hc_rss/hc_delta_auc/hc_module (= hc_global)/
    hc_row_order; R's ``df`` equals ``out.loc[out.selected]``. All input
    columns (including support counts) are retained. Group levels are all
    ``cell_group`` categories (unused ones included, as R ``levels``) or first
    appearance. Optional column clustering is R ``hclust(dist(t(m), method),
    method)`` over the drawn regulon x drawn-group mean_auc_z matrix (rows in
    drawn order), never raw cells, clipped values, or new z-scores; drawn
    groups follow ``hclust$order`` and undrawn groups keep their order after.

    Parameters
    ----------
    module_result : required
        ``analyze_pyscenic_modules`` result (the dict, or its ``df``; requires ``regulon``,
        ``cell_group``, ``mean_auc``, ``mean_auc_z``, ``rss``, ``delta_auc``, ``module``,
        ``row_order``, ``hc_tree_eligible``; unique regulon x group keys).
    regulon_names : default None
        Optional sequence of unique regulon names to draw; names that are not tree-eligible warn
        and are excluded, none eligible raises. ``None`` draws all eligible regulons.
    group_order : default None
        Optional sequence of group labels placed first; absent labels warn. Ignored (with a
        warning) when ``cluster_columns=True``.
    cluster_number : default None
        Optional existing module number; only regulons of that module are drawn.
    cluster_columns : default False
        Bool; ``True`` orders the drawn groups by R ``hclust(dist(t(m)))`` on the drawn regulon x
        group ``mean_auc_z`` matrix (requires finite values).
    column_distance_method : default 'euclidean'
        R ``dist`` method for column clustering: ``'euclidean'``, ``'maximum'``, ``'manhattan'``,
        ``'canberra'``, ``'binary'`` or ``'minkowski'``.
    column_hclust_method : default 'complete'
        Linkage (R ``hclust`` port): ``'ward_d'`` (R ``ward.D``), ``'ward'`` (R ``ward.D2``),
        ``'single'``, ``'complete'``, ``'average'``, ``'mcquitty'``, ``'median'`` or
        ``'centroid'``.
    max_plot_entries : default 2000000
        Positive integer upper bound on drawn tiles; exceeding it raises.

    Returns
    -------
    ``pandas.DataFrame`` (copy of ``module_result``) with an added boolean ``selected`` column and
    ordered categorical ``cell_group``. ``attrs`` adds ``module_plot_group_order``,
    ``module_plot_regulon_order`` and ``cluster_columns``. For a user call it is a
    ``sctidy_plot_dict`` or ``sctidy_plot_table`` (see ``sctidy.core.plot_data``) with its plot
    functions as methods.

    Examples
    --------
    >>> from sctidy.regulon.module_plotting import prepare_pyscenic_modules_heatmap
    >>> module_table = prepare_pyscenic_modules_heatmap(module_result, cluster_columns=True)
    """
    required = {'regulon','cell_group','mean_auc','mean_auc_z','rss','delta_auc',
                'module','row_order','hc_tree_eligible'}
    from sctidy.regulon.specificity import _analysis_table
    module_result = _analysis_table(module_result, 'module_result')
    if not isinstance(module_result, pd.DataFrame) or not module_result.columns.is_unique:
        raise TypeError('module_result must be the analyze_pyscenic_modules result or its df')
    if not required <= set(module_result):
        raise ValueError(f'missing analysis columns: {sorted(required - set(module_result))}')
    if module_result.empty or module_result.duplicated(['regulon','cell_group']).any():
        raise ValueError('analysis must be nonempty with unique regulon/group keys')
    for col in ('regulon', 'cell_group'):
        _names(pd.unique(module_result[col]), col)
    if not pd.api.types.is_bool_dtype(module_result.hc_tree_eligible.dtype):
        raise ValueError('hc_tree_eligible must be boolean')
    if not isinstance(cluster_columns, (bool, np.bool_)):
        raise ValueError('`cluster_columns` must be TRUE or FALSE.')
    if not isinstance(column_distance_method, str) or column_distance_method not in DIST_METHODS:
        raise ValueError('`column_distance_method` must be one of: ' + ', '.join(DIST_METHODS) + '.')
    if not isinstance(column_hclust_method, str) or column_hclust_method not in LINKAGE_METHODS:
        raise ValueError('`column_hclust_method` must be one of: '
                         + ', '.join(LINKAGE_METHODS) + '.')
    if cluster_columns and group_order is not None:
        warnings.warn('`group_order` is ignored when `cluster_columns = TRUE`: the column order '
                      'is set by hierarchical clustering of the drawn regulon x group mean '
                      'z-scores.', UserWarning)
        group_order = None
    if regulon_names is not None:
        regulon_names = _names(regulon_names, 'regulon_names')
    if group_order is not None:
        group_order = _names(group_order, 'group_order')
    if not _whole(max_plot_entries) or max_plot_entries < 1:
        raise ValueError('`max_plot_entries` must be one positive integer.')
    out = module_result.copy(deep=True)
    for col in ('module','row_order','hc_tree_eligible'):
        if out.groupby('regulon', observed=True)[col].nunique(dropna=False).gt(1).any():
            raise ValueError(f'inconsistent {col} within a regulon')
    eligible_rows = out.hc_tree_eligible.fillna(False).astype(bool)
    if out.loc[eligible_rows, ['module','row_order']].isna().any().any():
        raise ValueError('eligible regulons require module and row_order')
    for col in ('module','row_order'):
        vals = pd.to_numeric(out.loc[eligible_rows, col], errors='raise').to_numpy(dtype=float)
        if not np.isfinite(vals).all() or (vals < 1).any() or (vals != np.floor(vals)).any():
            raise ValueError(f'eligible {col} must be positive integers')
    existing = sorted(int(x) for x in pd.unique(out.loc[eligible_rows, 'module']))
    if cluster_number is not None:
        if not existing:
            raise ValueError('`cluster_number` cannot be used: the analysis has no modules.')
        if not _whole(cluster_number):
            raise ValueError('`cluster_number` must be a single integer.')
        cluster_number = int(cluster_number)
        if cluster_number not in existing:
            raise ValueError('`cluster_number` must be one existing module: '
                             + ', '.join(map(str, existing)) + '.')
    if regulon_names is not None:
        eligible = list(pd.unique(out.loc[eligible_rows, 'regulon']))
        chosen = [x for x in regulon_names if x in eligible]
        if not chosen:
            raise ValueError('None of `regulon_names` are eligible regulons in the module result: '
                             + ', '.join(regulon_names) + '.')
        invalid = [x for x in regulon_names if x not in eligible]
        if invalid:
            warnings.warn('Excluding `regulon_names` that are not eligible regulons: '
                          + ', '.join(invalid) + '.', UserWarning)
        selected = out.regulon.isin(chosen)
    else:
        selected = eligible_rows.copy()
    if cluster_number is not None:
        selected &= out.module.eq(cluster_number).fillna(False)
    out['selected'] = selected.astype(bool)
    drawn = out.loc[out.selected]
    if drawn.empty:
        raise ValueError('The selected filter produced no regulons to plot.')
    if len(drawn) > max_plot_entries:
        raise ValueError(f'The requested plot would draw {len(drawn)} tiles, exceeding '
                         f'`max_plot_entries` ({max_plot_entries:g}). Reduce the regulon set via '
                         '`regulon_names`, `cluster_number` or `max_plot_entries`.')
    groups = (list(out.cell_group.cat.categories) if isinstance(out.cell_group.dtype, pd.CategoricalDtype)
              else list(pd.unique(out.cell_group)))
    if group_order is not None:
        unknown = [x for x in group_order if x not in groups]
        if unknown:
            warnings.warn('Ignoring requested groups absent from the analysis: '
                          + ', '.join(unknown), UserWarning)
        requested = [x for x in group_order if x in groups]
        groups = requested + [x for x in groups if x not in requested]
    # R order(is.na(row_order), row_order, regulon): ties broken by C-locale name.
    rows = drawn[['regulon','row_order']].drop_duplicates().sort_values(['row_order','regulon'], kind='stable')
    if cluster_columns:
        drawn_groups = [g for g in groups if g in set(drawn.cell_group.astype(str))]
        if len(drawn_groups) >= 2:
            matrix = drawn.pivot(index='regulon', columns='cell_group', values='mean_auc_z').reindex(
                index=list(pd.unique(drawn.regulon)), columns=drawn_groups)
            values = matrix.to_numpy(dtype=float)
            if not np.isfinite(values).all():
                raise ValueError('The column clustering matrix has non-finite mean z values; '
                                 '`cluster_columns = TRUE` cannot order the columns.')
            _, _, leaf = r_hclust(r_dist(values.T, column_distance_method), r_linkage_name(column_hclust_method))
            groups = [drawn_groups[i] for i in leaf] + [g for g in groups if g not in drawn_groups]
    out['cell_group'] = pd.Categorical(out.cell_group, categories=groups, ordered=True)
    out.attrs.update(module_result.attrs)
    out.attrs.update(module_plot_group_order=groups, module_plot_regulon_order=rows.regulon.tolist(),
                     cluster_columns=bool(cluster_columns))
    return out


@single_threaded
def plot_pyscenic_modules(table, *, show_row_names=False, legend_limits=(-2,2),
        color_palette='coolwarm', row_name_size=8, group_label_size=8):
    """Return a native plotnine ggplot of already prepared selected summaries.

    Plot half of R ``plot_pyscenic_modules_ggplot``: geom_tile of mean_auc_z
    with R's Lab ``pal_gradient_n`` (``values = c(0, .5, 1)`` for 3 colours),
    squished to ``legend_limits``. ``color_palette`` is ``'coolwarm'``, an
    exact ``grDevices::hcl.pals()`` name (11 ``hcl.colors``) or >= 2 R colours.

    Parameters
    ----------
    table : required
        ``pandas.DataFrame`` returned by ``prepare_pyscenic_modules_heatmap``.
    show_row_names : default False
        Bool; show regulon names on the y axis.
    legend_limits : default (-2, 2)
        ``None`` or an increasing pair of finite numbers for the colour scale (values outside are
        squished).
    color_palette : default 'coolwarm'
        ``'coolwarm'``, an exact R ``grDevices::hcl.pals()`` name (11 colours), or a sequence of at
        least two R colours.
    row_name_size : default 8
        Nonnegative font size of row names.
    group_label_size : default 8
        Nonnegative font size of group labels on the x axis.

    Returns
    -------
    ``plotnine.ggplot`` object.

    Examples
    --------
    >>> from sctidy.regulon.module_plotting import plot_pyscenic_modules
    >>> fig = plot_pyscenic_modules(module_table, show_row_names=True)
    """
    if not isinstance(table, pd.DataFrame) or not {'selected','mean_auc_z','regulon','cell_group'} <= set(table):
        raise ValueError('use prepare_pyscenic_modules_heatmap first')
    if not isinstance(show_row_names, (bool, np.bool_)):
        raise ValueError('`show_row_names` must be TRUE or FALSE.')
    if legend_limits is not None:
        if (isinstance(legend_limits, (str, bytes)) or len(legend_limits) != 2
                or any(isinstance(x, (bool, np.bool_)) for x in legend_limits)
                or not np.isfinite(np.asarray(legend_limits, dtype=float)).all()
                or legend_limits[0] >= legend_limits[1]):
            raise ValueError('`legend_limits` must be NULL or an increasing finite numeric vector of length two.')
        legend_limits = (float(legend_limits[0]), float(legend_limits[1]))
    for name, value in (('row_name_size', row_name_size), ('group_label_size', group_label_size)):
        if (isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real)
                or not np.isfinite(value) or value < 0):
            raise ValueError(f'`{name}` must be one non-negative finite number.')
    palette = _module_palette(color_palette)
    frame = table.loc[table.selected].copy()
    if frame.empty:
        raise ValueError('no selected rows')
    levels = table.attrs['module_plot_regulon_order']
    frame['regulon'] = pd.Categorical(frame.regulon, categories=levels[::-1], ordered=True)
    from plotnine import ggplot, aes, geom_tile, labs, theme_bw, theme, element_blank, element_text
    from mizani.bounds import squish
    from sctidy.plotting._rplot_scales import scale_fill_r_gradientn
    return (ggplot(frame,aes('cell_group','regulon',fill='mean_auc_z')) + geom_tile()
        + labs(x=None,y=None,fill='mean z') + theme_bw()
        + theme(axis_text_x=element_text(size=group_label_size,rotation=90,ha='right',va='center'),
                axis_text_y=element_text(size=row_name_size) if show_row_names else element_blank(),
                axis_ticks=element_blank(),panel_grid=element_blank())
        + scale_fill_r_gradientn(palette, values=(0, .5, 1) if len(palette) == 3 else None,
                                 name='mean z', limits=legend_limits, oob=squish))
