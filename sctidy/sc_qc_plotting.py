"""QC display from existing cell metadata and explicit saved outlier flags."""
import numpy as np
import pandas as pd
from sctidy.sc_regulon_io import _ids, _numeric
from sctidy.visualization import _real
from sctidy._plotnine_compat import free_facet_wrap
from sctidy._threads import single_threaded


@single_threaded
def prepare_seurat_qc_plots(metadata, qc_table=None):
    """Return metadata with exact barcode-aligned saved flags; no QC detection.

    qc_table columns: cell_id, is_outlier (bool/nullable bool). Missing flag rows
    and NA flags default to False, matching R. Original metadata are preserved.

    Parameters
    ----------
    metadata : required
        ``pandas.DataFrame`` of cell metadata with unique columns and a valid cell-ID index; must
        not already contain ``cell_id`` or ``is_outlier``.
    qc_table : default None
        Optional DataFrame with columns ``cell_id`` and boolean (or nullable boolean)
        ``is_outlier``, for example the ``qc_table`` from ``filter_seurat_qc``. ``None`` sets all
        flags to ``False``.

    Returns
    -------
    ``pandas.DataFrame`` copy of ``metadata`` with ``cell_id`` (first column) and ``is_outlier``
    added.

    Examples
    --------
    >>> from sctidy.sc_qc_plotting import prepare_seurat_qc_plots
    >>> qc_plot_table = prepare_seurat_qc_plots(adata.obs, qc_table=qc_result['qc_table'])
    """
    if not isinstance(metadata,pd.DataFrame) or not metadata.columns.is_unique:
        raise TypeError('metadata must be a DataFrame with unique columns')
    _ids(metadata.index,'metadata index')
    if 'cell_id' in metadata or 'is_outlier' in metadata:
        raise ValueError('metadata cell_id/is_outlier columns conflict with plot keys')
    out=metadata.copy(deep=True)
    out.insert(0,'cell_id',metadata.index.to_numpy(copy=True))
    out['is_outlier']=False
    if qc_table is not None:
        if not isinstance(qc_table,pd.DataFrame) or not {'cell_id','is_outlier'}<=set(qc_table):
            if isinstance(qc_table,pd.DataFrame) and 'cell' in qc_table:
                from sctidy._api_utils import check_renamed
                check_renamed(['cell'],where='qc_table')
            raise ValueError('qc_table requires cell_id and is_outlier')
        _ids(qc_table.cell_id,'qc_table cell_id')
        if not pd.api.types.is_bool_dtype(qc_table.is_outlier.dtype):
            raise ValueError('saved is_outlier flags must be boolean or nullable boolean')
        flags=qc_table.set_index('cell_id').is_outlier.astype('boolean').reindex(metadata.index).fillna(False)
        out['is_outlier']=flags.to_numpy(dtype=bool)
    out.attrs['qc_display_only']=True
    return out


def _style(point_size,point_alpha):
    size=_real(point_size,'point_size');alpha=_real(point_alpha,'point_alpha')
    if size<0 or not 0<alpha<=1:raise ValueError('invalid point size/alpha')
    return size,alpha


def _columns(table,columns):
    for col in columns:
        if not isinstance(col,str) or col not in table:
            from sctidy._api_utils import check_renamed
            check_renamed([col])
            raise ValueError('missing QC metric column')
        _numeric(table[col],col)


def _plot_facet(table,facet_column):
    """R facet_column: one categorical metadata column; return (labels, levels).

    Levels follow R factor(..., levels=droplevels levels or unique observed).
    """
    from sctidy.expression_violin import _facet_labels,_facet_levels
    labels,categories=_facet_labels(table,facet_column)
    return labels,_facet_levels(categories,labels)


@single_threaded
def plot_seurat_qc_scatter(table, *, x='nCount_RNA',y='nFeature_RNA',point_size=.8,point_alpha=.7,
        facet_column=None):
    """Before/after comparison without actually removing cells from input.

    ``facet_column`` (R facet_wrap(.plot_facet) on both before/after panels)
    names one categorical metadata column; panels become facet rows x stage
    columns (Before | After), keeping R's left/right before-after layout.

    Parameters
    ----------
    table : required
        DataFrame from ``prepare_seurat_qc_plots`` (needs ``is_outlier`` and the metric columns).
    x : default 'nCount_RNA'
        Numeric column for the x axis.
    y : default 'nFeature_RNA'
        Numeric column for the y axis.
    point_size : default 0.8
        Point size (>= 0).
    point_alpha : default 0.7
        Point transparency in (0, 1].
    facet_column : default None
        Optional categorical column; panels become facet rows x stage columns.

    Returns
    -------
    plotnine ``ggplot``.

    Examples
    --------
    >>> from sctidy.sc_qc_plotting import plot_seurat_qc_scatter
    >>> fig = plot_seurat_qc_scatter(qc_plot_table, x='nCount_RNA', y='nFeature_RNA')
    """
    _columns(table,[x,y]);size,alpha=_style(point_size,point_alpha)
    if facet_column is not None:labels,levels=_plot_facet(table,facet_column)
    before=table.copy(deep=True);before['_stage']='Before filtering'
    after=table.loc[~table.is_outlier].copy();after['_stage']='After filtering'
    frame=pd.concat([before,after],ignore_index=True)
    frame['_stage']=pd.Categorical(frame._stage,categories=['Before filtering','After filtering'],ordered=True)
    frame['_outlier']=pd.Categorical(frame.is_outlier.map({False:'False',True:'True'}),categories=['False','True'])
    if facet_column is not None:
        keep=~table.is_outlier.to_numpy(dtype=bool)
        frame['_plot_facet']=pd.Categorical(np.concatenate([labels.to_numpy(),labels.to_numpy()[keep]]),
            categories=levels,ordered=True)
    from plotnine import ggplot,aes,geom_point,facet_wrap,facet_grid,scale_color_manual,theme_classic,labs
    panels=facet_wrap('~_stage',ncol=2) if facet_column is None else facet_grid('_plot_facet ~ _stage')
    return (ggplot(frame,aes(x,y,color='_outlier'))+geom_point(size=size,alpha=alpha,na_rm=True)
        +panels+scale_color_manual(values={'False':'#4DBBD5','True':'#E64B35'},name='Outlier')
        +theme_classic()+labs(x=x,y=y))


@single_threaded
def plot_seurat_qc_metrics(table, *, qc_columns=('nFeature_RNA','nCount_RNA','pct_mt'),
        batch_column=None,plot_type='violin',facet_n_columns=None,point_size=.2,point_alpha=.7,random_seed=0,
        facet_column=None):
    """QC metrics, grouped by existing flags; never normalize or detect outliers.

    R violin keeps metrics on a shared value axis, optionally facets batches
    (panel order as ggplot2: factor levels, otherwise sorted values);
    density facets metrics (or metric rows x batch columns) with free scales.
    ``facet_column`` (R) names one categorical metadata column and replaces the
    panel layout with facet_wrap over [metric (density only), batch, facet],
    scales='free', ncol=facet_n_columns.
    Sparse/constant density groups follow plotnine's warnings, never fabricated.

    Parameters
    ----------
    table : required
        DataFrame from ``prepare_seurat_qc_plots``.
    qc_columns : default ('nFeature_RNA', 'nCount_RNA', 'pct_mt')
        Sequence (not a string) of unique numeric metric columns.
    batch_column : default None
        Optional column without missing values; violin plots facet by batch, density plots use
        metric rows x batch columns.
    plot_type : default 'violin'
        ``'violin'`` or ``'density'``.
    facet_n_columns : default None
        Positive integer number of facet columns, or ``None`` for the plotnine default.
    point_size : default 0.2
        Size of jittered points on violin plots (>= 0; ``0`` draws no points). Validated but not
        drawn for density plots.
    point_alpha : default 0.7
        Value in (0, 1]; used as the fill transparency of density curves (violin points use a fixed
        alpha).
    random_seed : default 0
        Non-bool integer in [0, 2**32) for the jitter positions.
    facet_column : default None
        Optional categorical column; replaces the panel layout with a facet over [metric (density
        only), batch, facet] with free scales.

    Returns
    -------
    plotnine ``ggplot``.

    Examples
    --------
    >>> from sctidy.sc_qc_plotting import plot_seurat_qc_metrics
    >>> fig = plot_seurat_qc_metrics(qc_plot_table, batch_column='sample', plot_type='violin')
    """
    if isinstance(qc_columns,str):raise ValueError('qc_columns must be a sequence')
    columns=list(_ids(qc_columns,'qc_columns'));_columns(table,columns)
    size,alpha=_style(point_size,point_alpha)
    if plot_type not in ('violin','density'):raise ValueError('plot_type must be violin or density')
    if facet_n_columns is not None:
        from sctidy.sc_regulon_io import _positive_int
        _positive_int(facet_n_columns,'facet_n_columns')
    if isinstance(random_seed,(bool,np.bool_)) or not isinstance(random_seed,(int,np.integer)) or not 0<=random_seed<2**32:
        raise ValueError('random_seed must be a non-bool integer in [0,2**32)')
    if batch_column is not None:
        if batch_column not in table or table[batch_column].isna().any():raise ValueError('invalid batch column')
    if facet_column is not None:labels,levels=_plot_facet(table,facet_column)
    ids=['cell_id','is_outlier']+([batch_column] if batch_column is not None else [])
    frame=table[ids+columns].melt(id_vars=ids,value_vars=columns,var_name='metric',value_name='value')
    frame['metric']=pd.Categorical(frame.metric,categories=columns,ordered=True)
    frame['_outlier']=pd.Categorical(frame.is_outlier.map({False:'False',True:'True'}),categories=['False','True'],ordered=True)
    if batch_column is not None:
        # R facets order batches like ggplot2 ulevels: factor levels, else sorted (C collation).
        from sctidy.sc_qc_filter import _r_levels
        frame['_batch']=pd.Categorical(frame[batch_column],categories=_r_levels(table[batch_column]),ordered=True)
    if facet_column is not None:
        # melt stacks value_vars column-major: one full cell block per metric.
        frame['_plot_facet']=pd.Categorical(np.tile(labels.to_numpy(),len(columns)),categories=levels,ordered=True)
    from plotnine import (ggplot,aes,geom_violin,geom_point,position_jitter,geom_density,
        scale_fill_manual,scale_color_manual,theme_classic,labs)
    colors={'False':'#4DBBD5','True':'#E64B35'}
    if plot_type=='violin':
        p=ggplot(frame,aes('metric','value',fill='_outlier'))+geom_violin(scale='width',trim=True,color='none',alpha=.8,na_rm=True)
        if size>0:p=p+geom_point(aes(color='_outlier'),position=position_jitter(width=.15,height=0,random_state=np.random.RandomState(int(random_seed))),size=size,alpha=.35,show_legend=False,na_rm=True)
        if batch_column is not None:p=p+free_facet_wrap('~_batch',scales='free_y',ncol=facet_n_columns)
        p=p+labs(x=None,y='Value',title='QC metrics violin plot')
    else:
        p=ggplot(frame,aes('value',fill='_outlier',color='_outlier'))+geom_density(alpha=alpha,size=.8,na_rm=True)
        if batch_column is None:p=p+free_facet_wrap('~metric',scales='free',ncol=facet_n_columns)
        else:
            from sctidy._plotnine_compat import free_facet_grid
            p=p+free_facet_grid('metric ~ _batch',scales='free')
        p=p+labs(x='Value',y='Density',title='QC metrics density plot')
    if facet_column is not None:
        # R adds a second facet_wrap, which replaces the branch-specific facet.
        panel_columns=(['metric'] if plot_type=='density' else [])+(['_batch'] if batch_column is not None else [])+['_plot_facet']
        p=p+free_facet_wrap(panel_columns,scales='free',ncol=facet_n_columns)
    return p+scale_fill_manual(values=colors,name='Outlier')+scale_color_manual(values=colors,name='Outlier')+theme_classic()


_CUT_COLOR = '#E64B35'


def _overview_thresholds(thresholds):
    """R seurat_qc_overview_thresholds: None / thresholds table / {metric: (min, max)}
    -> DataFrame(metric, batch, lower, upper) on the raw scale (NaN = no bound)."""
    cols = ['metric', 'batch', 'lower', 'upper']
    if thresholds is None:
        return pd.DataFrame({c: pd.Series(dtype=object if c in ('metric', 'batch') else float) for c in cols})
    if isinstance(thresholds, pd.DataFrame):
        if not {'metric', 'lower', 'upper'} <= set(thresholds):
            raise ValueError('thresholds table needs columns metric, lower and upper')
        batch = thresholds['batch'] if 'batch' in thresholds else pd.Series([None] * len(thresholds))
        return pd.DataFrame({'metric': thresholds['metric'].astype(str).to_numpy(),
                             'batch': [None if pd.isna(b) else str(b) for b in batch],
                             'lower': pd.to_numeric(thresholds['lower']).to_numpy(float),
                             'upper': pd.to_numeric(thresholds['upper']).to_numpy(float)})
    from sctidy.sc_qc_filter import _r_fixed_thresholds
    fixed = _r_fixed_thresholds(thresholds, None)
    return pd.DataFrame({'metric': list(fixed), 'batch': [None] * len(fixed),
                         'lower': [np.nan if lo is None else float(lo) for lo, _ in fixed.values()],
                         'upper': [np.nan if hi is None else float(hi) for _, hi in fixed.values()]})


def _plotted(column, values, log_columns):
    v = np.asarray(values, dtype=float)
    if column in log_columns:
        with np.errstate(invalid='ignore', divide='ignore'):
            return np.log10(v + 1.)
    return v


def _overview_limits(obs, columns, log_columns=(), thresholds=None):
    """R seurat_qc_overview_limits: per-column (min, max) on the plotted scale covering
    the data and the finite thresholds, so before/after figures share their axes."""
    thr = _overview_thresholds(thresholds)
    out = {}
    for column in [c for c in columns if c in obs]:
        sel = thr.metric == column
        v = np.concatenate([obs[column].to_numpy(dtype=float, na_value=np.nan),
                            thr.lower[sel].to_numpy(float), thr.upper[sel].to_numpy(float)])
        v = _plotted(column, v, log_columns)
        v = v[np.isfinite(v)]
        if v.size:
            out[column] = (float(v.min()), float(v.max()))
    return out


def _fmt(v):
    return 'none' if pd.isna(v) else f'{v:.4g}'


@single_threaded
def plot_seurat_qc_overview(data, *, qc_columns=('nFeature_RNA', 'nCount_RNA', 'pct_mt'),
        log_columns=('nFeature_RNA', 'nCount_RNA'), thresholds=None, batch_column=None,
        scatter_x='nCount_RNA', scatter_y='nFeature_RNA', color_column='pct_mt', title=None,
        metric_limits=None, bins=50, point_size=.3, point_alpha=.5):
    """R plot_seurat_qc_overview: QC distributions with cutoffs plus scatters in one figure.

    Top row: one panel per QC metric with a histogram and density curve (one
    density curve per batch with ``batch_column``) and dashed cutoff lines;
    subtitle ``cutoff <lower> to <upper>`` (``per-batch cutoffs`` with several
    rows) and ``outside k of n (p%)`` for the valid cells. Bottom row:
    ``scatter_x`` vs ``scatter_y`` coloured by ``color_column`` (viridis,
    squished to ``metric_limits``), and ``color_column`` vs ``scatter_x``, with
    the cutoff lines. ``log_columns`` are drawn on log10(x + 1), the scale of
    the MAD decision; cutoffs are always given on the raw scale. Read-only.
    plotnine has no ``plot_annotation``: the figure title and cell count are the
    title of the first scatter panel.

    Parameters
    ----------
    data : required
        ``AnnData`` or ``ScTidyObject`` with the QC metrics in ``obs``.
    qc_columns : default ('nFeature_RNA', 'nCount_RNA', 'pct_mt')
        Sequence of unique numeric obs columns, one top-row panel each.
    log_columns : default ('nFeature_RNA', 'nCount_RNA')
        Columns drawn on log10(x + 1).
    thresholds : default None
        ``None`` (no lines), the ``thresholds`` table returned by ``filter_seurat_qc`` /
        ``run_seurat_qc_report``, or ``{metric: (min, max)}`` on the raw scale (``None`` = no
        bound).
    batch_column : default None
        Optional obs column; one density curve (and cutoff line colour) per batch.
    scatter_x : default 'nCount_RNA'
        Numeric obs column for the scatter x axis.
    scatter_y : default 'nFeature_RNA'
        Numeric obs column for the first scatter y axis.
    color_column : default 'pct_mt'
        Numeric obs column colouring the first scatter and the y axis of the second; skipped when
        absent or ``None``.
    title : default None
        Optional figure title (shown with the cell count above the first scatter).
    metric_limits : default None
        Optional ``{column: (min, max)}`` axis ranges on the plotted scale, used to share axes
        between a before and an after figure.
    bins : default 50
        Positive number of histogram bins.
    point_size : default 0.3
        Scatter point size (>= 0).
    point_alpha : default 0.5
        Scatter point transparency in (0, 1].

    Returns
    -------
    plotnine composition (``Stack`` of two rows), sized ``(max(4 * n_metrics + 1, 9), 8)`` inches;
    change it with ``fig & plotnine.theme(figure_size=(w, h))``.

    Examples
    --------
    >>> from sctidy.sc_qc_plotting import plot_seurat_qc_overview
    >>> fig = plot_seurat_qc_overview(adata, thresholds={'pct_mt': (None, 20)}, title='before QC')
    """
    from functools import reduce
    from sctidy.sc_qc_filter import _r_native
    from plotnine import (ggplot, aes, geom_histogram, geom_density, geom_vline, geom_hline,
                          geom_point, coord_cartesian, scale_color_cmap, theme, theme_classic,
                          labs, after_stat)
    from mizani.bounds import squish
    a = _r_native(data)
    if isinstance(qc_columns, str) or not len(qc_columns):
        raise ValueError('qc_columns must be a non-empty sequence of unique names')
    qc_columns = list(_ids(qc_columns, 'qc_columns'))
    if isinstance(log_columns, str):
        log_columns = [log_columns]
    log_columns = list(log_columns)
    size, alpha = _style(point_size, point_alpha)
    if isinstance(bins, (bool, np.bool_)) or not isinstance(bins, (int, float, np.integer, np.floating)) \
            or not np.isfinite(bins) or bins < 1:
        raise ValueError('bins must be one positive number')
    if metric_limits is not None and not isinstance(metric_limits, dict):
        raise ValueError('metric_limits must be None or a dict of (min, max)')
    metric_limits = metric_limits or {}
    if title is not None and not isinstance(title, str):
        raise ValueError('title must be None or one string')
    obs = a.obs
    if color_column is not None and color_column not in obs:
        color_column = None
    needed = list(dict.fromkeys(qc_columns + [scatter_x, scatter_y]
                                + ([color_column] if color_column is not None else [])))
    absent = [c for c in needed + ([batch_column] if batch_column is not None else []) if c not in obs]
    if absent:
        from sctidy._api_utils import check_renamed
        check_renamed(absent)
        raise ValueError(f'The following columns are missing from obs: {", ".join(absent)}')
    for column in needed:
        _numeric(obs[column], column)
    thr = _overview_thresholds(thresholds)
    batch = None
    if batch_column is not None:
        batch = obs[batch_column].astype(str).to_numpy()
        batch_levels = list(pd.unique(batch))

    def axis_label(column):
        return f'log10({column} + 1)' if column in log_columns else column

    def metric_panel(column, legend):
        values = obs[column].to_numpy(dtype=float, na_value=np.nan)
        df = pd.DataFrame({'value': _plotted(column, values, log_columns)})
        th = thr[thr.metric == column].reset_index(drop=True)
        if batch is None:
            p = (ggplot(df, aes('value'))
                 + geom_histogram(aes(y=after_stat('density')), bins=int(bins), fill='#CCCCCC',
                                  color='none', na_rm=True)
                 + geom_density(color='#3C5488', size=.7, na_rm=True))
        else:
            df['batch'] = pd.Categorical(batch, categories=batch_levels)
            p = (ggplot(df, aes('value', color='batch')) + geom_density(size=.7, na_rm=True)
                 + labs(color=batch_column))
        valid = ~np.isnan(values)
        subtitle = f'n = {int(valid.sum())}'
        if len(th):
            outside = np.zeros(len(values), dtype=bool)
            for row in th.itertuples(index=False):
                rows = np.ones(len(values), dtype=bool) if row.batch is None or batch is None \
                    else batch == row.batch
                with np.errstate(invalid='ignore'):
                    out = ((~np.isnan(row.lower) & (values < row.lower))
                           | (~np.isnan(row.upper) & (values > row.upper)))
                outside |= rows & valid & out
            cutoff = (f'cutoff {_fmt(th.lower[0])} to {_fmt(th.upper[0])}' if len(th) == 1
                      else 'per-batch cutoffs')
            n_valid, n_out = int(valid.sum()), int(outside.sum())
            subtitle = (f'{cutoff}\noutside {n_out} of {n_valid} '
                        f'({100. * n_out / n_valid if n_valid else 0.:.1f}%)')
            lines = pd.DataFrame({'x': _plotted(column, np.concatenate([th.lower, th.upper]), log_columns),
                                  'batch': list(th.batch) * 2})
            lines = lines[np.isfinite(lines.x)]
            if len(lines):
                if batch is not None and lines.batch.notna().all():
                    lines['batch'] = pd.Categorical(lines.batch, categories=batch_levels)
                    p = p + geom_vline(lines, aes(xintercept='x', color='batch'), linetype='dashed', size=.6)
                else:
                    p = p + geom_vline(lines, aes(xintercept='x'), color=_CUT_COLOR, linetype='dashed', size=.6)
        if (~valid).any():
            subtitle += f'; missing {int((~valid).sum())}'
        if column in metric_limits:
            p = p + coord_cartesian(xlim=metric_limits[column])
        p = p + theme_classic() + labs(title=column, subtitle=subtitle, x=axis_label(column), y='Density')
        return p if legend else p + theme(legend_position='none')

    def cut_lines(column):
        th = thr[thr.metric == column]
        v = _plotted(column, np.concatenate([th.lower, th.upper]), log_columns)
        return list(pd.unique(v[np.isfinite(v)]))

    def scatter_panel(x, y, colour, header):
        df = pd.DataFrame({'x': _plotted(x, obs[x].to_numpy(dtype=float, na_value=np.nan), log_columns),
                           'y': _plotted(y, obs[y].to_numpy(dtype=float, na_value=np.nan), log_columns)})
        if colour is not None:
            df['colour'] = obs[colour].to_numpy(dtype=float, na_value=np.nan)
        p = ggplot(df, aes('x', 'y'))
        if colour is None:
            p = p + geom_point(size=size, alpha=alpha, color='#4DBBD5', na_rm=True)
        else:
            p = p + geom_point(aes(color='colour'), size=size, alpha=alpha, na_rm=True)
            limits = metric_limits.get(colour) if colour not in log_columns else None
            p = p + scale_color_cmap('viridis', name=colour, limits=limits, oob=squish)
        for v in cut_lines(x):
            p = p + geom_vline(xintercept=v, color=_CUT_COLOR, linetype='dashed', size=.5)
        for v in cut_lines(y):
            p = p + geom_hline(yintercept=v, color=_CUT_COLOR, linetype='dashed', size=.5)
        p = p + coord_cartesian(xlim=metric_limits.get(x), ylim=metric_limits.get(y))
        return p + theme_classic() + labs(x=axis_label(x), y=axis_label(y), title=header)

    last = len(qc_columns) - 1
    top = [metric_panel(c, batch is not None and i == last) for i, c in enumerate(qc_columns)]
    header = f'{title} ({a.n_obs} cells)' if title else f'{a.n_obs} cells'
    bottom = [scatter_panel(scatter_x, scatter_y, color_column, header)]
    if color_column is not None and color_column not in (scatter_x, scatter_y):
        bottom.append(scatter_panel(scatter_x, color_column, None, None))
    fig = reduce(lambda l, r: l | r, top) / reduce(lambda l, r: l | r, bottom)
    # Composition size comes from the plots' theme; override with ``fig & theme(figure_size=...)``.
    return fig & theme(figure_size=(max(4. * len(top) + 1., 9.), 8.))
