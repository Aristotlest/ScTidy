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
