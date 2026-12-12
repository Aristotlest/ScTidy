"""Prepare NB dynamic heatmaps and hierarchical modules, then draw with plotnine.

Independent mathematical rewrite of Monocle2 plotting.R (Artistic-2.0).
No automatic significance selection, VST, R objects, input mutation or saving.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.cluster.hierarchy import linkage, leaves_list, cut_tree
from scipy.spatial.distance import squareform
from sctidy.trajectory.monocle2_preprocessing import _ids, _integer, _flag, _number
from sctidy.trajectory.monocle2_branch_metrics import _curves, _basis_predict, _ancestor_anchor
from sctidy.trajectory.monocle2_smooth import fit_monocle2_gene_trends, _design
from sctidy.core._threads import single_threaded
from sctidy.core._boundary import sctidy_io
from sctidy.core.plot_data import _plot_data_decorator as plot_data

__all__ = ['prepare_monocle2_pseudotime_heatmap', 'prepare_monocle2_branched_heatmap',
           'plot_monocle2_heatmap']


def _select_counts(counts, genes, gene_ids, cell_ids):
    if isinstance(counts, pd.DataFrame):
        if gene_ids is not None or cell_ids is not None:
            raise ValueError('DataFrame already supplies IDs')
        available = _ids(counts.index, 'gene IDs')
        _ids(counts.columns, 'cell IDs')
        if not set(genes) <= set(available):
            raise ValueError('unknown requested genes')
        return counts.loc[genes].copy(), None, None
    if sparse.issparse(counts):
        available = _ids(gene_ids, 'gene_ids')
        cells = _ids(cell_ids, 'cell_ids')
        if counts.shape != (len(available), len(cells)) or not set(genes) <= set(available):
            raise ValueError('counts shape/IDs or requested genes disagree')
        # Subset while sparse, BEFORE the fitting layer's per-gene dense conversion.
        return counts.tocsr()[available.get_indexer(genes)].copy(), genes, cells
    raise ValueError('counts must be DataFrame or sparse matrix')


def _prepare(matrix, columns, *, genes, symbols=None, pseudocount=1.,
             scale_min=-3., scale_max=3., cluster_rows=True, n_clusters=6,
             hclust_method='ward', diagnostics=None):
    pc = _number(pseudocount, 'pseudocount')
    if pc <= 0:
        raise ValueError('pseudocount must be positive')
    if (isinstance(scale_min, (bool, np.bool_)) or isinstance(scale_max, (bool, np.bool_))
            or not np.isscalar(scale_min) or not np.isscalar(scale_max)
            or not np.isfinite(scale_min) or not np.isfinite(scale_max) or scale_min >= scale_max):
        raise ValueError('finite scale_min < scale_max required')
    cluster_rows = _flag(cluster_rows, 'cluster_rows')
    n_clusters = _integer(n_clusters, 'n_clusters', 1)
    methods = {'ward': 'ward', 'complete': 'complete', 'average': 'average', 'single': 'single'}
    if hclust_method not in methods:
        raise ValueError('hclust_method must be ward, complete, average, or single')
    if not matrix.index.is_unique or not set(genes) <= set(matrix.index):
        raise ValueError('unique gene IDs and all requested genes required')
    matrix = matrix.loc[genes].copy()
    if symbols is not None:
        if not isinstance(symbols, pd.Series) or not symbols.index.is_unique or not set(genes) <= set(symbols.index):
            raise ValueError('symbols must be a gene-ID indexed Series covering requested genes')
        labels = symbols.reindex(genes).astype(object)
        labels = labels.where(labels.notna(), pd.Series(genes, index=genes))
    else:
        labels = pd.Series(genes, index=genes)
    records, scaled, kept = [], [], []
    transformed = np.log10(matrix.to_numpy(float)+pc)
    for i, gene in enumerate(genes):
        x = matrix.iloc[i].to_numpy(float)
        z = transformed[i]
        reason = None
        if np.isnan(x).all():
            reason = 'all_missing_prediction'
        elif not np.isfinite(x).all() or not np.isfinite(z).all() or np.any(x < 0):
            reason = 'nonfinite_or_negative_prediction'
        elif np.all(x == 0):
            reason = 'all_zero_prediction'
        elif len(z) < 2 or np.ptp(z) <= 1e-12*max(1., float(np.max(np.abs(z)))):
            reason = 'constant_prediction'
        else:
            sd = z.std(ddof=1)
            if not np.isfinite(sd) or sd <= 0:
                reason = 'invalid_row_scale'
            else:
                normalized = np.clip((z-z.mean())/sd, scale_min, scale_max)
                if np.ptp(normalized) == 0:
                    reason = 'constant_after_clip'
                else:
                    kept.append(gene)
                    scaled.append(normalized)
        records.append(dict(gene_id=gene, reason=reason, included=reason is None))
    mat = pd.DataFrame(scaled, index=pd.Index(kept, name='gene_id'), columns=matrix.columns, dtype=float)
    if not kept:
        mat = pd.DataFrame(index=pd.Index([], name='gene_id'), columns=matrix.columns, dtype=float)
    n = len(kept)
    tree = None
    distance = pd.DataFrame(np.zeros((n, n)), index=kept, columns=kept)
    order = np.arange(n)
    modules = np.ones(n, dtype=int) if cluster_rows else np.full(n, np.nan)
    if n > 1:
        corr = np.corrcoef(mat.to_numpy())
        dist = np.clip((1-corr)/2, 0, 1)
        np.fill_diagonal(dist, 0.)
        distance.iloc[:, :] = dist
        if cluster_rows:
            tree = linkage(squareform(dist, checks=False), method=methods[hclust_method])
            order = leaves_list(tree)
            clusters = cut_tree(tree, n_clusters=min(n_clusters, n)).ravel()
            # R cutree numbers clusters by first appearance in ORIGINAL row order.
            mapping = {c: k+1 for k, c in enumerate(dict.fromkeys(clusters))}
            modules = np.array([mapping[c] for c in clusters])
    gene_modules = pd.DataFrame(dict(module=modules, symbol=labels.reindex(kept).to_numpy()), index=mat.index)
    row_order = mat.index[order].tolist()
    ordered = mat.loc[row_order]
    long = ordered.rename_axis('gene_id').reset_index().melt(id_vars='gene_id', var_name='column_id', value_name='value')
    long = long.merge(columns.reset_index(), on='column_id', how='left', validate='many_to_one')
    long['row'] = long.gene_id.map({g: i for i, g in enumerate(row_order)})
    long['column'] = long.column_id.map({c: i for i, c in enumerate(ordered.columns)})
    long['module'] = long.gene_id.map(gene_modules.module)
    diag = {} if diagnostics is None else dict(diagnostics)
    diag.update(normalization='log10(predicted NB mean + pseudocount), sample SD ddof=1, then clip',
                pseudocount=pc, scale_min=float(scale_min), scale_max=float(scale_max),
                row_diagnostics=pd.DataFrame(records).set_index('gene_id'),
                distance='(1-Pearson correlation of clipped rows)/2',
                hclust_method=hclust_method, n_clusters=min(n_clusters, n),
                cluster_rows=cluster_rows, r_strict_equivalence='not_claimed',
                vst='not implemented; no implicit fallback', significance_selection=False)
    return dict(matrix=ordered, smoothed_matrix=matrix, transformed_matrix=pd.DataFrame(
                    transformed, index=matrix.index, columns=matrix.columns),
                long_data=long, gene_modules=gene_modules, row_order=row_order,
                column_metadata=columns.copy(), linkage=tree, row_distance=distance, diagnostics=diag)


@plot_data
@sctidy_io
@single_threaded
def prepare_monocle2_pseudotime_heatmap(source, metadata=None, *, genes,
        size_factors=None, dispersion_function=None, gene_ids=None, cell_ids=None,
        n_grid_points=100, grid=None, df=3, relative_expression=True, count_mode='integer',
        pseudocount=1., scale_min=-3., scale_max=3., cluster_rows=True,
        n_clusters=6, hclust_method='ward', symbols=None):
    """Explicit genes, fitted trend details OR counts + metadata. No p-value filter.

    Counts retain the frozen smooth NB response/hint semantics: round(raw/sf)
    when relative_expression=True, hint from raw-rounded mean; no offsets. Alternatively
    reuse a fit_monocle2_gene_trends result to avoid fitting any models again.

    Parameters
    ----------
    source : required
        Raw genes x cells counts (DataFrame, or sparse with ``gene_ids``/``cell_ids``), or an
        ungrouped ``fit_monocle2_gene_trends`` result (no refitting).
    metadata : default None
        Cell metadata with the pseudotime column (``'Pseudotime'``) when ``source`` is counts; must
        be ``None`` with a fitted result.
    genes : required
        Required keyword. Non-empty list of unique gene IDs, all present.
    size_factors : default None
        Positive barcode-indexed Series; required when fitting from counts.
    dispersion_function : default None
        Callable mapping raw rounded mean to dispersion alpha; required when fitting from counts.
    gene_ids : default None
        Gene IDs for sparse counts.
    cell_ids : default None
        Cell IDs for sparse counts.
    n_grid_points : default 100
        Number of evenly spaced grid points (integer >= 2) when ``grid`` is ``None``.
    grid : default None
        Explicit strictly increasing pseudotime grid within the observed range.
    df : default 3
        Natural-spline degrees of freedom when fitting from counts.
    relative_expression : default True
        When fitting: response ``round(raw/size_factor)`` if true, else ``round(raw)``.
    count_mode : default 'integer'
        When fitting: ``'integer'`` or ``'rounded_reference'``.
    pseudocount : default 1.0
        Positive value added before ``log10``.
    scale_min : default -3.0
        Lower clip for row z-scores (finite, < ``scale_max``).
    scale_max : default 3.0
        Upper clip for row z-scores.
    cluster_rows : default True
        Boolean; if true, cluster rows hierarchically on ``(1 - Pearson r)/2`` and cut into
        modules.
    n_clusters : default 6
        Number of gene modules (integer >= 1, capped at the number of usable genes).
    hclust_method : default 'ward'
        One of ``'ward'`` (Ward, R ``ward.D2``), ``'complete'``, ``'average'``, ``'single'``.
    symbols : default None
        Optional gene-ID-indexed Series of display labels covering the genes; missing labels fall
        back to the ID.

    Returns
    -------
    dict with ``matrix`` (scaled, row-ordered), ``smoothed_matrix``, ``transformed_matrix``,
    ``long_data``, ``gene_modules``, ``row_order``, ``column_metadata``, ``linkage``,
    ``row_distance`` and ``diagnostics`` (including per-gene ``row_diagnostics``). For a user call
    it is a ``sctidy_plot_dict`` or ``sctidy_plot_table`` (see ``sctidy.core.plot_data``) with its
    plot functions as methods.

    Examples
    --------
    >>> from sctidy.trajectory.monocle2_heatmap import prepare_monocle2_pseudotime_heatmap
    >>> heatmap_data = prepare_monocle2_pseudotime_heatmap(counts_df, metadata, genes=['CD34', 'GATA1', 'MPO'], size_factors=size_factors, dispersion_function=dispersion_function)
    """
    genes = list(_ids(genes, 'genes'))
    if not genes:
        raise ValueError('genes must be nonempty')
    n_grid_points = _integer(n_grid_points, 'n_grid_points', 2)
    if isinstance(source, dict) and 'models' in source:
        d = source
        if metadata is not None:
            raise ValueError('metadata not used with fitted details')
    else:
        raw, gids, cids = _select_counts(source, genes, gene_ids, cell_ids)
        d = fit_monocle2_gene_trends(raw, metadata, size_factors=size_factors,
            dispersion_function=dispersion_function, gene_ids=gids, cell_ids=cids,
            df=df, relative_expression=relative_expression, count_mode=count_mode, grid_points=n_grid_points)
    if d['parameters']['group_levels'] != [None]:
        raise ValueError('pseudotime heatmap requires an ungrouped trend fit')
    if not set(genes) <= set(d['models']):
        raise ValueError('unknown requested genes')
    obs = d['observations']
    lo, hi = obs.Pseudotime.min(), obs.Pseudotime.max()
    t = np.linspace(lo, hi, n_grid_points) if grid is None else np.asarray(grid)
    if (t.ndim != 1 or t.dtype.kind not in 'iuf' or len(t) < 2 or not np.isfinite(t).all()
            or np.any(np.diff(t) <= 0) or t[0] < lo or t[-1] > hi):
        raise ValueError('grid must increase within observed pseudotime coverage')
    G = None if d['basis'] is None else _design(_basis_predict(d['basis'], t))
    values = np.full((len(genes), len(t)), np.nan)
    for i, gene in enumerate(genes):
        fit = d['models'][gene]['full']
        y = obs.loc[obs.gene_id == gene, 'response']
        if len(y) and np.all(y == 0):
            values[i] = 0.
        elif G is not None and fit is not None and fit['converged']:
            with np.errstate(over='ignore', under='ignore'):
                values[i] = np.exp(G @ fit['coefficients'])
    ids = pd.Index([f'pt_{i}' for i in range(len(t))], name='column_id')
    matrix = pd.DataFrame(values, index=genes, columns=ids)
    columns = pd.DataFrame(dict(Pseudotime=t, branch='trajectory', region='trajectory'), index=ids)
    return _prepare(matrix, columns, genes=genes, symbols=symbols, pseudocount=pseudocount,
        scale_min=scale_min, scale_max=scale_max, cluster_rows=cluster_rows,
        n_clusters=n_clusters, hclust_method=hclust_method,
        diagnostics=dict(mode='observed', relative_expression=d['parameters']['relative_expression'],
                         count_mode=d['parameters']['count_mode'], units='predicted normalized counts' if d['parameters']['relative_expression'] else 'predicted raw counts',
                         fit_diagnostics=d['diagnostics']))


@plot_data
@sctidy_io
@single_threaded
def prepare_monocle2_branched_heatmap(source, *, genes, dispersion_function=None,
        n_grid_points=100, grid=None, mode='observed', branches=None, ancestor_anchor=None,
        pseudocount=1., scale_min=-3., scale_max=3., cluster_rows=True,
        n_clusters=6, hclust_method='ward', symbols=None):
    """Source layout: A reversed (tip -> ancestor), then B (ancestor -> tip).

    Shared progenitor curves are retained on BOTH sides, as in the actual source
    matrix; not averaged into an invented common curve. Region labels use true
    PT <= model-time ancestor anchor, correcting source floor/index assumptions.
    Dataset input subsets genes before fitting; BEAM details can be reused.

    Parameters
    ----------
    source : required
        ``run_monocle2_branch_test`` result or its details, a long prediction table, or a branch
        dataset (genes are subset before fitting).
    genes : required
        Required keyword. Non-empty list of unique gene IDs, all present.
    dispersion_function : default None
        Needed only when ``source`` is a branch dataset.
    n_grid_points : default 100
        Number of grid points per branch (integer >= 2) when ``grid`` is ``None``.
    grid : default None
        Explicit strictly increasing pseudotime grid.
    mode : default 'observed'
        ``'observed'`` (common coverage) or ``'reference'`` (0 to maximum pseudotime with
        extrapolation), as in ``calculate_monocle2_abcs``.
    branches : default None
        Order of the two branch labels ``[A, B]``.
    ancestor_anchor : default None
        Pseudotime boundary of the pre-branch region; ``None`` derives it from a branch dataset
        ``source``.
    pseudocount : default 1.0
        Positive value added before ``log10``.
    scale_min : default -3.0
        Lower clip for row z-scores.
    scale_max : default 3.0
        Upper clip for row z-scores.
    cluster_rows : default True
        Boolean; cluster rows into modules.
    n_clusters : default 6
        Number of gene modules (integer >= 1).
    hclust_method : default 'ward'
        One of ``'ward'`` (Ward, R ``ward.D2``), ``'complete'``, ``'average'``, ``'single'``.
    symbols : default None
        Optional gene-ID-indexed Series of display labels.

    Returns
    -------
    dict with the same keys as ``prepare_monocle2_pseudotime_heatmap``; ``column_metadata`` holds
    ``Pseudotime``, ``branch`` and ``region``. For a user call it is a ``sctidy_plot_dict`` or
    ``sctidy_plot_table`` (see ``sctidy.core.plot_data``) with its plot functions as methods.

    Examples
    --------
    >>> from sctidy.trajectory.monocle2_heatmap import prepare_monocle2_branched_heatmap
    >>> branched_heatmap = prepare_monocle2_branched_heatmap(beam_result, genes=['CD34', 'GATA1', 'MPO'], n_clusters=3)
    """
    genes = list(_ids(genes, 'genes'))
    if not genes:
        raise ValueError('genes must be nonempty')
    original = source
    if isinstance(source, dict) and 'counts' in source and 'metadata' in source:
        available = pd.Index(source['gene_ids'])
        if not set(genes) <= set(available):
            raise ValueError('unknown requested genes')
        source = dict(source)
        source['counts'] = source['counts'][available.get_indexer(genes)].copy()
        source['gene_ids'] = pd.Index(genes)
    a, b, diag = _curves(source, num=n_grid_points, grid=grid, mode=mode, branches=branches,
                         dispersion_function=dispersion_function)
    if not set(genes) <= set(a.index):
        raise ValueError('unknown requested genes')
    anchor = _ancestor_anchor(original) if ancestor_anchor is None else _number(ancestor_anchor, 'ancestor_anchor')
    labels = diag['branches']
    times = np.r_[a.columns.to_numpy(float)[::-1], b.columns.to_numpy(float)]
    branch = [labels[0]]*a.shape[1]+[labels[1]]*b.shape[1]
    ids = pd.Index([f'branch_{i}' for i in range(len(times))], name='column_id')
    matrix = pd.DataFrame(np.c_[a.loc[genes].to_numpy()[:, ::-1], b.loc[genes].to_numpy()],
                          index=genes, columns=ids)
    columns = pd.DataFrame(dict(Pseudotime=times, branch=branch,
        region=np.where(times <= anchor, 'Pre-branch', branch)), index=ids)
    diag.update(ancestor_anchor=anchor, layout='reversed A + forward B; duplicated progenitor region',
                ancestor_label='actual model PT <= anchor; source floor/index annotation corrected')
    return _prepare(matrix, columns, genes=genes, symbols=symbols, pseudocount=pseudocount,
        scale_min=scale_min, scale_max=scale_max, cluster_rows=cluster_rows,
        n_clusters=n_clusters, hclust_method=hclust_method, diagnostics=diag)


@single_threaded
def plot_monocle2_heatmap(prepared, *, show_gene_names=True):
    """Render prepared values with geom_tile, real branch/PT ticks and module gaps.

    Parameters
    ----------
    prepared : required
        Result of ``prepare_monocle2_pseudotime_heatmap`` or ``prepare_monocle2_branched_heatmap``.
    show_gene_names : default True
        Boolean; if true, label rows with gene symbols.

    Returns
    -------
    plotnine ``ggplot`` object.

    Examples
    --------
    >>> from sctidy.trajectory.monocle2_heatmap import plot_monocle2_heatmap
    >>> fig = plot_monocle2_heatmap(heatmap_data, show_gene_names=True)
    """
    from plotnine import (ggplot, aes, geom_tile, geom_hline, geom_vline,
        scale_fill_gradient2, scale_x_continuous, scale_y_continuous,
        labs, theme_minimal, theme, element_text)
    show_gene_names = _flag(show_gene_names, 'show_gene_names')
    data = prepared['long_data']
    if data.empty:
        raise ValueError('no usable genes to plot; inspect row_diagnostics')
    cm = prepared['column_metadata']
    order = prepared['row_order']
    gm = prepared['gene_modules'].loc[order]
    p = (ggplot(data, aes('column', 'row', fill='value')) + geom_tile()
         + scale_fill_gradient2(low='#2166ac', mid='white', high='#b2182b', midpoint=0)
         + scale_y_continuous(breaks=list(range(len(order))) if show_gene_names else [],
                              labels=gm.symbol.astype(str).tolist() if show_gene_names else [])
         + labs(x='Branch / pseudotime (arrows follow matrix order)', y='Gene / hierarchical modules', fill='Row z-score')
         + theme_minimal() + theme(axis_text_x=element_text(rotation=45, ha='right')))
    breaks, labels = [], []
    starts = np.r_[0, np.flatnonzero(cm.branch.to_numpy()[1:] != cm.branch.to_numpy()[:-1])+1]
    ends = np.r_[starts[1:]-1, len(cm)-1]
    for start, end in zip(starts, ends):
        for i in dict.fromkeys([int(start), int((start+end)//2), int(end)]):
            breaks.append(i)
            labels.append(f'{cm.iloc[i].region}\n{cm.iloc[i].branch}: {cm.iloc[i].Pseudotime:.3g}')
    p += scale_x_continuous(breaks=breaks, labels=labels)
    modules = gm.module.to_numpy()
    bounds = np.flatnonzero(modules[1:] != modules[:-1])+.5
    if prepared['diagnostics']['cluster_rows'] and len(bounds):
        p += geom_hline(yintercept=bounds.tolist(), color='black', size=.6)
    regions = cm.region.to_numpy()
    vbounds = np.flatnonzero((regions[1:] != regions[:-1]) | (cm.branch.to_numpy()[1:] != cm.branch.to_numpy()[:-1]))+.5
    if len(vbounds):
        p += geom_vline(xintercept=vbounds.tolist(), color='grey', size=.4)
    return p
