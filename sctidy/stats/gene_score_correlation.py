"""Two-signature scoring and descriptive cell/sample correlations; no file writes."""
from collections.abc import Mapping
import warnings

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from sctidy._utils.tidy_table import _copy_metadata
from sctidy._utils.paths import SKIP_PACKAGE_FRAMES
from sctidy.core._threads import single_threaded
from sctidy._r.stats import r_mean
from sctidy.core._boundary import sctidy_io
from sctidy.core.plot_data import _plot_data_decorator as plot_data

_RESERVED = {'cell_id', 'n_cells', 'n_samples', 'correlation', 'r_squared', 'p_value', 'reason'}


def _options(frame, score_names, group_column, sample_column, correlation_method):
    if not isinstance(frame, pd.DataFrame) or not frame.columns.is_unique:
        raise ValueError('metadata/scores must be a DataFrame with unique columns')
    if isinstance(score_names, (str, bytes, Mapping)):
        raise ValueError('score_names must contain two distinct nonempty names')
    names = list(score_names)
    if len(names) != 2 or any(not isinstance(s, str) or not s.strip() or s != s.strip() for s in names) or names[0] == names[1]:
        raise ValueError('score_names must contain two distinct nonempty names without surrounding whitespace')
    if set(names) & _RESERVED:
        raise ValueError('score_names collide with reserved output columns')
    if correlation_method not in ('spearman', 'pearson'):
        raise ValueError("correlation_method must be 'spearman' or 'pearson'")
    for column in (group_column, sample_column):
        if column is None:
            continue
        if not isinstance(column, str) or column not in frame:
            raise ValueError('groupby/sample_column must name existing metadata columns')
        if column in _RESERVED or column in names:
            raise ValueError('group/sample names collide with score or reserved output columns')
        try:
            for value in frame[column].dropna():
                hash(value)
        except TypeError as exc:
            raise ValueError('group/sample metadata must contain scalar hashable labels') from exc
    if group_column is not None and group_column == sample_column:
        raise ValueError('groupby and sample_column must be different')
    return names, [] if group_column is None else [group_column]


def _facet(frame, facet_column, names):
    """R facet_column: validated categorical labels with R factor levels."""
    from sctidy._utils.facets import _facet_labels, _facet_levels
    labels, categories = _facet_labels(frame, facet_column)
    if facet_column in _RESERVED or facet_column in names:
        raise ValueError('facet_column collides with score or reserved output columns')
    return pd.Categorical(labels.to_numpy(), categories=_facet_levels(categories, labels))


def _set_facet(table, facet_column, dtype):
    if table is not None and facet_column in table:
        table[facet_column] = pd.Categorical(table[facet_column].astype(object), dtype=dtype)


def _r_order(table, source, columns):
    """R split(interaction(match(x, unique(x)), lex.order=TRUE)) row order:
    nested by each column's first appearance among complete source rows."""
    src = source.loc[source[columns].notna().all(axis=1), columns]
    ranks = []
    for column in columns:
        order = {v: i for i, v in enumerate(pd.unique(src[column].astype(object)))}
        ranks.append(table[column].astype(object).map(order).to_numpy(dtype=float))
    return table.iloc[np.lexsort(ranks[::-1])].reset_index(drop=True) if len(table) else table


def _groups(frame, columns):
    if not columns:
        yield (), frame
    else:
        yield from frame.groupby(columns, observed=True, sort=False, dropna=True)


def _correlation(frame, grouping, names, method, count_name):
    rows = []
    for key, part in _groups(frame, grouping):
        key = key if isinstance(key, tuple) else (key,)
        values = part[names].to_numpy(dtype=float, na_value=np.nan)
        values = values[np.isfinite(values).all(axis=1)]
        n = len(values)
        reason = 'fewer_than_3_complete_pairs' if n < 3 else (
            'constant_score' if any(np.ptp(values[:, j]) == 0 for j in (0, 1)) else None)
        r = p = r_squared = np.nan
        if reason is None:
            pearson = pearsonr(values[:, 0], values[:, 1])
            test = spearmanr(values[:, 0], values[:, 1]) if method == 'spearman' else pearson
            r, p, r_squared = float(test.statistic), float(test.pvalue), float(pearson.statistic**2)
        rows.append(dict(zip(grouping, key)) | {count_name: n, 'correlation': r,
                     'r_squared': r_squared, 'p_value': p, 'reason': reason})
    out = pd.DataFrame(rows, columns=grouping + [count_name, 'correlation', 'r_squared', 'p_value', 'reason'])
    out[count_name] = out[count_name].astype('int64')
    for column in ['correlation', 'r_squared', 'p_value']:
        out[column] = out[column].astype(float)
    return out


@plot_data
@sctidy_io
@single_threaded
def correlate_gene_scores(cell_scores, *, score_names=('score1', 'score2'), groupby=None,
                          sample_column=None, correlation_method='spearman', facet_column=None):
    """Correlate two existing score columns, retaining all cells and metadata.

    Requires a unique nonmissing string cell_id column. Only finite complete
    pairs enter correlations and sample means; zero is valid. Groups with <3
    pairs or a constant score return NA with a reason. Cell p-values are nominal,
    not biological-replicate evidence. Sample correlations weight sample means
    equally; sample identifiers must correspond to independent biological units
    for ordinary inferential interpretation. No covariate or repeated-measures
    adjustment is performed. Spearman p uses the asymptotic t approximation.

    ``facet_column`` (R) names one categorical metadata column that joins the
    grouping (R ``unique(c(groupby, facet_column))``): correlations and
    sample means are computed separately within each group x facet cell. The
    returned facet column is categorical with R factor levels.

    Parameters
    ----------
    cell_scores : required
        ``DataFrame`` with unique columns, a unique non-missing string ``cell_id`` column and both
        score columns (real numeric).
    score_names : default ('score1', 'score2')
        Two distinct non-empty column names of the scores to correlate; must not collide with
        reserved output names.
    groupby : default None
        Optional metadata column; correlations are computed within each group.
    sample_column : default None
        Optional metadata column with sample IDs; adds per-sample means and their correlation. Must
        differ from ``groupby``.
    correlation_method : default 'spearman'
        ``'spearman'`` or ``'pearson'``; ``r_squared`` is always the squared Pearson correlation.
    facet_column : default None
        Optional categorical metadata column joined to the grouping (R ``unique(c(groupby,
        facet_column))``); returned as categorical with R factor levels.

    Returns
    -------
    ``dict`` with ``'cell_scores'`` (copy of the input), ``'correlation'`` (per group: ``n_cells``,
    ``correlation``, ``r_squared``, ``p_value``, ``reason``), ``'sample_scores'`` and
    ``'sample_correlation'`` (``None`` without ``sample_column``) and ``'parameters'``. For a user
    call it is a ``sctidy_plot_dict`` or ``sctidy_plot_table`` (see ``sctidy.core.plot_data``)
    drawn with ``.plot_gene_score_correlation()``.

    Examples
    --------
    >>> from sctidy.stats.gene_score_correlation import correlate_gene_scores
    >>> correlation = correlate_gene_scores(cell_scores, score_names=('Tcell_UCell', 'Bcell_UCell'), groupby='celltype')
    """
    names, groups = _options(cell_scores, score_names, groupby, sample_column, correlation_method)
    facet = None if facet_column is None else _facet(cell_scores, facet_column, names)
    grouping = groups if facet is None else list(dict.fromkeys(groups + [facet_column]))
    if 'cell_id' not in cell_scores and 'barcode' in cell_scores:
        from sctidy.core._api_utils import RenamedColumnError
        raise RenamedColumnError("'barcode' was renamed to 'cell_id' (cell_scores column)")
    if not set(names + ['cell_id']) <= set(cell_scores):
        raise ValueError('cell_scores must contain cell_id and both score columns')
    ids = cell_scores['cell_id']
    if ids.duplicated().any() or any(not isinstance(x, str) or not x.strip() for x in ids):
        raise ValueError('cell_id must contain unique nonmissing string IDs')
    for name in names:
        dtype = cell_scores[name].dtype
        if not pd.api.types.is_numeric_dtype(dtype) or pd.api.types.is_bool_dtype(dtype) or pd.api.types.is_complex_dtype(dtype):
            raise ValueError('score columns must be real numeric, not boolean')
    cells = _copy_metadata(cell_scores)
    if facet is not None:
        cells[facet_column] = pd.Categorical(facet, dtype=facet.dtype)
    for column in dict.fromkeys(groups + ([] if sample_column is None else [sample_column])):
        if cells[column].isna().any():
            warnings.warn(f"Missing {column!r} retained in cell_scores, excluded from corresponding grouped summaries", UserWarning, skip_file_prefixes=SKIP_PACKAGE_FRAMES)
    correlation = _correlation(cells, grouping, names, correlation_method, 'n_cells')
    if facet is not None:
        correlation = _r_order(correlation, cells, grouping)
    samples = sample_correlation = None
    if sample_column is not None:
        columns = list(dict.fromkeys(grouping + [sample_column]))
        rows = []
        for key, part in _groups(cells, columns):
            key = key if isinstance(key, tuple) else (key,)
            values = part[names].to_numpy(dtype=float, na_value=np.nan)
            values = values[np.isfinite(values).all(axis=1)]
            means = [r_mean(values[:, j]) for j in (0, 1)] if len(values) else [np.nan, np.nan]
            rows.append(dict(zip(columns, key)) | {'n_cells': len(values)} | dict(zip(names, means)))
        samples = pd.DataFrame(rows, columns=columns + ['n_cells'] + names)
        samples['n_cells'] = samples['n_cells'].astype('int64')
        for name in names:
            samples[name] = samples[name].astype(float)
        # R nests sample rows by first appearance of each grouping column in turn.
        samples = _r_order(samples, cells, columns)
        sample_correlation = _correlation(samples, grouping, names, correlation_method, 'n_samples')
        if facet is not None:
            sample_correlation = _r_order(sample_correlation, samples, grouping)
    parameters = {'score_names': names, 'groupby': groupby,
                  'sample_column': sample_column, 'correlation_method': correlation_method}
    if facet is not None:
        for table in (correlation, samples, sample_correlation):
            _set_facet(table, facet_column, facet.dtype)
        parameters['facet_column'] = facet_column
    return {'cell_scores': cells, 'correlation': correlation, 'sample_scores': samples,
            'sample_correlation': sample_correlation, 'parameters': parameters}


def _genes(values, name):
    if isinstance(values, (str, bytes, Mapping, pd.DataFrame)):
        raise ValueError(f'{name} must be a nonempty unsigned gene sequence')
    values = list(values)
    if not values or any(not isinstance(g, str) or not g.strip() or g != g.strip() or g.endswith(('+', '-')) for g in values):
        raise ValueError(f'{name} must contain nonempty unsigned gene IDs without surrounding whitespace')
    return list(dict.fromkeys(values))


@plot_data
@sctidy_io
@single_threaded
def calculate_gene_score_correlation(data, gene_vec1, gene_vec2, *, score_names=('score1', 'score2'),
                                     source='X', groupby=None, sample_column=None,
                                     correlation_method='spearman', max_rank=1500, facet_column=None):
    """Score two unsigned gene sets once using existing official pyUCell adapter.

    AnnData or sctidy_object input is not modified. Source is explicit X/raw/layer:
    selection, not a Seurat assay. Missing genes are excluded; overlap is reported
    and warned. No R runtime, new ranking algorithm or automatic plots/files.
    ``facet_column`` joins the correlation grouping (see correlate_gene_scores).

    Parameters
    ----------
    data : required
        AnnData or ``sctidy_object`` (in memory); ``obs`` must not contain ``cell_id`` or the score
        names.
    gene_vec1 : required
        Non-empty sequence of unsigned gene IDs for the first score (duplicates removed).
    gene_vec2 : required
        Non-empty sequence of unsigned gene IDs for the second score.
    score_names : default ('score1', 'score2')
        Names of the two score columns.
    source : default 'X'
        ``'X'``, ``'raw'`` or ``'layer:<key>'`` expression used for UCell (needs at least two
        genes).
    groupby : default None
        Passed to ``correlate_gene_scores``.
    sample_column : default None
        Passed to ``correlate_gene_scores``.
    correlation_method : default 'spearman'
        ``'spearman'`` or ``'pearson'``.
    max_rank : default 1500
        Positive integer UCell maximum rank; capped at the number of source genes.
    facet_column : default None
        Passed to ``correlate_gene_scores``.

    Returns
    -------
    ``dict`` as from ``correlate_gene_scores``, plus ``'gene_sets'`` (``requested``, ``used``,
    ``missing``, ``overlap``); ``'parameters'`` also records source and ranks. For a user call it
    is a ``sctidy_plot_dict`` or ``sctidy_plot_table`` (see ``sctidy.core.plot_data``) drawn with
    ``.plot_gene_score_correlation()``.

    Examples
    --------
    >>> from sctidy.stats.gene_score_correlation import calculate_gene_score_correlation
    >>> correlation = calculate_gene_score_correlation(adata, ['CD3E', 'CD3D', 'CD2'], ['MS4A1', 'CD79A', 'CD19'], source='layer:lognorm', groupby='celltype', sample_column='sample')
    """
    import anndata as ad
    from sctidy.core.tidy_object import sctidy_object
    from sctidy.core.single_cell import _validate, get_expression
    from sctidy.pp.ucell_scoring import add_ucell_score
    from sctidy._utils.checks import _positive_integral as _positive_int

    a = data.adata if isinstance(data, sctidy_object) else data
    _validate(a)
    if a.isbacked:
        raise ValueError('backed AnnData unsupported; call to_memory() explicitly')
    names, _ = _options(a.obs, score_names, groupby, sample_column, correlation_method)
    if facet_column is not None:
        _facet(a.obs, facet_column, names)
    if 'cell_id' in a.obs or any(name in a.obs for name in names):
        raise ValueError('output names collide with existing metadata; change score_names or metadata')
    max_rank = _positive_int(max_rank, 'max_rank')
    requested = [_genes(gene_vec1, 'gene_vec1'), _genes(gene_vec2, 'gene_vec2')]
    expression = get_expression(a, source=source, copy=False)
    if expression.matrix.shape[1] < 2 or not a.n_obs:
        raise ValueError('selected source needs at least two genes and one cell')
    available = set(expression.feature_ids)
    used = [[g for g in genes if g in available] for genes in requested]
    missing = [[g for g in genes if g not in available] for genes in requested]
    for name, found, absent in zip(names, used, missing):
        if not found:
            raise ValueError(f'{name!r} has no genes present in selected source')
        if absent:
            warnings.warn(f'{name!r}: missing genes excluded: {absent}', UserWarning, skip_file_prefixes=SKIP_PACKAGE_FRAMES)
    overlap = [g for g in used[0] if g in set(used[1])]
    if overlap:
        warnings.warn(f'Gene sets overlap; shared genes can inflate correlation: {overlap}', UserWarning, skip_file_prefixes=SKIP_PACKAGE_FRAMES)
    effective_rank = min(max_rank, expression.matrix.shape[1])
    # Lightweight work object; the existing adapter isolates the expression before
    # backend execution. Do not duplicate the original layers, raw, obsm or uns.
    work = ad.AnnData(X=expression.matrix, obs=_copy_metadata(a.obs),
                      var=pd.DataFrame(index=expression.feature_ids.copy()))
    work = add_ucell_score(work, signatures=dict(zip(names, used)), source='X', max_rank=effective_rank,
                           missing_genes='skip', suffix='', n_jobs=1, inplace=True)
    cells = _copy_metadata(work.obs)
    cells.insert(0, 'cell_id', a.obs_names.to_numpy(copy=True))
    result = correlate_gene_scores(cells, score_names=names, groupby=groupby,
                                   sample_column=sample_column, correlation_method=correlation_method,
                                   facet_column=facet_column)
    result['gene_sets'] = {'requested': dict(zip(names, requested)), 'used': dict(zip(names, used)),
                           'missing': dict(zip(names, missing)), 'overlap': overlap}
    result['parameters'].update(source=source, max_rank=max_rank, effective_max_rank=effective_rank,
                                 backend='pyucell', missing_genes='skip', ties_method='average')
    return result
