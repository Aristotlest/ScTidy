"""Thin, validated adapter around the official pyUCell CPU backend."""
from collections.abc import Mapping
import numbers
import warnings

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

from sctidy.single_cell import _copy_metadata, _detach_target_metadata, _validate, get_expression
from sctidy._threads import require_single_thread, single_threaded
from sctidy._boundary import sctidy_io


def _object(data, inplace):
    from sctidy.sc_tidy_object import ScTidyObject
    if type(inplace) is not bool:
        raise TypeError('inplace must be Python bool')
    wrapped = isinstance(data, ScTidyObject)
    a = data.adata if wrapped else data
    if not isinstance(a, ad.AnnData):
        raise TypeError('data must be AnnData or ScTidyObject')
    _validate(a)
    if a.isbacked:
        raise ValueError('backed writes rejected; explicitly call to_memory() first')
    if inplace and a.is_view:
        raise ValueError('view inplace writes rejected')
    return a, wrapped


def _positive_int(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Integral) or value < 1:
        raise ValueError(f'{name} must be a positive integer')
    return int(value)


def _signatures(signatures):
    if not isinstance(signatures, Mapping) or not signatures:
        raise TypeError('signatures must be a non-empty mapping')
    parsed = {}
    for name, genes in signatures.items():
        if not isinstance(name, str) or not name:
            raise ValueError('signature names must be nonempty strings')
        if isinstance(genes, (str, bytes, Mapping, pd.DataFrame)):
            raise TypeError(f'signature {name!r} must contain a gene sequence')
        try:
            genes = list(genes)
        except TypeError as exc:
            raise TypeError(f'signature {name!r} must contain a gene sequence') from exc
        if not genes:
            raise ValueError(f'signature {name!r} cannot be empty')
        pos, neg, pos_ids, neg_ids, seen = [], [], [], [], {'pos': set(), 'neg': set()}
        for raw in genes:
            if not isinstance(raw, str) or not raw.strip() or raw != raw.strip():
                raise ValueError(f'signature {name!r} genes must be nonempty strings without surrounding whitespace')
            gene = raw
            side = 'pos'
            if gene.endswith('+') or gene.endswith('-'):
                side = 'pos' if gene.endswith('+') else 'neg'
                gene = gene[:-1]
                if not gene:
                    raise ValueError(f'signature {name!r} contains an empty parsed gene')
            if gene in seen[side]:
                raise ValueError(f'signature {name!r} repeats parsed {side} gene {gene!r}')
            if gene in seen['pos' if side == 'neg' else 'neg']:
                raise ValueError(f'signature {name!r} has positive/negative conflict for {gene!r}')
            seen[side].add(gene)
            (pos if side == 'pos' else neg).append(raw)
            (pos_ids if side == 'pos' else neg_ids).append(gene)
        parsed[name] = (pos, neg, pos_ids, neg_ids)
    return parsed


def _finite_nonnegative(matrix):
    values = matrix.data if sparse.issparse(matrix) else np.asarray(matrix)
    if np.issubdtype(values.dtype, np.complexfloating) or not np.issubdtype(values.dtype, np.number) or not np.isfinite(values).all() or (values < 0).any():
        raise ValueError('selected expression matrix must contain only finite, nonnegative real values')


def _rank_record(record, feature_ids, obs_ids, max_rank, ties_method, source):
    """Validate the portable official genes-by-cells rank record without reordering."""
    fields = {'matrix', 'feature_ids', 'obs_ids', 'max_rank', 'ties_method',
              'source', 'schema_version'}
    if not isinstance(record, dict) or set(record) != fields:
        raise ValueError('ranks must be a record with exactly the documented fields')
    for name, expected in (('schema_version', 1), ('max_rank', max_rank)):
        value = record[name]
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Integral) or value != expected:
            raise ValueError(f'ranks {name} does not match requested parameters')
    for name, expected in (('ties_method', ties_method), ('source', source)):
        if not isinstance(record[name], str) or record[name] != expected:
            raise ValueError(f'ranks {name} does not match requested parameters')
    for name, expected in (('feature_ids', feature_ids), ('obs_ids', obs_ids)):
        ids = np.asarray(record[name], dtype=object)
        if ids.ndim != 1 or any(not isinstance(v, str) or not v.strip() for v in ids):
            raise ValueError(f'ranks {name} must contain nonempty string IDs')
        index = pd.Index(ids)
        if index.has_duplicates or not index.equals(pd.Index(expected)):
            raise ValueError(f'ranks {name} must match selected axis exactly in order')
    matrix = record['matrix']
    if not sparse.isspmatrix_csr(matrix):
        raise ValueError('ranks matrix must be a genes-by-cells CSR matrix')
    if matrix.shape != (len(feature_ids), len(obs_ids)):
        raise ValueError('ranks matrix shape must be genes by cells')
    # Reject malformed/duplicate sparse entries rather than silently repairing them.
    matrix.check_format(full_check=True)
    if not matrix.has_canonical_format:
        raise ValueError('ranks matrix must have canonical CSR storage')
    _finite_nonnegative(matrix)
    values = matrix.data
    # Official CPU ranks nonzero expression only, retaining ranks <= max_rank.
    # Zero (including explicit sparse zeros) denotes an unranked/dropped gene.
    if ((values != 0) & ((values < 1) | (values > min(max_rank, len(feature_ids))))).any():
        raise ValueError('ranks values must be zero or between 1 and min(max_rank, n_features)')
    return matrix


@single_threaded
def add_ucell_score(data, *, signatures, source='X', max_rank=1500,
                    ties_method='average', missing_genes='impute', chunk_size=500,
                    w_neg=1.0, suffix='_UCell', n_jobs=1, overwrite=True,
                    inplace=False, store_ranks=False, ranks=None):
    """Add official pyUCell scores from an explicitly selected expression source.

    The adapter uses a pinned upstream pyUCell 0.8.0 CPU-derived vendored path
    (`device='cpu'`, `n_jobs=1` by default), not the external package at runtime.
    Negative-only or negative-dominated scores are clipped at zero
    by the upstream implementation; this function does not claim signed output.

    Parameters
    ----------
    data : AnnData or ScTidyObject
        Cells by genes; only finite nonnegative expression is accepted.
    signatures : mapping
        Nonempty module-name to gene-sequence mapping. For R's single ``genes``
        vector plus ``signature_name``, pass ``{signature_name: genes}``.
        Trailing +/- marks positive/negative genes. Duplicate parsed genes,
        conflicting signs and surrounding whitespace are rejected, not cleaned.
    source : str, default 'X'
        Explicit 'X', 'raw', or 'layer:<key>'; R's ``layer='counts'`` corresponds
        to ``source='layer:counts'`` only when that layer exists. No assay guess.
    max_rank : int, default 1500
        Maximum rank passed to pyUCell; must give a valid signature denominator.
    ties_method : str, default 'average'
        Backend tie handling: average, min, max, dense, or ordinal.
    missing_genes : {'impute', 'skip'}, default 'impute'
        Backend missing-gene policy; partially missing signatures warn, while
        signatures with no genes in the selected source are rejected.
    chunk_size : int, default 500
        Cells per backend chunk. Deliberately retains Python's default (R: 100).
    w_neg : float, default 1.0
        Negative-signature weight; corresponds to R's ``negative_weight``.
    suffix : str, default '_UCell'
        Appended to each module name for the output obs column.
    n_jobs : int, default 1
        CPU worker count; corresponds to R's ``core_count``; only 1 is
        supported in this release.
    overwrite : bool, default True
        Refresh only requested score columns, matching the current R default.
        False rejects collisions before computation.
    inplace : bool, default False
        Modify input only when True; independent of overwrite permission.
    store_ranks : bool, default False
        Store an official rank record in uns['ucell_ranks']; requires n_jobs=1.
    ranks : dict, optional
        Explicit previously stored record, strictly matched to axes/parameters.
        Requires n_jobs=1. The caller is responsible for expression identity.

    Returns
    -------
    AnnData or ScTidyObject
        Same supported type as input, with score columns in obs. Returns a copy
        by default, or the original data when inplace=True; never returns None.

    Notes
    -----
    With store_ranks=True, store an h5ad-compatible record in uns['ucell_ranks']:
    matrix (official genes-by-cells CSR), feature_ids, obs_ids, max_rank,
    ties_method, source, schema_version=1. Never stored in cells-by-genes layers.
    Pass ranks=record explicitly to reuse; existing uns is not reused implicitly.
    IDs/order and ranking parameters must match exactly; no automatic reordering.
    Records do not authenticate expression values; callers must ensure that the
    same original data are reused. Zero denotes unranked/dropped genes; fractional
    average ties are valid. overwrite also controls rank-storage collisions.
    Rank paths require n_jobs=1; chunk_size controls cell blocks for official
    ranking and scoring (only scoring when reusing). No custom ranking/statistic.
    Use score_ucell_bulk for labelled bulk tables. R assay, bpparam and force_gc
    and GPU are not implemented; this is not full R UCell equivalence.

    Examples
    --------
    >>> from sctidy.ucell_scoring import add_ucell_score
    >>> adata = add_ucell_score(adata, signatures={'Tcell': ['CD3E', 'CD3D', 'CD2'], 'Bcell': ['MS4A1', 'CD79A', 'CD19']}, source='layer:counts')
    """
    from sctidy.sc_tidy_object import ScTidyObject
    from sctidy._vendor import pyucell

    if type(store_ranks) is not bool:
        raise TypeError('store_ranks must be Python bool')
    if type(overwrite) is not bool:
        raise TypeError('overwrite must be Python bool')
    if not isinstance(source, str) or not (source == 'X' or source == 'raw' or source.startswith('layer:')):
        raise ValueError("source must be 'X', an existing 'layer:<key>', or 'raw'")
    max_rank = _positive_int(max_rank, 'max_rank')
    chunk_size = _positive_int(chunk_size, 'chunk_size')
    n_jobs = require_single_thread(n_jobs, 'n_jobs')
    if isinstance(w_neg, (bool, np.bool_)) or not isinstance(w_neg, numbers.Real) or not np.isfinite(w_neg) or w_neg < 0:
        raise ValueError('w_neg must be a finite nonnegative real')
    if not isinstance(ties_method, str) or ties_method not in ('average', 'min', 'max', 'dense', 'ordinal'):
        raise ValueError("ties_method must be one of 'average', 'min', 'max', 'dense', or 'ordinal'")
    if missing_genes not in ('impute', 'skip'):
        raise ValueError("missing_genes must be 'impute' or 'skip'")
    if not isinstance(suffix, str):
        raise TypeError('suffix must be a string')
    parsed = _signatures(signatures)
    a, wrapped = _object(data, inplace)
    expression = get_expression(a, source=source, copy=False)
    _finite_nonnegative(expression.matrix)
    genes = set(expression.feature_ids)
    backend_signatures = {}
    output_names = []
    for name, (pos, neg, pos_ids, neg_ids) in parsed.items():
        present = [g for g in pos_ids + neg_ids if g in genes]
        if not present:
            raise ValueError(f'signature {name!r} has no genes present in selected source')
        for label, values in (('positive', pos_ids), ('negative', neg_ids)):
            effective = len(values) if missing_genes == 'impute' else sum(g in genes for g in values)
            if effective and max_rank <= (effective + 1) / 2:
                raise ValueError(f'{name!r} {label} set size and max_rank give an invalid U statistic denominator')
        if len(present) < len(pos_ids) + len(neg_ids):
            warnings.warn(f'signature {name!r} contains genes absent from selected source; missing_genes={missing_genes!r}', UserWarning)
        backend_signatures[name] = pos + neg
        output_names.append(name + suffix)
    if len(set(output_names)) != len(output_names):
        raise ValueError('signature names plus suffix produce duplicate output columns')
    if not overwrite and any(name in a.obs for name in output_names):
        raise ValueError('UCell output column exists; use overwrite=True')

    if store_ranks and not overwrite and 'ucell_ranks' in a.uns:
        raise ValueError('UCell rank storage exists; use overwrite=True')
    rank_path = store_ranks or ranks is not None
    rank_matrix = None
    if rank_path and n_jobs != 1:
        raise ValueError('store_ranks/ranks require n_jobs=1; official rank APIs have no worker parameter')
    if ranks is not None:
        rank_matrix = _rank_record(ranks, expression.feature_ids, expression.obs_ids,
                                   max_rank, ties_method, source)
        warnings.warn('Rank record IDs and parameters do not authenticate current expression values; '
                      'the caller must ensure ranks came from the same data.', UserWarning)

    # Isolate pyUCell's obs write and give raw a correctly named, independent axis.
    work = ad.AnnData(X=expression.matrix.copy(), obs=pd.DataFrame(index=expression.obs_ids.copy()),
                      var=pd.DataFrame(index=expression.feature_ids.copy()))
    if not rank_path:
        pyucell.compute_ucell_scores(work, signatures=backend_signatures, max_rank=max_rank,
            ties_method=ties_method, missing_genes=missing_genes, chunk_size=chunk_size,
            w_neg=float(w_neg), suffix=suffix, n_jobs=n_jobs, device='cpu')
    else:
        # Chunk along cells only; never put the transposed gene axis into layers.
        if rank_matrix is None:
            blocks = [pyucell.get_rankings(work.X[start:start + chunk_size, :],
                        max_rank=max_rank, ties_method=ties_method, device='cpu')
                      for start in range(0, work.n_obs, chunk_size)]
            rank_matrix = (sparse.hstack(blocks, format='csr') if blocks else
                           sparse.csr_matrix((work.n_vars, 0), dtype=np.float32))
        parts = []
        for start in range(0, work.n_obs, chunk_size):
            block = work[start:start + chunk_size, :].copy()
            pyucell.compute_scores_from_ranks(block, rank_matrix[:, start:start + chunk_size],
                signatures=backend_signatures, max_rank=max_rank, missing_genes=missing_genes,
                w_neg=float(w_neg), suffix=suffix)
            parts.append(block.obs[output_names])
        for name in output_names:
            work.obs[name] = (pd.concat(parts)[name].to_numpy() if parts else
                              np.empty(0, dtype=np.float64))
    scores = work.obs.loc[a.obs_names, output_names].copy()
    target = a if inplace else a.copy()
    if not inplace:
        _detach_target_metadata(target)
        target.obs = _copy_metadata(a.obs)
    for name in output_names:
        target.obs[name] = scores[name].to_numpy(copy=True)
    if store_ranks:
        target.uns['ucell_ranks'] = {
            'matrix': rank_matrix.copy(),
            'feature_ids': np.asarray(expression.feature_ids, dtype=str).copy(),
            'obs_ids': np.asarray(expression.obs_ids, dtype=str).copy(),
            'max_rank': max_rank, 'ties_method': ties_method, 'source': source,
            'schema_version': 1,
        }
    if wrapped:
        return data if inplace else ScTidyObject(target, validate=False)
    return target


@sctidy_io
@single_threaded
def score_ucell_bulk(expression, *, signatures, gene_column=None, sample_metadata=None,
                     sample_column='sample_id', groupby='groups_', max_rank=1500,
                     ties_method='average', missing_genes='impute', chunk_size=500,
                     w_neg=1.0, suffix='_UCell', n_jobs=1, store_ranks=False, ranks=None,
                     overwrite=True):
    """Score a complete genes-by-samples bulk table with the official CPU backend.

    ``expression`` must be a labelled :class:`pandas.DataFrame`; its index is the
    gene axis unless ``gene_column`` explicitly selects a column containing gene
    IDs.  The return value is one named mapping containing sample-by-module,
    module-by-sample, and (when metadata is supplied) module-by-group tables.
    ``sample_scores`` uses ``sample_id`` plus one ``<module><suffix>`` column;
    ``module_scores`` uses ``module`` plus one column per sample. Metadata adds
    ``groupby`` to ``sample_scores`` and creates ``group_scores`` with
    equal-weight finite means in first-seen group order. This differs from the
    R wrapper's single-cell/Seurat dispatch: bulk only is supported here, R's
    ``bpparam`` remains unimplemented, and no assay/layer,
    force-GC, or automatic scale conversion is performed. ``store_ranks=True``
    adds only a 'ranks' record (source='X') to the default three-table dict;
    ``ranks=record`` explicitly reuses it without adding a return field unless
    storage is requested. Rank paths require n_jobs=1 and chunk_size controls
    cell blocks. Records do not authenticate expression values: callers must
    ensure the original data are unchanged. Ranking and scoring
    are delegated to :func:`add_ucell_score`. Duplicate input/metadata columns
    and reserved output collisions are rejected before backend computation:
    sample IDs and group values cannot be ``module``, score columns cannot be
    ``sample_id``, and ``groupby`` cannot be ``sample_id`` or a score column.
    IDs are never renamed to resolve collisions. ``n_jobs``: only 1 is
    supported in this release.

    Parameters
    ----------
    expression : required
        Genes x samples ``DataFrame`` of finite non-negative numbers with unique sample columns.
    signatures : required
        As in ``add_ucell_score``.
    gene_column : default None
        Column label or integer position holding gene IDs; ``None`` uses the index.
    sample_metadata : default None
        Optional ``DataFrame`` whose sample IDs match the expression samples exactly.
    sample_column : default 'sample_id'
        Column of ``sample_metadata`` with sample IDs.
    groupby : default 'groups_'
        Column of ``sample_metadata`` with sample groups (non-missing); used for ``group_scores``.
    max_rank : default 1500
        Passed to ``add_ucell_score``.
    ties_method : default 'average'
        Passed to ``add_ucell_score``.
    missing_genes : default 'impute'
        Passed to ``add_ucell_score``.
    chunk_size : default 500
        Passed to ``add_ucell_score`` (samples per chunk).
    w_neg : default 1.0
        Passed to ``add_ucell_score``.
    suffix : default '_UCell'
        Passed to ``add_ucell_score``.
    n_jobs : default 1
        Only ``1`` is supported in this release.
    store_ranks : default False
        Add the rank record to the result under ``'ranks'``.
    ranks : default None
        Rank record to reuse, passed to ``add_ucell_score``.
    overwrite : default True
        Must be a Python bool; it is type-checked but not used otherwise (scoring runs on a new
        internal object).

    Returns
    -------
    ``dict`` with ``'sample_scores'`` (``sample_id``, score columns, plus ``groupby`` with
    metadata), ``'module_scores'`` (``module`` x samples), ``'group_scores'`` (``module`` x groups,
    or ``None`` without metadata) and ``'ranks'`` when ``store_ranks=True``.

    Examples
    --------
    >>> from sctidy.ucell_scoring import score_ucell_bulk
    >>> ucell = score_ucell_bulk(bulk_expression, signatures={'Tcell': ['CD3E', 'CD3D', 'CD2']}, sample_metadata=sample_metadata, groupby='condition')
    """
    if type(overwrite) is not bool:
        raise TypeError('overwrite must be Python bool')
    n_jobs = require_single_thread(n_jobs, 'n_jobs')
    if not isinstance(expression, pd.DataFrame):
        raise TypeError('expression must be a pandas DataFrame with genes by samples')
    if expression.ndim != 2 or expression.index is None or expression.columns is None:
        raise ValueError('expression must have both gene and sample axes')
    if expression.columns.has_duplicates:
        raise ValueError('Bulk expression columns must be unique before gene_column selection')
    if gene_column is not None:
        if isinstance(gene_column, (bool, np.bool_)):
            raise TypeError('gene_column must be a column label or integer position')
        if isinstance(gene_column, numbers.Integral):
            if gene_column < 0 or gene_column >= expression.shape[1]:
                raise ValueError('gene_column is out of range')
            gene_values = expression.iloc[:, int(gene_column)]
            values = expression.drop(columns=expression.columns[int(gene_column)])
        elif isinstance(gene_column, str):
            if gene_column not in expression.columns:
                raise ValueError('gene_column not found')
            gene_values = expression[gene_column]
            values = expression.drop(columns=gene_column)
        else:
            raise TypeError('gene_column must be a column label or integer position')
        genes = pd.Index(gene_values)
    else:
        genes = expression.index.copy()
        values = expression.copy()

    def valid_axis(axis, name):
        if len(axis) == 0 or axis.has_duplicates or axis.isna().any():
            raise ValueError(f'Bulk {name} must have unique, nonempty IDs')
        if any(not isinstance(value, str) or not value.strip() for value in axis):
            raise ValueError(f'Bulk {name} must have unique, nonempty IDs')

    valid_axis(pd.Index(genes), 'genes')
    valid_axis(pd.Index(values.columns), 'samples')
    if values.shape[0] == 0 or values.shape[1] == 0:
        raise ValueError('Bulk expression must have non-empty gene and sample axes')
    if 'module' in values.columns:
        raise ValueError("Sample ID 'module' conflicts with reserved module output column")
    if any(isinstance(dtype, pd.api.types.CategoricalDtype) for dtype in values.dtypes):
        raise ValueError('Bulk expression must contain finite numeric values')
    if any(pd.api.types.is_bool_dtype(dtype) or not pd.api.types.is_numeric_dtype(dtype)
           for dtype in values.dtypes):
        raise ValueError('Bulk expression must contain finite numeric values')
    matrix = values.to_numpy(copy=False)
    if np.iscomplexobj(matrix) or not np.issubdtype(matrix.dtype, np.number):
        raise ValueError('Bulk expression must contain finite numeric values')
    if not np.isfinite(matrix).all() or (matrix < 0).any():
        raise ValueError('Bulk expression must contain finite, nonnegative real values')
    if len(set(signatures)) != len(signatures):
        raise ValueError('signature names must be unique')
    parsed = _signatures(signatures)
    score_columns = [name + suffix for name in parsed]
    if 'sample_id' in score_columns:
        raise ValueError('Module name conflicts with sample_id output column')
    aligned = None
    if sample_metadata is not None:
        if not isinstance(sample_metadata, pd.DataFrame):
            raise TypeError('sample_metadata must be a pandas DataFrame')
        if sample_metadata.columns.has_duplicates:
            raise ValueError('sample_metadata columns must be unique')
        if not isinstance(sample_column, str) or not sample_column:
            raise ValueError('sample_column must be a nonempty string')
        if not isinstance(groupby, str) or not groupby:
            raise ValueError('groupby must be a nonempty string')
        if groupby == 'sample_id' or groupby in score_columns:
            raise ValueError('groupby conflicts with reserved sample_id or score output columns')
        if sample_column == groupby or sample_column not in sample_metadata.columns or groupby not in sample_metadata.columns:
            raise ValueError('sample_metadata must contain distinct sample-ID and group columns')
        ids = sample_metadata[sample_column]
        if ids.isna().any() or ids.duplicated().any():
            raise ValueError('Metadata sample IDs must be unique and nonmissing')
        if len(ids) != len(values.columns) or set(ids) != set(values.columns):
            raise ValueError('Metadata samples must match expression samples exactly')
        aligned = sample_metadata.set_index(sample_column).loc[values.columns, groupby]
        if aligned.isna().any() or (aligned.astype(str).str.strip() == '').any():
            raise ValueError('Sample groups must be nonmissing and nonempty')
        if (aligned == 'module').any():
            raise ValueError("Group value 'module' conflicts with reserved module output column")
        groups = pd.unique(aligned)

    # AnnData is intentionally sample-by-gene here; add_ucell_score owns all
    # pyUCell validation and numerical behavior, while the input remains intact.
    work = ad.AnnData(X=matrix.T.copy(), obs=pd.DataFrame(index=pd.Index(values.columns)),
                      var=pd.DataFrame(index=pd.Index(genes)))
    scored = add_ucell_score(work, signatures=signatures, max_rank=max_rank,
                             ties_method=ties_method, missing_genes=missing_genes,
                             chunk_size=chunk_size, w_neg=w_neg, suffix=suffix,
                             n_jobs=n_jobs, inplace=False, store_ranks=store_ranks, ranks=ranks)
    score_frame = scored.obs.loc[values.columns, score_columns].copy()
    sample_scores = pd.DataFrame({'sample_id': values.columns.to_numpy(copy=True)})
    for column in score_columns:
        sample_scores[column] = score_frame[column].to_numpy(copy=True)
    module_scores = pd.DataFrame({'module': score_columns})
    for sample in values.columns:
        module_scores[sample] = score_frame.loc[sample, score_columns].to_numpy(copy=True)
    result = {'sample_scores': sample_scores, 'module_scores': module_scores,
              'group_scores': None}
    if store_ranks:
        result['ranks'] = scored.uns['ucell_ranks']
    if sample_metadata is None:
        return result

    sample_scores[groupby] = aligned.to_numpy(copy=True)
    group_scores = pd.DataFrame({'module': score_columns})
    for group in groups:
        mask = aligned == group
        group_scores[group] = score_frame.loc[mask.to_numpy(), score_columns].mean(axis=0, skipna=True).to_numpy()
    result['sample_scores'] = sample_scores
    result['group_scores'] = group_scores
    return result
