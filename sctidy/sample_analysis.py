"""P2 first batch: descriptive sample summaries and pseudobulk inputs, not DE.

Native AnnData/tables only. Depends on P1 private validation, eager-table
conversion, table output and recursive ordinary-metadata copy helpers in
single_cell.py, and on its scientific dependencies. No pipeline activation.
"""
import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

from sctidy.single_cell import _validate, _ids, _columns, _input_table, _table, _check_format, _copy_metadata
from sctidy._threads import single_threaded
from sctidy._boundary import sctidy_io
from sctidy.plot_data import _plot_data_decorator as plot_data
from sctidy._typing import Data

_RESERVED = {'group', 'n_cells', 'n_total', 'n_labeled', 'n_missing',
             'denominator_n', 'proportion', 'included', 'pseudobulk_id'}


def _column(frame, name):
    if not isinstance(name, str) or not name.strip() or name not in frame:
        raise ValueError(f'unknown column: {name!r}')
    return frame[name]


def _strings(series, label, allow_na=False):
    # Validate declared categories too: unused numeric/malformed levels are not
    # string categories and must not be silently accepted.
    values = (series.cat.categories if isinstance(series.dtype, pd.CategoricalDtype)
              else series[series.notna()])
    if any(not isinstance(x, str) or not x.strip() for x in values):
        raise ValueError(f'{label} must contain nonempty strings (or string categories)')
    if not allow_na and series.isna().any():
        raise ValueError(f'{label} contains missing values')


def _levels(series, observed=False):
    if isinstance(series.dtype, pd.CategoricalDtype):
        levels = series.cat.categories.tolist()
        return [x for x in levels if x in set(series.dropna())] if observed else levels
    return list(pd.unique(series.dropna()))


def _factor_levels(series):
    # Level order of R's factor(): declared categories (observed only), otherwise sorted strings
    # (code-point order, R's order in the C locale). The first level is the baseline.
    if isinstance(series.dtype, pd.CategoricalDtype):
        return _levels(series, observed=True)
    return sorted(pd.unique(series.dropna()))


def _support(adata, sample_key, groupby, samples, groups, missing):
    _validate(adata)
    if missing not in ('error', 'drop'):
        raise ValueError("missing must be 'error' or 'drop' (groupby only)")
    sample = _column(adata.obs, sample_key)
    group = _column(adata.obs, groupby)
    _strings(sample, sample_key)
    _strings(group, groupby, allow_na=missing == 'drop')
    if samples is None:
        frame = pd.DataFrame({'sample_id': pd.unique(sample)})
    else:
        frame = _input_table(samples).reset_index(drop=True)
        _ids(_column(frame, 'sample_id'), 'sample_id')
        if set(frame.columns) & _RESERVED:
            raise ValueError('sample covariates collide with reserved output columns')
        if not sample.isin(frame.sample_id).all():
            raise ValueError('samples table must cover every obs sample; unknown obs samples')
    known = _levels(group)
    selected = known if groups is None else _ids(groups, 'groups').tolist()
    if any(x not in known for x in selected):
        raise ValueError('unknown groups; only observed or categorical declared groups are selectable')
    ns, ng = len(frame), len(selected)
    si = pd.Index(frame.sample_id).get_indexer(sample)
    gi = pd.Index(selected).get_indexer(group)
    total = np.bincount(si, minlength=ns).astype(np.int64)
    labeled = np.bincount(si[group.notna().to_numpy()], minlength=ns).astype(np.int64)
    valid = gi >= 0
    cells = np.bincount(si[valid] * ng + gi[valid], minlength=ns * ng).astype(np.int64)
    support = _copy_metadata(frame.iloc[np.repeat(np.arange(ns), ng)].reset_index(drop=True))
    group_values = np.tile(np.asarray(selected, dtype=object), ns)
    if isinstance(group.dtype, pd.CategoricalDtype):
        support['group'] = pd.Categorical(group_values, categories=known, ordered=group.cat.ordered)
    else:
        support['group'] = group_values
    support['n_cells'] = cells
    for name, values in [('n_total', total), ('n_labeled', labeled), ('n_missing', total - labeled)]:
        support[name] = np.repeat(values, ng)
    return support, si, gi


@plot_data
@sctidy_io(wrap='input')
@single_threaded
def summarize_composition(adata, *, sample_column, groupby, samples=None, groups=None,
                          denominator='all', missing='error', format='pandas'):
    """Complete sample × selected-group table; selection never changes denominators.

    Empty samples have undefined (NaN) proportions; absent groups in measured
    samples have valid zero. missing='drop' drops only NA group labels, not cells
    from n_total. pandas preserves categorical ordered flags/nullable dtypes.

    Parameters
    ----------
    adata : required
        AnnData or ``sctidy_object``.
    sample_column : required
        ``obs`` column of nonempty string sample IDs (no missing values).
    groupby : required
        ``obs`` column of nonempty string group labels (e.g. cell types).
    samples : default None
        Optional DataFrame with a ``sample_id`` column covering every ``obs`` sample (may add
        samples and covariate columns, which are carried to the output; reserved output names are
        rejected). ``None`` uses the observed samples.
    groups : default None
        Optional list of observed (or declared categorical) groups to report; ``None`` reports all.
    denominator : default 'all'
        ``'all'`` divides by all cells of the sample; ``'labeled'`` divides by cells with a
        nonmissing group label.
    missing : default 'error'
        ``'error'`` rejects missing group labels; ``'drop'`` ignores missing group labels (cells
        stay in ``n_total``).
    format : default 'pandas'
        Output format; only ``'pandas'`` is accepted.

    Returns
    -------
    DataFrame with one row per sample x group: sample columns (``sample_id`` plus any covariates),
    ``group``, ``n_cells``, ``n_total``, ``n_labeled``, ``n_missing``, ``denominator_n``,
    ``proportion``. For a user call it is a ``sctidy_plot_dict`` or ``sctidy_plot_table`` (see
    ``sctidy.plot_data``) drawn with ``.plot_composition()``.

    Examples
    --------
    >>> from sctidy.sample_analysis import summarize_composition
    >>> composition = summarize_composition(adata, sample_column='sample', groupby='celltype', denominator='all')
    """
    if denominator not in ('all', 'labeled'):
        raise ValueError("denominator must be 'all' or 'labeled'")
    support, _, _ = _support(adata, sample_column, groupby, samples, groups, missing)
    support['denominator_n'] = support['n_total' if denominator == 'all' else 'n_labeled']
    support['proportion'] = support.n_cells / support.denominator_n.replace(0, np.nan)
    table = _table(support)
    _check_format(format)                 # after column validation, as before
    return table


_COUNT_KERNEL = []


def _float_count_kernel():
    """One pass over float counts: (any value not finite/nonnegative/whole/< 2**63, max)."""
    if not _COUNT_KERNEL:
        kernel = None
        try:
            import math
            import numba

            @numba.njit(cache=False)
            def kernel(values):
                bad = False
                top = 0.0
                for i in range(values.size):
                    v = float(values[i])
                    # NaN fails v >= 0; +inf fails the 2**63 bound.
                    if not (v >= 0.0) or v >= 9.223372036854775808e18 or v != math.floor(v):
                        bad = True
                        break
                    if v > top:
                        top = v
                return bad, top
        except ImportError:
            kernel = None
        _COUNT_KERNEL.append(kernel)
    return _COUNT_KERNEL[0]


def _count_values_bad_and_max(values):
    """Same decision as the elementwise numpy checks below, without full-size temporaries."""
    if values.dtype.kind in 'iu':
        if not values.size:
            return False, 0
        top = values.max()
        bad = bool(values.min() < 0) if values.dtype.kind == 'i' else bool(int(top) >= 2**63)
        return bad, int(top)
    kernel = _float_count_kernel() if values.dtype in (np.float32, np.float64) else None
    if kernel is not None:
        bad, top = kernel(values)
        return bool(bad), int(top)
    bad = bool(not np.isfinite(values).all() or (values < 0).any()
               or (values != np.floor(values)).any() or (values >= 2**63).any())
    return bad, (int(values.max()) if values.size and not bad else 0)


def _count_source(adata, source):
    """Declared count matrix and its var, after the source/metadata/type checks of ``_counts``
    (values are not validated here)."""
    if adata.isbacked:
        raise ValueError('backed data require explicit to_memory()')
    if source == 'X':
        matrix, var = adata.X, adata.var
    elif source == 'raw' and adata.raw is not None:
        matrix, var = adata.raw.X, adata.raw.var
    elif isinstance(source, str) and source.startswith('layer:') and source[6:] in adata.layers:
        matrix, var = adata.layers[source[6:]], adata.var
    else:
        raise ValueError("source must be 'X', an existing 'layer:<key>', or available 'raw'")
    _ids(var.index, 'source var_names')
    _columns(var)
    if not (isinstance(matrix, np.ndarray) or sparse.issparse(matrix)):
        raise TypeError('counts must be dense numpy or scipy sparse')
    return matrix, var


def _counts(adata, source, *, copy=True):
    """Validated counts as CSR int64 plus a var copy.

    ``copy=False`` lets an int64 CSR source share its arrays with the result; the caller
    must then treat the matrix as read-only.
    """
    matrix, var = _count_source(adata, source)
    # COO exposes stored entries even for noncanonical CSR/CSC duplicates. Validate
    # before summing duplicates or casting, so neither can overflow silently.
    # CSR/CSC/COO ``.data`` already holds exactly those stored entries.
    if sparse.issparse(matrix):
        values = matrix.data if matrix.format in ('csr', 'csc', 'coo') else matrix.tocoo(copy=True).data
    else:
        values = matrix.ravel()
    if values.dtype.kind not in 'iuf':
        raise ValueError('counts must be real integer-valued numbers, not bool/complex')
    bad, top = _count_values_bad_and_max(values)
    if bad:
        raise ValueError('counts must be finite nonnegative integers representable in int64')
    # Conservative, explicit bound: total of all stored counts, not just one
    # output entry. Python integers avoid overflow; duplicate sparse entries count.
    limit = int(np.iinfo(np.int64).max)
    # Exact fast path: size * max <= limit already bounds the total; otherwise sum exactly.
    if values.size and int(values.size) * top > limit and sum(map(int, values)) > limit:
        raise ValueError('int64 overflow bound: total stored counts exceeds int64 max (conservative)')
    return sparse.csr_matrix(matrix.astype(np.int64, copy=copy)), _copy_metadata(var)


@sctidy_io(wrap='input')
@single_threaded
def aggregate_pseudobulk(adata: Data, *, sample_column, groupby, source, samples=None,
                         groups=None, min_cells=1, missing='error') -> Data:
    """Sum declared counts into CSR int64 X; never average or normalize.

    Audit path: pb.uns['sctidy']['pseudobulk']['support'] (pandas DataFrame).
    Excluded pseudobulk_id is categorical missing (h5ad-safe without changing
    AnnData string settings). No empty/under-threshold pseudo-observations.

    Parameters
    ----------
    adata : required
        In-memory AnnData or ``sctidy_object``.
    sample_column : required
        ``obs`` column of nonempty string sample IDs.
    groupby : required
        ``obs`` column of nonempty string group labels.
    source : required
        Count source: ``'X'``, ``'layer:<key>'`` or ``'raw'``; must be finite nonnegative integers
        representable in int64.
    samples : default None
        Optional DataFrame with ``sample_id`` covering every ``obs`` sample; its columns become
        pseudobulk ``obs`` covariates.
    groups : default None
        Optional list of groups to aggregate; ``None`` uses all.
    min_cells : default 1
        Positive integer minimum number of cells for a sample x group to be included.
    missing : default 'error'
        ``'error'`` rejects missing group labels; ``'drop'`` ignores those cells.

    Returns
    -------
    AnnData (``sctidy_object`` for a ``sctidy_object`` input) with one observation per included
    sample x group (IDs ``pb000001``, ...), ``obs`` with sample covariates, ``group`` and support
    counts, source ``var``, and ``uns['sctidy']['pseudobulk']`` recording parameters and the full
    ``support`` table (including excluded combinations).

    Examples
    --------
    >>> from sctidy.sample_analysis import aggregate_pseudobulk
    >>> pseudobulk = aggregate_pseudobulk(adata, sample_column='sample', groupby='celltype', source='layer:counts', samples=sample_table, min_cells=10)
    """
    if isinstance(min_cells, (bool, np.bool_)) or not isinstance(min_cells, (int, np.integer)) or min_cells < 1:
        raise ValueError('min_cells must be a positive non-bool integer')
    support, si, gi = _support(adata, sample_column, groupby, samples, groups, missing)
    counts, var = _counts(adata, source)
    included = support.n_cells.to_numpy() >= min_cells
    if not included.any():
        raise ValueError('no sample-group combinations meet min_cells')
    support['included'] = included
    ids = [f'pb{i + 1:06d}' for i in range(int(included.sum()))]
    audit_ids = np.full(len(support), None, dtype=object)
    audit_ids[included] = ids
    support['pseudobulk_id'] = pd.Categorical(audit_ids, categories=ids)
    mapping = np.full(len(support), -1, dtype=np.int64)
    mapping[included] = np.arange(len(ids))
    ng = len(pd.unique(support.group))
    valid = gi >= 0
    positions = np.flatnonzero(valid)
    rows = mapping[si[valid] * ng + gi[valid]]
    keep = rows >= 0
    indicator = sparse.csr_matrix((np.ones(keep.sum(), dtype=np.int64),
                                   (rows[keep], positions[keep])), shape=(len(ids), adata.n_obs))
    obs = _copy_metadata(support.loc[included].drop(columns=['included', 'pseudobulk_id']).reset_index(drop=True))
    obs.index = pd.Index(ids)
    pb = ad.AnnData(X=(indicator @ counts).tocsr(), obs=obs, var=var)
    pb.uns['sctidy'] = {'data_type': 'bulk', 'value_type': 'counts', 'pseudobulk': {
        'source': source, 'sample_column': sample_column, 'groupby': groupby,
        'min_cells': int(min_cells), 'missing': missing, 'support': _copy_metadata(support),
    }}
    return pb


@sctidy_io
@single_threaded
def check_sample_design(samples, *, condition, biological_unit, sample_column='sample_id',
                        categorical_covariates=None, numeric_covariates=None,
                        pair_column=None, reference=None):
    """Descriptive design diagnostics only; full_rank is NOT permission for DE.

    Columns follow R's model.matrix(~ covariates + pair + condition): intercept,
    categorical covariates and the optional pair fixed effect, numeric
    covariates, then the reference-coded condition last. Factor levels are
    ordered as R's factor() orders them (declared categories, otherwise sorted
    strings) and the first level is the baseline. Biological units are never
    inferred from cells or automatically added as fixed effects. Schema errors raise; insufficient
    replication/confounding returns diagnostics without deleting rows.

    Parameters
    ----------
    samples : required
        Sample-level DataFrame.
    condition : required
        Column of nonempty string condition labels.
    biological_unit : required
        Column of nonempty string biological unit (e.g. donor) IDs; never inferred or added as a
        fixed effect.
    sample_column : default 'sample_id'
        Column of unique nonempty string sample IDs; used as the design-matrix index.
    categorical_covariates : default None
        List of string covariate columns, dummy-coded against their first level (category order,
        otherwise sorted).
    numeric_covariates : default None
        List of finite real numeric covariate columns.
    pair_column : default None
        Optional string column identifying pairs; added as a categorical fixed effect and checked
        for incomplete pairs.
    reference : default None
        Observed condition level used as reference; ``None`` uses the first level (category order,
        otherwise sorted).

    Returns
    -------
    dict with ``condition_summary`` (``condition``, ``n_samples``, ``n_biological_units``),
    ``design_matrix`` (DataFrame indexed by sample ID), ``diagnostics`` (``issue``, ``severity``,
    ``message``) and ``design_info`` (``n_samples``, ``n_units``, ``n_columns``, ``rank``,
    ``residual_df``, ``full_rank``, ``reference``).

    Examples
    --------
    >>> from sctidy.sample_analysis import check_sample_design
    >>> design_check = check_sample_design(sample_table, condition='condition', biological_unit='donor', reference='control')
    """
    frame = _input_table(samples).reset_index(drop=True)
    ids = _ids(_column(frame, sample_column), sample_column)
    if not len(ids):
        raise ValueError('samples cannot be empty')
    _strings(_column(frame, biological_unit), biological_unit)
    _strings(_column(frame, condition), condition)
    cats = [] if categorical_covariates is None else _ids(categorical_covariates, 'categorical_covariates').tolist()
    nums = [] if numeric_covariates is None else _ids(numeric_covariates, 'numeric_covariates').tolist()
    if condition in cats + nums or set(cats) & set(nums):
        raise ValueError('covariates conflict with condition or cross types')
    if pair_column is not None:
        _strings(_column(frame, pair_column), pair_column)
        if pair_column == condition or pair_column in nums:
            raise ValueError('pair_column conflicts with condition/numeric covariates')
        if pair_column not in cats:
            cats.append(pair_column)
    for name in cats:
        _strings(_column(frame, name), name)
    for name in nums:
        col = _column(frame, name)
        if (not pd.api.types.is_numeric_dtype(col.dtype) or pd.api.types.is_bool_dtype(col.dtype)
                or pd.api.types.is_complex_dtype(col.dtype) or col.isna().any()
                or not np.isfinite(col.to_numpy(dtype=float)).all()):
            raise ValueError(f'{name} must contain finite real non-bool numeric values')
    levels = _factor_levels(frame[condition])
    if reference is None:
        reference = levels[0]
    if not isinstance(reference, str) or reference not in levels:
        raise ValueError('reference must be an observed condition level')
    columns = {'intercept': np.ones(len(frame), dtype=float)}

    def add(name, values):
        if name in columns:
            raise ValueError(f'design column name collision: {name}')
        columns[name] = values

    for name in cats:
        for level in _factor_levels(frame[name])[1:]:
            add(f'{name}[{level}]', (frame[name] == level).to_numpy(dtype=float))
    for name in nums:
        add(name, frame[name].to_numpy(dtype=float))
    # The condition comes last, as in DESeq2's ~ covariates + condition.
    for level in levels:
        if level != reference:
            add(f'{condition}[{level}]', (frame[condition] == level).to_numpy(dtype=float))
    design = pd.DataFrame(columns, index=ids)
    rank = int(np.linalg.matrix_rank(design.to_numpy()))
    residual = len(frame) - rank
    summary = pd.DataFrame([{'condition': level, 'n_samples': int((frame[condition] == level).sum()),
                             'n_biological_units': frame.loc[frame[condition] == level, biological_unit].nunique()}
                            for level in levels])
    issues = []

    def issue(code, message, severity='warning'):
        issues.append({'issue': code, 'severity': severity, 'message': message})

    if len(levels) == 1:
        issue('single_condition', 'Only one observed condition; no condition contrast is constructed.')
    for row in summary.itertuples():
        if row.n_biological_units < 2:
            issue('insufficient_units', f'{row.condition!r}: fewer than 2 independent biological units.')
    if frame[biological_unit].duplicated().any():
        issue('repeated_biological_units', 'Repeated biological units: cells/multiple libraries do not add independent replicates.')
    if rank < design.shape[1]:
        issue('rank_deficient', 'Constructed design matrix columns are linearly dependent (rank deficiency/confounding); no specific effect estimability is inferred.')
    if residual <= 0:
        issue('no_residual_df', 'Constructed design has residual_df <= 0.')
    if pair_column is not None:
        for pair, part in frame.groupby(pair_column, observed=True, sort=False):
            absent = [level for level in levels if level not in set(part[condition])]
            if absent:
                issue('incomplete_pair', f'Pair {pair!r} lacks observed conditions: {absent!r}.')
        if frame.duplicated([pair_column, condition]).any():
            issue('multiple_samples_per_pair_condition', 'Multiple samples per pair × condition; technical replication/repeated measurement structure is not inferred.')
    elif frame.groupby(biological_unit, observed=True)[condition].nunique().gt(1).any():
        issue('unit_crosses_conditions', 'Biological unit spans conditions without pair_column; specify pairing/repeated-measure design explicitly.')
    return {'condition_summary': summary, 'design_matrix': design,
            'diagnostics': pd.DataFrame(issues, columns=['issue', 'severity', 'message']),
            'design_info': {'n_samples': len(frame), 'n_units': frame[biological_unit].nunique(),
                            'n_columns': design.shape[1], 'rank': rank, 'residual_df': residual,
                            'full_rank': rank == design.shape[1], 'reference': reference}}
