"""Independent sample lists; inherited integration is never reversed."""
import numbers
import re
import warnings

import numpy as np
import pandas as pd
from sctidy.single_cell import subset, _writable
from sctidy.sc_subcluster import _detach
from sctidy.sc_integration import _copy_uns
from sctidy._species import DEFAULT_SPECIES, resolve_species
from sctidy._threads import SKIP_PACKAGE_FRAMES, single_threaded


def _detach_split(child, source, positions):
    """Detach ordinary aligned metadata and restore attrs lost during slicing."""
    _detach(child)
    pairs = [(child.obsm, source.obsm, True), (child.varm, source.varm, False)]
    if child.raw is not None:
        pairs.append((child.raw.varm, source.raw.varm, False))
    for target, original, slice_rows in pairs:
        for key, value in list(target.items()):
            if isinstance(value, pd.DataFrame):
                source_frame = original[key]
                selected = source_frame.iloc[positions] if slice_rows else source_frame
                frame = _copy_uns(selected)
                # AnnData slicing may already have discarded these attrs.
                # Read the actual input, including when it is itself a view.
                frame.attrs = _copy_uns(source_frame.attrs)
                target[key] = frame
    return child


@single_threaded
def split_by_sample(data, *, sample_column, missing='error', keep_metadata_columns=None):
    """Return independent same-type children in first-observed sample order.

    ``keep_metadata_columns`` optionally restricts child.obs to the requested
    columns plus sample_column; it never infers or renames metadata.
    Only missing='error' is supported. Empty inputs, missing/blank labels,
    booleans and nonfinite/unsupported labels raise ValueError. Numeric types
    remain distinct (including integer versus float) without string coercion.
    Backed input is rejected; views produce memory copies. Inherited embeddings
    retain full-parent context; graphs and uns results require reassessment.
    No normalization, integration reversal, analysis, registry writes or IO.

    Parameters
    ----------
    data : required
        In-memory AnnData or ``ScTidyObject`` (views produce copies; empty input rejected).
    sample_column : required
        Existing ``obs`` column of sample labels (nonblank strings or finite non-bool numbers;
        numeric types are kept distinct).
    missing : default 'error'
        Missing-label policy; only ``'error'`` is supported.
    keep_metadata_columns : default None
        Optional sequence of ``obs`` columns to keep in each child (plus ``sample_column``; must
        include the active identity column if set). ``None`` keeps all columns.

    Returns
    -------
    list of AnnData or ``ScTidyObject`` children (same type as input), one per sample.

    Examples
    --------
    >>> from sctidy.sc_sample_split import split_by_sample
    >>> per_sample = split_by_sample(adata, sample_column='sample')
    """
    from sctidy.sc_tidy_object import ScTidyObject
    wrapped = isinstance(data, ScTidyObject)
    a = data.adata if wrapped else data
    _writable(a, True)
    if not isinstance(sample_column, str) or sample_column not in a.obs:
        raise ValueError('sample_column must explicitly name an existing obs column')
    if not isinstance(missing, str) or missing != 'error':
        raise ValueError("only missing='error' is supported")
    if a.n_obs == 0:
        raise ValueError('cannot split empty input')
    if keep_metadata_columns is not None:
        from sctidy.single_cell import _ids
        if isinstance(keep_metadata_columns, str):
            raise ValueError('keep_metadata_columns must be a sequence')
        keep_metadata_columns = _ids(keep_metadata_columns, 'keep_metadata_columns').tolist()
        if not pd.Index(keep_metadata_columns).isin(a.obs.columns).all():
            raise ValueError('unknown keep_metadata_columns')
        keep_metadata_columns = list(dict.fromkeys([sample_column] + keep_metadata_columns))
        ident = a.uns.get('sctidy', {}).get('defaults', {}).get('idents')
        if ident is not None and ident not in keep_metadata_columns:
            raise ValueError('keep_metadata_columns must retain active identities')
    groups = {}
    for i, value in enumerate(a.obs[sample_column]):
        if not pd.api.types.is_scalar(value) or pd.isna(value):
            raise ValueError('sample labels must be nonmissing scalar labels')
        if isinstance(value, str):
            if not value.strip():
                raise ValueError('sample labels must be nonblank')
        elif (isinstance(value, (bool, np.bool_)) or
              not isinstance(value, numbers.Real) or not np.isfinite(value)):
            raise ValueError('sample labels must be strings or finite non-bool numbers')
        groups.setdefault((type(value), value), []).append(i)
    children = []
    # subset emits the same scientific warning per call; expose it once per split.
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='subset inherits representations and induced graphs;', category=UserWarning)
        for positions in groups.values():
            child = _detach_split(subset(a, obs_ids=a.obs_names[positions]), a, positions)
            if keep_metadata_columns is not None:
                # Preserve explicit identity while restricting metadata on request.
                drop = [c for c in child.obs.columns if c not in keep_metadata_columns]
                child.obs = child.obs.drop(columns=drop)
            children.append(ScTidyObject(child) if wrapped else child)
    warnings.warn('split_by_sample inherits full-context integrated embeddings and induced graphs; '
                  'retained uns results require reassessment, not recomputation or inverse Harmony.',
                  UserWarning, skip_file_prefixes=SKIP_PACKAGE_FRAMES)
    return children


_BARCODE_PATTERN = re.compile(r'(?:^|_)([ACGT]+-[0-9]+)$')
SEURAT_OUTPUT_COLUMNS = ('orig_ident', 'nCount_RNA', 'nFeature_RNA', 'pct_mt')


def _r_character(value, name):
    """R as.character for one scalar label; missing/blank labels raise."""
    if not pd.api.types.is_scalar(value) or pd.isna(value):
        raise ValueError(f'{name} contains missing values')
    if isinstance(value, str):
        if not value.strip():
            raise ValueError(f'{name} contains empty values')
        return value
    if (isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real)
            or not np.isfinite(value)):
        raise ValueError(f'{name} labels must be strings or finite non-bool numbers')
    if isinstance(value, numbers.Integral) or float(value).is_integer():
        return str(int(value))
    return format(float(value), '.15g')


def _renamed(data, new_names):
    """Copy with new obs_names; positional obsm/obsp/layers follow unchanged."""
    from sctidy.sc_tidy_object import ScTidyObject
    wrapped = isinstance(data, ScTidyObject)
    a = data.adata if wrapped else data
    out = a.copy()
    out.obs_names = pd.Index(new_names, dtype=object)
    return ScTidyObject(out) if wrapped else out


def _cell_names(a):
    names = pd.Index(a.obs_names)
    if (len(names) == 0 or names.hasnans or names.has_duplicates
            or not all(isinstance(x, str) and x for x in names)):
        raise ValueError('cell names must be non-empty, unique strings')
    return names.tolist()


@single_threaded
def rename_cells_to_barcode(data):
    """R rename_seurat_cells_to_barcode: keep the terminal ``[ACGT]+-[0-9]+``.

    Matches ``(?:^|_)([ACGT]+-[0-9]+)$`` (CC_2_AAACGAATCGGCTCTT-1 ->
    AAACGAATCGGCTCTT-1). Unmatched names or duplicated extracted barcodes
    raise; no cells are removed. Returns a renamed copy (never mutates).

    Parameters
    ----------
    data : required
        AnnData or ``ScTidyObject`` with unique nonempty string cell names.

    Returns
    -------
    renamed copy of the input (same type).

    Examples
    --------
    >>> from sctidy.sc_sample_split import rename_cells_to_barcode
    >>> renamed = rename_cells_to_barcode(adata)
    """
    from sctidy.sc_tidy_object import ScTidyObject
    a = data.adata if isinstance(data, ScTidyObject) else data
    _writable(a, True)
    old = _cell_names(a)
    found = [_BARCODE_PATTERN.search(x) for x in old]
    unmatched = [x for x, m in zip(old, found) if m is None]
    if unmatched:
        raise ValueError(f'cannot extract a terminal barcode from {len(unmatched)} cell name(s). '
                         f'Examples: {", ".join(unmatched[:5])}')
    new = pd.Series([m.group(1) for m in found])
    dup = new.duplicated(keep=False).to_numpy()
    if dup.any():
        examples = [f'{o} -> {n}' for o, n, d in zip(old, new, dup) if d][:5]
        raise ValueError(f'extracted barcodes are duplicated across {int(dup.sum())} cells '
                         f'({new[dup].nunique()} barcode(s)). Examples: {", ".join(examples)}. '
                         'Split by sample before renaming; no cells were removed.')
    return _renamed(data, new.tolist())


@single_threaded
def remove_cell_prefix(data, *, prefix=None, identity_column='sample_id'):
    """R remove_seurat_cell_prefix: strip a sample prefix from cell names.

    With ``prefix=None`` each cell drops ``^<its identity label>_+``; otherwise
    every cell drops ``^<prefix>_*``. Labels are matched literally. Duplicated
    results raise. Returns a renamed copy (never mutates).

    Parameters
    ----------
    data : required
        AnnData or ``ScTidyObject`` with unique nonempty string cell names.
    prefix : default None
        Prefix removed from every cell as ``^<prefix>_*``. ``None`` removes, per cell, its own
        ``identity_column`` label followed by one or more underscores (``^<label>_+``).
    identity_column : default 'sample_id'
        Existing ``obs`` column whose labels are used when ``prefix=None`` (must name an existing
        column in either case).

    Returns
    -------
    renamed copy of the input (same type).

    Examples
    --------
    >>> from sctidy.sc_sample_split import remove_cell_prefix
    >>> renamed = remove_cell_prefix(adata, identity_column='sample')
    """
    from sctidy.sc_tidy_object import ScTidyObject
    a = data.adata if isinstance(data, ScTidyObject) else data
    _writable(a, True)
    if not isinstance(identity_column, str) or identity_column not in a.obs:
        raise ValueError('identity_column must name an existing obs column')
    old = _cell_names(a)
    if prefix is None:
        labels = [_r_character(v, identity_column) for v in a.obs[identity_column].astype(object)]
        patterns = [re.escape(x) + '_+' for x in labels]
    else:
        prefix = _r_character(prefix, 'prefix') if not isinstance(prefix, str) else prefix
        patterns = [re.escape(prefix) + '_*'] * len(old)
    new = [re.sub('^' + pat, '', name, count=1) for pat, name in zip(patterns, old)]
    if len(set(new)) != len(new) or not all(new):
        raise ValueError('removing cell prefixes would create duplicated or empty cell names')
    return _renamed(data, new)


_R_QC_COLUMNS = ('nFeature_RNA', 'nCount_RNA', 'pct_mt')


@single_threaded
def split_by_ident(data, *, source, identity_column='sample_id', species=DEFAULT_SPECIES,
                   keep_metadata_columns=None, preserve_existing_mitochondrial=False,
                   run_qc=False, qc_columns=_R_QC_COLUMNS, n_mads=4,
                   directions=('both', 'both', 'higher'), log_columns=('nFeature_RNA', 'nCount_RNA'),
                   return_qc_report=False):
    """R split_seurat_by_ident composition on AnnData.

    For each label of ``identity_column`` (R ``as.character``; first-appearance
    order): subset, rename cells to their terminal barcode, compute
    pct_mt/pct_hb/pct_rb with ``sc_qc.add_seurat_qc_metrics`` on ``source``
    counts, set ``sample``, then crop obs to orig_ident, nCount_RNA,
    nFeature_RNA, pct_mt plus ``keep_metadata_columns`` (as R does, ``sample``
    and pct_hb/pct_rb survive only when explicitly kept). Returns a dict
    ``{sample_id: child}``. Percentages use the source counts' totals, whereas
    Seurat divides by the stored nCount_<assay>; both agree when nCount is current.
    run_qc=True applies R run_seurat_qc_report's filter to each sample (no batch
    column): ``sc_qc_filter.filter_qc`` MAD bounds (scuttle isOutlier semantics,
    log10(x+1) for log_columns, inclusive bounds, missing metric -> removed,
    min_cells=1), before the metadata crop as in R; a sample left empty raises.
    Plots, preview printing and saving of the R report are not composed.
    return_qc_report=True returns ``{'objects': {...}, 'qc_reports': {...}}``
    (reports None without run_qc), else the children dict.
    Inherited embeddings and graphs keep full-parent context.

    Parameters
    ----------
    data : required
        AnnData or ``ScTidyObject``.
    source : required
        Count source for the QC percentages: ``'X'``, ``'layer:<key>'`` or ``'raw'``.
    identity_column : default 'sample_id'
        Existing ``obs`` column whose labels (R ``as.character``) define the split.
    species : default DEFAULT_SPECIES
        ``'human'`` (``^MT-``, ``^HB[^P]``, ``^RP[SL]``) or ``'mouse'`` (``^mt-``, ``^Hb[^p]``,
        ``^Rp[sl]``); when omitted, defaults to human and warns if features look mouse-like.
    keep_metadata_columns : default None
        Optional sequence of extra ``obs`` columns kept after the crop (e.g. ``sample``,
        ``pct_hb``, ``pct_rb``); must include the active identity column if set.
    preserve_existing_mitochondrial : default False
        Bool; ``True`` keeps an existing ``pct_mt`` column instead of recomputing it.
    run_qc : default False
        Bool; ``True`` applies ``sc_qc_filter.filter_qc`` MAD filtering to each sample before the
        crop; a sample left empty raises.
    qc_columns : default _R_QC_COLUMNS
        Nonempty unique sequence of ``obs`` metrics filtered when ``run_qc=True``; default
        ``('nFeature_RNA', 'nCount_RNA', 'pct_mt')``.
    n_mads : default 4
        Number of MADs for the QC bounds (used when ``run_qc=True``).
    directions : default ('both', 'both', 'higher')
        Per-metric outlier direction (``'both'``, ``'lower'`` or ``'higher'``), length 1 (recycled)
        or ``len(qc_columns)``.
    log_columns : default ('nFeature_RNA', 'nCount_RNA')
        Metrics transformed with log10(x + 1) before MAD bounds.
    return_qc_report : default False
        Bool; ``True`` returns both objects and per-sample QC reports.

    Returns
    -------
    dict ``{sample_label: child}``; with ``return_qc_report=True``, dict with ``objects`` (that
    dict) and ``qc_reports`` (per-sample reports, or ``None`` without ``run_qc``).

    Examples
    --------
    >>> from sctidy.sc_sample_split import split_by_ident
    >>> per_sample = split_by_ident(adata, source='layer:counts', identity_column='sample', species='human', run_qc=True)
    """
    from sctidy.sc_qc import add_seurat_qc_metrics
    from sctidy.sc_qc_filter import filter_qc
    from sctidy.sc_tidy_object import ScTidyObject, _record, _mapping
    wrapped = isinstance(data, ScTidyObject)
    a = data.adata if wrapped else data
    _writable(a, True)
    if not isinstance(identity_column, str) or not identity_column or identity_column not in a.obs:
        raise ValueError('identity_column must be one existing obs column')
    species = resolve_species(species, a.var_names, caller='split_by_ident')
    for flag_name, flag in (('preserve_existing_mitochondrial', preserve_existing_mitochondrial),
                            ('run_qc', run_qc), ('return_qc_report', return_qc_report)):
        if type(flag) is not bool:
            raise TypeError(f'{flag_name} must be Python bool')
    qc_options = None
    if run_qc:
        if isinstance(qc_columns, str) or isinstance(directions, str) or isinstance(log_columns, str):
            raise ValueError('qc_columns, directions and log_columns must be sequences')
        qc_columns, directions, log_columns = list(qc_columns), list(directions), list(log_columns)
        if not qc_columns or len(set(qc_columns)) != len(qc_columns):
            raise ValueError('qc_columns must be non-empty and unique')
        if len(directions) == 1:                    # R recycles a scalar direction
            directions = directions * len(qc_columns)
        if len(directions) != len(qc_columns):
            raise ValueError('directions must have length 1 or len(qc_columns)')
        qc_options = dict(method='mad', qc_columns=qc_columns, n_mads=n_mads,
                          directions=dict(zip(qc_columns, directions)), log_columns=log_columns,
                          batch_column=None, min_cells=1, missing='drop')
    output = list(SEURAT_OUTPUT_COLUMNS)
    missing = [c for c in output[:3] if c not in a.obs]
    if missing:
        raise ValueError(f'required metadata columns are missing: {", ".join(missing)}')
    if keep_metadata_columns is not None:
        if isinstance(keep_metadata_columns, str) or not all(
                isinstance(c, str) and c.strip() for c in keep_metadata_columns):
            raise ValueError('keep_metadata_columns must be None or a sequence of non-empty column names')
        absent = [c for c in keep_metadata_columns if c not in a.obs]
        if absent:
            raise ValueError(f'requested metadata columns are missing: {", ".join(absent)}')
        output = list(dict.fromkeys(output + list(keep_metadata_columns)))
    ident = _mapping(_record(a), 'defaults').get('idents')
    if ident is not None and ident not in output:
        raise ValueError('keep_metadata_columns must retain active identities')
    if a.n_obs == 0:
        raise ValueError('cannot split empty input')
    _cell_names(a)
    labels = [_r_character(v, identity_column) for v in a.obs[identity_column].astype(object)]
    groups = {}
    for i, label in enumerate(labels):
        groups.setdefault(label, []).append(i)
    children, reports = {}, ({} if run_qc else None)
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='subset inherits representations and induced graphs;',
                                category=UserWarning)
        for label, positions in groups.items():
            child = _detach_split(subset(a, obs_ids=a.obs_names[positions]), a, positions)
            child = rename_cells_to_barcode(child)
            child = add_seurat_qc_metrics(child, source=source, species=species,
                                          preserve_existing_mitochondrial=preserve_existing_mitochondrial)
            child.obs['sample'] = label
            if run_qc:
                # R crops metadata only after QC so custom QC columns stay usable.
                missing_qc = [c for c in qc_columns if c not in child.obs]
                if missing_qc:
                    raise ValueError(f'QC columns are missing from obs: {", ".join(missing_qc)}')
                filtered = filter_qc(child, **qc_options, return_type='both')
                child, reports[label] = filtered['object'], filtered['report']
                if child.n_obs == 0:
                    raise ValueError('QC filtering removed all cells from at least one sample.')
            child.obs = child.obs[output].copy()
            children[label] = ScTidyObject(child) if wrapped else child
    warnings.warn('split_by_ident inherits full-context integrated embeddings and induced graphs; '
                  'retained uns results require reassessment, not recomputation or inverse Harmony.',
                  UserWarning, skip_file_prefixes=SKIP_PACKAGE_FRAMES)
    if return_qc_report:
        return {'objects': children, 'qc_reports': reports}
    return children
