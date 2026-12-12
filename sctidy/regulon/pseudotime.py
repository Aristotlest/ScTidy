"""Descriptive monotonic regulon association and observed-coordinate curves."""
import numbers

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage
from scipy.stats import spearmanr, false_discovery_control

from sctidy.regulon.regulon_io import _auc
from sctidy._utils.tidy_table import _table_ids as _ids, _real_values as _numeric
from sctidy._utils.checks import _positive_integral as _positive_int
from sctidy.regulon.specificity import _mean
from sctidy.core._threads import single_threaded
from sctidy._r.hclust import r_dist
from sctidy.core._boundary import sctidy_io


_STATE_COLUMNS = ['regulon', 'cell_group', 'State', 'pt_n_cells_total',
    'pt_n_cells_valid', 'pt_n_samples_valid', 'pt_n_samples_adequate',
    'pt_reference_min', 'pt_reference_max', 'pt_rho_pooled',
    'pt_shared_span_fraction', 'pt_shared_bins', 'pt_support_level',
    'pt_main_eligible', 'pt_reason']
_SAMPLE_COLUMNS = ['regulon', 'cell_group', 'State', 'sample_id',
    'pt_n_cells_total', 'pt_n_cells_valid', 'pt_reference_min', 'pt_reference_max',
    'pt_min', 'pt_max', 'pt_span_fraction', 'pt_covered_bins', 'pt_rho',
    'pt_coverage_adequate', 'pt_reason']


def _states(series, name):
    seen = {}
    for x in series:
        if isinstance(x, (bool, np.bool_)) or not isinstance(x, (str, numbers.Real)):
            raise ValueError(f'{name} requires nonmissing string or finite numeric State labels')
        if (isinstance(x, str) and not x.strip()) or (not isinstance(x, str) and not np.isfinite(x)):
            raise ValueError(f'{name} requires nonblank/finite State labels')
        kind = 'string' if isinstance(x, str) else 'integer' if isinstance(x, numbers.Integral) else 'real'
        if x in seen and seen[x] != kind:
            raise ValueError(f'{name} contains mixed colliding State labels')
        seen[x] = kind


def _selector(value, name, choices):
    if not isinstance(value, str) or value not in choices:
        raise ValueError(f'{name} must be one of {choices}')


def _fraction(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real) or not np.isfinite(value) or not 0 < value <= 1:
        raise ValueError(f'{name} must be a finite real in (0, 1]')


def _inputs(auc, metadata, cell_type_column, state_column, pseudotime_column, sample_column, cell_policy):
    a = _auc(auc)
    _selector(cell_policy, 'cell_policy', ('exact',))
    if not isinstance(metadata, pd.DataFrame) or not metadata.columns.is_unique:
        raise TypeError('metadata must be a DataFrame with unique columns')
    _ids(metadata.index, 'metadata index')
    if set(auc.index) != set(metadata.index):
        raise ValueError('AUC and metadata must have the exact same barcode set')
    for col in (cell_type_column, state_column, pseudotime_column, sample_column):
        if not isinstance(col, str) or not col.strip() or col not in metadata:
            raise ValueError('column selectors must name existing metadata columns')
    for col in (cell_type_column, sample_column):
        _ids(pd.unique(metadata[col]), f'metadata {col}')
    _states(metadata[state_column], state_column)
    t = _numeric(metadata[pseudotime_column], pseudotime_column)
    g = metadata[cell_type_column].to_numpy()
    z = metadata[state_column].to_numpy()
    s = metadata[sample_column].to_numpy()
    pairs = list(dict.fromkeys(zip(g, z)))
    return a[auc.index.get_indexer(metadata.index)], t, g, z, s, pairs, list(pd.unique(s))


def _reference(t):
    v = t[np.isfinite(t)]
    if not len(v):
        return np.nan, np.nan, np.nan
    lo, hi = float(v.min()), float(v.max())
    with np.errstate(over='ignore'):
        span = hi - lo
    if not np.isfinite(span):
        raise ValueError('finite pseudotime reference span overflows float64')
    return lo, hi, span


def _bins(t, lo, span, n):
    # Internal boundaries go right; the upper endpoint remains in the last bin.
    return np.minimum(np.searchsorted(np.arange(1, n) / n, (t - lo) / span, side='right'), n - 1)


def _rho(t, y, minimum):
    if len(t) < minimum or np.unique(t).size < 2 or np.unique(y).size < 2:
        return np.nan
    return float(spearmanr(t, y).statistic)


def _signed_mean(v):
    scale = float(np.max(np.abs(v)))
    return float(np.mean(v / scale) * scale) if scale else 0.0


def _frame(rows, columns, metadata, cell_type_column, state_column, sample_column):
    out = pd.DataFrame(rows, columns=columns)
    for col, source in [('cell_group', cell_type_column), ('State', state_column), ('sample_id', sample_column)]:
        if col in out:
            out[col] = out[col].astype(metadata[source].dtype)
    for c in columns:
        if c.startswith('pt_n_') or c in ('pt_shared_bins', 'pt_covered_bins', 'pt_bin'):
            out[c] = pd.array(out[c], dtype='Int64')
        elif c in ('pt_main_eligible', 'pt_coverage_adequate'):
            out[c] = out[c].astype(bool)
        elif c not in ('regulon', 'cell_group', 'State', 'sample_id', 'pt_reason', 'pt_support_level'):
            out[c] = out[c].astype(float)
    return out


@single_threaded
def analyze_pyscenic_pseudotime_by_sample(auc, metadata, *, cell_type_column='celltype', state_column='State', pseudotime_column='Pseudotime', sample_column='sample_id', level='state', min_cells_for_association=20, min_abs_rho=0.3, min_samples=2, min_pt_coverage=0.5, n_coverage_bins=4, min_covered_bins=3, min_shared_pt_coverage=0.5, min_shared_bins=3, cell_policy='exact'):
    """Describe sample Spearman effects; prioritize all adequate samples jointly.

    Thresholds are configurable descriptive rules, not significance tests.
    Full-sample rho plus shared coverage does not prove local common-domain
    agreement. U-shaped dynamics may have rho zero. Samples are not assumed
    to be independent patients. No cell p-values, FDR or trajectory HC.

    Parameters
    ----------
    auc : required
        Cells x regulons AUC ``pandas.DataFrame`` (finite nonnegative or NA; unique string labels).
    metadata : required
        Barcode-indexed ``pandas.DataFrame`` with exactly the same barcodes as ``auc``.
    cell_type_column : default 'celltype'
        Metadata column with the cell groups.
    state_column : default 'State'
        Metadata column with trajectory State labels (nonmissing strings or finite numbers).
    pseudotime_column : default 'Pseudotime'
        Numeric metadata column with pseudotime (missing values are excluded per cell; infinite
        values raise).
    sample_column : default 'sample_id'
        Metadata sample column.
    level : default 'state'
        ``'state'`` (one row per regulon x group x State) or ``'sample'`` (one row per regulon x
        group x State x sample).
    min_cells_for_association : default 20
        Integer >= 3; minimum valid cells for a rho to be computed and for a sample to be adequate.
    min_abs_rho : default 0.3
        Value in ``(0, 1]``; any adequate sample with |rho| below it marks the row
        ``weak_sample_effect``.
    min_samples : default 2
        Integer >= 2 minimum number of adequate samples for main eligibility.
    min_pt_coverage : default 0.5
        Value in ``(0, 1]``; minimum fraction of the group x State pseudotime span a sample must
        cover.
    n_coverage_bins : default 4
        Integer >= 2 number of equal-width pseudotime bins used for coverage checks.
    min_covered_bins : default 3
        Positive integer (<= ``n_coverage_bins``) minimum occupied bins for an adequate sample.
    min_shared_pt_coverage : default 0.5
        Value in ``(0, 1]``; minimum span fraction shared by all adequate samples.
    min_shared_bins : default 3
        Positive integer (<= ``n_coverage_bins``) minimum bins occupied by all adequate samples
        within the shared span.
    cell_policy : default 'exact'
        Only ``'exact'`` is supported.

    Returns
    -------
    ``pandas.DataFrame``. For ``level='state'``: ``regulon``, ``cell_group``, ``State``,
    cell/sample counts, reference pseudotime range, ``pt_rho_pooled``, ``pt_shared_span_fraction``,
    ``pt_shared_bins``, ``pt_support_level``, ``pt_main_eligible``, ``pt_reason``. For
    ``level='sample'``: per-sample counts, ranges, ``pt_span_fraction``, ``pt_covered_bins``,
    ``pt_rho``, ``pt_coverage_adequate``, ``pt_reason``. ``attrs`` records the settings.

    Examples
    --------
    >>> from sctidy.regulon.pseudotime import analyze_pyscenic_pseudotime_by_sample
    >>> pt_by_sample = analyze_pyscenic_pseudotime_by_sample(auc_matrix, cell_metadata, level='state', min_samples=2)
    """
    _selector(level, 'level', ('state', 'sample'))
    for name, v, lower in [('min_cells_for_association', min_cells_for_association, 3), ('min_samples', min_samples, 2), ('n_coverage_bins', n_coverage_bins, 2), ('min_covered_bins', min_covered_bins, 1), ('min_shared_bins', min_shared_bins, 1)]:
        _positive_int(v, name)
        if v < lower:
            raise ValueError(f'{name} must be >= {lower}')
    if max(min_covered_bins, min_shared_bins) > n_coverage_bins:
        raise ValueError('occupied bin thresholds cannot exceed n_coverage_bins')
    for name, v in [('min_abs_rho', min_abs_rho), ('min_pt_coverage', min_pt_coverage), ('min_shared_pt_coverage', min_shared_pt_coverage)]:
        _fraction(v, name)
    a, t, g, z, s, pairs, samples = _inputs(auc, metadata, cell_type_column, state_column, pseudotime_column, sample_column, cell_policy)
    states, sample_rows = [], []
    for j, reg in enumerate(auc.columns):
        for group, state in pairs:
            pair = (g == group) & (z == state)
            lo, hi, span = _reference(t[pair])
            adequate, valid_samples = [], 0
            for sample in samples:
                total = pair & (s == sample)
                valid = total & np.isfinite(t) & np.isfinite(a[:, j])
                x, y = t[valid], a[valid, j]
                n = len(x)
                valid_samples += n > 0
                lower, upper = (float(x.min()), float(x.max())) if n else (np.nan, np.nan)
                defined = np.isfinite(span) and span > 0
                fraction = (upper - lower) / span if n and defined else np.nan
                occupied = len(np.unique(_bins(x, lo, span, n_coverage_bins))) if defined else pd.NA
                rho = _rho(x, y, min_cells_for_association)
                reasons = []
                if n < min_cells_for_association: reasons.append('insufficient_cells')
                if not np.isfinite(span): reasons.append('no_reference_pt')
                if (np.isfinite(span) and span == 0) or (n and np.unique(x).size == 1): reasons.append('constant_pseudotime')
                if n and np.unique(y).size == 1: reasons.append('constant_auc')
                if np.isfinite(fraction) and fraction < min_pt_coverage: reasons.append('insufficient_span')
                if defined and occupied < min_covered_bins: reasons.append('insufficient_bins')
                ok = bool(n >= min_cells_for_association and defined and fraction >= min_pt_coverage and occupied >= min_covered_bins)
                if ok: adequate.append((x, rho, lower, upper))
                sample_rows.append(dict(regulon=reg, cell_group=group, State=state, sample_id=sample,
                    pt_n_cells_total=int(total.sum()), pt_n_cells_valid=n, pt_reference_min=lo, pt_reference_max=hi,
                    pt_min=lower, pt_max=upper, pt_span_fraction=fraction, pt_covered_bins=occupied,
                    pt_rho=rho, pt_coverage_adequate=ok, pt_reason=','.join(reasons) or pd.NA))
            count = len(adequate)
            shared, shared_bins = np.nan, pd.NA
            reasons = []
            if count < min_samples: reasons.append('insufficient_adequate_samples')
            if count >= 2:
                left, right = max(v[2] for v in adequate), min(v[3] for v in adequate)
                shared = max(0.0, right - left) / span
                shared_bins = 0
                if right > left:
                    sets = [set(_bins(x[(x >= left) & (x <= right)], lo, span, n_coverage_bins)) for x, _, _, _ in adequate]
                    shared_bins = len(set.intersection(*sets))
                if shared < min_shared_pt_coverage: reasons.append('insufficient_shared_span')
                if shared_bins < min_shared_bins: reasons.append('insufficient_shared_bins')
            rhos = np.array([v[1] for v in adequate])
            finite = rhos[np.isfinite(rhos)]
            if count and len(finite) != count: reasons.append('undefined_sample_rho')
            if len(finite) and np.any(np.abs(finite) < min_abs_rho): reasons.append('weak_sample_effect')
            signs = np.sign(finite)
            if len(signs) and (np.any(signs == 0) or np.unique(signs).size > 1): reasons.append('discordant_sample_direction')
            main = bool(count >= min_samples and not reasons)
            support = 'multi_sample_main' if main else 'single_sample_exploratory' if count == 1 else 'multi_sample_exploratory' if count >= 2 else 'insufficient_support'
            valid = pair & np.isfinite(t) & np.isfinite(a[:, j])
            states.append(dict(regulon=reg, cell_group=group, State=state,
                pt_n_cells_total=int(pair.sum()), pt_n_cells_valid=int(valid.sum()), pt_n_samples_valid=int(valid_samples),
                pt_n_samples_adequate=count, pt_reference_min=lo, pt_reference_max=hi,
                pt_rho_pooled=_rho(t[valid], a[valid, j], min_cells_for_association),
                pt_shared_span_fraction=shared, pt_shared_bins=shared_bins, pt_support_level=support,
                pt_main_eligible=main, pt_reason=','.join(reasons) or pd.NA))
    out = _frame(states if level == 'state' else sample_rows, _STATE_COLUMNS if level == 'state' else _SAMPLE_COLUMNS, metadata, cell_type_column, state_column, sample_column)
    out.attrs.update(association_backend='scipy.stats.spearmanr', cell_type_column=cell_type_column,
        state_column=state_column, pseudotime_column=pseudotime_column, sample_column=sample_column,
        min_cells_for_association=min_cells_for_association, min_abs_rho=min_abs_rho, min_samples=min_samples,
        min_pt_coverage=min_pt_coverage, n_coverage_bins=n_coverage_bins, min_covered_bins=min_covered_bins,
        min_shared_pt_coverage=min_shared_pt_coverage, min_shared_bins=min_shared_bins, level=level)
    return out


def _curve_bins(indices, t, barcodes, binning, n_bins, minimum, reference):
    finite = indices[np.isfinite(t[indices])]
    if not len(finite): return []
    lo, hi, span = reference
    if binning == 'equal_width':
        if span == 0:
            return [(finite, lo, hi)]
        ids = _bins(t[finite], lo, span, n_bins)
        return [(finite[ids == k], float(lo + span * (k / n_bins)), float(lo + span * ((k + 1) / n_bins))) for k in range(n_bins)]
    order = np.lexsort((barcodes[finite], t[finite]))
    finite = finite[order]
    chunks = [finite[k:k + minimum] for k in range(0, len(finite), minimum)]
    if len(chunks) > 1 and len(chunks[-1]) < minimum:
        chunks[-2] = np.concatenate((chunks[-2], chunks[-1])); chunks.pop()
    return [(ix, float(t[ix].min()), float(t[ix].max())) for ix in chunks]


@single_threaded
def summarize_pyscenic_pseudotime(auc, metadata, *, cell_type_column='celltype', state_column='State', pseudotime_column='Pseudotime', sample_column='sample_id', level='sample', binning='equal_width', n_bins=4, min_cells_per_bin=20, group_weighting='sample_balanced', cell_policy='exact'):
    """Return observed PT/AUC means on common metadata-defined bins.

    Equal-count merges an undersized tail into the preceding bin; n_bins is
    validated but unused. Curves are not independent association replicates.

    Parameters
    ----------
    auc : required
        Cells x regulons AUC ``pandas.DataFrame``.
    metadata : required
        Barcode-indexed ``pandas.DataFrame`` with exactly the same barcodes as ``auc``.
    cell_type_column : default 'celltype'
        Metadata column with the cell groups.
    state_column : default 'State'
        Metadata column with State labels.
    pseudotime_column : default 'Pseudotime'
        Numeric metadata pseudotime column.
    sample_column : default 'sample_id'
        Metadata sample column.
    level : default 'sample'
        ``'sample'`` (curves per sample) or ``'group'`` (one curve per group x State).
    binning : default 'equal_width'
        ``'equal_width'`` (``n_bins`` equal-width bins) or ``'equal_count'`` (consecutive chunks of
        ``min_cells_per_bin`` cells ordered by pseudotime; an undersized tail is merged into the
        preceding bin).
    n_bins : default 4
        Positive integer number of equal-width bins; validated but unused with ``'equal_count'``.
    min_cells_per_bin : default 20
        Positive integer; minimum valid cells for a bin (or a sample within a bin) mean to be
        reported, and chunk size for ``'equal_count'``.
    group_weighting : default 'sample_balanced'
        For ``level='group'``: ``'sample_balanced'`` averages per-sample bin means equally;
        ``'pooled'`` averages all cells in the bin.
    cell_policy : default 'exact'
        Only ``'exact'`` is supported.

    Returns
    -------
    ``pandas.DataFrame`` with ``regulon``, ``cell_group``, ``State``, ``sample_id`` (sample level),
    ``pt_bin``, ``pt_bin_min``, ``pt_bin_max``, ``pt_n_cells_total``, ``pt_n_cells_valid``,
    ``pt_mean``, ``mean_auc`` and, at group level, ``pt_n_samples_participating``. ``attrs``
    records the settings.

    Examples
    --------
    >>> from sctidy.regulon.pseudotime import summarize_pyscenic_pseudotime
    >>> pt_curves = summarize_pyscenic_pseudotime(auc_matrix, cell_metadata, level='group', n_bins=4)
    """
    _selector(level, 'level', ('sample', 'group'))
    _selector(binning, 'binning', ('equal_width', 'equal_count'))
    _selector(group_weighting, 'group_weighting', ('sample_balanced', 'pooled'))
    _positive_int(n_bins, 'n_bins'); _positive_int(min_cells_per_bin, 'min_cells_per_bin')
    a, t, g, z, s, pairs, samples = _inputs(auc, metadata, cell_type_column, state_column, pseudotime_column, sample_column, cell_policy)
    rows = []
    for j, reg in enumerate(auc.columns):
        for group, state in pairs:
            pair = (g == group) & (z == state)
            reference = _reference(t[pair])
            for sample in samples if level == 'sample' else [None]:
                ix = np.flatnonzero(pair if sample is None else pair & (s == sample))
                # Equal-width includes empty sample bins when the pair has PT.
                source = np.flatnonzero(pair) if (binning == 'equal_width' or level == 'group') else ix
                bins = _curve_bins(source, t, metadata.index.to_numpy(), binning, n_bins, min_cells_per_bin, reference)
                for k, (members, lower, upper) in enumerate(bins, 1):
                    members = members[np.isin(members, ix)]
                    valid = members[np.isfinite(a[members, j])]
                    xmean = ymean = np.nan
                    participants = 0
                    if level == 'group' and group_weighting == 'sample_balanced':
                        means = []
                        for label in samples:
                            v = valid[s[valid] == label]
                            if len(v) >= min_cells_per_bin:
                                means.append((_signed_mean(t[v]), _mean(a[v, j])))
                        participants = len(means)
                        if means:
                            means = np.asarray(means)
                            xmean, ymean = _signed_mean(means[:, 0]), _mean(means[:, 1])
                    elif len(valid) >= min_cells_per_bin:
                        xmean, ymean = _signed_mean(t[valid]), _mean(a[valid, j])
                        participants = len(pd.unique(s[valid]))
                    row = dict(regulon=reg, cell_group=group, State=state, pt_bin=k,
                        pt_bin_min=lower, pt_bin_max=upper, pt_n_cells_total=len(members),
                        pt_n_cells_valid=len(valid), pt_mean=xmean, mean_auc=ymean)
                    if level == 'sample': row['sample_id'] = sample
                    else: row['pt_n_samples_participating'] = participants
                    rows.append(row)
    columns = ['regulon', 'cell_group', 'State'] + (['sample_id'] if level == 'sample' else []) + ['pt_bin', 'pt_bin_min', 'pt_bin_max', 'pt_n_cells_total', 'pt_n_cells_valid', 'pt_mean', 'mean_auc'] + (['pt_n_samples_participating'] if level == 'group' else [])
    out = _frame(rows, columns, metadata, cell_type_column, state_column, sample_column)
    out.attrs.update(cell_type_column=cell_type_column, state_column=state_column, pseudotime_column=pseudotime_column,
        sample_column=sample_column, level=level, binning=binning, n_bins=n_bins,
        n_bins_used=binning == 'equal_width', min_cells_per_bin=min_cells_per_bin, group_weighting=group_weighting)
    return out


# ---------------------------------------------------------------------------
# R-parity cell-level analysis (analyze_pyscenic_pseudotime.R)
# SECTION 1: bin and profile helpers
# SECTION 2: cell-level Spearman + global BH FDR   (pending)
# SECTION 3: trajectory HC modules                 (pending)
# SECTION 4: public entry analyze_pyscenic_pseudotime_by_cell (pending)
# ---------------------------------------------------------------------------

def _pseudotime_bins(n, min_cells):
    # R .pst_bins: k = ceiling(seq_len(n) / min_cells); no bins when n < min_cells.
    # The last bin can be smaller than min_cells (follows the R code, not its comment).
    if n < min_cells:
        return np.zeros(0, dtype=int)
    return np.ceil(np.arange(1, n + 1) / min_cells).astype(int)


def _pseudotime_bin_means(a, ix):
    # R rowMeans(na.rm = TRUE) with NaN -> NA; a is cells x regulons.
    block = a[ix]
    ok = np.isfinite(block)
    count = ok.sum(axis=0)
    total = np.where(ok, block, 0.).sum(axis=0)
    return np.where(count > 0, total / np.maximum(count, 1), np.nan)


def _pseudotime_profile(a, regs, barcodes, g, z, s, t, keys, min_cells):
    # Pooled and per-sample adaptive-bin profiles; cells sorted by (pseudotime, barcode).
    pooled, per_sample = [], []
    for group, state in keys:
        gi = np.flatnonzero((g == group) & (z == state))
        idx = gi[np.lexsort((barcodes[gi], t[gi]))]
        b = _pseudotime_bins(len(idx), min_cells)
        for k in (np.unique(b) if len(b) else []):
            ii = idx[b == k]
            pooled.append(pd.DataFrame({'cell_group': group, 'State': state, 'pt_bin': int(k),
                'pt_n_cells': len(ii), 'pt_bin_min': float(t[ii].min()), 'pt_bin_max': float(t[ii].max()),
                'pt_bin_median': float(np.median(t[ii])), 'regulon': regs,
                'pt_mean_auc': _pseudotime_bin_means(a, ii), 'pt_n_samples': len(pd.unique(s[ii]))}))
        for sid in pd.unique(s[idx]):
            si = idx[s[idx] == sid]
            sb = _pseudotime_bins(len(si), min_cells)
            for k in (np.unique(sb) if len(sb) else []):
                ii = si[sb == k]
                per_sample.append(pd.DataFrame({'cell_group': group, 'State': state, 'sample_id': sid,
                    'pt_bin': int(k), 'pt_n_cells': len(ii), 'pt_bin_min': float(t[ii].min()),
                    'pt_bin_max': float(t[ii].max()), 'pt_bin_median': float(np.median(t[ii])),
                    'regulon': regs, 'pt_mean_auc': _pseudotime_bin_means(a, ii)}))
    cat = lambda frames: pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    return cat(pooled), cat(per_sample)


_R_ASSOC_COLUMNS = ['cell_group', 'State', 'regulon', 'pt_n_cells', 'pt_n_samples', 'pt_pt_min',
    'pt_pt_max', 'pt_pt_range', 'pt_rho', 'pt_p_value', 'pt_fdr', 'pt_support_level',
    'pt_dynamic', 'pt_exclusion_reason']


def _pseudotime_association(a, regs, g, z, s, t, keys, min_cells, min_range, min_abs_rho, max_fdr):
    # Cell-level Spearman per regulon x cell_group x State (R cor.test, p from raw cells).
    # Inputs are already restricted to cells with finite pseudotime; AUC NaN is dropped per regulon.
    rows = []
    for group, state in keys:
        gi = np.flatnonzero((g == group) & (z == state))
        for j, reg in enumerate(regs):
            column = a[gi, j]
            ii = gi[np.isfinite(column)]
            y, x = column[np.isfinite(column)], t[ii]
            n = len(ii)
            ns = len(pd.unique(s[ii]))
            span = float(x.max() - x.min()) if n else np.nan
            reason, rho, pval = pd.NA, np.nan, np.nan
            if n < min_cells: reason = 'insufficient_cells'
            elif span < min_range: reason = 'insufficient_pseudotime_range'
            elif np.unique(y).size < 2: reason = 'constant_auc'
            elif np.unique(x).size < 2: reason = 'constant_pseudotime'
            else:
                res = spearmanr(x, y)
                rho, pval = float(res.statistic), float(res.pvalue)
            support = 'multi_sample_descriptive' if ns >= 2 else 'single_sample_exploratory' if ns == 1 else 'insufficient_support'
            rows.append(dict(cell_group=group, State=state, regulon=reg, pt_n_cells=n, pt_n_samples=ns,
                pt_pt_min=float(x.min()) if n else np.nan, pt_pt_max=float(x.max()) if n else np.nan,
                pt_pt_range=span, pt_rho=rho, pt_p_value=pval, pt_fdr=np.nan, pt_support_level=support,
                pt_dynamic=False, pt_exclusion_reason=reason))
    df = pd.DataFrame(rows, columns=_R_ASSOC_COLUMNS)
    if df.empty:
        return df
    pvalue = df['pt_p_value'].to_numpy(float)
    tested = np.isfinite(pvalue)
    fdr = np.full(len(df), np.nan)
    if tested.any():
        # One BH pass over ALL tested rows (R p.adjust(method = 'BH')), not per group.
        fdr[tested] = false_discovery_control(pvalue[tested], method='bh')
    rho = df['pt_rho'].to_numpy(float)
    with np.errstate(invalid='ignore'):
        dynamic = tested & np.isfinite(rho) & (np.abs(rho) >= min_abs_rho) & (fdr <= max_fdr) & (df['pt_pt_range'].to_numpy(float) >= min_range)
    df['pt_fdr'], df['pt_dynamic'] = fdr, dynamic
    df['pt_n_cells'] = df['pt_n_cells'].astype('int64')
    df['pt_n_samples'] = df['pt_n_samples'].astype('int64')
    key = df[['cell_group', 'State', 'regulon']].astype(str)
    order = key.sort_values(['cell_group', 'State', 'regulon'], kind='stable').index
    return df.loc[order].reset_index(drop=True)


_R_DIST = ('euclidean', 'maximum', 'manhattan')
_R_HCLUST = {'complete': 'complete', 'average': 'average', 'single': 'single', 'mcquitty': 'weighted', 'ward': 'ward'}


def _r_leaf_order(Z, n):
    # R hclust$order: expand the root merge left to right. scipy rows already follow R's merge
    # convention (singleton before cluster, smaller id first), so the same expansion applies.
    out, stack = [], [2 * n - 2]
    while stack:
        node = stack.pop()
        if node < n:
            out.append(node)
        else:
            stack.extend([int(Z[node - n, 1]), int(Z[node - n, 0])])
    return out


def _pseudotime_modules(profile, association, row_cluster_k, distance, method):
    # Local trajectory HC per cell_group x State on dynamic regulons only (R lines 245-275).
    from scipy.cluster.hierarchy import cut_tree
    keys = ['cell_group', 'State', 'regulon']
    cols = keys + ['pt_module', 'pt_row_order', 'pt_hc_eligible']
    prof, rows = profile, []
    if len(profile):
        dynamic = association.loc[association['pt_dynamic'].astype(bool), keys]
        prof = profile.merge(dynamic, on=keys, how='inner').sort_values(keys + ['pt_bin'], kind='stable').reset_index(drop=True)
        for (group, state), sub in prof.groupby(['cell_group', 'State'], sort=True):
            mat = sub.pivot(index='regulon', columns='pt_bin', values='pt_mean_auc')
            good = (np.isfinite(mat.to_numpy(float)).sum(axis=1) >= 2) & (mat.std(axis=1, ddof=1).to_numpy(float) > 0)
            mm = mat.loc[good]
            n = len(mm)
            if not n:
                continue
            k = min(3, n) if row_cluster_k is None else min(int(row_cluster_k), n)
            if n == 1:
                order, labels = [0], np.array([1])
            else:
                values = mm.to_numpy(float)
                finite = np.isfinite(values)
                if ((finite.astype(np.int64) @ finite.T.astype(np.int64)) == 0).any():
                    raise ValueError('regulon rows share no finite bins; distance undefined')
                # R stats::dist with its NA rule (non-finite bins are NA, as before)
                full = r_dist(np.where(finite, values, np.nan), distance, allow_na=True)
                Z = linkage(full[np.triu_indices(n, 1)], method=_R_HCLUST[method])
                order, labels = _r_leaf_order(Z, n), cut_tree(Z, n_clusters=k).ravel()
            first = list(dict.fromkeys(labels[order].tolist()))
            rank = np.empty(n, dtype=int)
            rank[order] = np.arange(1, n + 1)
            rows.append(pd.DataFrame({'cell_group': group, 'State': state, 'regulon': mm.index.to_numpy(),
                'pt_module': [first.index(c) + 1 for c in labels.tolist()], 'pt_row_order': rank, 'pt_hc_eligible': True}))
    out = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame({c: [] for c in cols})
    out['pt_module'] = out['pt_module'].astype('Int64')
    out['pt_row_order'] = out['pt_row_order'].astype('Int64')
    out['pt_hc_eligible'] = out['pt_hc_eligible'].astype(bool)
    return out, prof


def _bounded(value, name, upper=np.inf):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real) or not np.isfinite(value) or not 0 <= value <= upper:
        raise ValueError(f'{name} must be a finite real in [0, {upper}]')


@sctidy_io
@single_threaded
def analyze_pyscenic_pseudotime_by_cell(auc, metadata, *, cell_type_column='celltype', state_column='State', pseudotime_column='Pseudotime', sample_column='sample_id', min_cells_for_association=20, min_cells_per_bin=20, min_pt_range=0.0, min_abs_rho=0.3, fdr_cutoff=0.05, row_cluster_k=None, row_distance_method='euclidean', row_hclust_method='complete', cell_policy='exact'):
    """R-parity cell-level regulon AUC ~ pseudotime analysis.

    Spearman p-values use raw cells (never binned means) and one BH pass over all
    tested regulon x cell_group x State rows. Cells are not biological replicates,
    so p-values and FDR are exploratory. Adaptive bins and trajectory HC are for
    visualization only. Returns a dict: association_df, sample_curve_df,
    trajectory_profile_df, trajectory_modules, diagnostics, settings.

    Parameters
    ----------
    auc : required
        Cells x regulons AUC ``pandas.DataFrame``.
    metadata : required
        Barcode-indexed ``pandas.DataFrame`` with exactly the same barcodes as ``auc``.
    cell_type_column : default 'celltype'
        Metadata column with the cell groups.
    state_column : default 'State'
        Metadata column with State labels.
    pseudotime_column : default 'Pseudotime'
        Numeric metadata pseudotime column; at least one finite value required.
    sample_column : default 'sample_id'
        Metadata sample column (used for sample counts, support level and per-sample curves).
    min_cells_for_association : default 20
        Positive integer minimum valid cells for a Spearman test.
    min_cells_per_bin : default 20
        Positive integer number of cells per adaptive bin (cells ordered by pseudotime, then
        barcode).
    min_pt_range : default 0.0
        Nonnegative finite minimum pseudotime range for a test and for ``pt_dynamic``.
    min_abs_rho : default 0.3
        Value in ``[0, 1]``; ``pt_dynamic`` requires |rho| at or above it.
    fdr_cutoff : default 0.05
        Value in ``[0, 1]``; ``pt_dynamic`` requires FDR at or below it.
    row_cluster_k : default None
        Positive integer number of trajectory modules per group x State (capped at the number of
        regulons); ``None`` uses ``min(3, n)``.
    row_distance_method : default 'euclidean'
        ``'euclidean'``, ``'maximum'`` or ``'manhattan'``.
    row_hclust_method : default 'complete'
        ``'complete'``, ``'average'``, ``'single'``, ``'mcquitty'`` or ``'ward'`` (R ``ward.D2``).
    cell_policy : default 'exact'
        Only ``'exact'`` is supported.

    Returns
    -------
    ``dict`` with keys ``association_df`` (per group x State x regulon: counts, pseudotime range,
    ``pt_rho``, ``pt_p_value``, ``pt_fdr``, ``pt_support_level``, ``pt_dynamic``,
    ``pt_exclusion_reason``, ``pt_module``, ``pt_row_order``), ``sample_curve_df`` (per-sample
    adaptive-bin means), ``trajectory_profile_df`` (pooled bin means of dynamic regulons),
    ``trajectory_modules`` (``pt_module``, ``pt_row_order``, ``pt_hc_eligible`` per dynamic
    regulon), ``diagnostics`` and ``settings`` (dicts).

    Examples
    --------
    >>> from sctidy.regulon.pseudotime import analyze_pyscenic_pseudotime_by_cell
    >>> pseudotime_res = analyze_pyscenic_pseudotime_by_cell(auc_matrix, cell_metadata, min_abs_rho=0.3, fdr_cutoff=0.05)
    >>> associations = pseudotime_res['association_df']
    """
    for name, v in [('min_cells_for_association', min_cells_for_association), ('min_cells_per_bin', min_cells_per_bin)]:
        _positive_int(v, name)
    _bounded(min_pt_range, 'min_pt_range')
    _bounded(min_abs_rho, 'min_abs_rho', 1)
    _bounded(fdr_cutoff, 'fdr_cutoff', 1)
    if row_cluster_k is not None:
        _positive_int(row_cluster_k, 'row_cluster_k')
    _selector(row_distance_method, 'row_distance_method', tuple(_R_DIST))
    _selector(row_hclust_method, 'row_hclust_method', tuple(_R_HCLUST))
    a, t, g, z, s, _, _ = _inputs(auc, metadata, cell_type_column, state_column, pseudotime_column, sample_column, cell_policy)
    valid = np.isfinite(t)
    if not valid.any():
        raise ValueError('no cells with finite pseudotime')
    a, t, g, z, s = a[valid], t[valid], g[valid], z[valid], s[valid]
    barcodes = metadata.index.to_numpy()[valid]
    regs = list(auc.columns)
    keys = list(dict.fromkeys(zip(g.tolist(), z.tolist())))
    association = _pseudotime_association(a, regs, g, z, s, t, keys, min_cells_for_association, min_pt_range, min_abs_rho, fdr_cutoff)
    pooled, sample_curve = _pseudotime_profile(a, regs, barcodes, g, z, s, t, keys, min_cells_per_bin)
    modules, trajectory_profile = _pseudotime_modules(pooled, association, row_cluster_k, row_distance_method, row_hclust_method)
    key = ['cell_group', 'State', 'regulon']
    if len(modules):
        association = association.merge(modules[key + ['pt_module', 'pt_row_order']], on=key, how='left')
    else:
        association['pt_module'] = pd.array([pd.NA] * len(association), dtype='Int64')
        association['pt_row_order'] = pd.array([pd.NA] * len(association), dtype='Int64')
    diagnostics = dict(n_cells_auc=int(len(t)), n_cells_used=int(len(t)), n_regulons=len(regs), n_groups=len(keys),
        n_dynamic=int(association['pt_dynamic'].sum()),
        fdr_scope='BH across all tested regulon x cell_group x State rows',
        pvalue_note='exploratory cell-level association; cells within a sample are not biological replicates',
        bin_note='adaptive contiguous bins; bins are for HC/visualization only')
    settings = dict(cell_type_column=cell_type_column, state_column=state_column, pseudotime_column=pseudotime_column,
        sample_column=sample_column, min_cells_for_association=min_cells_for_association,
        min_cells_per_bin=min_cells_per_bin, min_pt_range=min_pt_range, min_abs_rho=min_abs_rho, fdr_cutoff=fdr_cutoff,
        row_cluster_k=row_cluster_k, row_distance_method=row_distance_method, row_hclust_method=row_hclust_method,
        association_backend='scipy.stats.spearmanr')
    return dict(association_df=association, sample_curve_df=sample_curve, trajectory_profile_df=trajectory_profile,
        trajectory_modules=modules, diagnostics=diagnostics, settings=settings)
