"""Two-channel (HC + pseudotime) regulon evidence on the same regulon x cell_group row.

Python port of ``integrate_pyscenic_evidence`` in
``r_scripts/integrate_pyscenic_evidence.R`` (R oracle:
tests/test_regulon_evidence_r_oracle.py). HC evidence, the any-State
pseudotime summary, tiers, sources, tier subset ordering and settings follow
the R code.

Inputs use native ScTidy tables. R joins two HC tables
(``analyze_pyscenic_modules()$df`` and ``select_pyscenic_candidates()$df``);
the native ``select_pyscenic_candidates`` output already contains every
module column plus the candidate flag, so it is the single HC ``table``.
Column correspondence (R -> native): ``hc_eligible`` -> ``hc_tree_eligible``,
``hc_mean_auc`` -> ``mean_auc``, ``hc_delta_auc`` -> ``delta_auc``,
``hc_rss`` -> ``rss``, ``hc_module`` -> ``module``, ``hc_row_order`` ->
``row_order``, ``hc_nearest_group_gap`` -> ``nearest_group_gap``,
``hc_candidate`` = ``hc_difference_candidate`` -> ``candidate_exploratory``.
``hc_selection_rank`` is not a native column and is added with the R
definition. Pseudotime is ``analyze_pyscenic_pseudotime_by_cell`` output (its dict or
its ``association_df``).
"""
import copy
from collections.abc import Mapping
import numbers

import numpy as np
import pandas as pd
from sctidy._threads import single_threaded
from sctidy._boundary import sctidy_io


_HC_REQUIRED = ['regulon', 'cell_group', 'hc_tree_eligible', 'mean_auc', 'delta_auc', 'rss', 'module',
                'row_order', 'nearest_group_gap', 'candidate_exploratory']
_PT_REQUIRED = ['regulon', 'cell_group', 'pt_rho', 'pt_fdr', 'pt_dynamic']
_ADDED = ['hc_selection_rank', 'hc_evidence', 'pt_max_abs_rho', 'pt_min_fdr', 'pt_any_dynamic',
          'pseudotime_evidence', 'evidence_count', 'evidence_tier', 'evidence_sources']


def _flag(value, name):
    if not isinstance(value, (bool, np.bool_)):
        raise ValueError(f'`{name}` must be TRUE or FALSE.')
    return bool(value)


def _number(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real) or not np.isfinite(value):
        raise ValueError(f'`{name}` must be a single finite number.')
    return value


def _strings(series, name):
    if any(not isinstance(x, str) or not x.strip() for x in series):
        raise ValueError(f'{name} must contain nonblank string labels')


def _logical(series, name):
    """Boolean column, missing allowed (R logical NA); returned as nullable boolean."""
    if pd.api.types.is_bool_dtype(series.dtype):
        return pd.array(series, dtype='boolean')
    if series.dtype == object and all(pd.isna(x) or isinstance(x, (bool, np.bool_)) for x in series):
        return pd.array([pd.NA if pd.isna(x) else bool(x) for x in series], dtype='boolean')
    raise TypeError(f'{name} must be logical (booleans, missing allowed)')


def _real(series, name):
    if pd.api.types.is_bool_dtype(series.dtype) or not pd.api.types.is_numeric_dtype(series.dtype):
        raise TypeError(f'{name} must be numeric')
    return pd.to_numeric(series).astype('Float64').to_numpy(dtype=float, na_value=np.nan)


def _sort_values(series):
    """R ordering key: factor codes for categoricals, else C-locale (code point) strings."""
    if isinstance(series.dtype, pd.CategoricalDtype):
        return series.cat.codes.to_numpy()
    return series.astype(str).to_numpy()


def _selection_rank(table, candidate):
    """R select_pyscenic_candidates rank: per group, candidates by -rss, -delta_auc, regulon; NA otherwise."""
    rss, delta = _real(table['rss'], 'rss'), _real(table['delta_auc'], 'delta_auc')
    regulon = _sort_values(table['regulon'])
    groups = table['cell_group'].astype(str).to_numpy()
    rank = np.full(len(table), np.nan)
    for group in pd.unique(groups):
        rows = np.flatnonzero((groups == group) & candidate)
        if not len(rows):
            continue
        # NA last for both numeric keys, as R order(na.last = TRUE) on -x.
        neg_rss, neg_delta = -rss[rows], -delta[rows]
        keys = (regulon[rows], np.isnan(neg_delta), np.where(np.isnan(neg_delta), 0.0, neg_delta),
                np.isnan(neg_rss), np.where(np.isnan(neg_rss), 0.0, neg_rss))
        ordered = rows[np.lexsort(keys)]
        rank[ordered] = np.arange(1, len(rows) + 1)
    return pd.array([pd.NA if np.isnan(v) else int(v) for v in rank], dtype='Int64')


def _association(pseudotime):
    if isinstance(pseudotime, Mapping):
        if not isinstance(pseudotime.get('association_df'), pd.DataFrame):
            raise ValueError('`pseudotime` must be the analyze_pyscenic_pseudotime_by_cell dict with `association_df`, '
                             'or that DataFrame.')
        pseudotime = pseudotime['association_df']
    if not isinstance(pseudotime, pd.DataFrame) or not pseudotime.columns.is_unique:
        raise ValueError('`pseudotime` must be the analyze_pyscenic_pseudotime_by_cell dict with `association_df`, '
                         'or that DataFrame.')
    pt = pseudotime
    if 'cell_group' not in pt:
        # Legacy schema: celltype is the group label; State is only aggregated over.
        if 'celltype' not in pt:
            raise ValueError('`pseudotime` association_df must have either `cell_group` or `celltype`.')
        # R uses as.character(celltype); only string labels convert identically.
        if any(not pd.isna(x) and not isinstance(x, str) for x in pt['celltype']):
            raise ValueError('legacy `celltype` labels must be strings (R as.character is not reproduced)')
        pt = pt.assign(cell_group=pt['celltype'])
    missing = [c for c in _PT_REQUIRED if c not in pt]
    if missing:
        raise ValueError(f'`pseudotime` association_df is missing columns: {", ".join(missing)}')
    for c in ('regulon', 'cell_group'):
        # Joining character keys with non-character keys is an error in R/dplyr.
        if any(not pd.isna(x) and not isinstance(x, str) for x in pt[c]):
            raise TypeError(f'pseudotime {c} must contain string labels')
    return pt


def _summarise_pt(pt):
    """Per regulon x cell_group: max |rho|, min FDR (non-finite -> NA) and any dynamic State."""
    abs_rho = np.abs(_real(pt['pt_rho'], 'pt_rho'))
    fdr = _real(pt['pt_fdr'], 'pt_fdr')
    dynamic = _logical(pt['pt_dynamic'], 'pt_dynamic').fillna(False).to_numpy(dtype=bool)
    keys = list(zip(pt['regulon'], pt['cell_group']))
    index = {}
    for i, key in enumerate(keys):
        if not any(pd.isna(k) for k in key):     # NA keys never match an HC row
            index.setdefault(key, []).append(i)

    def extreme(values, fn):
        values = values[~np.isnan(values)]
        if not len(values):
            return np.nan
        value = fn(values)
        return value if np.isfinite(value) else np.nan

    return {key: (extreme(abs_rho[rows], np.max), extreme(fdr[rows], np.min), bool(dynamic[rows].any()))
            for key, rows in index.items()}


@sctidy_io
@single_threaded
def integrate_pyscenic_evidence(table, pseudotime=None, *, hc_min_gap=0, hc_require_candidate=True,
                                hc_require_module=True, pseudotime_require_dynamic=True):
    """Combine HC and pseudotime evidence on the same regulon x cell_group row (R port).

    ``table`` is the native ``select_pyscenic_candidates`` output (all module
    rows). HC evidence = ``hc_tree_eligible`` & (``candidate_exploratory`` if
    ``hc_require_candidate``) & (non-NA ``module`` if ``hc_require_module``) &
    ``nearest_group_gap > hc_min_gap``; missing flags/gaps count as False.
    ``pseudotime`` (``analyze_pyscenic_pseudotime_by_cell`` dict or its
    ``association_df``; legacy ``celltype`` instead of ``cell_group`` accepted)
    is aggregated over States: ``pt_max_abs_rho``, ``pt_min_fdr`` (non-finite
    -> NaN) and ``pt_any_dynamic`` (NA when the pair has no pseudotime row).
    Pseudotime evidence is ``pt_any_dynamic`` or, with
    ``pseudotime_require_dynamic=False``, a defined ``pt_max_abs_rho``.
    Pseudotime pairs absent from ``table`` are dropped, as in R's left join.

    Returns a dict like the R list: ``integrated_df`` (every input row, order,
    index and column, plus ``hc_selection_rank``, ``hc_evidence``,
    ``pt_max_abs_rho``, ``pt_min_fdr``, ``pt_any_dynamic``,
    ``pseudotime_evidence``, ``evidence_count``, ``evidence_tier``,
    ``evidence_sources``), ``tier1_regulons`` / ``tier2_regulons`` (rows of
    each tier ordered by ``hc_selection_rank`` (NA last) then regulon, new
    RangeIndex) and ``settings``. Same-row co-occurrence is prioritization,
    not independent validation. Inputs are not modified; nothing is saved.

    Parameters
    ----------
    table : required
        ``select_pyscenic_candidates`` output (requires ``regulon``, ``cell_group``,
        ``hc_tree_eligible``, ``mean_auc``, ``delta_auc``, ``rss``, ``module``, ``row_order``,
        ``nearest_group_gap``, ``candidate_exploratory``; unique regulon x group keys).
    pseudotime : default None
        Optional ``analyze_pyscenic_pseudotime_by_cell`` result dict or its ``association_df``
        (requires ``regulon``, ``cell_group`` or legacy ``celltype``, ``pt_rho``, ``pt_fdr``,
        ``pt_dynamic``). ``None`` gives no pseudotime evidence.
    hc_min_gap : default 0
        Finite number; HC evidence requires ``nearest_group_gap > hc_min_gap`` (missing gaps fail).
    hc_require_candidate : default True
        Strict bool; ``True`` requires ``candidate_exploratory`` for HC evidence.
    hc_require_module : default True
        Strict bool; ``True`` requires a non-NA ``module`` for HC evidence.
    pseudotime_require_dynamic : default True
        Strict bool; ``True`` requires any State to be ``pt_dynamic``; ``False`` accepts any
        defined ``pt_max_abs_rho``.

    Returns
    -------
    ``dict`` with keys ``integrated_df`` (all input rows plus ``hc_selection_rank``,
    ``hc_evidence``, ``pt_max_abs_rho``, ``pt_min_fdr``, ``pt_any_dynamic``,
    ``pseudotime_evidence``, ``evidence_count``, ``evidence_tier``, ``evidence_sources``),
    ``tier1_regulons`` and ``tier2_regulons`` (rows of each tier ordered by ``hc_selection_rank``,
    NA last, then regulon) and ``settings`` (dict).

    Examples
    --------
    >>> from sctidy.sc_regulon_evidence import integrate_pyscenic_evidence
    >>> evidence = integrate_pyscenic_evidence(candidates, pseudotime_res)
    >>> tier1 = evidence['tier1_regulons']
    """
    if not isinstance(table, pd.DataFrame) or not table.columns.is_unique:
        raise TypeError('table must be a DataFrame with unique columns')
    _number(hc_min_gap, 'hc_min_gap')
    hc_require_candidate = _flag(hc_require_candidate, 'hc_require_candidate')
    hc_require_module = _flag(hc_require_module, 'hc_require_module')
    pseudotime_require_dynamic = _flag(pseudotime_require_dynamic, 'pseudotime_require_dynamic')
    missing = [c for c in _HC_REQUIRED if c not in table]
    if missing:
        raise ValueError(f'table is missing columns: {", ".join(missing)} '
                         '(expected select_pyscenic_candidates output)')
    collision = [c for c in _ADDED if c in table]
    if collision:
        raise ValueError(f'evidence output column collision: {", ".join(collision)}')
    for c in ('regulon', 'cell_group'):
        _strings(table[c], c)
    keys = list(zip(table['regulon'].astype(str), table['cell_group'].astype(str)))
    if len(set(keys)) != len(keys):
        raise ValueError('duplicate regulon/cell_group keys (R join relationship is one-to-one)')
    eligible = _logical(table['hc_tree_eligible'], 'hc_tree_eligible').fillna(False).to_numpy(dtype=bool)
    candidate = _logical(table['candidate_exploratory'], 'candidate_exploratory').fillna(False).to_numpy(dtype=bool)
    gap = _real(table['nearest_group_gap'], 'nearest_group_gap')
    module_present = table['module'].notna().to_numpy(dtype=bool)
    rank = _selection_rank(table, candidate)

    hc = eligible & (candidate | (not hc_require_candidate)) & (module_present | (not hc_require_module))
    hc &= np.where(np.isnan(gap), -np.inf, gap) > hc_min_gap      # coalesce(gap, -Inf) > hc_min_gap

    n = len(table)
    if pseudotime is not None:
        summary = _summarise_pt(_association(pseudotime))
        found = [summary.get(key) for key in keys]
        max_rho = np.array([np.nan if v is None else v[0] for v in found], dtype=float)
        min_fdr = np.array([np.nan if v is None else v[1] for v in found], dtype=float)
        any_dynamic = pd.array([pd.NA if v is None else v[2] for v in found], dtype='boolean')
        pt = (any_dynamic.fillna(False).to_numpy(dtype=bool) if pseudotime_require_dynamic
              else ~np.isnan(max_rho))
    else:
        max_rho, min_fdr = np.full(n, np.nan), np.full(n, np.nan)
        any_dynamic = pd.array(np.zeros(n, dtype=bool), dtype='boolean')
        pt = np.zeros(n, dtype=bool)

    out = table.copy(deep=True)
    for c in out.select_dtypes(include='object'):
        out[c] = [copy.deepcopy(x) for x in table[c]]
    out.attrs = copy.deepcopy(table.attrs)
    count = hc.astype(int) + pt.astype(int)
    out['hc_selection_rank'] = rank
    out['hc_evidence'] = hc
    out['pt_max_abs_rho'] = max_rho
    out['pt_min_fdr'] = min_fdr
    out['pt_any_dynamic'] = any_dynamic
    out['pseudotime_evidence'] = pt
    out['evidence_count'] = count
    out['evidence_tier'] = np.where(count == 2, 'Tier1_both',
                                    np.where(count == 1, 'Tier2_single_line', 'no_evidence')).astype(object)
    out['evidence_sources'] = np.where(hc & pt, 'HC,pseudotime',
                                       np.where(hc, 'HC', np.where(pt, 'pseudotime', ''))).astype(object)

    # dplyr::arrange(desc(evidence_count), hc_selection_rank, regulon): stable, NA rank last.
    rank_values = rank.to_numpy(dtype=float, na_value=np.nan)
    order = np.lexsort((_sort_values(out['regulon']), np.where(np.isnan(rank_values), 0.0, rank_values),
                        np.isnan(rank_values), -count))
    tiers = {}
    for tier in ('Tier1_both', 'Tier2_single_line'):
        rows = order[out['evidence_tier'].to_numpy()[order] == tier]
        tiers[tier] = out.iloc[rows].reset_index(drop=True)
    settings = dict(hc_min_gap=hc_min_gap, hc_require_candidate=hc_require_candidate,
                    hc_require_module=hc_require_module, pseudotime_require_dynamic=pseudotime_require_dynamic,
                    has_pseudotime_data=pseudotime is not None, n_total_rows=n,
                    n_tier1=len(tiers['Tier1_both']), n_tier2=len(tiers['Tier2_single_line']))
    return dict(integrated_df=out, tier1_regulons=tiers['Tier1_both'], tier2_regulons=tiers['Tier2_single_line'],
                settings=settings)
