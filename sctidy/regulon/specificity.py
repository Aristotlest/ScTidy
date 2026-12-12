"""Native table summaries, cell-weighted RSS and one global hierarchical tree."""
import copy
import numbers

import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon

from sctidy._r.hclust import DIST_METHODS, LINKAGE_METHODS, r_cutree, r_dist, r_hclust, r_linkage_name
from sctidy.regulon.regulon_io import _auc
from sctidy._utils.tidy_table import _table_ids as _ids, _real_values as _numeric
from sctidy._utils.checks import _positive_integral as _positive_int
from sctidy.core._threads import single_threaded
from sctidy.core.plot_data import _plot_data_decorator as plot_data


def _mean(values):
    """Mean of finite nonnegative AUC without overflowing its sum."""
    scale = float(np.max(values))
    return float(np.mean(values / scale) * scale) if scale else 0.0


def _zscore(values):
    """Sample z-scores for nonnegative values without overflowing variance."""
    scale = float(np.max(values))
    scaled = values / scale if scale else values
    sd = np.std(scaled, ddof=1)
    return None if sd == 0 else (scaled - scaled.mean()) / sd


def _inputs(auc, metadata, cell_type_column, sample_column, min_cells, cell_policy):
    a = _auc(auc)
    _positive_int(min_cells, 'min_cells_per_sample_group')
    if not isinstance(cell_policy, str) or cell_policy != 'exact':
        raise ValueError("only cell_policy='exact' is supported")
    if not isinstance(metadata, pd.DataFrame) or not metadata.columns.is_unique:
        raise TypeError('metadata must be a DataFrame with unique columns')
    _ids(metadata.index, 'metadata index')
    if set(auc.index) != set(metadata.index):
        raise ValueError('AUC and metadata must have the exact same barcode set')
    for col in (cell_type_column, sample_column):
        if col is None and col == sample_column:
            continue
        if not isinstance(col, str) or not col.strip() or col not in metadata:
            raise ValueError('group/sample column must name an existing column')
        _ids(pd.unique(metadata[col]), f'metadata {col}')
    if cell_type_column is None:
        raise ValueError('cell_type_column cannot be None')
    a = a[auc.index.get_indexer(metadata.index)]
    g = metadata[cell_type_column].to_numpy(copy=True)
    s = None if sample_column is None else metadata[sample_column].to_numpy(copy=True)
    return a, g, s, list(pd.unique(g)), None if s is None else list(pd.unique(s))


def _summary(auc, metadata, cell_type_column, sample_column, min_cells, cell_policy):
    a, g, s, groups, samples = _inputs(auc, metadata, cell_type_column, sample_column, min_cells, cell_policy)
    rows, sample_rows = [], []
    for j, reg in enumerate(auc.columns):
        means = np.full((len(groups), len(samples) if samples is not None else 1), np.nan)
        valid_counts = np.zeros_like(means, dtype=int)
        total_counts = np.zeros_like(means, dtype=int)
        for gi, group in enumerate(groups):
            for si, sample in enumerate(samples if samples is not None else [None]):
                mask = (g == group) if s is None else (g == group) & (s == sample)
                vals = a[mask, j]
                n = int(np.isfinite(vals).sum())
                total_counts[gi, si] = len(vals)
                valid_counts[gi, si] = n
                qualified = n >= min_cells
                mean = _mean(vals[np.isfinite(vals)]) if qualified else np.nan
                means[gi, si] = mean
                sample_rows.append(dict(regulon=reg, cell_group=group, sample_id=sample,
                    n_cells_total=len(vals), n_cells_valid=n, valid_fraction=n / len(vals) if len(vals) else np.nan,
                    sample_group_eligible=qualified, mean_auc=mean))
        for gi, group in enumerate(groups):
            participating = np.isfinite(means[gi])
            comparable, directions, rest_support = [], [], []
            if samples is not None:
                for si in range(len(samples)):
                    other = np.delete(means[:, si], gi)
                    other = other[np.isfinite(other)]
                    if participating[si] and len(other):
                        comparable.append(si)
                        directions.append(means[gi, si] > _mean(other))
                        rest_support.append(len(other))
            rows.append(dict(regulon=reg, cell_group=group,
                mean_auc=_mean(means[gi, participating]) if participating.any() else np.nan,
                n_cells_total=int(total_counts[gi].sum()), n_cells_valid=int(valid_counts[gi].sum()),
                n_cells_participating=int(valid_counts[gi, participating].sum()),
                n_samples_participating=int(participating.sum()) if samples is not None else pd.NA,
                n_comparable_samples=len(comparable) if samples is not None else pd.NA,
                paired_consistency=float(np.mean(directions)) if directions else np.nan,
                comparable_rest_groups_min=min(rest_support) if rest_support else pd.NA,
                comparable_rest_groups_max=max(rest_support) if rest_support else pd.NA))
    result = pd.DataFrame(rows)
    for c in ('n_samples_participating', 'n_comparable_samples', 'comparable_rest_groups_min', 'comparable_rest_groups_max'):
        result[c] = pd.array(result[c], dtype='Int64')
    params = dict(group_mean_mode='cell_weighted' if s is None else 'sample_balanced',
                  sample_column=sample_column, min_cells_per_sample_group=min_cells)
    result.attrs.update(params)
    sample_result = pd.DataFrame(sample_rows)
    sample_result.attrs.update(params)
    return result, sample_result, (a, g, s, groups, samples)


@plot_data
@single_threaded
def summarize_pyscenic_auc(auc, metadata, *, cell_type_column='celltype', sample_column='sample_id', level='group', min_cells_per_sample_group=1, cell_policy='exact'):
    """Summarize observed groups with sample-balanced means by default.

    sample level includes the full observed group x observed sample x regulon
    grid, including absent combinations; its sample column is ``sample_id``
    (whatever ``sample_column`` is called). No metadata columns are modified/stored.

    Parameters
    ----------
    auc : required
        Cells x regulons ``pandas.DataFrame`` of finite nonnegative AUC values (NA allowed) with
        unique nonblank string labels.
    metadata : required
        Barcode-indexed ``pandas.DataFrame`` with the same barcode set as ``auc``; AUC is reordered
        to metadata order.
    cell_type_column : default 'celltype'
        Metadata column with the cell groups (nonblank string values); cannot be ``None``.
    sample_column : default 'sample_id'
        Metadata column with sample IDs; ``None`` requests cell-weighted group means without sample
        support.
    level : default 'group'
        ``'group'`` (one row per regulon x group) or ``'sample'`` (full observed group x sample x
        regulon grid, including absent combinations; requires ``sample_column``).
    min_cells_per_sample_group : default 1
        Positive integer minimum number of valid (non-NA) cells for a sample x group x regulon mean
        to be computed.
    cell_policy : default 'exact'
        Only ``'exact'`` is supported (barcode sets must match exactly).

    Returns
    -------
    ``pandas.DataFrame``. For ``level='group'``: ``regulon``, ``cell_group``, ``mean_auc``,
    ``n_cells_total``, ``n_cells_valid``, ``n_cells_participating``, ``n_samples_participating``,
    ``n_comparable_samples``, ``paired_consistency``, ``comparable_rest_groups_min``,
    ``comparable_rest_groups_max``. For ``level='sample'``: ``regulon``, ``cell_group``,
    ``sample_id``, ``n_cells_total``, ``n_cells_valid``, ``valid_fraction``,
    ``sample_group_eligible``, ``mean_auc``. ``attrs`` records the mean mode, sample column and
    minimum cell count. For a user call with ``level='sample'`` it is a ``sctidy_plot_table`` (see
    ``sctidy.core.plot_data``) drawn with ``.plot_pyscenic_sample_diagnostics()``.

    Examples
    --------
    >>> from sctidy.regulon.specificity import summarize_pyscenic_auc
    >>> sample_summary = summarize_pyscenic_auc(auc_matrix, cell_metadata, level='sample')
    """
    if not isinstance(level, str) or level not in ('group', 'sample'):
        raise ValueError('level must be group or sample')
    group, sample, _ = _summary(auc, metadata, cell_type_column, sample_column, min_cells_per_sample_group, cell_policy)
    if level == 'sample' and sample_column is None:
        raise ValueError('sample level requires an explicit sample column')
    return group if level == 'group' else sample


@single_threaded
def analyze_pyscenic_modules(auc, metadata, *, cell_type_column='celltype', sample_column='sample_id', min_cells_per_sample_group=1, row_cluster_k=None, row_distance_method='euclidean', row_hclust_method='complete', cell_policy='exact', leaf_order='lexical'):
    """Add RSS, equal-other-group effects, ddof=1 z scores and global HC.

    HC means hierarchical clustering, not high confidence. Single-sample results
    remain exploratory. RSS is cell weighted and uses each regulon's observed
    cells only. None k uses observed group count except one eligible row -> 1.
    leaf_order='lexical' (default) clusters regulons in sorted order, so module
    and row_order are invariant to AUC column permutation; 'input' clusters in
    AUC column order like R stats::hclust in analyze_pyscenic_modules.R, which
    reproduces R's leaf order (row_order) and first-seen module numbering.
    row_distance_method / row_hclust_method accept every R stats::dist (minkowski
    with R's default p=2) and stats::hclust method ('ward' = R ward.D2, 'ward_d' = R ward.D); the tree is a port of R's
    dist/hclust/cutree (first-minimum ties, hcass2 order), not scipy linkage.

    Parameters
    ----------
    auc : required
        Cells x regulons AUC ``pandas.DataFrame`` (finite nonnegative or NA; unique string labels).
    metadata : required
        Barcode-indexed ``pandas.DataFrame`` with exactly the same barcodes as ``auc``.
    cell_type_column : default 'celltype'
        Metadata column with the cell groups.
    sample_column : default 'sample_id'
        Metadata sample column; ``None`` uses cell-weighted means (main HC eligibility then
        unavailable).
    min_cells_per_sample_group : default 1
        Positive integer minimum valid cells per sample x group x regulon.
    row_cluster_k : default None
        Positive integer number of modules to cut the tree into; ``None`` uses the observed group
        count (or 1 when only one regulon is eligible). Values above the eligible regulon count
        raise.
    row_distance_method : default 'euclidean'
        R ``dist`` method: ``'euclidean'``, ``'maximum'``, ``'manhattan'``, ``'canberra'``,
        ``'binary'`` or ``'minkowski'`` (p=2).
    row_hclust_method : default 'complete'
        Linkage (R ``hclust`` port): ``'ward_d'`` (R ``ward.D``), ``'single'``, ``'complete'``,
        ``'average'``, ``'mcquitty'``, ``'median'``, ``'centroid'`` or ``'ward'`` (R ``ward.D2``).
    cell_policy : default 'exact'
        Only ``'exact'`` is supported.
    leaf_order : default 'lexical'
        ``'lexical'`` clusters regulons in sorted order (results invariant to AUC column order);
        ``'input'`` clusters in AUC column order, reproducing R's leaf order and module numbering.

    Returns
    -------
    ``dict`` with R's eight list elements (analyze_pyscenic_modules.R): ``df`` (long regulon x
    group ``pandas.DataFrame``: the group-summary columns plus ``rest_mean_auc``,
    ``n_rest_groups``, ``delta_auc``, ``nearest_group_gap``, ``rss``, ``rss_reason``,
    ``rss_n_cells_valid``, ``rss_target_n_cells_valid``, ``rss_target_coverage``,
    ``rss_n_samples_valid``, ``rss_target_n_samples_valid``, ``mean_auc_z``, ``hc_tree_eligible``,
    ``hc_tree_reason``, ``module``, ``row_order``, ``hc_main_eligible``, ``rss_rank``; ``attrs``
    records the settings), ``group_mean_matrix`` and ``group_z_matrix`` (regulon x group; z is NaN
    for HC-ineligible regulons), ``modules`` (one row per regulon: ``module``, ``row_order``,
    ``hc_tree_eligible``, ``dominant_group``, ``dominant_tie``, ``dominant_groups``),
    ``module_summary`` (module x group ``n_regulons``, ``mean_z``, ``mean_rss``,
    ``mean_delta_auc``, ``dominant``), ``diagnostics`` (dict of counts and notes), ``settings``
    (dict) and ``sample_summary`` (sample x group ``n_cells``, ``meets_threshold``; empty without
    ``sample_column``). ``select_pyscenic_candidates``, ``prepare_pyscenic_modules_heatmap`` and
    ``analyze_pyscenic_conditions(module_table=)`` accept the whole dict.

    Examples
    --------
    >>> from sctidy.regulon.specificity import analyze_pyscenic_modules
    >>> module_result = analyze_pyscenic_modules(auc_matrix, cell_metadata, cell_type_column='celltype', sample_column='sample_id')
    """
    if not isinstance(leaf_order, str) or leaf_order not in ('lexical', 'input'):
        raise ValueError("leaf_order must be 'lexical' or 'input'")
    if not isinstance(row_distance_method, str) or row_distance_method not in DIST_METHODS:
        raise ValueError(f'row_distance_method must be one of {", ".join(DIST_METHODS)}')
    if not isinstance(row_hclust_method, str) or row_hclust_method not in LINKAGE_METHODS:
        raise ValueError(f'row_hclust_method must be one of {", ".join(LINKAGE_METHODS)}')
    if row_cluster_k is not None:
        _positive_int(row_cluster_k, 'row_cluster_k')
    out, _, (a, g, s, groups, samples) = _summary(auc, metadata, cell_type_column, sample_column, min_cells_per_sample_group, cell_policy)
    eligible, zrows = [], []
    module_map, order_map = {}, {}
    extra = []
    for j, reg in enumerate(auc.columns):
        sub = out[out.regulon == reg]
        means = sub.mean_auc.to_numpy()
        finite = np.isfinite(means)
        reason = ('fewer_than_two_groups' if len(groups) < 2 else 'missing_group_mean' if not finite.all()
                  else 'zero_group_mass' if not np.any(means > 0) else None)
        z = _zscore(means) if reason is None else np.full(len(groups), np.nan)
        if reason is None and z is None:
            reason = 'constant_group_mean'
            z = np.full(len(groups), np.nan)
        if reason is None:
            eligible.append(reg)
            zrows.append(z)
        observed = np.isfinite(a[:, j])
        mass = a[observed, j]
        # Scaling before normalization prevents overflow for large finite AUC.
        p = mass / mass.max() if len(mass) and mass.max() > 0 else None
        for gi, group in enumerate(groups):
            other = np.delete(means, gi)
            other = other[np.isfinite(other)]
            mask = (g == group) & observed
            n = int(mask.sum())
            total = int((g == group).sum())
            rss_reason = 'all_auc_missing' if not observed.any() else 'total_auc_zero' if p is None else 'target_no_observed_cells' if n == 0 else None
            rss = np.nan
            if rss_reason is None:
                q = (g[observed] == group).astype(float)
                rss = float(1 - jensenshannon(p, q, base=None))
            extra.append(dict(rest_mean_auc=_mean(other) if len(other) else np.nan,
                n_rest_groups=len(other), delta_auc=means[gi] - _mean(other) if len(other) else np.nan,
                nearest_group_gap=means[gi] - other.max() if len(other) else np.nan,
                rss=rss, rss_reason=rss_reason, rss_n_cells_valid=int(observed.sum()),
                rss_target_n_cells_valid=n, rss_target_coverage=n / total,
                rss_n_samples_valid=int(len(pd.unique(s[observed]))) if s is not None else pd.NA,
                rss_target_n_samples_valid=int(len(pd.unique(s[mask]))) if s is not None else pd.NA,
                mean_auc_z=z[gi], hc_tree_eligible=reason is None, hc_tree_reason=reason))
    out = pd.concat([out, pd.DataFrame(extra)], axis=1)
    n = len(eligible)
    k = (1 if n == 1 else len(groups)) if row_cluster_k is None else row_cluster_k
    if n and k > n:
        raise ValueError('row_cluster_k exceeds the eligible regulon count; choose k explicitly')
    if n:
        # Lexical order stabilizes ties under input column permutations; 'input'
        # keeps AUC column order, matching R hclust's index-based leaf placement.
        ix = np.argsort(eligible) if leaf_order == 'lexical' else np.arange(len(eligible))
        labels = np.asarray(eligible)[ix]
        zmat = np.asarray(zrows)[ix]
        if n > 1:
            merge, _, leaves = r_hclust(r_dist(zmat, row_distance_method), r_linkage_name(row_hclust_method))
            cuts = r_cutree(merge, k)
        else:
            leaves, cuts = np.array([0]), np.array([1])
        remap = {}
        for order, leaf in enumerate(leaves, 1):
            label = cuts[leaf]
            remap.setdefault(int(label), len(remap) + 1)
            module_map[labels[leaf]] = remap[int(label)]
            order_map[labels[leaf]] = order
    out['module'] = pd.array(out.regulon.map(module_map), dtype='Int64')
    out['row_order'] = pd.array(out.regulon.map(order_map), dtype='Int64')
    out['hc_main_eligible'] = out.hc_tree_eligible & out.n_samples_participating.ge(2).fillna(False)
    out['rss_rank'] = out.groupby('cell_group', sort=False, observed=True).rss.rank(method='min', ascending=False)
    settings = dict(cell_type_column=cell_type_column, sample_column=sample_column,
        column_levels=list(groups), row_cluster_k=k if n else None, row_cluster_k_requested=row_cluster_k,
        row_distance_method=row_distance_method, row_hclust_method=row_hclust_method,
        min_cells_per_sample_group=min_cells_per_sample_group,
        group_mean_mode='cell_weighted' if s is None else 'sample_balanced',
        rss='1 - sqrt(JS) natural log, pyscenic/rss.py', rss_weighting='observed_cells',
        hc_backend='R stats dist/hclust/cutree port', z_ddof=1, leaf_order=leaf_order)
    out.attrs.update(settings)
    return dict(df=out, **_module_tables(out, groups), diagnostics=_diagnostics(out, a, g, groups, k if n else None),
                settings=settings, sample_summary=_sample_summary(g, s, groups, samples, min_cells_per_sample_group))


def _matrix(table, column, groups):
    """Regulon x group matrix of ``column`` (regulons in input order, groups in ``groups`` order)."""
    wide = table.pivot(index='regulon', columns='cell_group', values=column)
    wide = wide.reindex(index=pd.unique(table.regulon), columns=groups)
    wide.index.name, wide.columns.name = 'regulon', 'cell_group'
    return wide.astype(float)


def _module_tables(table, groups):
    """R ``group_mean_matrix``, ``group_z_matrix``, ``modules`` and ``module_summary``."""
    z = _matrix(table, 'mean_auc_z', groups)
    first = table.drop_duplicates('regulon').set_index('regulon')
    rows = []
    for regulon in z.index:
        values = z.loc[regulon].to_numpy(float)
        eligible = bool(first.at[regulon, 'hc_tree_eligible'])
        top = [g for g, v in zip(groups, values) if eligible and len(groups) >= 2 and np.isfinite(v)
               and v == np.nanmax(values)]
        rows.append(dict(regulon=regulon, module=first.at[regulon, 'module'],
                         row_order=first.at[regulon, 'row_order'], hc_tree_eligible=eligible,
                         dominant_group=top[0] if len(top) == 1 else None,
                         dominant_tie=len(top) > 1, dominant_groups='|'.join(top) if top else None))
    modules = pd.DataFrame(rows, columns=['regulon', 'module', 'row_order', 'hc_tree_eligible',
                                          'dominant_group', 'dominant_tie', 'dominant_groups'])
    modules['module'] = pd.array(modules.module, dtype='Int64')
    modules['row_order'] = pd.array(modules.row_order, dtype='Int64')
    modules = modules.assign(_missing=modules.row_order.isna()).sort_values(
        ['_missing', 'row_order', 'regulon'], kind='stable').drop(columns='_missing').reset_index(drop=True)
    members = table[table.hc_tree_eligible & table.module.notna()]
    summary = []
    for module in sorted(set(members.module.astype(int))):
        part = members[members.module.astype(int) == module]
        n_regulons = part.regulon.nunique()
        for group in groups:
            cells = part[part.cell_group == group]
            summary.append(dict(module=module, cell_group=group, n_regulons=n_regulons,
                                mean_z=float(cells.mean_auc_z.mean()),
                                mean_rss=float(cells.rss.mean()) if cells.rss.notna().any() else np.nan,
                                mean_delta_auc=float(cells.delta_auc.mean())
                                if cells.delta_auc.notna().any() else np.nan))
    summary = pd.DataFrame(summary, columns=['module', 'cell_group', 'n_regulons', 'mean_z', 'mean_rss',
                                             'mean_delta_auc'])
    summary['module'] = pd.array(summary.module, dtype='Int64')
    summary['dominant'] = summary.mean_z.eq(summary.groupby('module').mean_z.transform('max'))
    return dict(group_mean_matrix=_matrix(table, 'mean_auc', groups), group_z_matrix=z,
                modules=modules, module_summary=summary)


def _diagnostics(table, a, g, groups, k):
    """R ``diagnostics`` bookkeeping that applies here (barcode sets must match exactly)."""
    first = table.drop_duplicates('regulon')
    reasons = first.hc_tree_reason.value_counts().to_dict()
    missing = ~np.isfinite(a)
    out = dict(n_cells_used=len(g), n_regulons=len(first), n_groups=len(groups), group_levels=list(groups),
               group_counts={group: int((g == group).sum()) for group in groups},
               n_eligible=int(first.hc_tree_eligible.sum()),
               n_excluded={str(key): int(value) for key, value in reasons.items()},
               resolved_row_cluster_k=k,
               rss_note='cell-weighted raw-AUC RSS; not sample-balanced; not inferential',
               module_note='modules cluster across-group mean AUC, not cell types',
               sample_consistency_available=bool(table.n_comparable_samples.notna().any()),
               exploratory=True)
    if missing.any():
        out['auc_missingness'] = dict(n_missing_values=int(missing.sum()),
                                      n_regulons_with_missing=int(missing.any(axis=0).sum()))
    return out


def _sample_summary(g, s, groups, samples, min_cells):
    """R ``sample_summary``: total cells per sample x group (not regulon specific).

    Samples follow first appearance after cells are ordered by group, as R does.
    """
    columns = ['sample_id', 'cell_group', 'n_cells', 'meets_threshold']
    if s is None:
        return pd.DataFrame(columns=columns)
    rank = {group: i for i, group in enumerate(groups)}
    by_group = np.argsort([rank[v] for v in g], kind='stable')
    samples = list(pd.unique(s[by_group]))
    rows = [dict(sample_id=sample, cell_group=group, n_cells=int(((s == sample) & (g == group)).sum()))
            for group in groups for sample in samples]
    out = pd.DataFrame(rows, columns=columns[:3])
    out['meets_threshold'] = out.n_cells >= min_cells
    return out


def _analysis_table(value, name):
    """The long ``df`` of an ``analyze_pyscenic_modules`` result, or a DataFrame given directly."""
    if isinstance(value, dict):
        if not isinstance(value.get('df'), pd.DataFrame):
            raise TypeError(f'{name} must be the analyze_pyscenic_modules result or its df')
        return value['df']
    return value


def _bound(value, name, unit=False):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real) or not np.isfinite(value):
        raise ValueError(f'{name} must be a finite real number')
    if unit and not 0 <= value <= 1:
        raise ValueError(f'{name} must be in [0, 1]')


@single_threaded
def select_pyscenic_candidates(table, *, min_delta_auc=0, min_rss=None, min_consistency=None, min_comparable_samples=2, min_nearest_group_gap=None, group_specificity='above_rest'):
    """Retain every row; add R ``select_pyscenic_candidates`` flags and rank.

    Port of the R candidate rule (analyze_pyscenic_modules.R):
    ``candidate_exploratory`` (R ``hc_candidate`` = ``hc_difference_candidate``)
    = ``hc_tree_eligible`` & finite ``rss`` & ``delta_auc > min_delta_auc`` &
    optional ``rss >= min_rss`` & optional gap rules. Only when
    ``min_consistency`` is given are ``paired_consistency >= min_consistency``
    and ``n_comparable_samples >= min_comparable_samples`` (both non-NA)
    required; ``min_consistency`` without sample information (no non-NA
    ``n_comparable_samples``, or ``attrs['sample_column']`` is None) raises.
    ``group_specificity`` 'highest' / 'unique_highest' require a non-NA
    ``nearest_group_gap`` >= 0 / > 0; ``min_nearest_group_gap`` requires a
    non-NA gap >= the threshold. ``candidate_rank`` (R ``hc_selection_rank``)
    ranks candidates within each cell_group by rss desc, delta_auc desc,
    regulon (code point, R C-locale order); NA for non-candidates.

    Python extension (no R column): ``candidate_main`` additionally needs
    ``hc_main_eligible`` and at least two participating and comparable samples.
    ``attrs['candidate_selection']`` holds R's ``settings`` list.

    Parameters
    ----------
    table : required
        ``analyze_pyscenic_modules`` result (the dict, or its ``df``; must contain ``regulon``,
        ``cell_group``, ``delta_auc``, ``rss``, ``paired_consistency``, ``n_comparable_samples``,
        ``n_samples_participating``, ``nearest_group_gap``, ``hc_tree_eligible``,
        ``hc_main_eligible``).
    min_delta_auc : default 0
        Finite real number; candidates require ``delta_auc > min_delta_auc`` (strict).
    min_rss : default None
        Optional value in ``[0, 1]``; candidates require ``rss >= min_rss``.
    min_consistency : default None
        Optional value in ``[0, 1]``; when given, candidates require ``paired_consistency >=
        min_consistency`` and ``n_comparable_samples >= min_comparable_samples``. Raises if the
        table has no sample information.
    min_comparable_samples : default 2
        Positive integer; only applied together with ``min_consistency``.
    min_nearest_group_gap : default None
        Optional finite real number; candidates require a non-NA ``nearest_group_gap >=
        min_nearest_group_gap``.
    group_specificity : default 'above_rest'
        ``'above_rest'`` (no gap rule), ``'highest'`` (``nearest_group_gap >= 0``) or
        ``'unique_highest'`` (``nearest_group_gap > 0``).

    Returns
    -------
    ``pandas.DataFrame`` (all input rows) with added ``candidate_exploratory`` (bool),
    ``candidate_main`` (bool; additionally requires main HC eligibility and at least two
    participating and comparable samples), ``candidate_rank`` (nullable Int64 rank within cell
    group by ``rss``, ``delta_auc``, regulon; NA for non-candidates) and recomputed ``rss_rank``.
    ``attrs['candidate_selection']`` holds the settings.

    Examples
    --------
    >>> from sctidy.regulon.specificity import select_pyscenic_candidates
    >>> candidates = select_pyscenic_candidates(module_result, min_delta_auc=0.01, group_specificity='highest')
    """
    table = _analysis_table(table, 'table')
    if not isinstance(table, pd.DataFrame) or not table.columns.is_unique:
        raise TypeError('table must be a DataFrame with unique columns')
    required = ['regulon', 'cell_group', 'delta_auc', 'rss', 'paired_consistency',
                'n_comparable_samples', 'n_samples_participating', 'nearest_group_gap',
                'hc_tree_eligible', 'hc_main_eligible']
    if any(c not in table for c in required):
        raise ValueError('candidate table is missing required analysis columns')
    for c in ('regulon', 'cell_group'):
        _ids(pd.unique(table[c]), c)
    if table.duplicated(['regulon', 'cell_group']).any():
        raise ValueError('duplicate regulon/group keys')
    for c in required[2:8]:
        v = _numeric(table[c], c)
        if c in ('rss', 'paired_consistency') and ((v < 0) | (v > 1)).any():
            raise ValueError(f'{c} must be in [0,1] or NA')
        if c.startswith('n_') and ((v < 0) | (v != np.floor(v))).any():
            # NA counts remain undefined, not zero.
            if ((v[np.isfinite(v)] < 0) | (v[np.isfinite(v)] != np.floor(v[np.isfinite(v)]))).any():
                raise ValueError(f'{c} must contain nonnegative integer counts or NA')
    for c in ('hc_tree_eligible', 'hc_main_eligible'):
        if not pd.api.types.is_bool_dtype(table[c].dtype) or table[c].isna().any():
            raise TypeError(f'{c} must contain nonmissing booleans')
    _bound(min_delta_auc, 'min_delta_auc')
    _positive_int(min_comparable_samples, 'min_comparable_samples')
    for name, v in [('min_rss', min_rss), ('min_consistency', min_consistency)]:
        if v is not None:
            _bound(v, name, True)
    if min_nearest_group_gap is not None:
        _bound(min_nearest_group_gap, 'min_nearest_group_gap')
    if not isinstance(group_specificity, str) or group_specificity not in ('above_rest', 'highest', 'unique_highest'):
        raise ValueError('invalid group_specificity')
    # R: !is.null(settings$sample_column) && any(!is.na(hc_n_comparable_samples)).
    sample_information = (table.attrs.get('sample_column', '') is not None
                          and bool(table['n_comparable_samples'].notna().any()))
    if min_consistency is not None and not sample_information:
        raise ValueError('min_consistency was supplied but no sample information with comparable samples is available')
    out = table.copy(deep=True)
    for c in out.select_dtypes(include='object'):
        out[c] = out[c].map(copy.deepcopy)
    out.attrs = copy.deepcopy(table.attrs)
    # NA comparisons (pandas NA / NaN) never pass, as R's explicit !is.na() guards.
    flag = out.hc_tree_eligible & out.rss.notna() & out.delta_auc.gt(min_delta_auc)
    if min_rss is not None:
        flag &= out.rss.ge(min_rss)
    if min_consistency is not None:
        flag &= (out.paired_consistency.ge(min_consistency)
                 & out.n_comparable_samples.ge(min_comparable_samples))
    if group_specificity == 'highest':
        flag &= out.nearest_group_gap.ge(0)
    elif group_specificity == 'unique_highest':
        flag &= out.nearest_group_gap.gt(0)
    if min_nearest_group_gap is not None:
        flag &= out.nearest_group_gap.ge(min_nearest_group_gap)
    out['candidate_exploratory'] = flag.fillna(False).astype(bool)
    out['candidate_main'] = (out.candidate_exploratory & out.hc_main_eligible & out.hc_tree_eligible
                            & out.n_samples_participating.ge(2) & out.n_comparable_samples.ge(2)).fillna(False).astype(bool)
    # R hc_selection_rank: candidates only, per group by -rss, -delta_auc, regulon.
    rank = pd.array([pd.NA] * len(out), dtype='Int64')
    keys = out[['cell_group', 'regulon', 'rss', 'delta_auc']].reset_index(drop=True)
    keys = keys[out.candidate_exploratory.to_numpy()]
    for _, part in keys.groupby('cell_group', sort=False, observed=True):
        ordered = part.sort_values(['rss', 'delta_auc', 'regulon'], ascending=[False, False, True], kind='stable')
        rank[ordered.index.to_numpy()] = np.arange(1, len(ordered) + 1)
    out['candidate_rank'] = rank
    out['rss_rank'] = out.groupby('cell_group', sort=False, observed=True).rss.rank(method='min', ascending=False)
    out.attrs['candidate_selection'] = dict(
        group_specificity=group_specificity, min_delta_auc=min_delta_auc, min_rss=min_rss,
        min_consistency=min_consistency, min_comparable_samples=int(min_comparable_samples),
        min_nearest_group_gap=min_nearest_group_gap, truncation='none',
        sample_information_available=sample_information,
        difference_candidate_definition='identical to candidate; exploratory flag, not significance')
    return out
