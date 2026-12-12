"""R oracle: sc_regulon_specificity.select_pyscenic_candidates vs r_scripts
analyze_pyscenic_modules.R ``select_pyscenic_candidates`` (sourced unchanged).

Pipeline cases: the same synthetic AUC/metadata go through R analyze_pyscenic_modules ->
select_pyscenic_candidates and the native analyze_pyscenic_modules(leaf_order='input') ->
select_pyscenic_candidates, in cell mode (no sample column) and sample mode. Groups have
3 / 2 / 1 / 3 observed samples so n_comparable_samples varies; duplicated AUC columns with
case-differing names give exact RSS/delta ties (regulon tie-break, C collation).

Fed-table cases: one hand-built table with dyadic values (thresholds hit exactly, NA rss /
delta / consistency / comparable counts, ineligible rows, NA gaps, full ties) is given to
both implementations, isolating the selection rule from the upstream statistics.

Compared exactly: candidate flag (R hc_candidate = hc_difference_candidate ->
candidate_exploratory), rank incl. NA (R hc_selection_rank -> candidate_rank), candidate
rows in R's group-then-rank order, settings (attrs['candidate_selection']), and error
branches (min_consistency without sample information, invalid thresholds). Nearest-group gap
floats at rtol 1e-10 (pipeline) / exact (fed). R runs with LC_ALL=C (R order() on strings
follows the collation locale; native ranking uses code points).
"""
from tests import _oracle
from tests import _paths
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sctidy.regulon.specificity import analyze_pyscenic_modules, select_pyscenic_candidates

RSCRIPT = _paths.RSCRIPT
R_SOURCE = _paths.r_script('analyze_pyscenic_modules.R')
pytestmark = pytest.mark.skipif(not (os.path.exists(RSCRIPT) and R_SOURCE.exists()),
                                reason='reference R or r_scripts missing')

TIE_NAMES = ['TIE_b(+)', 'tie_a(+)', 'TIE_B(+)']      # C order: TIE_B < TIE_b < tie_a


def _data(seed=20261122, n_regs=14):
    rng = np.random.default_rng(seed)
    # group -> observed samples: A in 3, B in 2, C in 1, D in 3 samples.
    blocks = [('A', 'S1', 30), ('A', 'S2', 25), ('A', 'S3', 20), ('B', 'S1', 25), ('B', 'S2', 20),
              ('C', 'S1', 30), ('D', 'S1', 15), ('D', 'S2', 20), ('D', 'S3', 25)]
    meta = pd.concat([pd.DataFrame({'celltype': [g] * n, 'orig.ident': [s] * n}) for g, s, n in blocks],
                     ignore_index=True).sample(frac=1, random_state=7).reset_index(drop=True)
    meta.index = [f'cell{i:03d}' for i in range(len(meta))]
    base = rng.gamma(2., .02, (len(meta), n_regs))
    for k, grp in enumerate(['A', 'B', 'C', 'D']):
        rows = (meta.celltype == grp).to_numpy()
        base[np.ix_(rows, [3 * k, 3 * k + 1])] += rng.gamma(3., .03, (rows.sum(), 2))
    base[:, -1] = 0.                                                 # total_auc_zero -> ineligible
    base[:, -2] = .05                                                # constant -> ineligible
    regs = [f'R{i:02d}(+)' for i in rng.permutation(n_regs)]       # non-lexical input order
    auc = pd.DataFrame(base, index=meta.index, columns=regs)
    for name in TIE_NAMES:                                           # exact ties of a C-specific regulon
        auc[name] = base[:, 6]
    return auc, meta


def _r_value(v):
    if v is None:
        return 'NULL'
    if isinstance(v, str):
        return json.dumps(v)
    if isinstance(v, (int, np.integer)):
        return f'{int(v)}L'
    return 'Inf' if np.isinf(v) else 'NaN' if np.isnan(v) else f'{v:.17g}'


def _r_args(kwargs):
    return ''.join(f', {k} = {_r_value(v)}' for k, v in kwargs.items())


_R_DUMP = '''f <- function(x) lapply(x, function(v) if (is.factor(v)) as.character(v) else v)
sel <- function(module_result, ...) {
  tryCatch({
    c <- select_pyscenic_candidates(module_result, ...)
    list(error = FALSE, df = f(c$df[c("regulon", "cell_group", "hc_nearest_group_gap", "hc_candidate",
                                     "hc_difference_candidate", "hc_selection_rank")]),
         candidates = f(c$candidates[c("regulon", "cell_group", "hc_selection_rank")]),
         regulon_names = as.list(c$regulon_names), settings = c$settings,
         levels = as.list(levels(c$df$cell_group)))
  }, error = function(e) list(error = TRUE, message = conditionMessage(e)))
}
'''


def _run_r(path, script, inputs):
    # LC_ALL=C is part of the harness environment; outputs come back as jsonlite auto_unbox did.
    return _oracle.unbox(_oracle.run_r(script, inputs=inputs, workdir=path).outputs['res'])


def _as_read_delim(frame):
    # R column types of the former TSV transport: read.delim typed all-integral float columns
    # as integer and kept pandas' 'True'/'False' as character (the R code applies as.logical).
    integral = [c for c in frame.columns if frame[c].dtype.kind == 'f' and frame[c].notna().any()
                and np.all(frame[c].dropna() == np.round(frame[c].dropna()))]
    out = frame.astype({c: 'Int64' if frame[c].isna().any() else 'int64' for c in integral})
    for c in out.columns[out.dtypes == bool]:
        out[c] = out[c].map({True: 'True', False: 'False'}).astype(object)
    return out


def _num(values):
    return np.array([np.nan if v in (None, 'NA') else float(v) for v in values], dtype=float)


def _ranks(series):
    return [None if pd.isna(v) else int(v) for v in series]


def _check(got, want, gap_rtol):
    """Compare one native select result with one R select result (row keys aligned)."""
    w = pd.DataFrame(want['df'])
    got = got.set_index(['regulon', 'cell_group']).loc[list(zip(w.regulon, w.cell_group))].reset_index()
    assert w.hc_candidate.tolist() == w.hc_difference_candidate.tolist()
    assert got.candidate_exploratory.tolist() == w.hc_candidate.tolist()
    assert got.candidate_exploratory.dtype == bool
    assert str(got.candidate_rank.dtype) == 'Int64'
    assert _ranks(got.candidate_rank) == want['df']['hc_selection_rank']
    _oracle.compare('nearest_group_gap', got.nearest_group_gap.to_numpy(float), _num(w.hc_nearest_group_gap),
                    rtol=gap_rtol, atol=0 if gap_rtol == 0 else 1e-15)
    # R candidates: group-level order, then rank.
    levels = want['levels']
    cand = got[got.candidate_exploratory].copy()
    cand['_g'] = [levels.index(g) for g in cand.cell_group]
    cand = cand.sort_values(['_g', 'candidate_rank'], kind='stable')
    rc = {k: v if isinstance(v, list) else [v] for k, v in want['candidates'].items()}  # auto_unbox
    if rc:
        assert list(zip(cand.regulon, cand.cell_group)) == list(zip(rc['regulon'], rc['cell_group']))
    else:
        assert cand.empty
    assert list(pd.unique(cand.regulon)) == want['regulon_names']
    settings = got.attrs['candidate_selection']
    assert list(settings) == list(want['settings'])
    assert settings == want['settings']
    return w


CELL_CASES = [
    dict(), dict(group_specificity='highest'), dict(group_specificity='unique_highest'),
    dict(min_rss=.35), dict(min_delta_auc=.02), dict(min_nearest_group_gap=.01),
    dict(min_delta_auc=-.01, min_rss=.2, group_specificity='highest'),
    dict(min_comparable_samples=3),                              # no effect without min_consistency
    dict(min_consistency=.5),                                    # error: no sample information
]
SAMPLE_CASES = [
    dict(), dict(min_comparable_samples=1), dict(min_comparable_samples=3),
    dict(min_consistency=.5, min_comparable_samples=1), dict(min_consistency=.5),
    dict(min_consistency=.5, min_comparable_samples=3), dict(min_consistency=0., min_comparable_samples=1),
    dict(min_consistency=1.), dict(min_rss=.3, group_specificity='unique_highest', min_nearest_group_gap=.005),
    dict(min_consistency=.5, min_comparable_samples=2, group_specificity='highest', min_delta_auc=.01),
]


def test_select_pipeline_matches_r(tmp_path):
    auc, meta = _data()
    inputs = {'auc': _as_read_delim(auc.rename_axis('cell').reset_index()),
              'meta': meta.rename_axis('cell').reset_index()}
    lines = [f'''suppressPackageStartupMessages(library(jsonlite))
source("{R_SOURCE}")
a <- sctidy_in("auc"); rownames(a) <- a$cell; a$cell <- NULL
m <- sctidy_in("meta"); rownames(m) <- m$cell; m$cell <- NULL
{_R_DUMP}
mods <- list(cell = analyze_pyscenic_modules(list(auc_matrix = as.matrix(a)), cell_metadata = m,
                                             cell_type_column = "celltype"),
             sample = analyze_pyscenic_modules(list(auc_matrix = as.matrix(a)), cell_metadata = m,
                                               cell_type_column = "celltype", sample_column = "orig.ident"))
res <- list()''']
    for mode, cases in (('cell', CELL_CASES), ('sample', SAMPLE_CASES)):
        for i, kw in enumerate(cases):
            lines.append(f'res[["{mode}{i}"]] <- sel(mods${mode}{_r_args(kw)})')
    lines.append('sctidy_out("res", res)')
    want = _run_r(tmp_path, '\n'.join(lines), inputs)

    n_candidates = {}
    for mode, cases in (('cell', CELL_CASES), ('sample', SAMPLE_CASES)):
        modules = analyze_pyscenic_modules(auc, meta, cell_type_column='celltype',
                                           sample_column=None if mode == 'cell' else 'orig.ident',
                                           leaf_order='input')['df']
        before = modules.copy(deep=True)
        for i, kw in enumerate(cases):
            r = want[f'{mode}{i}']
            if r['error']:
                assert 'no sample information' in r['message']
                with pytest.raises(ValueError, match='no sample information'):
                    select_pyscenic_candidates(modules, **kw)
                continue
            got = select_pyscenic_candidates(modules, **kw)
            w = _check(got, r, 1e-10)
            n_candidates[mode, i] = int(w.hc_candidate.sum())
            if not kw:
                # Exact ties among duplicated regulons are broken by regulon (C order).
                tied = w[w.regulon.isin(TIE_NAMES) & w.cell_group.eq('C')]
                assert tied.hc_candidate.all()
                assert tied.sort_values('hc_selection_rank').regulon.tolist() == sorted(TIE_NAMES)
        pd.testing.assert_frame_equal(modules, before)
    # Branch coverage: cell mode selects candidates; consistency gating depends on the count.
    assert want['cell8']['error'] and n_candidates['cell', 0] > 0
    assert n_candidates['cell', 0] == n_candidates['cell', 7]
    assert n_candidates['sample', 0] == n_candidates['sample', 1] == n_candidates['sample', 2]
    assert n_candidates['sample', 3] > n_candidates['sample', 4] > n_candidates['sample', 5] > 0
    for i in range(1, 7):
        assert n_candidates['cell', i] < n_candidates['cell', 0]
    assert n_candidates['sample', 6] > n_candidates['sample', 3] and n_candidates['sample', 8] > 0


def _fed_table():
    """Hand-built native table; regulon x group grid with exact dyadic values."""
    rows = [  # regulon, group, mean, delta, rss, consistency, n_comparable, eligible
        ('a(+)', 'g1', .75, .5, .5, 1., 3, True),          # gap .25
        ('a(+)', 'g2', .25, -.25, .25, 0., 3, True),
        ('a(+)', 'g3', .25, -.25, .25, 0., 3, True),
        ('B(+)', 'g1', .5, .25, .5, .5, 2, True),           # gap 0 (ties g2): highest yes, unique no
        ('B(+)', 'g2', .5, .25, .5, .5, 2, True),
        ('B(+)', 'g3', 0., -.5, .125, np.nan, 0, True),
        ('b(+)', 'g1', .5, .25, .5, 1., 1, True),           # rss/delta tie with B(+)/g1; 1 sample
        ('b(+)', 'g2', .25, -.125, .25, .5, 1, True),
        ('b(+)', 'g3', .125, -.125, np.nan, .5, 1, True),   # NA rss
        ('D(+)', 'g1', np.nan, np.nan, .5, np.nan, pd.NA, True),   # NA mean -> NA delta and gap
        ('D(+)', 'g2', .5, .125, .625, .75, pd.NA, True),
        ('D(+)', 'g3', .25, .125, .375, .25, 2, True),
        ('e(+)', 'g1', .875, .625, .875, 1., 3, False),     # ineligible
        ('e(+)', 'g2', .125, -.25, .0625, 0., 3, False),
        ('e(+)', 'g3', .125, -.25, .0625, 0., 3, False),
    ]
    t = pd.DataFrame(rows, columns=['regulon', 'cell_group', 'mean_auc', 'delta_auc', 'rss',
                                    'paired_consistency', 'n_comparable_samples', 'hc_tree_eligible'])
    t['n_comparable_samples'] = pd.array(t.n_comparable_samples, dtype='Int64')
    gap = []
    for reg, grp, mean in zip(t.regulon, t.cell_group, t.mean_auc):
        other = t.loc[(t.regulon == reg) & (t.cell_group != grp), 'mean_auc'].dropna()
        gap.append(mean - other.max() if np.isfinite(mean) and len(other) else np.nan)
    t['nearest_group_gap'] = gap
    t['n_samples_participating'] = t.n_comparable_samples
    t['hc_main_eligible'] = t.hc_tree_eligible
    t.attrs['sample_column'] = 'orig.ident'
    return t


FED_CASES = [
    dict(), dict(min_delta_auc=.25), dict(min_delta_auc=-.25), dict(min_rss=.5), dict(min_rss=.625),
    dict(min_consistency=.5), dict(min_consistency=.5, min_comparable_samples=1),
    dict(min_consistency=.75, min_comparable_samples=3), dict(min_consistency=0., min_comparable_samples=3),
    dict(group_specificity='highest'), dict(group_specificity='unique_highest'),
    dict(min_nearest_group_gap=0.), dict(min_nearest_group_gap=.25), dict(min_nearest_group_gap=-.25),
    dict(min_delta_auc=-1., group_specificity='highest', min_nearest_group_gap=-.5, min_rss=0.),
]
ERROR_CASES = [dict(min_rss=1.5), dict(min_consistency=-.1), dict(min_comparable_samples=0),
               dict(min_delta_auc=np.inf), dict(min_nearest_group_gap=np.nan),
               dict(group_specificity='bogus')]


def test_select_fed_table_matches_r(tmp_path):
    table = _fed_table()
    lines = [f'''suppressPackageStartupMessages(library(jsonlite))
source("{R_SOURCE}")
t <- sctidy_in("table")
d <- data.frame(regulon = t$regulon, cell_group = factor(t$cell_group, levels = c("g1", "g2", "g3")),
                hc_mean_auc = t$mean_auc, hc_delta_auc = t$delta_auc, hc_rss = t$rss,
                hc_eligible = as.logical(t$hc_tree_eligible), hc_consistency_fraction = t$paired_consistency,
                hc_n_comparable_samples = as.integer(t$n_comparable_samples), stringsAsFactors = FALSE)
sample_mode <- list(df = d, settings = list(sample_column = "orig.ident"))
d0 <- d; d0$hc_n_comparable_samples <- NA_integer_; d0$hc_consistency_fraction <- NA_real_
cell_mode <- list(df = d0, settings = list(sample_column = NULL))
{_R_DUMP}
res <- list()''']
    for i, kw in enumerate(FED_CASES):
        lines.append(f'res[["fed{i}"]] <- sel(sample_mode{_r_args(kw)})')
        lines.append(f'res[["cell{i}"]] <- sel(cell_mode{_r_args(kw)})')
    for i, kw in enumerate(ERROR_CASES):
        lines.append(f'res[["err{i}"]] <- sel(sample_mode{_r_args(kw)})')
    lines.append('sctidy_out("res", res)')
    want = _run_r(tmp_path, '\n'.join(lines), {'table': _as_read_delim(table)})

    cell = table.assign(n_comparable_samples=pd.array([pd.NA] * len(table), dtype='Int64'),
                        paired_consistency=np.nan, n_samples_participating=pd.array([pd.NA] * len(table),
                                                                                    dtype='Int64'))
    cell.attrs['sample_column'] = None
    for i, kw in enumerate(FED_CASES):
        assert not want[f'fed{i}']['error']
        _check(select_pyscenic_candidates(table, **kw), want[f'fed{i}'], 0)
        if 'min_consistency' in kw:
            assert want[f'cell{i}']['error']
            with pytest.raises(ValueError, match='no sample information'):
                select_pyscenic_candidates(cell, **kw)
        else:
            _check(select_pyscenic_candidates(cell, **kw), want[f'cell{i}'], 0)
    # A missing sample_column attr falls back to the comparable counts (native tables only).
    no_attr = cell.copy()
    no_attr.attrs = {}
    with pytest.raises(ValueError, match='no sample information'):
        select_pyscenic_candidates(no_attr, min_consistency=0.)
    for i, kw in enumerate(ERROR_CASES):
        assert want[f'err{i}']['error']
        with pytest.raises(ValueError):
            select_pyscenic_candidates(table, **kw)
    # Boundary branches exercised: strict delta, inclusive rss/consistency/count/gap, name tie-break.
    default = pd.DataFrame(want['fed0']['df'])
    assert default.hc_candidate.sum() == 6 and not default.hc_candidate[default.regulon == 'e(+)'].any()
    ranks = default.set_index(['regulon', 'cell_group']).hc_selection_rank
    assert (ranks[('a(+)', 'g1')], ranks[('B(+)', 'g1')], ranks[('b(+)', 'g1')]) == (1, 2, 3)   # C order B < b
