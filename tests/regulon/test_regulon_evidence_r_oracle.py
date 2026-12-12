'''R oracle: sc_regulon_evidence.integrate_pyscenic_evidence vs r_scripts
integrate_pyscenic_evidence.R, sourced unchanged after analyze_pyscenic_modules.R and
analyze_pyscenic_pseudotime.R.

Pipeline cases: the same synthetic AUC/metadata go through R analyze_pyscenic_modules ->
select_pyscenic_candidates -> analyze_pyscenic_pseudotime -> integrate_pyscenic_evidence
and through the native Python counterparts (analyze_pyscenic_modules(leaf_order='input'),
select_pyscenic_candidates, analyze_pyscenic_pseudotime_by_cell, integrate_pyscenic_evidence).
The data have a rare group with too few cells for any State association (all-NA rho), a
State block below the association threshold (partly-NA rho), an ineligible constant regulon
(NA module), pseudotime-only cell groups absent from HC (dropped by the left join), and
optionally a group with no finite pseudotime (no pseudotime row -> NA summary); a cell-mode
case (no sample column) and a case using State as the sample column, where DC has one sample
and min_consistency / min_comparable_samples = 2 removes its candidates. Upstream
agreement (eligibility, module, nearest gap, candidate flag) is asserted first as a
precondition, then the integration output.

Perturbed case: R tables (cell mode) are perturbed with NA eligibility / module / gap /
candidate / dynamic flags and an infinite rho, then fed to both implementations, isolating
the integration code.

Compared exactly: row order, keys, logicals (incl. NA positions), integers, strings, appended
column names and order, tier subset row order, settings. Floats rtol 1e-10, atol 1e-15.
R stop() branches are checked to raise in Python on the same inputs.
'''
from tests import _paths
import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pandas as pd
import pytest

from sctidy.regulon.evidence import integrate_pyscenic_evidence
from sctidy.regulon.pseudotime import analyze_pyscenic_pseudotime_by_cell
from sctidy.regulon.specificity import analyze_pyscenic_modules, select_pyscenic_candidates

RSCRIPT = _paths.RSCRIPT
R_DIR = _paths.R_SCRIPTS_DIR
R_SOURCE = R_DIR / 'integrate_pyscenic_evidence.R'
R_MODULES = R_DIR / 'analyze_pyscenic_modules.R'
R_PSEUDOTIME = R_DIR / 'analyze_pyscenic_pseudotime.R'
pytestmark = pytest.mark.skipif(
    not (os.path.exists(RSCRIPT) and R_SOURCE.exists() and R_MODULES.exists() and R_PSEUDOTIME.exists()),
    reason='reference R or r_scripts missing')

# R column -> native column (the R-only candidate duplicate hc_candidate maps to the same flag).
NATIVE = {'hc_eligible': 'hc_tree_eligible', 'hc_mean_auc': 'mean_auc', 'hc_delta_auc': 'delta_auc',
          'hc_rss': 'rss', 'hc_module': 'module', 'hc_row_order': 'row_order',
          'hc_nearest_group_gap': 'nearest_group_gap', 'hc_difference_candidate': 'candidate_exploratory'}
MAPPED_CANDIDATE = ['hc_nearest_group_gap', 'hc_candidate', 'hc_difference_candidate']
ADDED = ['hc_selection_rank', 'hc_evidence', 'pt_max_abs_rho', 'pt_min_fdr', 'pt_any_dynamic',
         'pseudotime_evidence', 'evidence_count', 'evidence_tier', 'evidence_sources']
FLOATS = {'hc_mean_auc', 'hc_delta_auc', 'hc_rss', 'hc_nearest_group_gap', 'pt_max_abs_rho', 'pt_min_fdr'}


def _data(seed=20261122, n_regs=12):
    rng = np.random.default_rng(seed)
    blocks = [('Tcell', 'S1', 66), ('Tcell', 'S2', 54), ('Mono', 'S1', 45), ('Mono', 'S2', 45),
              ('Bcell', 'S1', 60), ('Bcell', 'S2', 9), ('DC', 'S1', 12), ('NK', 'S1', 30)]
    meta = pd.concat([pd.DataFrame({'celltype': g, 'State': s, 'Pseudotime': np.round(rng.uniform(0, 10, n), 3),
                                    'sample_id': np.resize(['P1', 'P2', 'P3'], n)}) for g, s, n in blocks],
                     ignore_index=True)
    meta = meta.sample(frac=1, random_state=11).reset_index(drop=True)       # interleaved cell order
    meta.index = [f'cell{i:04d}' for i in range(len(meta))]
    pt = meta['Pseudotime'].to_numpy()
    base = rng.gamma(2., .02, (len(meta), n_regs))
    for k, grp in enumerate(['Tcell', 'Mono', 'Bcell', 'DC']):               # group-specific regulons
        rows = (meta.celltype == grp).to_numpy()
        base[np.ix_(rows, [2 * k, 2 * k + 1])] += rng.gamma(3., .02, (rows.sum(), 2))
    for idx in meta.groupby(['celltype', 'State']).indices.values():          # State-specific trends
        slope = rng.choice([-1., 0., 1.], n_regs) * rng.uniform(.005, .02, n_regs)
        base[idx] += pt[idx][:, None] * slope[None, :] + np.clip(-slope, 0, None)[None, :] * 10
    base[:, -1] = .05                                                          # constant -> ineligible
    regs = [f'R{i:02d}(+)' for i in rng.permutation(n_regs)]                 # non-lexical regulon order
    return pd.DataFrame(base, index=meta.index, columns=regs), meta


# name: (modules R args, select R args, pseudotime R args, integrate R args, Python kwargs, modifier)
CASES = {
    'default': ('', '', '', '', dict(), None),
    'no_pseudotime': ('row_cluster_k = 3L', '', None, '', dict(modules=dict(row_cluster_k=3)), None),
    'relaxed_no_mono_pt': (
        '', 'group_specificity = "unique_highest", min_rss = 0.45', 'min_abs_rho = 0.2, max_fdr = 0.2',
        'hc_min_gap = 0.004, hc_require_candidate = FALSE, hc_require_module = FALSE, '
        'pseudotime_require_dynamic = FALSE',
        dict(select=dict(group_specificity='unique_highest', min_rss=.45), pt=dict(min_abs_rho=.2, fdr_cutoff=.2),
             integrate=dict(hc_min_gap=.004, hc_require_candidate=False, hc_require_module=False,
                            pseudotime_require_dynamic=False)), 'no_mono_pt'),
    'legacy_celltype': (
        'row_cluster_k = 4L', 'min_rss = 0.2', '',
        'hc_min_gap = -0.01, hc_require_module = FALSE',
        dict(modules=dict(row_cluster_k=4), select=dict(min_rss=.2),
             integrate=dict(hc_min_gap=-.01, hc_require_module=False)), 'legacy'),
    # Cell mode (no sample column): candidates come from the R rule without sample support.
    'cell_mode': ('', '', '', '', dict(), 'cell_mode'),
    # State as sample column: DC is observed in one sample only, so min_consistency with
    # min_comparable_samples = 2 removes its candidates.
    'insufficient_samples': ('', 'min_consistency = 0.5, min_comparable_samples = 2L', '', '',
                             dict(select=dict(min_consistency=.5, min_comparable_samples=2)), 'state_samples'),
}


def _sample_column(modifier):
    return {'cell_mode': None, 'state_samples': 'State'}.get(modifier, 'sample_id')


def _prepare(modifier):
    auc, meta = _data()
    if modifier == 'no_mono_pt':
        meta = meta.copy()
        meta.loc[meta.celltype.eq('Mono'), 'Pseudotime'] = np.nan
    return auc, meta


_R_NAMES = {'sample_id': 'orig.ident'}


def _write_inputs(path, auc, meta):
    auc.rename_axis('cell').reset_index().to_csv(path / 'auc.tsv', sep='\t', index=False, float_format='%.17g')
    # R-side name: the R scripts read the Seurat sample column orig.ident.
    meta.rename(columns=_R_NAMES).rename_axis('cell').reset_index().to_csv(path / 'meta.tsv', sep='\t', index=False,
                                                  float_format='%.17g', na_rep='NA')


_R_HEAD = f'''suppressPackageStartupMessages({{library(dplyr); library(jsonlite)}})
source("{R_MODULES}")
source("{R_PSEUDOTIME}")
source("{R_SOURCE}")
a <- read.delim("auc.tsv", check.names = FALSE); rownames(a) <- a$cell; a$cell <- NULL
a <- as.matrix(a)
m <- read.delim("meta.tsv", stringsAsFactors = FALSE, check.names = FALSE, na.strings = "NA")
rownames(m) <- m$cell; m$cell <- NULL
f <- function(x) lapply(x, function(v) if (is.double(v)) ifelse(is.na(v), "NA", sprintf("%.17g", v))
                        else if (is.factor(v)) as.character(v) else v)
g <- function(x) if (nrow(x)) f(x) else list()
dump <- function(e, extra = list()) {{
  out <- c(list(integrated = g(e$integrated_df), integrated_columns = names(e$integrated_df),
                tier1 = g(e$tier1_regulons), tier2 = g(e$tier2_regulons),
                tier_columns = names(e$tier1_regulons), names = names(e), settings = e$settings), extra)
  writeLines(toJSON(out, na = "null", auto_unbox = TRUE, digits = NA, null = "null"), "out.json")
}}
'''


def _run_r(path, script):
    (path / 'oracle.R').write_text(script)
    proc = subprocess.run([RSCRIPT, '--vanilla', 'oracle.R'], cwd=path, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr[-3000:]
    return json.loads((path / 'out.json').read_text())


def _num(values):
    return np.array([np.nan if v in (None, 'NA') else float(v) for v in values])


def _obj(series):
    return [None if pd.isna(v) else (bool(v) if isinstance(v, (bool, np.bool_)) else
            int(v) if isinstance(v, (int, np.integer)) else
            int(v) if isinstance(v, float) and v.is_integer() else str(v)) for v in series.astype(object)]


def _compare(got, want, columns):
    assert len(got) == len(next(iter(want.values()))) if want else len(got) == 0, 'row count'
    for col in columns:
        r_col = want[col]
        py = got[NATIVE.get(col, col)] if col != 'hc_candidate' else got['candidate_exploratory']
        if col in FLOATS:
            np.testing.assert_allclose(py.astype(float).to_numpy(), _num(r_col), rtol=1e-10, atol=1e-15,
                                       equal_nan=True, err_msg=col)
        else:
            assert _obj(py) == r_col, col


def _compare_result(got, want, base_columns):
    assert list(got) == want['names'] == ['integrated_df', 'tier1_regulons', 'tier2_regulons', 'settings']
    # Appended columns: native table + R names/order minus the three mapped candidate columns.
    r_added = want['integrated_columns'][want['integrated_columns'].index('hc_nearest_group_gap'):]
    assert r_added == MAPPED_CANDIDATE + ADDED
    assert list(got['integrated_df'].columns) == base_columns + ADDED
    assert list(got['tier1_regulons'].columns) == base_columns + ADDED
    assert want['tier_columns'] == want['integrated_columns']
    keys = ['regulon', 'cell_group']
    shared = keys + ['hc_eligible', 'hc_module', 'hc_row_order', 'hc_mean_auc', 'hc_delta_auc', 'hc_rss'] + \
        MAPPED_CANDIDATE + ADDED
    _compare(got['integrated_df'], want['integrated'], shared)
    for tier in ('tier1', 'tier2'):
        frame = got[f'{tier}_regulons']
        assert frame.index.equals(pd.RangeIndex(len(frame)))
        if want[tier]:
            _compare(frame, want[tier], shared)
        else:
            assert frame.empty
    assert got['settings'] == want['settings']
    assert list(got['settings']) == list(want['settings'])


def _py_kwargs(kwargs, name):
    return dict(kwargs.get(name, {}))


@pytest.mark.parametrize('name', list(CASES))
def test_evidence_pipeline_matches_r(tmp_path, name):
    mod_args, sel_args, pt_args, int_args, kwargs, modifier = CASES[name]
    auc, meta = _prepare(modifier)
    _write_inputs(tmp_path, auc, meta)
    comma = lambda x: ', ' + x if x else ''
    if pt_args is None:
        pt_r = 'p <- NULL\n'
    else:
        pt_r = f'p <- analyze_pyscenic_pseudotime(list(auc_matrix = t(a)), cell_metadata = m{comma(pt_args)})\n'
        if modifier == 'legacy':
            pt_r += 'p$association_df <- dplyr::rename(p$association_df, celltype = cell_group)\n'
    sample_column = _sample_column(modifier)
    rs = 'NULL' if sample_column is None else f'"{_R_NAMES.get(sample_column, sample_column)}"'
    script = _R_HEAD + f'''keep <- m$celltype != "NK"
r <- analyze_pyscenic_modules(list(auc_matrix = a[keep, , drop = FALSE]), cell_metadata = m[keep, , drop = FALSE],
  cell_type_column = "celltype", sample_column = {rs}{comma(mod_args)})
c <- select_pyscenic_candidates(r{comma(sel_args)})
{pt_r}e <- integrate_pyscenic_evidence(r, c, p{comma(int_args)})
dump(e, list(pt_rows = if (is.null(p)) 0L else nrow(p$association_df)))
'''
    want = _run_r(tmp_path, script)

    hc = meta.celltype.ne('NK').to_numpy()
    modules = analyze_pyscenic_modules(auc[hc], meta[hc], cell_type_column='celltype', sample_column=sample_column,
                                       leaf_order='input', **_py_kwargs(kwargs, 'modules'))
    table = select_pyscenic_candidates(modules, **_py_kwargs(kwargs, 'select'))
    # Integration preserves the given row order; native modules list groups in first-seen
    # order, R in sorted level order, so present the same table in R's row order.
    r_keys = list(zip(want['integrated']['regulon'], want['integrated']['cell_group']))
    table = table.set_index(['regulon', 'cell_group']).loc[r_keys].reset_index()
    pt = None
    if pt_args is not None:
        pt = analyze_pyscenic_pseudotime_by_cell(auc, meta, **_py_kwargs(kwargs, 'pt'))
        assert len(pt['association_df']) == want['pt_rows']
        if modifier == 'legacy':
            pt = pt['association_df'].rename(columns={'cell_group': 'celltype'})
    before = table.copy(deep=True)
    got = integrate_pyscenic_evidence(table, pt, **_py_kwargs(kwargs, 'integrate'))
    pd.testing.assert_frame_equal(table, before)

    # Upstream precondition: the native HC chain reproduces R's integration inputs.
    _compare(table, want['integrated'], ['hc_eligible', 'hc_module', 'hc_nearest_group_gap', 'hc_candidate'])
    _compare_result(got, want, list(table.columns))

    # Each case must exercise the branches it is meant to cover.
    w = pd.DataFrame(want['integrated'])
    assert set(w.evidence_tier) == {'Tier1_both', 'Tier2_single_line', 'no_evidence'} or name == 'no_pseudotime'
    assert w.hc_module.isna().any()
    if name in ('default', 'no_pseudotime'):
        assert (w.hc_candidate & ~w.hc_evidence).any()                             # gap <= 0 candidates
    if pt_args is None:
        assert not w.pseudotime_evidence.any() and set(w.evidence_tier) == {'Tier2_single_line', 'no_evidence'}
    else:
        rho = _num(w.pt_max_abs_rho)
        assert np.isnan(rho).any() and (w.pt_any_dynamic == False).any()            # noqa: E712
        assert want['pt_rows'] > 0
    if modifier == 'no_mono_pt':
        assert w.loc[w.cell_group.eq('Mono'), 'pt_any_dynamic'].isna().all()
        assert (w.hc_evidence & w.hc_candidate.eq(False)).any()                    # candidate not required
    if name == 'legacy_celltype':
        assert (w.hc_evidence & (_num(w.hc_nearest_group_gap) <= 0)).any()          # negative gap threshold
    if modifier == 'cell_mode':
        assert w.hc_candidate.any() and w.hc_evidence.any()
    if modifier == 'state_samples':
        assert w.hc_candidate.any() and not w.loc[w.cell_group.eq('DC'), 'hc_candidate'].any()


_PERTURB = '''keep <- m$celltype != "NK"
r <- analyze_pyscenic_modules(list(auc_matrix = a[keep, , drop = FALSE]), cell_metadata = m[keep, , drop = FALSE],
  cell_type_column = "celltype")
c <- select_pyscenic_candidates(r)
p <- analyze_pyscenic_pseudotime(list(auc_matrix = t(a)), cell_metadata = m)
d <- c$df
cand <- which(d$hc_candidate)
non <- which(!d$hc_candidate & d$hc_eligible)
r$df$hc_eligible[cand[1]] <- NA
r$df$hc_module[cand[2]] <- NA
d$hc_nearest_group_gap[cand[3]] <- NA
d$hc_nearest_group_gap[cand[4]] <- NaN
d$hc_candidate[non[1]] <- NA; d$hc_difference_candidate[non[1]] <- NA
c$df <- d
ad <- p$association_df
dyn <- which(ad$pt_dynamic)
ad$pt_dynamic[dyn[1]] <- NA
ad$pt_rho[dyn[2]] <- Inf
ad$pt_fdr[dyn[3]] <- NA
p$association_df <- ad
stopifnot(identical(r$df$regulon, d$regulon), identical(as.character(r$df$cell_group), as.character(d$cell_group)))
base <- r$df
base$hc_nearest_group_gap <- d$hc_nearest_group_gap
base$hc_difference_candidate <- d$hc_difference_candidate
for (flags in list(c(TRUE, TRUE, TRUE), c(FALSE, FALSE, FALSE))) {
  e <- integrate_pyscenic_evidence(r, c, p, hc_require_candidate = flags[1], hc_require_module = flags[2],
                                   pseudotime_require_dynamic = flags[3])
  dump(e, list(table = f(base[c("regulon", "cell_group", "hc_eligible", "hc_mean_auc", "hc_delta_auc", "hc_rss",
                                "hc_module", "hc_row_order", "hc_nearest_group_gap", "hc_difference_candidate")]),
               association = f(p$association_df[c("cell_group", "State", "regulon", "pt_rho", "pt_fdr",
                                                  "pt_dynamic")])))
  file.rename("out.json", paste0("out_", flags[1], ".json"))
}
writeLines("{}", "out.json")
'''


def test_perturbed_r_tables_isolate_integration(tmp_path):
    auc, meta = _data()
    _write_inputs(tmp_path, auc, meta)
    _run_r(tmp_path, _R_HEAD + _PERTURB)
    for flag in (True, False):
        want = json.loads((tmp_path / f'out_{str(flag).upper()}.json').read_text())
        t = want['table']
        table = pd.DataFrame({
            'regulon': t['regulon'], 'cell_group': t['cell_group'],
            'hc_tree_eligible': pd.array(t['hc_eligible'], dtype='boolean'),
            'mean_auc': _num(t['hc_mean_auc']), 'delta_auc': _num(t['hc_delta_auc']), 'rss': _num(t['hc_rss']),
            'module': pd.array(t['hc_module'], dtype='Int64'), 'row_order': pd.array(t['hc_row_order'], dtype='Int64'),
            'nearest_group_gap': _num(t['hc_nearest_group_gap']),
            'candidate_exploratory': pd.array(t['hc_difference_candidate'], dtype='boolean')})
        s = want['association']
        assoc = pd.DataFrame({'cell_group': s['cell_group'], 'State': s['State'], 'regulon': s['regulon'],
                              'pt_rho': _num(s['pt_rho']), 'pt_fdr': _num(s['pt_fdr']),
                              'pt_dynamic': pd.array(s['pt_dynamic'], dtype='boolean')})
        assert np.isinf(assoc.pt_rho).any() and assoc.pt_dynamic.isna().any()
        got = integrate_pyscenic_evidence(table, {'association_df': assoc}, hc_require_candidate=flag,
                                          hc_require_module=flag, pseudotime_require_dynamic=flag)
        _compare_result(got, want, list(table.columns))
        w = pd.DataFrame(want['integrated'])
        assert w.hc_eligible.isna().any() and w.hc_candidate.isna().any()
        # Perturbed R cell-mode tables are fed to both sides; R candidates must be present.
        assert w.hc_candidate.eq(True).any() and w.hc_evidence.any()


_ERROR_TABLE = pd.DataFrame({
    'regulon': ['A(+)', 'A(+)', 'B(+)', 'B(+)'], 'cell_group': ['g1', 'g2', 'g1', 'g2'],
    'hc_eligible': [True, True, True, False], 'hc_mean_auc': [.3, .1, .2, .2], 'hc_delta_auc': [.2, -.2, 0., 0.],
    'hc_rss': [.6, .4, .5, .5], 'hc_module': [1, 1, 2, None], 'hc_row_order': [1, 1, 2, None],
    'hc_nearest_group_gap': [.2, -.2, 0., 0.], 'hc_candidate': [True, False, False, False],
    'hc_difference_candidate': [True, False, False, False], 'hc_selection_rank': [1, None, None, None]})
_ERROR_PT = pd.DataFrame({'regulon': ['A(+)', 'B(+)'], 'cell_group': ['g1', 'g2'], 'State': ['1', '1'],
                          'pt_rho': [.5, -.1], 'pt_fdr': [.01, .9], 'pt_dynamic': [True, False]})
# case: (R expression edits, Python call modifier)
ERROR_CASES = {
    'missing_hc_column': ('hc$df$hc_row_order <- NULL', lambda t, p, k: (t.drop(columns='row_order'), p, k)),
    'missing_candidate_column': ('cd$df$hc_nearest_group_gap <- NULL',
                                 lambda t, p, k: (t.drop(columns='nearest_group_gap'), p, k)),
    'duplicate_key': ('hc$df <- rbind(hc$df, hc$df[1, ]); cd$df <- rbind(cd$df, cd$df[1, ])',
                      lambda t, p, k: (pd.concat([t, t.iloc[[0]]], ignore_index=True), p, k)),
    'gap_na': ('args$hc_min_gap <- NA_real_', lambda t, p, k: (t, p, dict(k, hc_min_gap=np.nan))),
    'gap_inf': ('args$hc_min_gap <- Inf', lambda t, p, k: (t, p, dict(k, hc_min_gap=np.inf))),
    'gap_string': ('args$hc_min_gap <- "0"', lambda t, p, k: (t, p, dict(k, hc_min_gap='0'))),
    'gap_vector': ('args$hc_min_gap <- c(0, 1)', lambda t, p, k: (t, p, dict(k, hc_min_gap=[0, 1]))),
    'gap_logical': ('args$hc_min_gap <- TRUE', lambda t, p, k: (t, p, dict(k, hc_min_gap=True))),
    'flag_na': ('args$hc_require_candidate <- NA', lambda t, p, k: (t, p, dict(k, hc_require_candidate=None))),
    'flag_numeric': ('args$hc_require_module <- 1', lambda t, p, k: (t, p, dict(k, hc_require_module=1))),
    'flag_vector': ('args$pseudotime_require_dynamic <- c(TRUE, FALSE)',
                    lambda t, p, k: (t, p, dict(k, pseudotime_require_dynamic=[True, False]))),
    'eligible_character': ('hc$df$hc_eligible <- as.character(hc$df$hc_eligible)',
                           lambda t, p, k: (t.assign(hc_tree_eligible=t.hc_tree_eligible.map(str)), p, k)),
    'pt_no_association': ('pt <- list(other = 1)', lambda t, p, k: (t, {'other': 1}, k)),
    'pt_no_group': ('pt$association_df$cell_group <- NULL',
                    lambda t, p, k: (t, p.drop(columns='cell_group'), k)),
    'pt_missing_fdr': ('pt$association_df$pt_fdr <- NULL', lambda t, p, k: (t, p.drop(columns='pt_fdr'), k)),
}


def test_error_branches_match_r(tmp_path):
    _ERROR_TABLE.to_csv(tmp_path / 'hc.tsv', sep='\t', index=False, na_rep='NA')
    _ERROR_PT.to_csv(tmp_path / 'pt.tsv', sep='\t', index=False)
    script = [f'''suppressPackageStartupMessages({{library(dplyr); library(jsonlite)}})
source("{R_SOURCE}")
run <- function(edit) {{
  d <- read.delim("hc.tsv", stringsAsFactors = FALSE, na.strings = "NA")
  d$hc_module <- as.integer(d$hc_module); d$hc_row_order <- as.integer(d$hc_row_order)
  d$hc_selection_rank <- as.integer(d$hc_selection_rank)
  for (col in c("hc_eligible", "hc_candidate", "hc_difference_candidate")) d[[col]] <- as.logical(d[[col]])
  hc <- list(df = d[setdiff(names(d), c("hc_nearest_group_gap", "hc_candidate", "hc_difference_candidate",
                                          "hc_selection_rank"))]); cd <- list(df = d)
  pt <- list(association_df = read.delim("pt.tsv", stringsAsFactors = FALSE, colClasses = c(State = "character")))
  pt$association_df$pt_dynamic <- as.logical(pt$association_df$pt_dynamic)
  args <- list()
  eval(parse(text = edit))
  tryCatch({{do.call(integrate_pyscenic_evidence, c(list(hc, cd, pt), args)); "ok"}}, error = function(e) "error")
}}
res <- list(baseline = run(""))''']
    table = _ERROR_TABLE.rename(columns=NATIVE).drop(columns=['hc_candidate', 'hc_selection_rank'])
    table['module'] = pd.array(table.module, dtype='Int64')
    table['row_order'] = pd.array(table.row_order, dtype='Int64')
    baseline = integrate_pyscenic_evidence(table, _ERROR_PT)
    assert baseline['settings']['n_tier1'] == 1
    for case, (edit, modify) in ERROR_CASES.items():
        script.append(f'res[["{case}"]] <- run({json.dumps(edit)})')
        t, p, k = modify(table, _ERROR_PT, {})
        with pytest.raises((ValueError, TypeError)):
            integrate_pyscenic_evidence(t, p, **k)
    script.append('writeLines(toJSON(res, auto_unbox = TRUE), "errors.json")')
    (tmp_path / 'errors.R').write_text('\n'.join(script))
    proc = subprocess.run([RSCRIPT, '--vanilla', 'errors.R'], cwd=tmp_path, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr[-3000:]
    assert json.loads((tmp_path / 'errors.json').read_text()) == {'baseline': 'ok', **{c: 'error' for c in ERROR_CASES}}
