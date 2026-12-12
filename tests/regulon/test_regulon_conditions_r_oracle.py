'''R oracle: sc_regulon_conditions.analyze_pyscenic_conditions vs r_scripts
analyze_pyscenic_conditions.R (sourced unchanged after analyze_pyscenic_modules.R)
on synthetic AUC with NA cells, an all-zero and a sparsely observed regulon, a rare
cell group (too few cells for higher thresholds), a design sample with no cells,
shuffled design rows and metadata order, factor vs character groups, and module
tables with ineligible / NA-eligible / NA-module / absent members.

Compared exactly (row order, strings, integers, logicals, NA positions):
sample_df, response_df, module_summary keys/counts/flags, group levels and counts,
sample coverage, condition sample IDs, contrast labels and diagnostics/settings keys.
Floats (means, fractions, deltas, module mean/median) at rtol 1e-10, atol 1e-15.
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

from sctidy.regulon.conditions import analyze_pyscenic_conditions

RSCRIPT = _paths.RSCRIPT
R_DIR = _paths.R_SCRIPTS_DIR
R_SOURCE = R_DIR / 'analyze_pyscenic_conditions.R'
R_MODULES = R_DIR / 'analyze_pyscenic_modules.R'
pytestmark = pytest.mark.skipif(not (os.path.exists(RSCRIPT) and R_SOURCE.exists() and R_MODULES.exists()),
                                reason='reference R or r_scripts missing')

GROUPS = ['Tcell', 'Mono', 'Bcell']
DESIGN = pd.DataFrame({'sample_id': ['s_kt', 's_wc', 's_kc', 's_wt'],
                       'genotype': ['KO', 'WT', 'KO', 'WT'],
                       'treatment': ['stim', 'ctrl', 'ctrl', 'stim']})
MODULES = pd.DataFrame({
    'regulon': ['R03(+)', 'R00(+)', 'R07(-)', 'R01(+)', 'R05(+)', 'R02(+)', 'ghost(+)', 'R04(+)', 'R06(+)', 'zero(+)'],
    'hc_module': pd.array([2, 1, 1, 2, 1, pd.NA, 2, 3, pd.NA, 1], dtype='Int64'),
    'hc_eligible': pd.array([True, True, True, True, False, True, True, pd.NA, False, True], dtype='boolean')})


def _data(seed=20261122, n_regs=8):
    rng = np.random.default_rng(seed)
    rows = []
    for sid in DESIGN.sample_id:
        for grp, n in [('Tcell', 40), ('Mono', 25), ('Bcell', 18)]:
            rows += [(grp, sid)] * int(n + rng.integers(-5, 6))
    rows += [('NK', 's_wc')] * 3 + [('NK', 's_kc')] * 2 + [('NK', 's_kt')] * 1   # rare group, none in s_wt
    meta = pd.DataFrame(rows, columns=['celltype', 'sample_id'])
    meta = meta.sample(frac=1, random_state=7).reset_index(drop=True)          # interleaved appearance order
    meta.index = [f'cell{i:04d}' for i in range(len(meta))]
    regs = [f'R{i:02d}' + ('(-)' if i == 7 else '(+)') for i in range(n_regs)]
    shift = {(g, s): rng.normal(0, .02, n_regs) for g in GROUPS + ['NK'] for s in DESIGN.sample_id}
    base = rng.gamma(2., .03, (len(meta), n_regs))
    base += np.array([shift[g, s] for g, s in zip(meta.celltype, meta['sample_id'])])
    base = np.clip(base, 0, None)
    base[rng.random(base.shape) < .08] = np.nan                                 # scattered missing AUC
    sparse = (meta.celltype.eq('Mono') & meta['sample_id'].eq('s_kc')).to_numpy()
    base[sparse, 2] = np.nan
    base[np.flatnonzero(sparse)[:2], 2] = .04                                   # 2 observed cells only
    base[meta.celltype.eq('Bcell').to_numpy() & meta['sample_id'].eq('s_wt').to_numpy(), 6] = np.nan
    auc = pd.DataFrame(base, index=meta.index, columns=regs)
    auc['zero(+)'] = 0.
    auc = auc[[auc.columns[i] for i in [3, 0, 8, 5, 1, 7, 2, 6, 4]]]              # non-lexical regulon order
    return auc, meta


# name, R args, Python kwargs, modifier
CASES = {
    'default': ('genotype_levels = c("WT", "KO"), treatment_levels = c("ctrl", "stim")',
                dict(genotype_levels=['WT', 'KO'], treatment_levels=['ctrl', 'stim']), None),
    'min3_modules_factor': ('genotype_levels = c("WT", "KO"), treatment_levels = c("ctrl", "stim"), '
                            'min_cells_per_sample_group = 3L, module_result = list(modules = mod)',
                            dict(genotype_levels=['WT', 'KO'], treatment_levels=['ctrl', 'stim'],
                                 min_cells_per_sample_group=3, module=True), 'factor'),
    'missing_sample_reversed': ('genotype_levels = c("KO", "WT"), treatment_levels = c("stim", "ctrl"), '
                                'min_cells_per_sample_group = 2L, module_result = list(modules = mod)',
                                dict(genotype_levels=['KO', 'WT'], treatment_levels=['stim', 'ctrl'],
                                     min_cells_per_sample_group=2, module=True), 'drop_s_wt'),
}


def _prepare(modifier):
    auc, meta = _data()
    if modifier == 'drop_s_wt':
        keep = meta['sample_id'].ne('s_wt')
        meta, auc = meta[keep], auc[keep.to_numpy()]
    auc = auc.iloc[np.random.default_rng(3).permutation(len(auc))]              # AUC order != metadata order
    return auc, meta


def _r_meta(meta):
    # R-side name: the R script reads the Seurat sample column orig.ident.
    return meta.rename(columns={'sample_id': 'orig.ident'})


def _write_inputs(tmp_path, auc, meta):
    auc.rename_axis('cell').reset_index().to_csv(tmp_path / 'auc.tsv', sep='\t', index=False,
                                                 float_format='%.17g', na_rep='NA')
    _r_meta(meta).rename_axis('cell').reset_index().to_csv(tmp_path / 'meta.tsv', sep='\t', index=False)
    DESIGN.to_csv(tmp_path / 'design.tsv', sep='\t', index=False)
    MODULES.to_csv(tmp_path / 'modules.tsv', sep='\t', index=False, na_rep='NA')


_R_READ = f'''suppressPackageStartupMessages(library(jsonlite))
source("{R_MODULES}")
source("{R_SOURCE}")
a <- read.delim("auc.tsv", check.names = FALSE, na.strings = "NA"); rownames(a) <- a$cell; a$cell <- NULL
a <- as.matrix(a)
m <- read.delim("meta.tsv", stringsAsFactors = FALSE, check.names = FALSE); rownames(m) <- m$cell; m$cell <- NULL
d <- read.delim("design.tsv", stringsAsFactors = FALSE)
mod <- read.delim("modules.tsv", stringsAsFactors = FALSE, na.strings = "NA")
mod$hc_module <- as.integer(mod$hc_module); mod$hc_eligible <- as.logical(mod$hc_eligible)
'''


def _run_r(tmp_path, r_args, modifier):
    factor = 'm$celltype <- factor(m$celltype, levels = c("unused", "Mono", "NK", "Bcell", "Tcell"))\n' \
        if modifier == 'factor' else ''
    (tmp_path / 'oracle.R').write_text(_R_READ + factor + f'''
r <- analyze_pyscenic_conditions(list(auc_matrix = a), cell_metadata = m, cell_type_column = "celltype",
                                 sample_design = d, {r_args})
f <- function(x) lapply(x, function(v) if (is.double(v)) ifelse(is.na(v), "NA", sprintf("%.17g", v)) else v)
g <- function(x) if (nrow(x)) f(x) else list()
dg <- r$diagnostics
out <- list(sample_df = g(r$sample_df), response_df = g(r$response_df), module_summary = g(r$module_summary),
            module_summary_columns = names(r$module_summary), sample_df_columns = names(r$sample_df),
            response_df_columns = names(r$response_df),
            diagnostics_names = names(dg), settings_names = names(r$settings),
            group_levels = dg$group_levels, group_counts = dg$group_counts,
            observed_input_samples = dg$observed_input_samples,
            missing_design_samples = I(dg$missing_design_samples),
            sample_coverage = as.list(dg$sample_coverage), condition_sample_ids = as.list(dg$condition_sample_ids),
            contrast_labels = as.list(dg$contrast_labels), response_contrasts = as.list(dg$response_contrasts),
            scalars = dg[c("annotation_source", "auc_orientation", "n_cells_auc", "n_cells_unmatched",
                           "n_cells_matched", "n_cells_excluded_missing_annotation", "n_cells_used",
                           "n_regulons", "n_groups", "n_design_samples", "min_cells_per_sample_group",
                           "module_result_supplied", "exploratory", "sample_id_policy", "response_note")],
            design_model = r$settings$design_model)
writeLines(toJSON(out, na = "null", auto_unbox = TRUE, digits = NA), "out.json")
''')
    proc = subprocess.run([RSCRIPT, '--vanilla', 'oracle.R'], cwd=tmp_path, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr[-3000:]
    return json.loads((tmp_path / 'out.json').read_text())


def _num(values):
    return np.array([np.nan if v in (None, 'NA') else float(v) for v in values])


def _obj(series):
    return [None if pd.isna(v) else (bool(v) if isinstance(v, (bool, np.bool_)) else
            int(v) if isinstance(v, (int, np.integer)) else str(v)) for v in series.astype(object)]


def _compare_table(got, want, floats, rename=None):
    got = got.rename(columns=rename or {})
    assert len(got) == len(next(iter(want.values()))), 'row count'
    for col, values in want.items():
        if col in floats:
            np.testing.assert_allclose(got[col].astype(float).to_numpy(), _num(values), rtol=1e-10, atol=1e-15,
                                       equal_nan=True, err_msg=col)
        else:
            assert _obj(got[col]) == values, col


SAMPLE_FLOATS = {'cond_valid_fraction', 'cond_mean_auc'}
RESPONSE_FLOATS = {'cond_reference_baseline_auc', 'cond_reference_target_auc', 'cond_comparison_baseline_auc',
                   'cond_comparison_target_auc', 'cond_reference_treatment_delta',
                   'cond_comparison_treatment_delta', 'cond_response_difference'}
MODULE_FLOATS = {'cond_fraction_comparable', 'cond_mean_delta', 'cond_median_delta', 'cond_fraction_positive',
                 'cond_fraction_negative'}


@pytest.mark.parametrize('name', list(CASES))
def test_conditions_match_r(tmp_path, name):
    r_args, kwargs, modifier = CASES[name]
    auc, meta = _prepare(modifier)
    _write_inputs(tmp_path, auc, meta)
    want = _run_r(tmp_path, r_args, modifier)
    kwargs = dict(kwargs)
    py_meta = meta.copy()
    if modifier == 'factor':
        py_meta['celltype'] = pd.Categorical(py_meta.celltype, categories=['unused', 'Mono', 'NK', 'Bcell', 'Tcell'])
    if kwargs.pop('module', False):
        kwargs['module_table'] = MODULES.rename(columns={'hc_eligible': 'hc_tree_eligible'})
    got = analyze_pyscenic_conditions(auc, py_meta, sample_design=DESIGN, **kwargs)
    assert list(got) == ['sample_df', 'response_df', 'module_summary', 'diagnostics', 'settings']
    rename = {'hc_tree_eligible': 'hc_eligible'}

    assert list(got['sample_df'].columns) == want['sample_df_columns']
    assert list(got['response_df'].rename(columns=rename).columns) == want['response_df_columns']
    assert list(got['module_summary'].columns) == want['module_summary_columns']
    _compare_table(got['sample_df'], want['sample_df'], SAMPLE_FLOATS)
    _compare_table(got['response_df'], want['response_df'], RESPONSE_FLOATS, rename)
    if want['module_summary']:
        _compare_table(got['module_summary'], want['module_summary'], MODULE_FLOATS)
    else:
        assert got['module_summary'].empty

    dg, st = got['diagnostics'], got['settings']
    assert list(dg) == want['diagnostics_names'] and list(st) == want['settings_names']
    assert dg['group_levels'] == want['group_levels'] == st['group_levels']
    assert dg['group_counts'] == want['group_counts']
    assert dg['observed_input_samples'] == want['observed_input_samples']
    assert dg['missing_design_samples'] == want['missing_design_samples']
    _compare_table(dg['sample_coverage'], want['sample_coverage'], set())
    for key in ['condition_sample_ids', 'contrast_labels', 'response_contrasts']:
        assert dg[key] == want[key] == st[key], key
    for key, value in want['scalars'].items():
        assert dg[key] == value, key
    assert st['design_model'] == want['design_model']

    # Each case must actually exercise the NA / threshold branches it is meant to cover.
    resp = pd.DataFrame(want['response_df'])
    if name == 'missing_sample_reversed':
        # WT stim (comparison target) has no cells: every comparison delta is NA, never 0.
        assert want['missing_design_samples'] == ['s_wt']
        assert not resp['cond_comparison_comparable'].any() and resp['cond_reference_comparable'].any()
        assert not resp['cond_reference_comparable'].all()
    else:
        assert resp['cond_response_comparable'].any() and not resp['cond_response_comparable'].all()
    if want['module_summary']:
        ms = pd.DataFrame(want['module_summary'])
        assert (ms.cond_n_comparable < ms.cond_n_module_regulons).any()


ERROR_CASES = ['replicate', 'extra_sample', 'unknown_level', 'negative_auc', 'inf_auc', 'empty_sample_id',
               'same_column', 'one_level', 'duplicate_level', 'five_rows', 'bad_eligible']


def _error_inputs(case):
    auc, meta = _data()
    design = DESIGN.copy()
    kw = dict(genotype_levels=['WT', 'KO'], treatment_levels=['ctrl', 'stim'])
    module = None
    if case == 'replicate':
        design.loc[0, ['genotype', 'treatment']] = ['WT', 'ctrl']
    if case == 'extra_sample':
        meta.iloc[0, meta.columns.get_loc('sample_id')] = 's_other'
    if case == 'unknown_level':
        design.loc[0, 'genotype'] = 'HET'
    if case == 'negative_auc':
        auc.iloc[0, 0] = -.1
    if case == 'inf_auc':
        auc.iloc[0, 0] = np.inf
    if case == 'empty_sample_id':
        meta.iloc[0, meta.columns.get_loc('sample_id')] = ''
    if case == 'same_column':
        kw['sample_column'] = 'celltype'
    if case == 'one_level':
        kw['genotype_levels'] = ['WT']
    if case == 'duplicate_level':
        kw['treatment_levels'] = ['ctrl', 'ctrl']
    if case == 'five_rows':
        design = pd.concat([design, design.iloc[[0]].assign(sample_id='s_x')], ignore_index=True)
    if case == 'bad_eligible':
        module = MODULES.assign(hc_eligible=['yes'] * len(MODULES))
    return auc, meta, design, kw, module


def test_error_branches_match_r(tmp_path):
    script = [_R_READ.replace('read.delim("auc.tsv"', 'read.delim(file.path(dir, "auc.tsv")')
              .replace('read.delim("meta.tsv"', 'read.delim(file.path(dir, "meta.tsv")')
              .replace('read.delim("design.tsv"', 'read.delim(file.path(dir, "design.tsv")')
              .replace('read.delim("modules.tsv"', 'read.delim(file.path(dir, "modules.tsv")')
              .replace('mod$hc_eligible <- as.logical(mod$hc_eligible)', '')]
    script[0] = script[0].replace('a <- read.delim', 'run <- function(dir, sc, gl, tl, use_mod) {\na <- read.delim', 1)
    script.append('''tryCatch({analyze_pyscenic_conditions(list(auc_matrix = a), cell_metadata = m,
  cell_type_column = "celltype", sample_column = sc, sample_design = d, genotype_levels = gl,
  treatment_levels = tl, module_result = if (use_mod) list(modules = mod) else NULL); "ok"},
  error = function(e) "error")
}
res <- list()''')
    for case in ERROR_CASES:
        auc, meta, design, kw, module = _error_inputs(case)
        d = tmp_path / case
        d.mkdir()
        auc.rename_axis('cell').reset_index().to_csv(d / 'auc.tsv', sep='\t', index=False, float_format='%.17g',
                                                     na_rep='NA')
        _r_meta(meta).rename_axis('cell').reset_index().to_csv(d / 'meta.tsv', sep='\t', index=False)
        design.to_csv(d / 'design.tsv', sep='\t', index=False)
        (MODULES if module is None else module).to_csv(d / 'modules.tsv', sep='\t', index=False, na_rep='NA')
        vec = lambda x: 'c(' + ', '.join(f'"{v}"' for v in x) + ')'
        script.append(f'res[["{case}"]] <- run("{d}", "{kw.get("sample_column", "orig.ident")}", '
                      f'{vec(kw["genotype_levels"])}, {vec(kw["treatment_levels"])}, {str(module is not None).upper()})')
        with pytest.raises((ValueError, TypeError)):
            analyze_pyscenic_conditions(
                auc, meta, sample_design=design, cell_type_column='celltype',
                module_table=None if module is None else module.rename(columns={'hc_eligible': 'hc_tree_eligible'}),
                **kw)
    script.append('writeLines(toJSON(res, auto_unbox = TRUE), "errors.json")')
    (tmp_path / 'errors.R').write_text('\n'.join(script))
    proc = subprocess.run([RSCRIPT, '--vanilla', 'errors.R'], cwd=tmp_path, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr[-3000:]
    assert json.loads((tmp_path / 'errors.json').read_text()) == {c: 'error' for c in ERROR_CASES}


def test_unannotated_or_partial_cells_raise_instead_of_r_dropping():
    # R intersects barcodes and drops unannotated cells with a warning; the native
    # function keeps the exact-barcode policy and raises (R matching is not provided).
    auc, meta = _data()
    kw = dict(sample_design=DESIGN, genotype_levels=['WT', 'KO'], treatment_levels=['ctrl', 'stim'],
              cell_type_column='celltype')
    with pytest.raises(ValueError, match='barcode'):
        analyze_pyscenic_conditions(auc.iloc[1:], meta, **kw)
    meta = meta.copy()
    meta.iloc[0, 0] = None
    with pytest.raises(ValueError):
        analyze_pyscenic_conditions(auc, meta, **kw)
