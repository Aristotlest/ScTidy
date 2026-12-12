"""R oracle: sc_regulon_specificity.analyze_pyscenic_modules vs r_scripts
analyze_pyscenic_modules.R on synthetic complete AUC (cell and sample mode).
Compares the shared statistical core per regulon x group: group means, rest
mean, delta, RSS (+rank), z, module and row order, eligibility, paired
consistency and nearest-group gap (R select_pyscenic_candidates), and the other
R list elements (matrices, modules, module_summary, sample_summary, settings and
diagnostics counts). Python adds
its own main-eligibility flags; candidate selection has its own oracle in
tests/regulon/test_regulon_select_r_oracle.py.
"""
from tests import _paths
import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pandas as pd
import pytest

from sctidy.regulon.specificity import analyze_pyscenic_modules

RSCRIPT = _paths.RSCRIPT
R_SOURCE = _paths.r_script('analyze_pyscenic_modules.R')
pytestmark = pytest.mark.skipif(not (os.path.exists(RSCRIPT) and R_SOURCE.exists()),
                                reason='reference R or r_scripts missing')


def _data(seed=20261121, n_cells=240, n_regs=18):
    rng = np.random.default_rng(seed)
    groups = rng.choice(['Tcell', 'Bcell', 'Mono', 'NK'], n_cells, p=[.35, .25, .25, .15])
    samples = rng.choice(['S1', 'S2', 'S3'], n_cells)
    base = rng.gamma(2., .02, (n_cells, n_regs))
    for k, grp in enumerate(['Tcell', 'Bcell', 'Mono', 'NK']):
        base[groups == grp, 4 * k:4 * k + 3] += rng.gamma(3., .03, ((groups == grp).sum(), 3))
    base[:, -1] = 0.                                                 # total_auc_zero
    base[:, -2] = .05                                                # constant -> no variation
    regs = [f'R{i:02d}(+)' for i in rng.permutation(n_regs)]       # non-lexical input order
    cells = [f'cell{i:03d}' for i in range(n_cells)]
    auc = pd.DataFrame(base, index=cells, columns=regs)
    meta = pd.DataFrame({'celltype': groups, 'sample_id': samples}, index=cells)
    return auc, meta


# scTidy linkage names -> R hclust names.
_R_LINKAGE = {'ward': 'ward.D2', 'ward_d': 'ward.D'}

METHOD_CASES = [(None, None, 'euclidean', 'complete'), ('sample_id', None, 'euclidean', 'complete'),
                ('sample_id', 3, 'euclidean', 'complete'), ('sample_id', 3, 'manhattan', 'average'),
                (None, 2, 'canberra', 'ward'), ('sample_id', None, 'maximum', 'centroid'),
                (None, 4, 'minkowski', 'median'), ('sample_id', 3, 'euclidean', 'ward_d'),
                (None, 3, 'manhattan', 'single'), ('sample_id', 2, 'maximum', 'mcquitty'),
                # binary on nonzero z-scores: all distances 0, a pure tie-order case
                (None, 3, 'binary', 'average')]


@pytest.mark.parametrize('sample_column, k, dist_method, hclust_method', METHOD_CASES)
def test_modules_core_matches_r(tmp_path, sample_column, k, dist_method, hclust_method):
    auc, meta = _data()
    auc.rename_axis('cell').reset_index().to_csv(tmp_path / 'auc.tsv', sep='\t', index=False, float_format='%.17g')
    # R-side name: the R script reads the Seurat sample column orig.ident.
    meta.rename(columns={'sample_id': 'orig.ident'}).rename_axis('cell').reset_index().to_csv(
        tmp_path / 'meta.tsv', sep='\t', index=False)
    rs = 'NULL' if sample_column is None else '"orig.ident"'
    rk = 'NULL' if k is None else f'{k}L'
    (tmp_path / 'oracle.R').write_text(f'''suppressPackageStartupMessages({{library(dplyr); library(jsonlite)}})
source("{R_SOURCE}")
a <- read.delim("auc.tsv", check.names = FALSE); rownames(a) <- a$cell; a$cell <- NULL
m <- read.delim("meta.tsv", stringsAsFactors = FALSE, check.names = FALSE); rownames(m) <- m$cell; m$cell <- NULL
r <- analyze_pyscenic_modules(list(auc_matrix = as.matrix(a)), cell_metadata = m, cell_type_column = "celltype",
  sample_column = {rs}, row_cluster_k = {rk}, row_distance_method = "{dist_method}",
  row_hclust_method = "{_R_LINKAGE.get(hclust_method, hclust_method)}")
c <- select_pyscenic_candidates(r)
d <- dplyr::left_join(r$df, c$df[c("regulon", "cell_group", "hc_nearest_group_gap")], by = c("regulon", "cell_group"))
d$cell_group <- as.character(d$cell_group)
f <- function(x) lapply(x, function(v) if (is.double(v)) ifelse(is.na(v), "NA", sprintf("%.17g", v)) else v)
writeLines(toJSON(list(df = f(d), levels = r$settings$column_levels), na = "null"), "out.json")
''')
    proc = subprocess.run([RSCRIPT, '--vanilla', 'oracle.R'], cwd=tmp_path, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr[-3000:]
    out = json.loads((tmp_path / 'out.json').read_text())
    want = pd.DataFrame(out['df'])
    num = lambda col: np.array([np.nan if v in (None, 'NA') else float(v) for v in want[col]])

    got = analyze_pyscenic_modules(auc, meta, cell_type_column='celltype', sample_column=sample_column,
                                   row_cluster_k=k, leaf_order='input', row_distance_method=dist_method,
                                   row_hclust_method=hclust_method)['df']
    got = got.set_index(['regulon', 'cell_group']).loc[list(zip(want.regulon, want.cell_group))].reset_index()
    assert list(pd.unique(got.cell_group)) == out['levels']
    for py, r in (('mean_auc', 'hc_mean_auc'), ('rest_mean_auc', 'hc_mean_auc_rest'), ('delta_auc', 'hc_delta_auc'),
                  ('rss', 'hc_rss'), ('nearest_group_gap', 'hc_nearest_group_gap')):
        np.testing.assert_allclose(got[py].to_numpy(float), num(r), rtol=1e-10, atol=1e-13, equal_nan=True,
                                   err_msg=py)
    # z: R sets sd := 1 for ineligible regulons (z = centred mean, e.g. 0);
    # Python leaves z undefined (NaN) there. Eligible rows must agree.
    eligible = want['hc_eligible'].to_numpy(bool)
    np.testing.assert_allclose(got['mean_auc_z'].to_numpy(float)[eligible], num('hc_mean_z')[eligible],
                               rtol=1e-10, atol=1e-13)
    assert np.isnan(got['mean_auc_z'].to_numpy(float)[~eligible]).all() and (~eligible).any()
    if sample_column is not None:
        np.testing.assert_allclose(got['paired_consistency'].to_numpy(float), num('hc_consistency_fraction'),
                                   equal_nan=True)
        assert got['n_comparable_samples'].astype(float).fillna(-1).tolist() == \
            pd.Series(num('hc_n_comparable_samples')).fillna(-1).tolist()
    assert got['hc_tree_eligible'].tolist() == want['hc_eligible'].tolist()
    assert got['rss_rank'].astype(float).fillna(-1).tolist() == pd.Series(num('hc_rss_rank')).fillna(-1).tolist()
    assert got['module'].astype(float).fillna(-1).tolist() == pd.Series(num('hc_module')).fillna(-1).tolist()
    assert got['row_order'].astype(float).fillna(-1).tolist() == pd.Series(num('hc_row_order')).fillna(-1).tolist()


def test_leaf_order_validation_and_default_invariance():
    auc, meta = _data()
    with pytest.raises(ValueError, match='leaf_order'):
        analyze_pyscenic_modules(auc, meta, leaf_order='R')
    key = ['regulon', 'cell_group']
    lexical = analyze_pyscenic_modules(auc, meta)['df'].set_index(key).sort_index()
    shuffled = analyze_pyscenic_modules(auc[auc.columns[::-1]], meta)['df'].set_index(key).sort_index()
    pd.testing.assert_series_equal(lexical.row_order, shuffled.row_order)
    assert lexical.attrs['leaf_order'] == 'lexical'


LIST_CASES = [(None, None, 'euclidean', 'complete'), ('sample_id', 3, 'manhattan', 'average'),
              ('sample_id', None, 'maximum', 'centroid')]


@pytest.mark.parametrize('sample_column, k, dist_method, hclust_method', LIST_CASES)
def test_modules_list_elements_match_r(tmp_path, sample_column, k, dist_method, hclust_method):
    """The returned dict carries R's list elements with R's values (hc_ prefix dropped)."""
    auc, meta = _data()
    auc.iloc[:5, 2] = np.nan                       # some missing AUC -> auc_missingness diagnostics
    auc.rename_axis('cell').reset_index().to_csv(tmp_path / 'auc.tsv', sep='\t', index=False,
                                                  float_format='%.17g', na_rep='NA')
    meta.rename(columns={'sample_id': 'orig.ident'}).rename_axis('cell').reset_index().to_csv(
        tmp_path / 'meta.tsv', sep='\t', index=False)
    rs = 'NULL' if sample_column is None else '"orig.ident"'
    rk = 'NULL' if k is None else f'{k}L'
    (tmp_path / 'oracle.R').write_text(f'''suppressPackageStartupMessages(library(jsonlite))
source("{R_SOURCE}")
a <- read.delim("auc.tsv", check.names = FALSE); rownames(a) <- a$cell; a$cell <- NULL
m <- read.delim("meta.tsv", stringsAsFactors = FALSE, check.names = FALSE); rownames(m) <- m$cell; m$cell <- NULL
r <- analyze_pyscenic_modules(list(auc_matrix = as.matrix(a)), cell_metadata = m, cell_type_column = "celltype",
  sample_column = {rs}, row_cluster_k = {rk}, row_distance_method = "{dist_method}",
  row_hclust_method = "{_R_LINKAGE.get(hclust_method, hclust_method)}")
num <- function(x) ifelse(is.na(x), "NA", sprintf("%.17g", x))
mat <- function(x) list(rows = rownames(x), cols = colnames(x), values = num(as.vector(t(x))))
d <- r$diagnostics
writeLines(toJSON(list(
  mean = mat(r$group_mean_matrix), z = mat(r$group_z_matrix), eligible = r$df$hc_eligible[!duplicated(r$df$regulon)],
  modules = lapply(r$modules, function(v) if (is.double(v)) num(v) else v),
  module_summary = lapply(transform(r$module_summary, cell_group = as.character(cell_group)),
                          function(v) if (is.double(v)) num(v) else v),
  sample_summary = lapply(r$sample_summary, function(v) if (is.factor(v)) as.character(v) else v),
  settings = r$settings[c("column_levels", "row_cluster_k", "row_distance_method")],
  diag = list(n_cells_used = d$n_cells_used, n_regulons = d$n_regulons, n_groups = d$n_groups,
              group_counts = d$group_counts, n_eligible = d$n_eligible,
              n_missing_values = d$auc_missingness$n_missing_values,
              n_regulons_with_missing = d$auc_missingness$n_regulons_with_missing)),
  na = "null", auto_unbox = TRUE), "out.json")
''')
    proc = subprocess.run([RSCRIPT, '--vanilla', 'oracle.R'], cwd=tmp_path, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr[-3000:]
    want = json.loads((tmp_path / 'out.json').read_text())
    num = lambda values: np.array([np.nan if v in (None, 'NA') else float(v) for v in values])
    got = analyze_pyscenic_modules(auc, meta, cell_type_column='celltype', sample_column=sample_column,
                                   row_cluster_k=k, leaf_order='input', row_distance_method=dist_method,
                                   row_hclust_method=hclust_method)
    assert list(got) == ['df', 'group_mean_matrix', 'group_z_matrix', 'modules', 'module_summary',
                         'diagnostics', 'settings', 'sample_summary']
    # matrices: same regulon rows / group columns; z agrees on eligible regulons (NaN otherwise)
    for key, r_key in (('group_mean_matrix', 'mean'), ('group_z_matrix', 'z')):
        matrix = got[key]
        assert list(matrix.index) == want[r_key]['rows'] and list(matrix.columns) == want[r_key]['cols']
        expected = num(want[r_key]['values']).reshape(matrix.shape)
        rows = np.ones(len(matrix), bool) if key == 'group_mean_matrix' else np.array(want['eligible'], bool)
        np.testing.assert_allclose(matrix.to_numpy(float)[rows], expected[rows], rtol=1e-10, atol=1e-13,
                                   equal_nan=True, err_msg=key)
    modules, rm = got['modules'], want['modules']
    assert modules.regulon.tolist() == rm['regulon']
    assert modules.module.astype(float).fillna(-1).tolist() == pd.Series(num(rm['hc_module'])).fillna(-1).tolist()
    assert modules.row_order.astype(float).fillna(-1).tolist() == \
        pd.Series(num(rm['hc_row_order'])).fillna(-1).tolist()
    assert modules.hc_tree_eligible.tolist() == rm['hc_eligible']
    assert modules.dominant_group.tolist() == rm['hc_dominant_group']
    assert modules.dominant_tie.tolist() == rm['hc_dominant_tie']
    assert modules.dominant_groups.tolist() == rm['hc_dominant_groups']
    summary, rs_ = got['module_summary'], want['module_summary']
    assert summary.module.astype(int).tolist() == [int(v) for v in num(rs_['hc_module'])]
    assert summary.cell_group.tolist() == rs_['cell_group']
    assert summary.n_regulons.tolist() == rs_['hc_n_regulons']
    for py, r in (('mean_z', 'hc_mean_z'), ('mean_rss', 'hc_mean_rss'), ('mean_delta_auc', 'hc_mean_delta_auc')):
        np.testing.assert_allclose(summary[py].to_numpy(float), num(rs_[r]), rtol=1e-10, atol=1e-13,
                                   equal_nan=True, err_msg=py)
    assert summary.dominant.tolist() == rs_['hc_dominant']
    samples, rss_ = got['sample_summary'], want['sample_summary']
    if sample_column is None:
        assert samples.empty and not rss_.get('hc_sample')
    else:
        assert samples.sample_id.tolist() == rss_['hc_sample'] and samples.cell_group.tolist() == rss_['cell_group']
        assert samples.n_cells.tolist() == rss_['hc_n_cells']
        assert samples.meets_threshold.tolist() == rss_['hc_meets_threshold']
    settings = got['settings']
    assert settings['column_levels'] == want['settings']['column_levels']
    assert settings['row_cluster_k'] == want['settings']['row_cluster_k']
    assert settings['row_distance_method'] == dist_method and settings['row_hclust_method'] == hclust_method
    assert got['df'].attrs['row_hclust_method'] == hclust_method        # not a fixed backend label
    diag, rd = got['diagnostics'], want['diag']
    for name in ('n_cells_used', 'n_regulons', 'n_groups', 'group_counts', 'n_eligible'):
        assert diag[name] == rd[name], name
    assert diag['auc_missingness'] == dict(n_missing_values=rd['n_missing_values'],
                                           n_regulons_with_missing=rd['n_regulons_with_missing'])


def test_module_result_feeds_the_downstream_functions_whole():
    """select / heatmap / conditions take the whole result as they take its df."""
    from sctidy.regulon.module_plotting import prepare_pyscenic_modules_heatmap
    from sctidy.regulon.specificity import select_pyscenic_candidates
    from sctidy.regulon.conditions import _modules
    auc, meta = _data()
    result = analyze_pyscenic_modules(auc, meta, row_cluster_k=3)
    pd.testing.assert_frame_equal(select_pyscenic_candidates(result), select_pyscenic_candidates(result['df']))
    pd.testing.assert_frame_equal(pd.DataFrame(prepare_pyscenic_modules_heatmap(result)),
                                  pd.DataFrame(prepare_pyscenic_modules_heatmap(result['df'])))
    pd.testing.assert_frame_equal(_modules(result), _modules(result['df']))
    with pytest.raises(TypeError, match='analyze_pyscenic_modules result'):
        select_pyscenic_candidates({'no_df': 1})
