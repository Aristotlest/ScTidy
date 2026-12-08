"""R oracle: sc_regulon_specificity.analyze_pyscenic_modules vs r_scripts
analyze_pyscenic_modules.R on synthetic complete AUC (cell and sample mode).
Compares the shared statistical core per regulon x group: group means, rest
mean, delta, RSS (+rank), z, module and row order, eligibility, paired
consistency and nearest-group gap (R select_pyscenic_candidates). Python adds
its own main-eligibility flags; candidate selection has its own oracle in
tests/test_regulon_select_r_oracle.py.
"""
import _paths
import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pandas as pd
import pytest

from sctidy.sc_regulon_specificity import analyze_pyscenic_modules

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
                                   row_hclust_method=hclust_method)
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
    lexical = analyze_pyscenic_modules(auc, meta).set_index(key).sort_index()
    shuffled = analyze_pyscenic_modules(auc[auc.columns[::-1]], meta).set_index(key).sort_index()
    pd.testing.assert_series_equal(lexical.row_order, shuffled.row_order)
    assert lexical.attrs['leaf_order'] == 'lexical'
