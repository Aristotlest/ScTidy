'''R oracle: sc_regulon_pseudotime.analyze_pyscenic_pseudotime_by_cell vs r_scripts
analyze_pyscenic_pseudotime.R on synthetic AUC and metadata (3 cell_group x State blocks
plus one undersized block, 3 samples). Compares cell-level Spearman rho/p, global BH FDR,
dynamic flag, support level, exclusion reason, adaptive-bin pooled and per-sample profiles,
and trajectory HC module/row order. Rows are aligned by key, not by position.
'''
from tests import _paths
import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pandas as pd
import pytest

from sctidy.regulon.pseudotime import _pseudotime_bins, analyze_pyscenic_pseudotime_by_cell

RSCRIPT = _paths.RSCRIPT
R_SOURCE = _paths.r_script('analyze_pyscenic_pseudotime.R')
pytestmark = pytest.mark.skipif(not (os.path.exists(RSCRIPT) and R_SOURCE.exists()),
                                reason='reference R or r_scripts missing')

CASES = [
    ('', {}),
    ('row_cluster_k = 2L, row_distance_method = "manhattan", row_hclust_method = "average"',
     dict(row_cluster_k=2, row_distance_method='manhattan', row_hclust_method='average')),
    ('min_cells_per_bin = 30L, min_pt_range = 2, min_abs_rho = 0.2, max_fdr = 0.2, row_hclust_method = "ward.D2"',
     dict(min_cells_per_bin=30, min_pt_range=2.0, min_abs_rho=0.2, fdr_cutoff=0.2, row_hclust_method='ward')),
    ('row_cluster_k = 4L, row_distance_method = "maximum", row_hclust_method = "mcquitty"',
     dict(row_cluster_k=4, row_distance_method='maximum', row_hclust_method='mcquitty')),
]
KEY = ['cell_group', 'State', 'regulon']


def _data(seed=20261121, n_regs=24):
    rng = np.random.default_rng(seed)
    blocks = [('Tcell', 'S1', 220), ('Tcell', 'S2', 160), ('Mono', 'S1', 140), ('NK', 'S1', 12)]
    meta = pd.concat([pd.DataFrame({'celltype': g, 'State': s, 'Pseudotime': np.round(rng.uniform(0, 10, n), 3),
                                    'sample_id': rng.choice(['P1', 'P2', 'P3'], n)}) for g, s, n in blocks],
                     ignore_index=True)
    meta.index = [f'cell{i:04d}' for i in range(len(meta))]
    pt = meta['Pseudotime'].to_numpy()
    base = rng.gamma(2., .02, (len(meta), n_regs))
    for idx in meta.groupby(['celltype', 'State']).indices.values():
        slope = rng.choice([-1., 0., 0., 1.], n_regs) * rng.uniform(.01, .04, n_regs)
        base[idx] += pt[idx][:, None] * slope[None, :] + np.clip(-slope, 0, None)[None, :] * 10
    base[:, -1] = .05                                                # constant -> constant_auc
    regs = [f'R{i:02d}(+)' for i in rng.permutation(n_regs)]       # non-lexical input order
    return pd.DataFrame(base, index=meta.index, columns=regs), meta


def _run_r(tmp_path, auc, meta, r_args):
    auc.rename_axis('cell').reset_index().to_csv(tmp_path / 'auc.tsv', sep='\t', index=False, float_format='%.17g')
    # The R script keeps its Seurat sample column name.
    meta.rename(columns={'sample_id': 'orig.ident'}).rename_axis('cell').reset_index().to_csv(tmp_path / 'meta.tsv', sep='\t', index=False, float_format='%.17g')
    extra = ', ' + r_args if r_args else ''
    (tmp_path / 'oracle.R').write_text(f'''suppressPackageStartupMessages(library(jsonlite))
source("{R_SOURCE}")
a <- read.delim("auc.tsv", check.names = FALSE); rownames(a) <- a$cell; a$cell <- NULL
m <- read.delim("meta.tsv", stringsAsFactors = FALSE, check.names = FALSE); rownames(m) <- m$cell; m$cell <- NULL
r <- analyze_pyscenic_pseudotime(list(auc_matrix = t(as.matrix(a))), cell_metadata = m{extra})
f <- function(x) lapply(x, function(v) if (is.double(v)) ifelse(is.na(v), "NA", sprintf("%.17g", v)) else v)
g <- function(x) if (nrow(x)) f(x) else list()
writeLines(toJSON(lapply(r[c("association_df", "sample_curve_df", "trajectory_profile_df", "trajectory_modules")], g), na = "null"), "out.json")
''')
    proc = subprocess.run([RSCRIPT, '--vanilla', 'oracle.R'], cwd=tmp_path, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr[-3000:]
    return json.loads((tmp_path / 'out.json').read_text())


def _num(values):
    return np.array([np.nan if v in (None, 'NA') else float(v) for v in values])


def _align(got, want, keys):
    w = pd.DataFrame(want).rename(columns={'orig.ident': 'sample_id'})
    k = lambda d: d[keys].astype(str).agg('|'.join, axis=1)
    assert len(got) == len(w) > 0
    assert set(k(got)) == set(k(w))
    return got.set_index(k(got)).loc[k(w)], w


def _compare(got, want, cols, rtol=1e-10, atol=1e-13):
    for c in cols:
        np.testing.assert_allclose(got[c].astype(float).to_numpy(), _num(want[c]), rtol=rtol, atol=atol,
                                   equal_nan=True, err_msg=c)


def test_bins_follow_r_ceiling_rule():
    assert _pseudotime_bins(45, 20).tolist() == [1] * 20 + [2] * 20 + [3] * 5
    assert len(_pseudotime_bins(19, 20)) == 0


def test_unsupported_selectors_raise():
    auc, meta = _data()
    with pytest.raises(ValueError, match='row_distance_method'):
        analyze_pyscenic_pseudotime_by_cell(auc, meta, row_distance_method='correlation')
    with pytest.raises(ValueError, match='row_hclust_method'):
        analyze_pyscenic_pseudotime_by_cell(auc, meta, row_hclust_method='centroid')


@pytest.mark.parametrize('r_args, kwargs', CASES, ids=['default', 'manhattan_average_k2', 'ward_bin30_relaxed', 'maximum_mcquitty_k4'])
def test_pseudotime_matches_r(tmp_path, r_args, kwargs):
    auc, meta = _data()
    want = _run_r(tmp_path, auc, meta, r_args)
    got = analyze_pyscenic_pseudotime_by_cell(auc, meta, **kwargs)
    assert list(got) == ['association_df', 'sample_curve_df', 'trajectory_profile_df', 'trajectory_modules',
                         'diagnostics', 'settings']

    a, w = _align(got['association_df'], want['association_df'], KEY)
    _compare(a, w, ['pt_n_cells', 'pt_n_samples', 'pt_pt_min', 'pt_pt_max', 'pt_pt_range', 'pt_rho', 'pt_fdr',
                    'pt_dynamic', 'pt_module', 'pt_row_order'])
    # R keeps pt_pvalue; scTidy publishes pt_p_value. Compare under the R name.
    _compare(a.rename(columns={'pt_p_value': 'pt_pvalue'}), w, ['pt_pvalue'], rtol=1e-8, atol=1e-300)
    assert a['pt_support_level'].tolist() == w['pt_support_level'].tolist()
    assert a['pt_exclusion_reason'].astype(object).fillna('NA').tolist() == w['pt_exclusion_reason'].fillna('NA').tolist()
    assert {'insufficient_cells', 'constant_auc'} <= set(w['pt_exclusion_reason'].dropna())
    assert w['pt_dynamic'].any() and not w['pt_dynamic'].all()
    assert got['diagnostics']['n_dynamic'] == int(w['pt_dynamic'].sum())

    p, wp = _align(got['trajectory_profile_df'], want['trajectory_profile_df'], KEY + ['pt_bin'])
    _compare(p, wp, ['pt_n_cells', 'pt_bin_min', 'pt_bin_max', 'pt_bin_median', 'pt_mean_auc', 'pt_n_samples'])

    m, wm = _align(got['trajectory_modules'], want['trajectory_modules'], KEY)
    _compare(m, wm, ['pt_module', 'pt_row_order', 'pt_hc_eligible'])

    s, ws = _align(got['sample_curve_df'], want['sample_curve_df'], ['cell_group', 'State', 'sample_id', 'regulon', 'pt_bin'])
    _compare(s, ws, ['pt_n_cells', 'pt_bin_min', 'pt_bin_max', 'pt_bin_median', 'pt_mean_auc'])
