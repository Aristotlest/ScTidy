"""Milo ``solver='edger'`` against R miloR 2.10.0 ``testNhoods`` (defaults).

The neighbourhoods and the samples x neighbourhoods counts come from
``build_milo_nhoods`` / ``run_milo_da``; the same counts, nhood membership,
index cells and kth-neighbour distances are loaded into an R ``Milo`` object
and ``testNhoods(design, design.df)`` runs with its defaults (TMM,
estimateDisp, glmQLFit(robust=TRUE, legacy=TRUE), glmQLFTest, k-distance
spatial FDR). ``nhoodDistances`` holds one 1 x k matrix per index cell whose
kth smallest positive entry is the scTidy ``kth_distance``, so the R
k-distance weights equal the scTidy weights by construction.

With ``model_contrasts`` the scTidy/pertpy design drops the intercept
(``+ 0``); the R call uses the same intercept-free formula.

Synthetic data only; R runs in a temporary directory with --vanilla.
"""
from tests import _paths
import json
import os
import subprocess
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from tests.stats.test_milo_vendor import _adata
from sctidy.stats.milo import build_milo_nhoods, run_milo_da

RSCRIPT = _paths.RSCRIPT
HAS_R = os.path.exists(RSCRIPT)
needs_r = pytest.mark.skipif(not HAS_R, reason=f'R reference Rscript missing: {RSCRIPT}')
needs_formulaic = pytest.mark.skipif(
    __import__('importlib.util').util.find_spec('formulaic') is None, reason='formulaic not installed')

RTOL = 1e-6
K = 5
COLUMNS = {'logFC': 'log_fc', 'logCPM': 'log_cpm', 'F': 'f_statistic', 'PValue': 'p_value',
           'FDR': 'fdr', 'SpatialFDR': 'spatial_fdr'}

CASES = {
    # name: (scTidy design, model_contrasts, R design)
    'condition': ('~ condition', None, '~ condition'),
    'batch_condition': ('~ batch + condition', None, '~ batch + condition'),
    'age_condition': ('~ age + condition', None, '~ age + condition'),
    'contrast': ('~ condition', 'conditionB - conditionA', '~ condition + 0'),
    'batch_contrast': ('~ batch + condition', 'batchb2 - batchb1', '~ batch + condition + 0'),
}


@pytest.fixture(scope='module')
def nhoods():
    cells = _adata()
    return build_milo_nhoods(cells, neighbors_key='neighbors', prop=0.15, random_seed=3)


def _run_r(tmp_path, a, result, design, contrast):
    counts = result['counts']
    res = result['results']
    cell_names = list(a.obs_names)
    pos = {name: i for i, name in enumerate(cell_names)}
    index = np.array([pos[c] for c in res['index_cell']]) + 1
    np.savetxt(tmp_path / 'counts.csv', counts.X.toarray().T, delimiter=',', fmt='%.17g')
    np.savetxt(tmp_path / 'kth.csv', res['kth_distance'].to_numpy(dtype=float), fmt='%.17g')
    np.savetxt(tmp_path / 'index.csv', index, fmt='%d')
    np.savetxt(tmp_path / 'pca.csv', a.obsm['X_pca'], delimiter=',', fmt='%.17g')
    nh = sparse.coo_matrix(a.obsm['nhoods'])
    np.savetxt(tmp_path / 'nhoods.csv', np.column_stack([nh.row + 1, nh.col + 1]), delimiter=',',
               fmt='%d')
    obs = counts.obs.copy()
    obs.insert(0, 'sample_id', counts.obs_names)
    obs.to_csv(tmp_path / 'design.csv', index=False)
    (tmp_path / 'cells.txt').write_text('\n'.join(cell_names) + '\n')
    contrast_arg = f', model.contrasts = "{contrast}"' if contrast else ''
    (tmp_path / 'oracle.R').write_text(f'''suppressPackageStartupMessages({{
  library(miloR); library(edgeR); library(SingleCellExperiment); library(Matrix); library(jsonlite)}})
stopifnot(packageVersion("miloR") == "2.10.0", packageVersion("edgeR") == "5.0.0")
counts <- unname(as.matrix(read.csv("counts.csv", header = FALSE)))
kth <- scan("kth.csv", quiet = TRUE)
index <- as.integer(scan("index.csv", quiet = TRUE))
pca <- unname(as.matrix(read.csv("pca.csv", header = FALSE)))
cells <- readLines("cells.txt")
nh <- as.matrix(read.csv("nhoods.csv", header = FALSE))
dd <- read.csv("design.csv", stringsAsFactors = FALSE)
rownames(dd) <- dd$sample_id
for (v in setdiff(colnames(dd), "sample_id")) if (is.character(dd[[v]])) dd[[v]] <- factor(dd[[v]])
rownames(pca) <- cells
colnames(counts) <- dd$sample_id
rownames(counts) <- as.character(seq_len(nrow(counts)))
sce <- SingleCellExperiment(assays = list(counts = Matrix(0, 1, length(cells), sparse = TRUE,
  dimnames = list("g", cells))), reducedDims = list(PCA = pca))
x <- Milo(sce)
x@nhoods <- sparseMatrix(i = nh[, 1], j = nh[, 2], x = 1, dims = c(length(cells), length(index)),
  dimnames = list(cells, as.character(seq_along(index))))
x@graph <- list(graph = igraph::make_empty_graph(length(cells), directed = FALSE))
x@nhoodIndex <- as.list(index)
x@nhoodCounts <- Matrix(counts, sparse = TRUE)
x@nhoodDistances <- setNames(lapply(seq_along(index), function(i)
  matrix(c(rep(kth[i] / 2, {K - 1}), kth[i]), nrow = 1, dimnames = list(cells[index[i]], NULL))),
  as.character(index))
x@.k <- {K}
res <- suppressMessages(testNhoods(x, design = {design}, design.df = dd{contrast_arg}))
res <- res[order(res$Nhood), ]
f <- function(v) {{ v <- as.vector(v); ifelse(is.na(v), "NA", sprintf("%.17g", v)) }}
writeLines(toJSON(list(logFC = f(res$logFC), logCPM = f(res$logCPM), F = f(res$F),
  PValue = f(res$PValue), FDR = f(res$FDR), SpatialFDR = f(res$SpatialFDR),
  Nhood = f(res$Nhood))), "out.json")
''')
    env = {k: v for k, v in os.environ.items() if k != 'R_LIBS'}
    proc = subprocess.run([RSCRIPT, '--vanilla', 'oracle.R'], cwd=tmp_path, capture_output=True,
                          text=True, env=env)
    assert proc.returncode == 0, proc.stderr[-3000:]
    out = json.loads((tmp_path / 'out.json').read_text())
    return {k: np.array([np.nan if v == 'NA' else float(v) for v in vals])
            for k, vals in out.items()}


def _record(name, report):
    path = os.environ.get('SCTIDY_EDGER_ORACLE_REPORT')
    if path:
        with open(path, 'a') as handle:
            handle.write(json.dumps({'scenario': f'milo:{name}', **report}) + '\n')


@needs_r
@needs_formulaic
@pytest.mark.parametrize('name', list(CASES))
def test_milo_edger_matches_milor_testnhoods(tmp_path, nhoods, name):
    design, contrast, r_design = CASES[name]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        result = run_milo_da(nhoods, sample_column='sample', design=design,
                             model_contrasts=contrast, solver='edger')
    res = result['results']
    assert res['kth_distance'].gt(0).all()
    want = _run_r(tmp_path, nhoods, result, r_design, contrast)
    np.testing.assert_array_equal(want['Nhood'], np.arange(1, len(res) + 1))
    report, bad = {}, {}
    for r_name, ours in COLUMNS.items():
        got = res[ours].to_numpy(dtype=float)
        w = want[r_name]
        assert np.array_equal(np.isnan(got), np.isnan(w)), r_name
        ok = ~np.isnan(w)
        diff = np.abs(got[ok] - w[ok])
        rel = float(np.max(diff / np.abs(w[ok])))
        report[r_name] = (rel, float(diff.max()))
        if np.any(diff > RTOL * np.abs(w[ok])):
            bad[r_name] = report[r_name]
    _record(name, report)
    assert not bad, bad


@needs_formulaic
def test_milo_edger_contrast_reference_level_raises(nhoods):
    with pytest.raises(ValueError, match='Failed to build contrast'):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            run_milo_da(nhoods, sample_column='sample', design='~ batch + condition',
                        model_contrasts='conditionB - batchb2 - conditionA', solver='edger')


@needs_formulaic
def test_milo_edger_result_columns_and_methods(nhoods):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        result = run_milo_da(nhoods, sample_column='sample', design='~ condition', solver='edger')
    assert result['results'].columns.tolist() == [
        'index_cell', 'kth_distance', 'log_fc', 'log_cpm', 'f_statistic', 'p_value', 'fdr',
        'spatial_fdr']
    from sctidy.core.history import methods_text
    body, references = methods_text(result['counts']).split('\nReferences\n')
    assert 'edgeR 5.0.0' in body and 'miloR 2.10.0' in body and 'PyDESeq2' not in body
    assert "solver='edger'" in body
    for doi in ('10.1038/s41587-021-01033-z', '10.1093/bioinformatics/btp616'):
        assert doi in references
