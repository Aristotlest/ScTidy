"""subtract_cells_from_samples vs the unchanged r_scripts/subtract_cells_from_sample_list.R.

Three synthetic samples; subset objects named ``<sample>_<barcode>`` remove some cells, all cells of
one sample (dropped with a warning) and include names that match no sample.
"""
import json
import os
import subprocess
import warnings
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from tests import _paths
from sctidy.qc.sample_split import subtract_cells_from_samples

R_SCRIPT = Path(_paths.R_SCRIPTS_DIR) / 'subtract_cells_from_sample_list.R'
HAVE_R = os.path.exists(_paths.RSCRIPT) and R_SCRIPT.is_file()

R_ORACLE = r'''
a <- commandArgs(TRUE)
suppressPackageStartupMessages({library(jsonlite); library(Seurat); library(Matrix)})
e <- new.env(); sys.source(a[1], envir = e)
t <- read.delim(a[2], stringsAsFactors = FALSE)
obs <- read.delim(a[3], stringsAsFactors = FALSE)
genes <- readLines(a[4])
subset_cells <- readLines(a[5])
samples <- lapply(split(seq_len(nrow(obs)), factor(obs$sample, levels = unique(obs$sample))), function(idx) {
  rows <- t[t$cell %in% idx, ]
  m <- sparseMatrix(i = rows$gene, j = match(rows$cell, idx), x = rows$x,
                    dims = c(length(genes), length(idx)), dimnames = list(genes, obs$barcode[idx]))
  o <- suppressWarnings(CreateSeuratObject(m, meta.data = data.frame(score = obs$score[idx],
       row.names = obs$barcode[idx])))
  o$orig.ident <- obs$sample[idx][1]
  o
})
sub <- CreateSeuratObject(Matrix(0, 2, length(subset_cells), sparse = TRUE,
                                 dimnames = list(c("x", "y"), subset_cells)))
res <- suppressWarnings(suppressMessages(e$subtract_cells_from_sample_list(unname(samples), sub,
       rebuild_from_counts = as.logical(a[7]), verbose = FALSE)))
num <- function(v) sprintf("%.17g", v)
out <- list(names = names(res), objects = lapply(res, function(o) {
  m <- as(LayerData(o, layer = "counts"), "TsparseMatrix")
  list(cells = colnames(o), genes = rownames(o), i = m@i, j = m@j, x = m@x,
       nCount = num(o$nCount_RNA), nFeature = num(o$nFeature_RNA), score = num(o$score))
}), summary = attr(res, "subtraction_summary"), unmatched = attr(res, "unmatched_subset_cells"))
writeLines(toJSON(out, auto_unbox = FALSE, digits = NA, dataframe = "columns"), a[6])
'''


def _fixture():
    rng = np.random.default_rng(5)
    genes = [f'G{i}' for i in range(15)]
    sizes = {'S1': 8, 'S2': 6, 'S3': 4}
    obs = pd.DataFrame({'sample': [s for s, n in sizes.items() for _ in range(n)],
                        'barcode': [f'AC{i:03d}-1' for n in sizes.values() for i in range(n)]})
    obs['score'] = rng.normal(size=len(obs))
    counts = rng.poisson(2., (len(obs), len(genes)))
    samples = {}
    for s in sizes:
        idx = np.flatnonzero(obs['sample'] == s)
        a = ad.AnnData(sparse.csr_matrix(counts[idx].astype(float)),
                       obs=pd.DataFrame({'sample_id': s, 'score': obs['score'].to_numpy()[idx],
                                         'nCount_RNA': -1.0, 'nFeature_RNA': -1},
                                        index=obs['barcode'].to_numpy()[idx]),
                       var=pd.DataFrame(index=genes))
        a.layers['counts'] = a.X.copy()
        a.X = a.X * 0.5                                   # X is not counts; layer:counts is
        samples[s] = a
    subset_cells = (['S1_AC001-1', 'S1_AC004-1', 'S2_AC000-1'] + [f'S3_AC{i:03d}-1' for i in range(4)]
                    + ['S9_AC000-1', 'AC002-1'])
    return obs, counts, genes, samples, subset_cells


def _run_r(tmp_path, rebuild):
    obs, counts, genes, _, subset_cells = _fixture()
    m = sparse.coo_matrix(counts)
    pd.DataFrame({'cell': m.row + 1, 'gene': m.col + 1, 'x': m.data}).to_csv(tmp_path / 'm.tsv', sep='\t', index=False)
    obs.to_csv(tmp_path / 'obs.tsv', sep='\t', index=False, float_format='%.17g')
    (tmp_path / 'genes.txt').write_text('\n'.join(genes) + '\n')
    (tmp_path / 'subset.txt').write_text('\n'.join(subset_cells) + '\n')
    (tmp_path / 'oracle.R').write_text(R_ORACLE)
    proc = subprocess.run([_paths.RSCRIPT, '--vanilla', str(tmp_path / 'oracle.R'), str(R_SCRIPT),
                           str(tmp_path / 'm.tsv'), str(tmp_path / 'obs.tsv'), str(tmp_path / 'genes.txt'),
                           str(tmp_path / 'subset.txt'), str(tmp_path / 'out.json'),
                           'TRUE' if rebuild else 'FALSE'],
                          capture_output=True, text=True, env=_paths.r_env())
    assert proc.returncode == 0, proc.stderr[-3000:]
    return json.loads((tmp_path / 'out.json').read_text())


@pytest.mark.skipif(not HAVE_R, reason='reference R or r_scripts missing')
@pytest.mark.parametrize('rebuild', [True, False])
def test_matches_r_subtract_cells_from_sample_list(tmp_path, rebuild):
    want = _run_r(tmp_path, rebuild)
    _, _, _, samples, subset_cells = _fixture()
    subset = ad.AnnData(np.zeros((len(subset_cells), 2)), obs=pd.DataFrame(index=subset_cells))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        got = subtract_cells_from_samples(samples, subset, rebuild_from_counts=rebuild)
    messages = [str(w.message) for w in caught]
    assert any('S3 has no remaining cells' in m for m in messages)
    assert any(m.startswith('2 of 9 subset cell names matched no sample cell') for m in messages)
    assert list(got['samples']) == want['names'] == ['S1', 'S2']
    summary = got['summary']
    assert summary.columns.tolist() == ['sample_id', 'n_cells', 'n_removed', 'n_remaining']
    for col in summary.columns:
        assert [str(v) for v in summary[col]] == [str(v) for v in want['summary'][col]], col
    assert got['unmatched_cells'] == want['unmatched']
    for name in want['names']:
        w = want['objects'][name]
        a = got['samples'][name]
        assert a.obs_names.tolist() == w['cells'] and a.var_names.tolist() == w['genes']
        ref = sparse.coo_matrix((w['x'], (w['i'], w['j'])), shape=(len(w['genes']), len(w['cells'])))
        np.testing.assert_array_equal(a.layers['counts'].toarray(), ref.toarray().T)
        np.testing.assert_array_equal(a.obs['score'], np.array(w['score'], dtype=float))
        if rebuild:
            np.testing.assert_array_equal(a.X.toarray(), ref.toarray().T)
            np.testing.assert_array_equal(a.obs['nCount_RNA'], np.array(w['nCount'], dtype=float))
            np.testing.assert_array_equal(a.obs['nFeature_RNA'], np.array(w['nFeature'], dtype=float))
        else:                                   # plain subset keeps the original obs and X
            assert (a.obs['nCount_RNA'] == -1).all()
            np.testing.assert_array_equal(a.X.toarray(), ref.toarray().T * 0.5)


def test_errors_and_inputs():
    _, _, _, samples, subset_cells = _fixture()
    subset = ad.AnnData(np.zeros((len(subset_cells), 2)), obs=pd.DataFrame(index=subset_cells))
    with pytest.raises(ValueError, match='S3 has no remaining cells'):
        subtract_cells_from_samples(samples, subset, drop_empty=False)
    dup = dict(samples, S4=samples['S1'])
    with pytest.raises(ValueError, match='duplicated sample IDs'):
        subtract_cells_from_samples(dup, subset)
    mixed = samples['S1'].copy()
    mixed.obs['sample_id'] = ['S1', 'S2'] * 4
    with pytest.raises(ValueError, match='exactly one'):
        subtract_cells_from_samples([mixed], subset)
    with pytest.raises(TypeError):
        subtract_cells_from_samples(samples, subset, rebuild_from_counts='yes')
    with pytest.warns(UserWarning, match='matched no sample cell'):
        out = subtract_cells_from_samples(list(samples.values())[:2], [subset, subset[:1]])
    assert list(out['samples']) == ['S1', 'S2'] and out['summary']['n_removed'].tolist() == [2, 1]
    before = samples['S1'].obs.copy()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        subtract_cells_from_samples(samples, subset)       # inputs are not modified
    pd.testing.assert_frame_equal(samples['S1'].obs, before)
