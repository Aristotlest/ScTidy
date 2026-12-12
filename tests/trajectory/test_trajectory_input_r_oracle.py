"""R oracle: prepare_trajectory_input(rng='r') vs r_scripts
build_trajectory_input_from_seurat (downsample_seurat_cells + core gene
filtering) on synthetic Seurat objects built in the reference R environment (R 4.6.2, Seurat 6.0.1), tmp only. Covers global,
fraction (numeric labels), per-sample balanced, single-sample fallback and an
unused factor level; compares selected cells (object order) and kept genes.
"""
from tests import _paths
import os
from pathlib import Path
import subprocess

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from sctidy.trajectory.inputs import downsample_cells, prepare_trajectory_input

RSCRIPT = _paths.RSCRIPT
R_SOURCE = _paths.r_script('build_trajectory_input_from_seurat.R')
pytestmark = pytest.mark.skipif(not (os.path.exists(RSCRIPT) and R_SOURCE.exists()),
                                reason='reference R or r_scripts missing')


def _data(seed=20261121, n_cells=150, n_genes=60):
    rng = np.random.default_rng(seed)
    counts = rng.poisson(rng.gamma(.6, 1., n_genes)[None, :] * 2, (n_cells, n_genes)).astype(float)
    cells = [f'c{i:03d}' for i in rng.permutation(n_cells)]
    obs = pd.DataFrame({
        'ct': rng.choice(['Tcell', 'Mono', 'Bcell', 'NK'], n_cells, p=[.45, .3, .2, .05]),
        'cluster': rng.choice([10, 2, 1, 7], n_cells, p=[.4, .3, .2, .1]),
        'orig.ident': rng.choice(['S2', 'S1', 'S3'], n_cells, p=[.5, .3, .2]),
        'one': 'S1'}, index=cells)
    return counts, [f'g{i:02d}' for i in range(n_genes)], cells, obs


CASES = {
    'global': dict(groupby='ct', target_cells=37, random_seed=123),
    'fraction_numeric': dict(groupby='cluster', fraction=.3, random_seed=7),
    'balanced': dict(groupby='ct', target_cells=9, balance_samples=True, sample_column='orig.ident',
                     random_seed=11),
    'single_sample_fallback': dict(groupby='ct', target_cells=40, balance_samples=True, sample_column='one',
                                   random_seed=5),
    'unused_level': dict(groupby='ct_factor', target_cells=30, random_seed=99),
}


@pytest.mark.parametrize('name', list(CASES))
def test_prepare_trajectory_input_matches_r(tmp_path, name):
    kw = CASES[name]
    counts, genes, cells, obs = _data()
    obs['ct_factor'] = pd.Categorical(obs['ct'], categories=['Mono', 'Zeta', 'Bcell', 'NK', 'Tcell'])
    m = sp.coo_matrix(counts.T)
    pd.DataFrame({'i': m.row + 1, 'j': m.col + 1, 'x': m.data}).to_csv(tmp_path / 'm.tsv', sep='\t', index=False)
    obs.drop(columns='ct_factor').rename_axis('cell').reset_index().to_csv(tmp_path / 'obs.tsv', sep='\t', index=False)
    r_args = [f'cell_type_column = "{kw["groupby"]}"', f'random_seed = {kw["random_seed"]}',
              'min_cells_expressed = 5', 'min_mean_expression = 0.3', 'verbose = FALSE']
    if 'fraction' in kw:
        r_args.append(f'downsample_fraction = {kw["fraction"]}')
    else:
        r_args.append(f'target_cell_count = {kw["target_cells"]}')
    if kw.get('balance_samples'):
        r_args += ['balance_by_sample = TRUE', f'sample_column = "{kw["sample_column"]}"']
    (tmp_path / 'oracle.R').write_text(f'''suppressPackageStartupMessages({{library(Seurat); library(Matrix)}})
source("{R_SOURCE}")
t <- read.delim("m.tsv"); obs <- read.delim("obs.tsv", stringsAsFactors = FALSE, check.names = FALSE)
genes <- sprintf("g%02d", 0:{len(genes) - 1})
mat <- sparseMatrix(i = t$i, j = t$j, x = t$x, dims = c(length(genes), nrow(obs)), dimnames = list(genes, obs$cell))
s <- suppressWarnings(CreateSeuratObject(mat, meta.data = data.frame(obs[-1], row.names = obs$cell, check.names = FALSE)))
s$ct_factor <- factor(s$ct, levels = c("Mono", "Zeta", "Bcell", "NK", "Tcell"))
warned <- FALSE
r <- withCallingHandlers(build_trajectory_input_from_seurat(s, {", ".join(r_args)}),
  warning = function(w) {{ if (grepl("fewer than 2 samples", conditionMessage(w))) warned <<- TRUE
                           invokeRestart("muffleWarning") }})
writeLines(colnames(r$counts), "cells.txt"); writeLines(rownames(r$counts), "genes.txt")
writeLines(as.character(warned), "warned.txt")
stopifnot(identical(r$phenodata$celltype, as.character(r$phenodata[["{kw["groupby"]}"]])))
''')
    proc = subprocess.run([RSCRIPT, '--vanilla', 'oracle.R'], cwd=tmp_path, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr[-3000:]
    want_cells = (tmp_path / 'cells.txt').read_text().split()
    want_genes = (tmp_path / 'genes.txt').read_text().split()
    warned = (tmp_path / 'warned.txt').read_text().strip() == 'TRUE'
    assert warned == (name == 'single_sample_fallback')

    a = ad.AnnData(sp.csr_matrix(counts), obs=obs, var=pd.DataFrame(index=genes))
    args = dict(source='X', min_cells_expressed=5, min_mean_counts=.3, rng='r', **kw)
    if warned:
        with pytest.warns(UserWarning, match='fewer than 2 samples'):
            got = prepare_trajectory_input(a, **args)
    else:
        got = prepare_trajectory_input(a, **args)
    assert got.obs_names.tolist() == want_cells
    assert got.var_names.tolist() == want_genes
    expected_n = {'global': 37, 'balanced': 27, 'single_sample_fallback': 40, 'unused_level': 30}
    if name in expected_n:
        assert got.n_obs == expected_n[name]
    record = got.uns['sctidy']['sampling']
    assert record['rng'] == 'r' and record['balance_samples'] == (name == 'balanced')


def test_numpy_default_unchanged_and_rng_validated():
    counts, genes, cells, obs = _data()
    a = ad.AnnData(sp.csr_matrix(counts), obs=obs, var=pd.DataFrame(index=genes))
    default = downsample_cells(a, groupby='ct', target_cells=37, random_seed=123)
    explicit = downsample_cells(a, groupby='ct', target_cells=37, random_seed=123, rng='numpy')
    assert default.obs_names.tolist() == explicit.obs_names.tolist()
    assert 'rng' not in default.uns['sctidy']['sampling']
    with pytest.raises(ValueError, match="rng must be"):
        downsample_cells(a, groupby='ct', target_cells=37, rng='R')
    with pytest.raises(ValueError, match='2\\*\\*31'):
        downsample_cells(a, groupby='ct', target_cells=9, balance_samples=True, sample_column='orig.ident',
                         random_seed=2**31 - 2, rng='r')
    mixed = a.copy()
    mixed.obs['mixed'] = pd.Series(['x', 1] * 75, index=mixed.obs_names, dtype=object)
    with pytest.raises(ValueError, match='all strings or all numbers'):
        downsample_cells(mixed, groupby='mixed', target_cells=20, rng='r')
