"""R oracles for Seurat 6.0.1 ``FindAllMarkers(test.use = 't' / 'LR')`` and
``FindConservedMarkers`` (``meta.method = metap::minimump``).

One module-scoped run of unmodified Seurat 6.0.1 / lmtest / metap 1.14 code in
the reference R environment (``_paths.RSCRIPT``; R 4.6.2) on fixed-seed
synthetic data written by Python (the log-normalised matrix is passed as raw
little-endian doubles, so R sees bit-identical inputs). Every output column
is compared: gene, cluster labels, row order and the rounded detection rates
exactly; p values, adjusted p values, minimump and fold changes to
``rtol=1e-10`` (fold changes differ from R ``rowSums`` by summation-order
rounding, ~1e-15, as in the existing wilcox fixture oracle). Measured
errors are printed as ``ORACLE`` lines (run pytest with ``-s``). R is a test
oracle only. Skipped when the Rscript is unavailable.
"""
from tests import _paths
import functools
import os
import subprocess
import warnings

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from sctidy.annotation.markers import find_all_markers, find_conserved_markers

RSCRIPT = _paths.RSCRIPT
RTOL = 1e-10


def _env():
    env = {k: v for k, v in os.environ.items() if k in ('PATH', 'HOME', 'TMPDIR')}
    env.update(LC_ALL='C', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
    return env


@functools.lru_cache(maxsize=1)
def _seurat_major():
    if not os.path.exists(RSCRIPT):
        return None
    try:
        out = subprocess.run([RSCRIPT, '--vanilla', '-e',
                              'cat(as.character(packageVersion("Seurat")))'],
                             capture_output=True, text=True, timeout=300, env=_env())
        return int(out.stdout.strip().split('.')[0])
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


pytestmark = pytest.mark.skipif((_seurat_major() or 0) < 6,
                                reason='reference Rscript with Seurat >= 6 unavailable')


def _report(name, ours, ref):
    ours = np.asarray(ours, dtype=float)
    ref = np.asarray(ref, dtype=float)
    both = np.isfinite(ours) & np.isfinite(ref)
    abs_err = float(np.max(np.abs(ours - ref)[both])) if both.any() else 0.0
    nz = both & (ref != 0)
    rel = float(np.max(np.abs(ours - ref)[nz] / np.abs(ref[nz]))) if nz.any() else 0.0
    print(f'ORACLE {name}: n={ours.size} max_abs={abs_err:.3e} max_rel={rel:.3e}')
    return abs_err, rel


def _make_data():
    rng = np.random.default_rng(20261129)
    n_genes, sizes = 60, {'k1': 90, 'k2': 80, 'k3': 70, 'k4': 60}
    cl = np.concatenate([[k] * n for k, n in sizes.items()])
    rng.shuffle(cl)
    n = cl.size
    stim = rng.choice(np.array(['A', 'B', 'C']), size=n, p=[0.42, 0.34, 0.24])
    stim[cl == 'k4'] = rng.choice(np.array(['A', 'B']), size=(cl == 'k4').sum())   # k4 absent from C
    base = rng.gamma(1.2, 1.5, size=n_genes)
    eff = {k: rng.normal(0, 0.9, size=n_genes) for k in sizes}
    stim_eff = {s: rng.normal(0, 0.4, size=n_genes) for s in 'ABC'}
    log_mu = (np.log(base)[None, :] + np.stack([eff[k] for k in cl])
              + np.stack([stim_eff[s] for s in stim]) + rng.normal(0, 0.3, size=(n, 1)))
    counts = rng.negative_binomial(2, 2 / (2 + np.exp(log_mu))).astype(float)
    counts[:, 59] = 0                                  # all-zero gene
    counts[:, 58] = 0
    k1 = np.flatnonzero(cl == 'k1')
    counts[k1[:12], 58] = rng.integers(1, 5, size=12)  # quasi-separated (only some k1 cells)
    totals = counts.sum(axis=1, keepdims=True)
    data = np.log1p(counts / totals * 1e4)
    genes = [f'G{i + 1:03d}' for i in range(n_genes)]
    cells = [f'c{i + 1:04d}' for i in range(n)]
    obs = pd.DataFrame({'cl': pd.Categorical(cl, categories=list(sizes)), 'stim': stim,
                        'stim_f': pd.Categorical(stim, categories=['B', 'Z', 'A', 'C'])},
                       index=cells)
    a = ad.AnnData(X=sparse.csr_matrix(data), obs=obs, var=pd.DataFrame(index=genes))
    a.layers['counts'] = sparse.csr_matrix(counts)
    return a


ORACLE_R = r'''
suppressPackageStartupMessages({library(Seurat); library(Matrix)})
d <- commandArgs(TRUE)[1]
genes <- readLines(file.path(d, "genes.txt")); cells <- readLines(file.path(d, "cells.txt"))
rd <- function(name) {
  v <- readBin(file.path(d, name), what = "double", n = length(genes) * length(cells), size = 8,
               endian = "little")
  m <- matrix(v, nrow = length(genes), ncol = length(cells), dimnames = list(genes, cells))
  as(m, "CsparseMatrix")
}
counts <- rd("counts.bin"); data <- rd("data.bin")
meta <- read.csv(file.path(d, "meta.csv"), row.names = 1, stringsAsFactors = FALSE)
meta$stim_f <- factor(meta$stim, levels = c("B", "Z", "A", "C"))
obj <- suppressWarnings(CreateSeuratObject(counts = counts, meta.data = meta))
obj <- SetAssayData(obj, layer = "data", new.data = data)
Idents(obj) <- factor(meta$cl, levels = c("k1", "k2", "k3", "k4"))
num <- function(x) if (is.numeric(x)) sprintf("%.17g", x) else as.character(x)
wt <- function(df, name) {
  df <- cbind(data.frame(gene_row = rownames(df)), df)
  out <- as.data.frame(lapply(df, num), check.names = FALSE)
  write.table(out, file.path(d, name), sep = "\t", quote = FALSE, row.names = FALSE)
}
fa <- function(tag, ...) {
  w <- character(0)
  r <- withCallingHandlers(FindAllMarkers(obj, verbose = FALSE, ...),
                           warning = function(x) { w <<- c(w, conditionMessage(x)); invokeRestart("muffleWarning") })
  wt(r, paste0("fa_", tag, ".tsv")); writeLines(w, file.path(d, paste0("fa_", tag, "_warn.txt")))
}
fa("t", test.use = "t")
fa("t_pos", test.use = "t", only.pos = TRUE, max.cells.per.ident = 50, random.seed = 3)
fa("t_zero", test.use = "t", min.pct = 0, logfc.threshold = 0, return.thresh = 1.01)
fa("lr", test.use = "LR")
fa("lr_all", test.use = "LR", min.pct = 0, logfc.threshold = 0, return.thresh = 1.01,
   max.cells.per.ident = 60)
cm <- function(tag, ...) {
  w <- character(0)
  r <- withCallingHandlers(FindConservedMarkers(obj, verbose = FALSE, ...),
                           warning = function(x) { w <<- c(w, conditionMessage(x)); invokeRestart("muffleWarning") })
  wt(r, paste0("cm_", tag, ".tsv")); writeLines(w, file.path(d, paste0("cm_", tag, "_warn.txt")))
}
cm("wilcox", ident.1 = "k1", grouping.var = "stim")
cm("t_ref", ident.1 = c("k1", "k2"), ident.2 = "k3", grouping.var = "stim", test.use = "t")
cm("lr_ds", ident.1 = "k2", grouping.var = "stim", test.use = "LR", max.cells.per.ident = 20,
   random.seed = 5, logfc.threshold = 0.05)
cm("k4_factor", ident.1 = "k4", grouping.var = "stim_f", test.use = "t", only.pos = TRUE)
cm("k4_single", ident.1 = "k4", ident.2 = "k1", grouping.var = "stim", min.cells.group = 25)
cm("zero", ident.1 = "k3", grouping.var = "stim", test.use = "LR", min.pct = 0, logfc.threshold = 0)
'''

FA_CASES = {
    't': dict(test='t'),
    't_pos': dict(test='t', only_pos=True, max_cells_per_ident=50, random_seed=3),
    't_zero': dict(test='t', min_pct=0.0, logfc_threshold=0.0, return_thresh=1.01),
    'lr': dict(test='LR'),
    'lr_all': dict(test='LR', min_pct=0.0, logfc_threshold=0.0, return_thresh=1.01,
                   max_cells_per_ident=60),
}
CM_CASES = {
    'wilcox': dict(group='k1', grouping_column='stim'),
    't_ref': dict(group=['k1', 'k2'], reference='k3', grouping_column='stim', test='t'),
    'lr_ds': dict(group='k2', grouping_column='stim', test='LR', max_cells_per_ident=20,
                  random_seed=5, logfc_threshold=0.05),
    'k4_factor': dict(group='k4', grouping_column='stim_f', test='t', only_pos=True),
    'k4_single': dict(group='k4', reference='k1', grouping_column='stim', min_cells_group=25),
    'zero': dict(group='k3', grouping_column='stim', test='LR', min_pct=0.0, logfc_threshold=0.0),
}


@pytest.fixture(scope='module')
def oracle(tmp_path_factory):
    d = tmp_path_factory.mktemp('seurat_marker_tests')
    a = _make_data()
    (d / 'genes.txt').write_text('\n'.join(a.var_names) + '\n')
    (d / 'cells.txt').write_text('\n'.join(a.obs_names) + '\n')
    # genes x cells, column-major == cells x genes row-major
    np.ascontiguousarray(a.layers['counts'].toarray(), dtype='<f8').tofile(d / 'counts.bin')
    np.ascontiguousarray(a.X.toarray(), dtype='<f8').tofile(d / 'data.bin')
    a.obs[['cl', 'stim']].astype(str).to_csv(d / 'meta.csv')
    script = d / 'oracle.R'
    script.write_text(ORACLE_R)
    proc = subprocess.run([RSCRIPT, '--vanilla', str(script), str(d)], capture_output=True,
                          text=True, timeout=1800, env=_env())
    assert proc.returncode == 0, proc.stderr[-4000:]
    return a, d


def _read(path):
    return pd.read_csv(path, sep='\t', float_precision='round_trip', keep_default_na=False,
                       na_values=['NA', 'NaN'])


def _compare(ours, ref, stat_cols, exact_cols, label):
    assert len(ours) == len(ref), (label, len(ours), len(ref))
    for col in exact_cols:
        np.testing.assert_array_equal(ours[col[0]].to_numpy(dtype=float),
                                      ref[col[1]].to_numpy(dtype=float), err_msg=f'{label} {col}')
    for ours_col, ref_col in stat_cols:
        o = ours[ours_col].to_numpy(dtype=float)
        r = ref[ref_col].to_numpy(dtype=float)
        _report(f'{label} {ours_col}', o, r)
        np.testing.assert_array_equal(np.isnan(o), np.isnan(r), err_msg=f'{label} {ours_col} NaN')
        np.testing.assert_allclose(o, r, rtol=RTOL, atol=0, err_msg=f'{label} {ours_col}')


@pytest.mark.parametrize('tag', list(FA_CASES))
def test_find_all_markers_t_lr_matches_seurat(oracle, tag):
    a, d = oracle
    ref = _read(d / f'fa_{tag}.tsv')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        ours = find_all_markers(a, source='X', groupby='cl', **FA_CASES[tag])
    assert ours.attrs['test'].startswith(FA_CASES[tag]['test'])
    assert list(ours['gene_id']) == list(ref['gene'].astype(str))
    assert list(ours['cluster'].astype(str)) == list(ref['cluster'].astype(str))
    _compare(ours, ref, [('p_value', 'p_val'), ('adjusted_p_value', 'p_val_adj'),
                         ('avg_log2_fc', 'avg_log2FC')],
             [('pct_1', 'pct.1'), ('pct_2', 'pct.2')], f'fa_{tag}')
    # the R run must have produced the same number of rows per cluster as ours
    assert (ours['cluster'].astype(str).value_counts().sort_index()
            == ref['cluster'].astype(str).value_counts().sort_index()).all()


def test_find_all_markers_t_zero_keeps_r_nan_and_lr_unit_p(oracle):
    a, d = oracle
    ref = _read(d / 'fa_lr_all.tsv')
    zero = ref[ref['gene'] == 'G060']
    assert len(zero) == 4 and (zero['p_val'] == 1).all()          # rank-deficient GENE column
    ref_t = _read(d / 'fa_t_zero.tsv')
    assert 'G060' not in set(ref_t['gene'])                        # NaN p dropped by p_val < thresh


@pytest.mark.parametrize('tag', list(CM_CASES))
def test_find_conserved_markers_matches_seurat(oracle, tag):
    a, d = oracle
    ref = _read(d / f'cm_{tag}.tsv')
    r_warn = (d / f'cm_{tag}_warn.txt').read_text().splitlines()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        ours = find_conserved_markers(a, source='X', groupby='cl', **CM_CASES[tag])
    messages = [str(w.message) for w in caught]
    assert list(ours['gene_id']) == list(ref['gene_row'].astype(str))
    levels = [c[:-len('_p_val')] for c in ref.columns
              if c.endswith('_p_val') and c not in ('max_pval', 'minimump_p_val')]
    assert ours.attrs['tested_levels'] == levels
    expected = ['gene_id'] + [f'{lv}_{c}' for lv in levels
                              for c in ('p_value', 'avg_log2_fc', 'pct_1', 'pct_2', 'adjusted_p_value')]
    if len(levels) > 1:
        expected += ['max_p_value', 'minimump_p_value']
    assert list(ours.columns) == expected
    stats, exact = [], []
    for lv in levels:
        stats += [(f'{lv}_p_value', f'{lv}_p_val'), (f'{lv}_adjusted_p_value', f'{lv}_p_val_adj'),
                  (f'{lv}_avg_log2_fc', f'{lv}_avg_log2FC')]
        exact += [(f'{lv}_pct_1', f'{lv}_pct.1'), (f'{lv}_pct_2', f'{lv}_pct.2')]
    if len(levels) > 1:
        stats += [('max_p_value', 'max_pval'), ('minimump_p_value', 'minimump_p_val')]
    _compare(ours, ref, stats, exact, f'cm_{tag}')
    for text in r_warn:
        if text.startswith('Identity:') or 'Skipping' in text or text == 'Only a single group was tested':
            assert text in messages, (text, messages)
