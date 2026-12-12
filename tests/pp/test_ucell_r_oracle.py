"""R oracles: ucell_scoring.add_ucell_score vs UCell 2.18.0 (via r_scripts
add_ucell_score.R on a Seurat object) and gene_score_correlation vs r_scripts
calculate_seurat_gene_score_correlation.R. Synthetic sparse counts with many
zero ties; R runs in the R reference environment (R 4.6.2) in tmp only. max_rank=300 (= n_genes) makes zero
tie blocks rank <= max_rank; the sample-level case contains an exact tie of
sample means, which must survive into the Spearman sample correlation.
"""
from tests import _oracle
from tests import _paths
import os
from pathlib import Path
import warnings

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from sctidy.stats.gene_score_correlation import calculate_gene_score_correlation
from sctidy.pp.ucell_scoring import add_ucell_score

RSCRIPT = _paths.RSCRIPT
RDIR = _paths.R_SCRIPTS_DIR
pytestmark = pytest.mark.skipif(not (os.path.exists(RSCRIPT) and RDIR.exists()),
                                reason='reference R or r_scripts missing')


def _data(n_genes=300, n_cells=80, seed=20261121):
    rng = np.random.default_rng(seed)
    mu = rng.gamma(0.4, 2.0, n_genes)
    counts = rng.poisson(mu[None, :] * rng.gamma(2, .5, n_cells)[:, None]).astype(float)
    counts[:, :12] += rng.poisson(3, (n_cells, 12)) * (np.arange(n_cells) % 2 == 0)[:, None]
    genes = [f'G{i:03d}' for i in range(n_genes)]
    cells = [f'cell{i:03d}' for i in range(n_cells)]
    obs = pd.DataFrame({'celltype': np.where(np.arange(n_cells) % 2 == 0, 'A', 'B'),
                        'orig.ident': [f'S{i % 5}' for i in range(n_cells)]}, index=cells)
    obs.loc[cells[3], 'orig.ident'] = None
    return counts, genes, cells, obs


def _inputs(counts, genes, cells, obs):
    return {'m': sp.csc_matrix(counts.T),                         # genes x cells (dgCMatrix)
            'genes': np.array(genes, dtype=object),
            'obs': obs.rename_axis('cell').reset_index()}


R_HEAD = '''suppressPackageStartupMessages({library(Seurat); library(Matrix); library(jsonlite)})
genes <- sctidy_in("genes"); obs <- sctidy_in("obs")
m <- sctidy_in("m"); dimnames(m) <- list(genes, obs$cell)
s <- suppressWarnings(CreateSeuratObject(m, meta.data = data.frame(obs[-1], row.names = obs$cell)))
'''


def _r(tmp_path, body, inputs):
    # UCell 2.18.0 in the reference environment (ranking/scoring code identical to 2.15.0); no
    # version pin here; the installed version is recorded in the oracle report.
    out = _oracle.run_r(R_HEAD + body, inputs=inputs, workdir=tmp_path).outputs['out']
    return _oracle.unbox(out, auto_unbox=False)


SIGS = {'up': ['G000', 'G001', 'G002', 'G003', 'G004', 'G005'],
        'mixed': ['G006+', 'G007', 'G150-', 'G151-', 'G200'],
        'sparse': ['G290', 'G291', 'G292', 'G293', 'NOPE1', 'NOPE2']}
CASES = [(50, 'impute', 1.0), (120, 'skip', 0.5), (300, 'impute', 1.0)]


@pytest.mark.parametrize('max_rank, missing, w_neg', CASES)
def test_add_ucell_score_matches_r(tmp_path, max_rank, missing, w_neg):
    counts, genes, cells, obs = _data()
    rsig = 'list(' + ', '.join(f'{k} = c({",".join(repr(g).replace(chr(39), chr(34)) for g in v)})'
                              for k, v in SIGS.items()) + ')'
    out = _r(tmp_path, f'''source("{RDIR / 'add_ucell_score.R'}")
s <- suppressWarnings(add_ucell_score(s, {rsig}, max_rank = {max_rank}, missing_genes = "{missing}",
                                      negative_weight = {w_neg}, layer = "counts"))
cols <- paste0(names({rsig}), "_UCell")
sctidy_out("out", as.list(s@meta.data[cols]))''', _inputs(counts, genes, cells, obs))
    a = ad.AnnData(sp.csr_matrix(counts), obs=obs.copy(), var=pd.DataFrame(index=genes))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', UserWarning)   # missing-gene notices
        got = add_ucell_score(a, signatures=SIGS, max_rank=max_rank, missing_genes=missing, w_neg=w_neg)
    for name in SIGS:
        want = np.array(out[f'{name}_UCell'], dtype=float)
        _oracle.compare(name, got.obs[f'{name}_UCell'].to_numpy(float), want, rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize('method', ['spearman', 'pearson'])
def test_gene_score_correlation_matches_r(tmp_path, method):
    counts, genes, cells, obs = _data()
    g1, g2 = ['G000', 'G001', 'G002', 'G003', 'MISSING'], ['G004', 'G005', 'G006', 'G100', 'G101']
    q = lambda v: 'c(' + ','.join(f'"{x}"' for x in v) + ')'
    out = _r(tmp_path, f'''source("{RDIR / 'calculate_seurat_gene_score_correlation.R'}")
r <- suppressWarnings(calculate_seurat_gene_score_correlation(s, {q(g1)}, {q(g2)},
  score_names = c("sA", "sB"), group_column = "celltype", sample_column = "orig.ident",
  correlation_method = "{method}", max_rank = 100))
f <- function(d) as.list(d)
sctidy_out("out", list(cells = f(r$cell_scores[c("barcode", "sA", "sB")]), cor = f(r$correlation),
  ss = f(r$sample_scores), scor = f(r$sample_correlation)))''', _inputs(counts, genes, cells, obs))
    a = ad.AnnData(sp.csr_matrix(counts), obs=obs.copy(), var=pd.DataFrame(index=genes))
    with pytest.warns(UserWarning):
        got = calculate_gene_score_correlation(a, g1, g2, score_names=('sA', 'sB'), groupby='celltype',
                                               sample_column='orig.ident', correlation_method=method,
                                               max_rank=100)
    num = lambda v: np.array([np.nan if x in (None, 'NA') else float(x) for x in v])
    cs = got['cell_scores']
    assert cs['cell_id'].tolist() == out['cells']['barcode']                # R keeps 'barcode'
    for col in ('sA', 'sB'):
        _oracle.compare(f'cell_scores.{col}', cs[col].to_numpy(float), num(out['cells'][col]),
                        rtol=1e-12, atol=1e-14)
    for key, rkey, count in (('correlation', 'cor', 'n_cells'), ('sample_correlation', 'scor', 'n_samples')):
        table, want = got[key], out[rkey]
        assert table['celltype'].astype(str).tolist() == want['celltype']
        assert table[count].tolist() == want[count]
        for col in ('correlation', 'r_squared', 'p_value'):
            _oracle.compare(f'{key}.{col}', table[col].to_numpy(float), num(want[col]), rtol=1e-9, atol=1e-12)
    ss, want = got['sample_scores'], out['ss']
    assert ss['celltype'].astype(str).tolist() == want['celltype']
    assert ss['orig.ident'].astype(str).tolist() == want['orig.ident']
    assert ss['n_cells'].tolist() == want['n_cells']
    for col in ('sA', 'sB'):
        _oracle.compare(f'sample_scores.{col}', ss[col].to_numpy(float), num(want[col]), rtol=1e-14, atol=0)
