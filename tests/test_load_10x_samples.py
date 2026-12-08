"""load_10x_samples vs the unchanged r_scripts/load_10x_samples.R (Seurat Read10X/CreateSeuratObject).

Synthetic 10x directories cover: gzipped 3-column features with two feature types, duplicated and
``NA`` symbols (``make.unique`` / Read10X replacement), an underscore in a gene name, an
uncompressed 2-column ``genes.tsv``, and a gene whose ``min_cells`` decision depends on the
SeuratObject order (cells filtered by ``min_features`` first).
"""
import gzip
import json
import os
import subprocess
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import io, sparse

import _paths
from sctidy.object_io import _r_make_unique, load_10x_samples
from sctidy.sc_tidy_object import sctidy_object

R_DIR = Path(_paths.R_SCRIPTS_DIR)
HAVE_R = (os.path.exists(_paths.RSCRIPT) and (R_DIR / 'load_10x_samples.R').is_file()
          and (R_DIR / 'split_seurat_by_ident.R').is_file())

R_ORACLE = r'''
a <- commandArgs(TRUE)
suppressPackageStartupMessages({library(jsonlite); library(Seurat); library(Matrix)})
e <- new.env()
sys.source(file.path(a[1], "split_seurat_by_ident.R"), envir = e)
sys.source(file.path(a[1], "load_10x_samples.R"), envir = e)
paths <- c(S1 = a[2], S2 = a[3])
lst <- suppressMessages(suppressWarnings(e$load_10x_samples(paths, species = "hsa",
    min_cells = as.numeric(a[5]), min_features = as.numeric(a[6]))))
num <- function(v) ifelse(is.na(v), "NA", sprintf("%.17g", v))
out <- lapply(lst, function(o) {
  m <- as(LayerData(o, layer = "counts"), "TsparseMatrix")
  md <- o[[]]
  list(cells = colnames(o), genes = rownames(o), i = m@i, j = m@j, x = m@x,
       sample = as.character(md$sample), orig = as.character(md$orig.ident),
       nCount = num(md$nCount_RNA), nFeature = num(md$nFeature_RNA),
       pct_mt = num(md$pct_mt), pct_hb = num(md$pct_hb), pct_rb = num(md$pct_rb))
})
writeLines(toJSON(out, auto_unbox = FALSE, digits = NA), a[4])
'''


def _write_10x(directory, counts, features, barcodes, gz):
    directory.mkdir(parents=True)
    opener = (lambda p: gzip.open(p, 'wb')) if gz else (lambda p: open(p, 'wb'))
    suffix = '.gz' if gz else ''
    with opener(directory / f'matrix.mtx{suffix}') as handle:
        io.mmwrite(handle, sparse.coo_matrix(counts), field='integer')
    name = 'features.tsv' if features.shape[1] == 3 else 'genes.tsv'
    with opener(directory / f'{name}{suffix}') as handle:
        handle.write(features.to_csv(sep='\t', header=False, index=False).encode())
    with opener(directory / f'barcodes.tsv{suffix}') as handle:
        handle.write(('\n'.join(barcodes) + '\n').encode())


def _fixture(root):
    rng = np.random.default_rng(11)
    symbols = ['MT-CO1', 'MT-ND1', 'HBB', 'HBA1', 'HBP1', 'RPS3', 'RPL5', 'ACTB', 'GAPDH', 'DUP',
               'DUP', 'DUP.1', 'NA', 'A_B', 'CD3E', 'LYZ', 'EDGE', 'RARE'] + [f'G{i}' for i in range(22)]
    n_genes, n_cells = len(symbols), 30
    lam = rng.gamma(1.0, 1.5, n_genes)
    counts = rng.poisson(lam[:, None] * rng.uniform(.3, 2., n_cells)[None, :]).astype(np.int64)
    counts[:, :3] = 0
    counts[[7, 8], :3] = 1                      # cells 0-2 detect <= 3 genes -> removed (min_features=4)
    edge = symbols.index('EDGE')
    counts[edge] = 0
    counts[edge, [0, 5]] = 4                    # detected in 2 cells, one of them removed
    counts[symbols.index('RARE')] = 0
    counts[symbols.index('RARE'), [4, 6]] = 2   # detected in 2 retained cells -> kept
    ids = [f'ENSG{i:05d}' for i in range(n_genes)]
    s1 = pd.DataFrame({'id': ids + ['ADT1', 'ADT2'], 'symbol': symbols + ['CD3', 'CD4'],
                       'type': ['Gene Expression'] * n_genes + ['Antibody Capture'] * 2})
    adt = rng.poisson(20, (2, n_cells))
    bc1 = [f'AAAC{i:04d}-1' for i in range(n_cells)]
    _write_10x(root / 'S1', np.vstack([counts, adt]), s1, bc1, gz=True)
    s2_counts = counts[:, ::-1].copy()
    s2 = pd.DataFrame({'id': ids, 'symbol': symbols})
    bc2 = [f'TTTG{i:04d}-1' for i in range(n_cells)]
    _write_10x(root / 'S2', s2_counts, s2, bc2, gz=False)
    return root / 'S1', root / 'S2'


def test_r_make_unique():
    assert _r_make_unique(['a', 'a', 'a.1', 'b', 'a']) == ['a', 'a.2', 'a.1', 'b', 'a.3']


@pytest.mark.skipif(not HAVE_R, reason='reference R or r_scripts missing')
@pytest.mark.parametrize('min_cells,min_features', [(2, 4), (0, 0)])
def test_matches_r_load_10x_samples(tmp_path, min_cells, min_features):
    s1, s2 = _fixture(tmp_path / 'data')
    script = tmp_path / 'oracle.R'
    script.write_text(R_ORACLE)
    out = tmp_path / 'out.json'
    proc = subprocess.run([_paths.RSCRIPT, '--vanilla', str(script), str(R_DIR), str(s1), str(s2),
                           str(out), str(min_cells), str(min_features)], capture_output=True, text=True,
                          env=_paths.r_env())
    assert proc.returncode == 0, proc.stderr[-3000:]
    want = json.loads(out.read_text())
    got = load_10x_samples({'S1': s1, 'S2': s2}, species='human', min_cells=min_cells,
                           min_features=min_features)
    assert list(got) == ['S1', 'S2'] == list(want)
    assert all(isinstance(obj, sctidy_object) for obj in got.values())   # default return_type='object'
    got = {sample: obj.adata for sample, obj in got.items()}
    for sample, a in got.items():
        w = want[sample]
        assert a.obs_names.tolist() == w['cells']
        assert a.var_names.tolist() == w['genes']
        ref = sparse.coo_matrix((w['x'], (w['i'], w['j'])), shape=(len(w['genes']), len(w['cells'])))
        np.testing.assert_array_equal(a.X.toarray(), ref.toarray().T)
        np.testing.assert_array_equal(a.layers['counts'].toarray(), ref.toarray().T)
        assert (a.obs['sample_id'] == sample).all() and set(w['sample']) == set(w['orig']) == {sample}
        np.testing.assert_array_equal(a.obs['nCount_RNA'], np.array(w['nCount'], dtype=float))
        np.testing.assert_array_equal(a.obs['nFeature_RNA'], np.array(w['nFeature'], dtype=float))
        for col in ('pct_mt', 'pct_hb', 'pct_rb'):
            exp = np.array([np.nan if v == 'NA' else float(v) for v in w[col]])
            np.testing.assert_allclose(a.obs[col], exp, rtol=1e-14, atol=0, equal_nan=True)
    if min_features:
        assert 'EDGE' not in got['S1'].var_names and 'RARE' in got['S1'].var_names
        assert got['S1'].n_obs == 27
    assert {'DUP', 'DUP.2', 'DUP.1', 'ENSG00012', 'A-B'} <= set(got['S1'].var_names)


def test_inputs_and_errors(tmp_path):
    s1, s2 = _fixture(tmp_path / 'data')
    by_name = load_10x_samples([s1, s2], species='human', add_qc_metrics=False, sample_column='donor',
                               min_features=0, return_type='anndata')
    assert list(by_name) == ['S1', 'S2']
    assert all(isinstance(a, ad.AnnData) for a in by_name.values())
    objects = load_10x_samples([s1, s2], species='human', add_qc_metrics=False, sample_column='donor',
                               min_features=0)
    for sample, obj in objects.items():
        assert isinstance(obj, sctidy_object)
        a = by_name[sample]
        assert obj.adata.obs.equals(a.obs) and obj.adata.var_names.equals(a.var_names)
        assert (obj.adata.layers['counts'] != a.layers['counts']).nnz == 0
    with pytest.raises(ValueError, match='return_type'):
        load_10x_samples([s1], species='human', return_type='AnnData')
    assert list(by_name['S1'].obs.columns) == ['donor', 'nCount_RNA', 'nFeature_RNA']
    assert by_name['S1'].uns['sctidy']['defaults']['source'] == 'layer:counts'
    with pytest.raises(ValueError, match='unique'):
        load_10x_samples({'S1': s1, ' ': s2}, species='human')
    with pytest.raises(ValueError, match='not found'):
        load_10x_samples({'S1': tmp_path / 'nope'}, species='human')
    with pytest.raises(ValueError, match='min_cells'):
        load_10x_samples([s1], species='human', min_cells=-1)
    with pytest.raises(ValueError, match='Gene Expression'):
        load_10x_samples([s1], species='human', gene_expression_name='Gene Expression ')
    with pytest.raises(ValueError, match='no cells left'):
        load_10x_samples([s1], species='human', min_features=10_000)
    with pytest.raises(TypeError):
        load_10x_samples(str(s1), species='human')


def test_matrix_raw_keeps_every_droplet_and_gene(tmp_path):
    s1, _ = _fixture(tmp_path / 'data')
    import shutil
    raw_dir = tmp_path / 'S1' / 'outs' / 'raw_feature_bc_matrix'
    shutil.copytree(s1, raw_dir)
    filtered_dir = tmp_path / 'S1' / 'outs' / 'filtered_feature_bc_matrix'
    shutil.copytree(s1, filtered_dir)
    full = load_10x_samples({'S1': s1}, species='human', min_cells=0, min_features=0,
                            add_qc_metrics=False)['S1']
    raw = load_10x_samples({'S1': raw_dir}, matrix='raw', species='human', add_qc_metrics=False)['S1']
    assert raw.adata.shape == full.adata.shape
    assert (raw.adata.layers['counts'] != full.adata.layers['counts']).nnz == 0
    record = raw.adata.uns['sctidy']['import']
    assert (record['matrix'], record['min_cells'], record['min_features']) == ('raw', 0, 0)
    cells = load_10x_samples({'S1': filtered_dir}, species='human', min_cells=2, min_features=4,
                             add_qc_metrics=False)['S1']
    record = cells.adata.uns['sctidy']['import']
    assert (record['matrix'], record['min_cells'], record['min_features']) == ('filtered', 2, 4)
    with pytest.raises(ValueError, match='no cells left'):       # filtered defaults 3 / 200
        load_10x_samples({'S1': filtered_dir}, species='human')
    with pytest.raises(ValueError, match="matrix='raw' keeps every droplet"):
        load_10x_samples({'S1': raw_dir}, matrix='raw', species='human', min_features=200)
    with pytest.raises(ValueError, match="pass matrix='raw'"):
        load_10x_samples({'S1': raw_dir}, species='human')
    with pytest.raises(ValueError, match='hold filtered'):
        load_10x_samples({'S1': filtered_dir}, matrix='raw', species='human')
    legacy = load_10x_samples({'S1': raw_dir}, species='human', min_cells=0, min_features=0,
                              add_qc_metrics=False)['S1']                # previous raw read
    assert legacy.adata.uns['sctidy']['import']['matrix'] == 'raw'
    assert (legacy.adata.layers['counts'] != raw.adata.layers['counts']).nnz == 0
    with pytest.raises(ValueError, match='matrix must be'):
        load_10x_samples({'S1': s1}, matrix='all', species='human')
