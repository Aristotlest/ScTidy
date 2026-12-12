'''Oracle tests: seurat_v3 HVG vs Seurat 6.0.1 FindVariableFeatures("vst").

Fixtures: benchmarks/seurat_vst (exporter.R) built on the seurat_cell_cycle counts
plus one constant feature CONST00. Statistics agree to ~1e-14; exact rank order is
not asserted because R breaks near-ties (identical count patterns) differently.
'''
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import io, sparse

from sctidy.pp import scanpy_workflow as w
from sctidy.clustering import subcluster as sub

ROOT = Path(__file__).resolve().parents[1] / 'tests' / 'fixtures'
SRC = ROOT / 'seurat_cell_cycle' / 'fixture'
ORA = ROOT / 'seurat_vst' / 'fixture'
N_TOP = 200


def _adata():
    counts = sparse.csr_matrix(io.mmread(SRC / 'counts.mtx'))
    genes = (SRC / 'genes.txt').read_text().split()
    cells = pd.read_csv(SRC / 'cells.tsv', sep='\t')
    x = sparse.vstack([counts, sparse.csr_matrix(np.full((1, counts.shape[1]), 3.0))]).T.tocsr()
    a = ad.AnnData(x.astype(np.int64), obs=pd.DataFrame({'sample': cells['sample'].values}, index=cells['cell'].values),
                   var=pd.DataFrame(index=genes + ['CONST00']))
    a.layers['counts'] = a.X.copy()
    return a


def _oracle(case):
    return pd.read_csv(ORA / f'vst_{case}.tsv', sep='\t', index_col=0, float_precision='round_trip')


def _check(var, o, prefix=''):
    flag = var[prefix + 'highly_variable'].to_numpy()
    assert set(var.index[flag]) == set(o.index[o['variable'].to_numpy()])
    nc = (o['variance'].to_numpy() > 0)
    for col, ref in (('means', 'mean'), ('variances', 'variance'), ('variances_norm', 'variance.standardized')):
        got = var[prefix + col].to_numpy()[nc]
        np.testing.assert_allclose(got, o[ref].to_numpy()[nc], rtol=1e-9, atol=0)
    assert (var[prefix + 'variances_norm'].to_numpy()[~nc] == 0).all()


def test_select_highly_variable_seurat_matches_vst():
    a = w.select_highly_variable(_adata(), source='layer:counts', route='seurat', n_top_genes=N_TOP)
    _check(a.var, _oracle('all'))


def test_rerun_seurat_uses_subset_counts_and_matches_vst():
    a = _adata()
    b = sub.rerun_subclustering(a, groupby='sample', groups=['A'], counts_source='layer:counts',
                                resolutions=(0.3,), n_top_genes=N_TOP, n_comps=10, n_neighbors=10,
                                output_prefix='loc', hvg_route='seurat')
    assert b.n_obs == int((a.obs['sample'] == 'A').sum())
    _check(b.var, _oracle('A_only'), prefix='loc_')
    assert b.uns['loc_hvg']['route'] == 'seurat' and b.uns['loc_hvg']['scanpy_flavor'] == 'seurat_v3'


def test_rerun_default_flavor_unchanged_and_invalid_rejected():
    a = _adata()
    kw = dict(groupby='sample', groups=['A'], counts_source='layer:counts', resolutions=(0.3,),
              n_top_genes=N_TOP, n_comps=10, n_neighbors=10)
    b = sub.rerun_subclustering(a, output_prefix='dflt', **kw)
    assert b.uns['dflt_hvg']['route'] == 'scanpy'
    assert 'dflt_dispersions_norm' in b.var and 'dflt_variances_norm' not in b.var
    with pytest.raises(ValueError, match='hvg_route'):
        sub.rerun_subclustering(a, output_prefix='bad', hvg_route='vst', **kw)
    with pytest.raises(ValueError, match='hvg_route'):
        sub.rerun_subclustering(a, output_prefix='bad', hvg_route='seurat_v3', **kw)
