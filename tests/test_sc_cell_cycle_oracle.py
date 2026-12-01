"""Seurat 6.0.1 AddModuleScore / CellCycleScoring oracle (benchmarks/seurat_cell_cycle).

Python scores the exact Seurat log-normalized data layer; with the ported R RNG
the control genes, scores and phases must match Seurat, not just correlate.
"""
import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from sctidy.sc_cell_cycle import CC_GENES_2019, add_module_score, score_cell_cycle

FIX = Path(__file__).resolve().parents[1] / 'tests' / 'fixtures' / 'seurat_cell_cycle' / 'fixture'
pytestmark = pytest.mark.skipif(not (FIX / 'seurat_scores.tsv').exists(),
                                reason='Seurat cell-cycle fixture not generated (needs the reference R)')
TOL = dict(rtol=0, atol=1e-12)


@pytest.fixture(scope='module')
def adata():
    genes = (FIX / 'genes.txt').read_text().split()
    cells = pd.read_csv(FIX / 'cells.tsv', sep='\t')
    x = np.fromfile(FIX / 'data_x.f64', dtype='<f8')
    i = np.fromfile(FIX / 'data_i.i32', dtype='<i4')
    p = np.fromfile(FIX / 'data_p.i32', dtype='<i4')
    data = sparse.csc_matrix((x, i, p), shape=(len(genes), len(cells))).T.tocsr()  # cells x genes
    obs = pd.DataFrame({'sample': cells['sample'].to_numpy()}, index=cells['cell'].to_numpy())
    a = ad.AnnData(sparse.csr_matrix(data.shape), obs=obs, var=pd.DataFrame(index=genes))
    a.layers['data'] = data
    return a


@pytest.fixture(scope='module')
def expected():
    frame = pd.read_csv(FIX / 'seurat_scores.tsv', sep='\t', dtype=str)
    frame = frame.apply(lambda c: c.str.strip())
    return frame.set_index('cell')


def _cc_lists(adata):
    # The R workflow passes intersect(cc.genes, rownames); Seurat's default ctrl is
    # min(length(s.features), length(g2m.features)) over the lists as passed.
    present = set(adata.var_names)
    return {k: [g for g in CC_GENES_2019[k] if g in present] for k in ('s_genes', 'g2m_genes')}


def _num(frame, column):
    return frame[column].astype(float).to_numpy()


def test_cell_cycle_joined_matches_seurat(adata, expected):
    out = score_cell_cycle(adata, source='layer:data', **_cc_lists(adata))
    np.testing.assert_allclose(out.obs['S_Score'], _num(expected, 'joined_S'), **TOL)
    np.testing.assert_allclose(out.obs['G2M_Score'], _num(expected, 'joined_G2M'), **TOL)
    assert list(out.obs['Phase']) == list(expected['joined_Phase'])
    assert 'S_Score' not in adata.obs                     # non-mutating default


def test_cell_cycle_split_layers_match_seurat(adata, expected):
    out = score_cell_cycle(adata, source='layer:data', split_column='sample', **_cc_lists(adata))
    np.testing.assert_allclose(out.obs['S_Score'], _num(expected, 'split_S'), **TOL)
    np.testing.assert_allclose(out.obs['G2M_Score'], _num(expected, 'split_G2M'), **TOL)
    assert list(out.obs['Phase']) == list(expected['split_Phase'])
    # Split scoring genuinely differs from joined scoring (per-layer bins and draws).
    assert not np.allclose(out.obs['S_Score'], _num(expected, 'joined_S'))


@pytest.mark.parametrize('n_bins,n_ctrl,seed,prefix', [(24, 50, 1, 'mod1'), (10, 100, 7, 'mod2')])
def test_add_module_score_matches_seurat(adata, expected, n_bins, n_ctrl, seed, prefix):
    modules = json.loads((FIX / 'modules.json').read_text())
    with pytest.warns(UserWarning, match='absent from the source'):
        out = add_module_score(adata, source='layer:data', features=modules,
                               n_bins=n_bins, n_ctrl=n_ctrl, random_seed=seed)
    np.testing.assert_allclose(out.obs['ModA'], _num(expected, f'{prefix}_A'), **TOL)
    np.testing.assert_allclose(out.obs['ModB'], _num(expected, f'{prefix}_B'), **TOL)
    record = out.uns['sctidy']['module_score']['add_module_score']
    assert record['seed'] == seed and set(record['control_features']) == {'ModA', 'ModB'}


def test_tie_heavy_data_matches_seurat(adata, expected):
    # log1p(raw counts): many genes have identical value multisets in different
    # cell orders, so bins depend on Matrix::rowMeans' sequential double sums.
    ties = adata.copy()
    x = np.fromfile(FIX / 'ties_x.f64', dtype='<f8')
    i = np.fromfile(FIX / 'data_i.i32', dtype='<i4')
    p = np.fromfile(FIX / 'data_p.i32', dtype='<i4')
    ties.layers['ties'] = sparse.csc_matrix((x, i, p), shape=(ties.n_vars, ties.n_obs)).T.tocsr()
    means = np.asarray(ties.layers['ties'].mean(axis=0)).ravel()
    assert pd.Series(means).duplicated().sum() > 50              # the case really is tie-heavy
    out = score_cell_cycle(ties, source='layer:ties', **_cc_lists(ties))
    np.testing.assert_allclose(out.obs['S_Score'], _num(expected, 'ties_S'), **TOL)
    np.testing.assert_allclose(out.obs['G2M_Score'], _num(expected, 'ties_G2M'), **TOL)
    assert list(out.obs['Phase']) == list(expected['ties_Phase'])
    modules = json.loads((FIX / 'modules.json').read_text())
    with pytest.warns(UserWarning, match='absent from the source'):
        mod = add_module_score(ties, source='layer:ties', features=modules, n_ctrl=50, random_seed=1)
    np.testing.assert_allclose(mod.obs['ModA'], _num(expected, 'mod3_A'), **TOL)
    np.testing.assert_allclose(mod.obs['ModB'], _num(expected, 'mod3_B'), **TOL)
