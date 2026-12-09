"""scale_data(flavor='seurat') vs Seurat 6.0.1 ScaleData (benchmarks/seurat_scale_data).

Seurat semantics: optional linear vars.to.regress (OLS residuals with intercept,
treatment-coded factors, aliased columns dropped), row centring, sd with n-1,
NaN -> 0 for constant features, and clipping of the UPPER tail only.
"""
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from sctidy.scanpy_workflow import scale_data

ROOT = Path(__file__).resolve().parents[1] / 'tests' / 'fixtures'
CC = ROOT / 'seurat_cell_cycle' / 'fixture'
FIX = ROOT / 'seurat_scale_data' / 'fixture'
CASES = {'plain': ([], 10.0), 'regress': (['pct_mt', 'S.Score', 'G2M.Score'], 10.0),
         'factor': (['S.Score', 'sample'], 10.0), 'aliased': (['pct_mt', 'const'], 10.0),
         'noclip': (['pct_mt'], None)}


@pytest.fixture(scope='module')
def oracle():
    if not (FIX / 'scale_plain.f64').exists() or not (CC / 'data_x.f64').exists():
        pytest.skip('Seurat ScaleData fixture not generated (needs the reference R)')
    genes = (CC / 'genes.txt').read_text().split()
    cells = pd.read_csv(CC / 'cells.tsv', sep='\t')
    x = np.fromfile(CC / 'data_x.f64', dtype='<f8')
    i = np.fromfile(CC / 'data_i.i32', dtype='<i4')
    p = np.fromfile(CC / 'data_p.i32', dtype='<i4')
    data = sparse.csc_matrix((x, i, p), shape=(len(genes), len(cells))).T.tocsr()
    cov = pd.read_csv(FIX / 'covariates.tsv', sep='\t', dtype={'pct_mt': str})
    scores = pd.read_csv(CC / 'seurat_scores.tsv', sep='\t', dtype=str).apply(lambda c: c.str.strip())
    features = (FIX / 'features.txt').read_text().split()
    obs = pd.DataFrame({'pct_mt': cov['pct_mt'].astype(float).to_numpy(),
                        'S.Score': scores['joined_S'].astype(float).to_numpy(),
                        'G2M.Score': scores['joined_G2M'].astype(float).to_numpy(),
                        'sample': cov['sample'].to_numpy(), 'const': 1.5},
                       index=cells['cell'].to_numpy())
    var = pd.DataFrame({'use': np.isin(genes, features)}, index=genes)
    a = ad.AnnData(sparse.csr_matrix(data.shape), obs=obs, var=var)
    a.layers['data'] = data
    return a, features


@pytest.mark.parametrize('case', list(CASES))
def test_scale_data_matches_seurat(oracle, case):
    a, features = oracle
    regress, max_value = CASES[case]
    out = scale_data(a, source='layer:data', flavor='seurat', vars_to_regress=regress or None,
                     max_value=max_value, mask_var='use', allow_dense=True)
    expected = np.fromfile(FIX / f'scale_{case}.f64', dtype='<f8').reshape(a.n_obs, len(features))
    # mask_var writes a CSR layer over the selected features (batch 14).
    got = pd.DataFrame(out.layers['scaled'].toarray(), columns=a.var_names)[features].to_numpy()
    np.testing.assert_allclose(got, expected, rtol=0, atol=1e-10)
    assert 'scaled' not in a.layers


def _toy():
    x = np.zeros((300, 3))
    x[:, 0] = np.r_[0.0, np.full(299, 5.0)]     # z of the single 0 is about -17
    x[:, 1] = np.r_[9.0, np.zeros(299)]          # z of the single 9 is about +17
    x[:, 2] = 2.0                                # constant feature
    obs = pd.DataFrame({'v': np.arange(300) % 7, 'grp': ['a', 'b', 'c'] * 100,
                        'bad': [np.nan] + [1.0] * 299}, index=[f'c{i}' for i in range(300)])
    return ad.AnnData(x, obs=obs, var=pd.DataFrame(index=['a', 'b', 'k']))


def test_seurat_flavor_clips_upper_tail_only_and_zeroes_constant():
    out = scale_data(_toy(), source='X', flavor='seurat', max_value=10.0).layers['scaled']
    assert out[0, 0] == pytest.approx(-17.26277, abs=1e-5)     # Seurat keeps -17.26
    assert out[:, 1].max() == 10.0 and (out[:, 2] == 0).all()
    scanpy = scale_data(_toy(), source='X', flavor='scanpy', max_value=10.0).layers['scaled']
    assert scanpy[:, 0].min() == -10.0                           # scanpy clips both tails


def test_vars_to_regress_contract():
    a = _toy()
    with pytest.raises(ValueError, match="flavor='seurat'"):
        scale_data(a, source='X', flavor='scanpy', vars_to_regress=['v'])
    with pytest.raises(ValueError, match='obs column'):
        scale_data(a, source='X', flavor='seurat', vars_to_regress=['missing'])
    with pytest.raises(ValueError, match='missing'):
        scale_data(a, source='X', flavor='seurat', vars_to_regress=['bad'])
    with pytest.raises(ValueError, match='flavor'):
        scale_data(a, source='X', flavor='other')
    out = scale_data(a, source='X', flavor='seurat', vars_to_regress=['v', 'grp'])
    record = out.uns['sctidy']['scanpy_workflow']['scale_data']
    assert record['flavor'] == 'seurat' and list(record['vars_to_regress']) == ['v', 'grp']
    assert record['regression_rank'] == 4           # intercept + v + 2 grp dummies
    resid = out.layers['scaled'][:, 0]
    design = np.column_stack([np.ones(300), a.obs['v'], a.obs['grp'] == 'b', a.obs['grp'] == 'c'])
    assert np.abs(design.T @ resid).max() < 1e-8    # residuals orthogonal to the covariates
