"""sc_markers.find_all_markers vs Seurat 6.0.1 FindAllMarkers (presto 1.1.0, R 4.6.2).

Fixture: benchmarks/seurat_find_all_markers (exporter.R). Rows, order, clusters
and genes must be identical; numeric columns agree to 1e-12 relative. The
``%.17g`` data are parsed with ``float_precision='round_trip'``: presto 1.1.0
ranks sparse input in double precision, so a 1-ulp parsing error changes ties.
"""
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from sctidy.annotation.markers import _r_round3, find_all_markers

FIX = Path(__file__).resolve().parents[1] / 'tests' / 'fixtures' / 'seurat_find_all_markers' / 'fixture'
CASES = {
    'default': {},
    'rscript': dict(logfc_threshold=0.1, min_pct=0.1, only_pos=True, random_seed=42,
                    max_cells_per_ident=60),
    'diffpct': dict(min_diff_pct=0.05, logfc_threshold=0.25, return_thresh=0.05),
    'downsamp': dict(max_cells_per_ident=25, random_seed=7, only_pos=False, min_pct=0.05),
}


@pytest.fixture(scope='module')
def data():
    if not (FIX / 'markers_default.tsv').exists():
        pytest.skip('Seurat FindAllMarkers fixture not generated (needs the reference R)')
    genes = (FIX / 'genes.txt').read_text().split()
    cells = pd.read_csv(FIX / 'cells.tsv', sep='\t')
    levels = (FIX / 'levels.txt').read_text().split()
    t = pd.read_csv(FIX / 'data.tsv', sep='\t', float_precision='round_trip')
    m = sparse.csr_matrix((t['x'], (t['j'] - 1, t['i'] - 1)), shape=(len(cells), len(genes)))
    obs = pd.DataFrame({'cl': pd.Categorical(cells['cluster'], categories=levels)},
                       index=cells['cell'].astype(str).to_numpy())
    a = ad.AnnData(sparse.csr_matrix(m.shape), obs=obs, var=pd.DataFrame(index=genes))
    a.layers['data'] = m
    return a


@pytest.mark.parametrize('case', list(CASES))
def test_find_all_markers_matches_seurat(data, case):
    with pytest.warns(UserWarning, match="'tiny'"):
        got = find_all_markers(data, source='layer:data', groupby='cl', **CASES[case])
    # Seurat fixture columns are mapped to the scTidy output names.
    exp = pd.read_csv(FIX / f'markers_{case}.tsv', sep='\t').rename(
        columns={'pct.1': 'pct_1', 'pct.2': 'pct_2', 'gene': 'gene_id',
                 'p_val': 'p_value', 'p_val_adj': 'adjusted_p_value', 'avg_log2FC': 'avg_log2_fc'})
    assert list(got.columns) == list(exp.columns)
    assert got['gene_id'].tolist() == exp['gene_id'].tolist()
    assert got['cluster'].astype(str).tolist() == exp['cluster'].tolist()
    for column in ['p_value', 'avg_log2_fc', 'pct_1', 'pct_2', 'adjusted_p_value']:
        np.testing.assert_allclose(got[column].to_numpy(), exp[column].to_numpy(),
                                   rtol=1e-12, atol=0, err_msg=column)
    assert 'tiny' not in set(got['cluster'].astype(str))
    assert 'data' in data.layers and data.layers['data'].nnz == len(pd.read_csv(FIX / 'data.tsv', sep='\t'))


def test_r_round_differs_from_python_round():
    assert _r_round3([21 / 80])[0] == 0.262 and round(21 / 80, 3) == 0.263
    assert _r_round3([23 / 80])[0] == 0.288
    np.testing.assert_array_equal(_r_round3([0.0, 1.0, 0.5]), [0.0, 1.0, 0.5])


def _toy():
    rng = np.random.default_rng(0)
    x = rng.poisson(0.5, size=(60, 20)).astype(float)
    x[:20, 0] += 6
    obs = pd.DataFrame({'g': ['b'] * 20 + ['a'] * 40}, index=[f'c{i}' for i in range(60)])
    a = ad.AnnData(sparse.csr_matrix(np.log1p(x)), obs=obs,
                   var=pd.DataFrame(index=[f'G{i}' for i in range(20)]))
    return a


def test_contract_and_errors():
    a = _toy()
    out = find_all_markers(a, source='X', groupby='g', only_pos=True)
    assert out['cluster'].cat.categories.tolist() == ['a', 'b']        # sorted labels
    top = out[out['cluster'] == 'b'].iloc[0]
    assert top['gene_id'] == 'G0' and top['avg_log2_fc'] > 0
    assert (out['adjusted_p_value'] >= out['p_value']).all() and (out['p_value'] < 0.01).all()
    with pytest.raises(ValueError, match='groupby'):
        find_all_markers(a, source='X', groupby='missing')
    with pytest.raises(ValueError, match='features'):
        find_all_markers(a, source='X', groupby='g', features=['nope'])
    with pytest.raises(TypeError, match='only_pos'):
        find_all_markers(a, source='X', groupby='g', only_pos=1)
    with pytest.raises(ValueError, match='base'):
        find_all_markers(a, source='X', groupby='g', base=1)
