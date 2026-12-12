"""Contracts (no R) for find_all_markers(test=...), find_conserved_markers and
build_niche_assay; numerical agreement with R is in the *_r_oracle modules."""
import warnings

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from sctidy.annotation.markers import _minimump, find_all_markers, find_conserved_markers
from sctidy.core.tidy_object import sctidy_object
from sctidy.spatial.niche import build_niche_assay


def _markers_data(seed=3):
    rng = np.random.default_rng(seed)
    n, g = 120, 20
    cl = np.repeat(['a', 'b', 'c'], 40)
    cond = np.tile(['x', 'y'], 60)
    mu = rng.gamma(1.0, 1.0, size=(3, g))
    counts = rng.poisson(mu[np.repeat([0, 1, 2], 40)] * 3)
    x = np.log1p(counts).astype(float)
    a = ad.AnnData(sparse.csr_matrix(x), obs=pd.DataFrame(
        {'cl': pd.Categorical(cl), 'cond': cond}, index=[f'c{i}' for i in range(n)]),
        var=pd.DataFrame({'sym': [f'S{j}' for j in range(g)]}, index=[f'g{j}' for j in range(g)]))
    return a


@pytest.mark.parametrize('test', ['t', 'LR'])
def test_find_all_markers_test_selector(test):
    a = _markers_data()
    before = a.copy()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        out = find_all_markers(a, source='X', groupby='cl', test=test)
        facade = sctidy_object(a).find_all_markers(source='X', groupby='cl', test=test)
    assert list(out.columns) == ['p_value', 'avg_log2_fc', 'pct_1', 'pct_2', 'adjusted_p_value', 'cluster',
                                 'gene_id']
    assert out.attrs['test'].startswith(test)
    pd.testing.assert_frame_equal(out, facade)
    assert ((out['p_value'] >= 0) & (out['p_value'] < 0.01)).all()
    np.testing.assert_array_equal(a.X.toarray(), before.X.toarray())


def test_find_all_markers_test_validation():
    a = _markers_data()
    with pytest.raises(ValueError, match='test must be one of'):
        find_all_markers(a, source='X', groupby='cl', test='bimod')
    with pytest.raises(ValueError, match="only apply to route='seurat'"):
        find_all_markers(a, source='X', groupby='cl', route='scanpy', test='t')


def test_t_constant_data_skips_identity_like_find_all_markers():
    a = _markers_data()
    x = a.X.toarray()
    x[:, 0] = 2.0                              # constant nonzero feature
    a.X = sparse.csr_matrix(x)
    with pytest.warns(UserWarning, match='essentially constant'):
        out = find_all_markers(a, source='X', groupby='cl', test='t', features=['g0'],
                               min_pct=0.0, logfc_threshold=0.0)
    assert out.empty
    with pytest.raises(ValueError, match='essentially constant'):
        find_conserved_markers(a, source='X', groupby='cl', group='a', grouping_column='cond',
                               test='t', features=['g0'], min_pct=0.0, logfc_threshold=0.0)
    # LR: a constant feature is aliased in the GLM -> p = 1 (as R)
    out = find_all_markers(a, source='X', groupby='cl', test='LR', features=['g0'], min_pct=0.0,
                           logfc_threshold=0.0, return_thresh=1.01)
    assert (out['p_value'] == 1).all() and len(out) == 3


def test_find_conserved_markers_contract():
    a = _markers_data()
    before = a.copy()
    out = find_conserved_markers(a, source='X', groupby='cl', group='a', grouping_column='cond',
                                 gene_symbol_column='sym')
    assert out.columns[0] == 'gene_id' and out.columns[-1] == 'gene_symbol'
    assert out.attrs['tested_levels'] == ['x', 'y']
    assert {'x_p_value', 'y_pct_1', 'max_p_value', 'minimump_p_value'} <= set(out.columns)
    p = out[['x_p_value', 'y_p_value']].to_numpy()
    np.testing.assert_allclose(out['max_p_value'], p.max(axis=1))
    from scipy.special import betainc
    np.testing.assert_allclose(out['minimump_p_value'], betainc(1, 2, p.min(axis=1)), rtol=1e-12)
    assert out['minimump_p_value'].is_monotonic_increasing
    pd.testing.assert_frame_equal(a.obs, before.obs)
    with pytest.warns(UserWarning, match='Only a single group was tested'):
        single = find_conserved_markers(a[a.obs['cond'] == 'x'].copy(), source='X', groupby='cl',
                                        group='a', grouping_column='cond')
    assert 'max_p_value' not in single
    with pytest.warns(UserWarning, match='not present in group'):
        find_conserved_markers(a[~((a.obs['cl'] == 'a') & (a.obs['cond'] == 'y'))].copy(),
                               source='X', groupby='cl', group='a', grouping_column='cond')


def test_find_conserved_markers_validation():
    a = _markers_data()
    kw = dict(source='X', groupby='cl', grouping_column='cond')
    with pytest.raises(ValueError, match='grouping_column'):
        find_conserved_markers(a, source='X', groupby='cl', group='a', grouping_column='nope')
    with pytest.raises(ValueError, match='must differ'):
        find_conserved_markers(a, source='X', groupby='cl', group='a', grouping_column='cl')
    with pytest.raises(ValueError, match='reference must not share'):
        find_conserved_markers(a, group='a', reference=['a', 'b'], **kw)
    with pytest.raises(ValueError, match='distinct strings'):
        find_conserved_markers(a, group=[], **kw)
    with pytest.raises(ValueError, match='test must be one of'):
        find_conserved_markers(a, group='a', test='MAST', **kw)
    b = a.copy()
    b.obs['cond'] = b.obs['cond'].astype(object)
    b.obs.loc['c0', 'cond'] = None
    with pytest.raises(ValueError, match='missing'):
        find_conserved_markers(b, group='a', **kw)
    with pytest.raises(ValueError, match='no level'):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            find_conserved_markers(a, group='zzz', **kw)


def test_minimump_matches_metap_formula():
    assert _minimump(np.array([0.2, 0.5, 0.9]))[0] == pytest.approx(1 - 0.8 ** 3, rel=1e-15)
    value, invalid = _minimump(np.array([0.3]))
    assert np.isnan(value) and invalid
    assert _minimump(np.array([0.3, 2.0]))[1] is True            # one valid p only
    assert _minimump(np.array([0.3, 2.0, 0.6]))[0] == pytest.approx(1 - 0.7 ** 2, rel=1e-15)


def _tissue(seed=0, n=120):
    rng = np.random.default_rng(seed)
    coords = rng.uniform(0, 50, size=(n, 2))
    lab = rng.choice(list('ABC'), size=n)
    lib = np.repeat(['s1', 's2'], n // 2)
    a = ad.AnnData(sparse.csr_matrix((n, 2)), obs=pd.DataFrame(
        {'ct': lab, 'lib': lib}, index=[f'c{i}' for i in range(n)]))
    a.obsm['spatial'] = coords
    return a


def test_build_niche_assay_contract(tmp_path):
    a = _tissue()
    before = a.copy()
    out = build_niche_assay(a, coordinate_key='spatial', groupby='ct', n_neighbors=8, n_niches=3)
    assert out is not a and 'niches' not in a.obs and 'niches' not in a.uns
    pd.testing.assert_frame_equal(a.obs, before.obs)
    assert list(out.obs['niches'].cat.categories) == ['1', '2', '3']
    counts = out.obsm['niches_counts']
    assert counts.dtype == np.int64 and (counts.sum(axis=1) == 8).all()
    assert out.uns['niches']['groups'] == ['A', 'B', 'C']
    out.write_h5ad(tmp_path / 'niche.h5ad')
    back = ad.read_h5ad(tmp_path / 'niche.h5ad')
    np.testing.assert_array_equal(back.obsm['niches_scaled'], out.obsm['niches_scaled'])
    with pytest.raises(ValueError, match='overwrite'):
        build_niche_assay(out, coordinate_key='spatial', groupby='ct', n_neighbors=8, n_niches=3)
    again = build_niche_assay(out, coordinate_key='spatial', groupby='ct', n_neighbors=8,
                              n_niches=3, overwrite=True)
    pd.testing.assert_series_equal(again.obs['niches'], out.obs['niches'])
    wrapped = sctidy_object(a.copy())
    res = build_niche_assay(wrapped, coordinate_key='spatial', groupby='ct', n_neighbors=8,
                            n_niches=3)
    assert isinstance(res, sctidy_object) and 'niches' not in wrapped.adata.obs
    target = a.copy()
    assert build_niche_assay(target, coordinate_key='spatial', groupby='ct', n_neighbors=8,
                             n_niches=3, inplace=True) is target
    pd.testing.assert_series_equal(target.obs['niches'], out.obs['niches'])


def test_build_niche_assay_libraries_have_no_cross_library_neighbours():
    a = _tissue()
    a.obsm['spatial'][60:] = a.obsm['spatial'][:60]          # overlapping coordinate frames
    out = build_niche_assay(a, coordinate_key='spatial', groupby='ct', library_column='lib',
                            n_neighbors=6, n_niches=3)
    for lib in ('s1', 's2'):
        sub = a[a.obs['lib'] == lib].copy()
        one = build_niche_assay(sub, coordinate_key='spatial', groupby='ct', n_neighbors=6,
                                n_niches=3)
        np.testing.assert_array_equal(out[out.obs['lib'] == lib].obsm['niches_counts'],
                                      one.obsm['niches_counts'])
    assert out.uns['niches']['n_neighbors_used'] == {'s1': 6, 's2': 6}


def test_build_niche_assay_validation():
    a = _tissue()
    kw = dict(coordinate_key='spatial', groupby='ct')
    with pytest.raises(ValueError, match='coordinate_key'):
        build_niche_assay(a, coordinate_key='xy', groupby='ct')
    with pytest.raises(ValueError, match='groupby'):
        build_niche_assay(a, coordinate_key='spatial', groupby='nope')
    with pytest.raises(ValueError, match='n_niches'):
        build_niche_assay(a, n_niches=1, **kw)
    with pytest.raises(ValueError, match='random_seed'):
        build_niche_assay(a, random_seed=1.5, **kw)
    with pytest.raises(ValueError, match='inplace'):
        build_niche_assay(a, inplace=1, **kw)
    with pytest.raises(ValueError, match='distinct data points'):
        build_niche_assay(a[:5].copy(), n_neighbors=2, n_niches=5, **kw)
