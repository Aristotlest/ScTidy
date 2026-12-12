"""Synthetic contract tests for run_seurat_integration (no R)."""
import warnings
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from sctidy.integration.seurat_integration import run_seurat_integration
from sctidy.core.tidy_object import sctidy_object

SMALL = dict(dims=8, k_anchor=5, k_score=12, k_weight=30)


def _adata(seed=3, sizes=(60, 50, 45), p=70):
    rng = np.random.default_rng(seed)
    labels = np.concatenate([[f'b{i}'] * n for i, n in enumerate(sizes)])
    labels = labels[rng.permutation(len(labels))]
    types = rng.integers(0, 3, len(labels))
    programs = rng.gamma(2., 1., (3, p)) + .5
    shift = {b: rng.gamma(5., .2, p) for b in set(labels)}
    counts = rng.poisson(programs[types] * np.vstack([shift[b] for b in labels]) * 2)
    logn = np.log1p(counts / counts.sum(1, keepdims=True) * 1e4)
    a = ad.AnnData(logn.copy(), obs=pd.DataFrame({'batch': pd.Categorical(labels)},
                                                 index=[f'c{i}' for i in range(len(labels))]),
                   var=pd.DataFrame(index=[f'g{i}' for i in range(p)]))
    a.layers['lognorm'] = logn
    ok = np.ones(p, dtype=bool)
    for b in set(labels):
        sub = logn[labels == b]
        ok &= sub.max(0) > sub.min(0)
    a.var['highly_variable'] = ok
    z = (logn - logn.mean(0)) / logn.std(0, ddof=1)
    u, s, _ = np.linalg.svd(z - z.mean(0), full_matrices=False)
    a.obsm['X_pca'] = u[:, :12] * s[:12]
    return a


def _run(a, **kw):
    return run_seurat_integration(a, source='layer:lognorm', batch_column='batch', **{**SMALL, **kw})


@pytest.mark.parametrize('method', ['cca', 'rpca'])
def test_copy_default_key_record_and_input_untouched(method):
    a = _adata()
    before = a.copy()
    out = _run(a, method=method)
    assert out is not a and isinstance(out, ad.AnnData)
    key = f'X_integrated_{method}'
    assert key in out.obsm and key not in a.obsm
    assert out.obsm[key].shape == a.obsm['X_pca'].shape and np.isfinite(out.obsm[key]).all()
    assert not np.allclose(out.obsm[key], a.obsm['X_pca'])
    np.testing.assert_array_equal(a.layers['lognorm'], before.layers['lognorm'])
    np.testing.assert_array_equal(a.obsm['X_pca'], before.obsm['X_pca'])
    assert list(a.obsm) == list(before.obsm) and 'sctidy' not in a.uns
    record = out.uns['sctidy']['integration']['run_seurat_integration'][key]
    assert record['method'] == f'seurat_6.0.1_log_normalize_{method}_integration_exact_v1'
    assert record['seurat_version'] == '6.0.1' and record['batch_order'] == list(pd.unique(a.obs.batch.astype(str)))
    assert record['n_anchors'] > 0 and len(record['anchor_pairs']) == 3
    assert record['dims_to_integrate'] == list(range(1, 13)) and record['k_filter'] is None
    assert len(record['sample_tree']) == 2


def test_deterministic_and_both_methods_coexist():
    a = _adata()
    first = _run(a, method='cca')
    again = _run(a, method='cca')
    np.testing.assert_array_equal(first.obsm['X_integrated_cca'], again.obsm['X_integrated_cca'])
    both = _run(first, method='rpca')
    records = both.uns['sctidy']['integration']['run_seurat_integration']
    assert set(records) == {'X_integrated_cca', 'X_integrated_rpca'}


def test_inplace_overwrite_and_wrapper():
    a = _adata()
    result = _run(a, method='rpca', inplace=True)
    assert result is a and 'X_integrated_rpca' in a.obsm
    with pytest.raises(ValueError, match='overwrite=True'):
        _run(a, method='rpca')
    previous = a.obsm['X_integrated_rpca'].copy()
    _run(a, method='rpca', inplace=True, overwrite=True, k_weight=25)
    assert not np.array_equal(previous, a.obsm['X_integrated_rpca'])
    obj = sctidy_object(_adata())
    wrapped = obj.run_seurat_integration(source='layer:lognorm', batch_column='batch', key_added='X_cca2', **SMALL)
    assert isinstance(wrapped, sctidy_object) and wrapped is not obj
    assert 'X_cca2' in wrapped.adata.obsm and 'X_cca2' not in obj.adata.obsm
    direct = _run(_adata(), key_added='X_cca2')
    np.testing.assert_array_equal(direct.obsm['X_cca2'], wrapped.adata.obsm['X_cca2'])


def test_h5ad_round_trip(tmp_path):
    out = _run(_adata(), method='cca', k_filter=40, reference=['b1', 'b2'])
    path = tmp_path / 'integrated.h5ad'
    out.write_h5ad(path)
    back = ad.read_h5ad(path)
    np.testing.assert_array_equal(back.obsm['X_integrated_cca'], out.obsm['X_integrated_cca'])
    record = back.uns['sctidy']['integration']['run_seurat_integration']['X_integrated_cca']
    # Seurat sorts reference indices (unique(sort(reference))): stored in batch order.
    order = list(record['batch_order'])
    assert record['k_filter'] == 40 and list(record['reference']) == sorted(['b1', 'b2'], key=order.index)
    assert np.asarray(record['sample_tree']).tolist() == out.uns['sctidy']['integration'][
        'run_seurat_integration']['X_integrated_cca']['sample_tree']


def test_reference_user_tree_and_dims_to_integrate():
    a = _adata()
    single = _run(a, method='rpca', reference=['b2'])
    assert single.uns['sctidy']['integration']['run_seurat_integration']['X_integrated_rpca']['sample_tree'] == []
    # Single reference: its cells keep the original embedding (MapQueryData).
    ref = (a.obs.batch == 'b2').to_numpy()
    np.testing.assert_array_equal(single.obsm['X_integrated_rpca'][ref], a.obsm['X_pca'][ref])
    tree = _run(a, method='cca', sample_tree=[[-2, -3], [1, -1]], preserve_order=True)
    rec = tree.uns['sctidy']['integration']['run_seurat_integration']['X_integrated_cca']
    assert rec['sample_tree'] == [[-2, -3], [1, -1]]
    sub = _run(a, dims_to_integrate=[1, 2, 3])
    assert sub.obsm['X_integrated_cca'].shape == (a.n_obs, 3)
    with pytest.warns(UserWarning, match='dims.to.integrate'):
        wide = _run(a, dims_to_integrate=[1, 99])
    assert wide.obsm['X_integrated_cca'].shape == (a.n_obs, 12)


def test_features_none_uses_highly_variable_and_explicit_features():
    a = _adata()
    hvg = list(a.var_names[a.var.highly_variable.to_numpy()])
    implicit = _run(a)
    explicit = _run(a, features=hvg)
    np.testing.assert_array_equal(implicit.obsm['X_integrated_cca'], explicit.obsm['X_integrated_cca'])
    del a.var['highly_variable']
    with pytest.raises(ValueError, match='highly_variable'):
        _run(a)


@pytest.mark.parametrize('kwargs, error, match', [
    (dict(normalization_method='SCT'), ValueError, 'SCT'),
    (dict(method='jpca'), ValueError, 'method'),
    (dict(nn_method='annoy'), NotImplementedError, 'exact'),
    (dict(weight_reduction='pca'), NotImplementedError, 'weight_reduction'),
    (dict(method='rpca', k_filter=50), ValueError, 'k.filter'),
    (dict(dims=45), ValueError, 'Max dimension'),
    (dict(k_weight=46), ValueError, 'k.weight'),
    (dict(k_score=45), ValueError, 'smallest batch'),
    (dict(reference=['nope']), ValueError, 'reference'),
    (dict(sample_tree=[[-1, -2], [2, -3]]), ValueError, 'sample_tree'),
    (dict(sample_tree=[[-1, -2]]), ValueError, 'sample_tree'),
    (dict(features=['g0', 'missing']), ValueError, 'features'),
    (dict(dims_to_integrate=[0, 1]), ValueError, 'dims_to_integrate'),
    (dict(key_added='X pca'), ValueError, 'key_added'),
    (dict(key_added='X_pca'), ValueError, 'protected'),
    (dict(sd_weight=0), ValueError, 'sd_weight'),
    (dict(max_dense_bytes=10), ValueError, 'max_dense_bytes'),
])
def test_errors(kwargs, error, match):
    with pytest.raises(error, match=match):
        _run(_adata(), **kwargs)


def test_batch_validation():
    a = _adata()
    a.obs['one'] = 'x'
    with pytest.raises(ValueError, match='two'):
        run_seurat_integration(a, source='layer:lognorm', batch_column='one', **SMALL)
    with pytest.raises(ValueError, match='batch_column'):
        run_seurat_integration(a, source='layer:lognorm', batch_column='absent', **SMALL)
    a.obs['gap'] = a.obs.batch.astype(object)
    a.obs.iloc[0, a.obs.columns.get_loc('gap')] = None
    with pytest.raises(ValueError, match='missing'):
        run_seurat_integration(a, source='layer:lognorm', batch_column='gap', **SMALL)


def test_within_batch_constant_features_follow_seurat_rowvar():
    from sctidy.integration import seurat_integration as module
    a = _adata()
    genes = a.var_names[a.var.highly_variable.to_numpy()][:3]
    b0 = (a.obs.batch == 'b0').to_numpy()
    for gene in genes:
        a.layers['lognorm'][b0, a.var_names.get_loc(gene)] = 0.
    # CCA: all zero within one batch no longer raises (Seurat CheckFeatures decides per pair).
    out = _run(a, method='cca')
    assert np.isfinite(out.obsm['X_integrated_cca']).all()
    # RPCA: all zero and nonzero-constant within a batch both run (PrepDR RowVar > 0).
    assert np.isfinite(_run(a, method='rpca').obsm['X_integrated_rpca']).all()
    a.layers['lognorm'][b0, a.var_names.get_loc(genes[0])] = 1.5
    assert np.isfinite(_run(a, method='rpca').obsm['X_integrated_rpca']).all()
    # Globally all-zero features are dropped for CCA (RowVar exactly 0 in every batch).
    c = _adata()
    c.layers['lognorm'][:, c.var_names.get_loc(genes[0])] = 0.
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        assert np.isfinite(_run(c, method='cca').obsm['X_integrated_cca']).all()
    assert module._rowvar_is_zero(np.zeros((7, 1)))[0]


def test_rowvar_emulation_and_scale_arithmetic():
    from sctidy.integration.seurat_integration import _rowvar_is_zero, _scale
    rng = np.random.default_rng(0)
    x = rng.normal(size=(9, 3))
    assert not _rowvar_is_zero(x).any()
    # Values from Seurat:::RowVar (r46 build) on constant rows: zero and nonzero decisions.
    assert _rowvar_is_zero(np.full((5, 1), 0.25))[0]                    # exact sums
    cases = [(17405, -1.1169995750107335, False), (4779, -2.7247151621943337, False)]
    for n, c, zero in cases:
        assert _rowvar_is_zero(np.full((n, 1), c))[0] == zero
    # FastSparseRowScale arithmetic: sum/sumsq formula with a reciprocal and upper clip.
    y = np.abs(rng.normal(size=(40, 4)))
    y[:, 3] = 0.
    s = y.sum(0)
    total, squares = np.zeros(4), np.zeros(4)
    for row in y:
        total += row
        squares += row * row
    sigma = np.sqrt((squares - total * total / 40) / 39)
    expected = np.minimum((y - total / 40) * np.where(sigma > 0, 1 / np.where(sigma > 0, sigma, 1), 0), 10)
    np.testing.assert_array_equal(_scale(y), expected)
    assert np.allclose(total, s) and (_scale(y)[:, 3] == 0).all()


def test_negative_expression_rejected_and_view_inplace_rejected():
    a = _adata()
    a.layers['lognorm'][0, 0] = -1.
    with pytest.raises(ValueError, match='nonnegative'):
        _run(a)
    view = _adata()[:150]
    with pytest.raises(ValueError, match='view'):
        _run(view, inplace=True)


def _sorted_adata(seed=3, sizes=(60, 50, 45), p=70):
    """_adata with batch shifts drawn in sorted label order (independent of PYTHONHASHSEED)."""
    rng = np.random.default_rng(seed)
    labels = np.concatenate([[f'b{i}'] * n for i, n in enumerate(sizes)])
    labels = labels[rng.permutation(len(labels))]
    types = rng.integers(0, 3, len(labels))
    programs = rng.gamma(2., 1., (3, p)) + .5
    shift = {b: rng.gamma(5., .2, p) for b in sorted(set(labels))}
    counts = rng.poisson(programs[types] * np.vstack([shift[b] for b in labels]) * 2)
    logn = np.log1p(counts / counts.sum(1, keepdims=True) * 1e4)
    a = ad.AnnData(logn.copy(), obs=pd.DataFrame({'batch': pd.Categorical(labels)},
                                                 index=[f'c{i}' for i in range(len(labels))]),
                   var=pd.DataFrame(index=[f'g{i}' for i in range(p)]))
    a.layers['lognorm'] = logn
    ok = np.ones(p, dtype=bool)
    for b in sorted(set(labels)):
        sub = logn[labels == b]
        ok &= sub.max(0) > sub.min(0)
    a.var['highly_variable'] = ok
    z = (logn - logn.mean(0)) / logn.std(0, ddof=1)
    u, s, _ = np.linalg.svd(z - z.mean(0), full_matrices=False)
    a.obsm['X_pca'] = u[:, :12] * s[:12]
    return a


# X_integrated_cca produced by code before scale_source existed (commit 248ca4e) on
# _sorted_adata() with SMALL settings: SHA-256 of the float64 bytes and two rows. The full
# array is stored in tests/data (its bytes have this SHA-256); the output is compared with it
# within 1e-12, which absorbs last-bit differences between CPUs (CI runners differ in the
# BLAS/SIMD kernels they select).
_NONE_REFERENCE = Path(__file__).resolve().parents[1] / 'data' / 'seurat_integration_cca_scale_source_none.npy'
_NONE_SHA256 = 'b431d20851c376cab53e54745a16eff6939df793b85bc275fbc7d633275b9914'
_NONE_ROW0 = [0.6878808845020483, 1.6244723154214529, -1.425485312613675, 2.5674308116232774,
              0.2433563841295892, 2.3393146815686707, 0.9088041301092076, -1.00024279395326,
              -1.001177882558084, -0.314608083547826, 0.06899608927983605, -1.011562554464145]
_NONE_ROW77 = [-2.105998752351331, 1.9340609384184155, 2.6401757494161053, 1.8065090176203982,
               -0.36624549611501506, -0.24991146513511384, -0.35376996681361605,
               -1.0730007451619983, -0.10152067310997026, -1.3907142657873515,
               -1.1305507191444248, -0.9484472679626483]


def test_scale_source_none_is_unchanged():
    import hashlib
    out = _run(_sorted_adata(), method='cca')
    embedding = out.obsm['X_integrated_cca']
    assert embedding.dtype == np.float64 and embedding.shape == (155, 12)
    reference = np.load(_NONE_REFERENCE, allow_pickle=False)
    assert hashlib.sha256(np.ascontiguousarray(reference).tobytes()).hexdigest() == _NONE_SHA256
    np.testing.assert_array_equal(reference[0], _NONE_ROW0)
    np.testing.assert_array_equal(reference[77], _NONE_ROW77)
    np.testing.assert_allclose(embedding, reference, rtol=1e-12, atol=1e-12)
    record = out.uns['sctidy']['integration']['run_seurat_integration']['X_integrated_cca']
    assert record['scale_source'] == 'recomputed'


def test_scale_source_equal_to_recomputed_scale_is_identical():
    from sctidy.pp.scanpy_workflow import scale_data
    a = _adata()
    hvgs = list(a.var_names[a.var.highly_variable.to_numpy()])
    default = _run(a, method='cca')
    # A seurat-flavoured ScaleData layer without regression is exactly the internal recomputation.
    scaled = scale_data(a, source='layer:lognorm', layer='scaled', max_value=10, allow_dense=True,
                        route='seurat', mask_var='highly_variable')
    from_layer = _run(scaled, method='cca', features=hvgs, scale_source='layer:scaled')
    np.testing.assert_array_equal(from_layer.obsm['X_integrated_cca'],
                                  default.obsm['X_integrated_cca'])
    record = from_layer.uns['sctidy']['integration']['run_seurat_integration']['X_integrated_cca']
    assert record['scale_source'] == 'layer:scaled'


def test_scale_source_regressed_values_change_the_anchors():
    from sctidy.pp.scanpy_workflow import scale_data
    a = _adata()
    a.obs['score'] = np.linspace(0., 1., a.n_obs) + 0.3 * np.arange(a.n_obs) % 2
    plain = _run(a, method='cca')
    scaled = scale_data(a, source='layer:lognorm', layer='scaled', max_value=10, allow_dense=True,
                        route='seurat', mask_var='highly_variable', vars_to_regress=['score'])
    regressed = _run(scaled, method='cca', scale_source='layer:scaled')
    assert np.isfinite(regressed.obsm['X_integrated_cca']).all()
    assert not np.array_equal(regressed.obsm['X_integrated_cca'], plain.obsm['X_integrated_cca'])


def test_scale_source_rpca_rejected():
    a = _adata()
    a.layers['scaled'] = a.layers['lognorm'].copy()
    with pytest.raises(ValueError, match='RPCAIntegration'):
        _run(a, method='rpca', scale_source='layer:scaled')


def test_scale_source_unknown_source_rejected():
    with pytest.raises(ValueError, match='source must be'):
        _run(_adata(), scale_source='layer:absent')


def test_scale_source_requires_every_feature():
    a = _adata()
    hvg = a.var_names[a.var.highly_variable.to_numpy()]
    # raw lacking one selected feature (layers must share the main feature axis).
    a.raw = a[:, a.var_names != hvg[0]].copy()
    with pytest.raises(ValueError, match='present in scale_source'):
        _run(a, scale_source='raw')


def test_scale_source_requires_finite_values():
    a = _adata()
    a.layers['scaled'] = a.layers['lognorm'].copy()
    a.layers['scaled'][3, 2] = np.nan
    with pytest.raises(ValueError, match='finite'):
        _run(a, scale_source='layer:scaled')
