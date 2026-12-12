"""Synthetic contract tests for run_fastmnn (no R)."""
import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from sctidy.integration import _fastmnn_core as core
from sctidy.integration.fastmnn import run_fastmnn
from sctidy.core.tidy_object import sctidy_object

KEY = 'X_fastmnn'
# d = 50 exceeds min(cells, features) of the small fixtures; asserted once below.
pytestmark = pytest.mark.filterwarnings('ignore:more singular values/vectors requested than available')


def _data(seed=3, sizes=(40, 35, 30), n_genes=60, n_hvg=40):
    rng = np.random.default_rng(seed)
    labels = np.concatenate([[f'b{i}'] * n for i, n in enumerate(sizes)])
    labels = labels[rng.permutation(len(labels))]
    types = rng.integers(0, 3, len(labels))
    programs = rng.gamma(2., 1., (3, n_genes)) + .3
    shifts = {f'b{i}': rng.gamma(4., .25, n_genes) for i in range(len(sizes))}
    counts = rng.poisson(programs[types] * np.vstack([shifts[b] for b in labels]) * 2)
    x = np.log1p(counts / counts.sum(1, keepdims=True) * 1e4)
    a = ad.AnnData(x, obs=pd.DataFrame({'batch': labels}, index=[f'c{i}' for i in range(len(labels))]),
                   var=pd.DataFrame(index=[f'g{i}' for i in range(n_genes)]))
    a.var['highly_variable'] = np.arange(n_genes) < n_hvg
    a.layers['logcounts'] = sparse.csr_matrix(x)
    z = x[:, :n_hvg] - x[:, :n_hvg].mean(0)
    u, s, _ = np.linalg.svd(z, full_matrices=False)
    a.obsm['X_pca'] = u[:, :10] * s[:10]
    return a


def _rec(a, key=KEY):
    return a.uns['sctidy']['integration']['run_fastmnn'][key]


def test_copy_outputs_record_and_input_untouched():
    a = _data()
    before = a.copy()
    out = run_fastmnn(a, source='X', batch_column='batch', n_comps=8)
    assert isinstance(out, ad.AnnData) and out is not a
    assert out.obsm[KEY].shape == (a.n_obs, 8) and np.isfinite(out.obsm[KEY]).all()
    rot = out.varm[f'{KEY}_rotation']
    assert rot.shape == (a.n_vars, 8)
    assert np.all(rot[~a.var.highly_variable.to_numpy()] == 0)
    np.testing.assert_allclose(rot[:40].T @ rot[:40], np.eye(8), atol=1e-12)
    rec = _rec(out)
    assert rec['method'] == 'batchelor_1.30.0_fastmnn_exact_v1' and rec['r_function'] == 'fastMNN'
    assert rec['batch_order'] == ['b0', 'b1', 'b2'] and rec['batch_sizes'] == [40, 35, 30]
    assert rec['n_features'] == 40 and rec['n_comps_used'] == 8 and rec['prop_k'] is None
    assert rec['merge_order'] is None and rec['min_batch_skip'] == 0. and rec['weights'] == [1., 1., 1.]
    assert rec['nn_method'] == 'kmknn' and 'KmknnParam()' in rec['nn']
    assert list(rec['merges']) == ['1', '2']
    m1, m2 = rec['merges']['1'], rec['merges']['2']
    assert m1['left'] == ['b0'] and m1['right'] == ['b1'] and m2['left'] == ['b0', 'b1'] and m2['right'] == ['b2']
    codes = a.obs.batch.to_numpy()
    assert set(codes[m1['pairs_left']]) == {'b0'} and set(codes[m1['pairs_right']]) == {'b1'}
    assert set(codes[m2['pairs_right']]) == {'b2'} and m1['n_pairs'] == len(m1['pairs_left']) > 0
    assert np.asarray(rec['lost_var']).shape == (2, 3) and not m1['skipped']
    np.testing.assert_array_equal(a.X, before.X)
    pd.testing.assert_frame_equal(a.obs, before.obs)
    assert list(a.obsm) == ['X_pca'] and list(a.varm) == [] and 'sctidy' not in a.uns


def test_layer_source_equals_dense_and_correction_reduces_batch_separation():
    a = _data()
    dense = run_fastmnn(a, source='X', batch_column='batch')
    layer = run_fastmnn(a, source='layer:logcounts', batch_column='batch')
    np.testing.assert_allclose(layer.obsm[KEY], dense.obsm[KEY], rtol=0, atol=1e-12)
    raw_rec = _rec(dense)
    # Uncorrected multi-batch PCs: batch centroids are further apart than after correction.
    pcs = core.multi_batch_pca(np.asarray(a.X[:, :40]) / np.linalg.norm(a.X[:, :40], axis=1)[:, None],
                               pd.Categorical(a.obs.batch).codes.astype(np.intp), 3, 50, np.ones(3))['pcs']

    def spread(e):
        cent = np.vstack([e[(a.obs.batch == b).to_numpy()].mean(0) for b in ('b0', 'b1', 'b2')])
        return np.linalg.norm(cent - cent.mean(0), axis=1).sum()
    assert spread(dense.obsm[KEY]) < spread(pcs)
    assert raw_rec['n_comps_used'] == 40          # d = 50 capped at min(cells, features)
    with pytest.warns(UserWarning, match='more singular values/vectors requested than available'):
        run_fastmnn(a, source='X', batch_column='batch')


def test_reduced_mode_and_parameters_recorded():
    a = _data()
    out = run_fastmnn(a, reduction='pca', batch_column='batch', k=7, prop_k=.1, n_dist=2.,
                      merge_order=['b2', ['b0', 'b1']], min_batch_skip=None)
    rec = _rec(out)
    assert rec['method'] == 'batchelor_1.30.0_reducedmnn_exact_v1' and rec['use_rep'] == 'X_pca'
    assert rec['merge_order'] == '(b2, (b0, b1))' and rec['min_batch_skip'] is None
    assert rec['merges']['1']['left'] == ['b0'] and rec['merges']['2']['left'] == ['b2']
    assert rec['merges']['1']['batch_size'] is None and rec['k'] == 7 and rec['prop_k'] == .1
    assert out.obsm[KEY].shape == a.obsm['X_pca'].shape and f'{KEY}_rotation' not in out.varm
    auto = run_fastmnn(a, reduction='pca', batch_column='batch', auto_merge=True)
    assert _rec(auto)['auto_merge'] is True and len(_rec(auto)['merges']) == 2


def test_raw_source_rotation_in_record_and_correct_all():
    a = _data()
    a.raw = a.copy()
    out = run_fastmnn(a, source='raw', batch_column='batch', n_comps=5, correct_all=True, get_variance=True,
                      weights={'b2': 1., 'b0': 2., 'b1': 1.})
    rec = _rec(out)
    assert rec['rotation_key'] == 'record:rotation' and f'{KEY}_rotation' not in out.varm
    assert np.asarray(rec['rotation']).shape == (60, 5) and len(rec['rotation_features']) == 60
    assert rec['weights'] == [2., 1., 1.] and len(rec['var_explained']) == 5 and rec['var_total'] > 0
    x = run_fastmnn(a, source='X', batch_column='batch', n_comps=5, correct_all=True,
                    weights={'b0': 2., 'b1': 1., 'b2': 1.})
    np.testing.assert_allclose(x.obsm[KEY], out.obsm[KEY], rtol=0, atol=1e-12)
    np.testing.assert_allclose(x.varm[f'{KEY}_rotation'], np.asarray(rec['rotation']), rtol=0, atol=1e-12)


def test_weights_forms():
    levels, n = ['a', 'b', 'c'], np.array([5, 6, 7])
    np.testing.assert_array_equal(core.batch_weights(levels, n, None), [1, 1, 1])
    np.testing.assert_array_equal(core.batch_weights(levels, n, False), [5, 6, 7])
    np.testing.assert_array_equal(core.batch_weights(levels, n, pd.Series({'c': 3., 'a': 1., 'b': 2.})), [1, 2, 3])
    np.testing.assert_allclose(core.batch_weights(levels, n, [['a', 'b'], 'c']), [.25, .25, .5])
    for bad in ([1., 2., 3.], np.ones(3), {'a': 1., 'b': 1.}, {'a': 1., 'b': 0., 'c': 1.}, [['a', 'x'], 'c']):
        with pytest.raises(ValueError):
            core.batch_weights(levels, n, bad)


def test_inplace_overwrite_key_and_wrapper():
    a = _data()
    assert run_fastmnn(a, source='X', batch_column='batch', inplace=True) is a and KEY in a.obsm
    with pytest.raises(ValueError, match='overwrite=True'):
        run_fastmnn(a, source='X', batch_column='batch', inplace=True)
    run_fastmnn(a, source='X', batch_column='batch', inplace=True, overwrite=True, k=5)
    assert _rec(a)['k'] == 5
    other = run_fastmnn(a, reduction='pca', batch_column='batch', key_added='X_mnn_pca')
    assert set(other.uns['sctidy']['integration']['run_fastmnn']) == {KEY, 'X_mnn_pca'}
    obj = sctidy_object(_data())
    res = run_fastmnn(obj, source='X', batch_column='batch')
    assert isinstance(res, sctidy_object) and res is not obj and KEY in res.adata.obsm
    assert KEY not in obj.adata.obsm


def test_h5ad_round_trip(tmp_path):
    a = _data()
    out = run_fastmnn(a, source='X', batch_column='batch', get_variance=True)
    out = run_fastmnn(out, reduction='pca', batch_column='batch', key_added='X_mnn_pca', min_batch_skip=None,
                      merge_order=['b1', 'b0', 'b2'])
    path = tmp_path / 'fastmnn.h5ad'
    out.write_h5ad(path)
    back = ad.read_h5ad(path)
    for key in (KEY, 'X_mnn_pca'):
        np.testing.assert_array_equal(back.obsm[key], out.obsm[key])
        r0, r1 = _rec(out, key), _rec(back, key)
        assert list(r1['batch_order']) == r0['batch_order'] and r1['merge_order'] == r0['merge_order']
        for i in ('1', '2'):
            np.testing.assert_array_equal(r1['merges'][i]['pairs_left'], r0['merges'][i]['pairs_left'])
            assert r1['merges'][i]['batch_size'] == r0['merges'][i]['batch_size']
        np.testing.assert_array_equal(r1['lost_var'], r0['lost_var'])
    np.testing.assert_array_equal(back.varm[f'{KEY}_rotation'], out.varm[f'{KEY}_rotation'])


@pytest.mark.parametrize('kwargs, match', [
    (dict(), 'exactly one'),
    (dict(source='X', reduction='pca'), 'exactly one'),
    (dict(reduction='pca', n_comps=10), 'only apply to source'),
    (dict(reduction='pca', weights=False), 'only apply to source'),
    (dict(source='X', k=0), 'k must'),
    (dict(source='X', k=True), 'k must'),
    (dict(source='X', prop_k=1.5), 'prop_k'),
    (dict(source='X', n_dist=0), 'n_dist'),
    (dict(source='X', min_batch_skip=-1), 'min_batch_skip'),
    (dict(source='X', auto_merge=True, merge_order=['b0', 'b1', 'b2']), 'auto_merge'),
    (dict(source='X', merge_order=['b0', 'b1']), 'merge_order'),
    (dict(source='X', merge_order=['b0', 'b1', 'bX']), 'merge_order'),
    (dict(source='X', merge_order=['b0', 'b0', 'b1', 'b2']), 'merge_order'),
    (dict(source='X', features=['g0']), 'features'),
    (dict(source='X', features=['g0', 'nope']), 'features'),
    (dict(source='X', weights=[1., 1., 1.]), 'weights'),
    (dict(source='X', key_added='a b'), 'key_added'),
    (dict(source='X', max_dense_bytes=10), 'max_dense_bytes'),
    (dict(source='X', inplace='yes'), 'inplace'),
    (dict(source='X', batch_column='missing'), 'batch_column'),
    (dict(reduction='X_pca'), 'storage key'),
    (dict(source='X', nn_method='annoy'), 'nn_method'),
    (dict(source='X', nn_method='KMKNN'), 'nn_method'),
    (dict(source='X', nn_method=None), 'nn_method'),
])
def test_errors(kwargs, match):
    a = _data()
    kwargs.setdefault('batch_column', 'batch')
    with pytest.raises(ValueError, match=match):
        run_fastmnn(a, **kwargs)


def test_error_cases_on_data():
    a = _data()
    del a.var['highly_variable']
    with pytest.raises(ValueError, match='highly_variable'):
        run_fastmnn(a, source='X', batch_column='batch')
    a = _data()
    a.obs.loc[a.obs.batch == 'b2', 'batch'] = ['b2'] + ['b1'] * 29
    with pytest.raises(ValueError, match='at least two cells'):
        run_fastmnn(a, source='X', batch_column='batch')
    a = _data()
    with pytest.raises(ValueError, match='differ from'):
        run_fastmnn(a, reduction='pca', batch_column='batch', key_added='X_pca')


def test_tie_rule_and_k_cap():
    data = np.array([[0.], [1.], [1.], [-1.], [2.]])
    idx, dist = core.query_knn(data, np.array([[0.]]), 3, distances=True)
    assert idx.tolist() == [[0, 1, 2]] and dist.tolist() == [[0., 1., 1.]]   # ties: lower data index
    idx, _ = core.query_knn(data, np.array([[0.]]), 2)
    assert idx.tolist() == [[0, 1]]
    with pytest.warns(UserWarning, match="'k' capped"):
        idx, _ = core.query_knn(data, np.array([[0.]]), 9)
    assert idx.tolist() == [[0, 1, 2, 3, 4]]


def test_kmknn_tie_order_matches_r():
    # R 4.6.2 / BiocNeighbors 2.8.0: queryKNN(x, matrix(0, 1, 1), k, BNPARAM = KmknnParam())
    # returns 0-based 0 2 4 1 3 (distances 0 1 1 1 1); ExhaustiveParam() returns 0 1 2 3 4;
    # k = 9 (capped at 7) returns 0 2 4 1 3 6 5.
    data = np.array([[0.], [1.], [-1.], [1.], [-1.], [2.], [-2.]])
    q = np.array([[0.]])
    for k, want in ((2, [0, 2]), (3, [0, 2, 4]), (4, [0, 2, 4, 1]), (5, [0, 2, 4, 1, 3])):
        idx, dist = core.query_knn(data, q, k, distances=True, nn_method='kmknn')
        assert idx.tolist() == [want] and dist.tolist() == [[0.] + [1.] * (k - 1)]
        assert core.query_knn(data, q, k, nn_method='exhaustive')[0].tolist() == [list(range(k))]
    with pytest.raises(ValueError, match='nn_method'):
        core.query_knn(data, q, 2, nn_method='annoy')
    with pytest.warns(UserWarning, match="'k' capped"):
        idx, _ = core.query_knn(data, q, 9, nn_method='kmknn')
    assert idx.tolist() == [[0, 2, 4, 1, 3, 6, 5]]


def test_nn_method_recorded_and_only_ties_matter():
    a = _data()
    for kw in (dict(source='X'), dict(reduction='pca')):
        km = run_fastmnn(a, batch_column='batch', **kw)
        ex = run_fastmnn(a, batch_column='batch', nn_method='exhaustive', **kw)
        rk, re_ = _rec(km), _rec(ex)
        assert rk['nn_method'] == 'kmknn' and re_['nn_method'] == 'exhaustive'
        assert 'ExhaustiveParam()' in re_['nn'] and rk['method'] == re_['method']
        # Continuous data, no exact ties: identical pairs; corrections equal up to the
        # last-bit rounding of the two distance kernels.
        for i in rk['merges']:
            assert rk['merges'][i]['pairs_left'] == re_['merges'][i]['pairs_left']
            assert rk['merges'][i]['pairs_right'] == re_['merges'][i]['pairs_right']
        np.testing.assert_allclose(km.obsm[KEY], ex.obsm[KEY], rtol=0, atol=1e-12)
    # Exhaustive path = the batch-9 core: the core default stays 'exhaustive' and
    # run_fastmnn(nn_method='exhaustive') reproduces it bit for bit.
    x = np.asarray(a.obsm['X_pca'])
    codes = pd.Categorical(a.obs.batch).codes
    batches = [x[codes == b] for b in range(3)]
    cells = [np.flatnonzero(codes == b) for b in range(3)]
    direct, info, _ = core.fast_mnn(batches, cells)
    via = run_fastmnn(a, reduction='pca', batch_column='batch', nn_method='exhaustive')
    np.testing.assert_array_equal(via.obsm[KEY], direct)
    assert [m['pairs_left'] for m in _rec(via)['merges'].values()] == \
        [[int(v) for v in m['pairs_left']] for m in info]
