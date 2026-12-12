"""Vendored pybanksy 1.3.5 (spatial_banksy): oracle equality, contracts, storage (synthetic only)."""
import contextlib
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import textwrap

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from sctidy.core.history import get_history, methods_text
from sctidy.core.tidy_object import sctidy_object
from sctidy.spatial.banksy import build_banksy_matrix

ROOT = Path(__file__).resolve().parents[2]
VENDOR = ROOT / 'sctidy' / '_vendor' / 'banksy'
needs_pybanksy = pytest.mark.skipif(importlib.util.find_spec('banksy') is None,
                                    reason='optional upstream pybanksy (oracle) not installed')
FORBIDDEN = ('banksy', 'banksy_utils', 'scanpy', 'leidenalg', 'umap', 'igraph', 'seaborn')
DECAYS = ('scaled_gaussian', 'reciprocal', 'reciprocal_squared', 'uniform', 'ranked')


def _adata(storage=np.asarray, n=150, g=12, seed=0, dtype=np.float64):
    """Log-normalised-like expression with two spatial domains on random (tie-free) coordinates."""
    rng = np.random.default_rng(seed)
    coords = rng.uniform(0, 100, (n, 2))
    domain = coords[:, 0] > 50
    lam = np.full((n, g), 1.0)
    lam[np.ix_(domain, np.arange(g // 2))] *= 4
    x = np.log1p(rng.poisson(lam)).astype(dtype)
    x[:, -1] = 0.0  # constant feature: upstream z-score gives 0 (nan_to_num)
    obs = pd.DataFrame({'domain': pd.Categorical(np.where(domain, 'right', 'left')),
                        'library': 'lib1'}, index=[f'c{i}' for i in range(n)])
    var = pd.DataFrame({'symbol': [f'G{j}' for j in range(g)]}, index=[f'g{j}' for j in range(g)])
    a = ad.AnnData(storage(x), obs=obs, var=var)
    a.layers['lognorm'] = storage(x.copy())
    a.obsm['spatial'] = coords
    return a


def _upstream(matrix, coords, *, n_neighbors, decay, max_m, lambdas, modules=None):
    """Run the installed (or given) pybanksy initialize_banksy + generate_banksy_matrix."""
    if modules is None:
        from banksy.initialize_banksy import initialize_banksy  # Independent installed oracle only.
        from banksy.embed_banksy import generate_banksy_matrix
    else:
        initialize_banksy, generate_banksy_matrix = modules
    n, g = matrix.shape
    b = ad.AnnData(matrix, obs=pd.DataFrame(index=[f'c{i}' for i in range(n)]),
                   var=pd.DataFrame(index=[f'g{j}' for j in range(g)]))
    b.obsm['coord_xy'] = np.array(coords, dtype=np.float64)
    with contextlib.redirect_stdout(io.StringIO()):
        banksy_dict = initialize_banksy(b, ('x', 'y', 'coord_xy'), num_neighbours=n_neighbors,
                                        nbr_weight_decay=decay, max_m=max_m, plt_edge_hist=False,
                                        plt_nbr_weights=False, plt_agf_angles=False, plt_theta=False)
        banksy_dict, _ = generate_banksy_matrix(b, banksy_dict, list(lambdas), max_m, verbose=False)
    return banksy_dict[decay]


def _vendored_modules():
    from sctidy._vendor import banksy as backend
    return backend.initialize_banksy, backend.generate_banksy_matrix


def _assert_same_csr(actual, expected):
    assert actual.format == 'csr' and expected.format == 'csr'
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    np.testing.assert_array_equal(actual.indptr, expected.indptr)
    np.testing.assert_array_equal(actual.indices, expected.indices)
    np.testing.assert_array_equal(actual.data, expected.data)


def _strip_history(a):
    a = a.copy()
    a.uns.pop('sctidy', None)
    return a


@needs_pybanksy
@pytest.mark.parametrize('decay', DECAYS)
@pytest.mark.parametrize('max_m', [0, 1, 2])
def test_neighbour_weights_match_installed_pybanksy(decay, max_m):
    if decay == 'ranked' and max_m:
        pytest.skip('upstream ranked decay supports only max_m=0')
    a = _adata()
    x = np.asarray(a.X)
    kwargs = dict(n_neighbors=8, decay=decay, max_m=max_m, lambdas=[0.5])
    expected = _upstream(x, a.obsm['spatial'], **kwargs)
    actual = _upstream(x, a.obsm['spatial'], modules=_vendored_modules(), **kwargs)
    assert sorted(actual['weights']) == list(range(max_m + 1))
    for m in range(max_m + 1):
        _assert_same_csr(actual['weights'][m], expected['weights'][m])
        assert actual['weights'][m].nnz == a.n_obs * 8 * (m + 1)
        # Rows of the decay weights sum to one (m > 0 carries the AGF phase; upstream theta is float32).
        np.testing.assert_allclose(np.abs(actual['weights'][m]).sum(axis=1).A1, 1.0, rtol=1e-6)
        assert np.iscomplexobj(actual['weights'][m].data) == (m > 0)
    np.testing.assert_array_equal(actual['norm_counts_concatenated'], expected['norm_counts_concatenated'])


@needs_pybanksy
@pytest.mark.parametrize('storage,dtype,decay,max_m,n_neighbors', [
    (np.asarray, np.float64, 'scaled_gaussian', 1, 15),   # upstream defaults, AGF on
    (np.asarray, np.float64, 'scaled_gaussian', 0, 15),   # AGF off
    (sparse.csr_matrix, np.float64, 'scaled_gaussian', 1, 10),
    (sparse.csc_matrix, np.float64, 'reciprocal', 2, 6),
    (np.asarray, np.float32, 'uniform', 1, 12),
    (sparse.csr_matrix, np.float64, 'reciprocal_squared', 0, 9),
    (np.asarray, np.float64, 'ranked', 0, 7),
])
def test_banksy_matrix_matches_installed_pybanksy(storage, dtype, decay, max_m, n_neighbors):
    a = _adata(storage, dtype=dtype)
    before = a.copy()
    lambdas = [0.0, 0.2, 0.5, 0.8, 1.0]
    expected = _upstream(a.X, a.obsm['spatial'], n_neighbors=n_neighbors, decay=decay,
                         max_m=max_m, lambdas=lambdas)
    for lam in lambdas:
        out = build_banksy_matrix(a, source='X', coordinate_key='spatial', lambda_value=lam,
                                  n_neighbors=n_neighbors, nbr_weight_decay=decay, max_m=max_m)
        reference = expected[lam]['adata']
        assert out.shape == (a.n_obs, a.n_vars * (max_m + 2)) == reference.shape
        assert out.X.dtype == np.float64 and isinstance(out.X, np.ndarray)
        diff = float(np.max(np.abs(out.X - reference.X)))
        assert diff == 0.0, f'max |difference| {diff} (lambda={lam})'
        assert list(out.var_names) == list(reference.var_names)
        pd.testing.assert_series_equal(out.var['is_nbr'], reference.var['is_nbr'])
        pd.testing.assert_series_equal(out.var['k'], reference.var['k'])
        assert list(out.var['feature']) == list(a.var_names) * (max_m + 2)
        assert list(out.obs_names) == list(a.obs_names)
    # lambda = 0 leaves neighbour blocks zero, lambda = 1 the own block.
    np.testing.assert_array_equal(expected[0.0]['adata'].X[:, a.n_vars:], 0)
    np.testing.assert_array_equal(expected[1.0]['adata'].X[:, :a.n_vars], 0)
    assert np.abs(expected[0.5]['adata'].X[:, a.n_vars:]).max() > 0
    np.testing.assert_array_equal(np.asarray(a.X.todense() if sparse.issparse(a.X) else a.X),
                                  np.asarray(before.X.todense() if sparse.issparse(before.X) else before.X))


@needs_pybanksy
def test_layer_raw_sources_and_agf_contribution():
    a = _adata(sparse.csr_matrix)
    expected = _upstream(a.layers['lognorm'], a.obsm['spatial'], n_neighbors=10,
                         decay='scaled_gaussian', max_m=1, lambdas=[0.8])[0.8]['adata']
    b = a.copy()
    b.X = sparse.csr_matrix(a.shape)  # Must not be used.
    layer = build_banksy_matrix(b, source='layer:lognorm', coordinate_key='spatial', lambda_value=0.8,
                                n_neighbors=10)
    np.testing.assert_array_equal(layer.X, expected.X)
    b.raw = ad.AnnData(a.layers['lognorm'].copy(), obs=a.obs[[]], var=a.var.copy())
    raw = build_banksy_matrix(b, source='raw', coordinate_key='spatial', lambda_value=0.8,
                              n_neighbors=10)
    np.testing.assert_array_equal(raw.X, expected.X)
    # AGF on/off: the max_m=0 matrix is not a column subset rescaling of max_m=1 (AGF block added).
    off = build_banksy_matrix(a, source='X', coordinate_key='spatial', lambda_value=0.8,
                              n_neighbors=10, max_m=0)
    assert off.n_vars == 2 * a.n_vars and layer.n_vars == 3 * a.n_vars
    agf = layer.X[:, 2 * a.n_vars:]
    assert np.abs(agf).max() > 0 and not np.allclose(agf, layer.X[:, a.n_vars:2 * a.n_vars])
    # lambda splits 2:1 between the m=0 and m=1 neighbour blocks (upstream concatenate_all).
    var_m0 = layer.X[:, a.n_vars:2 * a.n_vars - 1].var(axis=0)
    var_m1 = agf[:, :-1].var(axis=0)
    np.testing.assert_allclose(var_m0, 0.8 * 2 / 3, rtol=1e-10)
    np.testing.assert_allclose(var_m1, 0.8 / 3, rtol=1e-10)


def test_runtime_closure_imports_no_upstream_and_vendor_provenance(tmp_path):
    script = tmp_path / 'smoke.py'
    script.write_text('import sys\nsys.path.insert(0, ' + repr(str(ROOT)) + ')\n' + textwrap.dedent(f'''
        import importlib.abc
        FORBIDDEN = {set(FORBIDDEN)!r}
        class Reject(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split('.')[0] in FORBIDDEN:
                    raise AssertionError('Forbidden import: ' + fullname)
        sys.meta_path.insert(0, Reject())
        import numpy as np, pandas as pd, anndata as ad
        from sctidy.spatial.banksy import build_banksy_matrix
        rng = np.random.default_rng(1)
        a = ad.AnnData(np.log1p(rng.poisson(2., (40, 5)).astype(float)))
        a.obsm['spatial'] = rng.uniform(0, 10, (40, 2))
        out = build_banksy_matrix(a, source='X', coordinate_key='spatial', lambda_value=0.2,
                                  n_neighbors=5, max_m=1)
        assert out.shape == (40, 15)
        loaded = {{n.split('.')[0] for n in sys.modules}}
        assert not loaded & FORBIDDEN, loaded & FORBIDDEN
        print('vendored banksy smoke passed')
    '''))
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MPLBACKEND='Agg')
    result = subprocess.run([sys.executable, '-B', '-I', str(script)], cwd=tmp_path, env=env,
                            text=True, capture_output=True)
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.strip() == 'vendored banksy smoke passed'  # upstream prints discarded
    manifest = json.loads((VENDOR / 'SOURCE_MANIFEST.json').read_text())
    assert manifest['version'] == '1.3.5' and manifest['license'] == 'GPL-3.0'
    sha = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
           for p in VENDOR.iterdir() if p.is_file() and p.name != 'SOURCE_MANIFEST.json'}
    assert sha == manifest['vendored_sha256']
    assert sha['LICENSE'] == manifest['license_sha256']
    assert set(manifest['changes']) == set(sha) - {'NOTICE'} | {'omitted'}
    from sctidy._vendor import banksy as backend
    assert backend.__version__ == '1.3.5'
    with pytest.raises(NotImplementedError, match='plotting'):
        backend.initialize_banksy(ad.AnnData(np.zeros((3, 1))), ('x', 'y', 'c'), plt_theta=True)


@needs_pybanksy
def test_unchanged_files_are_byte_identical_to_installed_upstream():
    import banksy
    site = Path(banksy.__file__).resolve().parents[1]
    manifest = json.loads((VENDOR / 'SOURCE_MANIFEST.json').read_text())
    for relative, digest in manifest['source_sha256'].items():
        assert hashlib.sha256((site / relative).read_bytes()).hexdigest() == digest, relative
    for ours, theirs in (('_time_utils.py', 'banksy_utils/time_utils.py'),):
        assert (VENDOR / ours).read_bytes() == (site / theirs).read_bytes()
    licence = next(site.glob('pybanksy-1.3.5.dist-info/licenses/LICENSE.md'))
    assert (VENDOR / 'LICENSE').read_bytes() == licence.read_bytes()


def test_input_not_mutated_and_wrapper_passthrough():
    a = _adata(sparse.csr_matrix)
    a.uns['note'] = {'kept': 1}
    before = a.copy()
    out = build_banksy_matrix(a, source='X', coordinate_key='spatial', lambda_value=0.2,
                              n_neighbors=10)
    assert isinstance(out, ad.AnnData) and out is not a
    assert (a.X != before.X).nnz == 0
    pd.testing.assert_frame_equal(a.obs, before.obs)
    pd.testing.assert_frame_equal(a.var, before.var)
    np.testing.assert_array_equal(a.obsm['spatial'], before.obsm['spatial'])
    assert set(a.uns) == {'note'} and list(a.layers) == ['lognorm'] and list(a.obsm) == ['spatial']
    pd.testing.assert_frame_equal(out.obs, a.obs)
    out.obs['domain'] = 'changed'
    out.obsm['spatial'][0, 0] = -1.0
    assert (a.obs['domain'] != 'changed').all() and a.obsm['spatial'][0, 0] != -1.0
    assert 'note' not in out.uns and set(out.uns) == {'banksy', 'sctidy'}
    obj = sctidy_object(a.copy())
    snapshot = obj.adata.copy()
    wrapped = build_banksy_matrix(obj, source='X', coordinate_key='spatial', lambda_value=0.2,
                                  n_neighbors=10)
    assert isinstance(wrapped, sctidy_object) and wrapped is not obj
    np.testing.assert_array_equal(wrapped.adata.X, build_banksy_matrix(
        a, source='X', coordinate_key='spatial', lambda_value=0.2, n_neighbors=10).X)
    assert obj.adata.shape == snapshot.shape and (obj.adata.X != snapshot.X).nnz == 0
    assert 'sctidy' not in obj.adata.uns or 'history' not in obj.adata.uns.get('sctidy', {})
    # A view input (e.g. a feature subset) is read, not written.
    view = a[:, a.var_names[:6]]
    sub = build_banksy_matrix(view, source='X', coordinate_key='spatial', lambda_value=0.2,
                              n_neighbors=10)
    assert sub.n_vars == 18 and view.is_view


def test_h5ad_round_trip_history_and_methods_text(tmp_path):
    a = _adata()
    out = build_banksy_matrix(a, source='layer:lognorm', coordinate_key='spatial', lambda_value=0.8,
                              n_neighbors=10, max_m=1)
    path = tmp_path / 'banksy.h5ad'
    out.write_h5ad(path)
    back = ad.read_h5ad(path)
    np.testing.assert_array_equal(back.X, out.X)
    assert list(back.var_names) == list(out.var_names)
    for column in ('is_nbr', 'k'):
        np.testing.assert_array_equal(back.var[column].to_numpy(), out.var[column].to_numpy())
    assert list(back.var['feature'].astype(str)) == list(out.var['feature'])
    np.testing.assert_array_equal(back.obsm['spatial'], out.obsm['spatial'])
    assert dict(back.uns['banksy']) == out.uns['banksy']
    assert out.uns['banksy'] == {'source': 'layer:lognorm', 'coordinate_key': 'spatial',
                                 'lambda_value': 0.8, 'n_neighbors': 10,
                                 'nbr_weight_decay': 'scaled_gaussian', 'max_m': 1,
                                 'n_features': 12, 'backend': 'vendored pybanksy 1.3.5'}
    assert list(get_history(back)['function']) == ['build_banksy_matrix']
    text = methods_text(back)
    body = text.split('\nReferences\n')[0]
    assert 'BANKSY (vendored pybanksy 1.3.5)' in body
    for shown in ('lambda_value=0.8', 'n_neighbors=10', "nbr_weight_decay='scaled_gaussian'", 'max_m=1'):
        assert shown in body
    assert 'source' not in body and 'coordinate_key' not in body
    references = text.split('\nReferences\n')[1]
    assert 'doi:10.1038/s41588-024-01664-3' in references and '[1]' in body


def test_validation_errors_do_not_mutate():
    a = _adata()
    before = a.copy()
    ok = dict(source='X', coordinate_key='spatial', lambda_value=0.2)
    bad = [
        (dict(source='lognorm'), ValueError, 'source'),
        (dict(source='layer:absent'), ValueError, 'source'),
        (dict(source='raw'), ValueError, 'raw is absent'),
        (dict(coordinate_key='absent'), ValueError, 'coordinate_key'),
        (dict(coordinate_key=None), ValueError, 'coordinate_key'),
        (dict(lambda_value=1.5), ValueError, 'lambda_value'),
        (dict(lambda_value=-0.1), ValueError, 'lambda_value'),
        (dict(lambda_value=True), ValueError, 'lambda_value'),
        (dict(lambda_value=np.nan), ValueError, 'lambda_value'),
        (dict(n_neighbors=0), ValueError, 'n_neighbors'),
        (dict(n_neighbors=2.5), ValueError, 'n_neighbors'),
        (dict(n_neighbors=75), ValueError, 'n_obs must exceed'),
        (dict(max_m=-1), ValueError, 'max_m'),
        (dict(max_m=True), ValueError, 'max_m'),
        (dict(nbr_weight_decay='gaussian'), ValueError, 'nbr_weight_decay'),
        (dict(nbr_weight_decay='ranked'), ValueError, 'max_m=0'),
    ]
    for kwargs, error, match in bad:
        with pytest.raises(error, match=match):
            build_banksy_matrix(a, **{**ok, **kwargs})
    for coords in (a.obsm['spatial'][:, :1], np.c_[a.obsm['spatial'], np.zeros(a.n_obs)],
                   np.where(np.arange(a.n_obs)[:, None] == 0, np.nan, a.obsm['spatial']),
                   a.obsm['spatial'].astype(str)):
        b = a.copy()
        b.obsm['spatial'] = coords
        with pytest.raises(ValueError, match='exactly two columns'):
            build_banksy_matrix(b, **ok)
    b = a.copy()
    b.obsm['spatial'] = a.obsm['spatial'].copy()
    b.obsm['spatial'][:20] = 0.0  # coincident cells -> zero median distance -> non-finite weights
    with pytest.raises(ValueError, match='coincident coordinates'):
        build_banksy_matrix(b, **ok)
    b = a.copy()
    b.X = np.asarray(b.X).copy()
    b.X[0, 0] = np.inf
    with pytest.raises(ValueError, match='finite real numeric'):
        build_banksy_matrix(b, **ok)
    b = a.copy()
    b.var_names = ['g0', 'g0_nbr_0'] + list(a.var_names[2:])
    with pytest.raises(ValueError, match='collide'):
        build_banksy_matrix(b, **ok)
    with pytest.raises(TypeError, match='AnnData or sctidy_object'):
        build_banksy_matrix(a.X, **ok)
    with pytest.raises(TypeError):
        build_banksy_matrix(a, 'X', coordinate_key='spatial', lambda_value=0.2)  # keyword-only
    with pytest.raises(TypeError):
        build_banksy_matrix(a, source='X', coordinate_key='spatial')  # lambda_value is required
    np.testing.assert_array_equal(a.X, before.X)
    pd.testing.assert_frame_equal(a.obs, before.obs)
    pd.testing.assert_frame_equal(a.var, before.var)
    np.testing.assert_array_equal(a.obsm['spatial'], before.obsm['spatial'])
    assert not a.uns


@pytest.mark.skipif(importlib.util.find_spec('scanpy') is None, reason='scanpy not installed')
def test_chains_into_existing_pca_neighbors_and_leiden():
    from sctidy.pp.dimensionality import build_neighbors, run_pca
    from sctidy.clustering.graph_clusters import find_clusters
    from sctidy.annotation.label_transfer import transfer_cell_labels
    a = _adata()
    b = build_banksy_matrix(a, source='X', coordinate_key='spatial', lambda_value=0.8,
                            n_neighbors=10)
    b = run_pca(b, source='X', n_comps=10, random_seed=0)
    b = build_neighbors(b, route='scanpy', reduction='pca', n_neighbors=15, random_seed=0)
    b = find_clusters(b, route='scanpy', resolutions=0.5, cluster_prefix='banksy')
    column = 'banksy_scanpy_leiden_res_0_5'
    labelled = transfer_cell_labels(a, b, columns=[column])
    assert list(labelled.obs_names) == list(a.obs_names) and column not in a.obs
    assert labelled.obs[column].notna().all()
    assert [s for s in get_history(b)['function']] == [
        'build_banksy_matrix', 'run_pca', 'build_neighbors', 'find_clusters']
