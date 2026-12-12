"""Vendored DecontX (decontX-python 0.3.0) and remove_ambient_rna(method='decontx').

Synthetic data only. The simulator is the one of the upstream tests (tests/_sim.py of
decontX-python at commit 867e59d); tests/fixtures/decontx/sim_contamination.npy is the upstream
golden result (tests/golden/, same commit), produced by decontx() with seed 12345.
"""
import hashlib
import json
import warnings
from pathlib import Path

import anndata as ad
import numpy as np
import pytest
from scipy import sparse

import sctidy as st
from sctidy.core.tidy_dict import sctidy_dict
from sctidy.core.tidy_object import sctidy_object

ROOT = Path(__file__).resolve().parents[2]
VENDOR = ROOT / 'sctidy' / '_vendor' / 'decontx'
GOLDEN = ROOT / 'tests' / 'fixtures' / 'decontx' / 'sim_contamination.npy'
UPSTREAM_SEED = 12345


def simulate(n_cells=800, n_genes=1500, n_clusters=5, seed=0):
    """Upstream tests/_sim.py: native ~ Mult(phi_k), ambient ~ Mult(eta_k), eta_k the
    size-weighted mix of the other clusters. Returns (X, native, z, true_contamination)."""
    rng = np.random.default_rng(seed)
    z = rng.choice(n_clusters, n_cells, p=rng.dirichlet(np.full(n_clusters, 3.0)))
    phi = rng.dirichlet(np.full(n_genes, 0.05), size=n_clusters)
    w = np.bincount(z, minlength=n_clusters) / n_cells
    eta = np.array([np.delete(w, k) @ np.delete(phi, k, axis=0) for k in range(n_clusters)])
    eta /= eta.sum(1, keepdims=True)
    n_umi = rng.lognormal(np.log(2000), 0.5, n_cells).astype(int) + 200
    contam = rng.beta(2, 12, n_cells)
    native = np.zeros((n_cells, n_genes))
    total = np.zeros((n_cells, n_genes))
    for j in range(n_cells):
        n_nat = rng.binomial(n_umi[j], 1 - contam[j])
        native[j] = rng.multinomial(n_nat, phi[z[j]])
        total[j] = native[j] + rng.multinomial(n_umi[j] - n_nat, eta[z[j]])
    keep = total.sum(0) > 0
    total, native = total[:, keep], native[:, keep]
    true_c = 1 - native.sum(1) / total.sum(1)
    return sparse.csr_matrix(total), sparse.csr_matrix(native), z, true_c


@pytest.fixture(scope='module')
def sim():
    return simulate()


def _object(X, z, name='S'):
    a = ad.AnnData(sparse.csr_matrix(X, dtype=np.float32))
    a.obs_names = [f'{name}_c{i}-1' for i in range(a.n_obs)]
    a.var_names = [f'G{i}' for i in range(a.n_vars)]
    a.layers['counts'] = a.X.copy()
    a.obs['cluster'] = np.asarray(z).astype(str)
    a.obs['sample_id'] = name
    a.uns['sctidy'] = {'sources': {'X': {'kind': 'counts'}, 'layer:counts': {'kind': 'counts'}},
                       'defaults': {'source': 'layer:counts'}, 'schema_version': '1.0'}
    return sctidy_object(a)


def test_provenance_files_match_the_manifest():
    manifest = json.loads((VENDOR / 'SOURCE_MANIFEST.json').read_text())
    assert manifest['version'] == '0.3.0' and manifest['license'] == 'MIT'
    assert manifest['commit'] == '867e59d12ea79015481369d8d35448537a30679e'
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()   # noqa: E731
    assert sha(VENDOR / 'LICENSE') == manifest['license_sha256']
    for name, digest in manifest['embedded_sha256'].items():
        assert sha(VENDOR / name) == digest, name
    assert sha(GOLDEN) == manifest['golden_sha256']['tests/golden/sim_contamination.npy']
    text = (VENDOR / 'LICENSE').read_text()
    assert 'Nicolas Ruffini' in text and 'Joshua D. Campbell' in text
    from sctidy._vendor import decontx
    assert decontx.__version__ == '0.3.0'


def test_vendored_model_reproduces_the_upstream_golden_result(sim):
    from sctidy._vendor.decontx import DecontXModel
    X, _, z, _ = sim
    labels = np.unique(z.astype(str), return_inverse=True)[1].ravel() + 1
    state = np.random.get_state()
    result = DecontXModel(verbose=False, seed=UPSTREAM_SEED).fit_transform(X, labels.astype(np.int32))
    assert np.array_equal(np.random.get_state()[1], state[1])          # no global reseeding
    golden = np.load(GOLDEN)
    # Upstream tolerance (test_regression_against_golden): max 2e-3, mean 2e-4.
    diff = np.abs(result['contamination'] - golden)
    assert diff.max() < 2e-3 and diff.mean() < 2e-4
    assert len(result['log_likelihood']) > 0
    native = sparse.csr_matrix((np.round(result['native_data']), X.indices, X.indptr), shape=X.shape)
    assert (native != result['decontaminated_counts']).nnz == 0       # native_data is the unrounded form


def test_remove_ambient_rna_decontx_matches_the_model_and_recovers_truth(sim):
    X, native, z, true_c = sim
    obj = _object(X, z)
    out = st.remove_ambient_rna(obj, method='decontx', cluster_column='cluster',
                                random_seed=UPSTREAM_SEED)
    assert type(out) is sctidy_object and out is not obj
    est = out.obs['ambient_contamination'].to_numpy()
    golden = np.load(GOLDEN)
    diff = np.abs(est - golden)
    assert diff.max() < 2e-3 and diff.mean() < 2e-4
    # Ground truth (upstream test_recovers_ground_truth thresholds).
    corrected = out.layers['counts']
    assert np.corrcoef(est, true_c)[0, 1] > 0.95
    assert abs(est.mean() - true_c.mean()) < 0.03
    assert (X - corrected).sum() / (X - native).sum() > 0.8
    assert corrected.multiply(native > 0).sum() / native.sum() > 0.9
    # Integer counts on the input pattern, never above the input, X replaced too.
    assert corrected.dtype == obj.layers['counts'].dtype
    assert (corrected != np.round(corrected)).nnz == 0 and (corrected > X).nnz == 0
    assert (out.adata.X != corrected).nnz == 0
    record = out.uns['sctidy']['ambient_rna']
    assert record['method'] == 'decontx' and record['raw'] is None and record['background'] == 'cells'
    assert record['clusters'] == 'cluster' and record['n_clusters'] == 5
    assert record['backend'] == 'decontX-python 0.3.0 (vendored)'
    assert record['contamination_mean'] == pytest.approx(est.mean())
    before = np.asarray(X.sum(axis=1)).ravel()
    frac = out.obs['ambient_removed_fraction'].to_numpy()
    assert np.average(frac, weights=before) == pytest.approx(record['removed_fraction'], rel=1e-9)
    assert 'ambient_rna' not in obj.uns['sctidy'] and 'ambient_contamination' not in obj.obs


def test_unrounded_counts_and_decontx_arguments(sim):
    X, _, z, _ = sim
    obj = _object(X, z)
    exact = st.remove_ambient_rna(obj, method='decontx', cluster_column='cluster',
                                  round_to_int=False)
    counts = exact.layers['counts']
    assert counts.dtype == np.float32 and (counts != np.round(counts)).nnz > 0
    rounded = st.remove_ambient_rna(obj, method='decontx', cluster_column='cluster')
    np.testing.assert_array_equal(exact.obs['ambient_contamination'], rounded.obs['ambient_contamination'])
    fixed = st.remove_ambient_rna(obj, method='decontx', cluster_column='cluster',
                                  decontx_arguments={'estimate_delta': False, 'max_iter': 5})
    record = fixed.uns['sctidy']['ambient_rna']
    assert record['delta'] == [10.0, 10.0] and record['max_iter'] == 5 and not record['estimate_delta']


def test_raw_droplets_give_a_fixed_background_and_allow_one_cluster(sim):
    X, _, z, _ = sim
    obj = _object(X, z)
    rng = np.random.default_rng(1)
    ambient = np.asarray(X.sum(axis=0)).ravel() / X.sum()
    empty = np.vstack([rng.multinomial(n, ambient) for n in rng.integers(1, 60, 500)])
    raw = ad.AnnData(sparse.csr_matrix(sparse.vstack([X, sparse.csr_matrix(empty)]), dtype=np.float32))
    raw.obs_names = list(obj.obs_names) + [f'E{i}-1' for i in range(len(empty))]
    raw.var_names = obj.var_names
    raw.layers['counts'] = raw.X.copy()
    raw.uns['sctidy'] = {'sources': {'layer:counts': {'kind': 'counts'}}, 'schema_version': '1.0'}
    out = st.remove_ambient_rna(obj, raw, method='decontx', cluster_column='cluster')
    record = out.uns['sctidy']['ambient_rna']
    assert record['background'] == 'raw droplets' and record['n_background_droplets'] == 500
    assert record['raw'] == 'object'
    without = st.remove_ambient_rna(obj, method='decontx', cluster_column='cluster')
    assert not np.array_equal(out.obs['ambient_contamination'], without.obs['ambient_contamination'])
    one = obj.copy()
    one.obs['cluster'] = 'all'
    single = st.remove_ambient_rna(one, raw, method='decontx', cluster_column='cluster')
    assert single.uns['sctidy']['ambient_rna']['n_clusters'] == 1
    with pytest.raises(ValueError, match='at least two clusters without raw'):
        st.remove_ambient_rna(one, method='decontx', cluster_column='cluster')


def test_raw_background_recovers_truth_when_cell_types_differ():
    """Real raw droplets carry the mean profile of all cells: simulate the soup as that mean,
    contaminate every cell with it and draw the empty droplets from it."""
    rng = np.random.default_rng(0)
    n_cells, n_genes, n_types = 600, 1500, 5
    z = rng.choice(n_types, n_cells)
    phi = rng.dirichlet(np.full(n_genes, 0.05), size=n_types)       # clearly distinct types
    soup = np.bincount(z, minlength=n_types) / n_cells @ phi
    n_umi = rng.lognormal(np.log(2000), 0.5, n_cells).astype(int) + 200
    contam = rng.beta(2, 12, n_cells)
    X = np.zeros((n_cells, n_genes))
    native = np.zeros_like(X)
    for j in range(n_cells):
        n_nat = rng.binomial(n_umi[j], 1 - contam[j])
        native[j] = rng.multinomial(n_nat, phi[z[j]])
        X[j] = native[j] + rng.multinomial(n_umi[j] - n_nat, soup)
    empty = np.vstack([rng.multinomial(n, soup) for n in rng.integers(1, 60, 1000)])
    keep = X.sum(0) > 0
    X, native, empty = X[:, keep], native[:, keep], empty[:, keep]
    true_c = 1 - native.sum(1) / X.sum(1)
    obj = _object(X, z)
    raw = ad.AnnData(sparse.csr_matrix(np.vstack([X, empty]), dtype=np.float32))
    raw.obs_names = list(obj.obs_names) + [f'E{i}-1' for i in range(len(empty))]
    raw.var_names = obj.var_names
    raw.layers['counts'] = raw.X.copy()
    raw.uns['sctidy'] = {'sources': {'layer:counts': {'kind': 'counts'}}, 'schema_version': '1.0'}
    out = st.remove_ambient_rna(obj, raw, method='decontx', cluster_column='cluster')
    est = out.obs['ambient_contamination'].to_numpy()
    assert abs(est.mean() - true_c.mean()) < 0.03                       # observed 0.009
    assert np.corrcoef(est, true_c)[0, 1] > 0.95                        # observed 0.998
    assert out.uns['sctidy']['ambient_rna']['background'] == 'raw droplets'


def test_dict_input_quick_clustering_and_dict_method(sim):
    X, _, z, _ = sim
    half = X.shape[0] // 2
    samples = sctidy_dict(A=_object(X[:half], z[:half], 'A'), B=_object(X[half:], z[half:], 'B'))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', UserWarning)
        out = st.remove_ambient_rna(samples, method='decontx')
        again = samples.remove_ambient_rna(method='decontx')
    assert type(out) is sctidy_dict and list(out) == ['A', 'B']
    for name in out:
        record = out[name].uns['sctidy']['ambient_rna']
        assert record['clusters'] == 'quick_clustering' and record['n_clusters'] >= 2
        assert 'n_pcs' in record and record['random_seed'] == 42
        np.testing.assert_array_equal(out[name].obs['ambient_contamination'],
                                      again[name].obs['ambient_contamination'])
    table = out.tidy_records('ambient_rna', keys=['method', 'contamination_mean'])
    assert list(table['method']) == ['decontx', 'decontx']


def test_method_options_are_checked(sim):
    X, _, z, _ = sim
    obj = _object(X[:200], z[:200])
    with pytest.raises(ValueError, match="method must be one of"):
        st.remove_ambient_rna(obj, method='cellbender')
    with pytest.raises(ValueError, match="method='soupx' needs the raw droplets"):
        st.remove_ambient_rna(obj)
    with pytest.raises(ValueError, match="contamination applies to method='soupx'"):
        st.remove_ambient_rna(obj, method='decontx', contamination=0.1)
    with pytest.raises(ValueError, match="estimate_arguments applies"):
        st.remove_ambient_rna(obj, method='decontx', estimate_arguments={'tfidf_min': 1.0})
    with pytest.raises(ValueError, match='soup_range applies'):
        st.remove_ambient_rna(obj, method='decontx', soup_range=(0, 50))
    with pytest.raises(ValueError, match="decontx_arguments applies to method='decontx'"):
        st.remove_ambient_rna(obj, obj, decontx_arguments={'max_iter': 5})
    with pytest.raises(ValueError, match='unknown keys'):
        st.remove_ambient_rna(obj, method='decontx', decontx_arguments={'seed': 1})
    with pytest.raises(ValueError, match='delta'):
        st.remove_ambient_rna(obj, method='decontx', decontx_arguments={'delta': (1.0, -1.0)})
    out = st.remove_ambient_rna(obj, method='decontx', cluster_column='cluster')
    with pytest.raises(ValueError, match='overwrite=True'):
        st.remove_ambient_rna(out, method='decontx', cluster_column='cluster')
    again = st.remove_ambient_rna(out, method='decontx', cluster_column='cluster', overwrite=True)
    assert 'ambient_contamination' in again.obs
