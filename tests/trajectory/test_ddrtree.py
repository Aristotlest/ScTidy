"""DDRTree objective and independent dense block-system checks (synthetic only)."""
import numpy as np
import pytest
from scipy import linalg, sparse
from scipy.sparse.csgraph import connected_components
from sctidy.trajectory.ddrtree import ddrtree, _tree, _update, _assign


def fixture(kind='branch'):
    rng = np.random.default_rng(71)
    t = np.linspace(0, 1, 30)
    if kind == 'line':
        coords = np.vstack([t, .2*t])
    else:
        coords = np.hstack([np.vstack([t, t*0]),
                            np.vstack([1+t, t]), np.vstack([1+t, -t])])
    mixing = rng.normal(size=(5, 2))
    x = mixing @ coords + rng.normal(scale=.008, size=(5, coords.shape[1]))
    return x - x.mean(axis=1, keepdims=True)


@pytest.mark.parametrize('kind', ['line', 'branch'])
@pytest.mark.parametrize('k', [None, 8])
def test_joint_fit_contract(kind, k):
    x = fixture(kind)
    before = x.copy()
    result = ddrtree(x, n_centers=k, max_iter=35, sigma=.08, lambda_value=3, tol=1e-6)
    w, z, y, r = [result[name] for name in ['W', 'Z', 'Y', 'R']]
    ncenter = x.shape[1] if k is None else k
    assert w.shape == (5, 2) and z.shape == (2, x.shape[1])
    assert y.shape == (2, ncenter) and r.shape == (x.shape[1], ncenter)
    np.testing.assert_allclose(w.T @ w, np.eye(2), atol=1e-12)
    np.testing.assert_allclose(r.sum(axis=1), 1, atol=1e-12)
    assert np.isfinite(z).all() and np.isfinite(y).all()
    history = result['objective_vals']
    assert np.all(np.diff(history) <= 1e-8 * np.maximum(1, np.abs(history[:-1])))
    assert history[-1] < history[0]
    assert result['n_iter'] == len(history)-1
    assert len(result['edges']) == ncenter-1
    assert connected_components(result['adjacency'], directed=False)[0] == 1
    np.testing.assert_array_equal(x, before)
    edges, lap, _ = _tree(y)
    np.testing.assert_array_equal(edges, result['edges'])
    # Evaluate the uncollapsed objective independently, with 0*log(0)=0.
    dist = np.sum((z.T[:, None, :] - y.T[None, :, :])**2, axis=2)
    entropy = np.sum(r[r > 0]*np.log(r[r > 0]))
    expected = (np.sum((x-w@z)**2) + 3*np.trace(y@lap@y.T) +
                10*(np.sum(r*dist) + .08*entropy))
    np.testing.assert_allclose(history[-1], expected, atol=1e-9)


def test_update_matches_independent_dense_schur_system():
    x = fixture('line')[:, :14]
    rng = np.random.default_rng(32)
    r = rng.uniform(.2, 1, size=(14, 5)); r /= r.sum(axis=1, keepdims=True)
    _, lap, _ = _tree(rng.normal(size=(2, 5)))
    lam, gamma = 2.3, 4.0
    w, z, y = _update(x, r, lap, 2, lam, gamma)
    a = np.diag(r.sum(axis=0)) + lam/gamma*lap
    # Direct N x N elimination, independent of production Woodbury update.
    h = (1+gamma)*np.eye(14) - gamma*r@linalg.solve(a, r.T)
    q = linalg.solve(h, np.eye(14), assume_a='pos')
    c = x@q
    np.testing.assert_allclose(w@w.T, linalg.eigh(c@x.T)[1][:, -2:]@linalg.eigh(c@x.T)[1][:, -2:].T, atol=1e-11)
    np.testing.assert_allclose(z, w.T@c, atol=1e-11)
    np.testing.assert_allclose((1+gamma)*z-gamma*y@r.T, w.T@x, atol=1e-11)
    np.testing.assert_allclose(y@a, z@r, atol=1e-11)


def test_duplicate_zero_length_edges_and_sparse_equivalence():
    edges, lap, _ = _tree(np.zeros((2, 4)))
    assert len(edges) == 3 and np.trace(lap) == 6
    x = fixture('line'); x[:, 1] = x[:, 0]
    a = ddrtree(x, n_centers=None, max_iter=4, sigma=.1)
    b = ddrtree(sparse.csr_matrix(x), n_centers=None, max_iter=4, sigma=.1)
    for key in ['W', 'Z', 'Y', 'R', 'objective_vals', 'edges']:
        np.testing.assert_allclose(a[key], b[key])
    assert connected_components(a['adjacency'], directed=False)[0] == 1


def test_seed_initial_centers_and_nonconvergence():
    x = fixture()
    a = ddrtree(x, n_centers=8, sigma=.1, max_iter=1, tol=1e-15)
    b = ddrtree(x, n_centers=8, sigma=.1, max_iter=1, tol=1e-15)
    np.testing.assert_array_equal(a['Z'], b['Z'])
    assert not a['converged'] and a['n_iter'] == 1
    initial = np.zeros((2, 8)); before = initial.copy()
    result = ddrtree(x, n_centers=8, initial_centers=initial, sigma=.2, max_iter=2)
    np.testing.assert_array_equal(initial, before)
    assert np.isfinite(result['Y']).all()


@pytest.mark.parametrize('kwargs', [dict(sigma=0), dict(gamma=-1), dict(lambda_value=0),
    dict(tol=np.nan), dict(max_iter=0), dict(n_centers=1), dict(n_centers=10000),
    dict(dimensions=6), dict(random_seed=True), dict(n_centers=2.5),
    dict(initial_centers=np.ones((1, 2)))])
def test_invalid_parameters(kwargs):
    with pytest.raises(ValueError):
        ddrtree(fixture('line'), **kwargs)


@pytest.mark.parametrize('x', [np.ones((3, 4)), np.ones((3, 4))*np.nan,
    np.zeros((1, 4)), np.array([[1j, 2], [3, 4]]), np.arange(5)])
def test_invalid_data(x):
    with pytest.raises(ValueError):
        ddrtree(x)


def test_assignment_stable_for_small_sigma():
    z = np.array([[100., -100.], [0., 1.]])
    r, cost = _assign(z, z, 1e-8)
    np.testing.assert_allclose(r, np.eye(2))
    assert cost == 0


@pytest.mark.parametrize('kind,leaves,branches', [('line', 2, 0), ('branch', 3, 1)])
def test_synthetic_topology_and_line_order(kind, leaves, branches):
    from scipy.stats import spearmanr
    result = ddrtree(fixture(kind), n_centers=15, sigma=.02, lambda_value=1,
                     gamma=10, max_iter=100, tol=1e-6)
    degrees = np.asarray(result['adjacency'].sum(axis=1)).ravel()
    assert np.sum(degrees == 1) == leaves
    assert np.sum(degrees > 2) == branches
    assert result['converged']
    if kind == 'line':
        assert abs(spearmanr(result['Z'][0], np.arange(30)).statistic) > .99
