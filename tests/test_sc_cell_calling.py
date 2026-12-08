"""Synthetic-only scientific and input-contract checks."""
from itertools import product
import math

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from sctidy.sc_cell_calling import (call_droplet_cells, select_droplet_cells,
                             _good_turing, _monte_carlo, _log_likelihood)
from sctidy._r_stats import p_adjust_bh
from sctidy.sc_tidy_object import sctidy_object


def fixture():
    # Ambient pooled counts [1, 2, 4, 8], plus one globally silent feature.
    x = np.array([[1, 0, 0, 0, 0], [0, 2, 0, 0, 0],
                  [0, 0, 4, 0, 0], [0, 0, 0, 4, 0], [0, 0, 0, 4, 0],
                  [0, 0, 0, 0, 0], [18, 0, 0, 0, 0], [1, 3, 5, 11, 0]])
    a = ad.AnnData(x, obs=pd.DataFrame({'capture': pd.Categorical(['A'] * len(x)),
                                       'keep_na': pd.array([pd.NA] * len(x), dtype='Int64')},
                                      index=[f'b{i}' for i in range(len(x))]),
                   var=pd.DataFrame(index=[f'g{i}' for i in range(x.shape[1])]))
    a.uns['original'] = {'a': [1, 2]}
    return a


def call(a, **kwargs):
    options = dict(raw_droplets=True, source='X', library_column='capture', lower=4,
                   n_iter=1999, random_seed=781, batch_size=37)
    options.update(kwargs)
    return call_droplet_cells(a, **options)


def test_dense_sparse_seed_and_no_mutation():
    a = fixture()
    before = a.copy()
    r = call(a)
    b = a.copy()
    b.X = sparse.csr_matrix(b.X)
    s = call(b)
    for key in r:
        pd.testing.assert_frame_equal(r[key], s[key])
    for key in r:
        pd.testing.assert_frame_equal(r[key], call(a)[key])
    np.testing.assert_array_equal(a.X, before.X)
    pd.testing.assert_frame_equal(a.obs, before.obs)
    pd.testing.assert_frame_equal(a.var, before.var)
    assert a.uns == before.uns
    stats = r['statistics']
    assert stats.loc['b5', 'Total'] == 0
    assert pd.isna(stats.loc['b5', 'p_value'])
    assert pd.isna(stats.loc['b5', 'Limited'])
    assert stats.loc['b6', 'p_value'] < .01
    assert r['ambient'].iloc[-1]['probability'] == 0
    assert r['ambient']['probability'].sum() == pytest.approx(1)
    assert r['parameters'].iloc[0]['pvalue_floor'] == 1 / 2000


def test_good_turing_mass_and_rejection():
    p = _good_turing(np.array([0, 1, 2, 4, 8]))
    assert p[0] == pytest.approx(1 / 15)
    assert p.sum() == pytest.approx(1)
    assert (p > 0).all()
    # Independent closed form for r=[1,2,3,4], all frequencies 1:
    # All spacing widths are 2, hence Z=1 and slope=0; adjusted counts r+1.
    expected = np.array([2, 3, 4, 5]) / 14
    np.testing.assert_allclose(_good_turing([1, 2, 3, 4]), expected)
    np.testing.assert_allclose(_good_turing([0, 1, 2, 3, 4]), np.r_[.1, expected * .9])
    with pytest.raises(ValueError, match='no singleton'):
        _good_turing([0, 2, 4])
    with pytest.raises(ValueError, match='distinct positive'):
        _good_turing([2, 2])


def compositions(n, k):
    return np.array([x for x in product(range(n + 1), repeat=k) if sum(x) == n])


def test_exact_enumeration_likelihood_and_mc_oracle():
    n, p = 4, np.array([.2, .3, .5])
    vectors = compositions(n, len(p))
    # Independent factorial/product probabilities, not the implementation formula.
    masses = np.array([math.factorial(n) * math.prod(
        float(prob) ** int(v) / math.factorial(int(v)) for v, prob in zip(x, p))
                       for x in vectors])
    assert masses.sum() == pytest.approx(1)
    observed = np.array([_log_likelihood(sparse.csr_matrix(x[None]), np.log(p), n)
                         for x in vectors])
    np.testing.assert_allclose(np.exp(observed), masses)
    exact = np.array([masses[masses <= m + 1e-14].sum() for m in masses])
    estimate, limited = _monte_carlo(n, observed, p, 100000, 103, np.random.default_rng(88))
    np.testing.assert_allclose(estimate, exact, atol=.008, rtol=0)
    assert not limited.any()


def test_plus_one_limited_and_batch_bound():
    class Bounded:
        def __init__(self):
            self.sizes = []
        def multinomial(self, n, p, size):
            self.sizes.append(size)
            return np.tile([n, 0], (size, 1))
    rng = Bounded()
    p, limited = _monte_carlo(4, np.array([-100.]), np.array([.5, .5]), 31, 7, rng)
    assert p[0] == 1 / 32 and limited[0]
    assert sum(rng.sizes) == 31 and max(rng.sizes) <= 7


def test_bh_retain_oracle_and_ambient_diagnostic():
    # BH oracle: manually calculated ranked adjusted values.
    np.testing.assert_allclose(p_adjust_bh([.04, .001, .03, .2]), [.053333333333, .004, .053333333333, .2])
    r = call(fixture(), retain=20, test_ambient=True)
    s = r['statistics']
    assert s.loc['b7', 'Retained']  # inclusive boundary follows actual upstream source.
    assert s.loc['b7', 'fdr'] == 0
    assert s.loc['b7', 'p_value'] > 0
    assert s.loc['b6', 'fdr'] == pytest.approx(s.loc['b6', 'p_value'])
    assert s.loc['b0', 'Tested']
    assert pd.isna(s.loc['b0', 'fdr'])
    mask = select_droplet_cells(r, fdr_cutoff=.01)
    assert mask.loc['b7'] and not mask.loc['b0']
    assert mask.dtype == bool


def test_per_library_isolation_and_metadata():
    a = fixture()
    b = fixture()
    b.obs_names = 'other_' + b.obs_names
    b.obs['capture'] = 'B'
    b.X[-1] = [2, 1, 2, 15, 0]
    joint = ad.concat([b, a])
    result = call(joint)
    alone = call(a)
    pd.testing.assert_frame_equal(result['statistics'].loc[a.obs_names], alone['statistics'],
                                  check_categorical=False, check_dtype=False)
    for key in ['ambient', 'support', 'parameters']:
        pd.testing.assert_frame_equal(result[key].query('library == "A"').reset_index(drop=True),
                                      alone[key].reset_index(drop=True))
    reordered = call(joint[::-1].copy())
    pd.testing.assert_frame_equal(result['statistics'].sort_index(),
                                  reordered['statistics'].sort_index())


def test_raw_separate_axis_layers_and_wrapper():
    a = fixture()
    a.raw = a.copy()
    a = a[:, ['g1', 'g2']].copy()
    r = call(a, source='raw')
    assert r['ambient'].feature_id.tolist() == [f'g{i}' for i in range(5)]
    np.testing.assert_array_equal(r['statistics']['Total'], np.asarray(a.raw.X.sum(axis=1)).ravel())
    wrapped = sctidy_object(a)
    rr = wrapped.call_droplet_cells(raw_droplets=True, source='raw', library_column='capture',
                                  lower=4, n_iter=1999, random_seed=781, batch_size=37)
    pd.testing.assert_frame_equal(r['statistics'], rr['statistics'])
    b = fixture()
    b.layers['counts'] = b.X.copy()
    b.X = np.log1p(b.X)
    call(b, source='layer:counts')
    with pytest.raises(ValueError, match='integers'):
        call(b)


def test_insufficient_ambient_and_active_unseen():
    # All droplets above lower: no ambient counts.
    a = fixture()[6:].copy()
    with pytest.raises(ValueError, match='ambient pool'):
        call(a)
    a = fixture()
    a.X[6, 4] = 1
    r = call(a)
    assert r['ambient'].iloc[-1]['probability'] == pytest.approx(1 / 15)
    a.X[0, 0] = 2
    with pytest.raises(ValueError, match='no singleton'):
        call(a)


@pytest.mark.parametrize('value', [-1., .5, np.nan, np.inf, float(2**63)])
def test_invalid_dense_counts(value):
    a = fixture()
    a.X = a.X.astype(float)
    a.X[0, 0] = value
    with pytest.raises(ValueError):
        call(a)


@pytest.mark.parametrize('fragments', [[-1., 2.], [.5, .5], [np.nan, 1.],
                                      [2**62, 2**62]])
def test_sparse_fragments_before_coalescing(fragments):
    a = fixture()
    a.X = sparse.coo_matrix((np.array(fragments), ([0, 0], [0, 0])), shape=a.shape).tocsr()
    # Construct noncanonical CSR explicitly: tocsr above would hide fragments.
    a.X = sparse.csr_matrix((np.array(fragments), np.array([0, 0]),
                             np.array([0, 2] + [2] * (a.n_obs - 1))), shape=a.shape)
    before = a.X.data.copy()
    with pytest.raises(ValueError):
        call(a)
    np.testing.assert_array_equal(a.X.data, before)


def test_sparse_valid_duplicates_and_no_densification(monkeypatch):
    a = fixture()
    x = sparse.csr_matrix(a.X)
    # Replace first stored 1 by two explicit entries 0 and 1.
    a.X = sparse.csr_matrix((np.r_[0, x.data], np.r_[0, x.indices],
                             np.r_[0, x.indptr[1:] + 1]), shape=x.shape)
    baseline = call(fixture())
    def forbidden(*args, **kwargs):
        raise AssertionError('raw matrix densification forbidden')
    monkeypatch.setattr(sparse.csr_matrix, 'toarray', forbidden)
    actual = call(a)
    pd.testing.assert_frame_equal(baseline['statistics'], actual['statistics'])


@pytest.mark.parametrize('options', [dict(raw_droplets=False), dict(null_model='DM'),
    dict(source='absent'), dict(library_column='absent'), dict(retain=4),
    dict(n_iter=True), dict(random_seed=-1), dict(batch_size=0), dict(test_ambient=1)])
def test_explicit_contract(options):
    with pytest.raises((ValueError, TypeError)):
        call(fixture(), **options)


@pytest.mark.parametrize('labels', [[None] * 8, [' '] * 8, list(range(8))])
def test_invalid_labels(labels):
    a = fixture()
    a.obs['capture'] = labels
    with pytest.raises(ValueError):
        call(a)


def test_ids_source_declaration_and_empty():
    a = fixture()
    a.obs_names = ['repeat'] * a.n_obs
    with pytest.raises(ValueError, match='unique'):
        call(a)
    a = fixture()
    a.uns['sctidy'] = {'sources': {'X': {'kind': 'logcounts'}}}
    with pytest.raises(ValueError, match='non-counts'):
        call(a)
    with pytest.raises(ValueError, match='nonempty'):
        call(fixture()[:0].copy())
