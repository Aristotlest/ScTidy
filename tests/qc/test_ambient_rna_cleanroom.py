"""Clean-room SoupX reimplementation: documented deviations and property tests.

DECISIONS numbers refer to docs/cleanroom/soupx/DECISIONS.md; every deviation
listed in docs/AMBIENT_RNA.md is asserted here."""
import copy

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from sctidy.qc import ambient_rna as m
from sctidy._r.stats import p_adjust_bh
from tests.qc.test_ambient_rna_auto import synthetic, fit


# --- DECISIONS 8: prior_rho is the MODE of the Gamma prior ------------------------------
def test_prior_is_parametrised_by_mode_not_mean():
    shape, rate = m._gamma_parameters(.05, .1)
    assert (shape - 1) / rate == pytest.approx(.05, abs=1e-14)       # mode
    assert shape / rate != pytest.approx(.05, abs=1e-3)               # mean differs
    assert shape == pytest.approx(1.64039, abs=1e-5) and rate == pytest.approx(12.8078, abs=1e-4)
    assert m._gamma_parameters(0, .1) == (1.0, pytest.approx(10.0))   # exponential prior


# --- DECISIONS 9: mode search on [0, rho_max], no 0.01 lower bound ----------------------
def test_mode_search_has_no_lower_bound_and_boundary_is_exact():
    mode, low, high, _, _ = m._ambient_mixture([0, 0], [500, 800], 0, .1, .8, .95)
    assert mode == 0.0 and 0 < low < high < .01
    mode, *_ = m._ambient_mixture([5000], [5000], .05, .1, .8, .95)
    assert mode == .8  # upper boundary returned exactly


# --- DECISIONS 10 (revised by black-box R): both marker filters strict ----------------
def test_tfidf_and_quantile_filters_are_strict():
    # Revised DECISIONS 10 as settled by black-box R (docs/AMBIENT_RNA.md): SoupX
    # 1.6.2 drops a gene whose tf-idf equals tfidfMin and a gene whose soup
    # fraction equals the soupQuantile quantile (the help text says "at or above"
    # for the latter; R's behaviour is followed).
    _, c, p = synthetic()
    base = fit(c, p)
    top = base['markers'].query('selected').iloc[0]
    tied = fit(c, p, tfidf_min=float(top.tfidf))
    row = tied['markers'].set_index('gene_id').loc[top.gene_id]
    assert row.tfidf == top.tfidf and not bool(row.selected)      # tf-idf equality fails
    # Profile b = [.001]*4 (markers), .996, 0: any quantile in [.2, .8] equals .001 exactly.
    assert np.quantile(p['profile']['0'].to_numpy(), .5) == .001
    for q in (.2, .5, .8):                                         # quantile equality fails
        assert fit(c, p, soup_quantile=q)['estimates'].loc['0', 'status'] == 'no_markers'
    assert fit(c, p, soup_quantile=.19)['markers'].selected.sum() == 4
    assert fit(c, p, soup_quantile=1)['estimates'].loc['0', 'status'] == 'no_markers'


# --- maxMarkers: cap on the markers used for estimation, by tf-idf rank ------------------
def test_max_markers_caps_selection_by_rank_not_the_marker_table():
    # Black-box R probe (docs/AMBIENT_RNA.md): R's fit$markersUsed lists every gene
    # with tf-idf > tfidfMin, independent of maxMarkers and soupQuantile, while the
    # estimate changes with maxMarkers.  scTidy reports the same full table and
    # flags the capped, quantile-filtered subset with ``selected``.
    _, c, p = synthetic()
    full = fit(c, p, tfidf_min=.1)
    capped = fit(c, p, tfidf_min=.1, max_markers=2)
    assert len(capped['markers']) == len(full['markers'])
    assert capped['markers'].selected.sum() == 2
    first = full['markers'].query('selected').sort_values('rank').gene_id.head(2).tolist()
    assert capped['markers'].query('selected').gene_id.tolist() == first
    assert capped['estimates'].loc['0', 'n_markers'] == 2


# --- DECISIONS 11: own marker cluster never contributes evidence ------------------------
def test_own_marker_cluster_excluded():
    _, c, p = synthetic((.05, .2))
    r = fit(c, p)
    ev = r['evidence']
    own = r['markers'].query('selected')[['capture', 'gene_id', 'cluster']]
    merged = ev.merge(own, on=['capture', 'gene_id', 'cluster'])
    assert len(merged) == len(own) and (merged.reason == 'own_marker_cluster').all()
    assert not merged.eligible.any()


# --- called_cells are excluded from the ambient pool (estimateSoup does not) -------------
def test_called_cells_are_excluded_from_profile_pool():
    x = np.array([[3, 1], [1, 3], [8, 0], [0, 8]], dtype=float)
    raw = ad.AnnData(sparse.csr_matrix(x),
                     obs=pd.DataFrame({'capture': ['A'] * 4}, index=['e1', 'e2', 'c1', 'c2']),
                     var=pd.DataFrame(index=['g1', 'g2']))
    kw = dict(source='X', capture_column='capture', raw_unfiltered=True, counts_source=True)
    pooled = m.estimate_ambient_profile(raw, **kw)
    excluded = m.estimate_ambient_profile(raw, called_cells=['c1'], **kw)
    np.testing.assert_allclose(pooled['profile']['A'], [.5, .5])
    np.testing.assert_allclose(excluded['profile']['A'], [4 / 16, 12 / 16])
    assert excluded['counters'].loc['A', 'n_excluded_called'] == 1
    assert excluded['counters'].loc['A', 'n_droplets'] == 3
    assert pooled['counters'].loc['A', 'n_excluded_called'] == 0


# --- alloc: removal without positive-weight capacity is unallocated ----------------------
def test_unsupported_removal_is_unallocated_not_redistributed():
    x, rem = m._alloc(5.0, [1.0, 10.0], [1.0, 0.0])
    np.testing.assert_array_equal(x, [1.0, 0.0])   # zero-profile gene absorbs nothing
    assert rem == 4.0
    x, rem = m._alloc(3.0, [0.0, 4.0], [0.0, 0.0])
    np.testing.assert_array_equal(x, [0.0, 0.0])
    assert rem == 3.0


# --- DECISIONS 6: low_support is a documented module constant ---------------------------
def test_low_support_constant():
    _, c, p = synthetic()
    r = fit(c, p)
    assert m.LOW_SUPPORT_EVIDENCE == 10
    est = r['estimates']
    assert (est.low_support == (est.n_evidence < m.LOW_SUPPORT_EVIDENCE)).all()


# --- DECISIONS 13: rounding uses a local generator in CSR order -------------------------
def test_rounding_uses_local_generator_in_csr_order():
    _, c, p = synthetic()
    base = m.correct_ambient_counts(c, profile=p, contamination=.1, source='X',
                                    counts_source=True, capture_column='capture')['corrected_counts']
    out = m.correct_ambient_counts(c, profile=p, contamination=.1, source='X',
                                   counts_source=True, capture_column='capture', round_to_int=True,
                                   random_seed=3)['corrected_counts']
    v = base.data
    expect = np.floor(v) + (np.random.default_rng(3).random(v.size) < v - np.floor(v))
    ref = sparse.csr_matrix((expect, base.indices, base.indptr), shape=base.shape)
    ref.eliminate_zeros()
    assert (ref != out).nnz == 0


# --- SPEC 3.3 property tests -------------------------------------------------------------
def _random_case(seed):
    rng = np.random.default_rng(seed)
    n_genes = 12
    blocks, caps, clusters, ids = [], [], [], []
    for cap in ['a', 'b']:
        empty = rng.poisson(.3, (60, n_genes))
        cells = rng.poisson(rng.gamma(.6, 6, (1, n_genes)), (25, n_genes))
        cells[:, -1] = 0 if seed % 2 else cells[:, -1]
        blocks += [empty, cells]
        caps += [cap] * 85
        clusters += ['empty'] * 60 + list(rng.choice(['x', 'y', 'z'], 25))
        ids += [f'{cap}e{i}' for i in range(60)] + [f'{cap}c{i}' for i in range(25)]
    raw = ad.AnnData(sparse.csr_matrix(np.vstack(blocks).astype(float)),
                     obs=pd.DataFrame({'capture': caps, 'cluster': clusters}, index=ids),
                     var=pd.DataFrame(index=[f'g{i}' for i in range(n_genes)]))
    cells = raw[raw.obs.cluster.to_numpy() != 'empty'].copy()
    prof = m.estimate_ambient_profile(raw, source='X', capture_column='capture', raw_unfiltered=True,
                                      counts_source=True, called_cells=cells.obs_names,
                                      soup_range=(0, 20))
    rho = pd.Series(rng.uniform(0, .45, cells.n_obs), index=cells.obs_names)
    return cells, prof, rho


def _correct(cells, prof, rho, key):
    return m.correct_ambient_counts(cells, profile=prof, contamination=rho, source='X',
                                    capture_column='capture', counts_source=True, cluster_column=key)


@pytest.mark.parametrize('seed', range(6))
@pytest.mark.parametrize('key', [None, 'cluster'])
def test_correction_properties(seed, key):
    cells, prof, rho = _random_case(seed)
    before = cells.X.copy(); prof_before = copy.deepcopy(prof)
    state = np.random.get_state()
    out = _correct(cells, prof, rho, key)
    x = out['corrected_counts'].toarray(); n = cells.X.toarray()
    assert (x >= 0).all() and (x <= n + 1e-12).all() and (x[n == 0] == 0).all()
    d = out['capture_diagnostics']
    np.testing.assert_allclose(d.target_removed, d.unrounded_removed + d.unallocated, atol=1e-8)
    assert (d.unallocated >= -1e-8).all()
    # permutation invariance
    perm_c = np.random.default_rng(seed + 100).permutation(cells.n_obs)
    perm_g = np.random.default_rng(seed + 200).permutation(cells.n_vars)
    pc = cells[perm_c][:, perm_g].copy()
    po = _correct(pc, prof, rho.iloc[perm_c], key)['corrected_counts'].toarray()
    back = np.empty_like(po); back[np.ix_(perm_c, perm_g)] = po
    np.testing.assert_allclose(back, x, atol=1e-10)
    # rho = 0 identity
    np.testing.assert_array_equal(_correct(cells, prof, 0.0, key)['corrected_counts'].toarray(), n)
    # per-capture independence
    sub_rows = cells.obs.capture.to_numpy() == 'a'
    sub = cells[sub_rows].copy()
    so = _correct(sub, prof, rho[sub_rows], key)['corrected_counts'].toarray()
    np.testing.assert_allclose(so, x[sub_rows], atol=1e-12)
    # inputs and global RNG untouched
    assert (cells.X != before).nnz == 0
    pd.testing.assert_frame_equal(prof['profile'], prof_before['profile'])
    pd.testing.assert_frame_equal(prof['raw_membership'], prof_before['raw_membership'])
    np.testing.assert_array_equal(state[1], np.random.get_state()[1])


@pytest.mark.parametrize('seed', range(20))
def test_alloc_properties(seed):
    rng = np.random.default_rng(seed)
    k = rng.integers(1, 8)
    limits = rng.integers(0, 6, k).astype(float)
    weights = rng.choice([0, .1, .5, 1, 2], k)
    target = float(rng.uniform(0, limits.sum() + 2))
    x, rem = m._alloc(target, limits, weights)
    assert np.isfinite(x).all() and (x >= 0).all() and (x <= limits).all()
    assert x.sum() + rem == pytest.approx(target, abs=1e-12) and rem >= 0
    assert (x[weights == 0] == 0).all()
    active = (weights > 0) & (limits > 0)
    if rem == 0 and active.any():
        free = active & (x < limits - 1e-12)
        if free.sum() > 1:  # proportional to weight among unsaturated buckets
            ratio = x[free] / weights[free]
            assert np.allclose(ratio, ratio[0])


def test_bh_matches_r_reference_values():
    # Reference from R: p.adjust(c(.01,.04,.03,.2,.5), 'BH') -> .05 .0666667 .0666667 .25 .5
    np.testing.assert_allclose(p_adjust_bh([.01, .04, .03, .2, .5]),
                               [.05, 1 / 15, 1 / 15, .25, .5], rtol=1e-12)
