"""Analytical and synthetic checks, not independent biological validation."""
import copy
import numpy as np
import pandas as pd
import pytest
import anndata as ad
from scipy import sparse
from scipy.stats import gamma, poisson, hypergeom
from sctidy.qc.ambient_rna import (
    auto_estimate_ambient_contamination as auto,
    estimate_ambient_profile,
    correct_ambient_counts,
    _gamma_parameters,
    _ambient_mixture,
)
from sctidy._r.stats import p_adjust_bh


def synthetic(rhos=(.05,), zero=False):
    rng = np.random.default_rng(61)
    arrays, caps, clusters, ids = [], [], [], []
    for ci, rho in enumerate(rhos):
        c = str(ci)
        # Exact profile: marker probabilities .001; background .996; absent 0.
        empty = np.zeros((1000, 6), dtype=int)
        empty[:4, :4] = np.eye(4, dtype=int)
        empty[:, 4] = 1
        empty[:4, 4] = 0
        arrays.append(empty); caps += [c]*1000; clusters += ['empty']*1000
        ids += [f'{c}:e{i}' for i in range(1000)]
        for j in range(4):
            # Fixed endogenous total plus Poisson ambient, count total ~1000.
            x = rng.poisson(rho*1000*np.array([.001]*4+[.996, 0]), (100, 6))
            x[:, j] += int((1-rho)*1000)
            if zero: x[:] = 0
            arrays.append(x); caps += [c]*100; clusters += [str(j)]*100
            ids += [f'{c}:k{j}:{i}' for i in range(100)]
    raw = ad.AnnData(sparse.csr_matrix(np.vstack(arrays)),
        obs=pd.DataFrame({'capture': caps, 'cluster': clusters}, index=ids),
        var=pd.DataFrame(index=['m0','m1','m2','m3','bg','zero']))
    cells = raw[raw.obs.cluster != 'empty'].copy()
    profile = estimate_ambient_profile(raw, source='X', counts_source=True,
        capture_column='capture', raw_unfiltered=True, called_cells=cells.obs_names,
        soup_range=(0, 2))
    return raw, cells, profile


def fit(cells, profile, **kw):
    args = dict(source='X', counts_source=True, capture_column='capture',
        cluster_column='cluster', tfidf_min=.4, soup_quantile=0)
    args.update(kw)
    return auto(cells, profile=profile, **args)


def test_analytical_gamma_poisson():
    sh, rt = _gamma_parameters(.05, .1)
    assert (sh-1)/rt == pytest.approx(.05)
    assert np.sqrt(sh)/rt == pytest.approx(.1)
    mode, low, high, shapes, rates = _ambient_mixture([7], [100], .05, .1, .8, .95)
    assert shapes[0] == sh+7 and rates[0] == rt+100
    assert mode == pytest.approx((sh+6)/(rt+100), abs=1e-7)
    mass = gamma.cdf(.8, sh+7, scale=1/(rt+100))
    np.testing.assert_allclose([low, high], gamma.ppf(np.array([.025,.975])*mass,
        sh+7, scale=1/(rt+100)), atol=1e-10)
    # Likelihood ratios agree with analytical Poisson*Gamma conjugacy.
    x, y = .07, .13
    ratio = (poisson.pmf(7,100*x)*gamma.pdf(x,sh,scale=1/rt) /
             (poisson.pmf(7,100*y)*gamma.pdf(y,sh,scale=1/rt)))
    assert ratio == pytest.approx(gamma.pdf(x,sh+7,scale=1/(rt+100))/
                                  gamma.pdf(y,sh+7,scale=1/(rt+100)))
    mode, low, high, _, _ = _ambient_mixture([0], [100], 0, .1, .8, .95)
    assert mode == 0 and 0 < low < high


def test_recovery_direction_correction_and_nonmutation():
    raw, c, p = synthetic((.05,.2))
    before = c.X.copy(); old = copy.deepcopy(p)
    state = np.random.get_state()
    r = fit(c,p)
    assert r['estimates'].supported.all()
    np.testing.assert_allclose(r['estimates'].rho, [.05,.2], atol=.035)
    assert r['estimates'].loc['0','rho'] < r['estimates'].loc['1','rho']
    assert (r['estimates'].rho_low < r['estimates'].rho_high).all()
    e = r['evidence']; m = r['markers'].query('selected')
    for row in m.itertuples():
        own = e[(e.capture == row.capture)&(e.gene_id == row.gene_id)&(e.cluster == row.cluster)]
        assert not own.eligible.any() and set(own.reason) == {'own_marker_cluster'}
    out = correct_ambient_counts(c,profile=p,contamination=r,source='X',
        counts_source=True,capture_column='capture',cluster_column='cluster')
    corrected = out['corrected_counts']
    assert (corrected.data >= 0).all()
    assert (corrected-before).max() <= 1e-10
    assert corrected[:,5].nnz == 0
    d = out['capture_diagnostics']
    np.testing.assert_allclose(d.target_removed, d.actual_removed+d.unallocated, atol=1e-8)
    assert (d.unallocated >= -1e-8).all()
    assert (before != c.X).nnz == 0
    pd.testing.assert_frame_equal(p['profile'],old['profile'])
    np.testing.assert_equal(state[1],np.random.get_state()[1])
    assert raw.n_obs == 2800


def test_hand_tfidf_and_poisson_source_expressions():
    _, c, p = synthetic()
    r = fit(c,p)
    x = c.X.toarray(); labels = c.obs.cluster.to_numpy()
    for row in r['markers'].itertuples():
        j = c.var_names.get_loc(row.gene_id); detected = x[:,j] > .9
        inside = labels == row.cluster
        tf = detected[inside].mean(); total = detected.sum()
        assert row.tfidf == pytest.approx(tf*np.log(len(c)/total))
        assert row.global_frequency == pytest.approx(total/len(c))
        rawp = hypergeom.sf((x[inside] > .9).sum(axis=0)-1,len(c),
                           (x > .9).sum(axis=0),inside.sum())
        assert row.fdr == pytest.approx(p_adjust_bh(rawp)[j])
    for row in r['evidence'].itertuples():
        j = c.var_names.get_loc(row.gene_id); inside = labels == row.cluster
        q = p_adjust_bh(poisson.sf(x[:,j]-1,x.sum(axis=1)*p['profile'].loc[row.gene_id,'0']*.8))
        assert row.min_cell_fdr == pytest.approx(q[inside].min())
        assert row.expected == pytest.approx(x[inside].sum()*.001)


def test_capture_isolation_and_axis_reordering():
    _, c, p = synthetic((.05,.2))
    both = fit(c,p)
    one = fit(c[c.obs.capture == '0'].copy(),p)
    pd.testing.assert_frame_equal(both['estimates'].loc[['0']],one['estimates'])
    reverse = fit(c[::-1,::-1].copy(),p)
    pd.testing.assert_frame_equal(both['estimates'],reverse['estimates'])
    for key in ['markers','evidence']:
        pd.testing.assert_frame_equal(both[key],reverse[key])


def test_unsupported_zero_and_true_zero():
    _, c, p = synthetic(zero=True)
    r = fit(c,p)
    assert r['estimates'].loc['0','status'] == 'zero_counts'
    assert np.isnan(r['estimates'].loc['0','rho'])
    with pytest.raises(ValueError,match='unavailable'):
        correct_ambient_counts(c,profile=p,contamination=r,source='X',
            counts_source=True,capture_column='capture')
    _, c, p = synthetic((0.,))
    r = fit(c,p,prior_rho=0)
    assert r['estimates'].loc['0','rho'] == 0
    assert r['estimates'].loc['0','supported']
    for kw, status in [({'tfidf_min':100},'no_markers'),
                       ({'min_expected':1e8},'no_valid_evidence'),
                       ({'min_evidence':100},'insufficient_evidence')]:
        r = fit(c,p,**kw)
        assert r['estimates'].loc['0','status'] == status
        assert r['estimates'].rho.isna().all()
    c.obs['cluster'] = '0'
    assert fit(c,p)['estimates'].loc['0','status'] == 'insufficient_clusters'


@pytest.mark.parametrize('kw', [dict(tfidf_min=-1),dict(tfidf_min=True),
    dict(expression_cut=-1),dict(prior_rho=-1),dict(prior_sd=0),dict(prior_sd=np.nan),
    dict(soup_quantile=1.1),dict(marker_fdr_cutoff=0),dict(rho_fdr_cutoff=False),
    dict(maximum_contamination=1),dict(credible_level=1),dict(max_markers=0),
    dict(max_markers=1.2),dict(min_cluster_cells=0),dict(min_evidence=True),
    dict(min_expected=0),dict(max_dense_bytes=False),dict(cluster_column='capture')])
def test_options(kw):
    _, c, p = synthetic()
    with pytest.raises(ValueError): fit(c,p,**kw)


@pytest.mark.parametrize('mode', ['numeric','na','missing','duplicate_cell',
    'duplicate_gene','counts','capture','genes','profile','noncounts'])
def test_provenance_labels_and_mismatch(mode):
    _, c, p = synthetic()
    if mode == 'numeric': c.obs['cluster'] = 0
    if mode == 'na': c.obs.iloc[0,1] = None
    if mode == 'missing': c.obs.drop(columns='cluster',inplace=True)
    if mode == 'duplicate_cell': c.obs_names = ['dup']*len(c)
    if mode == 'duplicate_gene': c.var_names = ['dup']*c.n_vars
    if mode == 'counts': c.X.data[0] += 1
    if mode == 'capture': c.obs.iloc[0,0] = 'absent'
    if mode == 'genes': c = c[:,:-1].copy()
    if mode == 'profile': p['profile'].columns = ['different']
    if mode == 'noncounts': c.uns['sctidy'] = {'sources':{'X':{'kind':'normalized'}}}
    with pytest.raises(ValueError): fit(c,p)


def test_equal_weight_mixture_analytic_cdf():
    from scipy.optimize import brentq
    observed, expected = np.array([0, 4, 40]), np.array([100., 60., 200.])
    mode, lo, hi, shapes, rates = _ambient_mixture(observed,expected,.05,.1,.8,.9)
    def cdf(t):
        return gamma.cdf(t,shapes,scale=1/rates).sum()/gamma.cdf(.8,shapes,scale=1/rates).sum()
    assert cdf(lo) == pytest.approx(.05)
    assert cdf(hi) == pytest.approx(.95)
    grid = np.linspace(0,.8,10001)
    values = sum(gamma.pdf(grid,sh,scale=1/rt) for sh,rt in zip(shapes,rates))
    assert mode == pytest.approx(grid[np.argmax(values)],abs=.0001)


def test_endogenous_poisson_exclusion_and_strict_quantile():
    raw,c,p = synthetic()
    # Add a second endogenous marker population for m0; regenerate raw proof.
    changed = raw.X.tolil()
    changed[(raw.obs.cluster == '1').to_numpy(),0] = 100
    raw.X = changed.tocsr()
    c = raw[raw.obs.cluster != 'empty'].copy()
    p = estimate_ambient_profile(raw,source='X',counts_source=True,capture_column='capture',
        raw_unfiltered=True,called_cells=c.obs_names,soup_range=(0,2))
    r = fit(c,p,tfidf_min=.1)
    e = r['evidence'].query("gene_id == 'm0'")
    assert not e.query("cluster in ['0','1']").eligible.any()
    assert 'endogenous_evidence' in set(e.reason)
    # The soup-quantile filter is strict, as black-box SoupX 1.6.2 behaves (it
    # drops a gene whose soup fraction equals the quantile; see docs/AMBIENT_RNA.md).
    # At quantile 1 no probability is strictly greater than maximum.
    assert fit(c,p,soup_quantile=1)['estimates'].loc['0','status'] == 'no_markers'
    assert r['markers'].selected.dtype == bool and r['evidence'].eligible.dtype == bool


def test_memory_preflight(monkeypatch):
    _, c, p = synthetic()
    def forbidden(*args, **kw):
        raise AssertionError('dense operation before memory preflight')
    monkeypatch.setattr(sparse.csr_matrix,'toarray',forbidden)
    with pytest.raises(MemoryError): fit(c,p,max_dense_bytes=1)


def test_sources_and_exact_correction_subset():
    _, c, p = synthetic((.05,.2))
    r = fit(c,p)
    c.layers['counts'] = c.X.copy()
    pd.testing.assert_frame_equal(fit(c,p,source='layer:counts')['estimates'],r['estimates'])
    c.raw = c.copy(); small = c[:,:2].copy()
    pd.testing.assert_frame_equal(fit(small,p,source='raw')['estimates'],r['estimates'])
    sub = c[c.obs.capture == '0'].copy()
    # The full result is intentionally not accepted for a capture subset.
    with pytest.raises(ValueError,match='capture IDs'):
        correct_ambient_counts(sub,profile=p,contamination=r,source='X',
            counts_source=True,capture_column='capture')
    subset = {'estimates':r['estimates'].loc[['0']].copy(),'profile':r['profile']}
    out = correct_ambient_counts(sub,profile=p,contamination=subset,source='X',
        counts_source=True,capture_column='capture')
    assert out['corrected_counts'].shape == sub.shape
