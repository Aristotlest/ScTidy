"""Independent synthetic references for general Gamma--Poisson fitting."""
import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from scipy.optimize._numdiff import approx_derivative
from scipy.stats import nbinom, poisson

from sctidy._kernels.sct_glmgampoi_model import fit_glmgampoi
from sctidy._kernels.sct_glmgampoi_design import _cr_objective_score, _mean_state
from tests import r_oracle_switch


def fixture():
    rng = np.random.default_rng(112)
    z = np.linspace(-1, 1, 24)
    x = np.column_stack((np.ones(24), z, np.tile([0, 1, 1, 0], 6)))
    off = np.sin(z)*.2
    mu = np.exp(np.array([[1., .4, -.3], [2., -.2, .5]]) @ x.T+off)
    y = rng.negative_binomial(2, 2/(2+mu))
    return y, x, off


@pytest.mark.parametrize('alpha', [0., 1e-8, .2, 3.])
def test_matrix_likelihood_score_hessian_and_full_cr(alpha):
    y, x, off = fixture(); y = y[0]
    b = np.array([1., .4, -.3])
    ll, score, hess, mu = _mean_state(b, y, x, off, alpha)
    fd = approx_derivative(lambda v: np.array([_mean_state(v, y, x, off, alpha)[0]]), b).ravel()
    hd = approx_derivative(lambda v: _mean_state(v, y, x, off, alpha)[1], b)
    np.testing.assert_allclose(score, fd, rtol=2e-5, atol=2e-6)
    np.testing.assert_allclose(-hess, hd, rtol=2e-5, atol=2e-6)
    a = max(alpha, .02)
    out = _cr_objective_score(y, mu, x, a)
    w = mu/(1+a*mu)
    reference = nbinom.logpmf(y, 1/a, 1/(1+a*mu)).sum()
    reference -= np.sum(y*np.log(mu)-__import__('scipy').special.gammaln(y+1))
    reference -= .495*np.linalg.slogdet(x.T @ (w[:, None]*x))[1]
    assert out['objective'] == pytest.approx(reference, abs=2e-7)
    fd = approx_derivative(lambda v: np.array([_cr_objective_score(y, mu, x, v[0])['objective']]), [a]).item()
    assert out['score_alpha'] == pytest.approx(fd, rel=2e-5, abs=2e-6)
    p0 = _cr_objective_score(y, mu, x, 0.)
    expected = poisson.logpmf(y, mu).sum()-np.sum(y*np.log(mu)-__import__('scipy').special.gammaln(y+1))-.495*np.linalg.slogdet(x.T @ (mu[:, None]*x))[1]
    assert p0['objective'] == pytest.approx(expected, abs=2e-7)


def test_stages_reparameterization_permutations_and_nonmutation():
    y, x, off = fixture(); before = y.copy(), x.copy(), off.copy()
    f = fit_glmgampoi(y, x, offset=off, overdispersion_shrinkage=False)
    assert f['usable'].all()
    t = np.array([[1., .2, .1], [0., 2., .3], [0., 0., .7]])
    r = fit_glmgampoi(y, x @ t, offset=off, overdispersion_shrinkage=False)
    np.testing.assert_allclose(r['beta'] @ t.T, f['beta'], atol=1e-8)
    np.testing.assert_allclose(r['alpha'], f['alpha'], rtol=1e-8)
    cp = np.arange(24)[::-1]; gp = [1, 0]
    c = sparse.csc_matrix(y[gp][:, cp]); old = c.copy()
    r = fit_glmgampoi(c, x[cp], offset=off[cp], overdispersion_shrinkage=False)
    np.testing.assert_allclose(r['mu'][:, cp], f['mu'][gp], rtol=1e-8)
    np.testing.assert_array_equal(c.toarray(), old.toarray())
    for a, b in zip((y,x,off), before): np.testing.assert_array_equal(a,b)
    for j in range(2):
        raw = f['diagnostics'][j]['dispersion']
        ref = _cr_objective_score(y[j], f['initial_mu'][j], x, f['alpha'][j])
        assert raw['objective'] == pytest.approx(ref['objective'], abs=1e-9)
        assert np.max(abs(x.T @ ((y[j]-f['mu'][j])/(1+f['alpha'][j]*f['mu'][j])))) < 1e-6


def test_ids_size_factors_offsets_and_shrinkage_roles():
    y,x,o = fixture(); genes=['b','a']; cells=[f'c{i}' for i in range(24)]
    df=pd.DataFrame(y,index=genes,columns=cells); design=pd.DataFrame(x,index=cells,columns=['i','depth','binary'])
    sf=np.exp(o)
    f=fit_glmgampoi(df,design,offset=0.,size_factors=sf)
    r=fit_glmgampoi(y,x,offset=o)
    np.testing.assert_allclose(f['mu'],r['mu'])
    assert f['gene_ids'].tolist()==genes and f['cell_ids'].tolist()==cells
    assert f['residual_df']==21
    np.testing.assert_array_equal(f['alpha_for_mean'],f['shrinkage']['dispersion_trend'])
    assert f['shrinkage']['ql_disp_shrunken'].shape==(2,)
    with pytest.raises(ValueError,match='cell IDs'):
        fit_glmgampoi(df,design.iloc[::-1])
    for a in [False, 0., .3, np.array([.2,.5])]:
        s=fit_glmgampoi(y,x,overdispersion=a,overdispersion_shrinkage=False)
        assert s['usable'].all()
        np.testing.assert_array_equal(s['alpha'],np.broadcast_to(a,(2,)))


def test_boundaries_failures_and_invalid_inputs():
    x=np.column_stack([np.ones(8),np.linspace(-1,1,8)])
    f=fit_glmgampoi(np.array([[0]*8,[1]*8]),x,overdispersion_shrinkage=False)
    assert f['diagnostics'][0]['status']=='all_zero_unidentifiable'
    assert np.isnan(f['beta'][0]).all() and (f['mu'][0]==0).all()
    assert f['diagnostics'][1]['status']=='poisson_boundary'
    separated_x=np.column_stack([np.ones(12),np.repeat([0.,1.],6)])
    separated=fit_glmgampoi([[0]*6+[3]*6],separated_x,overdispersion=False,overdispersion_shrinkage=False)
    assert separated['diagnostics'][0]['status']=='separated_mean_boundary'
    assert not separated['usable'].any() and np.isnan(separated['beta']).all()
    for xx,match in [(np.ones((8,2)),'rank deficient'),(np.eye(8),'residual df'),(np.column_stack([np.ones(8),np.ones(8)+np.arange(8)*1e-12]),'near-collinear')]:
        with pytest.raises(ValueError,match=match):fit_glmgampoi([[1]*8],xx)
    for kw in [dict(size_factors=True),dict(size_factors=0),dict(overdispersion='global'),dict(overdispersion_shrinkage=1),dict(mean_max_iter=0),dict(offset=np.nan)]:
        with pytest.raises(ValueError):fit_glmgampoi([[1]*8],x,**kw)
    y,xx,o=fixture()
    f=fit_glmgampoi(y,xx,offset=o,mean_max_iter=1)
    assert not f['usable'].any()
    f=fit_glmgampoi(y,xx,offset=1000.)
    assert all(d['status']=='offset_numerical_range_failure' for d in f['diagnostics'])
    f=fit_glmgampoi(y,xx,dispersion_max_iter=1)
    assert not f['usable'].any()
    with pytest.raises(ValueError,match='unique coordinates'):
        fit_glmgampoi(sparse.coo_matrix(([1,2],([0,0],[0,0])),shape=(1,8)),x)


@pytest.mark.parametrize('name', ['intercept', 'depth', 'multi'])
@pytest.mark.parametrize('shrink', [False, True])
def test_pinned_R_118_frozen_stages(name, shrink):
    # External generated synthetic fixture: optional for ordinary installations.
    # Set SCT_GLMGAMPOI_ORACLE to the directory made by oracle.R.
    import os
    from pathlib import Path
    path = r_oracle_switch.oracle_dir('SCT_GLMGAMPOI_ORACLE')
    if not path:
        pytest.skip('explicit synthetic R glmGamPoi oracle directory not supplied')
    p = Path(path); suffix = 'shrink' if shrink else 'raw'
    pre = name+'_'+suffix; tight = name+'_tight_'+suffix
    def load(prefix, key):
        return np.loadtxt(p/(prefix+'_'+key+'.csv'), delimiter=',', ndmin=2)
    y, x = load(pre, 'counts'), load(pre, 'design')
    fit = fit_glmgampoi(y, x, offset=load(pre, 'offset').ravel(),
                       size_factors=load(pre, 'sf').ravel(),
                       overdispersion_shrinkage=shrink)
    assert fit['usable'].sum() == len(y) == 12
    np.testing.assert_allclose(fit['initial_alpha'], load(pre,'alpha0').ravel(), atol=1e-12, rtol=0)
    for key, ref in [('initial_beta','beta0'),('initial_mu','mu0'),('beta','beta'),('mu','mu')]:
        expected = load(tight, ref).reshape(fit[key].shape)
        np.testing.assert_array_equal(np.isfinite(fit[key]), np.isfinite(expected))
        np.testing.assert_allclose(fit[key], expected, rtol=3e-5, atol=3e-6)
    np.testing.assert_allclose(fit['alpha'], load(tight,'alpha').ravel(), rtol=3e-4, atol=3e-6)
    obj = [_cr_objective_score(y[j], load(pre,'mu0')[j], x, load(pre,'alpha').ravel()[j])['objective'] for j in range(len(y))]
    np.testing.assert_allclose(obj, load(pre,'objective').ravel(), rtol=0, atol=2e-7)
    if shrink:
        for key in ['dispersion_trend','ql_disp_estimate','ql_disp_trend','ql_disp_shrunken','ql_df0']:
            a = np.asarray(fit['shrinkage'][key]); b = load(tight,key).reshape(a.shape)
            np.testing.assert_array_equal(np.isfinite(a), np.isfinite(b))
            rt, at = (4e-4,5e-6) if key in ['dispersion_trend','ql_disp_estimate'] else (2e-3,2e-5)
            np.testing.assert_allclose(a,b,rtol=rt,atol=at)
