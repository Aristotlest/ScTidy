import numpy as np
import pytest

from sctidy._kernels.sct_glmgampoi_shrinkage import (
    _fit_variance_prior,
    _loc_median_fit,
    _overdispersion_shrinkage,
    _natural_design,
    _spline_objective,
    _posterior_ql,
    _prior_objective,
)


def test_intermediate_formula_and_alignment_are_deterministic():
    alpha = np.array([0.1, 0.2, 0.4, 0.8, 1.6])
    means = np.array([0.0, 1.0, 2.0, 5.0, 10.0])
    out1 = _overdispersion_shrinkage(alpha, means, 12, disp_trend=False,
                                     ql_disp_trend=False)
    out2 = _overdispersion_shrinkage(alpha[::-1], means[::-1], 12,
                                     disp_trend=False, ql_disp_trend=False)
    expected = (1 + means * alpha) / (1 + means * np.mean(alpha))
    np.testing.assert_allclose(out1["ql_disp_estimate"], expected)
    np.testing.assert_allclose(out1["ql_disp_estimate"], out2["ql_disp_estimate"][::-1])
    np.testing.assert_allclose(out1["ql_disp_shrunken"], out2["ql_disp_shrunken"][::-1])
    assert np.isfinite(out1["ql_df0"])


def test_local_median_is_gene_aligned_and_nonmutating():
    x = np.array([3., 1., 2., 4.]); y = np.array([30., 10., 20., 40.])
    x0, y0 = x.copy(), y.copy()
    got = _loc_median_fit(x, y, npoints=1)
    np.testing.assert_allclose(got, y)
    np.testing.assert_array_equal(x, x0); np.testing.assert_array_equal(y, y0)


def test_poisson_boundary_and_all_missing():
    poisson = _fit_variance_prior(np.ones(5), 7)
    assert poisson["status"] == "poisson_boundary"
    assert np.isinf(poisson["df0"])
    np.testing.assert_allclose(poisson["var_post"], 1)
    missing = _fit_variance_prior(np.full(3, np.nan), 7)
    assert missing["status"] == "all_missing"
    assert np.isnan(missing["df0"])


def test_insufficient_abundance_support_is_explicit():
    s2 = np.linspace(.5, 2, 8)
    cov = np.zeros(8)
    got = _fit_variance_prior(s2, 10, covariate=cov, abundance_trend=True)
    assert got["trend_status"] == "insufficient_support"
    assert np.isinf(got["df0"]) or np.isfinite(got["df0"])
    assert np.all(np.isfinite(got["var_post"]))


def test_raw_failure_and_zero_boundaries_are_not_silent():
    with pytest.raises(ValueError, match="nonnegative"):
        _overdispersion_shrinkage(np.array([-.1, .2]), np.ones(2), 5)
    with pytest.raises(ValueError, match="positive"):
        _fit_variance_prior(np.array([.5, 1.]), np.array([0., 2.]))
    got = _overdispersion_shrinkage(np.array([0., 0., 0.]), np.ones(3), 5,
                                    disp_trend=False, ql_disp_trend=False)
    np.testing.assert_allclose(got["ql_disp_estimate"], 1.)


def test_outlier_does_not_change_global_trend_contract_or_mutate():
    alpha = np.array([.1, .1, .1, .1, 100.])
    means = np.ones(5)
    original = alpha.copy()
    out = _overdispersion_shrinkage(alpha, means, 10, disp_trend=False,
                                    ql_disp_trend=False)
    assert np.all(np.isfinite(out["ql_disp_shrunken"]))
    np.testing.assert_array_equal(alpha, original)


def test_shape_and_argument_errors():
    with pytest.raises(ValueError):
        _overdispersion_shrinkage(np.ones(2), np.ones(3), 4)
    with pytest.raises(ValueError):
        _fit_variance_prior(np.ones(2), np.ones(3))
    with pytest.raises(ValueError):
        _loc_median_fit(np.ones(2), np.ones(2), npoints=3)


def synthetic_prior():
    rng = np.random.default_rng(3401)
    cov = np.exp(np.linspace(-3, 5, 160))
    s = np.exp(.2*np.sin(np.log(cov))+.1*np.log(cov))*rng.f(12, 5, len(cov))
    return s, cov


def test_natural_space_independent_cubic_interpolation_oracle():
    from scipy.interpolate import CubicSpline
    s, cov = synthetic_prior()
    x = np.log(cov)
    D, meta = _natural_design(x)
    # Independent cardinal natural cubic construction at all four breakpoints.
    breaks = np.r_[x.min(), meta['knots'], x.max()]
    C = CubicSpline(breaks, np.eye(4), bc_type='natural')(x)
    assert np.linalg.matrix_rank(D) == 4
    np.testing.assert_allclose(D @ np.linalg.lstsq(D,C,rcond=None)[0], C, atol=2e-14)
    np.testing.assert_allclose(D @ np.linalg.lstsq(D,np.log(s),rcond=None)[0],
                               C @ np.linalg.lstsq(C,np.log(s),rcond=None)[0], atol=2e-13)


def test_spline_scaled_f_independent_joint_mle_and_gradient():
    from scipy.interpolate import CubicSpline
    from scipy.optimize import minimize, approx_fprime
    from scipy.stats import f
    s, cov = synthetic_prior()
    x = np.log(cov); knots = np.linspace(x.min(),x.max(),4)
    C = CubicSpline(knots,np.eye(4),bc_type='natural')(x)
    def oracle(p):
        eta=C@p[:4]
        return -np.sum(f.logpdf(s/np.exp(eta),12,np.exp(p[4]))-eta)
    start=np.r_[np.linalg.lstsq(C,np.log(s),rcond=None)[0],0.]
    ref=minimize(oracle,start,method='Nelder-Mead',options={'maxiter':12000,'xatol':1e-10,'fatol':1e-10})
    assert ref.success
    got=_fit_variance_prior(s,12,cov,True)
    assert got['converged'] and got['trend_status']=='natural_cubic_mle'
    assert abs(got['objective']-ref.fun)<2e-8
    np.testing.assert_allclose(got['variance0'],np.exp(C@ref.x[:4]),rtol=2e-6)
    assert got['df0']==pytest.approx(np.exp(ref.x[4]),rel=2e-6)
    np.testing.assert_allclose(got['var_post'],(12*s+got['df0']*got['variance0'])/(12+got['df0']),rtol=2e-14)
    D,_=_natural_design(x); p=np.array([.1,.3,-.2,.4,1.])
    value,grad=_spline_objective(p,np.log(s),D,12)
    numeric=approx_fprime(p,lambda q:_spline_objective(q,np.log(s),D,12)[0],1e-7)
    np.testing.assert_allclose(grad,numeric,atol=5e-5,rtol=2e-5)
    v,g=_prior_objective([.2,1.],np.log(s),12)
    assert v==pytest.approx(-np.sum(f.logpdf(s/np.exp(.2),12,np.exp(1))-.2),abs=2e-12)


def test_full_secondary_path_permutation_indices_missing_outlier_nonmutation():
    import pandas as pd
    s,cov=synthetic_prior()
    alpha=np.maximum(0,(s*(1+.3*cov)-1)/cov)
    alpha[7]=np.nan; alpha[-1]=100
    cov[0]=0
    a=pd.Series(alpha,index=['gene-'+str(i) for i in range(len(alpha))])
    m=pd.Series(cov,index=a.index)
    before=a.copy(),m.copy()
    z=_overdispersion_shrinkage(a,m,12,disp_trend=.3,ql_disp_trend=True)
    assert z['prior']['converged']
    assert np.isfinite(z['ql_disp_shrunken']).sum()==159
    assert np.isnan(z['ql_disp_shrunken'][7])
    assert z['ql_disp_estimate'][0]==1
    assert z['index'].equals(a.index)
    perm=np.random.default_rng(41).permutation(len(a)); inv=np.argsort(perm)
    zz=_overdispersion_shrinkage(a.iloc[perm],m.iloc[perm],12,disp_trend=.3,ql_disp_trend=True)
    for key in ['dispersion_trend','ql_disp_estimate','ql_disp_trend','ql_disp_shrunken']:
        np.testing.assert_allclose(z[key],zz[key][inv],rtol=2e-11,atol=2e-12)
    pd.testing.assert_series_equal(a,before[0]); pd.testing.assert_series_equal(m,before[1])
    with pytest.raises(ValueError,match='indices'):
        _overdispersion_shrinkage(a,m.iloc[::-1],12)


def test_exchangeable_ties_independent_grouped_mass_oracle():
    # Independent dense rank-kernel matrix and two group projections.
    x=np.repeat(np.arange(12),[1,2,3,4,1,3,2,4,1,2,3,4]).astype(float)
    y=np.random.default_rng(281).uniform(.1,4,len(x)); n=len(x); half=3
    K=np.zeros((n,n)); kernel=np.exp(-.5*np.linspace(-3,3,7)**2)
    for i in range(n):
        j=np.clip(i,half,n-half-1); K[i,j-half:j+half+1]=kernel
    P=(x[:,None]==x[None,:]).astype(float); P/=P.sum(axis=1)[:,None]
    W=P@K@P; expected=[]
    for w in W:
        vals=np.unique(y); masses=np.array([w[y==v].sum() for v in vals]); c=np.cumsum(masses)
        k=np.searchsorted(c,masses.sum()/2)
        expected.append((vals[k]+vals[k+1])/2 if c[k]==masses.sum()/2 and k+1<len(vals) else vals[k])
    z=_loc_median_fit(x,y,npoints=6)
    np.testing.assert_allclose(z,expected,atol=1e-14)
    for perm in [np.arange(n)[::-1],np.random.default_rng(9).permutation(n)]:
        zz=_loc_median_fit(x[perm],y[perm],npoints=6)
        np.testing.assert_array_equal(z,zz[np.argsort(perm)])
    for mean in np.unique(x): assert np.unique(z[x==mean]).size==1
    full=_overdispersion_shrinkage(y,x,12,ql_disp_trend=True)
    assert full['trend_status']=='exchangeable_tied_rank_mass'
    assert np.isfinite(full['ql_disp_shrunken']).all()


def test_prior_df_ridge_is_decided_by_score_not_by_stop_position(monkeypatch):
    # The profile is flat in log(df0) at the chi-square limit, so BFGS stops
    # anywhere on the ridge depending on last-bit rounding. Moving the reported
    # stop point must not change the outcome, and the limit scale is the
    # scaled chi-square MLE (arithmetic mean), not a log-scale mean.
    from sctidy._kernels import sct_glmgampoi_shrinkage as module
    s2=np.random.default_rng(1).chisquare(12,400)/12
    real=module.minimize
    for shift in (-1.2,0.,1.4):
        def shifted(fun,x0,*args,**kwargs):
            res=real(fun,x0,*args,**kwargs)
            if fun is module._prior_objective:
                res.x=res.x.copy(); res.x[1]+=shift
            return res
        monkeypatch.setattr(module,'minimize',shifted)
        z=module._fit_variance_prior(s2,12)
        assert z['status']=='prior_df_infinite_boundary' and z['converged']
        assert np.isinf(z['df0']) and z['boundary_score']<=0
        np.testing.assert_array_equal(z['var_post'],np.full(400,s2.mean()))


def test_limits_degenerate_small_missing_and_options():
    s,c=synthetic_prior()
    np.testing.assert_allclose(_posterior_ql([2,4],12,[3,3],0),[2,4])
    np.testing.assert_allclose(_posterior_ql([2,4],12,[3,3],np.inf),[3,3])
    assert _fit_variance_prior(np.full(8,2.),12)['df0']==np.inf
    assert _fit_variance_prior([2.],12)['status']=='insufficient_genes'
    assert _fit_variance_prior(np.ones(160),12,c,True)['status']=='poisson_boundary'
    assert _fit_variance_prior(s,12,np.ones(160),True)['status']=='degenerate_spline_support'
    c[2]=np.nan
    assert _fit_variance_prior(s,12,c,True)['status']=='missing_covariate'
    for trend in [1,[], 'yes']:
        with pytest.raises(ValueError): _fit_variance_prior(s,12,c,trend)
    with pytest.raises(ValueError): _fit_variance_prior(s,12,abundance_trend=True)
    with pytest.raises(ValueError): _fit_variance_prior([0,1],12)
    with pytest.raises(ValueError): _fit_variance_prior([1,np.inf],12)
    with pytest.raises(ValueError): _loc_median_fit(np.ones(30),np.arange(30.))
    z=_overdispersion_shrinkage(np.ones(30),np.ones(30),12)
    assert z['trend_status']=='degenerate_abundance_support'
    np.testing.assert_array_equal(_loc_median_fit([],[]),[])
    assert np.isnan(_loc_median_fit(np.arange(5.),np.zeros(5),npoints=3,ignore_zeros=True)).all()
    np.testing.assert_allclose(_loc_median_fit(np.arange(4.),[1,4,2,3],npoints=4,weighted=False),2.5)
    assert np.isfinite(_loc_median_fit(np.arange(4.),[1,4,2,3],npoints=4)).all()


def test_tiny_covariate_keeps_initial_scale_and_final_shared_df():
    s,c=synthetic_prior(); c[:2]=[0.,1e-10]; s[4]=np.nan
    constant=_fit_variance_prior(s,12)
    z=_fit_variance_prior(s,12,c,True)
    assert z['converged'] and np.isfinite(z['df0'])
    np.testing.assert_array_equal(z['variance0'][:2],constant['variance0'][:2])
    np.testing.assert_allclose(z['var_post'][:2],(z['df0']*constant['variance0'][:2]+12*s[:2])/(z['df0']+12))
    assert np.isnan(z['var_post'][4]) and not z['spline_used'][4]
    assert z['spline_used'].sum()==157


def test_explicit_failure_not_silent_global_fallback(monkeypatch):
    from sctidy._kernels import sct_glmgampoi_shrinkage as module
    from types import SimpleNamespace
    real=module.minimize
    def broken(fun,x,*args,**kwargs):
        if fun is module._spline_objective:
            return SimpleNamespace(x=np.r_[np.full(4,100.),0.],nit=1)
        return real(fun,x,*args,**kwargs)
    monkeypatch.setattr(module,'minimize',broken)
    s,c=synthetic_prior(); z=module._fit_variance_prior(s,12,c,True)
    assert z['status']=='spline_prior_fit_failure' and not z['converged']
    assert np.isnan(z['var_post']).all()


def test_supplied_trend_and_extreme_finite_ratio_validation():
    z=_overdispersion_shrinkage([1e300,0.,np.nan],[1e300,0.,1.],4,disp_trend=1e300)
    np.testing.assert_allclose(z['ql_disp_estimate'][:2],1.)
    assert np.isnan(z['ql_disp_estimate'][2])
    z=_overdispersion_shrinkage([.1,.5,2.],[1.,2.,3.],4,disp_trend=[.2,.3,.4])
    np.testing.assert_allclose(z['dispersion_trend'],[.2,.3,.4])
    for trend in [-1.,np.inf,[.1,-1,.2]]:
        with pytest.raises(ValueError):
            _overdispersion_shrinkage([.1,.5,2.],[1.,2.,3.],4,disp_trend=trend)


def test_raw_model_to_private_shrinkage_chain():
    # Raw alpha from the SCT glmGamPoi_offset adapter (exact glmGamPoi 1.26.0
    # overdispersion_mle port). The Decimal fixed-depth model was deleted on
    # 2026-11-29; its 3-gene fixture put the variance-prior fit on the edge of
    # its own gradient check (an 8e-8 relative alpha change flipped it), so the
    # chain is exercised on a better-determined 8-gene fixture.
    from scipy import sparse
    from sctidy._kernels.sct_glmgampoi_model import _fit_fixed_alpha_intercept
    from sctidy._kernels.sct_glmgampoi_pipeline import _fit_depth_offset_model
    rng=np.random.default_rng(11)
    offset=np.linspace(-.5,.5,24)
    mus=np.exp(np.array([0.,.5,1.,1.5,2.,.3,.8,1.2])[:,None]+offset)
    a=np.array([.2,.5,.3,.8,.4,1.,.6,.25])[:,None]
    y=rng.negative_binomial(1/a,1/(1+a*mus))
    original=y.copy()
    raw=_fit_depth_offset_model(sparse.csr_matrix(y),offset)
    assert np.isfinite(raw['alpha']).all()
    means=np.array([_fit_fixed_alpha_intercept(y[k],offset,raw['alpha'][k])['mu'].mean() for k in range(len(y))])
    z=_overdispersion_shrinkage(raw['alpha'],means,23,disp_trend=.3,ql_disp_trend=True)
    assert z['status']=='converged'
    assert z['prior']['trend_status']=='insufficient_support'
    assert np.isfinite(z['ql_disp_shrunken']).sum()==len(y)
    np.testing.assert_allclose(z['ql_disp_estimate'],(1+means*raw['alpha'])/(1+means*z['dispersion_trend']))
    np.testing.assert_array_equal(y,original)
