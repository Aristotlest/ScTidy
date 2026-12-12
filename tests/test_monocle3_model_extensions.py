"""Synthetic likelihood/parameterization tests; real R parity is external."""
import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from anndata import AnnData
from sctidy.trajectory.monocle3_models import (
    fit_monocle3_models,
    get_monocle3_coefficient_table,
    evaluate_monocle3_fits,
    compare_monocle3_models,
    predict_monocle3_models,
)


def simulated(seed=17, family='zinegbinomial', alpha=.7, n=800):
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1, 1, n)
    z = rng.normal(0, .5, n)
    sf = np.exp(rng.normal(0, .35, n))
    extra = .12*np.sin(x*3)
    mu = sf*np.exp(.8+.5*x+extra)
    y = rng.poisson(mu) if family == 'zipoisson' else rng.negative_binomial(1/alpha, 1/(1+alpha*mu))
    if family.startswith('zi'):
        y[rng.uniform(size=n) < 1/(1+np.exp(1-.4*z))] = 0
    obs = pd.DataFrame(dict(x=x, z=z, monocle3_size_factor=sf), index=[f'b{i}' for i in range(n)])
    a = AnnData(sparse.csr_matrix(y[:, None]), obs=obs, var=pd.DataFrame({'symbol':['G']}, index=['g']))
    a.layers['counts'] = a.X.copy()
    return a, pd.Series(extra, index=a.obs_names)


@pytest.mark.parametrize('family', ['negbinomial', 'zipoisson', 'zinegbinomial'])
@pytest.mark.parametrize('seed', [17, 38, 91])
def test_likelihoods(seed, family):
    a, off = simulated(seed, family)
    kw = dict(source='layer:counts', expression_family=family, offset=off, max_iter=600)
    if family.startswith('zi'):
        kw['inflation_formula_str'] = '~ z'
    fit = fit_monocle3_models(a, '~ x', **kw)
    assert fit['table'].loc['g', 'status'] == 'OK', fit['table'].reason.tolist()
    mod = fit['models']['g']
    ev = evaluate_monocle3_fits(fit).iloc[0]
    k = 2+(2 if family.startswith('zi') else 0)+(family != 'zipoisson')
    assert ev.n_parameters == k and ev.df_residual == a.n_obs-k
    np.testing.assert_allclose(ev.AIC, -2*mod.llf+2*k)
    np.testing.assert_allclose(mod.model.loglike(mod.params), ev.log_likelihood)
    coef = get_monocle3_coefficient_table(fit)
    assert set(coef.component) == ({'count', 'dispersion'} if family == 'negbinomial' else ({'inflation','count'} if family == 'zipoisson' else {'inflation','count','dispersion'}))
    assert coef.loc[coef.component == 'dispersion','p_value'].isna().all()
    pred = predict_monocle3_models(fit)
    new = a.obs.iloc[::9].copy()
    np.testing.assert_allclose(predict_monocle3_models(fit, new, offset=fit['offset'].loc[new.index]), pred.loc[new.index])
    if family.startswith('zi'):
        mu = predict_monocle3_models(fit, response_type='count')
        pi = predict_monocle3_models(fit, response_type='inflation')
        np.testing.assert_allclose(pred, mu*(1-pi))
        p0 = np.exp(-mu) if family == 'zipoisson' else (1+mod.params[-1]*mu)**(-1/mod.params[-1])
        np.testing.assert_allclose(predict_monocle3_models(fit,response_type='zero'), pi+(1-pi)*p0)
        np.testing.assert_allclose(pred['g'],mod.predict(which='mean'))
    reduced = fit_monocle3_models(a, '~ 1', **kw)
    comp = compare_monocle3_models(fit, reduced).iloc[0]
    assert comp.status == 'OK' and comp.df == 1
    np.testing.assert_allclose(comp.statistic, 2*(mod.llf-reduced['models']['g'].llf))
    assert fit['metadata'].equals(a.obs) and fit['feature_metadata'].equals(a.var)
    assert len(fit['fit_diagnostics']['g']) == 2


@pytest.mark.parametrize('alpha',[.08, 2.])
def test_dispersion_range(alpha):
    a, off = simulated(82, 'negbinomial', alpha, n=2000)
    fit = fit_monocle3_models(a, '~ x',source='layer:counts',expression_family='negbinomial',offset=off,max_iter=600)
    assert fit['table'].status.eq('OK').all(), fit['table'].reason.tolist()
    assert abs(fit['models']['g'].params[-1]-alpha) < max(.06,.25*alpha)


def test_boundaries_and_comparison_guards():
    a, off = simulated()
    kw = dict(source='layer:counts',expression_family='zinegbinomial',offset=off,max_iter=600)
    full = fit_monocle3_models(a,'~ x', **kw)
    changed = fit_monocle3_models(a,'~ 1',inflation_formula_str='~ z', **kw)
    with pytest.raises(ValueError,match='inflation'):
        compare_monocle3_models(full,changed)
    poisson = fit_monocle3_models(a,'~ 1',source='layer:counts',expression_family='poisson',offset=off)
    with pytest.raises(ValueError):
        compare_monocle3_models(full,poisson)
    a.layers['counts'] = sparse.csr_matrix(np.ones((a.n_obs,1)))
    failed = fit_monocle3_models(a,'~ x', **kw)
    assert failed['table'].reason.iloc[0] == 'inflation_boundary_no_zeros'
    assert predict_monocle3_models(failed).isna().all().all()
    a.layers['counts'] = sparse.csr_matrix((a.n_obs,1))
    assert fit_monocle3_models(a,'~ x',**kw)['table'].reason.iloc[0] == 'all_zero_boundary'


def test_underdispersion_and_comparison_identity():
    a, off = simulated(17, 'negbinomial')
    kw = dict(source='layer:counts',expression_family='negbinomial',offset=off,max_iter=600)
    full = fit_monocle3_models(a,'~ x',**kw)
    fixed = fit_monocle3_models(a,'~ 1',nb_size=2,**kw)
    with pytest.raises(ValueError):
        compare_monocle3_models(full,fixed)
    altered = a.copy()
    altered_counts = altered.layers['counts'].copy().tolil()
    altered_counts[0,0] += 1
    altered.layers['counts'] = altered_counts.tocsr()
    changed = fit_monocle3_models(altered,'~ 1',**kw)
    with pytest.raises(ValueError,match='responses'):
        compare_monocle3_models(full,changed)
    a.layers['counts'] = sparse.csr_matrix(np.tile([1,2,3,2],200)[:,None])
    fail = fit_monocle3_models(a,'~ 1',source='layer:counts',expression_family='negbinomial',use_size_factors=False,max_iter=600)
    assert fail['table'].status.eq('FAIL').all()
    assert evaluate_monocle3_fits(fail).n_parameters.isna().all()


def test_local_failures_and_low_iteration():
    a, off = simulated()
    y = np.c_[a.X.toarray(),np.zeros(a.n_obs),np.full(a.n_obs,np.nan)]
    b = AnnData(sparse.csr_matrix(y),obs=a.obs.copy(),var=pd.DataFrame(index=['good','zero','nan']))
    b.layers['counts'] = b.X.copy()
    fit = fit_monocle3_models(b,'~ x',source='layer:counts',expression_family='zinegbinomial',offset=off,max_iter=600)
    assert fit['table'].status.tolist() == ['OK','FAIL','FAIL']
    coef = get_monocle3_coefficient_table(fit)
    assert coef.loc[coef.gene_id != 'good','fdr'].isna().all()
    failed = fit_monocle3_models(a,'~ x',source='layer:counts',expression_family='zinegbinomial',max_iter=1)
    assert failed['table'].status.eq('FAIL').all()
