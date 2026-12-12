"""Synthetic-only tests; R fixtures are optional offline evidence, never runtime deps."""
from tests import _paths
import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from scipy.optimize import minimize
from scipy.stats import nbinom, poisson, chi2
from scipy.optimize._numdiff import approx_derivative

from sctidy.trajectory.monocle2_smooth import (
    NaturalSplineBasis,
    fit_monocle2_fixed_size_nb_glm,
    fit_monocle2_gene_trends,
    compare_monocle2_smooth_groups,
    _loglik_score_info,
    _design_check,
)


@pytest.fixture
def data():
    rng = np.random.default_rng(314)
    n = 240
    pt = np.r_[np.linspace(0, 1, n//2), np.linspace(.15, .85, n//2)]
    g = np.repeat(['A', 'B'], n//2)
    sf = np.exp(.2*np.cos(np.arange(n)))
    mu = np.array([np.exp(1.5+1.2*np.sin(2*np.pi*pt)),
                   np.exp(1.4+pt+.8*(g == 'B')),
                   np.exp(1.5+pt+4*(g == 'B')*(pt-.5)),
                   np.exp(1+2*pt)])
    counts = pd.DataFrame(rng.negative_binomial(6, 6/(6+mu*sf)),
                          index=['nonlinear', 'offset', 'interaction', 'increasing'],
                          columns=[f'c{i}' for i in range(n)])
    meta = pd.DataFrame({'Pseudotime': pt, 'group': g,
                         'unused_NA': np.nan, 'unused_zero': 0}, index=counts.columns)
    return counts, meta, pd.Series(sf, index=counts.columns)


def trend(data, **kw):
    y, m, sf = data
    return fit_monocle2_gene_trends(y, m, size_factors=sf,
                                    dispersion_function=lambda x: 1/6, **kw)


def groups(data, **kw):
    y, m, sf = data
    return compare_monocle2_smooth_groups(y, m, groupby='group', size_factors=sf,
                                           dispersion_function=lambda x: 1/6, **kw)


def test_basis_independent_constraints_and_linear_span():
    x = np.linspace(-2, 3, 121)
    for df in (1, 2, 3, 5):
        b = NaturalSplineBasis(x, df)
        B = b.transform(x)
        assert B.shape == (len(x), df)
        X = np.c_[np.ones(len(x)), B]
        np.testing.assert_allclose(X@np.linalg.lstsq(X, x, rcond=None)[0], x, atol=1e-13)
        # Independently specified truncated-cubic natural space.
        k = np.r_[b.knots, b.boundary[1]]
        def d(t):
            return (np.maximum(x-t, 0)**3-np.maximum(x-k[-1], 0)**3)/(k[-1]-t)
        if df > 1:
            T = np.column_stack([np.ones(len(x)), x] + [d(t)-d(b.boundary[0]) for t in k[:-1]])
            np.testing.assert_allclose(X@np.linalg.lstsq(X, T, rcond=None)[0], T, atol=2e-12)
        second = b._bs(b.boundary, nu=2)[:, 1:]@b.transform_matrix
        np.testing.assert_allclose(second, 0, atol=1e-12)
        assert np.isfinite(b.transform(b.boundary)).all()
        with pytest.raises(ValueError, match='training range'):
            b.transform([-2.01])


@pytest.mark.parametrize('size', [.3, 2., 20., np.inf])
def test_loglik_score_information_and_independent_optimizer(size):
    rng = np.random.default_rng(1)
    x = np.linspace(-1, 1, 80)
    X = np.c_[np.ones(len(x)), x, x*x]
    y = rng.poisson(np.exp(1+x)).astype(float)
    beta = np.array([.8, .2, -.1])
    ll, score, info = _loglik_score_info(beta, X, y, size)
    def oracle(b):
        mu = np.exp(X@b)
        return float(np.sum(poisson.logpmf(y, mu) if np.isinf(size) else
                            nbinom.logpmf(y, size, size/(size+mu))))
    assert ll == pytest.approx(oracle(beta), abs=2e-12)
    np.testing.assert_allclose(score, approx_derivative(lambda b: oracle(b), beta).ravel(), rtol=2e-7, atol=2e-7)
    np.testing.assert_allclose(info, -approx_derivative(lambda b: _loglik_score_info(b, X, y, size)[1], beta), rtol=2e-7)
    fit = fit_monocle2_fixed_size_nb_glm(X, y, size)
    independent = minimize(lambda b: -oracle(b), np.zeros(3), method='BFGS', options={'gtol': 1e-7})
    assert fit['converged'] and fit['reason'] is None
    assert fit['loglik'] == pytest.approx(-independent.fun, abs=1e-9)
    np.testing.assert_allclose(fit['coefficients'], independent.x, atol=1e-6)
    assert np.max(np.abs(_loglik_score_info(fit['coefficients'], X, y, size)[1])) < 1e-6


def test_intercept_mle():
    y = np.array([0., 1, 3, 8, 9, 0, 2])
    r = fit_monocle2_fixed_size_nb_glm(np.ones((len(y), 1)), y, 4.)
    np.testing.assert_allclose(r['fitted'], y.mean(), atol=1e-10)


def test_trend_lrt_bh_direction_df(data):
    r = trend(data)
    s = r['statistics']
    assert s.full_converged.all() and s.reduced_converged.all()
    assert s.p_value.notna().all() and (s.p_value < .001).all()
    np.testing.assert_allclose(s.LR, 2*(s.full_loglik-s.reduced_loglik))
    np.testing.assert_allclose(s.p_value, chi2.sf(s.LR, 3))
    p = s.p_value.to_numpy(); order = np.argsort(p)
    q = np.minimum.accumulate((p[order]*len(p)/np.arange(1, len(p)+1))[::-1])[::-1]
    np.testing.assert_allclose(s.fdr.to_numpy()[order], np.minimum(1, q))
    c = r['predictions'].query("gene_id == 'increasing'")
    assert c.fitted_mean.iloc[-1] > 2*c.fitted_mean.iloc[0]
    assert len(r['observations']) == data[0].size
    r5 = trend(data, df=5)
    assert (r5['statistics'].df == 5).all()
    assert r5['design']['full'].shape[1] == 6
    assert not np.allclose(r['predictions'].fitted_mean, r5['predictions'].fitted_mean)


def test_groups_model_distinction_and_coverage(data):
    overall = groups(data)
    interaction = groups(data, test='interaction')
    assert (overall['statistics'].df == 4).all()
    assert (interaction['statistics'].df == 3).all()
    assert overall['statistics'].loc['offset', 'p_value'] < 1e-6
    assert interaction['statistics'].loc['offset', 'p_value'] > .01
    assert interaction['statistics'].loc['interaction', 'p_value'] < .001
    assert interaction['parameters']['reduced_model'] == '~sm.ns(PT,df=3)+group'
    np.testing.assert_allclose(overall['design']['full'], interaction['design']['full'])
    pred = overall['predictions']
    for g in ['A', 'B']:
        pt = data[1].loc[data[1].group == g, 'Pseudotime']
        assert pred.loc[pred.group == g, 'Pseudotime'].min() == pt.min()
        assert pred.loc[pred.group == g, 'Pseudotime'].max() == pt.max()
    assert pred.fitted_mean.gt(0).all()


def test_permutations_labels_sparse_and_input_unchanged(data):
    y, m, sf = data
    originals = (y.copy(deep=True), m.copy(deep=True), sf.copy(deep=True))
    a = groups(data)
    reordered = y.iloc[::-1, ::-1]
    b = groups((reordered, m.sample(frac=1, random_state=9), sf.iloc[::-1]))
    np.testing.assert_allclose(a['statistics'].LR, b['statistics'].loc[y.index, 'LR'], atol=2e-10)
    m2 = m.copy(); m2['group'] = m2.group.map({'A':'zeta','B':'alpha'})
    c = groups((y, m2, sf))
    np.testing.assert_allclose(a['statistics'].LR, c['statistics'].LR, atol=2e-10)
    # Change reference level as well as names by putting B cells first.
    cells = list(y.columns[len(y.columns)//2:])+list(y.columns[:len(y.columns)//2])
    d = groups((y[cells], m2, sf))
    np.testing.assert_allclose(a['statistics'].LR, d['statistics'].LR, atol=2e-10)
    e = compare_monocle2_smooth_groups(sparse.csc_matrix(y), m, groupby='group',
                size_factors=sf, dispersion_function=lambda x:1/6, gene_ids=y.index, cell_ids=y.columns)
    pd.testing.assert_frame_equal(a['statistics'], e['statistics'])
    pd.testing.assert_frame_equal(y, originals[0]); pd.testing.assert_frame_equal(m, originals[1]); pd.testing.assert_series_equal(sf, originals[2])
    assert m.unused_NA.isna().all() and m.unused_zero.eq(0).all()


@pytest.mark.parametrize('dtype', [bool, complex])
@pytest.mark.parametrize('is_sparse', [True, False])
def test_reject_lossy_count_types(data, dtype, is_sparse):
    y,m,sf = data
    y = y.astype(dtype)
    kw = {}
    if is_sparse:
        kw = dict(gene_ids=y.index, cell_ids=y.columns)
        y = sparse.csr_matrix(y)
    with pytest.raises(ValueError, match='real nonboolean'):
        fit_monocle2_gene_trends(y,m,size_factors=sf,dispersion_function=lambda m:.2,**kw)


@pytest.mark.parametrize('what', ['counts_na','negative','inf','pt_na','pt_bool','pt_complex',
                                 'group_na','sf_zero','sf_na','sf_complex','barcode','duplicate'])
def test_invalid_inputs(data, what):
    y,m,sf = data
    y=y.astype(float); m=m.copy(); sf=sf.copy()
    if what == 'counts_na': y.iloc[0,0] = np.nan
    if what == 'negative': y.iloc[0,0] = -1
    if what == 'inf': y.iloc[0,0] = np.inf
    if what == 'pt_na': m.iloc[0,0] = np.nan
    if what == 'pt_bool': m['Pseudotime'] = True
    if what == 'pt_complex': m['Pseudotime'] = m.Pseudotime.astype(complex)
    if what == 'group_na': m.iloc[0,1] = None
    if what == 'sf_zero': sf.iloc[0] = 0
    if what == 'sf_na': sf.iloc[0] = np.nan
    if what == 'sf_complex': sf=sf.astype(complex)
    if what == 'barcode': m.index=['bad']+list(m.index[1:])
    if what == 'duplicate': y.columns=['dup']*len(y.columns)
    with pytest.raises(ValueError): groups((y,m,sf))


@pytest.mark.parametrize('alpha', [0, -1, np.inf, np.nan, None, True, 1+2j, [1]])
def test_invalid_dispersion_stays_na(data, alpha):
    y,m,sf=data
    r=fit_monocle2_gene_trends(y,m,size_factors=sf,dispersion_function=lambda x:alpha)
    assert r['statistics'].p_value.isna().all()
    assert r['statistics'].reason.notna().all()
    assert r['predictions'].empty


def test_rounding_hint_source_and_default_size_infinite(data):
    y,m,sf=data
    y=y.astype(float)+.25
    with pytest.raises(ValueError, match='rounded_reference'): trend((y,m,sf))
    seen=[]
    r=fit_monocle2_gene_trends(y,m,size_factors=sf,dispersion_function=lambda x:(seen.append(x) or .2),count_mode='rounded_reference')
    np.testing.assert_allclose(seen, np.rint(y).mean(axis=1))
    for g in y.index:
        np.testing.assert_allclose(r['observations'].query('gene_id == @g').response, np.rint(y.loc[g]/sf))
    abs_r=trend((y,m,sf), count_mode='rounded_reference', relative_expression=False)
    np.testing.assert_allclose(abs_r['observations'].response, np.rint(y).to_numpy().ravel())
    z=y.iloc[:1].copy(); z[:]=.4
    tiny_sf=sf*0+.2
    def no_hint(x): raise AssertionError('must not call zero-mean hint')
    limit=fit_monocle2_gene_trends(z,m,size_factors=tiny_sf,dispersion_function=no_hint,count_mode='rounded_reference')
    assert np.isposinf(limit['statistics']['size'].iloc[0])
    assert limit['statistics'].reason.iloc[0] in ('source_default_size_infinite','invalid_likelihood_ratio')
    assert limit['statistics'].full_converged.iloc[0]


def test_zero_boundary_and_bh_scope(data):
    y,m,sf=data
    y=y.copy(); y.loc['zero']=0
    y.loc['zero_group']=y.loc['nonlinear']; y.loc['zero_group',m.group=='B']=0
    r=groups((y,m,sf))
    s=r['statistics']
    assert s.loc['zero','LR']==0 and s.loc['zero','p_value']==1
    assert not s.loc['zero','full_converged']
    assert s.loc['zero_group','reason']=='zero_only_group_boundary'
    assert np.isnan(s.loc['zero_group','p_value'])
    assert r['predictions'].query("gene_id == 'zero'").fitted_mean.eq(0).all()
    assert r['observations'].query("gene_id == 'zero_group' and group == 'B'").response.eq(0).all()
    assert s.loc['zero','fdr']==1
    good=s.p_value.dropna().sort_values(); n=len(good)
    expected=np.minimum(1,np.minimum.accumulate((good.to_numpy()*n/np.arange(1,n+1))[::-1])[::-1])
    np.testing.assert_allclose(s.loc[good.index,'fdr'],expected)


def test_structural_failures(data):
    y,m,sf=data
    constant=m.copy(); constant['Pseudotime']=0
    s=trend((y,constant,sf))['statistics']
    assert s.p_value.isna().all() and s.reason.str.contains('pseudotimes').all()
    small=(y.iloc[:,:4],m.iloc[:4],sf.iloc[:4])
    assert trend(small)['statistics'].reason.eq('insufficient_cells').all()
    one=m.copy(); one['group']='A'
    assert groups((y,one,sf))['statistics'].reason.eq('single_group').all()
    limited=m.copy(); limited.loc[limited.group=='B','Pseudotime']=.5
    s=groups((y,limited,sf))['statistics']
    assert s.p_value.isna().all() and s.reason.notna().all()
    for X,R,reason in [(np.ones((10,2)),np.ones((10,1)),'rank_deficient'),
                       (np.ones((10,1)),np.arange(10)[:,None],'non_nested_design')]:
        assert _design_check(X,R)[1]==reason


def test_optimizer_failures_no_false_mle(data):
    r=trend(data,max_iter=1)
    assert r['statistics'].p_value.isna().all()
    assert r['statistics'].reason.str.contains('max_iter_reached').all()
    assert not r['statistics'].full_converged.any()
    x=np.c_[np.ones(20),np.r_[np.zeros(10),np.ones(10)]]
    boundary=fit_monocle2_fixed_size_nb_glm(x,np.r_[np.arange(1,11),np.zeros(10)],5)
    assert not boundary['converged']
    assert boundary['coefficients'] is None
    assert fit_monocle2_fixed_size_nb_glm(np.ones((10,1)),np.zeros(10),5)['reason']=='all_zero_boundary'
    assert fit_monocle2_fixed_size_nb_glm(np.ones((10,2)),np.arange(10),5)['reason']=='rank_deficient'


@pytest.mark.parametrize('kw', [{'df':0},{'df':True},{'grid_points':1},{'max_iter':0},{'tol':0},{'tol':True},{'relative_expression':1},{'count_mode':'auto'}])
def test_invalid_parameters(data,kw):
    with pytest.raises(ValueError): trend(data,**kw)


def test_r_offline_fixture_if_available():
    from pathlib import Path
    p=_paths.validation('monocle2-smooth')
    if not (p/'VGAM-tests.csv').exists(): pytest.skip('offline R evidence not installed')
    c=pd.read_csv(p/'cells.csv').set_index('cell_id').rename(columns={'pt':'Pseudotime'})
    y=pd.read_csv(p/'counts.csv',index_col=0); y.columns=c.index
    for df in (1,3,4):
        basis=NaturalSplineBasis(c.Pseudotime,df)
        np.testing.assert_allclose(basis.transform(c.Pseudotime),pd.read_csv(p/f'basis-df{df}.csv'),atol=3e-14)
        pred=pd.read_csv(p/f'basis-predict-df{df}.csv')
        np.testing.assert_allclose(basis.transform(pred.iloc[:,0]),pred.iloc[:,1:],atol=3e-14)
    ref=pd.read_csv(p/'VGAM-tests.csv').rename(columns={'pval':'p_value','qval':'fdr'})  # R monocle names
    for test in ('trend','overall','interaction'):
        kw=dict(size_factors=c.sf,dispersion_function=lambda x:.2)
        r=(fit_monocle2_gene_trends(y,c,**kw) if test=='trend' else
           compare_monocle2_smooth_groups(y,c,groupby='group',test=test,**kw))
        expected=ref[(ref.test==test)&(ref.epsilon==1e-12)].set_index('gene_id').loc[y.index]
        for col in ('LR','full_loglik','reduced_loglik','p_value'):
            np.testing.assert_allclose(r['statistics'][col],expected[col],atol=2e-9,rtol=2e-8)
        for g in y.index:
            fitted=pd.read_csv(p/f'{g}-{test}-1e-12-fitted.csv').fitted
            np.testing.assert_allclose(r['models'][g]['full']['fitted'],fitted,atol=1e-6,rtol=1e-7)
        if test!='trend':
            np.testing.assert_allclose(r['design']['full'],pd.read_csv(p/'model-matrix.csv'),atol=3e-14)


def test_positive_constant_and_unused_categories(data):
    y,m,sf=data
    y=y.iloc[:1].copy(); y[:]=7
    r=trend((y,m,sf*0+1))
    assert r['statistics'].full_converged.all()
    np.testing.assert_allclose(r['predictions'].fitted_mean,7,atol=1e-10)
    # Roundoff-sized negative LR is 0 (p = 1), never NA.
    s=r['statistics'].iloc[0]
    assert s.LR == pytest.approx(0,abs=1e-9) and s.p_value == pytest.approx(1)
    m=m.copy(); m['group']=pd.Categorical(m.group,categories=['unused','B','A'])
    g=groups((y,m,sf*0+1))
    assert g['parameters']['group_levels']==['A','B']
    assert g['statistics'].df.eq(4).all()


def test_identical_groups_roundoff_lr_is_zero():
    # Group B copies group A: 2*(LL_full - LL_reduced) is ~ -1e-13 for some genes (roundoff).
    from sctidy.trajectory.monocle2_smooth import compare_monocle2_smooth_groups
    rng=np.random.default_rng(0)
    t=np.sort(rng.uniform(0,10,60))
    base=rng.negative_binomial(5,.5,size=(200,60)).astype(float)
    cells=[f'c{i}' for i in range(120)]
    counts=pd.DataFrame(np.hstack([base,base]),index=[f'g{i}' for i in range(200)],columns=cells)
    meta=pd.DataFrame({'Pseudotime':np.r_[t,t],'group':['A']*60+['B']*60},index=cells)
    s=compare_monocle2_smooth_groups(counts,meta,groupby='group',size_factors=pd.Series(1.,index=cells),
                                     dispersion_function=lambda m: .2)['statistics']
    assert s.reason.isna().all() and s.LR.ge(0).all()
    assert s.p_value.gt(.99).all()


def test_bad_lr_not_clipped(data,monkeypatch):
    from sctidy.trajectory import monocle2_smooth as module
    actual=module.fit_monocle2_fixed_size_nb_glm
    def broken(design,response,size,**kwargs):
        result=actual(design,response,size,**kwargs)
        if result['converged'] and design.shape[1] > 1:
            result['loglik']=-1e100
        return result
    monkeypatch.setattr(module,'fit_monocle2_fixed_size_nb_glm',broken)
    r=trend(data)
    assert r['statistics'].reason.eq('invalid_likelihood_ratio').all()
    assert r['statistics'][['LR','p_value','fdr']].isna().all().all()


def test_plotnine_actual_draw(data):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from plotnine import ggplot,aes,geom_point,geom_line,facet_wrap
    for r in [trend(data),groups(data)]:
        obs=r['observations'].copy(); pred=r['predictions'].copy()
        obs['group']=obs.group.fillna('all'); pred['group']=pred.group.fillna('all')
        p=(ggplot(obs,aes('Pseudotime','response',color='group'))+geom_point(alpha=.15)
           +geom_line(data=pred,mapping=aes('Pseudotime','fitted_mean',color='group'))
           +facet_wrap('~gene_id',scales='free_y'))
        fig=p.draw(); assert len(fig.axes)==len(data[0]); plt.close(fig)
