import copy
import warnings
import numpy as np
import pandas as pd
import pytest
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.preprocessing import StandardScaler
from sctidy import sc_regulon_elastic_net as mod
from sctidy.sc_regulon_elastic_net import select_pyscenic_elastic_net


def fixture(n_samples=6):
    rng=np.random.default_rng(23)
    n=n_samples*8
    y=np.tile([1,0]*4,n_samples)
    a=pd.DataFrame({'TF(+)':1+2*y+rng.uniform(0,.1,n),
                    'TF(-)':1+2*(1-y)+rng.uniform(0,.1,n),
                    'noise':rng.uniform(0,1,n),'zero':np.zeros(n)},
                    index=[f'c{i:03}' for i in range(n)])
    m=pd.DataFrame({'celltype':pd.Categorical(np.where(y,'A','B'),categories=['B','A','unused']),
                    'sample_id':np.repeat([f's{i}' for i in range(n_samples)],8),
                    'nested':[[{'x':1}]]*n},index=a.index)
    return a,m


def call(a=None,m=None,**kw):
    aa,mm=fixture();settings=dict(n_repeats=2,cs=[.05,.5],tol=1e-4)
    settings.update(kw)
    return select_pyscenic_elastic_net(aa if a is None else a,mm if m is None else m,**settings)


def test_actual_selection_and_no_sample_leakage():
    a,m=fixture();r=call(a,m)
    assert r['diagnostics'].enet_evaluable.all()
    assert r['settings']['fold_strategy']=='sample_grouped'
    assert len(r['df'])==len(a.columns)*2
    for (_,ri),f in r['fold_assignments'].groupby(['enet_targetgroup','enet_repeat'],observed=True):
        assert set(f.enet_fold)=={1,2,3}
        assert f.groupby('enet_sample_id').enet_fold.nunique().eq(1).all()
        for k in [1,2,3]:
            train,test=f[f.enet_fold!=k],f[f.enet_fold==k]
            assert not set(train.enet_sample_id)&set(test.enet_sample_id)
            assert set(m.loc[train.enet_cell_id,'celltype'])=={'A','B'}
            assert set(m.loc[test.enet_cell_id,'celltype'])=={'A','B'}
    q=r['df'].set_index(['cell_group','regulon'])
    assert q.loc[('A','TF(+)'),'enet_coef']>0
    assert q.loc[('A','TF(-)'),'enet_coef']<0
    assert q.loc[('A','TF(+)'),'enet_selected']
    assert q.loc[('B','TF(+)'),'enet_coef']<0
    assert q.loc[('A','zero'),'enet_selection_frequency']==0
    assert q.loc[('A','zero'),'enet_reason']=='constant'
    assert not r['df'].regulon.str.contains('unused').any()


def test_direct_sklearn_refit_original_scale_and_cv_path():
    a,m=fixture();r=call(a,m,n_repeats=1,selection_rule='min',class_balance=False)
    selected=r['cv_summary'].query("cell_group=='A'").iloc[0]
    x=a.drop(columns='zero').to_numpy();y=m.celltype.eq('A').to_numpy(dtype=int)
    scaler=StandardScaler().fit(x)
    official=LogisticRegression(penalty='elasticnet',solver='saga',l1_ratio=.5,C=selected.enet_C,
        max_iter=5000,tol=1e-4,random_state=123).fit(scaler.transform(x),y)
    expected=official.coef_[0]/scaler.scale_
    reported=r['repeat_coefficients'].query("cell_group=='A'").set_index('regulon').loc[a.columns[:-1],'enet_coef']
    np.testing.assert_allclose(reported,expected,rtol=1e-9,atol=1e-10)
    np.testing.assert_allclose(selected.enet_intercept,official.intercept_[0]-scaler.mean_@expected,atol=1e-10)
    # Independently recompute one actual held-out loss from its recorded split.
    folds=r['fold_assignments'].query("enet_targetgroup=='A'").set_index('enet_cell_id').reindex(a.index).enet_fold.to_numpy()
    train,test=folds!=1,folds==1
    scaler=StandardScaler().fit(x[train])
    model=LogisticRegression(penalty='elasticnet',solver='saga',l1_ratio=.5,C=.05,
        max_iter=5000,tol=1e-4,random_state=123).fit(scaler.transform(x[train]),y[train])
    loss=2*log_loss(y[test],model.predict_proba(scaler.transform(x[test]))[:,1],labels=[0,1])
    got=r['cv_path'].query("cell_group=='A' and enet_C==0.05 and enet_fold==1").iloc[0].enet_deviance
    np.testing.assert_allclose(got,loss,atol=1e-10)


def test_preprocessing_only_fits_training_then_final_refit(monkeypatch):
    a,m=fixture();seen=[];original=mod.StandardScaler.fit
    def spy(self,x,y=None,sample_weight=None):
        seen.append((len(x),np.asarray(sample_weight).copy()))
        return original(self,x,y=y,sample_weight=sample_weight)
    monkeypatch.setattr(mod.StandardScaler,'fit',spy)
    r=call(a,m,n_repeats=1,cs=[.5])
    assert r['diagnostics'].enet_evaluable.all()
    assert sorted(n for n,w in seen)==[32]*6+[48]*2
    assert all(np.isfinite(w).all() and np.isclose(w.mean(),1) for n,w in seen)


def test_1se_chooses_strongest_eligible_penalty():
    r=call(n_repeats=1,cs=[.01,.05,.5,2.],selection_rule='1se')
    for _,q in r['cv_summary'].iterrows():
        path=r['cv_path'].query('cell_group==@q.cell_group').groupby('enet_C').enet_deviance
        means=path.mean();se=path.std(ddof=1)/np.sqrt(3)
        best=means.idxmin()
        expected=min(means.index[means<=means[best]+se[best]])
        assert q.enet_C==expected


def test_reproducibility_alignment_and_input_nonmutation():
    a,m=fixture();aa=a.copy(deep=True);mm=copy.deepcopy(m)
    state=np.random.get_state()
    r=call(a,m);q=call(a.iloc[::-1],m.iloc[::-1])
    for key in ['df','repeat_coefficients','cv_summary','fold_assignments','cv_path']:
        sort={'df':['cell_group','regulon'],'repeat_coefficients':['cell_group','enet_repeat','regulon'],
              'cv_summary':['cell_group','enet_repeat'],'fold_assignments':['enet_targetgroup','enet_repeat','enet_cell_id'],
              'cv_path':['cell_group','enet_repeat','enet_C','enet_fold']}[key]
        pd.testing.assert_frame_equal(r[key].sort_values(sort).reset_index(drop=True),q[key].sort_values(sort).reset_index(drop=True))
    pd.testing.assert_frame_equal(a,aa);pd.testing.assert_frame_equal(m,mm)
    new=np.random.get_state();assert state[0]==new[0] and np.array_equal(state[1],new[1]) and state[2:]==new[2:]


@pytest.mark.parametrize('kind',['few_samples','class_samples','constant_train'])
def test_unevaluable_never_cell_fallback(kind):
    a,m=fixture(2 if kind=='few_samples' else 6)
    if kind=='class_samples':
        m['celltype']=np.where(m['sample_id']=='s0','A','B')
    if kind=='constant_train':
        a[:]=0.
        a.loc[m['sample_id']=='s0','TF(+)']=np.arange(8)
    r=call(a,m,n_repeats=1)
    assert not r['diagnostics'].enet_evaluable.any()
    assert not r['df'].enet_selected.any()
    varying=r['df'][~r['df'].enet_constant]
    assert varying.enet_coef.isna().all() and varying.enet_selection_frequency.isna().all()
    expected={'few_samples':'insufficient_samples','class_samples':'insufficient_class_samples',
              'constant_train':'all_predictors_constant_in_training_fold'}[kind]
    assert r['diagnostics'].enet_reason.eq(expected).all()
    assert r['settings']['fold_strategy']=='sample_grouped'


def test_all_constant_not_selected_and_single_feature_supported():
    a,m=fixture();r=call(a*0,m,n_repeats=1)
    assert not r['df'].enet_selected.any() and r['df'].enet_coef.eq(0).all()
    assert r['diagnostics'].enet_reason.eq('no_nonconstant_features').all()
    r=call(a[['TF(+)']],m,n_repeats=1)
    assert r['diagnostics'].enet_evaluable.all()
    assert len(r['df'])==2


def test_nonconvergence_is_not_success(monkeypatch):
    def fail(*args,**kwargs):raise ConvergenceWarning('forced test warning')
    monkeypatch.setattr(mod,'_fit',fail)
    r=call(n_repeats=1)
    assert not r['diagnostics'].enet_evaluable.any()
    assert r['diagnostics'].enet_reason.eq('solver_not_converged').all()
    assert r['df'].loc[~r['df'].enet_constant,'enet_selection_frequency'].isna().all()


def test_partial_repeats_do_not_redefine_frequency_denominator(monkeypatch):
    original=mod._fit
    def fail_second(x,y,C,alpha,seed,*args):
        if seed==124:raise ConvergenceWarning('second repeat')
        return original(x,y,C,alpha,seed,*args)
    monkeypatch.setattr(mod,'_fit',fail_second)
    r=call(n_repeats=2,cs=[.5])
    assert r['diagnostics'].enet_n_completed_repeats.eq(1).all()
    assert not r['diagnostics'].enet_evaluable.any()
    assert r['df'].loc[~r['df'].enet_constant,'enet_coef'].isna().all()
    assert not r['repeat_coefficients'].empty


@pytest.mark.parametrize('kw',[{'sample_column':None},{'sample_column':'celltype'}, {'nfolds':2},
    {'n_repeats':True},{'alpha':0},{'alpha':1.1},{'cs':[]},{'cs':[0]},{'cs':[True]},
    {'cs':[1,1]},{'cs':['1']},{'class_balance':1},{'random_seed':-1},{'tol':0},
    {'selection_rule':'lambda.1se'},{'min_selection_frequency':-1},{'max_iter':0}])
def test_invalid_settings(kw):
    with pytest.raises((ValueError,TypeError)):call(**kw)


def test_na_negative_inf_barcode_and_single_group():
    a,m=fixture()
    for value in [np.nan,np.inf,-1.]:
        b=a.copy();b.iloc[0,0]=value
        with pytest.raises(ValueError):call(b,m)
    with pytest.raises(ValueError):call(a.iloc[:-1],m)
    m['celltype']='A'
    with pytest.raises(ValueError,match='two observed'):call(a,m)


def test_real_solver_nonconvergence_is_reported():
    r=call(n_repeats=1,cs=[.5],max_iter=1)
    assert not r['diagnostics'].enet_evaluable.any()
    assert r['diagnostics'].enet_reason.eq('solver_not_converged').all()
    assert not r['df'].enet_selected.any()


def test_frequency_zero_not_selected_even_at_zero_threshold():
    r=call(n_repeats=1,cs=[1e-6],min_selection_frequency=0)
    assert r['diagnostics'].enet_evaluable.all()
    assert r['df'].enet_selection_frequency.eq(0).all()
    assert not r['df'].enet_selected.any()


def test_multiclass_one_vs_rest_and_pipeline_entry():
    from sctidy.pipeline import exec_pipeline
    a,m=fixture();m['celltype']=m.celltype.astype(str)
    m.loc[m.index[::3],'celltype']='C'
    ns=exec_pipeline("r = auc >>> select_pyscenic_elastic_net(metadata, n_repeats=1, cs=[0.5], tol=1e-4)",
        {'auc':a,'metadata':m,'select_pyscenic_elastic_net':select_pyscenic_elastic_net})
    r=ns['r']
    assert r['diagnostics'].enet_evaluable.all()
    assert set(r['df'].cell_group)=={'A','B','C'}
    for group,q in r['df'].groupby('cell_group',observed=True):
        assert q.enet_n_case.eq(m.celltype.eq(group).sum()).all()
        assert (q.enet_n_case+q.enet_n_control).eq(len(a)).all()
