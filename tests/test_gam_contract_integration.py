"""Actual production arithmetic, fitting and plotting acceptance regressions."""
import importlib.util
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import pytest
ROOT=Path(__file__).resolve().parents[1]
DOC=ROOT/'tests/fixtures/gam'
def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module
sys.path.insert(0,str(DOC))
try:proposed=load('_gam_cs_current',ROOT/'sctidy/_r/gam_cs.py')
finally:sys.path.pop(0)
plotting=load('_gam_plot_current',ROOT/'sctidy/trajectory/monocle2_plotting.py')
FIXTURE=json.loads((ROOT/'tests/data/gam_contract_matrix.json').read_text())

@pytest.mark.parametrize('case',FIXTURE['cases'],ids=lambda c:c['id'])
def test_public_original_mgcv_full_fit(case):
    x=np.linspace(0,1,160)
    if case['kind']=='repeated':x=np.round(x*30)/30
    if case['kind']=='uneven':x=x**3
    y=np.sin(6*x)+np.random.default_rng(case['seed']).normal(0,.1,160)
    _,m=proposed.fit_cs(x,y,k=case['k'])
    pred,_,half=m.predict(None,{'x':np.linspace(-.1,1.1,81)},ci=True)
    errors={'prediction':np.max(abs(pred-case['fit']))/np.std(y),
        'se':np.max(abs(half/1.959963984540054-case['se']))/np.std(y),
        'edf':abs(m.edf-case['edf']),'scale':abs(m.scale/case['scale']-1),
        'lambda':abs(m.overall_penalties[0].lam/case['sp']-1),
        'negative_reml':abs(-m.get_reml()-case['negative_reml'])}
    for name,value in errors.items():assert np.isfinite(value) and value<=FIXTURE['limits'][name],errors
    assert m.mp==case['mp']

@pytest.mark.parametrize('k',[6,20,26,28,30])
@pytest.mark.parametrize('mode',['overall','by_state'])
def test_public_plot_uses_same_multik_fit(monkeypatch,k,mode):
    import matplotlib.pyplot as plt
    monkeypatch.setitem(sys.modules,'sctidy._r.gam_cs',proposed)
    x=np.linspace(0,1,120);y=np.sin(6*x)+.02*np.cos(35*x)
    cells=[f'c{i}' for i in range(len(x))]
    state=np.where(np.arange(len(x))<60,'1','2')
    expr=pd.DataFrame([y],index=['g'],columns=cells)
    meta=pd.DataFrame({'cell_id':cells,'Pseudotime':x,'State':state})
    features=pd.DataFrame({'gene_short_name':['G']},index=['g'])
    out=plotting.plot_monocle2_gene_trends(expr,meta,features,['G'],['1','2'],smooth_method='gam',gam_k=k,trend_mode=mode,show_curve_outline=False)
    curve=pd.concat([layer._data for layer in out.layers[-2:]],ignore_index=True) if mode=='by_state' else out.layers[-1]._data
    for _,part in curve.groupby('state_value',observed=True) if mode=='by_state' else [(None,curve)]:
        mask=np.ones(len(x),dtype=bool) if mode=='overall' else state==str(part.state_value.iloc[0])
        _,m=proposed.fit_cs(x[mask],y[mask],k=k)
        pred,_,_=m.predict(None,{'x':part.Pseudotime.to_numpy()})
        np.testing.assert_allclose(part.expression,pred,atol=1e-12,rtol=0)
    out.draw();plt.close('all')

@pytest.mark.parametrize('k',[True,None,100,3.5])
def test_public_k_checks(k):
    with pytest.raises(ValueError):proposed.fit_cs(np.arange(160.),np.sin(np.arange(160.)),k=k)

@pytest.mark.parametrize('x,y',[(np.ones((4,4)),np.arange(16.)),([0,1,2],[0,1]),([0,1,np.nan],[0,1,2]),([0,1,2],[0,np.inf,2]),([0,1,2],[1,1,1]),([0,0,1,1],[1,2,3,4])])
def test_public_data_checks(x,y):
    with pytest.raises(ValueError):proposed.fit_cs(x,y,k=3)

@pytest.mark.parametrize('k',[True,None,2,31,3.5])
def test_public_plot_checks_dimension(k):
    with pytest.raises(ValueError):
        plotting.plot_monocle2_gene_trends(None,None,None,['G'],['1'],smooth_method='gam',gam_k=k)

def test_public_direct_constructor_checks():
    with pytest.raises(ValueError,match='one-dimensional'):proposed.CardinalCS(np.ones((5,5)),3)
    with pytest.raises(ValueError,match='3 through 99'):proposed.CardinalCS(np.arange(160.),100)


def test_contract_kernel_integer_matrix_is_converted_before_reduction():
    kernel=proposed
    a=np.array([[12,-24,12],[-24,48,-24],[12,-24,12]])
    wi,zi=kernel.eigen(a);wf,zf=kernel.eigen(a.astype(float))
    np.testing.assert_array_equal(wi,wf);np.testing.assert_array_equal(zi,zf)
