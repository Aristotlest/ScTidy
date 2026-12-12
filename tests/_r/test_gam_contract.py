"""Research-only arithmetic boundary and bounded fitting API regressions."""
import importlib.util
from pathlib import Path
import numpy as np
import pytest

ROOT=Path(__file__).resolve().parents[2]
P=ROOT/'tests/fixtures/gam/_gam_contract_candidate.py'
spec=importlib.util.spec_from_file_location('gam_contract_research',P)
candidate=importlib.util.module_from_spec(spec);spec.loader.exec_module(candidate)

@pytest.mark.parametrize('step',[7,9,10,14])
def test_saved_identical_symv_inputs(step):
    z=np.load(P.parent/f'run-20261111-contract/20-regular-first-dsymv-step{step}.npz')
    np.testing.assert_array_equal(candidate.short_symv(z['tau'],z['A'],z['v']),z['r'])

@pytest.mark.parametrize('k',[3,6,7,20,23,26,27,28,29,30])
def test_research_fit_interface(k):
    x=np.linspace(0,1,80);y=np.sin(6*x)+.03*np.cos(29*x)
    cs,model=candidate.fit_cs_research(x,y,k=k)
    assert len(cs.knots)==k
    pred,_,half=model.predict(None,{'x':np.linspace(-.1,1.1,13)},ci=True)
    assert pred.shape==half.shape==(13,)
    assert np.isfinite(pred).all() and np.isfinite(half).all()

@pytest.mark.parametrize('k',[True,2,31,3.5,None])
def test_research_rejects_invalid_dimension(k):
    with pytest.raises(ValueError):candidate.fit_cs_research(np.arange(40.),np.sin(np.arange(40.)),k=k)

@pytest.mark.parametrize('x,y',[(np.ones((4,4)),np.arange(16.)),([0,1,2],[0,1]),([0,1,np.nan],[0,1,2]),([0,1,2],[0,np.inf,2]),([0,1,2],[1,1,1]),([0,0,1,1],[1,2,3,4])])
def test_research_rejects_invalid_data(x,y):
    with pytest.raises(ValueError):candidate.fit_cs_research(x,y,k=3)
