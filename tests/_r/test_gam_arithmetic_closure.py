"""Frozen original-R primitive/reduction references; no foreign runtime."""
from pathlib import Path
import json
import numpy as np
import pytest
from sctidy._r import gam_cs as gam
DATA=Path(__file__).resolve().parents[1].joinpath('data')
DOT=np.load(DATA/'gam_long_ddot_r_reference.npz')
TRD=np.load(DATA/'gam_blocked_reduction_r_reference.npz')

def assert_bits(a,b):
    np.testing.assert_array_equal(np.asarray(a,dtype=np.float64).view(np.uint64),np.asarray(b,dtype=np.float64).view(np.uint64))

@pytest.mark.parametrize('n',range(161))
@pytest.mark.parametrize('seed',range(1,5))
def test_original_r_long_ddot(n,seed):
    key=f'{n}_{seed}'
    assert_bits(gam.short_dot(DOT[key+'_x'],DOT[key+'_y']),DOT[key+'_z'])

@pytest.mark.parametrize('k',[31,32,33,40,50,64,80,99])
@pytest.mark.parametrize('kind',['regular','repeated','uneven'])
def test_original_r_blocked_reduction(k,kind):
    key=f'{k}-{kind}'
    d,e,t,a=gam.reduction(TRD[key+'_input'])
    for name,value in [('a',a),('d',d),('e',e[:-1]),('tau',t)]:assert_bits(value,TRD[key+'_'+name])

CASES=json.loads((DATA/'gam_high_k_r_reference.json').read_text())['cases']
@pytest.mark.parametrize('case',CASES,ids=lambda c:c['id'])
def test_above_oracle_range_stays_blocked(case):
    # Approximate high-k agreement is covered by test_gam_high_k_public.
    # Each input must still reject dimensions beyond the validated range.
    with pytest.raises(ValueError,match='3 through 99'):
        gam.fit_cs(case['x'],case['y'],k=100)

EVR=np.load(DATA/'gam_dsyevr_reduction_r_reference.npz')
@pytest.mark.parametrize('k',[31,32,33,40,50,64,80,99])
@pytest.mark.parametrize('kind',['regular','repeated','uneven'])
def test_original_r_dsyevr_workspace_reduction(k,kind):
    key=f'{k}-{kind}'
    d,e,t,a=gam.reduction(TRD[key+'_input'],block_size=28)
    for name,value in [('a',a),('d',d),('e',e[:-1]),('tau',t)]:assert_bits(value,EVR[key+'_'+name])
