"""Focused report-generation tests; no method worker is executed."""
import copy
import numpy as np
import pandas as pd
import pytest
from summarize import DATASETS, METHODS, select_suite, aligned_predictions

def fake_suite():
 pairs=[(d,42) for d in DATASETS]+[(d,s) for d in DATASETS if d!='pbmc-ch' for s in [17,2026]]
 return [dict(run_id=f'{d}-{s}',dataset=d,seed=s,method=m,status='ok') for d,s in pairs for m in METHODS]

def test_suite_uses_log_not_best_score():
 suite=fake_suite();pilot=dict(suite[0],run_id='pilot',average_precision=1.)
 assert select_suite([pilot]+suite,suite)==suite

def test_suite_rejects_reordering_or_missing_records():
 suite=fake_suite();bad=copy.deepcopy(suite);bad[0],bad[1]=bad[1],bad[0]
 with pytest.raises(ValueError):select_suite(suite,bad)
 with pytest.raises(ValueError):select_suite(suite[:-1],suite)

def test_prediction_alignment_shuffle_and_rejections():
 p=pd.DataFrame({'cell_id':['b','a'],'score':[.8,.2],'class':['doublet','singlet']})
 aligned=aligned_predictions(p,['a','b']);assert aligned.score.tolist()==[.2,.8]
 with pytest.raises(ValueError):aligned_predictions(p,['a','c'])
 with pytest.raises(ValueError):aligned_predictions(pd.concat([p,p.iloc[[0]]]),['a','b'])
 p.loc[0,'class']='other'
 with pytest.raises(ValueError):aligned_predictions(p,['a','b'])

def test_generated_tables_and_conclusions():
 from pathlib import Path
 base=Path(__file__).parent
 primary=pd.read_csv(base/'results/primary.csv');attempts=pd.read_csv(base/'results/all_attempts.csv');repeat=pd.read_csv(base/'results/repeat_seeds.csv')
 assert len(primary)==15 and len(repeat)==36 and len(attempts)==45
 assert (attempts.status=='ok').sum()==44 and (attempts.scope=='suite').sum()==39
 assert primary.coverage.eq(1).all() and primary.call_coverage.eq(1).all()
 pairs=pd.read_csv(base/'results/paired_ap.csv')
 assert pairs[pairs.dataset=='hm-6k'].ap_difference.lt(0).all()
 assert pairs[pairs.dataset!='hm-6k'].ap_difference.gt(0).all()
 assert repeat[(repeat.dataset=='hm-6k') & (repeat.method=='sctidy')].average_precision.min()==pytest.approx(.8764943654575955)
