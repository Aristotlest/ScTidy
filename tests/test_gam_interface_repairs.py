"""Regression for the shipped GAM (_gam_cs) plotting interface; synthetic inputs only.

The joint-GAM (_gam_joint) interface tests moved to internal/research-gam in
batch U1 (2026-11-26).
"""
import builtins
import numpy as np
import pandas as pd
import pytest
from sctidy.trajectory.monocle2_plotting import plot_monocle2_gene_trends


def test_gam_native_render_and_import_message(monkeypatch):
    cells=[f'c{i}' for i in range(40)]
    meta=pd.DataFrame({'cell_id':cells,'Pseudotime':np.tile(np.arange(20),2),
                       'State':['1']*20+['2']*20})
    features=pd.DataFrame({'gene_short_name':['A']},index=['idA'])
    expr=pd.DataFrame([np.random.default_rng(42).normal(size=40)+np.sin(np.arange(40)/5)],
                       index=['idA'],columns=cells)
    result=plot_monocle2_gene_trends(expr,meta,features,['A'],['1','2'],smooth_method='gam')
    result.draw()
    original=builtins.__import__
    def unavailable(name,*args,**kwargs):
        if name=='sctidy._r.gam_cs': raise ImportError('synthetic unavailable internal module')
        return original(name,*args,**kwargs)
    monkeypatch.setattr(builtins,'__import__',unavailable)
    with pytest.raises(ImportError,match='internal _gam_cs') as err:
        plot_monocle2_gene_trends(expr,meta,features,['A'],['1','2'],smooth_method='gam')
    assert 'mssm' not in str(err.value)
