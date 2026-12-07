"""remove_sample_doublets: scDblFinder scoring + removal for one sample or a sample mapping."""
import warnings

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import sctidy as st
from sctidy.sc_doublets import remove_doublets, remove_sample_doublets, run_scdblfinder
from sctidy.sc_tidy_object import ScTidyObject


def _sample(name, n=150, seed=0):
    rng = np.random.default_rng(seed)
    counts = sp.csr_matrix(rng.poisson(rng.lognormal(0., 1., (n, 120))).astype(np.float32))
    obs = pd.DataFrame({'sample_id': [name] * n}, index=[f'{name}_c{i:03}' for i in range(n)])
    a = ad.AnnData(counts.copy(), obs=obs,
                   var=pd.DataFrame(index=[f'g{j:03}' for j in range(counts.shape[1])]))
    a.layers['counts'] = counts
    return a


def _quiet(fn, *args, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return fn(*args, **kw)


def _manual(a, **kw):
    scored = _quiet(run_scdblfinder, a, source='layer:counts', library_column='sample_id', **kw)
    return _quiet(remove_doublets, scored, method='scdblfinder')


def test_single_object_matches_the_manual_chain():
    a = _sample('S1')
    before = a.obs.copy(deep=True)
    got = _quiet(remove_sample_doublets, a)
    want = _manual(a)
    assert isinstance(got, ScTidyObject)
    assert got.adata.obs_names.tolist() == want.obs_names.tolist()
    assert got.adata.n_obs < a.n_obs
    for column in ('scDblFinder_score', 'scDblFinder_class'):
        pd.testing.assert_series_equal(got.adata.obs[column], want.obs[column])
    assert (got.adata.obs['scDblFinder_class'] == 'singlet').all()
    assert 'scdblfinder' in got.adata.uns['sctidy']
    pd.testing.assert_frame_equal(a.obs, before)                    # input untouched


def test_mapping_returns_one_object_per_sample_in_order():
    samples = {'S2': _sample('S2', seed=2), 'S1': ScTidyObject(_sample('S1', seed=1))}
    got = _quiet(remove_sample_doublets, samples, scdblfinder_arguments={'expected_doublet_rate': .05})
    assert list(got) == ['S2', 'S1']
    for name, obj in samples.items():
        a = obj.adata if isinstance(obj, ScTidyObject) else obj
        want = _manual(a, expected_doublet_rate=.05)
        assert isinstance(got[name], ScTidyObject)
        assert got[name].adata.obs_names.tolist() == want.obs_names.tolist()
        assert {'scDblFinder_score', 'scDblFinder_class'} <= set(got[name].adata.obs)


def test_top_level_export():
    assert st.remove_sample_doublets is remove_sample_doublets


@pytest.mark.parametrize('data, kw, error, match', [
    ({}, {}, ValueError, 'empty'),
    ('not data', {}, TypeError, 'AnnData or ScTidyObject'),
    (None, {'library_column': 'batch'}, KeyError, "'batch'"),
    (None, {'scdblfinder_arguments': {'source': 'X'}}, ValueError, 'source'),
    (None, {'scdblfinder_arguments': [('n_iter', 2)]}, TypeError, 'dict'),
])
def test_invalid_input(data, kw, error, match):
    with pytest.raises(error, match=match):
        remove_sample_doublets(_sample('S1') if data is None else data, **kw)


def test_sc_tidy_dict_method_batch():
    from sctidy.sc_tidy_dict import ScTidyDict
    samples = ScTidyDict(S2=ScTidyObject(_sample('S2', seed=2)), S1=ScTidyObject(_sample('S1', seed=1)))
    got = _quiet(samples.remove_sample_doublets, source='layer:counts', library_column='sample_id')
    assert type(got) is ScTidyDict and list(got) == ['S2', 'S1']
    for name, obj in got.items():
        assert isinstance(obj, ScTidyObject)
        want = _manual(samples[name].adata)
        assert obj.obs_names.equals(want.obs_names)
    assert all(samples[k].n_obs == 150 for k in samples)       # inputs untouched
    picked = got.pick_sub_dict('S1')
    assert list(picked) == ['S1'] and picked['S1'] is got['S1']
