"""Synthetic official-backend oracles for portable UCell rank records."""
from copy import deepcopy

import anndata as ad
import numpy as np
import pandas as pd
from sctidy._vendor import pyucell as backend
import pytest
from scipy import sparse

from sctidy.core.tidy_object import sctidy_object
from sctidy.pp.ucell_scoring import add_ucell_score, score_ucell_bulk

from tests._ucell_r_reference import r_rank_matrix, r_ucell_scores


def data():
    return ad.AnnData(np.array([[4., 4., 1., 0.], [0., 2., 2., 3.], [0., 0., 0., 0.]]),
                      obs=pd.DataFrame(index=['c1', 'c2', 'c3']),
                      var=pd.DataFrame(index=['A', 'B', 'C', 'D']))


SIG = {'mixed': ['A+', 'C-'], 'negative': ['B-'], 'missing': ['D', 'absent']}


@pytest.mark.parametrize('storage', [np.asarray, sparse.csr_matrix, sparse.csc_matrix])
@pytest.mark.parametrize('ties', ['average', 'min', 'max', 'dense', 'ordinal'])
@pytest.mark.parametrize('missing', ['impute', 'skip'])
@pytest.mark.parametrize('max_rank', [2, 7])
def test_official_oracle(storage, ties, missing, max_rank):
    a = data()
    a.X = storage(a.X)
    kwargs = dict(signatures=SIG, max_rank=max_rank, ties_method=ties,
                  missing_genes=missing, w_neg=.7, chunk_size=2)
    # Tiny panel: zero tie blocks can rank <= max_rank, so the reference is the
    # R UCell dense-rank semantics followed by the vendored backend.
    expected = r_ucell_scores(a.X, list(a.var_names), SIG, max_rank, ties, missing, .7)
    with pytest.warns(UserWarning, match='absent'):
        scored = add_ucell_score(a, **kwargs, store_ranks=True)
    record = scored.uns['ucell_ranks']
    assert sparse.isspmatrix_csr(record['matrix'])
    assert record['matrix'].shape == (4, 3)
    np.testing.assert_array_equal(record['matrix'].toarray(), r_rank_matrix(a.X, max_rank, ties))
    with pytest.warns(UserWarning):
        reused = add_ucell_score(a, **kwargs, ranks=record)
    for name in SIG:
        np.testing.assert_allclose(scored.obs[name + '_UCell'], expected[name], rtol=1e-14, atol=1e-15)
        np.testing.assert_array_equal(reused.obs[name + '_UCell'], scored.obs[name + '_UCell'])
    assert not a.uns and not a.layers and len(a.obs.columns) == 0
    assert 'ucell_ranks' not in reused.uns


def test_raw_h5ad_roundtrip_and_official_reuse(tmp_path):
    a = data()
    a.raw = ad.AnnData(np.array([[2., 2.], [0., 3.], [0., 0.]]),
                       obs=a.obs.copy(), var=pd.DataFrame(index=['R1', 'R2']))
    result = add_ucell_score(a, source='raw', signatures={'r': ['R1']}, store_ranks=True)
    path = tmp_path / 'ranks.h5ad'
    result.write_h5ad(path)
    restored = ad.read_h5ad(path)
    record = restored.uns['ucell_ranks']
    assert record['feature_ids'].tolist() == ['R1', 'R2']
    assert record['obs_ids'].tolist() == a.obs_names.tolist()
    assert record['matrix'].shape == (2, 3)
    assert 1.5 in record['matrix'].data
    work = restored.raw.to_adata()
    backend.compute_scores_from_ranks(work, record['matrix'], {'r': ['R1']})
    np.testing.assert_array_equal(work.obs.r_UCell, restored.obs.r_UCell)
    with pytest.warns(UserWarning, match='authenticate'):
        reused = add_ucell_score(a, source='raw', signatures={'r': ['R1']}, ranks=record)
    np.testing.assert_array_equal(reused.obs.r_UCell, restored.obs.r_UCell)
    assert a.raw.var_names.tolist() == ['R1', 'R2'] and not a.uns


def test_facade_view_inplace_and_record_isolation():
    a = data()
    obj = sctidy_object(a)
    out = add_ucell_score(obj, signatures={'s': ['A']}, store_ranks=True)
    assert isinstance(out, sctidy_object) and not obj._adata.uns
    record = out.adata.uns['ucell_ranks']
    with pytest.warns(UserWarning):
        stored = add_ucell_score(a, signatures={'s': ['A']}, ranks=record, store_ranks=True)
    stored.uns['ucell_ranks']['matrix'].data[:] = 0
    assert record['matrix'].data.max() > 0
    view = a[:2, :]
    scored = add_ucell_score(view, signatures={'s': ['A']}, store_ranks=True)
    assert not scored.is_view and not a.uns
    with pytest.raises(ValueError, match='view'):
        add_ucell_score(view, signatures={'s': ['A']}, store_ranks=True, inplace=True)
    assert add_ucell_score(obj, signatures={'s': ['A']}, store_ranks=True, inplace=True) is obj
    assert 'ucell_ranks' in a.uns


@pytest.mark.parametrize('change', [
    'missing_field', 'extra_field', 'schema_version', 'source', 'ties_method', 'max_rank',
    'feature_order', 'obs_order', 'feature_duplicate', 'obs_duplicate', 'feature_blank',
    'axis_ndim', 'transpose', 'dense', 'csc', 'nan', 'inf', 'negative', 'too_large',
    'subunit', 'complex', 'duplicate_csr',
])
def test_tampering_rejected_before_backend(monkeypatch, change):
    a = data()
    record = deepcopy(add_ucell_score(a, signatures={'s': ['A']}, store_ranks=True,
                                     max_rank=3).uns['ucell_ranks'])
    if change == 'missing_field':
        del record['source']
    elif change == 'extra_field':
        record['extra'] = 1
    elif change in ('schema_version', 'max_rank'):
        record[change] += 1
    elif change in ('source', 'ties_method'):
        record[change] = 'other'
    elif change in ('feature_order', 'obs_order'):
        key = 'feature_ids' if change.startswith('feature') else 'obs_ids'
        record[key] = record[key][::-1]
    elif change in ('feature_duplicate', 'obs_duplicate'):
        key = 'feature_ids' if change.startswith('feature') else 'obs_ids'
        record[key][1] = record[key][0]
    elif change == 'feature_blank':
        record['feature_ids'][0] = ''
    elif change == 'axis_ndim':
        record['feature_ids'] = record['feature_ids'][:, None]
    elif change == 'transpose':
        record['matrix'] = record['matrix'].T.tocsr()
    elif change in ('dense', 'csc'):
        record['matrix'] = (record['matrix'].toarray() if change == 'dense' else
                            record['matrix'].tocsc())
    elif change == 'duplicate_csr':
        record['matrix'] = sparse.csr_matrix(([1., 2.], [0, 0], [0, 2, 2, 2, 2]), shape=(4, 3))
    else:
        value = {'nan': np.nan, 'inf': np.inf, 'negative': -1., 'too_large': 4.,
                 'subunit': .5, 'complex': 1j}[change]
        if change == 'complex':
            record['matrix'] = record['matrix'].astype(complex)
        record['matrix'].data[0] = value

    def fail(*args, **kwargs):
        pytest.fail('Invalid records must fail before any backend call')
    monkeypatch.setattr(backend, 'get_rankings', fail)
    monkeypatch.setattr(backend, 'compute_scores_from_ranks', fail)
    monkeypatch.setattr(backend, 'compute_ucell_scores', fail)
    with pytest.raises((ValueError, TypeError)):
        add_ucell_score(a, signatures={'s': ['A']}, ranks=record, max_rank=3, inplace=True)
    assert not a.uns and len(a.obs.columns) == 0


@pytest.mark.parametrize('collision', ['score', 'ranks'])
def test_storage_collisions_and_explicit_reuse(monkeypatch, collision):
    a = data()
    if collision == 'score':
        a.obs['s_UCell'] = 42.
    else:
        a.uns['ucell_ranks'] = {'old': 'not implicitly reused'}
    original = backend.get_rankings
    def fail(*args, **kwargs):
        pytest.fail('Collision must fail before ranking')
    monkeypatch.setattr(backend, 'get_rankings', fail)
    with pytest.raises(ValueError, match='exists'):
        add_ucell_score(a, signatures={'s': ['A']}, store_ranks=True, overwrite=False)
    monkeypatch.setattr(backend, 'get_rankings', original)
    out = add_ucell_score(a, signatures={'s': ['A']}, store_ranks=True, overwrite=True)
    assert sparse.isspmatrix_csr(out.uns['ucell_ranks']['matrix'])
    if collision == 'ranks':
        assert a.uns['ucell_ranks'] == {'old': 'not implicitly reused'}
        default = add_ucell_score(a, signatures={'s': ['A']})
        assert default.uns['ucell_ranks'] == a.uns['ucell_ranks']


def test_chunking_performance_parameters_and_source(monkeypatch):
    a = data()
    seen = []
    ranker, scorer = backend.get_rankings, backend.compute_scores_from_ranks
    def rank(x, **kwargs):
        seen.append(('rank', x.shape[0]))
        return ranker(x, **kwargs)
    def score(x, ranks, **kwargs):
        seen.append(('score', x.n_obs))
        return scorer(x, ranks, **kwargs)
    monkeypatch.setattr(backend, 'get_rankings', rank)
    monkeypatch.setattr(backend, 'compute_scores_from_ranks', score)
    with pytest.raises(ValueError, match='n_jobs=1'):
        add_ucell_score(a, signatures={'s': ['A']}, store_ranks=True, n_jobs=2)
    assert not seen
    a.layers['counts'] = a.X.copy()
    out = add_ucell_score(a, source='layer:counts', signatures={'s': ['A']},
                          store_ranks=True, chunk_size=2)
    assert seen == [('rank', 2), ('rank', 1), ('score', 2), ('score', 1)]
    record = out.uns['ucell_ranks']
    assert record['source'] == 'layer:counts'
    seen.clear()
    with pytest.warns(UserWarning):
        add_ucell_score(a, source='layer:counts', signatures={'s': ['A']}, ranks=record, chunk_size=1)
    assert seen == [('score', 1)] * 3
    with pytest.raises(ValueError, match='source'):
        add_ucell_score(a, signatures={'s': ['A']}, ranks=record)


def test_bulk_schema_and_record_reuse():
    a = data()
    frame = pd.DataFrame(a.X.T, index=a.var_names, columns=a.obs_names)
    before = frame.copy(deep=True)
    default = score_ucell_bulk(frame, signatures={'s': ['A']})
    stored = score_ucell_bulk(frame, signatures={'s': ['A']}, store_ranks=True)
    assert list(default) == ['sample_scores', 'module_scores', 'group_scores']
    assert list(stored) == list(default) + ['ranks']
    metadata = pd.DataFrame({'sample_id': a.obs_names, 'groups_': ['g', 'g', 'h']})
    with pytest.warns(UserWarning):
        reused = score_ucell_bulk(frame, signatures={'s': ['A']}, ranks=stored['ranks'],
                                   sample_metadata=metadata, store_ranks=True)
    for name in ('sample_scores', 'module_scores'):
        pd.testing.assert_frame_equal(default[name], stored[name])
    np.testing.assert_array_equal(default['sample_scores'].s_UCell, reused['sample_scores'].s_UCell)
    assert reused['group_scores'] is not None and not any(isinstance(v, ad.AnnData) for v in reused.values())
    pd.testing.assert_frame_equal(frame, before)


@pytest.mark.parametrize('value', [1, np.bool_(True), None, 'yes'])
def test_store_ranks_strict_bool(value):
    with pytest.raises(TypeError, match='store_ranks'):
        add_ucell_score(data(), signatures={'s': ['A']}, store_ranks=value)
