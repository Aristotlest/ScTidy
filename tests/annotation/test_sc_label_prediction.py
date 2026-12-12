"""Independent tiny arithmetic oracles for bounded predictive label transfer."""
import numpy as np
import pandas as pd
import anndata as ad
import pytest
from scipy import sparse
from pandas.testing import assert_frame_equal

from sctidy.annotation import label_prediction as lp
from sctidy.core.tidy_object import sctidy_object


def fixture():
    a = ad.AnnData(np.array([[-2., 0], [-1., 0], [1., 0], [2., 0]]),
        obs=pd.DataFrame({'label': ['A', 'A', 'B', 'B']}, index=['r0', 'r1', 'r2', 'r3']),
        var=pd.DataFrame(index=['f1', 'f2']))
    b = ad.AnnData(np.array([[1.1, 0], [-1.1, 0]]),
        obs=pd.DataFrame(index=['q0', 'q1']), var=pd.DataFrame(index=['f1', 'f2']))
    return a, b


def predict(a, b, **kw):
    args = dict(label_column='label', reference_source='X', query_source='X',
        same_scale=True, scale_description='shared signed linear units', n_components=1, n_neighbors=1)
    args.update(kw)
    return lp.predict_cell_labels(a, b, **args)


def test_hand_oracle_and_nonmutation():
    a, b = fixture()
    ax, bx, ao, bo = a.X.copy(), b.X.copy(), a.obs.copy(), b.obs.copy()
    out = predict(a, b)
    assert out.winning_label.tolist() == ['B', 'A']
    assert out.predicted_label.tolist() == ['B', 'A']
    assert out.vote_support.tolist() == [1., 1.]
    assert out.vote_margin.tolist() == [1., 1.]
    assert out.index.tolist() == ['q0', 'q1'] and out.index.name == 'obs_id'
    np.testing.assert_array_equal(a.X, ax); np.testing.assert_array_equal(b.X, bx)
    assert_frame_equal(a.obs, ao); assert_frame_equal(b.obs, bo)
    assert_frame_equal(out, predict(a[[3, 1, 0, 2]], b))
    assert_frame_equal(out, predict(a, b[:, [1, 0]]))
    extreme = ad.concat([b, ad.AnnData(np.array([[999., 0]]),
        obs=pd.DataFrame(index=['extreme']), var=b.var.copy())])
    assert_frame_equal(out, predict(a, extreme).iloc[:2])


def test_margin_threshold_rejects_without_changing_votes():
    a, b = fixture()
    out = predict(a, b, n_neighbors=3, min_score_margin=0.5)
    assert out.winning_label.tolist() == ['B', 'A']
    assert out.predicted_label.isna().all()
    assert out.attrs[lp._KEY]['min_score_margin'] == 0.5
    applied = lp.apply_cell_label_prediction(b, out)
    assert applied.obs.label_prediction_winning_label.tolist() == ['B', 'A']
    assert applied.obs.label_prediction_predicted_label.isna().all()


def test_ties_zero_and_threshold():
    a, b = fixture()
    a.X[:, 0] = [-1, -1, 1, 1]
    a.obs['label'] = ['b', 'a', 'b', 'a']
    b.X[:, 0] = [0, -1]
    out = predict(a, b, n_neighbors=2, min_support=.5)
    assert out.winning_label.tolist() == ['a', 'a']
    assert out.vote_support.tolist() == [.5, .5]
    assert out.vote_margin.tolist() == [0., 0.]
    assert out.assigned.all()
    rejected = predict(a, b, n_neighbors=2, min_support=.50001)
    assert rejected.predicted_label.isna().all()
    assert rejected.winning_label.tolist() == ['a', 'a']
    assert_frame_equal(out, predict(a[[3, 2, 1, 0]], b, n_neighbors=2, min_support=.5))
    # At k=1 the canonical r0 wins even though r1 has lexical-smaller class.
    assert predict(a, b).winning_label.tolist() == ['b', 'b']


def test_integer_zero_unused_categories_equal_ids():
    a, b = fixture()
    a.obs['label'] = pd.array([0, 0, 1, 1], dtype='Int64')
    b.obs_names = ['r0', 'r1']
    out = predict(a, b)
    assert out.winning_label.tolist() == [1, 0]
    a.obs['label'] = pd.Categorical(['A', 'A', 'B', 'B'], categories=['unused', 'B', 'A'])
    assert predict(a, b).attrs[lp._KEY]['classes'] == ['A', 'B']


@pytest.mark.parametrize('labels', [[0, '0', 1, 1], [True, False, True, False], [0., 0., 1., 1.], ['A', None, 'B', 'B'], ['A', ' ', 'B', 'B']])
def test_bad_labels_before_matrix(labels, monkeypatch):
    a, b = fixture(); a.obs['label'] = labels
    monkeypatch.setattr(lp, '_dense', lambda *a, **k: pytest.fail('matrix reached'))
    with pytest.raises(ValueError): predict(a, b)


def test_raw_features_and_sparse_budget(monkeypatch):
    a, b = fixture()
    a.layers['counts'] = sparse.csr_matrix(a.X)
    b.raw = b[:, [1, 0]].copy()
    out = predict(a, b, reference_source='layer:counts', query_source='raw')
    assert out.winning_label.tolist() == ['B', 'A']
    assert out.attrs[lp._KEY]['features'] == ['f1', 'f2']
    assert predict(a, b, features=['f2', 'f1']).attrs[lp._KEY]['features'] == ['f2', 'f1']
    with pytest.raises(ValueError): predict(a, b, features=['missing'])
    monkeypatch.setattr(sparse.csr_matrix, 'toarray', lambda *a, **k: pytest.fail('densified'))
    with pytest.raises(ValueError, match='before materialization'):
        predict(a, b, reference_source='layer:counts', max_dense_bytes=1)


def test_raw_duplicate_axis():
    a, b = fixture(); raw = b.copy(); raw.var_names = ['same', 'same']; b.raw = raw
    with pytest.raises(ValueError, match='unique'): predict(a, b, query_source='raw')


@pytest.mark.parametrize('kw', [dict(n_components=0), dict(n_components=2), dict(n_neighbors=0), dict(n_neighbors=5), dict(n_neighbors=True), dict(max_dense_bytes=True), dict(random_seed=True), dict(random_seed=-1), dict(random_seed=2**32), dict(same_scale=False), dict(scale_description=' '), dict(min_support=np.nan)])
def test_parameter_rejections(kw):
    a, b = fixture()
    with pytest.raises(ValueError): predict(a, b, **kw)
    with pytest.raises(ValueError): predict(a, b, min_score_margin=1.1)


def test_seed_passthrough(monkeypatch):
    a, b = fixture(); original = lp.PCA; calls = []
    def factory(**kw):
        calls.append(kw); return original(**kw)
    monkeypatch.setattr(lp, 'PCA', factory)
    seed = np.int64(17)
    assert predict(a, b, random_seed=seed).attrs[lp._KEY]['random_state'] == 17
    assert calls[-1]['random_state'] is seed
    predict(a, b)
    assert calls[-1]['random_state'] == 42
    assert calls[-1]['svd_solver'] == 'full' and calls[-1]['whiten'] is False


def test_degenerate_nonfinite_and_class_guard():
    a, b = fixture(); a.X[:] = 0
    with pytest.raises(ValueError, match='degenerate'): predict(a, b)
    a, b = fixture(); b.X[0, 0] = np.inf
    with pytest.raises(ValueError, match='nonfinite'): predict(a, b)
    a, b = fixture(); a.obs['label'] = 'A'
    with pytest.raises(ValueError, match='two observed'): predict(a, b)


def rich_query():
    a, b = fixture()
    b.obs['cat'] = pd.Categorical(['level', None], categories=['unused', 'level'], ordered=True)
    b.obs['number'] = pd.array([1, None], dtype='Int64')
    b.obs['nested'] = [{'x': [1]}, {'x': [2]}]
    b.obs.attrs = {'x': [1]}; b.var['nested'] = [{'x': [1]}, {'x': [2]}]
    b.var.attrs = {'x': [1]}; b.uns['nested'] = {'x': [1]}
    b.layers['counts'] = sparse.csr_matrix(b.X)
    b.obsm['old'] = np.ones((2, 1)); b.obsp['graph'] = sparse.eye(2).tocsr()
    b.varm['frame'] = pd.DataFrame({'v': [{'x': [1]}, {'x': [2]}]}, index=b.var_names)
    b.varm['frame'].attrs = {'x': [1]}; b.raw = b.copy()
    return a, b


def test_apply_na0_isolation_and_inplace():
    a, b = rich_query(); table = predict(a, b); before = lp._copy_uns(b.obs)
    out = lp.apply_cell_label_prediction(b, table.iloc[::-1])
    assert_frame_equal(out.obs[before.columns], before)
    assert out.obs.label_prediction_predicted_label.tolist() == ['B', 'A']
    out.obs.iloc[0, out.obs.columns.get_loc('nested')]['x'].append(9)
    out.obs.attrs['x'].append(9); out.var.attrs['x'].append(9)
    out.var.iloc[0, 0]['x'].append(9); out.uns['nested']['x'].append(9)
    out.varm['frame'].iloc[0, 0]['x'].append(9)
    out.varm['frame'].attrs['x'].append(9)
    out.raw.var.iloc[0, 0]['x'].append(9); out.raw.var.attrs['x'].append(9)
    out.raw.varm['frame'].iloc[0, 0]['x'].append(9)
    assert b.obs.iloc[0]['nested']['x'] == [1] and b.obs.attrs['x'] == [1]
    assert b.var.attrs['x'] == [1] and b.var.iloc[0, 0]['x'] == [1]
    assert b.uns['nested']['x'] == [1] and b.varm['frame'].attrs['x'] == [1]
    assert b.raw.var.iloc[0, 0]['x'] == [1] and b.raw.var.attrs['x'] == [1]
    assert b.raw.varm['frame'].iloc[0, 0]['x'] == [1]
    for key in b.layers: np.testing.assert_array_equal(out.layers[key].toarray(), b.layers[key].toarray())
    np.testing.assert_array_equal(out.X, b.X); np.testing.assert_array_equal(out.raw.X, b.raw.X)
    identities = [b.X, b.raw, b.layers['counts'], b.obsm['old'], b.obsp['graph'], b.uns, b.var]
    assert lp.apply_cell_label_prediction(b, table, inplace=True) is b
    assert all(x is y for x, y in zip(identities, [b.X, b.raw, b.layers['counts'], b.obsm['old'], b.obsp['graph'], b.uns, b.var]))


@pytest.mark.parametrize('damage', ['duplicate_ids', 'missing_ids', 'extra_ids', 'columns', 'support', 'margin', 'assigned', 'predicted', 'attrs', 'winner'])
def test_malformed_atomic(damage):
    a, b = rich_query(); table = predict(a, b); before = lp._copy_uns(b.obs)
    if damage == 'duplicate_ids': table.index = pd.Index(['q0', 'q0'], name='obs_id')
    if damage == 'missing_ids': table = table.iloc[:1]
    if damage == 'extra_ids': table.index = pd.Index(['q0', 'extra'], name='obs_id')
    if damage == 'columns': table.columns = ['winning_label'] * 5
    if damage == 'support': table.iloc[0, 2] = np.nan
    if damage == 'margin': table.iloc[0, 3] = 1.1
    if damage == 'assigned': table.iloc[0, 4] = False
    if damage == 'predicted': table.iloc[0, 1] = pd.NA
    if damage == 'attrs': table.attrs = {}
    if damage == 'winner': table['winning_label'] = [0, 'B']
    with pytest.raises((ValueError, TypeError)): lp.apply_cell_label_prediction(b, table, inplace=True)
    assert_frame_equal(b.obs, before)


def test_protection_overwrite_and_wrapper():
    a, b = fixture(); table = predict(a, b)
    b.obs['label_prediction_winning_label'] = 'old'
    with pytest.raises(ValueError): lp.apply_cell_label_prediction(b, table)
    b.uns['sctidy'] = {'defaults': {'idents': 'label_prediction_winning_label'}}
    with pytest.raises(ValueError): lp.apply_cell_label_prediction(b, table, overwrite=True)
    del b.uns['sctidy']; del b.obs['label_prediction_winning_label']
    wrapper = sctidy_object(b)
    assert_frame_equal(table, wrapper.predict_cell_labels(a, label_column='label', reference_source='X',
        query_source='X', same_scale=True, scale_description='shared signed linear units', n_components=1, n_neighbors=1))
    assert isinstance(wrapper.apply_cell_label_prediction(table), sctidy_object)
    assert not hasattr(lp, 'PredictCellLabels') and not hasattr(lp, 'ApplyCellLabelPrediction')
    with pytest.raises(ValueError): lp.apply_cell_label_prediction(b[:], table, inplace=True)
    b.obs['obs_id'] = b.obs_names
    with pytest.raises(ValueError): lp.apply_cell_label_prediction(b, table, overwrite=True)
