import numpy as np
import pandas as pd
import anndata as ad
import pytest
from scipy import sparse

from sctidy.annotation.label_transfer import transfer_cell_labels
from sctidy.core.tidy_object import sctidy_object


def fixture():
    target = ad.AnnData(sparse.csr_matrix(np.arange(12).reshape(4, 3)),
        obs=pd.DataFrame({'old': [9, 8, 7, 6], 'nested': [[0] for _ in range(4)]},
                         index=['c2', 'c0', 'c4', 'c1']),
        var=pd.DataFrame(index=['g1', 'g2', 'g3']))
    target.layers['counts'] = target.X.copy()
    target.obsp['graph'] = sparse.csr_matrix(np.arange(16).reshape(4, 4))
    target.obsm['embedding'] = np.arange(8).reshape(4, 2)
    target.obsm['meta'] = pd.DataFrame({'payload': [{'x': [1]} for _ in range(4)]}, index=target.obs_names)
    target.varm['meta'] = pd.DataFrame({'payload': [{'x': [2]} for _ in range(3)]}, index=target.var_names)
    target.raw = ad.AnnData(sparse.csr_matrix(np.arange(20).reshape(4, 5)),
        obs=target.obs.copy(), var=pd.DataFrame(index=[f'r{i}' for i in range(5)]))
    target.raw.varm['meta'] = pd.DataFrame({'payload': [{'x': [3]} for _ in range(5)]}, index=target.raw.var_names)
    target.raw.varm['meta'].attrs = {'info': {'items': [[4]]}}
    target.uns['nested'] = {'items': [[5]]}
    source = ad.AnnData(np.zeros((4, 2)),
        obs=pd.DataFrame({'label': pd.Categorical(['B', 'A', 'zero', 'unused'],
            categories=['unused', 'A', 'B', 'zero'], ordered=True),
            'nullable': pd.Series([0, pd.NA, 2, 3], index=['c1', 'c2', 'cx', 'c5'], dtype='Int64'),
            'old': [0, 0, 0, 0], 'payload': [[6], [7], [8], [9]]}, index=['c1', 'c2', 'cx', 'c5']),
        var=pd.DataFrame(index=['different1', 'different2']))
    return target, source


def call(t, s, **kw):
    return transfer_cell_labels(t, s, columns=['label'], **kw)


def test_exact_shared_order_axes_and_copy_isolation():
    t, s = fixture()
    out = call(t, s, source_only='ignore')
    assert out.obs['label'].iloc[[0, 3]].tolist() == ['A', 'B']
    assert out.obs['label'].iloc[[1, 2]].isna().all()
    assert out.obs['label'].cat.categories.tolist() == ['unused', 'A', 'B', 'zero']
    assert out.obs['label'].cat.ordered
    assert out.n_vars == 3 and out.raw.n_vars == 5
    assert out.var_names.tolist() == ['g1', 'g2', 'g3']
    assert (out.X != t.X).nnz == 0 and (out.layers['counts'] != t.layers['counts']).nnz == 0
    assert (out.obsp['graph'] != t.obsp['graph']).nnz == 0
    np.testing.assert_array_equal(out.obsm['embedding'], t.obsm['embedding'])
    assert (out.raw.X != t.raw.X).nnz == 0
    for getter in (lambda x:x.obs['nested'].iloc[0], lambda x:x.obsm['meta'].iloc[0,0],
                   lambda x:x.varm['meta'].iloc[0,0], lambda x:x.raw.varm['meta'].iloc[0,0],
                   lambda x:x.uns['nested']['items'][0]):
        getter(out)['x'].append(99) if isinstance(getter(out), dict) else getter(out).append(99)
        assert '99' not in str(getter(t))
    out.raw.varm['meta'].attrs['info']['items'][0].append(99)
    assert t.raw.varm['meta'].attrs == {'info': {'items': [[4]]}}
    transferred = transfer_cell_labels(t, s, columns=['payload'], source_only='ignore')
    s.obs['payload'].iloc[0].append(91)
    assert transferred.obs.loc['c1', 'payload'] == [6]
    transferred.obs.loc['c2', 'payload'].append(92)
    assert s.obs.loc['c2', 'payload'] == [7]
    t.obs['nested'].iloc[1].append(93)
    assert out.obs['nested'].iloc[1] == [0]


def test_policies_missing_nullable_zero_and_atomic_second_column():
    t, s = fixture()
    with pytest.raises(ValueError, match='source-only'):
        call(t, s)
    with pytest.raises(ValueError, match='unmatched'):
        call(t, s, source_only='ignore', unmatched='error')
    kept = transfer_cell_labels(t, s, columns=['old'], overwrite=True,
                                source_only='ignore')
    assert kept.obs['old'].tolist() == [0, 8, 7, 0]
    out = transfer_cell_labels(t, s, columns=['nullable'], source_only='ignore',
                               missing_labels='propagate')
    assert str(out.obs['nullable'].dtype) == 'Int64'
    assert out.obs['nullable'].iloc[:3].isna().all()
    assert out.obs['nullable'].iloc[3] == 0
    with pytest.raises(ValueError, match='missing labels'):
        transfer_cell_labels(t, s, columns=['nullable'], source_only='ignore')
    before = t.obs
    with pytest.raises(ValueError):
        transfer_cell_labels(t, s, columns=['label', 'absent'], source_only='ignore')
    assert t.obs is before and 'label' not in t.obs


def test_collision_wrapper_alias_mixed_and_inplace_identity():
    t, s = fixture()
    with pytest.raises(ValueError, match='overwrite'):
        transfer_cell_labels(t, s, columns=['old'], source_only='ignore', overwrite=False)
    wrapped = sctidy_object(t.copy())
    result = wrapped.transfer_cell_labels(s, columns=['label'], source_only='ignore')
    assert isinstance(result, sctidy_object)
    assert call(wrapped, s, source_only='ignore').adata.obs_names.equals(t.obs_names)
    assert call(t, sctidy_object(s), source_only='ignore').obs_names.equals(t.obs_names)
    ret = transfer_cell_labels(t, s, columns=['old'], overwrite=True, source_only='ignore', inplace=True)
    assert ret is t and t.obs['old'].tolist() == [0, 8, 7, 0]
    tw = sctidy_object(fixture()[0])
    assert tw.transfer_cell_labels(s, columns=['label'], source_only='ignore', inplace=True) is tw


def test_empty_invalid_and_views_backed(monkeypatch):
    t, s = fixture()
    for cols in (None, [], ['obs_id'], ['label', 'label'], 'label', ['missing']):
        with pytest.raises((ValueError, TypeError)):
            transfer_cell_labels(t, s, columns=cols, source_only='ignore')
    for kw in ({'unmatched':'bad'}, {'source_only':'bad'}, {'missing_labels':'bad'}, {'inplace':1}):
        with pytest.raises((ValueError, TypeError)):
            transfer_cell_labels(t, s, columns=['label'], source_only='ignore', **kw)
    with pytest.raises(ValueError, match='source-only'):
        transfer_cell_labels(t, s, columns=['label'])
    with pytest.raises(ValueError, match='view'):
        call(t[:2], s, source_only='ignore', inplace=True)
    assert call(t[:2], s, source_only='ignore').is_view is False
    monkeypatch.setattr(ad.AnnData, 'isbacked', property(lambda self: True))
    with pytest.raises(ValueError, match='backed'):
        call(t, s, source_only='ignore')


@pytest.mark.parametrize('wrapped', [False, True])
@pytest.mark.parametrize('dense', [False, True])
def test_unequal_sizes_nested_attrs_and_matrix_independence(wrapped, dense):
    t, s = fixture()
    s = s[:3].copy()
    t.var['nested'] = [[10] for _ in range(t.n_vars)]
    t.raw.var['nested'] = [[11] for _ in range(t.raw.n_vars)]
    for frame in [t.obs, t.var, t.raw.var, t.obsm['meta'], t.varm['meta'], t.raw.varm['meta']]:
        frame.attrs = {'nested': {'tags': [12]}}
    if dense:
        t.X = t.X.toarray()
    obj = sctidy_object(t) if wrapped else t
    ret = transfer_cell_labels(obj, s, columns=['label'], source_only='ignore')
    out = ret.adata if wrapped else ret
    for old, new in zip(
        [t.obs, t.var, t.raw.var, t.obsm['meta'], t.varm['meta'], t.raw.varm['meta']],
        [out.obs, out.var, out.raw.var, out.obsm['meta'], out.varm['meta'], out.raw.varm['meta']]):
        assert new.attrs == old.attrs
        new.attrs['nested']['tags'].append(13)
        assert old.attrs['nested']['tags'] == [12]
        old.attrs['nested']['tags'].append(14)
        assert new.attrs['nested']['tags'] == [12, 13]
    for old, new in [(t.var, out.var), (t.raw.var, out.raw.var)]:
        new['nested'].iloc[0].append(15)
        assert len(old['nested'].iloc[0]) == 1
        old['nested'].iloc[1].append(16)
        assert len(new['nested'].iloc[1]) == 1
    if dense:
        out.X[0, 1] = 999
    else:
        out.X.data[0] = 999
    out.layers['counts'].data[0] = 998
    out.raw.X.data[0] = 997
    out.obsp['graph'].data[0] = 996
    out.obsm['embedding'][0, 0] = 995
    assert t.X[0, 1] == 1 and t.layers['counts'][0, 1] == 1
    assert t.raw.X[0, 1] == 1 and t.obsp['graph'][0, 1] == 1
    assert t.obsm['embedding'][0, 0] == 0


def test_second_update_failure_is_atomic(monkeypatch):
    from sctidy.core import single_cell
    t, s = fixture()
    before = t.obs
    original = single_cell._updated_column
    calls = []
    def fail_second(*args):
        calls.append(1)
        if len(calls) == 2:
            raise ValueError('synthetic second-column failure')
        return original(*args)
    monkeypatch.setattr(single_cell, '_updated_column', fail_second)
    with pytest.raises(ValueError, match='second-column'):
        transfer_cell_labels(t, s, columns=['label', 'payload'], source_only='ignore', inplace=True)
    assert len(calls) == 2 and t.obs is before and 'label' not in t.obs


def test_invalid_axis_ids_and_no_overlap(monkeypatch):
    t, s = fixture()
    t.obs_names = ['a', 'a', 'b', 'c']
    with pytest.raises(ValueError, match='unique'):
        call(t, s, source_only='ignore')
    t, s = fixture(); s.obs_names = ['x', 'y', 'z', 'w']
    with pytest.raises(ValueError, match='no shared'):
        call(t, s, source_only='ignore')
    with pytest.raises(ValueError, match='empty'):
        transfer_cell_labels(t[:0].copy(), s, columns=['label'], source_only='ignore')
