import numpy as np
import pandas as pd
import pytest

from sctidy.pp.ucell_scoring import add_ucell_score, score_ucell_bulk


def test_bulk_matches_cell_entry_and_returns_contract():
    expression = pd.DataFrame(
        [[1.0, 0.0], [2.0, 3.0], [0.0, 4.0]],
        index=['A', 'B', 'C'], columns=['s1', 's2'])
    bulk = score_ucell_bulk(expression, signatures={'m': ['A+', 'C-']}, max_rank=3)
    cell = add_ucell_score(
        __import__('anndata').AnnData(expression.T), signatures={'m': ['A+', 'C-']}, max_rank=3)
    np.testing.assert_allclose(bulk['sample_scores']['m_UCell'], cell.obs['m_UCell'])
    assert list(bulk) == ['sample_scores', 'module_scores', 'group_scores']
    assert list(bulk['sample_scores'].columns) == ['sample_id', 'm_UCell']
    assert list(bulk['module_scores'].columns) == ['module', 's1', 's2']
    assert bulk['group_scores'] is None
    assert expression.index.tolist() == ['A', 'B', 'C']


@pytest.mark.parametrize('collision', ['sample', 'group_value', 'group_id', 'group_score', 'score_id'])
def test_bulk_rejects_reserved_collisions_before_backend(monkeypatch, collision):
    def unexpected_backend(*args, **kwargs):
        pytest.fail('Schema collisions must be rejected before pyUCell computation')

    monkeypatch.setattr('sctidy._vendor.pyucell.compute_ucell_scores', unexpected_backend)
    expression = pd.DataFrame([[1., 2.]], index=['A'], columns=['s1', 's2'])
    metadata = pd.DataFrame({'id': ['s2', 's1'], 'group': ['g2', 'g1']})
    kwargs = dict(signatures={'m': ['A']})
    if collision == 'sample':
        expression.columns = ['module', 's2']
    elif collision == 'score_id':
        kwargs.update(signatures={'sample': ['A']}, suffix='_id')
    else:
        group_column = 'group'
        if collision == 'group_value':
            metadata.loc[0, 'group'] = 'module'
        else:
            group_column = 'sample_id' if collision == 'group_id' else 'm_UCell'
            metadata = metadata.rename(columns={'group': group_column})
        kwargs.update(sample_metadata=metadata, sample_column='id', groupby=group_column)
    before = expression.copy(deep=True)
    metadata_before = metadata.copy(deep=True)
    with pytest.raises(ValueError, match='conflict'):
        score_ucell_bulk(expression, **kwargs)
    pd.testing.assert_frame_equal(expression, before)
    pd.testing.assert_frame_equal(metadata, metadata_before)


@pytest.mark.parametrize('gene_column', [None, 'gene', 0, 1])
def test_bulk_rejects_duplicate_columns_before_gene_extraction(monkeypatch, gene_column):
    def unexpected_backend(*args, **kwargs):
        pytest.fail('Duplicate columns must be rejected before pyUCell computation')

    monkeypatch.setattr('sctidy._vendor.pyucell.compute_ucell_scores', unexpected_backend)
    expression = pd.DataFrame([['A', 'B', 1.]], columns=['gene', 'gene', 's1'])
    before = expression.copy(deep=True)
    with pytest.raises(ValueError, match='columns must be unique'):
        score_ucell_bulk(expression, signatures={'m': ['A']}, gene_column=gene_column)
    pd.testing.assert_frame_equal(expression, before)


@pytest.mark.parametrize('columns', [
    ['sample_id', 'sample_id', 'groups_'],
    ['sample_id', 'groups_', 'groups_'],
    ['sample_id', 'groups_', 'extra', 'extra'],
])
def test_bulk_rejects_duplicate_metadata_columns_before_backend(monkeypatch, columns):
    def unexpected_backend(*args, **kwargs):
        pytest.fail('Duplicate metadata columns must be rejected before computation')

    monkeypatch.setattr('sctidy._vendor.pyucell.compute_ucell_scores', unexpected_backend)
    expression = pd.DataFrame([[1.]], index=['A'], columns=['s1'])
    metadata = pd.DataFrame([['s1', 'g1', 'g2', 'g3'][:len(columns)]], columns=columns)
    before = metadata.copy(deep=True)
    with pytest.raises(ValueError, match='sample_metadata columns must be unique'):
        score_ucell_bulk(expression, signatures={'m': ['A']}, sample_metadata=metadata)
    pd.testing.assert_frame_equal(metadata, before)


def test_bulk_real_group_means_zero_and_complete_nonmutation():
    expression = pd.DataFrame({
        'gene': ['A', 'B', 'C'], 's1': [3., 2., 1.],
        's2': [0., 2., 3.], 's3': [2., 3., 1.], 's4': [0., 3., 2.],
    }, index=pd.Index([4, 3, 2], name='row'))
    expression.columns.name = 'expression_columns'
    metadata = pd.DataFrame({
        'sample_id': ['s4', 's2', 's1', 's3'],
        'groups_': pd.Categorical(['other', 'shared', 'shared', 'shared']),
        'keep': [4, 2, 1, 3],
    }, index=pd.Index([8, 6, 5, 7], name='metadata_row'))
    before = expression.copy(deep=True)
    metadata_before = metadata.copy(deep=True)
    result = score_ucell_bulk(expression, gene_column='gene', signatures={'m': ['A']},
                              max_rank=3, sample_metadata=metadata)
    scores = result['sample_scores']['m_UCell'].to_numpy()
    assert scores[1] == 0.0
    assert scores[3] == 0.0
    assert scores[0] > 0 and scores[2] > 0
    assert result['sample_scores']['sample_id'].tolist() == ['s1', 's2', 's3', 's4']
    assert result['group_scores'].columns.tolist() == ['module', 'shared', 'other']
    assert result['module_scores']['module'].tolist() == ['m_UCell']
    assert result['group_scores']['module'].tolist() == ['m_UCell']
    np.testing.assert_allclose(result['module_scores'].iloc[0, 1:].to_numpy(dtype=float), scores)
    assert result['group_scores'].loc[0, 'shared'] == pytest.approx(scores[:3].mean())
    assert result['group_scores'].loc[0, 'other'] == 0.0
    pd.testing.assert_frame_equal(expression, before)
    pd.testing.assert_frame_equal(metadata, metadata_before)


@pytest.mark.parametrize('ties_method', ['average', 'min', 'max', 'dense', 'ordinal'])
@pytest.mark.parametrize('missing_genes', ['impute', 'skip'])
def test_bulk_forwards_ties_and_missing_to_real_backend(monkeypatch, ties_method, missing_genes):
    from sctidy._vendor import pyucell
    backend = pyucell.compute_ucell_scores
    seen = []

    def recording_backend(work, **kwargs):
        seen.append(kwargs.copy())
        return backend(work, **kwargs)

    monkeypatch.setattr(pyucell, 'compute_ucell_scores', recording_backend)
    expression = pd.DataFrame([[1., 0., 2.], [1., 2., 2.], [0., 2., 1.]],
                              index=['A', 'B', 'C'], columns=['s1', 's2', 's3'])
    kwargs = dict(signatures={'m': ['A', 'absent']}, max_rank=3,
                  ties_method=ties_method, missing_genes=missing_genes)
    with pytest.warns(UserWarning, match='absent from selected source'):
        result = score_ucell_bulk(expression, **kwargs)
    assert len(seen) == 1
    assert seen[0]['ties_method'] == ties_method
    assert seen[0]['missing_genes'] == missing_genes
    with pytest.warns(UserWarning, match='absent from selected source'):
        direct = add_ucell_score(__import__('anndata').AnnData(expression.T), **kwargs)
    np.testing.assert_allclose(result['sample_scores']['m_UCell'], direct.obs['m_UCell'])


def test_bulk_gene_column_and_metadata_reorder_zero_preserved():
    expression = pd.DataFrame({'gene': ['A', 'B', 'C'], 's1': [1., 2., 0.], 's2': [0., 3., 4.]})
    metadata = pd.DataFrame({'sample_id': ['s2', 's1'], 'groups_': ['g2', 'g1']})
    result = score_ucell_bulk(expression, gene_column='gene', signatures={'m': ['A+', 'C-']},
                              max_rank=3, sample_metadata=metadata)
    assert result['sample_scores']['sample_id'].tolist() == ['s1', 's2']
    assert result['sample_scores']['groups_'].tolist() == ['g1', 'g2']
    assert result['group_scores'].columns.tolist() == ['module', 'g1', 'g2']
    np.testing.assert_allclose(result['group_scores'].iloc[0, 1:].to_numpy(dtype=float),
                               result['sample_scores']['m_UCell'].to_numpy(dtype=float))


@pytest.mark.parametrize('bad', [
    pd.DataFrame([[True, False]], index=['A'], columns=['s1', 's2']),
    pd.DataFrame([[1., np.nan]], index=['A'], columns=['s1', 's2']),
    pd.DataFrame([[1., -1.]], index=['A'], columns=['s1', 's2']),
])
def test_bulk_rejects_invalid_expression(bad):
    with pytest.raises(ValueError, match='finite|nonnegative'):
        score_ucell_bulk(bad, signatures={'m': ['A']})


def test_bulk_rejects_axes_and_metadata_mismatch(monkeypatch):
    def unexpected_backend(*args, **kwargs):
        pytest.fail('Invalid metadata must be rejected before pyUCell computation')

    monkeypatch.setattr('sctidy._vendor.pyucell.compute_ucell_scores', unexpected_backend)
    with pytest.raises(ValueError, match='unique'):
        score_ucell_bulk(pd.DataFrame([[1., 2.]], index=['A'], columns=['s1', 's1']), signatures={'m': ['A']})
    expression = pd.DataFrame([[1., 2.]], index=['A'], columns=['s1', 's2'])
    metadata = pd.DataFrame({'sample_id': ['s1', 's3'], 'groups_': ['g1', 'g2']})
    with pytest.raises(ValueError, match='match expression samples exactly'):
        score_ucell_bulk(expression, signatures={'m': ['A']}, sample_metadata=metadata)
