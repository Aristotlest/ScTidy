"""Real bounded synthetic integration; no replacement computational backends."""
import ast
import json
from pathlib import Path
import time

import anndata as ad
import nbformat
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from sctidy.sc_annotation_transfer import transfer_cell_labels
from sctidy.sc_integration import run_harmony

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / 'examples/basic_mainline_workflow.ipynb'


def equal_matrix(actual, expected):
    """Independent numeric oracle, not a production adapter comparison."""
    a = actual.toarray() if sparse.issparse(actual) else np.asarray(actual)
    b = expected.toarray() if sparse.issparse(expected) else np.asarray(expected)
    np.testing.assert_array_equal(a, b)


@pytest.fixture(scope='module')
def workflow():
    notebook = nbformat.read(NOTEBOOK, as_version=4)
    nbformat.validate(notebook)
    namespace = {'__name__': '__task8_notebook__'}
    started = time.monotonic()
    for cell in notebook.cells:
        if cell.cell_type == 'code':
            tick = time.monotonic()
            print(f'[Task8.1] start cell {cell.id}', flush=True)
            exec(compile(cell.source, f'{NOTEBOOK.name}:{cell.id}', 'exec'), namespace)
            print(f'[Task8.1] end cell {cell.id}: {time.monotonic()-tick:.3f}s', flush=True)
    print(f'[Task8.1] notebook total: {time.monotonic()-started:.3f}s', flush=True)
    return namespace


def test_notebook_format_and_scope():
    book = json.loads(NOTEBOOK.read_text())
    assert book['nbformat'] == 4 and book['nbformat_minor'] >= 5
    assert len({c['id'] for c in book['cells']}) == len(book['cells'])
    forbidden = {'run_scdblfinder', 'write_h5ad', 'read_h5ad',
                 'save', 'savefig', 'TemporaryDirectory', 'system', 'Popen', 'run'}
    random_calls = {'run_pca', 'run_harmony', 'run_clustering',
                    'run_subcluster_workflow', 'find_all_markers'}
    for cell in book['cells']:
        if cell['cell_type'] != 'code':
            continue
        assert cell['outputs'] == [] and cell['execution_count'] is None
        tree = ast.parse(''.join(cell['source']))
        assert not any(isinstance(n, (ast.Assert, ast.FunctionDef, ast.AsyncFunctionDef)) for n in ast.walk(tree))
        for n in ast.walk(tree):
            if not isinstance(n, ast.Call):
                continue
            name = n.func.id if isinstance(n.func, ast.Name) else getattr(n.func, 'attr', '')
            assert name not in forbidden
            if name in random_calls:
                seed = next(k.value for k in n.keywords if k.arg == 'random_seed')
                assert isinstance(seed, ast.Constant) and seed.value == 42
            if name == 'default_rng':
                assert n.args[0].value == 42
    calls = [n for c in book['cells'] if c['cell_type'] == 'code'
             for n in ast.walk(ast.parse(''.join(c['source']))) if isinstance(n, ast.Call)]
    names = [n.func.id for n in calls if isinstance(n.func, ast.Name)]
    assert names.index('filter_flagged_cells') < names.index('run_scrublet')
    assert names.index('run_scrublet') < names.index('remove_doublets') < names.index('normalize_log1p')
    text = NOTEBOOK.read_text()
    assert 'example_versions' not in text and 'importlib.metadata' not in text


def test_finite_inputs_qc_and_metadata(workflow):
    n = workflow
    source, result = n['adata'], n['updated']
    assert source.shape == (200, 80)
    scored = n['scored']
    expected_ids = scored.obs_names[scored.obs['scrublet_class'] != 'doublet'].tolist()
    assert 0 < len(expected_ids) < 196
    assert result.shape == (len(expected_ids), 80)
    assert result.obs_names.tolist() == expected_ids
    assert source.var_names.tolist() == result.var_names.tolist()
    assert set(result.obs['sample']) == {'sample1', 'sample2'}
    for program in ['A', 'B']:
        assert set(result.obs.loc[result.obs.synthetic_group == program, 'sample']) == {'sample1', 'sample2'}
    for name in ['features', 'qc', 'gene_qc', 'flagged', 'scored', 'retained', 'normalized',
                 'low_flagged', 'hvg', 'scaled', 'pca', 'integrated', 'clustered',
                 'annotated', 'updated', 'direct_child', 'rerun_child', 'reviewed_child']:
        child = n[name]
        pd.testing.assert_frame_equal(child.obs[source.obs.columns.drop('selected_label')],
            source.obs.loc[child.obs_names, source.obs.columns.drop('selected_label')])
        positions = source.obs_names.get_indexer(child.obs_names)
        equal_matrix(child.X, source.X[positions])
        for key in ['counts', 'spliced', 'unspliced']:
            equal_matrix(child.layers[key], source.layers[key][positions])
        assert sparse.isspmatrix_csr(child.layers['counts'])
        assert child.raw.n_vars == 83
        assert child.raw.var_names.tolist() == source.raw.var_names.tolist()
        pd.testing.assert_frame_equal(child.raw.var, source.raw.var)
        equal_matrix(child.raw.X, source.raw.X[positions])
    assert (result.obs['metadata_score'].dropna() == 0).all()
    assert result.obs['metadata_score'].isna().sum() == source.obs.loc[expected_ids, 'metadata_score'].isna().sum()
    assert result.obs['metadata_label'].cat.categories.tolist() == ['known', 'unused']
    assert result.obs['metadata_label'].isna().sum() == source.obs.loc[expected_ids, 'metadata_label'].isna().sum()
    assert n['flagged'].obs['qc_flag'].tolist() == [False] * 196 + [True] * 4
    assert n['scored'].obs['scrublet_score'].notna().all()
    assert n['scored'].obs['scrublet_class'].notna().any()
    assert 'scrublet' in result.uns['sctidy']
    assert all(r['reason'] != 'below_min_cells' for r in
               n['scored'].uns['sctidy']['scrublet']['libraries'].values())
    assert 'example_versions' not in result.uns['sctidy']
    assert 'lognorm' not in n['retained'].layers


def test_real_representation_clustering_and_plot(workflow):
    n = workflow
    pca, integrated = n['pca'], n['integrated']
    assert 'X_pca_harmony' not in pca.obsm
    for name in ['integrated', 'clustered', 'annotated', 'updated', 'direct_child', 'rerun_child']:
        obj = n[name]
        pos = pca.obs_names.get_indexer(obj.obs_names)
        equal_matrix(obj.obsm['X_pca'], pca.obsm['X_pca'][pos])
        equal_matrix(obj.varm['PCs'], pca.varm['PCs'])
    assert integrated.obsm['X_pca_harmony'].shape == (integrated.n_obs, 10)
    assert np.isfinite(integrated.obsm['X_pca_harmony']).all()
    assert not np.allclose(integrated.obsm['X_pca_harmony'], pca.obsm['X_pca'])
    assert 'harmony_neighbors' not in integrated.uns
    a = n['clustered']
    assert a.obsm['X_harmony_umap'].shape == (a.n_obs, 2)
    assert np.isfinite(a.obsm['X_harmony_umap']).all()
    assert a.obsp['harmony_neighbors_connectivities'].nnz > 0
    for column in ['scanpy_leiden_res_0_4', 'scanpy_leiden_res_0_8']:
        assert a.obs[column].notna().all() and a.obs[column].nunique() >= 2
    assert not n['markers'].empty
    from plotnine import ggplot
    assert isinstance(n['marker_plot'], ggplot)
    assert n['markers'].attrs['groupby'] == 'scanpy_leiden_res_0_4'
    config = integrated.uns['sctidy']['integration']['run_harmony']
    assert config['backend'] == 'harmonypy' and config['random_state'] == 42
    assert config['use_rep'] == 'X_pca' and config['n_clusters'] == 4
    assert a.uns['sctidy']['clustering']['random_state'] == 42
    assert set(n['annotated'].obs['manual_type']) == {'Synthetic_A', 'Synthetic_B'}


def test_subcluster_routes_and_sample_list_oracles(workflow):
    n = workflow
    parent, direct, rerun = n['annotated'], n['direct_child'], n['rerun_child']
    ids = parent.obs_names[parent.obs['synthetic_group'] == 'A'].tolist()
    assert direct.obs_names.tolist() == rerun.obs_names.tolist() == ids
    positions = parent.obs_names.get_indexer(ids)
    for key in ['X_pca', 'X_pca_harmony', 'X_harmony_umap']:
        equal_matrix(direct.obsm[key], parent.obsm[key][positions])
    graph = parent.obsp['harmony_neighbors_connectivities']
    equal_matrix(direct.obsp['harmony_neighbors_connectivities'], graph[positions][:, positions])
    assert 'X_local_pca' not in parent.obsm and 'X_local_pca' not in direct.obsm
    assert rerun.obsm['X_local_pca'].shape == (len(ids), 8)
    assert rerun.obsm['X_local_harmony'].shape == (len(ids), 8)
    assert rerun.obsm['X_local_umap'].shape == (len(ids), 2)
    assert np.isfinite(rerun.obsm['X_local_umap']).all()
    assert rerun.obsp['local_neighbors_connectivities'].shape == (len(ids), len(ids))
    assert rerun.uns['sctidy']['subcluster']['random_state'] == 42
    assert rerun.uns['sctidy']['integration']['run_harmony']['random_state'] == 42
    pd.testing.assert_series_equal(rerun.var['highly_variable'], parent.var['highly_variable'])
    items = n['sample_items']
    assert isinstance(items, list) and len(items) == 2
    assert [item.obs['sample'].iloc[0] for item in items] == ['sample1', 'sample2']
    for j, item in enumerate(items):
        expected = parent.obs_names[parent.obs['sample'] == f'sample{j+1}'].tolist()
        pos = parent.obs_names.get_indexer(expected)
        assert item.obs_names.tolist() == expected
        assert item.n_obs == len(expected) and item.raw.n_vars == 83
        equal_matrix(item.layers['counts'], parent.layers['counts'][pos])
        equal_matrix(item.obsm['X_pca_harmony'], parent.obsm['X_pca_harmony'][pos])
        pd.testing.assert_frame_equal(item.obs, parent.obs.loc[expected])
        equal_matrix(item.raw.X, parent.raw.X[pos])


def test_selected_column_exact_id_copy_and_inplace(workflow):
    n = workflow
    parent, child, updated = n['annotated'], n['reviewed_child'], n['updated']
    expected = parent.obs.copy(deep=True)
    # Handwritten ID dictionary: no transfer helper is used to build the oracle.
    mapping = dict(zip(child.obs_names, child.obs['selected_label']))
    expected['selected_label'] = [mapping.get(i, old) for i, old in
        zip(parent.obs_names, parent.obs['selected_label'])]
    assert updated.obs['selected_label'].tolist() == expected['selected_label'].tolist()
    pd.testing.assert_frame_equal(updated.obs.drop(columns='selected_label'),
                                  parent.obs.drop(columns='selected_label'))
    assert parent.obs['selected_label'].tolist() == ['old_' + g for g in parent.obs['synthetic_group']]
    assert updated is not parent
    # Reverse source IDs and carry genuine numeric zero and NA through selected-only transfer.
    target = parent.copy()
    source = child[::-1].copy()
    target.obs['oracle_label'] = pd.Series(9., index=target.obs_names)
    source.obs['oracle_label'] = [0. if j % 2 == 0 else np.nan for j in range(source.n_obs)]
    before = target.obs.copy(deep=True)
    table = dict(zip(source.obs_names, source.obs['oracle_label']))
    oracle = [table.get(i, 9.) for i in target.obs_names]
    copied = transfer_cell_labels(target, source, columns=['oracle_label'], overwrite=True,
        missing_labels='propagate', unmatched='keep', inplace=False)
    np.testing.assert_equal(copied.obs['oracle_label'].to_numpy(), np.array(oracle))
    pd.testing.assert_frame_equal(target.obs, before)
    same = transfer_cell_labels(target, source, columns=['oracle_label'], overwrite=True,
        missing_labels='propagate', unmatched='keep', inplace=True)
    assert same is target
    np.testing.assert_equal(target.obs['oracle_label'].to_numpy(), np.array(oracle))
    pd.testing.assert_frame_equal(target.obs.drop(columns='oracle_label'), before.drop(columns='oracle_label'))
    equal_matrix(target.layers['counts'], parent.layers['counts'])
    equal_matrix(target.obsm['X_pca'], parent.obsm['X_pca'])


def test_isolation_of_child_and_sample_objects(workflow):
    n = workflow
    parent = n['annotated']
    parent_counts = parent.layers['counts'].copy()
    parent_raw = parent.raw.X.copy()
    parent_pca = parent.obsm['X_pca'].copy()
    parent_obs = parent.obs.copy(deep=True)
    # Mutate real returned objects, restoring them so other test ordering is harmless.
    objects = [n['direct_child'], n['rerun_child'], n['updated'], *n['sample_items']]
    for obj in objects:
        counts, raw, pca = obj.layers['counts'].copy(), obj.raw.X.copy(), obj.obsm['X_pca'].copy()
        obs, var, rawvar = obj.obs.copy(deep=True), obj.var.copy(deep=True), obj.raw.var.copy(deep=True)
        try:
            obj.layers['counts'].data[0] += 71
            obj.raw.X.data[0] += 73
            obj.obsm['X_pca'][0, 0] += 79
            obj.obs.iloc[0, obj.obs.columns.get_loc('metadata_score')] = 81
            obj.var.iloc[0, 0] = 'changed'
            obj.raw.var.iloc[0, 0] = 'changed'
            equal_matrix(parent.layers['counts'], parent_counts)
            equal_matrix(parent.raw.X, parent_raw)
            equal_matrix(parent.obsm['X_pca'], parent_pca)
            pd.testing.assert_frame_equal(parent.obs, parent_obs)
            assert parent.var.iloc[0, 0] == 'synthetic'
            assert parent.raw.var.iloc[0, 0] == 'independent'
            for sibling in objects:
                if sibling is not obj:
                    equal_matrix(sibling.layers['counts'], parent_counts[parent.obs_names.get_indexer(sibling.obs_names)])
        finally:
            obj.layers['counts'] = counts
            obj.raw._X = raw
            obj.obsm['X_pca'] = pca
            obj.obs, obj.var = obs, var
            obj.raw._var = rawvar


def test_harmony_real_inplace_and_seed_override(workflow):
    original = workflow['pca']
    target = original.copy()
    result = run_harmony(target, batch_column='sample', reduction='pca',
        key_added='X_seed_override', random_seed=23, n_clusters=4,
        max_iter_harmony=2, inplace=True)
    assert result is target
    assert 'X_seed_override' not in original.obsm
    equal_matrix(target.layers['counts'], original.layers['counts'])
    equal_matrix(target.obsm['X_pca'], original.obsm['X_pca'])
    assert target.uns['sctidy']['integration']['run_harmony']['random_state'] == 23
