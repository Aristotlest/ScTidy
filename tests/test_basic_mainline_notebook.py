"""The basic mainline notebook: saved outputs, call layout and real results."""
import ast
from pathlib import Path
from unittest import mock

import nbformat
import numpy as np
import pytest
from scipy import sparse

from sctidy.core.pipeline import compile_pipeline

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / 'examples/basic_mainline_workflow.ipynb'


def code_cells():
    book = nbformat.read(NOTEBOOK, as_version=4)
    nbformat.validate(book)
    return [c for c in book.cells if c.cell_type == 'code']


def parse(cell):
    # Cells may use the >>> pipe; blank it to parse the call structure.
    return ast.parse(cell.source.replace('>>>', ' | '))


@pytest.fixture(scope='module')
def workflow():
    namespace = {'__name__': '__basic_mainline__'}
    # enable_pipeline needs a live IPython shell; compile_pipeline handles >>> here.
    with mock.patch('sctidy.core.pipeline_interactive.enable_pipeline', lambda shell=None: None):
        for cell in code_cells():
            exec(compile_pipeline(cell.source, f'{NOTEBOOK.name}:{cell.id}'), namespace)
    return namespace


def test_saved_outputs_without_errors():
    cells = code_cells()
    assert [c.execution_count for c in cells] == list(range(1, len(cells) + 1))
    for cell in cells:
        assert cell.outputs, cell.source[:60]
        assert all(o.output_type != 'error' for o in cell.outputs)
    images = [o for c in cells for o in c.outputs if 'image/png' in o.get('data', {})]
    assert images, 'the dot plot should be saved as an image'


def test_one_argument_per_line():
    for cell in code_cells():
        for node in ast.walk(parse(cell)):
            if not isinstance(node, ast.Call):
                continue
            arguments = [*node.args, *node.keywords]
            if len(arguments) < 2:
                continue
            lines = [a.lineno if isinstance(a, ast.keyword) and a.arg is None else
                     (a.value.lineno if isinstance(a, ast.keyword) else a.lineno) for a in arguments]
            assert len(set(lines)) == len(lines) and node.lineno not in lines, ast.unparse(node)[:80]


def test_scope_and_seeds():
    forbidden = {'write_h5ad', 'read_h5ad', 'save', 'savefig', 'system', 'Popen'}
    seeded = {'run_scrublet', 'run_pca', 'run_harmony', 'find_clusters',
              'run_seurat_umap', 'find_all_markers'}
    found = set()
    for cell in code_cells():
        for node in ast.walk(parse(cell)):
            if not isinstance(node, ast.Call):
                continue
            name = node.func.id if isinstance(node.func, ast.Name) else getattr(node.func, 'attr', '')
            assert name not in forbidden
            if name in seeded:
                found.add(name)
                seed = next(k.value for k in node.keywords if k.arg == 'random_seed')
                assert isinstance(seed, ast.Constant) and seed.value == 42
    assert found == seeded


def test_mainline_results(workflow):
    n = workflow
    source, result = n['adata'], n['result']
    assert source.shape == (200, 80)
    scored = n['scored']
    kept = scored.obs_names[scored.obs['scrublet_class'] != 'doublet'].tolist()
    assert 0 < len(kept) < scored.n_obs
    assert result.obs_names.tolist() == kept
    positions = source.obs_names.get_indexer(result.obs_names)
    counts = result.layers['counts']
    assert sparse.isspmatrix_csr(counts)
    np.testing.assert_array_equal(counts.toarray(), source.layers['counts'][positions].toarray())
    assert {'counts', 'lognorm', 'scaled'} <= set(result.layers)
    assert int(result.var['highly_variable'].sum()) == 40
    assert result.obsm['X_pca_harmony'].shape == (result.n_obs, 10)
    assert not np.allclose(result.obsm['X_pca_harmony'], result.obsm['X_pca'])
    assert result.obsm['X_umap'].shape == (result.n_obs, 2)
    assert np.isfinite(result.obsm['X_umap']).all()
    for column in ['seurat_louvain_res_0_4', 'seurat_louvain_res_0_8']:
        assert result.obs[column].notna().all() and result.obs[column].nunique() >= 2
    assert 'lognorm' not in n['retained'].layers


def test_pipe_shortcut_matches_stepwise(workflow):
    n = workflow
    np.testing.assert_array_equal(n['shortcut'].var['highly_variable'],
                                  n['hvg'].var['highly_variable'])


def test_markers_plot_and_methods(workflow):
    n = workflow
    assert not n['markers'].empty
    assert n['markers'].attrs['groupby'] == 'seurat_louvain_res_0_4'
    from plotnine import ggplot
    assert isinstance(n['marker_plot'], ggplot)
    text = n['st'].methods_text(n['result'])
    for name in ['run_qc_report', 'run_scrublet', 'run_harmony', 'find_clusters', 'run_seurat_umap']:
        assert name in text
