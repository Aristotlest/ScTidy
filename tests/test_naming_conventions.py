"""Naming batch 2026-11-25: canonical output names (synthetic data only)."""
import ast
from pathlib import Path

from tests import _package

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from sctidy.core._api_utils import (
    cluster_column,
    format_resolution,
    parse_resolution,
    qc_assay,
    check_renamed,
    RenamedColumnError,
)

PACKAGE = Path(__file__).resolve().parents[1] / 'sctidy'


@pytest.mark.parametrize('value,token', [
    (1, '1_0'), (1.0, '1_0'), (0.8, '0_8'), (0.25, '0_25'), (2, '2_0'), (1e-4, '0_0001'),
    (100000, '100000_0'), (np.float32(0.5), '0_5'), (0.1 + 0.2, '0_30000000000000004')])
def test_resolution_formatter(value, token):
    assert format_resolution(value) == token
    assert cluster_column('seurat', 'louvain', value) == f'seurat_louvain_res_{token}'
    assert cluster_column('scanpy', 'leiden', value, prefix='h') == f'h_scanpy_leiden_res_{token}'
    assert parse_resolution(token) == float(value)


@pytest.mark.parametrize('token', ['0.8', 'x_1', '1', '', '1_0_0', 'nan', '_5'])
def test_parse_resolution_rejects_non_tokens(token):
    assert parse_resolution(token) is None


def _graph_data(n=24, seed=3):
    rng = np.random.default_rng(seed)
    centers = np.repeat(np.eye(3) * 6, n // 3, axis=0)
    x = centers + rng.normal(size=(n, 3))
    a = ad.AnnData(np.zeros((n, 2)), obs=pd.DataFrame(index=[f'c{i}' for i in range(n)]),
                   var=pd.DataFrame(index=['g1', 'g2']))
    a.obsm['X_pca'] = x
    a.uns['sctidy'] = {'sources': {'X': {'kind': 'counts'}}, 'defaults': {'source': 'X'},
                       'reductions': {'pca': {'key': 'X_pca', 'source': 'X', 'method': 'pca',
                                              'n_dims': 3}}}
    return a


def _snn(a):
    from sctidy.pp.dimensionality import build_neighbors
    return build_neighbors(a, route='seurat', reduction='pca', dims=3, n_neighbors=5)


def test_snn_default_columns_and_no_seurat_clusters():
    from sctidy.clustering.graph_clusters import find_clusters
    a = _snn(_graph_data())
    out = find_clusters(a, route='seurat', resolutions=[0.8, 1])
    assert 'seurat_leiden_igraph_res_0_8' in out.obs and 'seurat_leiden_igraph_res_1_0' in out.obs
    assert 'seurat_clusters' not in out.obs
    assert not any('.' in c for c in out.obs.columns)
    record = out.uns['sctidy']['cluster_columns']['seurat_leiden_igraph_res_0_8']
    assert record['source'] == 'seurat' and record['algorithm'] == 'leiden_igraph'
    assert record['graph_key'] == 'snn' and record['resolution'] == 0.8
    assert record['implementation'] == 'igraph_leiden_modularity_weighted' and 'random_seed' in record
    pref = find_clusters(a, route='seurat', resolutions=0.5, cluster_prefix='harmony')
    assert 'harmony_seurat_leiden_igraph_res_0_5' in pref.obs and 'seurat_clusters' not in pref.obs
    assert pref.uns['sctidy']['cluster_columns']['harmony_seurat_leiden_igraph_res_0_5']['prefix'] == 'harmony'
    with pytest.raises(ValueError, match='cluster_prefix'):
        find_clusters(out, route='seurat', resolutions=0.8)
    again = find_clusters(out, route='seurat', resolutions=0.8, overwrite=True)
    np.testing.assert_array_equal(again.obs['seurat_leiden_igraph_res_0_8'].to_numpy(),
                                  out.obs['seurat_leiden_igraph_res_0_8'].to_numpy())


@pytest.mark.parametrize('algorithm,name', [(1, 'louvain'), (2, 'louvain_mlr'), (3, 'slm')])
def test_snn_algorithm_names(algorithm, name):
    from sctidy.clustering.graph_clusters import find_clusters
    out = find_clusters(_snn(_graph_data()), route='seurat', resolutions=0.8, cluster_method=name)
    column = f'seurat_{name}_res_0_8'
    assert column in out.obs
    assert out.uns['sctidy']['cluster_columns'][column]['algorithm'] == name


def test_find_clusters_snn_sets_idents_to_last_column():
    from sctidy.core.tidy_object import sctidy_object
    obj = sctidy_object(_snn(_graph_data()))
    out = obj.find_clusters(route='seurat', resolutions=[0.4, 1.2])
    adata = out.adata if hasattr(out, 'adata') else out
    assert adata.uns['sctidy']['defaults']['idents'] == 'seurat_leiden_igraph_res_1_2'
    assert 'seurat_clusters' not in adata.obs


def test_leiden_and_run_clustering_default_names():
    pytest.importorskip('leidenalg')
    from sctidy.clustering.graph_clusters import _cluster_leiden as cluster_leiden
    from sctidy.pp.dimensionality import build_neighbors
    a = build_neighbors(_graph_data(), route='scanpy', reduction='pca', n_neighbors=5)
    out = cluster_leiden(a, neighbors_key='neighbors', resolution=0.8)
    assert 'scanpy_leiden_res_0_8' in out.obs and 'leiden' not in out.obs
    record = out.uns['sctidy']['cluster_columns']['scanpy_leiden_res_0_8']
    assert (record['source'], record['algorithm'], record['graph_key']) == ('scanpy', 'leiden', 'neighbors')
    explicit = cluster_leiden(a, neighbors_key='neighbors', resolution=0.8, key_added='leiden')
    assert 'leiden' in explicit.obs and 'scanpy_leiden_res_0_8' not in explicit.obs
    np.testing.assert_array_equal(explicit.obs['leiden'].to_numpy(), out.obs['scanpy_leiden_res_0_8'].to_numpy())


def test_louvain_igraph_multilevel_names_and_determinism():
    from sctidy.clustering.graph_clusters import _cluster_louvain as cluster_louvain
    from sctidy.pp.dimensionality import build_neighbors
    a = build_neighbors(_graph_data(), route='scanpy', reduction='pca', n_neighbors=5)
    out = cluster_louvain(a, neighbors_key='neighbors', resolution=0.8, random_seed=1)
    assert 'scanpy_louvain_res_0_8' in out.obs and 'louvain' not in out.obs
    record = out.uns['sctidy']['cluster_columns']['scanpy_louvain_res_0_8']
    assert (record['source'], record['algorithm']) == ('scanpy', 'louvain')
    assert 'multilevel' in record['implementation'] and record['random_seed'] == 1
    assert out.uns['scanpy_louvain_res_0_8']['params']['resolution'] == 0.8
    again = cluster_louvain(a, neighbors_key='neighbors', resolution=0.8, random_seed=1)
    np.testing.assert_array_equal(again.obs['scanpy_louvain_res_0_8'].to_numpy(),
                                  out.obs['scanpy_louvain_res_0_8'].to_numpy())
    assert out.obs['scanpy_louvain_res_0_8'].nunique() >= 2


def _have(module):
    import importlib.util
    return importlib.util.find_spec(module) is not None   # louvain needs the import shim


@pytest.mark.parametrize('function, flavor, backend, scanpy_name', [
    ('_cluster_leiden', 'leidenalg', 'leidenalg', 'leiden'),
    ('_cluster_louvain', 'vtraag', 'louvain', 'louvain')])
def test_scanpy_default_flavors_equal_scanpy_and_are_named(function, flavor, backend, scanpy_name):
    if not _have(backend):
        pytest.skip(f'{backend} not installed')
    import sys
    import warnings
    import scanpy as sc
    from sctidy.clustering import graph_clusters
    from sctidy.pp.dimensionality import build_neighbors
    a = build_neighbors(_graph_data(), route='scanpy', reduction='pca', n_neighbors=5)
    with warnings.catch_warnings():
        warnings.simplefilter('error')        # the flavor runs without warnings
        out = getattr(graph_clusters, function)(a, neighbors_key='neighbors', resolution=0.8,
                                                random_seed=3, flavor=flavor)
    column = f'scanpy_{scanpy_name}_{flavor}_res_0_8'
    assert column in out.obs and 'pkg_resources' not in sys.modules
    record = out.uns['sctidy']['cluster_columns'][column]
    assert record['algorithm'] == f'{scanpy_name}_{flavor}' and backend in record['implementation']
    ref = a.copy()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        getattr(sc.tl, scanpy_name)(ref, resolution=0.8, random_state=3, key_added='ref',
                                    neighbors_key='neighbors')
    np.testing.assert_array_equal(out.obs[column].astype(str).to_numpy(),
                                  ref.obs['ref'].astype(str).to_numpy())
    with pytest.raises(ValueError, match='2\\*\\*31-1'):
        getattr(graph_clusters, function)(a, neighbors_key='neighbors', flavor=flavor,
                                          random_seed=2**31)
    with pytest.raises(ValueError, match='flavor must be one of'):
        getattr(graph_clusters, function)(a, neighbors_key='neighbors', flavor='rapids')


def test_multiresolution_and_run_clustering_take_every_scanpy_method():
    pytest.importorskip('umap')
    from sctidy.clustering.graph_clusters import CLUSTER_METHODS, find_clusters
    from sctidy.pp.dimensionality import build_neighbors
    from sctidy.clustering.scanpy_clustering import _run_clustering as run_clustering
    assert list(CLUSTER_METHODS) == ['leiden', 'leiden_leidenalg', 'louvain', 'louvain_vtraag']
    a = build_neighbors(_graph_data(), route='scanpy', reduction='pca', n_neighbors=5)
    for method in CLUSTER_METHODS:
        if not _have({'leiden_leidenalg': 'leidenalg', 'louvain_vtraag': 'louvain'}.get(method, 'igraph')):
            continue
        multi = find_clusters(a, route='scanpy', graph_key='neighbors', resolutions=[0.5, 1.0],
                                               cluster_method=method)
        assert {f'scanpy_{method}_res_0_5', f'scanpy_{method}_res_1_0'} <= set(multi.obs)
        full = run_clustering(_graph_data(), reduction='pca', resolutions=(0.5,), n_neighbors=5,
                              cluster_method=method)
        assert f'scanpy_{method}_res_0_5' in full.obs
        assert full.uns['sctidy']['clustering']['cluster_method'] == method


def test_run_clustering_column_names():
    pytest.importorskip('leidenalg')
    pytest.importorskip('umap')
    from sctidy.clustering.scanpy_clustering import _run_clustering as run_clustering
    out = run_clustering(_graph_data(), reduction='pca', resolutions=(0.2, 1), n_neighbors=5)
    assert {'scanpy_leiden_res_0_2', 'scanpy_leiden_res_1_0'} <= set(out.obs)
    assert not any(c.startswith('leiden') for c in out.obs)
    louvain = run_clustering(_graph_data(), reduction='pca', resolutions=(0.5,), n_neighbors=5,
                             cluster_method='louvain', cluster_prefix='harmony')
    assert 'harmony_scanpy_louvain_res_0_5' in louvain.obs
    with pytest.raises(ValueError, match='cluster_prefix'):
        run_clustering(out, reduction='pca', resolutions=(0.2,), n_neighbors=5, neighbors_key='other',
                       umap_key='other_umap')
    with pytest.raises(ValueError, match='cluster_method'):
        run_clustering(_graph_data(), reduction='pca', resolutions=(0.5,), n_neighbors=5, cluster_method='slm')


def _qc_data(spatial=False):
    x = np.array([[2, 3, 5], [0, 0, 4], [1, 0, 0]], dtype=np.int64)
    a = ad.AnnData(x, obs=pd.DataFrame(index=['c1', 'c2', 'c3']),
                   var=pd.DataFrame({'qc_mt': [0., 1., np.nan], 'qc_ribo': [0., 0., np.nan],
                                     'qc_hb': [0., 0., np.nan]}, index=['TP53', 'MT-CYB', 'unknown']))
    a.uns['sctidy'] = {'sources': {'X': {'kind': 'counts'}}, 'defaults': {'source': 'X'}}
    if spatial:
        a.uns['sctidy']['assay'] = 'Spatial'
    return a


@pytest.mark.parametrize('spatial,assay', [(False, 'RNA'), (True, 'Spatial')])
def test_calculate_qc_columns(spatial, assay):
    from sctidy.qc.metrics import calculate_qc
    a = _qc_data(spatial)
    assert qc_assay(a) == assay
    out = calculate_qc(a, source='X')
    assert list(out.obs) == [f'nCount_{assay}', f'nFeature_{assay}', 'pct_mt', 'pct_rb', 'pct_hb',
                             'pct_mt_unknown', 'pct_rb_unknown', 'pct_hb_unknown']
    assert out.obs[f'nCount_{assay}'].tolist() == [10, 4, 1]
    assert out.uns['sctidy']['qc']['assay'] == assay


def test_seurat_import_renaming_and_collision():
    from sctidy.core.column_names import standardize_column_names
    frame = pd.DataFrame({'orig.ident': ['a'], 'percent.mt': [1.0], 'nCount_RNA': [3],
                          'RNA_snn_res.0.8': ['0'], 'plain': [1]})
    with pytest.warns(UserWarning):
        out = standardize_column_names(frame)
    assert list(out.columns) == ['orig_ident', 'pct_mt', 'nCount_RNA', 'seurat_louvain_res_0_8', 'plain']
    assert out.attrs['renamed_columns']['columns'] == {
        'RNA_snn_res.0.8': 'seurat_louvain_res_0_8', 'orig.ident': 'orig_ident', 'percent.mt': 'pct_mt'}
    assert 'sample_id' not in out
    with pytest.raises(ValueError, match="'a_b'"):
        standardize_column_names(pd.DataFrame({'a.b': [1], 'a_b': [2]}))
    with pytest.raises(ValueError, match='pct_mt'):
        standardize_column_names(pd.DataFrame({'percent.mt': [1], 'pct_mt': [2]}))


def test_seurat_import_records_mapping():
    # Renaming moved from the R bridge to the readers (rename_columns=True).
    from sctidy.io import r_object_bridge as bridge, object_io
    source = Path(bridge.__file__).read_text(encoding='utf-8')
    assert '_seurat_names' not in source and "report['renamed_columns']" not in source
    reader = Path(object_io.__file__).read_text(encoding='utf-8')
    assert '_rename_read(' in reader and '_rename_reads(' in reader


def _marker_data():
    rng = np.random.default_rng(1)
    counts = rng.poisson(0.5, size=(30, 12)).astype(float)
    counts[:15, :6] += rng.poisson(3, size=(15, 6))
    lognorm = np.log1p(counts / counts.sum(axis=1, keepdims=True) * 1e4)
    a = ad.AnnData(sparse.csr_matrix(counts),
                   obs=pd.DataFrame({'g': pd.Categorical(['A'] * 15 + ['B'] * 15)},
                                    index=[f'c{i}' for i in range(30)]),
                   var=pd.DataFrame(index=[f'gene{i}' for i in range(12)]))
    a.layers['lognorm'] = sparse.csr_matrix(lognorm)
    return a


def test_marker_columns_both_methods():
    import warnings
    from sctidy.annotation.markers import find_all_markers, filter_all_markers
    a = _marker_data()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', UserWarning)
        seurat = find_all_markers(a, source='layer:lognorm', groupby='g', route='seurat')
        scanpy = find_all_markers(a, source='layer:lognorm', groupby='g', route='scanpy',
                                  adjusted_p_value_cutoff=1.0, final_min_log2_fc=0.0,
                                  final_min_pct_in_group=0.0, final_min_pct_difference=0.0)
    core = ['p_value', 'avg_log2_fc', 'pct_1', 'pct_2', 'adjusted_p_value', 'cluster', 'gene_id']
    assert list(seurat.columns) == core and seurat.attrs['route'] == 'seurat'
    assert set(core) <= set(scanpy.columns)
    for table in (seurat, scanpy):
        assert not any('.' in c for c in table.columns)
    with pytest.raises(RenamedColumnError, match="'pct.1' was renamed to 'pct_1'"):
        filter_all_markers(seurat.rename(columns={'pct_1': 'pct.1'}))


def test_bulk_limma_p_value_column_hint():
    from sctidy.stats.bulk_limma import _check_p_options
    _check_p_options(0.05, 'fdr')
    _check_p_options(0.05, 'p_value')
    with pytest.raises(ValueError, match="'adj.P.Val' was renamed to 'fdr'"):
        _check_p_options(0.05, 'adj.P.Val')
    with pytest.raises(ValueError, match="'adj_P_Val' was renamed to 'fdr'"):
        _check_p_options(0.05, 'adj_P_Val')
    with pytest.raises(ValueError, match='select fdr or p_value'):
        _check_p_options(0.05, 'pvalue')


def test_sample_id_defaults():
    import inspect
    from sctidy.qc import filtering as sc_qc_filter, sample_split as sc_sample_split
    from sctidy.stats import composition_plotting as sc_composition_plotting
    assert inspect.signature(sc_qc_filter.preview_qc_mad).parameters['batch_column'].default == 'sample_id'
    assert inspect.signature(sc_qc_filter.run_qc_report).parameters['batch_column'].default == 'sample_id'
    assert inspect.signature(sc_sample_split.split_by_ident).parameters['identity_column'].default == 'sample_id'
    assert inspect.signature(
        sc_composition_plotting.prepare_cell_type_percentage).parameters['groupby'].default == 'sample_id'


def _defaults(node):
    args = node.args
    pos = args.args[len(args.args) - len(args.defaults):]
    pairs = list(zip(pos, args.defaults)) + [(a, d) for a, d in zip(args.kwonlyargs, args.kw_defaults) if d]
    return [(a.arg, d.value) for a, d in pairs if isinstance(d, ast.Constant) and isinstance(d.value, str)]


def test_no_orig_ident_defaults_in_package():
    hits = []
    for path in _package.source_files():
        tree = ast.parse(path.read_text(encoding='utf-8'))
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                hits += [(_package.relpath(path), node.name, k) for k, v in _defaults(node) if v == 'orig.ident']
    assert not hits


# Output column names that would violate the no-dot rule. Literal dotted names
# (Seurat/R spellings) must not be written as DataFrame columns or obs keys.
_DOTTED = {'pct.1', 'pct.2', 'P.Value', 'adj.P.Val', 'p.adjust', 'S.Score', 'G2M.Score',
           'scrublet.score', 'scrublet.class', 'scDblFinder.score', 'scDblFinder.class',
           'predicted.id', 'predicted.label', 'prediction.rejected', 'prediction.score.max',
           'prediction.score.margin', 'pvalues.adj', 'percent.mt', 'orig.ident', '.plot_facet',
           'seurat_clusters', 'gene_ID'}
# Allowed only as old-name hint maps, the read-time rename rules and the
# read-time workflow detection (old names are looked up, never output names).
_ALLOWED = {'core/_api_utils.py', 'core/column_names.py', 'stats/bulk_limma.py', 'core/_workflow.py'}


def test_no_public_output_builds_dotted_names():
    hits = []
    for path in _package.source_files():
        if _package.relpath(path) in _ALLOWED:
            continue
        tree = ast.parse(path.read_text(encoding='utf-8'))
        docstrings = {id(n.body[0].value) for n in ast.walk(tree)
                      if isinstance(n, (ast.Module, ast.FunctionDef, ast.ClassDef, ast.AsyncFunctionDef))
                      and n.body and isinstance(n.body[0], ast.Expr)
                      and isinstance(n.body[0].value, ast.Constant)}
        # Old names passed to the shared hint helpers are lookups, not outputs.
        hints = {id(c) for n in ast.walk(tree) if isinstance(n, ast.Call)
                 and getattr(n.func, 'id', getattr(n.func, 'attr', None)) in ('check_renamed', 'renamed_column_error')
                 for c in ast.walk(n)}
        docstrings |= hints
        for node in ast.walk(tree):
            if (isinstance(node, ast.Constant) and isinstance(node.value, str)
                    and node.value in _DOTTED and id(node) not in docstrings):
                hits.append((_package.relpath(path), node.lineno, node.value))
            if isinstance(node, ast.JoinedStr):
                head = ''.join(v.value for v in node.values if isinstance(v, ast.Constant))
                if '_res.' in head or head.endswith('_res.'):
                    hits.append((path.name, node.lineno, head))
    assert not hits, hits


def test_old_name_key_error_hint():
    with pytest.raises(KeyError, match="'total_counts' was renamed to 'nCount_RNA'"):
        check_renamed(['total_counts'])
    with pytest.raises(ValueError, match="'n_genes_by_counts' was renamed to 'nFeature_Spatial'"):
        check_renamed(['n_genes_by_counts'], assay='Spatial')
    with pytest.raises(RenamedColumnError, match="'pct_counts_mt' was renamed to 'pct_mt'"):
        check_renamed(['pct_counts_mt'])
    check_renamed(['not_a_known_old_name'])


def test_filter_qc_old_metric_hint():
    from sctidy.qc.metrics import calculate_qc
    from sctidy.qc.filtering import filter_qc
    out = calculate_qc(_qc_data(), source='X')
    with pytest.raises(RenamedColumnError, match="'total_counts' was renamed to 'nCount_RNA'"):
        filter_qc(out, method='mad', qc_columns=['total_counts'])


# ---------------------------------------------------------------- naming batch 3 B: collision hint
def _two_reductions():
    a = _graph_data()
    a.obsm['X_harmony'] = a.obsm['X_pca'] + 0.1
    return a


def _no_graph_key_suggestion(text, *graph_keys):
    for key in graph_keys:
        base = key[:-4] if key.endswith('_snn') else key
        assert f'cluster_prefix={key!r}' not in text and f'cluster_prefix={base!r}' not in text


def test_snn_collision_suggests_reduction_not_graph_key():
    from sctidy.pp.dimensionality import build_neighbors
    from sctidy.clustering.graph_clusters import find_clusters
    a = find_clusters(_snn(_two_reductions()), route='seurat', resolutions=0.8)
    h = build_neighbors(a, route='seurat', reduction='harmony', dims=3, n_neighbors=5, key_added='integrated_snn')
    with pytest.raises(ValueError) as info:
        find_clusters(h, route='seurat', graph_key='integrated_snn', resolutions=0.8)
    text = str(info.value)
    assert "cluster_prefix='harmony'" in text and '-> harmony_seurat_leiden_igraph_res_0_8' in text
    assert "existing column: graph 'snn'" in text and "this run: graph 'integrated_snn' (on reduction 'harmony')" in text
    _no_graph_key_suggestion(text, 'integrated_snn', 'snn')
    # Same graph and reduction as the existing column: no specific value.
    with pytest.raises(ValueError) as info:
        find_clusters(a, route='seurat', graph_key='snn', resolutions=0.8)
    text = str(info.value)
    assert "(built on 'pca')" in text and 'now built on' not in text and "(on reduction 'pca')" in text
    assert text.endswith('pass overwrite=True or choose a cluster_prefix')
    assert "cluster_prefix='" not in text
    # The prefixed name already exists: no specific value.
    taken = h.copy()
    taken.obs['harmony_seurat_leiden_igraph_res_0_8'] = '0'
    with pytest.raises(ValueError, match='choose a cluster_prefix$') as info:
        find_clusters(taken, route='seurat', graph_key='integrated_snn', resolutions=0.8)
    assert "cluster_prefix='" not in str(info.value)


def test_snn_collision_unknown_reduction_gives_no_value():
    from sctidy.clustering.graph_clusters import find_clusters
    a = find_clusters(_snn(_two_reductions()), route='seurat', resolutions=0.8)
    a.obsp['custom'] = a.obsp['snn'].copy()          # no build_neighbors(route='seurat') record
    with pytest.raises(ValueError) as info:   # raised before the graph-type warning
        find_clusters(a, route='seurat', graph_key='custom', resolutions=0.8)
    text = str(info.value)
    assert "this run: graph 'custom', reduction unknown" in text
    assert "cluster_prefix='" not in text and text.endswith('choose a cluster_prefix')


def test_scanpy_multiresolution_collision_suggests_reduction():
    pytest.importorskip('leidenalg')
    from sctidy.pp.dimensionality import build_neighbors
    from sctidy.clustering.graph_clusters import _cluster_leiden as cluster_leiden, find_clusters
    a = build_neighbors(_two_reductions(), route='scanpy', reduction='pca', n_neighbors=5)
    a = cluster_leiden(a, neighbors_key='neighbors', resolution=0.8)
    b = build_neighbors(a, route='scanpy', reduction='harmony', n_neighbors=5, key_added='hn')
    with pytest.raises(ValueError) as info:
        find_clusters(b, route='scanpy', graph_key='hn', resolutions=[0.8])
    text = str(info.value)
    assert "cluster_prefix='harmony'" in text and '-> harmony_scanpy_leiden_res_0_8' in text
    assert "existing column: graph 'neighbors' (built on 'pca')" in text
    _no_graph_key_suggestion(text, 'hn', 'neighbors')
    with pytest.raises(ValueError) as info:
        find_clusters(b, route='scanpy', graph_key='neighbors', resolutions=[0.8])
    text = str(info.value)
    assert "cluster_prefix='" not in text and text.endswith('choose a cluster_prefix')
    # Graph config without use_rep: the reduction cannot be derived.
    c = b.copy()
    del c.uns['hn']['params']['use_rep']
    with pytest.raises(ValueError) as info:
        find_clusters(c, route='scanpy', graph_key='hn', resolutions=[0.8])
    text = str(info.value)
    assert "graph 'hn', reduction unknown" in text and "cluster_prefix='" not in text
    # No cluster_columns record for the existing column: new reduction still suggested.
    d = b.copy()
    del d.uns['sctidy']['cluster_columns']
    with pytest.raises(ValueError) as info:
        find_clusters(d, route='scanpy', graph_key='hn', resolutions=[0.8])
    text = str(info.value)
    assert 'no cluster_columns record' in text and "cluster_prefix='harmony'" in text


def test_run_clustering_collision_suggests_reduction():
    pytest.importorskip('leidenalg')
    pytest.importorskip('umap')
    from sctidy.clustering.scanpy_clustering import _run_clustering as run_clustering
    out = run_clustering(_two_reductions(), reduction='pca', resolutions=(0.8,), n_neighbors=5)
    with pytest.raises(ValueError) as info:
        run_clustering(out, reduction='harmony', resolutions=(0.8,), n_neighbors=5,
                       neighbors_key='other', umap_key='other_umap')
    text = str(info.value)
    assert "cluster_prefix='harmony'" in text and "this run: graph 'other' (on reduction 'harmony')" in text
    _no_graph_key_suggestion(text, 'other', 'neighbors')
    with pytest.raises(ValueError) as info:
        run_clustering(out, reduction='pca', resolutions=(0.8,), n_neighbors=5,
                       neighbors_key='other', umap_key='other_umap')
    text = str(info.value)
    assert "cluster_prefix='" not in text and text.endswith('choose a cluster_prefix')
    # An existing run prefix is replaced by the suggestion, not stacked.
    pref = run_clustering(_two_reductions(), reduction='pca', resolutions=(0.8,), n_neighbors=5,
                          cluster_prefix='pca')
    with pytest.raises(ValueError) as info:
        run_clustering(pref, reduction='harmony', resolutions=(0.8,), n_neighbors=5,
                       neighbors_key='other', umap_key='other_umap', cluster_prefix='pca')
    assert '-> harmony_scanpy_leiden_res_0_8' in str(info.value)


# ---------------------------------------------------------------- naming batch 3 E: frozen use_rep
def test_snn_collision_names_recorded_reduction_after_new_graph():
    from sctidy.pp.dimensionality import build_neighbors
    from sctidy.clustering.graph_clusters import find_clusters
    a = find_clusters(_snn(_two_reductions()), route='seurat', resolutions=0.8)
    record = a.uns['sctidy']['cluster_columns']['seurat_leiden_igraph_res_0_8']
    assert record['use_rep'] == 'X_pca'
    # The SNN graph record keeps its latest call only; the column record keeps 'pca'.
    h = build_neighbors(a, route='seurat', reduction='harmony', dims=3, n_neighbors=5, key_added='hsnn')
    with pytest.raises(ValueError) as info:
        find_clusters(h, route='seurat', graph_key='hsnn', resolutions=0.8)
    text = str(info.value)
    assert "existing column: graph 'snn' (built on 'pca')" in text
    assert "this run: graph 'hsnn' (on reduction 'harmony')" in text
    assert "cluster_prefix='harmony'" in text and 'reduction unknown' not in text
    out = find_clusters(h, route='seurat', graph_key='hsnn', resolutions=0.8, cluster_prefix='harmony')
    assert out.uns['sctidy']['cluster_columns']['harmony_seurat_leiden_igraph_res_0_8']['use_rep'] == 'X_harmony'
    assert out.uns['sctidy']['cluster_columns']['seurat_leiden_igraph_res_0_8']['use_rep'] == 'X_pca'
    # Records without the field (older objects) fall back to the graph's current config.
    old = h.copy()
    del old.uns['sctidy']['cluster_columns']['seurat_leiden_igraph_res_0_8']['use_rep']
    with pytest.raises(ValueError) as info:
        find_clusters(old, route='seurat', graph_key='hsnn', resolutions=0.8)
    assert "existing column: graph 'snn', reduction unknown" in str(info.value)
    # A recorded None stays unknown and is not replaced by the current config.
    none = a.copy()
    none.uns['sctidy']['cluster_columns']['seurat_leiden_igraph_res_0_8']['use_rep'] = None
    with pytest.raises(ValueError) as info:
        find_clusters(none, route='seurat', graph_key='snn', resolutions=0.8)
    assert "existing column: graph 'snn', reduction unknown" in str(info.value)


def test_scanpy_collision_names_recorded_reduction_after_rebuild():
    pytest.importorskip('leidenalg')
    from sctidy.pp.dimensionality import build_neighbors
    from sctidy.clustering.graph_clusters import _cluster_leiden as cluster_leiden, find_clusters
    a = build_neighbors(_two_reductions(), route='scanpy', reduction='pca', n_neighbors=5)
    a = cluster_leiden(a, neighbors_key='neighbors', resolution=0.8)
    assert a.uns['sctidy']['cluster_columns']['scanpy_leiden_res_0_8']['use_rep'] == 'X_pca'
    # The same neighbors key rebuilt on harmony: the column was still made on pca.
    with pytest.warns(UserWarning, match='Existing downstream results retained'):
        b = build_neighbors(a, route='scanpy', reduction='harmony', n_neighbors=5, overwrite=True)
    assert b.uns['neighbors']['params']['use_rep'] == 'X_harmony'
    with pytest.raises(ValueError) as info:
        find_clusters(b, route='scanpy', graph_key='neighbors', resolutions=[0.8])
    text = str(info.value)
    assert "existing column: graph 'neighbors' (built on 'pca')" in text
    assert "this run: graph 'neighbors' (on reduction 'harmony')" in text
    assert "cluster_prefix='harmony'" in text
    old = b.copy()
    del old.uns['sctidy']['cluster_columns']['scanpy_leiden_res_0_8']['use_rep']
    with pytest.raises(ValueError) as info:
        find_clusters(old, route='scanpy', graph_key='neighbors', resolutions=[0.8])
    text = str(info.value)
    assert "existing column: graph 'neighbors' (now built on 'harmony')" in text
    assert "cluster_prefix='" not in text


def test_run_clustering_records_use_rep():
    pytest.importorskip('leidenalg')
    pytest.importorskip('umap')
    from sctidy.clustering.scanpy_clustering import _run_clustering as run_clustering
    out = run_clustering(_two_reductions(), reduction='harmony', resolutions=(0.8,), n_neighbors=5)
    assert out.uns['sctidy']['cluster_columns']['scanpy_leiden_res_0_8']['use_rep'] == 'X_harmony'


# ---------------------------------------------------------------- naming batch 3 D: graph_type
def _graph_type_warnings(caught):
    return [w for w in caught if 'graph type' in str(w.message)]


def test_snn_graph_type_recorded_and_warning():
    import warnings
    from sctidy.clustering.graph_clusters import find_clusters
    a = _snn(_graph_data())
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        out = find_clusters(a, route='seurat', resolutions=[0.8, 1])
    assert _graph_type_warnings(caught) == []
    assert out.uns['sctidy']['cluster_columns']['seurat_leiden_igraph_res_0_8']['graph_type'] == 'snn'
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        nn = find_clusters(a, route='seurat', graph_key='snn_nn', resolutions=[0.8, 1])
    found = _graph_type_warnings(caught)
    assert len(found) == 1 and issubclass(found[0].category, UserWarning)
    text = str(found[0].message)
    assert "graph_key 'snn_nn' has graph type 'nn'" in text
    assert "cluster_prefix='nn'" in text and 'nn_seurat_leiden_igraph_res_0_8' in text
    assert found[0].filename == __file__
    assert 'seurat_leiden_igraph_res_0_8' in nn.obs     # names unchanged
    assert nn.uns['sctidy']['cluster_columns']['seurat_leiden_igraph_res_1_0']['graph_type'] == 'nn'
    a.obsp['custom'] = a.obsp['snn'].copy()
    with pytest.warns(UserWarning, match="graph_key 'custom' has graph type 'unknown'") as rec:
        unk = find_clusters(a, route='seurat', graph_key='custom', resolutions=0.8)
    assert 'cluster_prefix naming the graph type' in str(_graph_type_warnings(rec.list)[0].message)
    assert unk.uns['sctidy']['cluster_columns']['seurat_leiden_igraph_res_0_8']['graph_type'] == 'unknown'
    np.testing.assert_array_equal(unk.obs['seurat_leiden_igraph_res_0_8'].to_numpy(),
                                  out.obs['seurat_leiden_igraph_res_0_8'].to_numpy())
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        find_clusters(a, route='seurat', graph_key='snn_nn', resolutions=0.8, cluster_prefix='knn')
    found = _graph_type_warnings(caught)
    assert len(found) == 1 and "cluster_prefix='nn'" not in str(found[0].message)


def test_scanpy_graph_type_recorded():
    pytest.importorskip('leidenalg')
    from sctidy.pp.dimensionality import build_neighbors
    from sctidy.clustering.graph_clusters import (
        _cluster_leiden as cluster_leiden,
        _cluster_louvain as cluster_louvain,
    )
    a = build_neighbors(_graph_data(), route='scanpy', reduction='pca', n_neighbors=5)
    out = cluster_leiden(a, neighbors_key='neighbors', resolution=0.8)
    assert out.uns['sctidy']['cluster_columns']['scanpy_leiden_res_0_8']['graph_type'] == 'umap_connectivities'
    gauss = a.copy()
    gauss.uns['neighbors']['params']['method'] = 'gauss'
    out = cluster_louvain(gauss, neighbors_key='neighbors', resolution=0.8)
    assert out.uns['sctidy']['cluster_columns']['scanpy_louvain_res_0_8']['graph_type'] == 'gauss_connectivities'
    bare = a.copy()
    del bare.uns['neighbors']['params']['method']
    out = cluster_leiden(bare, neighbors_key='neighbors', resolution=0.8)
    assert out.uns['sctidy']['cluster_columns']['scanpy_leiden_res_0_8']['graph_type'] == 'umap_connectivities'


def test_run_clustering_graph_type_recorded():
    pytest.importorskip('leidenalg')
    pytest.importorskip('umap')
    from sctidy.clustering.scanpy_clustering import _run_clustering as run_clustering
    out = run_clustering(_graph_data(), reduction='pca', resolutions=(0.2, 1), n_neighbors=5)
    registry = out.uns['sctidy']['cluster_columns']
    assert {registry[c]['graph_type'] for c in ('scanpy_leiden_res_0_2', 'scanpy_leiden_res_1_0')} \
        == {'umap_connectivities'}


def test_imported_cluster_columns_graph_type():
    from sctidy.core.column_names import standardize_column_names
    a = _graph_data()
    a.obs['RNA_snn_res.0.5'] = '0'
    a.obs['leiden'] = pd.Categorical(['0'] * a.n_obs)
    a.uns['leiden'] = {'params': {'resolution': 0.8}}
    a.obs['louvain'] = pd.Categorical(['0'] * a.n_obs)
    a.uns['louvain'] = {'params': {'resolution': 1.0, 'neighbors_key': 'neighbors'}}
    a.uns['neighbors'] = {'params': {'method': 'umap'}}
    with pytest.warns(UserWarning):
        out = standardize_column_names(a)
    registry = out.uns['sctidy']['cluster_columns']
    assert registry['seurat_louvain_res_0_5']['graph_type'] == 'snn'
    assert registry['seurat_louvain_res_0_5']['status'] == 'inferred'
    assert registry['seurat_louvain_res_0_5']['algorithm'] == 'louvain'
    assert registry['scanpy_leiden_res_0_8']['graph_type'] == 'unknown'
    assert registry['scanpy_louvain_res_1_0']['graph_type'] == 'umap_connectivities'
    assert registry['seurat_louvain_res_0_5']['use_rep'] is None
    assert registry['scanpy_leiden_res_0_8']['use_rep'] is None
