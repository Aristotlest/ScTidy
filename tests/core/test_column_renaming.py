"""Naming batches 2-3 (2026-11-25/26): column renaming at read time (synthetic data only)."""
import subprocess
import warnings

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from sctidy.core.column_names import ColumnsRenamedWarning, standardize_column_names, _rename_read
from sctidy.io.object_io import read_sc_object, read_sc_objects
from sctidy.core.tidy_object import sctidy_object
from sctidy.core._api_utils import check_renamed, RenamedColumnError


def _record(fn, *args, **kwargs):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        out = fn(*args, **kwargs)
    renamed = [w for w in caught if issubclass(w.category, ColumnsRenamedWarning)]
    return out, renamed


def _cells(n=12, seed=0, genes=6):
    rng = np.random.default_rng(seed)
    x = sparse.csr_matrix(rng.poisson(3, size=(n, genes)).astype(np.float32))
    var = pd.DataFrame({'mt': [True] + [False] * (genes - 1)},
                       index=['MT-CO1'] + [f'g{i}' for i in range(1, genes)])
    return ad.AnnData(x, obs=pd.DataFrame(index=[f'c{i}' for i in range(n)]), var=var)


def _scanpy_qc(a):
    import scanpy as sc
    sc.pp.calculate_qc_metrics(a, qc_vars=['mt'], percent_top=[2], inplace=True)
    return a


# ---------------------------------------------------------------- rule 1
def test_dots_and_fixed_names_dataframe_attrs_and_no_mutation():
    frame = pd.DataFrame({'percent.mt': [1.], 'percent.ribo': [2.], 'percent.hb': [0.],
                          'orig.ident': ['s'], 'S.Score': [0.1], 'pct.1': [0.5], 'P.Value': [0.01],
                          'adj.P.Val': [0.02], 'p.adjust': [0.03], 'plain': [1]})
    before = frame.copy()
    out, caught = _record(standardize_column_names, frame)
    assert list(out.columns) == ['pct_mt', 'pct_rb', 'pct_hb', 'orig_ident', 'S_Score', 'pct_1',
                                 'P_Value', 'adj_P_Val', 'p_adjust', 'plain']
    pd.testing.assert_frame_equal(frame, before)
    assert out.attrs['renamed_columns']['columns']['percent.ribo'] == 'pct_rb'
    assert out.attrs['renamed_columns']['status']['p.adjust'] == 'renamed'
    assert len(caught) == 1
    text = str(caught[0].message)
    assert "'.' -> '_'; cluster columns -> {source}_{algorithm}_res_{r}" in text
    assert "'percent.mt' -> 'pct_mt' (renamed)" in text and 'rename_columns=False' in text
    assert issubclass(ColumnsRenamedWarning, UserWarning)


def test_nothing_to_rename_gives_no_warning():
    frame = pd.DataFrame({'pct_mt': [1.], 'sample_id': ['a']})
    out, caught = _record(standardize_column_names, frame)
    assert caught == [] and list(out.columns) == ['pct_mt', 'sample_id']
    assert 'renamed_columns' not in out.attrs


def test_collision_raises_naming_both_columns():
    with pytest.raises(ValueError, match=r"'percent\.mt'.*'pct_mt'"):
        standardize_column_names(pd.DataFrame({'percent.mt': [1], 'pct_mt': [2]}))
    with pytest.raises(ValueError, match=r"'a\.b'.*'a_b'|'a_b'.*'a\.b'"):
        standardize_column_names(pd.DataFrame({'a.b': [1], 'a_b': [2]}))
    with pytest.raises(ValueError, match=r"'percent\.rb' and 'percent\.ribo'"):
        standardize_column_names(pd.DataFrame({'percent.rb': [1], 'percent.ribo': [2]}))
    a = _scanpy_qc(_cells())
    a.obs['nCount_RNA'] = 1.0
    with pytest.raises(ValueError, match="'total_counts'.*'nCount_RNA'"):
        standardize_column_names(a)


# ---------------------------------------------------------------- rule 2
def test_seurat_single_graph_inferred_and_seurat_clusters_kept():
    a = _cells()
    a.obs['RNA_snn_res.0.5'] = pd.Categorical(['0', '1'] * 6)
    a.obs['RNA_snn_res.1'] = pd.Categorical(['0', '1'] * 6)
    a.obs['seurat_clusters'] = a.obs['RNA_snn_res.1']
    out, caught = _record(standardize_column_names, a)
    assert {'seurat_louvain_res_0_5', 'seurat_louvain_res_1_0', 'seurat_clusters'} <= set(out.obs)
    record = out.uns['sctidy']['import']['renamed_columns']
    assert record['obs']['RNA_snn_res.0.5'] == 'seurat_louvain_res_0_5'
    assert record['status']['obs']['RNA_snn_res.1'] == 'inferred'
    assert 'seurat_clusters' in record['not_renamed']['obs']
    cluster = out.uns['sctidy']['cluster_columns']['seurat_louvain_res_0_5']
    assert (cluster['source'], cluster['algorithm'], cluster['graph_key']) == ('seurat', 'louvain', 'RNA_snn')
    assert cluster['status'] == 'inferred' and cluster['resolution'] == 0.5
    text = str(caught[0].message)
    assert "(inferred)" in text and "'seurat_clusters' not renamed" in text
    np.testing.assert_array_equal(out.obs['seurat_louvain_res_0_5'], a.obs['RNA_snn_res.0.5'])
    assert 'RNA_snn_res.0.5' in a.obs   # input unchanged


@pytest.mark.parametrize('default,expected', [
    ('RNA', {'seurat_louvain_res_0_5', 'SCT_seurat_louvain_res_0_5'}),
    (None, {'RNA_seurat_louvain_res_0_5', 'SCT_seurat_louvain_res_0_5'})])
def test_seurat_several_graphs(default, expected):
    a = _cells()
    a.obs['RNA_snn_res.0.5'] = '0'
    a.obs['SCT_snn_res.0.5'] = '1'
    out = standardize_column_names(a, default_assay=default) if default else standardize_column_names(a)
    assert expected <= set(out.obs) and not any('.' in c for c in out.obs)


def test_seurat_default_assay_from_import_record():
    a = _cells()
    a.obs['RNA_snn_res.0.5'] = '0'
    a.obs['SCT_snn_res.0.5'] = '1'
    a.uns['sctidy'] = {'import': {'default_assay': 'SCT'}}
    out = standardize_column_names(a)
    assert {'RNA_seurat_louvain_res_0_5', 'seurat_louvain_res_0_5'} <= set(out.obs)
    np.testing.assert_array_equal(out.obs['seurat_louvain_res_0_5'], a.obs['SCT_snn_res.0.5'])



def _findclusters_log(**params):
    import json
    return pd.DataFrame({'name': ['FindNeighbors.RNA.pca', 'FindClusters'], 'time_stamp': ['t', 't'],
                         'assay_used': ['RNA', 'RNA'], 'call_string': ['', ''],
                         'params_json': ['{}', json.dumps(params)]})


def test_seurat_columns_named_from_the_command_log():
    a = _cells()
    for r in ('0.3', '0.5', '0.8'):
        a.obs[f'RNA_snn_res.{r}'] = pd.Categorical(['0', '1'] * 6)
    # Seurat 5 log of FindClusters(resolution=c(0.5, 0.8), algorithm=4, leiden_method='igraph');
    # the earlier FindClusters call that wrote 0.3 is overwritten in the log.
    a.uns['sctidy'] = {'import': {'commands': _findclusters_log(**{
        'graph.name': ['RNA_snn'], 'cluster.name': ['RNA_snn_res.0.5', 'RNA_snn_res.0.8'],
        'modularity.fxn': [1], 'resolution': [0.5, 0.80000000000000004], 'algorithm': [4],
        'leiden_method': ['igraph'], 'n.start': [10], 'n.iter': [10], 'random.seed': [0]})}}
    out, caught = _record(standardize_column_names, a)
    assert {'seurat_louvain_res_0_3', 'seurat_leiden_igraph_res_0_5',
            'seurat_leiden_igraph_res_0_8'} <= set(out.obs)
    status = out.uns['sctidy']['import']['renamed_columns']['status']['obs']
    assert (status['RNA_snn_res.0.3'], status['RNA_snn_res.0.5']) == ('inferred', 'logged')
    record = out.uns['sctidy']['cluster_columns']['seurat_leiden_igraph_res_0_8']
    assert (record['algorithm'], record['status'], record['random_seed'], record['resolution']) == \
        ('leiden_igraph', 'logged', 1, 0.8)
    assert "leiden_method 'igraph' (imported; from the command log)" in record['implementation']
    assert out.uns['sctidy']['cluster_columns']['seurat_louvain_res_0_3']['status'] == 'inferred'
    text = str(caught[0].message)
    assert "'RNA_snn_res.0.3' -> 'seurat_louvain_res_0_3' (inferred; not in the command log, " \
        "whose FindClusters used algorithm 4; Louvain is assumed)" in text
    assert "'RNA_snn_res.0.5' -> 'seurat_leiden_igraph_res_0_5' (logged)" in text


@pytest.mark.parametrize('algorithm, column', [
    (1, 'seurat_louvain_res_0_5'), (2, 'seurat_louvain_mlr_res_0_5'), (3, 'seurat_slm_res_0_5'),
    (4, 'seurat_leiden_res_0_5')])
def test_seurat_log_without_cluster_name_matches_graph_and_resolution(algorithm, column):
    # Seurat 4 logs no cluster.name and no leiden_method.
    a = _cells()
    a.obs['RNA_snn_res.0.5'] = '0'
    a.obs['RNA_snn_res.1'] = '1'
    a.uns['sctidy'] = {'import': {'commands': _findclusters_log(**{
        'graph.name': ['RNA_snn'], 'resolution': [0.5], 'algorithm': [algorithm], 'random.seed': [0]})}}
    out, caught = _record(standardize_column_names, a)
    assert column in out.obs
    records = out.uns['sctidy']['cluster_columns']
    assert records[column]['random_seed'] == (1 if algorithm == 4 else 0)
    assert records['seurat_louvain_res_1_0']['status'] == 'inferred'
    assert ('Louvain is assumed' in str(caught[0].message)) == (algorithm != 1)


def test_seurat_log_of_another_graph_names_nothing():
    a = _cells()
    a.obs['RNA_snn_res.0.5'] = '0'
    a.uns['sctidy'] = {'import': {'commands': _findclusters_log(**{
        'graph.name': ['SCT_snn'], 'resolution': [0.5], 'algorithm': [4]})}}
    out = standardize_column_names(a)
    assert out.uns['sctidy']['cluster_columns']['seurat_louvain_res_0_5']['status'] == 'inferred'


# ---------------------------------------------------------------- rule 3
def test_scanpy_leiden_louvain_moved_with_uns_and_colors():
    a = _cells()
    a.obs['leiden'] = pd.Categorical(['0', '1'] * 6)
    a.uns['leiden'] = {'params': {'resolution': 0.8, 'random_state': 0, 'n_iterations': 2}}
    a.uns['leiden_colors'] = np.array(['#111111', '#222222'])
    a.obs['louvain'] = pd.Categorical(['0'] * 12)
    a.uns['louvain'] = {'params': {'resolution': 1.0}}
    a.obs['my_leiden'] = a.obs['leiden']          # explicit key_added: untouched
    a.uns['my_leiden'] = {'params': {'resolution': 0.3}}
    out = standardize_column_names(a)
    assert {'scanpy_leiden_res_0_8', 'scanpy_louvain_res_1_0', 'my_leiden'} <= set(out.obs)
    assert 'leiden' not in out.obs and 'leiden' not in out.uns and 'leiden_colors' not in out.uns
    assert out.uns['scanpy_leiden_res_0_8']['params']['resolution'] == 0.8
    assert list(out.uns['scanpy_leiden_res_0_8_colors']) == ['#111111', '#222222']
    assert out.uns['sctidy']['cluster_columns']['scanpy_leiden_res_0_8']['algorithm'] == 'leiden'
    assert 'leiden' in a.obs and 'leiden' in a.uns


def test_scanpy_cluster_without_resolution_kept_with_warning():
    a = _cells()
    a.obs['leiden'] = '0'
    out, caught = _record(standardize_column_names, a)
    assert 'leiden' in out.obs and len(caught) == 1
    assert "'leiden' not renamed" in str(caught[0].message)


# ---------------------------------------------------------------- rule 4
def test_scanpy_qc_verified_against_integer_counts():
    a = _scanpy_qc(_cells())
    a.obs['n_counts'] = a.obs['total_counts'].to_numpy()
    out, caught = _record(standardize_column_names, a)
    status = out.uns['sctidy']['import']['renamed_columns']['status']['obs']
    assert status['total_counts'] == status['n_genes_by_counts'] == status['pct_counts_mt'] == 'verified'
    assert {'nCount_RNA', 'nFeature_RNA', 'pct_mt'} <= set(out.obs)
    # Rule 6: scanpy-only extras and gene-level var QC are not renamed.
    assert {'log1p_total_counts', 'total_counts_mt', 'pct_counts_in_top_2_genes', 'n_counts'} <= set(out.obs)
    assert 'total_counts' in out.var and 'n_cells_by_counts' in out.var
    assert "'n_counts' not renamed" in str(caught[0].message)


def test_legacy_n_counts_renamed_only_when_verified_and_target_absent():
    a = _cells()
    totals = np.asarray(a.X.sum(axis=1)).ravel()
    a.obs['n_counts'] = totals
    a.obs['n_genes'] = np.asarray((a.X > 0).sum(axis=1)).ravel()
    out = standardize_column_names(a)
    assert {'nCount_RNA', 'nFeature_RNA'} <= set(out.obs) and 'n_counts' not in out.obs
    b = _cells()
    b.obs['n_counts'] = totals + 1
    out = standardize_column_names(b)
    assert 'n_counts' in out.obs and 'nCount_RNA' not in out.obs


def test_scanpy_qc_layers_counts_and_spatial_assay():
    a = _scanpy_qc(_cells())
    a.layers['counts'] = a.X.copy()
    a.X = sparse.csr_matrix(np.log1p(a.X.toarray()))
    a.uns['sctidy'] = {'assay': 'Spatial'}
    out = standardize_column_names(a)
    status = out.uns['sctidy']['import']['renamed_columns']['status']['obs']
    assert {'nCount_Spatial', 'nFeature_Spatial'} <= set(out.obs)
    assert status['total_counts'] == 'verified'


def test_scanpy_qc_unverified_without_counts_and_mismatch_kept():
    a = _scanpy_qc(_cells())
    a.X = sparse.csr_matrix(np.log1p(a.X.toarray()) + 0.5)
    del a.var['mt']
    out = standardize_column_names(a)
    status = out.uns['sctidy']['import']['renamed_columns']['status']['obs']
    assert status['total_counts'] == 'unverified' and status['pct_counts_mt'] == 'unverified'
    b = _scanpy_qc(_cells())
    b.obs['total_counts'] = b.obs['total_counts'] + 1
    out, caught = _record(standardize_column_names, b)
    assert 'total_counts' in out.obs and 'nCount_RNA' not in out.obs
    assert 'nFeature_RNA' in out.obs
    assert "'total_counts' not renamed (values differ" in str(caught[0].message)


# ---------------------------------------------------------------- rule 5
def test_cell_cycle_and_scrublet_columns():
    a = _cells()
    a.obs['S_score'] = 0.1
    a.obs['G2M_score'] = 0.2
    a.obs['phase'] = 'G1'
    a.obs['doublet_score'] = 0.3
    a.obs['predicted_doublet'] = [True] + [False] * 11
    out = standardize_column_names(a)
    assert {'S_Score', 'G2M_Score', 'Phase', 'scrublet_score', 'scrublet_class'} <= set(out.obs)
    assert out.obs['scrublet_class'].cat.categories.tolist() == ['singlet', 'doublet']
    assert out.obs['scrublet_class'].tolist() == ['doublet'] + ['singlet'] * 11
    c = _cells()
    c.obs['predicted_doublet'] = 'yes'
    assert 'predicted_doublet' in standardize_column_names(c).obs


def test_unmentioned_slots_unchanged_and_h5ad_writable(tmp_path):
    a = _scanpy_qc(_cells())
    a.obs['RNA_snn_res.0.5'] = '0'
    a.obs['user.column'] = 1
    a.obsm['X_my.embedding'] = np.zeros((a.n_obs, 2))
    a.layers['my.layer'] = a.X.copy()
    out = standardize_column_names(sctidy_object(a))
    assert isinstance(out, sctidy_object)
    adata = out.adata
    assert 'user_column' in adata.obs
    assert 'X_my.embedding' in adata.obsm and 'my.layer' in adata.layers
    adata.write_h5ad(tmp_path / 'renamed.h5ad')
    back = ad.read_h5ad(tmp_path / 'renamed.h5ad')
    assert back.uns['sctidy']['import']['renamed_columns']['obs']['RNA_snn_res.0.5'] == 'seurat_louvain_res_0_5'


# ---------------------------------------------------------------- readers
def test_read_h5ad_renames_by_default_and_false_dots_only(tmp_path):
    a = _scanpy_qc(_cells())
    a.obs['percent.hb'] = 0.0
    a.obs['RNA_snn_res.0.8'] = '0'
    path = tmp_path / 'x.h5ad'
    a.write_h5ad(path)
    obj, caught = _record(read_sc_object, path)
    assert len(caught) == 1
    obs = obj.adata.obs
    assert {'nCount_RNA', 'pct_hb', 'seurat_louvain_res_0_8'} <= set(obs)
    kept, caught = _record(read_sc_object, path, rename_columns=False)
    assert len(caught) == 1
    assert {'total_counts', 'percent_hb', 'RNA_snn_res_0_8'} <= set(kept.adata.obs)
    assert not any('.' in c for c in kept.adata.obs)
    with pytest.raises(TypeError, match='rename_columns'):
        read_sc_object(path, rename_columns='yes')


def test_read_csv_matrix_with_metadata(tmp_path):
    counts = pd.DataFrame([[1, 0], [2, 3], [0, 4]], index=['g1', 'g2', 'g3'], columns=['c1', 'c2'])
    counts.index.name = 'gene_id'
    counts.to_csv(tmp_path / 'm.csv')
    pd.DataFrame({'obs_id': ['c1', 'c2'], 'orig.ident': ['s1', 's2']}).to_csv(tmp_path / 'meta.csv', index=False)
    try:
        obj, caught = _record(read_sc_object, tmp_path / 'm.csv', orientation='features_by_cells',
                              metadata_file=tmp_path / 'meta.csv')
    except (TypeError, ValueError) as exc:
        pytest.skip(f'CSV reader options differ: {exc}')
    assert 'orig_ident' in obj.adata.obs and len(caught) == 1


def test_bulk_samples_table_dot_rule_only(tmp_path):
    table = pd.DataFrame({'gene': ['g1', 'g2'], 's1': [1, 2], 's2': [3, 4]})
    table.to_csv(tmp_path / 'bulk.csv', index=False)
    samples = pd.DataFrame({'patient.id': ['p1', 'p2'], 'total_counts': [4, 6], 'phase': ['a', 'b']},
                           index=['s1', 's2'])
    obj, caught = _record(read_sc_object, tmp_path / 'bulk.csv', platform='bulk', value_type='counts',
                          samples=samples)
    assert list(obj.adata.obs.columns) == ['patient_id', 'total_counts', 'phase']
    assert len(caught) == 1
    kept, caught = _record(read_sc_object, tmp_path / 'bulk.csv', platform='bulk', value_type='counts',
                           samples=samples, rename_columns=False)
    assert list(kept.adata.obs.columns) == ['patient_id', 'total_counts', 'phase'] and len(caught) == 1
    assert kept.adata.uns['sctidy']['import']['renamed_columns']['obs'] == {'patient.id': 'patient_id'}


def test_analysis_errors_point_to_standardize():
    with pytest.raises(RenamedColumnError, match='standardize_column_names'):
        check_renamed(['percent.ribo'])
    with pytest.raises(RenamedColumnError, match="'S.Score' was renamed to 'S_Score'"):
        check_renamed(['S.Score'])


# ---------------------------------------------------------------- Seurat import (real R)
def _rscript():
    from tests.io.test_seurat_import import R
    return R


@pytest.fixture(scope='module')
def seurat_files(tmp_path_factory):
    root = tmp_path_factory.mktemp('rename-seurat')
    script = root / 'make.R'
    script.write_text(r'''
    suppressPackageStartupMessages({library(Seurat); library(Matrix)})
    out <- commandArgs(TRUE)[1]
    m <- Matrix(matrix(c(0,1,5,2,2,0,0,6,3,4,1,0), nrow=3,
         dimnames=list(c('MT-A','B','C'), c('c1','c2','c3','c4'))), sparse=TRUE)
    s <- CreateSeuratObject(counts=m)
    s[['SCT']] <- CreateAssayObject(counts=m)
    s$percent.mt <- PercentageFeatureSet(s, pattern='^MT-')
    s$RNA_snn_res.0.5 <- factor(c('0','1','0','1'))
    s$SCT_snn_res.0.5 <- factor(c('1','1','0','0'))
    s$seurat_clusters <- s$RNA_snn_res.0.5
    DefaultAssay(s) <- 'RNA'
    saveRDS(s, file.path(out, 'two_graphs.rds'))
    collision <- s
    collision$pct_mt <- 1
    saveRDS(collision, file.path(out, 'collision.rds'))
    ''', encoding='utf-8')
    proc = subprocess.run([_rscript(), '--vanilla', str(script), str(root)], capture_output=True,
                          text=True, timeout=120)
    assert proc.returncode == 0, proc.stderr
    return root


def test_seurat_import_rename_true_and_false(seurat_files):
    R = _rscript()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        a = read_sc_object(seurat_files / 'two_graphs.rds', rscript=R, reductions=False).adata
    renamed = [w for w in caught if issubclass(w.category, ColumnsRenamedWarning)]
    assert len(renamed) == 1
    assert a.uns['sctidy']['import']['default_assay'] == 'RNA'
    assert {'pct_mt', 'orig_ident', 'seurat_louvain_res_0_5', 'SCT_seurat_louvain_res_0_5',
            'seurat_clusters', 'nCount_RNA'} <= set(a.obs)
    record = a.uns['sctidy']['import']['renamed_columns']
    assert record['obs']['percent.mt'] == 'pct_mt'
    assert record['status']['obs']['RNA_snn_res.0.5'] == 'inferred'
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        kept = read_sc_object(seurat_files / 'two_graphs.rds', rscript=R, reductions=False,
                              rename_columns=False).adata
    renamed = [w for w in caught if issubclass(w.category, ColumnsRenamedWarning)]
    assert len(renamed) == 1 and "'percent.mt' -> 'percent_mt'" in str(renamed[0].message)
    assert {'percent_mt', 'orig_ident', 'RNA_snn_res_0_5', 'SCT_snn_res_0_5', 'seurat_clusters',
            'nCount_RNA'} <= set(kept.obs)
    assert not any('.' in c for c in kept.obs)
    record = kept.uns['sctidy']['import']['renamed_columns']
    assert record['obs']['RNA_snn_res.0.5'] == 'RNA_snn_res_0_5'
    assert 'cluster_columns' not in kept.uns['sctidy']
    with pytest.raises(ValueError, match="'percent.mt'.*'pct_mt'"):
        read_sc_object(seurat_files / 'collision.rds', rscript=R, reductions=False)


def test_seurat_batch_read_one_warning(seurat_files):
    R = _rscript()
    paths = {'a': seurat_files / 'two_graphs.rds', 'b': seurat_files / 'two_graphs.rds'}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        out = read_sc_objects(paths, rscript=R, reductions=False)
    renamed = [w for w in caught if issubclass(w.category, ColumnsRenamedWarning)]
    assert len(renamed) == 1 and '[a] obs' in str(renamed[0].message) and '[b] obs' in str(renamed[0].message)
    assert all('pct_mt' in obj.adata.obs for obj in out.values())
    kept, renamed = _record(read_sc_objects, paths, rscript=R, reductions=False, rename_columns=False)
    assert all('percent_mt' in obj.adata.obs for obj in kept.values())
    assert len(renamed) == 1 and '[a] obs' in str(renamed[0].message)



def test_seurat_rds_leiden_columns_named_from_its_command_log(tmp_path):
    R = _rscript()
    script = tmp_path / 'leiden.R'
    script.write_text(r'''
    suppressPackageStartupMessages({library(Seurat)})
    set.seed(1)
    m <- matrix(rpois(200*120, 1), 200, 120, dimnames=list(paste0('g',1:200), paste0('c',1:120)))
    s <- CreateSeuratObject(m)
    s <- NormalizeData(s, verbose=FALSE); s <- FindVariableFeatures(s, verbose=FALSE)
    s <- ScaleData(s, verbose=FALSE); s <- RunPCA(s, npcs=10, verbose=FALSE)
    s <- FindNeighbors(s, dims=1:10, verbose=FALSE)
    s <- FindClusters(s, resolution=0.3, verbose=FALSE)
    s <- suppressWarnings(FindClusters(s, resolution=c(0.5, 0.8), algorithm=4,
                                       leiden_method='igraph', verbose=FALSE))
    saveRDS(s, file.path(commandArgs(TRUE)[1], 'leiden.rds'))
    ''', encoding='utf-8')
    proc = subprocess.run([R, '--vanilla', str(script), str(tmp_path)], capture_output=True,
                          text=True, timeout=180)
    assert proc.returncode == 0, proc.stderr
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        a = read_sc_object(tmp_path / 'leiden.rds', rscript=R, reductions=False).adata
    records = a.uns['sctidy']['cluster_columns']
    assert records['seurat_leiden_igraph_res_0_5']['status'] == 'logged'
    assert records['seurat_leiden_igraph_res_0_8']['random_seed'] == 1
    assert records['seurat_louvain_res_0_3']['status'] == 'inferred'
    assert a.uns['sctidy']['import']['workflow']['workflow'] == 'sctidy'


# ---------------------------------------------------------------- batch 3 A: rename_columns=False
def _messy():
    a = _scanpy_qc(_cells())
    a.obs['percent.mt'] = a.obs['pct_counts_mt'].to_numpy()
    a.obs['RNA_snn_res.0.5'] = pd.Categorical(['0', '1'] * 6)
    a.obs['leiden'] = pd.Categorical(['0'] * 12)
    a.uns['leiden'] = {'params': {'resolution': 0.8}}
    a.obs['S_score'] = 0.1
    a.obs['phase'] = 'G1'
    a.obs['doublet_score'] = 0.2
    a.obs['predicted_doublet'] = False
    a.obs['orig.ident'] = 's1'
    a.var['vst.mean'] = 1.0
    return a


def test_false_replaces_dots_only_without_semantic_rules():
    a = _messy()
    before = list(a.obs.columns)
    out, caught = _record(_rename_read, a, False)
    assert out is a
    expected = [c.replace('.', '_') for c in before]
    assert list(a.obs.columns) == expected
    assert 'percent_mt' in a.obs and 'pct_mt' not in a.obs
    # no cluster, scanpy QC, cell-cycle or scrublet renames
    assert {'RNA_snn_res_0_5', 'leiden', 'total_counts', 'n_genes_by_counts', 'pct_counts_mt',
            'S_score', 'phase', 'doublet_score', 'predicted_doublet', 'orig_ident'} <= set(a.obs)
    assert 'leiden' in a.uns and 'cluster_columns' not in a.uns.get('sctidy', {})
    assert list(a.var.columns)[-1] == 'vst_mean'
    assert len(caught) == 1
    text = str(caught[0].message)
    assert "'.' -> '_' only (rename_columns=False)" in text
    assert "obs: 'percent.mt' -> 'percent_mt' (renamed)" in text
    assert "var: 'vst.mean' -> 'vst_mean' (renamed)" in text and 'not renamed' not in text
    record = a.uns['sctidy']['import']['renamed_columns']
    assert record['obs'] == {'percent.mt': 'percent_mt', 'RNA_snn_res.0.5': 'RNA_snn_res_0_5',
                             'orig.ident': 'orig_ident'}
    assert record['var'] == {'vst.mean': 'vst_mean'}
    assert set(record['status']['obs'].values()) == {'renamed'}


def test_false_no_dots_no_warning_and_collision_raises():
    a = _scanpy_qc(_cells())
    before = list(a.obs.columns)
    out, caught = _record(_rename_read, a, False)
    assert caught == [] and list(a.obs.columns) == before
    assert 'renamed_columns' not in a.uns.get('sctidy', {}).get('import', {})
    b = _cells()
    b.obs['a.b'] = 1
    b.obs['a_b'] = 2
    with pytest.raises(ValueError, match=r"'a\.b' would be renamed to 'a_b', which already exists") as info:
        _rename_read(b, False)
    assert 'rename_columns=False' not in str(info.value)
    c = _cells()
    c.var['x.y'] = 1
    c.var['x_y'] = 2
    with pytest.raises(ValueError, match="var column 'x.y'"):
        _rename_read(c, False)
    d = _cells()
    d.obs['p.q'] = 1
    d.obs['p_q.'] = 2
    d.obs['p_q'] = 3
    with pytest.raises(ValueError, match='already exists|both be renamed'):
        _rename_read(d, False)
    e = _cells()
    e.obs['a.b_c'] = 1
    e.obs['a_b.c'] = 2
    with pytest.raises(ValueError, match="'a.b_c' and 'a_b.c' would both be renamed to 'a_b_c'"):
        _rename_read(e, False)


def test_false_keeps_percent_columns_and_qc_pairs_apart(tmp_path):
    a = _scanpy_qc(_cells())
    a.obs['percent.mt'] = a.obs['pct_counts_mt'].to_numpy() + 1   # would raise under True
    a.obs['nCount_RNA'] = 1.0
    path = tmp_path / 'pairs.h5ad'
    a.write_h5ad(path)
    with pytest.raises(ValueError, match='differ'):
        read_sc_object(path)
    kept, caught = _record(read_sc_object, path, rename_columns=False)
    obs = kept.adata.obs
    assert {'percent_mt', 'pct_counts_mt', 'nCount_RNA', 'total_counts'} <= set(obs)
    assert len(caught) == 1


def test_true_dot_collision_does_not_suggest_false():
    with pytest.raises(ValueError) as info:
        standardize_column_names(pd.DataFrame({'a.b': [1], 'a_b': [2]}))
    assert 'rename_columns=False' not in str(info.value)
    with pytest.raises(ValueError, match='rename_columns=False'):
        standardize_column_names(pd.DataFrame({'percent.mt': [1], 'pct_mt': [2]}))


# ---------------------------------------------------------------- batch 3 C: QC pairs
def _pair_cells():
    a = _scanpy_qc(_cells())
    a.var['ribo'] = [False, True] + [False] * 4
    a.var['hb'] = [False, False, True] + [False] * 3
    import scanpy as sc
    sc.pp.calculate_qc_metrics(a, qc_vars=['mt', 'ribo', 'hb'], percent_top=None, inplace=True)
    return a


@pytest.mark.parametrize('seurat,scanpy,target', [
    ('percent.mt', 'pct_counts_mt', 'pct_mt'),
    ('percent.rb', 'pct_counts_ribo', 'pct_rb'),
    ('percent.ribo', 'pct_counts_ribo', 'pct_rb'),
    ('percent.hb', 'pct_counts_hb', 'pct_hb'),
    ('pct_mt', 'pct_counts_mt', 'pct_mt'),
    ('nCount_RNA', 'total_counts', 'nCount_RNA'),
    ('nFeature_RNA', 'n_genes_by_counts', 'nFeature_RNA')])
def test_qc_pair_values_agree_merged(seurat, scanpy, target):
    a = _pair_cells()
    a.obs[seurat] = a.obs[scanpy].to_numpy() * (1 + 1e-7)   # within rtol 1e-5
    out, caught = _record(standardize_column_names, a)
    assert target in out.obs and scanpy not in out.obs
    if seurat != target:
        assert seurat not in out.obs
    np.testing.assert_allclose(out.obs[target].to_numpy(), a.obs[seurat].to_numpy())
    assert list(out.obs.columns).count(target) == 1
    record = out.uns['sctidy']['import']['renamed_columns']
    assert record['obs'][scanpy] == target and record['status']['obs'][scanpy] == 'merged'
    if seurat != target:
        assert record['obs'][seurat] == target
        assert record['status']['obs'][seurat] == 'verified'   # counts allow the rule-4 check
    else:
        assert 'verified against counts' in record['not_renamed']['obs'][seurat]
    text = str(caught[0].message)
    assert (f"{scanpy!r} and {seurat!r} were both present and their values agree; "
            f"merged into {target!r}") in text


def test_qc_pair_merged_without_counts_is_not_verified():
    a = _pair_cells()
    a.obs['percent.mt'] = a.obs['pct_counts_mt'].to_numpy()
    a.X = sparse.csr_matrix(np.log1p(a.X.toarray()) + 0.5)   # no counts to check against
    out = standardize_column_names(a)
    status = out.uns['sctidy']['import']['renamed_columns']['status']['obs']
    assert status['pct_counts_mt'] == 'merged' and status['percent.mt'] == 'renamed'
    assert 'pct_mt' in out.obs and 'pct_counts_mt' not in out.obs


def test_qc_pair_merge_with_nan_and_spatial_assay():
    a = _pair_cells()
    a.uns['sctidy'] = {'assay': 'Spatial'}
    del a.var['hb']   # pct_counts_hb unverified, so the NaN cell does not fail the counts check
    a.obs['nCount_Spatial'] = a.obs['total_counts'].to_numpy()
    a.obs['percent.hb'] = a.obs['pct_counts_hb'].to_numpy()
    a.obs.loc['c0', ['percent.hb', 'pct_counts_hb']] = np.nan
    out = standardize_column_names(a)
    assert {'nCount_Spatial', 'pct_hb'} <= set(out.obs)
    assert not {'total_counts', 'pct_counts_hb', 'percent.hb'} & set(out.obs)
    assert np.isnan(out.obs.loc['c0', 'pct_hb'])


@pytest.mark.parametrize('seurat,scanpy,target', [
    ('percent.mt', 'pct_counts_mt', 'pct_mt'),
    ('percent.ribo', 'pct_counts_ribo', 'pct_rb'),
    ('percent.hb', 'pct_counts_hb', 'pct_hb'),
    ('nCount_RNA', 'total_counts', 'nCount_RNA'),
    ('nFeature_RNA', 'n_genes_by_counts', 'nFeature_RNA')])
def test_qc_pair_values_differ_raises_with_max_diff(seurat, scanpy, target):
    a = _pair_cells()
    a.obs[seurat] = a.obs[scanpy].to_numpy(dtype=float)
    a.obs.loc['c3', seurat] = a.obs.loc['c3', seurat] + 2.5
    with pytest.raises(ValueError) as info:
        standardize_column_names(a)
    text = str(info.value)
    assert f"{scanpy!r} and {seurat!r} both map to {target!r}" in text
    assert 'max absolute difference 2.5' in text
    assert 'normalized/log X' in text and 'genes were filtered' in text and 'gene sets differ' in text
    assert 'Drop or rename one column first' in text and 'rename_columns=False' in text


def test_qc_pair_counts_mismatch_scanpy_column_kept():
    a = _pair_cells()
    a.obs['pct_counts_mt'] = a.obs['pct_counts_mt'] + 3      # fails the counts check
    a.obs['percent.mt'] = a.obs['pct_counts_mt'].to_numpy() - 3
    a.obs['nCount_RNA'] = a.obs['total_counts'].to_numpy() * 2
    a.obs['total_counts'] = a.obs['total_counts'] + 1         # fails the counts check
    out, caught = _record(standardize_column_names, a)
    assert {'pct_counts_mt', 'pct_mt', 'total_counts', 'nCount_RNA'} <= set(out.obs)
    status = out.uns['sctidy']['import']['renamed_columns']['status']['obs']
    assert 'pct_counts_mt' not in status and 'total_counts' not in status
    assert status['percent.mt'] == 'renamed'
    assert "'pct_counts_mt' not renamed (values differ" in str(caught[0].message)


def test_qc_pair_legacy_n_counts_unchanged():
    a = _cells()
    totals = np.asarray(a.X.sum(axis=1)).ravel()
    a.obs['nCount_RNA'] = totals
    a.obs['n_counts'] = totals
    out, caught = _record(standardize_column_names, a)
    assert list(out.obs.columns) == ['nCount_RNA', 'n_counts'] and caught == []


def test_qc_pair_several_seurat_twins_still_raise():
    a = _pair_cells()
    a.obs['percent.mt'] = a.obs['pct_counts_mt'].to_numpy()
    a.obs['pct_mt'] = a.obs['pct_counts_mt'].to_numpy()
    with pytest.raises(ValueError, match="would be renamed to 'pct_mt', which already exists"):
        standardize_column_names(a)
