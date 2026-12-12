"""Native H5AD roundtrips of real R-created synthetic Seurat objects."""
import copy
import hashlib
import subprocess
import warnings
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from sctidy.io.object_io import read_sc_object, read_sc_objects
from tests.io.test_seurat_import import fixtures as source_fixtures, R


def assert_tree_equal(left, right, path='uns'):
    """H5AD represents homogeneous lists as arrays; compare every element."""
    if isinstance(left, dict):
        assert isinstance(right, dict), path
        assert set(left) == set(right), path
        for key in left:
            assert_tree_equal(left[key], right[key], f'{path}/{key}')
    elif isinstance(left, (list, tuple, np.ndarray)):
        assert isinstance(right, (list, tuple, np.ndarray)), path
        assert len(left) == len(right), path
        for i, (a, b) in enumerate(zip(left, right)):
            assert_tree_equal(a, b, f'{path}/{i}')
    else:
        assert left == right, path


def assert_adata_equal(left, right):
    pd.testing.assert_frame_equal(left.obs, right.obs)
    pd.testing.assert_frame_equal(left.var, right.var)
    assert set(left.layers) == set(right.layers)
    for key in ['X', *left.layers]:
        a = left.X if key == 'X' else left.layers[key]
        b = right.X if key == 'X' else right.layers[key]
        assert sparse.issparse(a) and sparse.issparse(b), key
        assert a.shape == b.shape and a.dtype == b.dtype, key
        # Compare full canonical sparse structure, not only sums or samples.
        a, b = a.tocsr(copy=True), b.tocsr(copy=True)
        a.sum_duplicates(); b.sum_duplicates()
        a.eliminate_zeros(); b.eliminate_zeros()
        a.sort_indices(); b.sort_indices()
        np.testing.assert_array_equal(a.indptr, b.indptr)
        np.testing.assert_array_equal(a.indices, b.indices)
        np.testing.assert_array_equal(a.data, b.data)
    for slot in ('obsm', 'varm'):
        assert set(getattr(left, slot)) == set(getattr(right, slot))
        for key in getattr(left, slot):
            np.testing.assert_array_equal(getattr(left, slot)[key], getattr(right, slot)[key])
    assert_tree_equal(left.uns, right.uns)
    for obj in (left, right):
        assert not np.shares_memory(obj.X.data, obj.layers['counts'].data)


@pytest.fixture(scope='module')
def h5fixtures(source_fixtures):
    root = source_fixtures
    script = root / 'h5-fixtures.R'
    script.write_text(r'''
    suppressPackageStartupMessages({library(Seurat); library(Matrix)})
    out <- commandArgs(TRUE)[1]
    items <- list()
    for (name in c('v3', 'v5', 'split-ordered', 'split-features')) {
      s <- readRDS(file.path(out,paste0(name,'.rds')))
      # All-missing R character previously failed native H5AD writing.
      s$all_missing <- rep(NA_character_,ncol(s))
      s$unique_text <- c('一','二','NA','四')
      s$all_bool_missing <- rep(NA,ncol(s))
      s$all_int_missing <- rep(NA_integer_,ncol(s))
      fm <- data.frame(text=c('NA',NA_character_,'中文'),
                       all_missing=rep(NA_character_,nrow(s)),
                       integer=c(NA_integer_,2L,3L),
                       logical=c(NA,TRUE,FALSE),
                       ordered=factor(c('乙',NA,'甲'),levels=c('unused','乙','甲'),ordered=TRUE),
                       row.names=rownames(s))
      s[['RNA']] <- AddMetaData(s[['RNA']],fm)
      m <- readRDS(file.path(out,'v3.rds'))[['RNA']]@counts
      # Deliberately reorder both optional axes; the bridge must align by IDs.
      m <- m[rev(rownames(m)),rev(colnames(m)),drop=FALSE]
      if (inherits(s[['RNA']],'Assay5')) {
        LayerData(s[['RNA']],layer='data') <- m*0.5
        LayerData(s[['RNA']],layer='scale.data') <- as.matrix(m*0.25)
      } else {
        # Assay v4 validates identical physical ordering across slots.
        m <- m[rownames(s),colnames(s),drop=FALSE]
        s[['RNA']]@data <- m*0.5
        s[['RNA']]@scale.data <- as.matrix(m*0.25)
      }
      saveRDS(s,file.path(out,paste0('h5-',name,'.rds')))
      items[[name]] <- s
    }
    saveRDS(items,file.path(out,'h5-many.rds'))
    ''', encoding='utf-8')
    proc = subprocess.run([R, '--vanilla', str(script), str(root)],
                          capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stderr
    return root


def native_roundtrip(a, path):
    before = a.copy()
    registry = copy.deepcopy(a.uns)
    settings = repr(ad.settings)
    a.write_h5ad(path)
    # Native write must not silently mutate the imported metadata dtype.
    pd.testing.assert_frame_equal(before.obs, a.obs)
    pd.testing.assert_frame_equal(before.var, a.var)
    assert_tree_equal(registry, a.uns)
    assert repr(ad.settings) == settings
    direct = ad.read_h5ad(path)
    public = read_sc_object(path).adata
    # The public reader records itself as one new analysis-history step.
    history = public.uns['sctidy']['history']
    last = max(history)
    assert history[last]['function'] == 'read_sc_object'
    public.uns['sctidy']['history'] = {k: v for k, v in history.items() if k != last}
    assert_adata_equal(before, direct)
    assert_adata_equal(before, public)
    return direct


@pytest.mark.parametrize('name', ['v3','v5','split-ordered','split-features'])
@pytest.mark.parametrize('x', ['counts','data','scale'])
def test_single_h5ad(h5fixtures, tmp_path, name, x):
    source = h5fixtures / f'h5-{name}.rds'
    sha = hashlib.sha256(source.read_bytes()).hexdigest()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', UserWarning)
        a = read_sc_object(source, rscript=R, feature_policy='union',
                               data_layer='data', scale_layer='scale.data', x=x).adata
    assert isinstance(a.obs['unique_text'].dtype, pd.CategoricalDtype)
    assert a.obs['all_missing'].isna().all()
    assert a.obs['all_missing'].cat.categories.empty
    assert a.obs['中文'].cat.ordered
    assert a.obs['中文'].cat.categories.tolist() == ['未用','甲;乙','丙\t丁']
    assert a.obs['text'].iloc[0] == 'NA' and pd.isna(a.obs['text'].iloc[1])
    assert str(a.obs['integer'].dtype) == 'Int64'
    assert str(a.obs['logical'].dtype) == 'boolean'
    assert a.var['ordered'].cat.ordered
    b = native_roundtrip(a, tmp_path/'single.h5ad')
    counts = b.layers['counts'].copy()
    b.X.data[0] += 7
    assert (b.layers['counts'] != counts).nnz == 0
    assert hashlib.sha256(source.read_bytes()).hexdigest() == sha


def test_batch_h5ad(h5fixtures, tmp_path):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', UserWarning)
        objects = read_sc_objects(h5fixtures/'h5-many.rds', rscript=R,
                                      feature_policy='union', data_layer='data',
                                      scale_layer='scale.data', x='data')
    assert list(objects) == ['v3','v5','split-ordered','split-features']
    for name, obj in objects.items():
        native_roundtrip(obj.adata, tmp_path/f'{name}.h5ad')


def test_unsupported_metadata_still_rejected_and_subset_scale_imported(source_fixtures):
    scaled = read_sc_object(source_fixtures/'v5.rds', rscript=R, scale_layer='scale.data').adata
    features = scaled.uns['sctidy']['import']['scale_data']['features']
    assert 0 < len(features) < scaled.n_vars
    with pytest.raises(RuntimeError, match='feature axis differs'):
        read_sc_object(source_fixtures/'split-features.rds', rscript=R)
