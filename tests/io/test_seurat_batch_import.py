"""Sequential batch import against real synthetic R serialization, no research data."""
import hashlib
import subprocess
import tempfile
import warnings
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from sctidy.io.object_io import read_sc_object, read_sc_objects
from tests.io.test_seurat_import import fixtures as source_fixtures, R


@pytest.fixture(scope='module')
def batch(source_fixtures):
    root = source_fixtures
    script = root / 'batch.R'
    script.write_text(r'''
    suppressPackageStartupMessages(library(Seurat))
    out <- commandArgs(TRUE)[1]
    first <- readRDS(file.path(out,'v5.rds'))
    second <- readRDS(file.path(out,'v3.rds'))
    notes <- '旁注'
    save(first,second,notes,file=file.path(out,'many.RData'))
    saveRDS(list(甲=first,乙=second),file.path(out,'named.rds'))
    saveRDS(list(with_umap=first, pca_only=readRDS(file.path(out,'pca-only.rds')),
                 none=readRDS(file.path(out,'no-reductions.rds'))),
            file.path(out,'reductions.rds'))
    saveRDS(list(bad=readRDS(file.path(out,'bad-umap.rds'))),file.path(out,'bad-reductions.rds'))
    saveRDS(list(first,second),file.path(out,'unnamed.rds'))
    saveRDS(setNames(list(first,second),c('same','same')),file.path(out,'duplicate.rds'))
    saveRDS(setNames(list(first),''),file.path(out,'blank.rds'))
    saveRDS(list(good=first,bad=notes),file.path(out,'mixed.rds'))
    saveRDS(list(good=first,nested=list(second)),file.path(out,'nested.rds'))
    saveRDS(list(),file.path(out,'empty.rds'))
    saveRDS(setNames(list(first),'a::b'),file.path(out,'separator.rds'))
    bad <- readRDS(file.path(out,'missing-counts.rds'))
    saveRDS(list(good=first,bad=bad),file.path(out,'failure.rds'))
    saveRDS(list(good=first,bad=readRDS(file.path(out,'split-features.rds'))),file.path(out,'features.rds'))
    dir.create(file.path(out,'other'))
    saveRDS(second,file.path(out,'other','v5.rds'))
    ''', encoding='utf-8')
    proc = subprocess.run([R, '--vanilla', str(script), str(root)], capture_output=True,
                          text=True, timeout=120)
    assert proc.returncode == 0, proc.stderr
    return root


def read(paths, **kwargs):
    with pytest.warns(UserWarning):
        return read_sc_objects(paths, rscript=R, **kwargs)


def equivalent(left, right):
    a, b = left.adata, right.adata
    assert a.shape == b.shape and (a.X != b.X).nnz == 0
    pd.testing.assert_frame_equal(a.obs, b.obs)
    pd.testing.assert_frame_equal(a.var, b.var)
    assert set(a.layers) == set(b.layers)
    for key in a.layers:
        assert (a.layers[key] != b.layers[key]).nnz == 0
    assert set(a.obsm) == set(b.obsm)
    for key in a.obsm:
        np.testing.assert_array_equal(a.obsm[key], b.obsm[key])
    assert a.uns['sctidy']['sources'] == b.uns['sctidy']['sources']
    assert a.uns['sctidy']['defaults'] == b.uns['sctidy']['defaults']
    left.validate(strict=True)


@pytest.mark.parametrize('source,keys', [('named.rds', ['甲','乙']),
                                          ('many.RData', ['first','second']),
                                          ('v5.rds', ['v5'])])
def test_collections_equivalence(batch, source, keys):
    objects = read(batch/source, reductions=True, data_layer='data', x='data')
    assert list(objects) == keys
    for key, obj in objects.items():
        single = 'v3.rds' if key in ('乙','second') else 'v5.rds'
        with pytest.warns(UserWarning):
            expected = read_sc_object(batch/single, rscript=R, reductions=True,
                                          data_layer='data', x='data')
        equivalent(obj, expected)
        assert obj.meta['中文'].cat.ordered
        assert obj.meta['中文'].cat.categories.tolist() == ['未用','甲;乙','丙\t丁']
        assert pd.isna(obj.meta['中文'].iloc[1])
        report = obj.adata.uns['sctidy']['import']['batch_selection']
        assert report['available'] == keys
        assert report['ignored'] == (['notes'] if source.endswith('RData') else [])
    if len(objects) > 1:
        a, b = objects.values()
        before = b.adata.X.copy()
        a.adata.X.data[0] += 100
        # Imported R character uses unordered categorical storage for H5AD.
        a.meta['text'] = a.meta['text'].cat.add_categories(['changed'])
        a.meta.loc[a.meta.index[0], 'text'] = 'changed'
        assert b.meta['text'].iloc[0] == 'NA'
        a.adata.uns['sctidy']['defaults']['source'] = 'changed'
        assert (b.adata.X != before).nnz == 0
        assert b.adata.uns['sctidy']['defaults']['source'] == 'X'
        assert not np.shares_memory(a.adata.X.data,b.adata.X.data)


def test_files_names_and_selection(batch):
    assert list(read([batch/'v5.rds',batch/'v3.rds'])) == ['v5','v3']
    assert list(read({'override':batch/'v5.rds'})) == ['override']
    objects = read({'left':batch/'named.rds','right':batch/'named.rds'},
                   object_names=['right::乙','left::甲'])
    assert list(objects) == ['right::乙','left::甲']
    for key, obj in objects.items():
        with pytest.warns(UserWarning):
            expected = read_sc_object(batch/('v3.rds' if key.endswith('乙') else 'v5.rds'), rscript=R)
        equivalent(obj, expected)
    with pytest.warns(UserWarning):
        expected = read_sc_object(batch/'many.RData',object_name='second',rscript=R)
    equivalent(read(batch/'many.RData',object_names=['second'])['second'],expected)
    assert list(read([batch/'named.rds',batch/'many.RData'])) == [
        'named::甲','named::乙','many::first','many::second']


@pytest.mark.parametrize('filename,pattern', [
    ('unnamed.rds','names must be unique'), ('duplicate.rds','names must be unique'),
    ('blank.rds','names must be unique'), ('mixed.rds','mixed'), ('nested.rds','Nested'),
    ('empty.rds','nonempty'), ('separator.rds','separator'),
    ('not-seurat.RData','No Seurat'), ('not-seurat.rds','Seurat'),
])
def test_invalid_collections(batch, filename, pattern):
    with pytest.raises(RuntimeError,match=pattern) as err:
        read_sc_objects(batch/filename,rscript=R)
    assert filename in str(err.value)


@pytest.mark.parametrize('names', [['absent'],['甲','甲'],[], '甲'])
def test_invalid_selection(batch,names):
    with pytest.raises(ValueError):
        read_sc_objects(batch/'named.rds',object_names=names,rscript=R)


def test_invalid_paths_and_options(batch):
    for paths in ([],{},[batch/'v5.rds',batch/'other/v5.rds'],{'a::b':batch/'v5.rds'}):
        with pytest.raises(ValueError):
            read_sc_objects(paths,rscript=R)
    with pytest.raises(RuntimeError,match='absent.rds'):
        read_sc_objects(batch/'absent.rds',rscript=R)
    for kwargs in ({'timeout':0},{'x':'data','data_layer':False},{'counts_layer':None},{'reductions':'yes'}):
        with pytest.raises((ValueError,TypeError)):
            read_sc_objects(batch/'named.rds',**kwargs)
    with pytest.raises(ValueError,match="unsupported R object class 'list'.*read_sc_objects"):
        read_sc_object(batch/'named.rds',rscript=R)


@pytest.mark.parametrize('filename,pattern', [('failure.rds','Missing counts'),
                                             ('features.rds','no zero filling')])
def test_one_object_failure_atomic(batch,filename,pattern):
    with pytest.warns(UserWarning), pytest.raises(RuntimeError,match=pattern) as err:
        read_sc_objects(batch/filename,rscript=R)
    assert filename in str(err.value) and "object 'bad'" in str(err.value)
    # Explicit selection may exclude a valid Seurat with unusable counts, not a mixed list.
    assert list(read(batch/filename,object_names=['good'])) == ['good']


def test_cleanup_and_input_hashes(batch):
    inputs = list(batch.glob('*.rds')) + list(batch.glob('*.RData'))
    hashes = {p:hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs}
    original = tempfile.TemporaryDirectory
    paths = []
    def tracked(*args,**kwargs):
        tmp = original(*args,**kwargs)
        paths.append(Path(tmp.name))
        return tmp
    with patch('sctidy.io.r_object_bridge.tempfile.TemporaryDirectory',side_effect=tracked):
        read(batch/'named.rds')
        with pytest.raises(RuntimeError):
            read_sc_objects(batch/'mixed.rds',rscript=R)
        with pytest.warns(UserWarning),pytest.raises(RuntimeError):
            read_sc_objects(batch/'failure.rds',rscript=R)
        with pytest.raises(RuntimeError,match='timed out'):
            read_sc_objects(batch/'named.rds',rscript=R,timeout=0.001)
    assert len(paths) >= 8 and all(not p.exists() for p in paths)
    assert hashes == {p:hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs}


@pytest.mark.parametrize('options', [{}, {'reductions': True}, {'reductions': False}])
def test_batch_reductions_defaults_and_warning_context(batch, options):
    files = {'left':batch/'reductions.rds', 'right':batch/'reductions.rds'}
    path = batch/'reductions.rds'
    before = hashlib.sha256(path.read_bytes()).hexdigest()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        objects = read_sc_objects(files, rscript=R, **options)
    missing = [str(w.message) for w in caught if 'No UMAP reduction' in str(w.message)]
    enabled = options.get('reductions', True)
    assert len(missing) == (4 if enabled else 0)
    for key, obj in objects.items():
        name = key.split('::')[1]
        expected = ({'X_umap','X_pca'} if name == 'with_umap' else
                    {'X_pca'} if name == 'pca_only' else set()) if enabled else set()
        assert set(obj.adata.obsm) == expected
        with pytest.warns(UserWarning):
            single = read_sc_object(batch/('v5.rds' if name == 'with_umap' else
                                        'pca-only.rds' if name == 'pca_only' else 'no-reductions.rds'),
                                        rscript=R, **options)
        equivalent(obj, single)
        report = obj.adata.uns['sctidy']['import']['warnings']
        no_umap = [m for m in report if 'No UMAP reduction' in m]
        assert len(no_umap) == int(enabled and name != 'with_umap')
        if no_umap:
            assert str(path) in no_umap[0] and name in no_umap[0]
            assert sum(name in m and str(path) in m for m in missing) == 2
    assert hashlib.sha256(path.read_bytes()).hexdigest() == before


def test_batch_misaligned_umap_error_context(batch):
    with pytest.raises(RuntimeError, match='Reduction barcodes do not align: umap') as err:
        read_sc_objects(batch/'bad-reductions.rds', rscript=R)
    assert 'bad-reductions.rds' in str(err.value) and "object 'bad'" in str(err.value)


def test_timeout_during_conversion_cleanup(batch):
    # The process is real: only the per-conversion timeout is shortened after cataloging.
    from sctidy.io import r_object_bridge as bridge
    original = bridge._read_r_adata
    def bounded(*args,**kwargs):
        if kwargs.get('batch_object') is not None:
            kwargs['timeout'] = 0.001
        return original(*args,**kwargs)
    dirs = []
    temp = tempfile.TemporaryDirectory
    def tracked(*args,**kwargs):
        value = temp(*args,**kwargs)
        dirs.append(Path(value.name))
        return value
    with patch.object(bridge,'_read_r_adata',side_effect=bounded),patch.object(
            bridge.tempfile,'TemporaryDirectory',side_effect=tracked):
        with pytest.raises(RuntimeError,match="object '甲'.*timed out"):
            read_sc_objects(batch/'named.rds',rscript=R)
    assert len(dirs) == 2 and all(not p.exists() for p in dirs)
