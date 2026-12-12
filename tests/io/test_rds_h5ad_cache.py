"""read_sc_object reads an RDS through R once and loads the same-name h5ad afterwards."""
import os
import shutil
import warnings

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from sctidy.io import r_object_bridge
from sctidy.io.object_io import read_sc_object
from tests.io.test_seurat_import import fixtures as source_fixtures, R  # noqa: F401
from tests.io.test_seurat_h5ad_roundtrip import assert_adata_equal


def _imported():
    x = sparse.csr_matrix(np.array([[1, 0, 2], [0, 3, 1]], dtype=np.float32))
    a = ad.AnnData(x, obs=pd.DataFrame({'percent.mt': [1.5, 2.0]}, index=['c1', 'c2']),
                   var=pd.DataFrame(index=['g1', 'g2', 'g3']))
    a.layers['counts'] = x.copy()
    a.uns['sctidy'] = {'import': {'format': 'rds'}, 'sources': {'X': {'kind': 'counts'}}}
    return a


@pytest.fixture
def fake_r(monkeypatch):
    calls = []

    def read(path, **kwargs):
        calls.append(kwargs)
        warnings.warn('Seurat object has no umap reduction', UserWarning)
        return _imported()
    monkeypatch.setattr(r_object_bridge, '_read_r_object', read)
    return calls


@pytest.fixture
def rds(tmp_path):
    path = tmp_path / 'sample.rds'
    path.write_bytes(b'stand-in; R is mocked')
    return path


def _read(path, **kwargs):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        obj = read_sc_object(path, **kwargs)
    return obj, [str(w.message) for w in caught]


def test_second_read_loads_the_h5ad_and_replays_warnings(fake_r, rds, capsys):
    first, messages = _read(rds)
    printed = capsys.readouterr().out
    assert 'converting it to sample.h5ad' in printed and 'Saved' in printed
    assert len(fake_r) == 1 and rds.with_suffix('.h5ad').is_file()
    assert any('no umap' in m for m in messages)
    record = first.adata.uns['sctidy']['import']['h5ad_cache']
    assert record['path'] == str(rds.with_suffix('.h5ad'))
    second, messages = _read(rds)
    assert len(fake_r) == 1
    assert 'Loading' in capsys.readouterr().out
    assert any('no umap' in m for m in messages)
    # Renaming runs after the cache on both paths.
    assert list(first.adata.obs) == list(second.adata.obs) == ['pct_mt']
    assert (first.adata.X != second.adata.X).nnz == 0
    assert second.adata.uns['sctidy']['import']['h5ad_cache']['key'] == record['key']
    plain, _ = _read(rds, rename_columns=False)
    assert len(fake_r) == 1 and list(plain.adata.obs) == ['percent_mt']


def test_changed_rds_or_options_reread_through_r(fake_r, rds):
    _read(rds)
    _read(rds, data_layer=False)
    assert len(fake_r) == 2
    _read(rds, data_layer=False)
    assert len(fake_r) == 2
    stat = rds.stat()
    os.utime(rds, ns=(stat.st_atime_ns, stat.st_mtime_ns + 10**9))
    _read(rds, data_layer=False)
    assert len(fake_r) == 3


def test_foreign_h5ad_is_neither_read_nor_overwritten(fake_r, rds):
    foreign = rds.with_suffix('.h5ad')
    ad.AnnData(np.ones((1, 1))).write_h5ad(foreign)
    before = foreign.read_bytes()
    for _ in range(2):
        _, messages = _read(rds)
        assert any('not written by the scTidy RDS cache' in m for m in messages)
    assert len(fake_r) == 2 and foreign.read_bytes() == before


def test_derived_object_saved_under_the_cache_name_is_not_the_cache(fake_r, rds):
    obj, _ = _read(rds)
    assert len(fake_r) == 1
    # A processed object keeps the import record in uns; saved over the cache it is foreign.
    obj.adata.X = obj.adata.X * 100
    obj.adata.write_h5ad(rds.with_suffix('.h5ad'))
    before = rds.with_suffix('.h5ad').read_bytes()
    again, messages = _read(rds)
    assert len(fake_r) == 2 and any('not written by the scTidy RDS cache' in m for m in messages)
    assert again.adata.X.max() == 3 and rds.with_suffix('.h5ad').read_bytes() == before


def test_opt_out_and_failed_write(fake_r, rds, monkeypatch):
    obj, _ = _read(rds, cache_h5ad=False)
    assert len(fake_r) == 1 and not rds.with_suffix('.h5ad').exists()
    assert 'h5ad_cache' not in obj.adata.uns['sctidy']['import']
    with pytest.raises(TypeError, match='cache_h5ad'):
        read_sc_object(rds, cache_h5ad='yes')

    def refuse(self, *args, **kwargs):
        raise PermissionError('read-only directory')
    monkeypatch.setattr(ad.AnnData, 'write_h5ad', refuse)
    obj, messages = _read(rds)
    assert any('could not write the h5ad cache' in m for m in messages)
    assert 'h5ad_cache' not in obj.adata.uns['sctidy']['import']
    assert not list(rds.parent.glob('*.h5ad')) and not list(rds.parent.glob('.*.tmp'))


def test_real_seurat_rds_second_read_needs_no_r(source_fixtures, tmp_path):
    rds = tmp_path / 'v3.rds'
    shutil.copy(source_fixtures / 'v3.rds', rds)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', UserWarning)
        first = read_sc_object(rds, rscript=R, data_layer='data').adata
        # A missing Rscript proves the second read never starts R.
        second = read_sc_object(rds, rscript=tmp_path / 'no-Rscript', data_layer='data').adata
    for a in (first, second):
        a.uns['sctidy'].pop('history', None)
    assert_adata_equal(first, second)
