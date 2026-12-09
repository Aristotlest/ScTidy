"""Integration tests build their own trusted R fixtures in temporary storage."""
import _paths
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import anndata as ad
import pandas as pd
import numpy as np
from sctidy.sc_tidy_object import sctidy_object
import pytest
from sctidy.object_io import read_sc_object
from sctidy import r_object_bridge as bridge

R = _paths.RSCRIPT
if not Path(R).is_file(): R = shutil.which('Rscript')


@unittest.skipUnless(R, 'Rscript required')
class BridgeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        code = r'''
        suppressPackageStartupMessages(library(Matrix))
        a<-matrix(c(0,1,5,2,2,0,0,6,3,4,1,0),nrow=4,
          dimnames=list(c('cell3','cell1','cell4','cell2'),c('gA','gB','gC')))
        saveRDS(a,file.path(commandArgs(TRUE)[1],'matrix.rds'))
        b<-a;save(a,b,file=file.path(commandArgs(TRUE)[1],'multiple.RData'))
        notes<-list(note='not supported');save(a,notes,file=file.path(commandArgs(TRUE)[1],'with_notes.RData'))
        save(notes,file=file.path(commandArgs(TRUE)[1],'unsupported.RData'))
        save(list=character(),file=file.path(commandArgs(TRUE)[1],'empty.RData'))
        suppressPackageStartupMessages(library(Seurat))
        s<-CreateSeuratObject(t(a));s$sample<-factor(c('S2',NA,'S1','S2'),levels=c('S2','unused','S1'),ordered=TRUE)
        s$txt<-c(NA,'NA','','0');s$bool<-c(TRUE,FALSE,NA,TRUE)
        s[['umap']]<-CreateDimReducObject(embeddings=matrix(1:8,4,dimnames=list(colnames(s),c('UMAP_1','UMAP_2'))),key='UMAP_',assay='RNA')
        s@meta.data$day<-as.Date(c('2024-01-01',NA,'2024-01-03','2024-01-04'))
        if(inherits(s[['RNA']],'Assay5'))s[['RNA']]@meta.data$symbol<-c('A','B','C') else s[['RNA']]@meta.features$symbol<-c('A','B','C')
        saveRDS(s,file.path(commandArgs(TRUE)[1],'seurat.rds'))
        old_assay_version<-getOption('Seurat.object.assay.version');options(Seurat.object.assay.version='v3')
        s4<-CreateSeuratObject(counts=t(a));options(Seurat.object.assay.version=old_assay_version)
        s4@meta.data$day<-s@meta.data$day;s4[['RNA']]@meta.features$symbol<-c('A','B','C')
        saveRDS(s4,file.path(commandArgs(TRUE)[1],'seurat4.rds'))
        suppressPackageStartupMessages(library(SingleCellExperiment))
        z<-SingleCellExperiment(assays=list(counts=t(a),other=t(a)*2))
        reducedDim(z,'UMAP')<-matrix(1:8,4,dimnames=list(colnames(z),c('a','b')))
        saveRDS(z,file.path(commandArgs(TRUE)[1],'sce.rds'))
        '''
        p = cls.root / 'make.R'; p.write_text(code)
        result = subprocess.run([R, str(p), str(cls.root)], capture_output=True, text=True)
        if result.returncode: raise RuntimeError(result.stderr)

    @classmethod
    def tearDownClass(cls): cls.tmp.cleanup()

    def read(self, filename, **kw):
        return read_sc_object(self.root / filename, rscript=R, **kw).adata

    def test_matrix(self):
        a = self.read('matrix.rds', orientation='cells_by_features', source_kind='counts')
        np.testing.assert_array_equal(a.X.toarray(), [[0,2,3],[1,0,4],[5,0,1],[2,6,0]])
        self.assertEqual(list(a.obs_names), ['cell3','cell1','cell4','cell2'])
        self.assertEqual(a.uns['sctidy']['sources']['X']['kind'], 'counts')

    def test_errors(self):
        with self.assertRaisesRegex(ValueError, 'R matrix requires orientation'): self.read('matrix.rds')
        with self.assertRaisesRegex(ValueError, 'multiple objects.*a \\[.*b \\['): self.read('multiple.RData')
        with self.assertRaisesRegex(ValueError, 'assay does not apply'):
            self.read('matrix.rds', orientation='cells_by_features', assay='RNA')
        bad = self.root / 'thing.rdx'; bad.write_text('x')
        with self.assertRaisesRegex(ValueError, 'cannot infer'): read_sc_object(bad)
    def test_selection(self):
        a = self.read('multiple.RData', object_name='b', orientation='cells_by_features')
        self.assertEqual(a.shape, (4, 3))

    def test_rdata_all_names_selection_and_errors(self):
        with self.assertRaisesRegex(ValueError, 'multiple objects.*notes \\[list\\]'):
            self.read('with_notes.RData', orientation='cells_by_features')
        self.assertEqual(self.read('with_notes.RData', object_name='a', orientation='cells_by_features').shape, (4, 3))
        with self.assertRaisesRegex(ValueError, 'not found.*notes'):
            self.read('with_notes.RData', object_name='missing', orientation='cells_by_features')
        with self.assertRaisesRegex(ValueError, "unsupported R object class 'list' \\(object 'notes'\\)"):
            self.read('unsupported.RData', orientation='cells_by_features')
        with self.assertRaisesRegex(ValueError, 'empty'):
            self.read('empty.RData', orientation='cells_by_features')
        with self.assertRaisesRegex(ValueError, 'only to RData'):
            self.read('matrix.rds', object_name='x', orientation='cells_by_features')

    def test_seurat(self):
        a = self.read('seurat.rds')
        self.assertEqual(a.shape, (4, 3))
        self.assertEqual(list(a.obs['sample'].cat.categories), ['S2','unused','S1'])
        self.assertTrue(a.obs['sample'].cat.ordered)
        self.assertEqual(a.obs['txt'].iloc[1], 'NA')
        self.assertEqual(a.obs['txt'].iloc[2], '')
        self.assertTrue(a.obs['txt'].isna().iloc[0])
        self.assertEqual(a.obsm['X_umap'].shape, (4,2))
        self.assertIn('counts', a.layers)
        self.assertIsInstance(a.obs['txt'].dtype, pd.CategoricalDtype)
        self.assertFalse(a.obs['txt'].cat.ordered)
        self.assertEqual(a.obs['sample'].cat.categories.dtype, object)
        sctidy_object(a).validate(strict=True)
        path=self.root/'roundtrip.h5ad'
        a.write_h5ad(path)
        b=ad.read_h5ad(path)
        self.assertTrue(pd.isna(b.obs['txt'].iloc[0]))
        self.assertEqual(b.obs['txt'].iloc[1:3].tolist(), ['NA',''])
        self.assertEqual(b.obs['sample'].cat.categories.tolist(), ['S2','unused','S1'])
        self.assertTrue(b.obs['sample'].cat.ordered)

    def test_seurat4_and_overrides(self):
        a=self.read('seurat4.rds')
        self.assertEqual(a.var['symbol'].tolist(),['A','B','C'])
        self.assertEqual(a.obs['day'].iloc[0],'2024-01-01')
        self.assertTrue(pd.isna(a.obs['day'].iloc[1]))
        self.assertTrue(any('temporal' in x.lower() for x in a.uns['sctidy']['import']['warnings']))
        with self.assertRaisesRegex(ValueError,'source_kind applies only'): self.read('seurat.rds',source_kind='unknown')
        with self.assertRaisesRegex(ValueError,'orientation applies only'):
            self.read('seurat.rds',orientation='cells_by_features')
        # Seurat objects always take the Seurat path: counts mandatory, DefaultAssay, report fields
        report = self.read('seurat4.rds').uns['sctidy']['import']
        self.assertEqual(report['assay'], 'RNA')
        self.assertIn('available_assays', report)

    def test_sce(self):
        with self.assertRaisesRegex(RuntimeError, 'assay'): self.read('sce.rds')
        for option in ({'counts_layer': 'counts'}, {'x': 'counts'}, {'reductions': False},
                       {'feature_policy': 'union'}, {'data_layer': 'logcounts'}):
            with self.assertRaisesRegex(ValueError, 'apply only to Seurat objects.*SingleCellExperiment'):
                self.read('sce.rds', assay='counts', **option)
        with self.assertRaisesRegex(ValueError, 'apply only to Seurat objects.*matrix'):
            self.read('matrix.rds', orientation='cells_by_features', reductions=True)
        with self.assertRaisesRegex(ValueError, 'orientation applies only'):
            self.read('sce.rds', assay='counts', orientation='cells_by_features')
        a = self.read('sce.rds', assay='counts')
        self.assertIn('other', a.layers)
        self.assertEqual(a.obsm['X_UMAP'].shape, (4,2))
        self.assertEqual(a.uns['sctidy']['sources']['X']['kind'], 'counts')
        self.assertIn('counts',a.layers)
        sctidy_object(a).validate(strict=True)
        with self.assertRaisesRegex(ValueError,'conflicts'): self.read('sce.rds',assay='counts',source_kind='unknown')



def _fake_rscript(directory):
    Path(directory).mkdir(parents=True, exist_ok=True)
    path = Path(directory) / 'Rscript'
    path.write_text('#!/bin/sh\nexit 0\n')
    path.chmod(0o755)
    return str(path)


def test_rscript_discovery_order(tmp_path, monkeypatch):
    explicit = _fake_rscript(tmp_path / 'explicit')
    env = _fake_rscript(tmp_path / 'env')
    home = tmp_path / 'rhome' / 'bin'; _fake_rscript(home)
    python = tmp_path / 'py' / 'bin'; python.mkdir(parents=True)
    on_path = tmp_path / 'path'; _fake_rscript(on_path)
    monkeypatch.setattr(bridge.sys, 'executable', str(python / 'python'))
    monkeypatch.setenv('PATH', str(on_path))
    monkeypatch.setenv('SCTIDY_RSCRIPT', env)
    monkeypatch.setenv('R_HOME', str(tmp_path / 'rhome'))
    assert bridge._find_rscript(explicit) == explicit
    assert bridge._find_rscript() == env
    monkeypatch.delenv('SCTIDY_RSCRIPT')
    assert bridge._find_rscript() == str(home / 'Rscript')
    monkeypatch.delenv('R_HOME')
    sibling = _fake_rscript(python)
    assert bridge._find_rscript() == sibling
    Path(sibling).unlink()
    assert bridge._find_rscript() == str(on_path / 'Rscript')
    monkeypatch.setenv('PATH', str(tmp_path / 'nowhere'))
    with pytest.raises(RuntimeError, match=r'Rscript was not found; searched: .*SCTIDY_RSCRIPT.*R_HOME.*'
                                           r'next to the Python executable.*PATH'):
        bridge._find_rscript()
    with pytest.raises(RuntimeError, match='rscript=.*not an executable'):
        bridge._find_rscript(str(tmp_path / 'missing'))
    monkeypatch.setenv('SCTIDY_RSCRIPT', str(tmp_path / 'missing'))
    with pytest.raises(RuntimeError, match='SCTIDY_RSCRIPT=.*not an executable'):
        bridge._find_rscript()


def test_r_package_precheck_and_class_dispatch(tmp_path, monkeypatch):
    source = tmp_path / 'x.rds'; source.write_bytes(b'')
    calls = []
    monkeypatch.setattr(bridge, '_find_rscript', lambda rscript=None: 'Rscript')
    monkeypatch.setattr(bridge, '_read_r_adata', lambda *a, **k: calls.append(k) or 'converted')
    packages = {'Matrix': True, 'jsonlite': True, 'SeuratObject': False,
                'SingleCellExperiment': False, 'SummarizedExperiment': True}
    def probe(classes, pk=packages):
        monkeypatch.setattr(bridge, '_probe', lambda *a: (pk, {'': classes}))
    probe(['Seurat'])
    with pytest.raises(RuntimeError, match=r"Seurat object needs the R package\(s\) \['SeuratObject'\]"):
        bridge._read_r_object(source)
    probe(['SingleCellExperiment'])
    with pytest.raises(RuntimeError, match='SingleCellExperiment'):
        bridge._read_r_object(source)
    probe(['dgCMatrix', 'Matrix'], {**packages, 'Matrix': False})
    with pytest.raises(RuntimeError, match="'Matrix'"):
        bridge._read_r_object(source, orientation='cells_by_features')
    probe(['data.frame'])
    with pytest.raises(ValueError, match="unsupported R object class 'data.frame'"):
        bridge._read_r_object(source)
    probe(['SeuratDerived', 'Seurat'], {**packages, 'SeuratObject': True})
    assert bridge._read_r_object(source, seurat={'counts': 'counts', 'explicit': []}) == 'converted'
    assert calls[-1]['seurat_options'] == {'counts': 'counts'}


@pytest.mark.skipif(not R, reason='Rscript required')
def test_binary_matrix_transfer_is_bit_exact_for_every_sparse_class(tmp_path):
    """Symmetric/triangular/diagonal/triplet/integer inputs, explicit zeros, extremes, NA/NaN/Inf."""
    code = r'''
    suppressPackageStartupMessages(library(Matrix)); d <- commandArgs(TRUE)[1]; set.seed(7)
    dn <- function(n, m) list(paste0('g', 1:n), paste0('c', 1:m))
    g <- rsparsematrix(9, 6, 0.4); g@x[1:7] <- c(1e-300, -1e300, pi, 5e-324, 0, NaN, -Inf); g@x[8] <- NA
    dimnames(g) <- dn(9, 6)
    s <- forceSymmetric(rsparsematrix(6, 6, 0.4)); dimnames(s) <- dn(6, 6)
    tr <- as(triu(rsparsematrix(5, 5, 0.5)), 'triangularMatrix'); dimnames(tr) <- dn(5, 5)
    dg <- as(Diagonal(4, x=c(0.5, 2, 3.25, 7)), 'CsparseMatrix'); dimnames(dg) <- dn(4, 4)
    tt <- as(rsparsematrix(7, 3, 0.5), 'TsparseMatrix'); dimnames(tt) <- dn(7, 3)
    iv <- matrix(as.integer(c(0, 3, 0, 1, 2, 0)), 3, 2, dimnames=dn(3, 2))
    mats <- list(general=g, symmetric=s, triangular=tr, diagonal=dg, triplet=tt, integer=iv)
    for (n in names(mats)) {
      saveRDS(mats[[n]], file.path(d, paste0(n, '.rds')))
      m <- as.matrix(mats[[n]]); storage.mode(m) <- 'double'
      writeBin(as.vector(m), file.path(d, paste0(n, '.dense')), size=8L, endian='little')  # column-major = cells x features row-major
    }
    '''
    script = tmp_path / 'make.R'; script.write_text(code)
    result = subprocess.run([R, '--vanilla', str(script), str(tmp_path)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    for name, shape in [('general', (6, 9)), ('symmetric', (6, 6)), ('triangular', (5, 5)),
                        ('diagonal', (4, 4)), ('triplet', (3, 7)), ('integer', (2, 3))]:
        a = read_sc_object(tmp_path / f'{name}.rds', orientation='features_by_cells', rscript=R).adata
        expected = np.fromfile(tmp_path / f'{name}.dense', dtype='<f8').reshape(shape)
        # Scatter by assignment: toarray() adds into zeros, which quiets R's signalling-NaN NA.
        coo = a.X.tocoo(); got = np.zeros(a.X.shape); got[coo.row, coo.col] = coo.data
        assert got.shape == shape and got.dtype == np.float64
        # Bit-level equality keeps NaN vs NA payloads and signed infinities distinguishable.
        np.testing.assert_array_equal(got.view(np.uint64), expected.view(np.uint64), err_msg=name)
    explicit = read_sc_object(tmp_path / 'general.rds', orientation='features_by_cells', rscript=R).adata.X
    assert (explicit.data == 0).any()          # the stored explicit zero is transferred as stored


def test_binary_matrix_reader_rejects_corrupt_files(tmp_path):
    def write(name, head, p, i, x, tail=b''):
        path = tmp_path / name
        with open(path, 'wb') as f:
            for arr, dt in ((head, '<i4'), (p, '<i4'), (i, '<i4'), (x, '<f8')):
                np.asarray(arr, dtype=dt).tofile(f)
            f.write(tail)
        return path
    good = write('good.csc', [3, 2, 3], [0, 2, 3], [0, 2, 1], [1.5, -2.0, 7.0])
    m = bridge._read_csc(good)
    np.testing.assert_array_equal(m.toarray(), [[1.5, 0, -2.0], [0, 7.0, 0]])
    bad = {'truncated': ([3, 2, 3], [0, 2, 3], [0, 2, 1], [1.5, -2.0], b''),
           'oversized': ([3, 2, 3], [0, 2, 3], [0, 2, 1], [1.5, -2.0, 7.0], b'\0'),
           'pointer_end': ([3, 2, 3], [0, 2, 2], [0, 2, 1], [1.5, -2.0, 7.0], b''),
           'row_range': ([3, 2, 3], [0, 2, 3], [0, 3, 1], [1.5, -2.0, 7.0], b''),
           'unsorted': ([3, 2, 3], [0, 2, 3], [2, 0, 1], [1.5, -2.0, 7.0], b''),
           'negative': ([3, -2, 3], [0, 2, 3], [0, 2, 1], [1.5, -2.0, 7.0], b'')}
    for name, args in bad.items():
        with pytest.raises(ValueError, match='R matrix transfer file'):
            bridge._read_csc(write(name + '.csc', *args))


if __name__ == '__main__': unittest.main()
