"""Integration tests build their own trusted R fixtures in temporary storage."""
from tests import _paths
import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import anndata as ad
import pandas as pd
import numpy as np
from sctidy.core.tidy_object import sctidy_object
import pytest
from sctidy.io.object_io import read_sc_object
from sctidy.io import r_object_bridge as bridge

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
    class Session:
        def __init__(self, pk, objects):
            self.packages, self.objects = pk, objects
        def __enter__(self):
            return self
        def __exit__(self, *exc):
            pass
    def probe(classes, pk=packages):
        monkeypatch.setattr(bridge, '_probe', lambda *a: Session(pk, {'': classes}))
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


@pytest.mark.skipif(not R, reason='Rscript required')
def test_seurat_reduction_state_and_graphs_are_bit_exact(tmp_path):
    """Loadings (on a feature subset), projected loadings, stdev, key/assay, graphs, commands."""
    code = r'''
    suppressPackageStartupMessages({library(Seurat); library(Matrix)})
    d <- commandArgs(TRUE)[1]; set.seed(3)
    m <- Matrix(rpois(60*80, 2), 60, 80, sparse=TRUE, dimnames=list(paste0('g', 1:60), paste0('c', 1:80)))
    s <- CreateSeuratObject(m); s <- NormalizeData(s, verbose=FALSE)
    s <- FindVariableFeatures(s, nfeatures=30, verbose=FALSE); s <- ScaleData(s, verbose=FALSE)
    s <- RunPCA(s, npcs=10, verbose=FALSE); s <- ProjectDim(s, verbose=FALSE)
    s[['pca']]@cell.embeddings[1, 1] <- -0
    s[['other']] <- CreateDimReducObject(embeddings=Embeddings(s, 'pca')[, 1:3] * 2, key='OTH_', assay='RNA')
    s <- FindNeighbors(s, dims=1:5, verbose=FALSE)
    saveRDS(s, file.path(d, 'dims.rds'))
    w <- function(x, n) writeBin(as.vector(as.matrix(x)), file.path(d, n), size=8L, endian='little')
    w(Embeddings(s, 'pca'), 'pca.emb'); w(Loadings(s, 'pca'), 'pca.load')
    w(Loadings(s, 'pca', projected=TRUE), 'pca.proj'); w(Stdev(s, 'pca'), 'pca.stdev')
    writeLines(rownames(Loadings(s, 'pca')), file.path(d, 'load.features'))
    writeLines(rownames(Loadings(s, 'pca', projected=TRUE)), file.path(d, 'proj.features'))
    for (g in Graphs(s)) w(s[[g]], paste0(g, '.graph'))
    writeLines(VariableFeatures(s), file.path(d, 'vf')); writeLines(names(s@commands), file.path(d, 'commands'))
    '''
    script = tmp_path / 'make.R'; script.write_text(code)
    result = subprocess.run([R, '--vanilla', str(script), str(tmp_path)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    a = read_sc_object(tmp_path / 'dims.rds', rscript=R).adata
    n, g = a.shape
    dump = lambda name, shape: np.fromfile(tmp_path / name, dtype='<f8').reshape(shape, order='F')
    def same_bits(x, y):
        assert x.shape == y.shape
        np.testing.assert_array_equal(np.ascontiguousarray(x).view(np.uint64), np.ascontiguousarray(y).view(np.uint64))
    reds = a.uns['sctidy']['reductions']
    same_bits(a.obsm['X_pca'], dump('pca.emb', (n, 10)))
    assert np.signbit(a.obsm['X_pca'][0, 0])                       # -0 survives
    same_bits(a.obsm['X_other'], 2 * a.obsm['X_pca'][:, :3])
    for part, key, listing in (('loadings', 'PCs', 'load.features'), ('projected', 'PCs_projected', 'proj.features')):
        feats = (tmp_path / listing).read_text().split()
        rows = a.var_names.get_indexer(feats)
        same_bits(a.varm[key][rows], dump('pca.load' if part == 'loadings' else 'pca.proj', (len(feats), 10)))
        assert not a.varm[key][np.setdiff1d(np.arange(g), rows)].any()
        assert reds['pca'][part + '_key'] == key and list(reds['pca'][part + '_features']) == feats
    assert len((tmp_path / 'load.features').read_text().split()) == 30
    same_bits(reds['pca']['stdev'], np.fromfile(tmp_path / 'pca.stdev', dtype='<f8'))
    assert (reds['pca']['seurat_key'], reds['pca']['assay'], reds['other']['seurat_key']) == ('PC_', 'RNA', 'OTH_')
    assert list(reds['pca']['dim_names']) == [f'PC_{i}' for i in range(1, 11)]
    assert 'loadings_key' not in reds['other'] and set(a.varm) == {'PCs', 'PCs_projected'}
    for name in ('RNA_nn', 'RNA_snn'):
        assert a.obsp[name].format == 'csr'
        same_bits(a.obsp[name].toarray(), dump(name + '.graph', (n, n)))
    report = a.uns['sctidy']['import']
    assert report['graphs']['RNA_snn'] == {'key': 'RNA_snn', 'assay': 'RNA', 'source': 'seurat'}
    assert list(report['variable_features']) == (tmp_path / 'vf').read_text().split()
    assert list(report['commands']['name']) == (tmp_path / 'commands').read_text().split()
    pca_cmd = report['commands'].set_index('name').loc['RunPCA.RNA', 'params_json']
    assert json.loads(pca_cmd)['npcs'] == [10]
    sctidy_object(a).validate(strict=True)
    a.write_h5ad(tmp_path / 'rt.h5ad'); b = ad.read_h5ad(tmp_path / 'rt.h5ad')
    same_bits(b.varm['PCs'], a.varm['PCs']); same_bits(b.obsp['RNA_snn'].toarray(), a.obsp['RNA_snn'].toarray())
    # reductions=False keeps graphs but drops embeddings and loadings.
    c = read_sc_object(tmp_path / 'dims.rds', rscript=R, reductions=False).adata
    assert not c.obsm and not c.varm and set(c.obsp) == {'RNA_nn', 'RNA_snn'}


@pytest.mark.skipif(not R, reason='Rscript required')
def test_seurat_full_import_with_sct_and_partial_scale_data(tmp_path):
    """Default import: RNA counts/data/scale.data plus the SCTransform assay, against R bit for bit."""
    code = r'''
    suppressPackageStartupMessages({library(Seurat); library(Matrix)})
    d <- commandArgs(TRUE)[1]; set.seed(5)
    m <- Matrix(rpois(120*90, 1.5), 120, 90, sparse=TRUE, dimnames=list(paste0('g', 1:120), paste0('c', 1:90)))
    m[119:120, ] <- 0; m[119:120, 1:2] <- 1                 # too rare for SCTransform (min_cells = 5)
    s <- CreateSeuratObject(m); s <- NormalizeData(s, verbose=FALSE)
    s <- FindVariableFeatures(s, nfeatures=40, verbose=FALSE); s <- ScaleData(s, verbose=FALSE)
    sd <- LayerData(s, 'scale.data'); LayerData(s[['RNA']], layer='scale.data') <- sd[, -c(2, 50, 90)]
    s <- suppressWarnings(SCTransform(s, verbose=FALSE, variable.features.n=30))
    s@assays$SCT@scale.data <- s@assays$SCT@scale.data[, -7]   # one cell missing from SCT scale.data
    s$inf_score <- c(Inf, -Inf, NaN, NA, seq_len(86) / 7)      # JSON has no infinities
    saveRDS(s, file.path(d, 'sct.rds'))
    t <- s; DefaultAssay(t) <- 'RNA'; LayerData(t[['RNA']], layer='data')[3, 4] <- 9
    saveRDS(t, file.path(d, 'tampered.rds'))
    w <- function(x, n) writeBin(as.vector(as.matrix(x)), file.path(d, n), size=8L, endian='little')
    w(LayerData(s[['RNA']], 'data'), 'rna.data'); w(LayerData(s[['RNA']], 'scale.data'), 'rna.scale')
    w(s@assays$SCT@counts, 'sct.counts'); w(s@assays$SCT@data, 'sct.data'); w(s@assays$SCT@scale.data, 'sct.scale')
    writeLines(colnames(s), file.path(d, 'cells'))
    writeLines(rownames(LayerData(s[['RNA']], 'scale.data')), file.path(d, 'rna.scale.features'))
    writeLines(colnames(LayerData(s[['RNA']], 'scale.data')), file.path(d, 'rna.scale.cells'))
    writeLines(rownames(s@assays$SCT@counts), file.path(d, 'sct.features'))
    writeLines(rownames(s@assays$SCT@scale.data), file.path(d, 'sct.scale.features'))
    writeLines(colnames(s@assays$SCT@scale.data), file.path(d, 'sct.scale.cells'))
    writeLines(VariableFeatures(s[['RNA']]), file.path(d, 'rna.vf')); writeLines(DefaultAssay(s), file.path(d, 'default'))
    writeLines(VariableFeatures(s[['SCT']]), file.path(d, 'sct.vf'))
    z <- s@assays$SCT@SCTModel.list[[1]]; writeLines(names(s@assays$SCT@SCTModel.list), file.path(d, 'sct.models'))
    for (k in c('feature', 'cell')) { at <- methods::slot(z, paste0(k, '.attributes'))
      w(sapply(at, as.double), paste0('sct.', k)); writeLines(rownames(at), file.path(d, paste0('sct.', k, '.rows')))
      writeLines(names(at), file.path(d, paste0('sct.', k, '.cols'))) }
    '''
    script = tmp_path / 'make.R'; script.write_text(code)
    result = subprocess.run([R, '--vanilla', str(script), str(tmp_path)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    words = lambda name: (tmp_path / name).read_text().split()
    dump = lambda name, shape: np.fromfile(tmp_path / name, dtype='<f8').reshape(shape, order='F')
    def same_bits(x, y):
        assert x.shape == y.shape
        np.testing.assert_array_equal(np.ascontiguousarray(x).view(np.uint64), np.ascontiguousarray(y).view(np.uint64))
    assert words('default') == ['SCT']
    with pytest.warns(UserWarning, match='raw counts are read from assay RNA'):
        a = read_sc_object(tmp_path / 'sct.rds', rscript=R).adata
    cells, n, g = words('cells'), *a.shape
    assert list(a.obs_names) == cells and g == 120
    assert list(a.layers) == ['counts', 'data', 'scaled', 'sct_counts', 'sct_data']
    report, sources = a.uns['sctidy']['import'], a.uns['sctidy']['sources']
    assert report['assay'] == 'RNA' and sources['X']['kind'] == 'counts' and report['unconverted_assays'] == []
    # RNA data: LogNormalize command + values -> log1p_normalized.
    same_bits(a.layers['data'].toarray(), dump('rna.data', (g, n)).T)
    assert sources['layer:data']['kind'] == 'log1p_normalized' and sources['layer:data']['target_sum'] == 1e4
    # RNA scale.data: 40 variable features x 87 cells; the 3 missing cells are NaN, never 0.
    feats, scells = words('rna.scale.features'), words('rna.scale.cells')
    cols, rows = a.var_names.get_indexer(feats), a.obs_names.get_indexer(scells)
    scaled = a.layers['scaled'].toarray()
    same_bits(scaled[np.ix_(rows, cols)], dump('rna.scale', (len(feats), len(scells))).T)
    missing = sorted(set(cells) - set(scells))
    assert np.isnan(scaled[np.ix_(a.obs_names.get_indexer(missing), cols)]).all()
    assert a.layers['scaled'].nnz == n * len(feats) and not scaled[:, np.setdiff1d(np.arange(g), cols)].any()
    assert list(report['scale_data']['features']) == feats and sorted(report['scale_data']['missing_cells']) == missing
    assert set(a.var_names[a.var['highly_variable']]) == set(words('rna.vf')) and len(words('rna.vf')) == 40
    # SCT: modelled genes only, zero elsewhere; corrected counts never replace the raw counts.
    sfeats = words('sct.features')
    scols = a.var_names.get_indexer(sfeats)
    assert len(sfeats) == 118 and not a.var.loc[['g119', 'g120'], 'sct_modeled'].any()
    np.testing.assert_array_equal(a.var['sct_modeled'].to_numpy(), np.isin(np.arange(g), scols))
    for key, name in (('sct_counts', 'sct.counts'), ('sct_data', 'sct.data')):
        full = a.layers[key].toarray()
        same_bits(full[:, scols], dump(name, (len(sfeats), n)).T)
        assert not a.layers[key][:, a.var_names.get_indexer(['g119', 'g120'])].nnz
    assert sources['layer:sct_counts']['kind'] == 'unknown' and sources['layer:sct_data']['kind'] == 'unknown'
    xfeats, xcells = words('sct.scale.features'), words('sct.scale.cells')
    block = a.obsm['sct_scale_data']
    same_bits(block[a.obs_names.get_indexer(xcells)], dump('sct.scale', (len(xfeats), len(xcells))).T)
    assert np.isnan(block[a.obs_names.get_loc('c7')]).all() and len(xcells) == n - 1
    assert list(report['sct']['scale_data_features']) == xfeats and list(report['sct']['scale_data_missing_cells']) == ['c7']
    # SCTModel: feature attributes -> var['sct_*'] as run_sctransform names them (NaN for genes
    # without a model, Inf kept); cell attributes and model settings in the import record.
    rename = {'(Intercept)': 'intercept', 'genes_log_gmean_step1': 'step1', 'step1_(Intercept)': 'step1_intercept'}
    frows, fcols = words('sct.feature.rows'), words('sct.feature.cols')
    fvals, rows = dump('sct.feature', (len(frows), len(fcols))), a.var_names.get_indexer(frows)
    for j, c in enumerate(fcols):
        col = a.var['sct_' + rename.get(c, c)].to_numpy()
        if c == 'genes_log_gmean_step1':
            np.testing.assert_array_equal(col[rows], fvals[:, j] == 1)
            assert not col[a.var_names.get_indexer(['g119', 'g120'])].any()
        else:
            same_bits(col[rows].astype(np.float64), fvals[:, j])
            assert np.isnan(col[a.var_names.get_indexer(['g119', 'g120'])]).all()
    vf, rank = words('sct.vf'), a.var['sct_variable_rank'].to_numpy()
    assert [a.var_names[i] for i in np.argsort(np.where(rank > 0, rank, 10**9))[:len(vf)]] == vf
    assert int(a.var['sct_variable'].sum()) == len(vf) == 30
    (model_name,) = words('sct.models')
    model = report['sct']['models'][model_name]
    assert model['model'] == 'y ~ log_umi' and model['umi_assay'] == 'RNA' and np.isfinite(model['median_umi'])
    crows, ccols = words('sct.cell.rows'), words('sct.cell.cols')
    cvals, cells_frame = dump('sct.cell', (len(crows), len(ccols))), model['cell_attributes']
    assert list(cells_frame.index) == crows and list(cells_frame.columns) == ccols
    for j, c in enumerate(ccols):
        col = cells_frame[c].to_numpy()
        if col.dtype == bool:
            np.testing.assert_array_equal(col, cvals[:, j] == 1)
        else:
            same_bits(col, cvals[:, j])
    assert '"vst.flavor":["v2"]' in model['arguments_json']
    inf = a.obs['inf_score'].to_numpy()
    assert inf[0] == np.inf and inf[1] == -np.inf and np.isnan(inf[2:4]).all() and inf[4] == 1 / 7
    sctidy_object(a).validate(strict=True)
    a.write_h5ad(tmp_path / 'rt.h5ad'); b = ad.read_h5ad(tmp_path / 'rt.h5ad')
    pd.testing.assert_frame_equal(b.uns['sctidy']['import']['sct']['models'][model_name]['cell_attributes'], cells_frame)
    same_bits(b.layers['scaled'].toarray(), scaled); same_bits(b.obsm['sct_scale_data'], block)
    same_bits(b.layers['sct_counts'].toarray(), a.layers['sct_counts'].toarray())
    # Tampered data keeps kind unknown; the SCT assay itself cannot be the raw-count assay.
    with pytest.warns(UserWarning, match='registered as kind unknown'):
        t = read_sc_object(tmp_path / 'tampered.rds', rscript=R).adata
    assert t.uns['sctidy']['sources']['layer:data']['kind'] == 'unknown'
    with pytest.raises(RuntimeError, match='SCTransform assay'):
        read_sc_object(tmp_path / 'sct.rds', assay='SCT', rscript=R)
    x = read_sc_object(tmp_path / 'sct.rds', x='scale', rscript=R).adata
    same_bits(x.X.toarray(), scaled)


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
    dense = tmp_path / 'good.bin'
    with open(dense, 'wb') as f:
        np.asarray([2, 3], '<i4').tofile(f); np.asarray([1, 2, 3, 4, 5, 6], '<f8').tofile(f)
    np.testing.assert_array_equal(bridge._read_dense(dense), [[1, 3, 5], [2, 4, 6]])
    for name, tail in (('short', -8), ('long', 1)):
        raw = dense.read_bytes(); bad_path = tmp_path / f'{name}.bin'
        bad_path.write_bytes(raw[:tail] if tail < 0 else raw + b'\0')
        with pytest.raises(ValueError, match='R matrix transfer file'):
            bridge._read_dense(bad_path)


if __name__ == '__main__': unittest.main()
