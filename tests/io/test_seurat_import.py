"""Real R/Seurat synthetic serialization tests; no research data."""
from tests import _paths
import hashlib
import json
import subprocess
import sys
import tempfile
import warnings
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from sctidy.io.object_io import read_sc_object, read_sc_objects
from sctidy.core.tidy_object import sctidy_object

R = _paths.RSCRIPT


@pytest.fixture(scope='module')
def fixtures(tmp_path_factory):
    root = tmp_path_factory.mktemp('seurat-fixture')
    script = root / 'make.R'
    script.write_text(r'''
    suppressPackageStartupMessages({library(Seurat); library(Matrix)})
    out <- commandArgs(TRUE)[1]
    m <- Matrix(matrix(c(0,1,5,2,2,0,0,6,3,4,1,0), nrow=3,
         dimnames=list(c('ID3','ID1','ID2'), c('cell3','cell1','cell4','cell2'))), sparse=TRUE)
    for (version in c('v3', 'v5')) {
      options(Seurat.object.assay.version=version)
      s <- CreateSeuratObject(counts=m)
      s$中文 <- factor(c('甲;乙',NA,'丙\t丁','甲;乙'), levels=c('未用','甲;乙','丙\t丁'), ordered=TRUE)
      s$text <- c('NA', NA, '中文;\t', '')
      s$integer <- c(1L,NA_integer_,3L,4L)
      s$logical <- c(TRUE, NA, FALSE, TRUE)
      s$active_ident <- 'original'
      Idents(s) <- factor(c('B','A','B','A'), levels=c('B','A','unused'))
      fm <- data.frame(label=factor(c('基因甲',NA,'基因乙'),levels=c('unused','基因甲','基因乙')),
                       row.names=rownames(m))
      s[['RNA']] <- AddMetaData(s[['RNA']], fm)
      emb <- matrix(1:8,4,dimnames=list(colnames(s),c('UMAP_1','UMAP_2')))
      s[['umap']] <- CreateDimReducObject(embeddings=emb,key='UMAP_',assay='RNA')
      s[['umap']]@cell.embeddings <- emb[c(3,1,4,2),,drop=FALSE]
      pc <- emb*10
      colnames(pc) <- c('PC_1','PC_2')
      s[['pca']] <- CreateDimReducObject(embeddings=pc,key='PC_',assay='RNA')
      s[['pca']]@cell.embeddings <- pc[c(2,4,1,3),,drop=FALSE]
      if (version=='v5') {
        LayerData(s[['RNA']],layer='data') <- m*0.5
        LayerData(s[['RNA']],layer='scale.data') <- as.matrix(m[1:2,,drop=FALSE])
      } else {
        s[['RNA']]@data <- m*0.5
        s[['RNA']]@scale.data <- as.matrix(m[1:2,,drop=FALSE])
      }
      s[['other']] <- CreateAssayObject(counts=m)
      DefaultAssay(s) <- 'RNA'
      saveRDS(s,file.path(out,paste0(version,'.rds')))
      notes <- 'not a Seurat object'
      save(s,notes,file=file.path(out,paste0(version,'.RData')))
      second <- s
      save(s,second,file=file.path(out,paste0(version,'-multi.rda')))
      if (version=='v5') {
        no_umap <- s
        no_umap[['umap']] <- NULL
        saveRDS(no_umap,file.path(out,'pca-only.rds'))
        no_reductions <- no_umap
        no_reductions[['pca']] <- NULL
        saveRDS(no_reductions,file.path(out,'no-reductions.rds'))
        for (custom in c('UMAP','custom_umap','X_umap')) {
          named <- no_umap
          named[[custom]] <- s[['umap']]
          saveRDS(named,file.path(out,paste0(custom,'.rds')))
        }
        bad <- s
        rownames(bad@reductions$umap@cell.embeddings)[1] <- 'not-a-cell'
        saveRDS(bad,file.path(out,'bad-umap.rds'))
        split <- s
        split[['RNA']] <- split(split[['RNA']],f=c('a','a','b','b'),layers='counts')
        saveRDS(split,file.path(out,'split.rds'))
        # Real Assay5 layers with independently ordered feature/cell maps.
        make_split <- function(parts) {
          z <- s
          z[['RNA']] <- CreateAssay5Object(counts=parts)
          z[['RNA']] <- AddMetaData(z[['RNA']], fm)
          # Assay replacement recalculates QC columns; preserve source metadata explicitly.
          z@meta.data <- s@meta.data
          z
        }
        parts <- list(a=m[c(2,3,1),c(4,2),drop=FALSE], b=m[c(3,1,2),c(3,1),drop=FALSE])
        ordered <- make_split(parts)
        saveRDS(ordered,file.path(out,'split-ordered.rds'))
        exact <- ordered
        LayerData(exact[['RNA']],layer='counts') <- m*2
        saveRDS(exact,file.path(out,'split-exact.rds'))
        overlap <- parts
        overlap$b <- m[,c(1,2,3),drop=FALSE]
        saveRDS(make_split(overlap),file.path(out,'split-overlap.rds'))
        missing <- ordered
        assay_missing <- missing[['RNA']]
        keep <- which(assay_missing@cells[, 'counts.b'])
        assay_missing@layers[['counts.b']] <- assay_missing@layers[['counts.b']][,1,drop=FALSE]
        assay_missing@cells[keep[2], 'counts.b'] <- FALSE
        missing@assays[['RNA']] <- assay_missing
        saveRDS(missing,file.path(out,'split-missing.rds'))
        different <- parts
        different$b <- different$b[1:2,,drop=FALSE]
        saveRDS(make_split(different),file.path(out,'split-features.rds'))
        # Malformed IDs cannot be built via the validated public constructor.
        for (axis in c('features','cells')) {
          bad <- ordered
          bad_assay <- bad[['RNA']]
          rownames(slot(bad_assay,axis))[2] <- rownames(slot(bad_assay,axis))[1]
          bad@assays[['RNA']] <- bad_assay
          saveRDS(bad,file.path(out,paste0('split-duplicate-',axis,'.rds')))
        }
        ambiguous <- ordered
        ambiguous_assay <- ambiguous[['RNA']]
        names(ambiguous_assay@layers) <- c('counts.a','counts.a')
        ambiguous@assays[['RNA']] <- ambiguous_assay
        saveRDS(ambiguous,file.path(out,'split-ambiguous.rds'))
        no <- s
        LayerData(no[['RNA']],layer='counts') <- NULL
        saveRDS(no,file.path(out,'missing-counts.rds'))
      }
    }
    saveRDS(notes,file.path(out,'not-seurat.rds'))
    save(notes,file=file.path(out,'not-seurat.RData'))
    ''', encoding='utf-8')
    p = subprocess.run([R, '--vanilla', str(script), str(root)], capture_output=True, text=True, timeout=120)
    assert p.returncode == 0, p.stderr
    return root


def read(root, name, **kwargs):
    with pytest.warns(UserWarning):
        return read_sc_object(root / name, rscript=R, **kwargs)


@pytest.mark.parametrize('version', ['v3', 'v5'])
@pytest.mark.parametrize('extension', ['rds', 'RData'])
def test_roundtrip(fixtures, version, extension):
    path = fixtures / f'{version}.{extension}'
    before = hashlib.sha256(path.read_bytes()).hexdigest()
    obj = read(fixtures, path.name)
    assert isinstance(obj, sctidy_object)
    a = obj.adata
    assert sparse.issparse(a.X)
    np.testing.assert_array_equal(a.X.toarray(), np.array([0,1,5,2,2,0,0,6,3,4,1,0]).reshape(4,3))
    assert a.obs_names.tolist() == ['cell3','cell1','cell4','cell2']
    assert a.var_names.tolist() == ['ID3','ID1','ID2']
    assert a.obs['中文'].cat.categories.tolist() == ['未用','甲;乙','丙\t丁']
    assert a.obs['中文'].cat.ordered and pd.isna(a.obs['中文'].iloc[1])
    assert a.obs['text'].iloc[0] == 'NA' and pd.isna(a.obs['text'].iloc[1])
    assert a.obs['text'].iloc[2] == '中文;\t' and a.obs['text'].iloc[3] == ''
    assert str(a.obs['integer'].dtype) == 'Int64'
    assert str(a.obs['logical'].dtype) == 'boolean'
    assert pd.isna(a.var['label'].iloc[1])
    assert a.var['label'].cat.categories.tolist() == ['unused','基因甲','基因乙']
    assert a.obs['active_ident'].tolist() == ['original']*4
    ident = a.uns['sctidy']['defaults']['idents']
    assert ident == 'active_ident_' and a.obs[ident].tolist() == ['B','A','B','A']
    np.testing.assert_array_equal(a.obsm['X_umap'], np.arange(1,9).reshape(2,4).T)
    assert list(a.layers) == ['counts', 'data', 'scaled']
    # data (counts*0.5, no NormalizeData command) is imported but not declared log1p.
    np.testing.assert_array_equal(a.layers['data'].toarray(), a.layers['counts'].toarray()*0.5)
    assert a.uns['sctidy']['sources']['layer:data']['kind'] == 'unknown'
    # scale.data covers features ID3, ID1 and every cell: stored for those features only.
    scaled = a.layers['scaled']
    assert scaled.format == 'csr' and scaled.nnz == 2 * a.n_obs
    expected = a.layers['counts'].toarray()
    expected[:, a.var_names.get_loc('ID2')] = 0
    np.testing.assert_array_equal(scaled.toarray(), expected)
    report = a.uns['sctidy']['import']['scale_data']
    assert list(report['features']) == ['ID3', 'ID1'] and len(report['missing_cells']) == 0
    assert a.uns['sctidy']['import']['unconverted_layers'] == []
    assert a.uns['sctidy']['import']['assay'] == 'RNA'
    assert a.uns['sctidy']['import']['unconverted_assays'] == ['other']
    assert not np.shares_memory(a.X.data, a.layers['counts'].data)
    a.X.data[0] += 1
    assert hashlib.sha256(path.read_bytes()).hexdigest() == before
    obj.validate(strict=True)


@pytest.mark.parametrize('version', ['v3', 'v5'])
def test_selection_and_optional_matrices(fixtures, version):
    a = read(fixtures, f'{version}-multi.rda', object_name='second', data_layer='data', x='data').adata
    np.testing.assert_array_equal(a.X.toarray(), a.layers['counts'].toarray()*0.5)
    assert a.uns['sctidy']['sources']['X']['kind'] == 'unknown'
    assert a.uns['sctidy']['sources']['layer:data']['kind'] == 'unknown'
    assert set(a.obsm) == {'X_umap', 'X_pca'}
    scaled = read(fixtures, f'{version}.rds', scale_layer='data', x='scale').adata
    np.testing.assert_array_equal(scaled.X.toarray(), scaled.layers['counts'].toarray()*0.5)
    assert 'scaled' in scaled.layers and scaled.uns['sctidy']['sources']['X']['origin'] == 'data'
    skipped = read(fixtures, f'{version}.rds', data_layer=False, scale_layer=False).adata
    assert list(skipped.layers) == ['counts']
    assert skipped.uns['sctidy']['import']['unconverted_layers'] == ['data', 'scale.data']
    other = read(fixtures, f'{version}.rds', assay='other').adata
    assert other.uns['sctidy']['import']['assay'] == 'other'
    with pytest.raises(ValueError, match='multiple objects.*object_name'):
        read_sc_object(fixtures / f'{version}-multi.rda', rscript=R)
    # A scale.data over a feature subset is imported (no longer rejected): stored columns only.
    scaled = read_sc_object(fixtures / f'{version}.rds', scale_layer='scale.data', rscript=R).adata
    features = scaled.uns['sctidy']['import']['scale_data']['features']
    assert 0 < len(features) < scaled.n_vars
    assert scaled.layers['scaled'].nnz == scaled.n_obs * len(features)


@pytest.mark.parametrize('filename,kwargs,pattern', [
    ('not-seurat.rds', {}, "unsupported R object class 'character'"),
    ('not-seurat.RData', {}, "unsupported R object class 'character' \\(object 'notes'\\)"),
    ('v5.RData', {'object_name':'absent'}, 'not found'),
    ('v5.RData', {'object_name':'notes'}, "unsupported R object class 'character'"),
])
def test_r_class_probe_errors(fixtures, filename, kwargs, pattern):
    # R reports the class first; unsupported classes never reach conversion.
    with pytest.raises(ValueError, match=pattern):
        read_sc_object(fixtures / filename, rscript=R, **kwargs)


@pytest.mark.parametrize('filename,kwargs,pattern', [
    ('missing-counts.rds', {}, 'Missing counts'),
    ('split-overlap.rds', {}, 'cell axes overlap'),
    ('split-missing.rds', {}, 'do not cover all Seurat cells'),
    ('split-features.rds', {}, 'feature axis differs'),
    ('split-duplicate-features.rds', {}, 'axis IDs must be unique'),
    ('split-duplicate-cells.rds', {}, 'axis IDs must be unique'),
    ('split-ambiguous.rds', {}, 'Ambiguous duplicate layer names'),
    ('split.rds', {'counts_layer':'counts.a'}, 'does not cover all Seurat cells'),
    ('v5.rds', {'assay':'absent'}, 'Unknown assay'),
    ('v5.rds', {'data_layer':'absent'}, 'Missing data'),
])
def test_r_errors(fixtures, filename, kwargs, pattern):
    with pytest.raises(RuntimeError, match=pattern):
        read_sc_object(fixtures / filename, rscript=R, **kwargs)


@pytest.mark.parametrize('filename', ['split.rds', 'split-ordered.rds', 'split-exact.rds'])
def test_split_counts(fixtures, filename):
    path = fixtures / filename
    before = hashlib.sha256(path.read_bytes()).hexdigest()
    a = read(fixtures, filename, reductions=True).adata
    base = read(fixtures, 'v5.rds', reductions=True).adata
    expected = base.layers['counts'][:, base.var_names.get_indexer(a.var_names)]
    exact = filename == 'split-exact.rds'
    assert (a.layers['counts'] != expected * (2 if exact else 1)).nnz == 0
    np.testing.assert_array_equal(a.X.toarray(), a.layers['counts'].toarray())
    assert not np.shares_memory(a.X.data, a.layers['counts'].data)
    assert a.obs_names.equals(base.obs_names)
    pd.testing.assert_frame_equal(a.obs, base.obs)
    pd.testing.assert_frame_equal(a.var, base.var.loc[a.var_names])
    np.testing.assert_array_equal(a.obsm['X_umap'], base.obsm['X_umap'])
    report = a.uns['sctidy']['import']
    assert report['counts_joined'] is (not exact)
    assert report['counts_sources'] == (['counts'] if exact else ['counts.a', 'counts.b'])
    assert report['counts_axis_order']['cells'] == 'object'
    assert report['counts_axis_order']['features'] == ('selected_counts' if exact else 'assay')
    assert all(n not in report['unconverted_layers'] for n in report['counts_sources'])
    assert hashlib.sha256(path.read_bytes()).hexdigest() == before
    # Explicit partial selections never trigger automatic joining.
    with pytest.raises(RuntimeError, match='does not cover all Seurat cells'):
        read_sc_object(path, counts_layer='counts.a', rscript=R)


@pytest.mark.parametrize('options', [{}, {'reductions': True}])
@pytest.mark.parametrize('filename,keys', [
    ('v5.rds', {'X_umap', 'X_pca'}),
    ('pca-only.rds', {'X_pca'}), ('no-reductions.rds', set()),
    ('UMAP.rds', {'X_UMAP', 'X_pca'}),
    ('custom_umap.rds', {'X_custom_umap', 'X_pca'}),
    ('X_umap.rds', {'X_X_umap', 'X_pca'}),
])
def test_default_embeddings_and_missing_umap(fixtures, filename, keys, options):
    path = fixtures / filename
    before = hashlib.sha256(path.read_bytes()).hexdigest()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        a = read_sc_object(path, rscript=R, **options).adata
    assert set(a.obsm) == keys
    if 'X_pca' in keys:
        np.testing.assert_array_equal(a.obsm['X_pca'], np.arange(1,9).reshape(2,4).T*10)
    missing = [str(w.message) for w in caught if 'No UMAP reduction' in str(w.message)]
    report = a.uns['sctidy']['import']['warnings']
    assert len(missing) == (0 if filename == 'v5.rds' else 1)
    assert len([m for m in report if 'No UMAP reduction' in m]) == len(missing)
    if missing:
        assert filename in missing[0] and 'not computed' in missing[0]
    baseline = read(fixtures, 'v5.rds', reductions=False).adata
    pd.testing.assert_frame_equal(a.obs, baseline.obs)
    pd.testing.assert_frame_equal(a.var, baseline.var)
    assert (a.X != baseline.X).nnz == 0
    assert (a.layers['counts'] != baseline.layers['counts']).nnz == 0
    assert hashlib.sha256(path.read_bytes()).hexdigest() == before


@pytest.mark.parametrize('filename', ['v5.rds','pca-only.rds','no-reductions.rds','bad-umap.rds'])
def test_explicit_skip_reductions(fixtures, filename):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        a = read_sc_object(fixtures/filename, rscript=R, reductions=False).adata
    assert not a.obsm
    assert not any('No UMAP reduction' in str(w.message) for w in caught)
    assert not any('No UMAP reduction' in m for m in a.uns['sctidy']['import']['warnings'])


@pytest.mark.parametrize('options', [{}, {'reductions': True}])
def test_misaligned_umap_is_error(fixtures, options):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        with pytest.raises(RuntimeError, match='Reduction barcodes do not align: umap'):
            read_sc_object(fixtures/'bad-umap.rds', rscript=R, **options)
    assert not any('No UMAP reduction' in str(w.message) for w in caught)


@pytest.mark.parametrize('batch', [False, True])
def test_explicit_feature_union(fixtures, batch):
    path = fixtures / 'split-features.rds'
    before = hashlib.sha256(path.read_bytes()).hexdigest()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        result = (read_sc_objects if batch else read_sc_object)(
            path, feature_policy='union', reductions=False, rscript=R)
    a = (result[path.stem] if batch else result).adata
    base = read(fixtures, 'v5.rds', reductions=False).adata
    expected = base.X[:, base.var_names.get_indexer(a.var_names)].toarray()
    # Source b has features ID2, ID3 and cells cell4, cell3; ID1 is absent.
    expected[np.ix_(a.obs_names.get_indexer(['cell4', 'cell3']),
                    a.var_names.get_indexer(['ID1']))] = 0
    np.testing.assert_array_equal(a.X.toarray(), expected)
    np.testing.assert_array_equal(a.layers['counts'].toarray(), expected)
    assert not np.shares_memory(a.X.data, a.layers['counts'].data)
    pd.testing.assert_frame_equal(a.obs, base.obs)
    pd.testing.assert_frame_equal(a.var, base.var.loc[a.var_names])
    report = a.uns['sctidy']['import']
    assert report['feature_policy'] == 'union'
    assert report['counts_feature_coverage']['counts.b']['missing_feature_ids'] == ['ID1']
    notes = [str(w.message) for w in caught if 'feature_policy=union' in str(w.message)]
    assert len(notes) == 1 and str(path) in notes[0]
    assert not any('No UMAP' in str(w.message) for w in caught)
    assert not a.obsm
    assert hashlib.sha256(path.read_bytes()).hexdigest() == before
    with pytest.raises(RuntimeError, match='feature axis differs'):
        (read_sc_objects if batch else read_sc_object)(path, rscript=R)


@pytest.mark.parametrize('filename,kwargs,pattern', [
    ('split-overlap.rds', {}, 'overlap'),
    ('split-missing.rds', {}, 'do not cover'),
    ('split-duplicate-features.rds', {}, 'axis IDs must be unique'),
    ('split-duplicate-cells.rds', {}, 'axis IDs must be unique'),
    ('split.rds', {'counts_layer': 'counts.a'}, 'does not cover'),
])
def test_union_does_not_relax_other_axes(fixtures, filename, kwargs, pattern):
    with pytest.raises(RuntimeError, match=pattern):
        read_sc_object(fixtures / filename, feature_policy='union', rscript=R, **kwargs)


def test_union_exact_counts_priority(fixtures):
    a = read(fixtures, 'split-exact.rds', feature_policy='union').adata
    base = read(fixtures, 'v5.rds').adata
    assert not a.uns['sctidy']['import']['counts_joined']
    assert (a.X != base.X[:, base.var_names.get_indexer(a.var_names)] * 2).nnz == 0
    with pytest.raises(ValueError, match='feature_policy'):
        read_sc_object(fixtures / 'v5.rds', feature_policy='invalid')


@pytest.mark.no_r_guard
def test_python_errors(fixtures):
    with pytest.raises(FileNotFoundError): read_sc_object(fixtures / 'absent.rds', rscript=R)
    with pytest.raises(ValueError, match='only to RData'):
        read_sc_object(fixtures / 'v5.rds', object_name='s', rscript=R)
    with pytest.raises(ValueError): read_sc_object(fixtures / 'v5.rds', x='data', data_layer=False)
    with pytest.raises(TypeError): read_sc_object(fixtures / 'v5.rds', scale_layer=True)
    with pytest.raises(ValueError): read_sc_object(fixtures / 'v5.rds', timeout=0)
    with pytest.raises(RuntimeError, match='rscript=.*not an executable file'):
        read_sc_object(fixtures / 'v5.rds', rscript='/nonexistent/Rscript', cache_h5ad=False)


def test_cleanup_success_failure_timeout(fixtures):
    from sctidy.io import r_object_bridge as bridge
    original = tempfile.TemporaryDirectory
    paths, sessions = [], []
    def tracked(*args, **kwargs):
        tmp = original(*args, **kwargs)
        paths.append(Path(tmp.name))
        return tmp
    def short(path, fmt, exe, timeout):
        # Real session: the probe (file load) finishes, then the conversion gets the short timeout.
        session = bridge._RSession(path, fmt, exe, 120)
        session.timeout = timeout
        sessions.append(session)
        return session
    with patch('sctidy.io.r_object_bridge.tempfile.TemporaryDirectory', side_effect=tracked):
        # cache_h5ad=False: these reads must start R even when an earlier test cached the RDS.
        read(fixtures, 'v5.rds', cache_h5ad=False)
        with pytest.raises(RuntimeError):
            read_sc_object(fixtures / 'missing-counts.rds', rscript=R, cache_h5ad=False)
        with patch('sctidy.io.r_object_bridge._probe', side_effect=short), \
             pytest.raises(RuntimeError, match='R object import timed out'):
            read_sc_object(fixtures / 'v5.rds', rscript=R, timeout=0.001, cache_h5ad=False)
    assert len(paths) == 3 and all(not p.exists() for p in paths)
    assert sessions and sessions[0].proc.poll() is not None      # the R process was stopped


PROBE_OK = ''.join(f'package\t{pkg}\tTRUE\n' for pkg in (
    'Matrix', 'jsonlite', 'SeuratObject', 'SingleCellExperiment', 'SummarizedExperiment')) + 'object\t\tSeurat\n'


def fake_rscript(directory, probe, reply):
    """Executable speaking the probe_r_object.R session protocol; requests are logged."""
    log, exe = directory / 'requests.log', directory / 'Rscript'
    exe.write_text(f'''#!{sys.executable}
import sys
assert sys.argv[1] == '--vanilla' and sys.argv[2].endswith('probe_r_object.R') and sys.argv[-1] == 'session'
sys.stdout.write({probe!r} + 'ready\\n'); sys.stdout.flush()
for line in sys.stdin:
    with open({str(log)!r}, 'a') as f: f.write(line)
    if line.strip() == 'quit': break
    sys.stdout.write({reply!r}); sys.stdout.flush()
''')
    exe.chmod(0o755)
    return str(exe), log


def test_missing_dependency(fixtures, tmp_path):
    exe, log = fake_rscript(tmp_path, PROBE_OK, 'error\t"Missing R dependency: SeuratObject"\n')
    with pytest.raises(RuntimeError, match='R object import failed: Missing R dependency: SeuratObject'):
        read_sc_object(fixtures / 'v5.rds', rscript=exe, cache_h5ad=False)
    request = json.loads(log.read_text().splitlines()[0])
    assert request[0] == str((fixtures / 'v5.rds').resolve()) and json.loads(request[-1])['counts'] == 'counts'


@pytest.mark.no_r_guard
def test_missing_seuratobject_is_reported_before_conversion(fixtures, tmp_path):
    exe, log = fake_rscript(tmp_path, PROBE_OK.replace('SeuratObject\tTRUE', 'SeuratObject\tFALSE'), 'done\n')
    with pytest.raises(RuntimeError, match=r"needs the R package\(s\) \['SeuratObject'\]"):
        read_sc_object(fixtures / 'v5.rds', rscript=exe, cache_h5ad=False)
    assert log.read_text().splitlines() == ['quit']        # no conversion was requested
