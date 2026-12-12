"""Opt-in R oracle: pure-Python rds reader and prior conversion on the published NicheNet v2 prior.

For all six rds files of Zenodo record 7074291 (CC-BY 4.0; read from
SCTIDY_NICHENET_SOURCE_DIR / ``nichenet_source_dir``, never bundled), R
``readRDS`` dumps types, classes, attributes, dimnames, strings (UTF-8) with
NA positions and the raw bits of every double; :func:`sctidy.io._rds_reader.read_rds`
must reproduce all of them exactly. ``download_nichenet_prior(source_dir=...)``
then converts each species (MD5 checked) and ``load_nichenet_prior`` must
return exactly the values read from the rds files.

Enable with SCTIDY_RUN_R_ORACLES=1; skipped when the source files are absent.
Needs ~3 GB RAM and ~1 GB temporary disk; takes a few minutes.
"""
import subprocess

from tests import _paths
import numpy as np
import pandas as pd
import pytest

from tests import r_oracle_switch
from sctidy.communication import nichenet_prior as store
from sctidy.io._rds_reader import INTSXP, LGLSXP, REALSXP, STRSXP, VECSXP, read_rds, to_pandas

SOURCE_DIR = _paths.directory('SCTIDY_NICHENET_SOURCE_DIR', 'nichenet_source_dir')
FILES = [name for files in store.SOURCE_FILES.values() for name, _ in files.values()]
pytestmark = [
    pytest.mark.skipif(not r_oracle_switch.opt_in(), reason=r_oracle_switch.reason()),
    pytest.mark.skipif(not all((SOURCE_DIR / f).is_file() for f in FILES),
                       reason='NicheNet v2 rds files (SCTIDY_NICHENET_SOURCE_DIR) not available'),
]
TYPEOF = {'double': REALSXP, 'character': STRSXP, 'integer': INTSXP, 'logical': LGLSXP,
          'list': VECSXP}

DUMP = r'''
args <- commandArgs(trailingOnly = TRUE)
obj <- readRDS(args[1]); out <- args[2]
meta <- character()
vec <- function(x, stem) {
  meta <<- c(meta, paste(stem, typeof(x), paste(class(x), collapse = ","), length(x),
                         !is.null(names(x)), sep = "\t"))
  if (is.character(x)) {
    na <- is.na(x)
    writeLines(enc2utf8(ifelse(na, "", x)), file.path(out, paste0(stem, ".txt")), useBytes = TRUE)
    writeBin(as.integer(which(na)), file.path(out, paste0(stem, ".na")), size = 4, endian = "little")
  } else if (is.double(x)) {
    writeBin(as.vector(x), file.path(out, paste0(stem, ".bin")), size = 8, endian = "little")
  } else stop("unexpected type ", typeof(x))
  if (!is.null(names(x))) vec(unname(names(x)), paste0(stem, "__names"))
}
frame <- function(df, stem) {
  meta <<- c(meta, paste(stem, "frame", paste(class(df), collapse = ","), nrow(df),
                         paste(names(df), collapse = ","), sep = "\t"))
  for (col in names(df)) vec(df[[col]], paste0(stem, ".", col))
}
if (is.matrix(obj)) {
  meta <- c(meta, paste("matrix", typeof(obj), paste(dim(obj), collapse = ","), sep = "\t"))
  vec(rownames(obj), "rownames"); vec(colnames(obj), "colnames"); vec(as.vector(obj), "values")
} else if (is.data.frame(obj)) {
  frame(obj, "df")
} else {
  meta <- c(meta, paste("list", paste(names(obj), collapse = ","), sep = "\t"))
  for (key in names(obj)) frame(obj[[key]], key)
}
writeLines(meta, file.path(out, "meta.tsv"))
'''


def _r_dump(name, out):
    out.mkdir()
    script = out.parent / f'{out.name}.R'
    script.write_text(DUMP)
    proc = subprocess.run([_paths.RSCRIPT, '--vanilla', str(script), str(SOURCE_DIR / name),
                           str(out)], capture_output=True, text=True, timeout=1800)
    assert proc.returncode == 0, proc.stderr[-2000:]
    return {line.split('\t')[0]: line.split('\t')[1:]
            for line in (out / 'meta.tsv').read_text().splitlines()}


def _strings(out, stem, n):
    text = (out / f'{stem}.txt').read_bytes().decode('utf-8').split('\n')
    assert text[-1] == '' and len(text) == n + 1, stem
    values = np.array(text[:-1], dtype=object)
    values[np.fromfile(out / f'{stem}.na', dtype='<i4') - 1] = None
    return values


def _check_vector(robj, meta, out, stem):
    typeof, classes, length, has_names = meta[stem]
    assert robj.sexptype == TYPEOF[typeof], stem
    assert len(robj.value) == int(length), stem
    if typeof == 'character':
        expected = _strings(out, stem, int(length))
        assert np.array_equal(robj.value, expected), stem
    else:
        bits = np.fromfile(out / f'{stem}.bin', dtype='<f8').view('<u8')
        assert np.array_equal(robj.value.view(np.uint64), bits), stem    # NA payloads included
    names = robj.attr('names')
    assert (names is not None) == (has_names == 'TRUE'), stem
    if names is not None:
        _check_vector(names, meta, out, f'{stem}__names')


def _check_frame(robj, meta, out, stem):
    kind, classes, nrow, columns = meta[stem]
    assert robj.sexptype == VECSXP and robj.r_class == classes.split(','), stem
    assert list(robj.attr('names').value) == columns.split(','), stem
    for column, value in zip(columns.split(','), robj.value):
        assert len(value.value) == int(nrow)
        _check_vector(value, meta, out, f'{stem}.{column}')


@pytest.fixture(scope='module')
def parsed():
    return {name: read_rds(SOURCE_DIR / name) for name in FILES}


@pytest.mark.parametrize('name', FILES)
def test_rds_reader_equals_readRDS(parsed, name, tmp_path):
    meta = _r_dump(name, tmp_path / 'dump')
    robj = parsed[name]
    out = tmp_path / 'dump'
    if 'matrix' in meta:
        typeof, dims = meta['matrix']
        assert robj.sexptype == TYPEOF[typeof]
        assert [int(x) for x in robj.attr('dim').value] == [int(x) for x in dims.split(',')]
        rows, cols = robj.attr('dimnames').value
        _check_vector(rows, meta, out, 'rownames')
        _check_vector(cols, meta, out, 'colnames')
        values = type(robj)(robj.sexptype, robj.value)
        _check_vector(values, meta, out, 'values')
    elif 'df' in meta:
        _check_frame(robj, meta, out, 'df')
    else:
        keys = meta['list'][0].split(',')
        assert list(robj.attr('names').value) == keys
        for key, element in zip(keys, robj.value):
            _check_frame(element, meta, out, key)


@pytest.mark.parametrize('species', ['human', 'mouse'])
def test_converted_prior_equals_rds(parsed, species, tmp_path):
    manifest = store.download_nichenet_prior(species=species, cache_dir=tmp_path,
                                             source_dir=SOURCE_DIR)
    files = store.SOURCE_FILES[species]
    assert [x['md5'] for x in manifest['source_files']] == [md5 for _, md5 in files.values()]
    prior = store.load_nichenet_prior(species=species, cache_dir=tmp_path)
    matrix = to_pandas(parsed[files['ligand_target_matrix'][0]])
    loaded = prior['ligand_target_matrix']
    assert loaded.index.tolist() == matrix.index.tolist()
    assert loaded.columns.tolist() == matrix.columns.tolist()
    assert np.array_equal(loaded.to_numpy().view(np.uint64), matrix.to_numpy().view(np.uint64))
    lr = to_pandas(parsed[files['lr_network'][0]])
    pd.testing.assert_frame_equal(prior['lr_network'], lr, check_dtype=False)
    weighted = parsed[files['weighted_networks'][0]]
    for key, element in zip(weighted.attr('names').value, weighted.value):
        expected = to_pandas(element)
        got = prior['weighted_networks'][key]
        assert got['from'].tolist() == expected['from'].tolist()
        assert got['to'].tolist() == expected['to'].tolist()
        assert np.array_equal(got['weight'].to_numpy().view(np.uint64),
                              expected['weight'].to_numpy().view(np.uint64))
    assert manifest['shapes']['ligand_target_matrix'] == list(matrix.shape)
