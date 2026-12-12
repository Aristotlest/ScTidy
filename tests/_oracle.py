"""Shared R-oracle harness for the scTidy test suite (test-only; not packaged).

``run_r`` runs R code on the reference Rscript (``_paths.RSCRIPT``) with one
environment policy, moves inputs to R and outputs back to Python exactly, and
records the R package versions and ``sessionInfo()``. ``compare`` asserts like
``np.testing.assert_allclose`` and, when ``SCTIDY_ORACLE_REPORT`` is set,
records the observed deviation of every comparison (summarised by
``scripts/oracle_report.py``).

Transport (exact by construction)
---------------------------------
Inputs (``inputs={'name': value}``; R reads them with ``sctidy_in("name")``):

* ``pandas.DataFrame`` -> ``data.frame`` (TSV, doubles as ``%.17g``; dtypes
  float -> double, int -> integer, bool -> logical, str -> character,
  categorical -> factor with the same levels, nullable ``Int64``/``boolean`` ->
  integer/logical with ``NA``). A default ``RangeIndex`` gives automatic row
  names, any other index becomes ``row.names`` (as strings).
* ``pandas.Series`` -> atomic vector (names from a non-default index).
* ``numpy.ndarray`` -> vector (1-D) or matrix/array (column-major), same types.
* ``scipy.sparse`` matrix -> ``dgCMatrix`` (MatrixMarket, ``%.17g``; needs Matrix).
* ``None``/bool/int/float/str scalars, dicts (named lists) and lists/tuples
  (unnamed lists) -> JSON with typed values (``None`` -> ``NULL``, a scalar ->
  length-1 vector).

``nan``/``None``/``pd.NA`` become ``NA``. Strings must not contain tabs or line
breaks and must not be the literal ``"NA"`` (rejected, so that ``NA`` stays
unambiguous). R 4.6.2 parses ``%.17g`` exactly (checked by
``tests/test_oracle_harness.py``).

Outputs (``sctidy_out("name", obj)`` in R; ``OracleResult.outputs['name']``):
doubles travel as hex floats (``sprintf("%a")``) and are read bitwise with
``float.fromhex``; ``NA``/``NaN`` -> ``nan``. Decoding:

* double -> float64 array; integer -> int64 array (``Int64`` array if ``NA``);
  logical -> bool array (``boolean`` array if ``NA``); character -> object
  array (``None`` for ``NA``); factor -> ``pandas.Categorical``;
* a named vector -> ``pandas.Series``; a vector with ``dim`` -> ndarray
  (column-major), a matrix with dimnames -> ``pandas.DataFrame``;
* ``data.frame`` -> ``pandas.DataFrame`` (typed columns; non-automatic row
  names as index); named list -> dict; unnamed list -> list; ``NULL`` -> None.

``unbox`` turns decoded outputs into plain Python values the way
``jsonlite::toJSON(auto_unbox = TRUE, na = "null")`` did in older oracles.

Environment policy: ``_paths.r_env()`` (``R_LIBS_USER`` of the reference
library), ``R_LIBS`` removed, ``LC_ALL=C``, ``OPENBLAS/OMP/MKL_NUM_THREADS=1``,
``Rscript --vanilla``; R runs in ``workdir``. A non-zero exit fails the test
with the last 4000 characters of stderr. ``packages={'edgeR': '5.0.0'}`` makes
R stop (test fails, not skips) unless ``as.character(packageVersion())``
matches. ``OracleResult.versions`` always holds R, the requested packages and
the attached non-base packages; ``session_info`` the full ``sessionInfo()``.

Cache (opt-in, ``SCTIDY_ORACLE_CACHE=<dir>``): results are stored and reused
under sha256(harness preamble + R code + sourced/``depends`` file contents +
serialized inputs + other files already in ``workdir`` + args + Rscript
realpath + requested package versions). On a hit the requested package
versions are re-checked by a short R call (no check without ``packages``) and
the cached versions/sessionInfo are returned with ``cached=True``. Only
``sctidy_out`` outputs are cached, not other files R writes. Default off.
"""
from __future__ import annotations

import dataclasses
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time

import numpy as np
import pandas as pd
import scipy.sparse as sp

from tests import _paths

REPORT_ENV = 'SCTIDY_ORACLE_REPORT'
CACHE_ENV = 'SCTIDY_ORACLE_CACHE'
IN_DIR = '_oracle_in'
OUT_DIR = '_oracle_out'
SCRIPT = '_oracle.R'
_META_VERSIONS = '.sctidy_versions.json'
_META_SESSION = '.sctidy_session.txt'
_NAME = re.compile(r'[A-Za-z][A-Za-z0-9_.]*\Z')
_SOURCE_CALL = re.compile(r'''\bsource\(\s*["']([^"']+)["']''')
_THREADS = ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS')

_PREAMBLE = r'''
.sctidy_in_dir <- file.path(.sctidy_dir, "_oracle_in")
.sctidy_out_dir <- file.path(.sctidy_dir, "_oracle_out")
.sctidy_check_versions <- function(required) {
  for (p in names(required)) {
    v <- tryCatch(as.character(utils::packageVersion(p)), error = function(e) "not installed")
    if (!identical(v, required[[p]]))
      stop(sprintf("sctidy-oracle version mismatch: %s is %s, required %s", p, v, required[[p]]), call. = FALSE)
  }
}
.sctidy_conv <- function(x, type, levels = NULL) {
  x <- as.character(x)
  na <- x == "NA"
  x[na] <- NA_character_
  v <- switch(type,
    double = as.numeric(x),
    integer = as.integer(x),
    logical = { l <- rep(NA, length(x)); l[x %in% "TRUE"] <- TRUE; l[x %in% "FALSE"] <- FALSE; l },
    character = x,
    factor = factor(x, levels = as.character(unlist(levels))),
    stop("sctidy_in: unknown type ", type))
  if (any(is.na(v) & !na)) stop("sctidy_in: unparsable ", type, " value")
  v
}
.sctidy_node <- function(node) {
  type <- node$type
  if (identical(type, "NULL")) return(NULL)
  if (identical(type, "list")) {
    out <- lapply(node$values, .sctidy_node)
    if (!is.null(node$names)) names(out) <- as.character(unlist(node$names))
    return(out)
  }
  .sctidy_conv(unlist(node$values), type, node$levels)
}
sctidy_in <- function(name) {
  meta <- jsonlite::fromJSON(file.path(.sctidy_in_dir, paste0(name, ".json")), simplifyVector = FALSE)
  if (identical(meta$kind, "json")) return(.sctidy_node(meta$value))
  if (identical(meta$kind, "sparse")) {
    m <- Matrix::readMM(file.path(.sctidy_in_dir, paste0(name, ".mtx")))
    return(methods::as(m, "CsparseMatrix"))
  }
  types <- as.character(unlist(meta$types))
  cols <- scan(file.path(.sctidy_in_dir, paste0(name, ".tsv")), what = rep(list(""), length(types)),
               sep = "\t", quote = "", na.strings = character(0), skip = 1L, quiet = TRUE,
               blank.lines.skip = FALSE, comment.char = "", allowEscapes = FALSE,
               strip.white = FALSE, encoding = "UTF-8", multi.line = FALSE)
  cols <- Map(.sctidy_conv, cols, types, meta$levels)
  if (identical(meta$kind, "data.frame")) {
    n <- as.integer(meta$nrow)
    rn <- if (is.null(meta$row_names)) .set_row_names(n) else as.character(unlist(meta$row_names))
    return(structure(unname(cols), names = as.character(unlist(meta$columns)),
                     class = "data.frame", row.names = rn))
  }
  v <- cols[[1L]]
  if (identical(meta$kind, "vector")) {
    if (!is.null(meta$names)) names(v) <- as.character(unlist(meta$names))
    return(v)
  }
  dims <- as.integer(unlist(meta$dim))
  if (length(dims) > 1L) dim(v) <- dims
  v
}
.sctidy_enc <- function(x) {
  u <- jsonlite::unbox
  if (is.null(x)) return(list(type = u("NULL")))
  if (is.data.frame(x)) {
    auto <- .row_names_info(x) < 0L
    return(list(type = u("data.frame"), names = names(x),
                row_names = if (auto) NULL else as.character(row.names(x)),
                nrow = u(nrow(x)), columns = lapply(unname(as.list(x)), .sctidy_enc)))
  }
  if (is.list(x)) return(list(type = u("list"), names = names(x), values = lapply(unname(x), .sctidy_enc)))
  if (isS4(x) || !is.atomic(x)) stop("sctidy_out: unsupported object of class ", class(x)[1L])
  if (is.factor(x)) {
    node <- list(type = u("factor"), values = as.character(x), levels = levels(x))
  } else {
    type <- typeof(x)
    values <- switch(type,
      double = sprintf("%a", as.vector(x)),
      integer = , logical = , character = as.vector(x),
      stop("sctidy_out: unsupported type ", type))
    node <- list(type = u(type), values = values)
  }
  node$names <- names(x)
  if (!is.null(dim(x))) {
    node$dim <- dim(x)
    if (!is.null(dimnames(x)))
      node$dimnames <- unname(lapply(dimnames(x), function(d) if (is.null(d)) NULL else as.character(d)))
  }
  node
}
sctidy_out <- function(name, obj) {
  if (!grepl("^[A-Za-z][A-Za-z0-9_.]*$", name)) stop("sctidy_out: invalid name ", name)
  json <- jsonlite::toJSON(.sctidy_enc(obj), auto_unbox = FALSE, null = "null", na = "null", digits = NA)
  writeLines(enc2utf8(as.character(json)), file.path(.sctidy_out_dir, paste0(name, ".json")), useBytes = TRUE)
  invisible(obj)
}
.sctidy_epilogue <- function(required) {
  base <- c("stats", "graphics", "grDevices", "utils", "datasets", "methods", "base")
  attached <- setdiff(sub("^package:", "", grep("^package:", search(), value = TRUE)), base)
  pkgs <- unique(c(names(required), attached))
  v <- c(list(R = paste(R.version$major, R.version$minor, sep = ".")),
         lapply(stats::setNames(pkgs, pkgs), function(p) as.character(utils::packageVersion(p))))
  writeLines(as.character(jsonlite::toJSON(v, auto_unbox = TRUE)), file.path(.sctidy_out_dir, ".sctidy_versions.json"))
  writeLines(utils::capture.output(utils::sessionInfo()), file.path(.sctidy_out_dir, ".sctidy_session.txt"))
}
'''


class OracleError(AssertionError):
    """Rscript failed (non-zero exit, version mismatch or missing output)."""


@dataclasses.dataclass
class OracleResult:
    outputs: dict
    versions: dict
    session_info: str
    seconds: float
    cached: bool = False
    workdir: Path | None = None


_LAST = {'test': None, 'versions': None}


# --------------------------------------------------------------------------
# R string literals
# --------------------------------------------------------------------------
def _r_str(text):
    return json.dumps(str(text))       # JSON escapes are valid R string escapes for these


def _r_named_chr(mapping):
    if not mapping:
        return 'character(0)'
    return 'c(' + ', '.join(f'{_r_str(k)} = {_r_str(v)}' for k, v in mapping.items()) + ')'


# --------------------------------------------------------------------------
# Python -> R
# --------------------------------------------------------------------------
def _check_string(value):
    if not isinstance(value, str):
        raise TypeError(f'oracle input: expected str, got {type(value).__name__}')
    if value == 'NA' or any(c in value for c in '\t\n\r'):
        raise ValueError(f'oracle input: string {value!r} cannot be transported exactly '
                         '(literal "NA", tab or line break)')
    return value


def _is_missing(value):
    if value is None or value is pd.NA:
        return True
    return isinstance(value, float) and math.isnan(value)


def _fmt_double(value):
    value = float(value)
    if math.isnan(value):
        return 'NA'
    if math.isinf(value):
        return 'Inf' if value > 0 else '-Inf'
    return '%.17g' % value


def _encode_values(values):
    """(R type, list of strings, levels) for a 1-D column."""
    dtype = getattr(values, 'dtype', None)
    if isinstance(dtype, pd.CategoricalDtype):
        levels = [_check_string(c) for c in dtype.categories]
        codes = np.asarray(values.codes if hasattr(values, 'codes') else pd.Categorical(values).codes)
        return 'factor', ['NA' if c < 0 else levels[c] for c in codes], levels
    if isinstance(dtype, pd.BooleanDtype):
        return 'logical', ['NA' if _is_missing(v) else ('TRUE' if v else 'FALSE') for v in values], None
    if isinstance(dtype, pd.api.extensions.ExtensionDtype) and pd.api.types.is_integer_dtype(dtype):
        return 'integer', ['NA' if _is_missing(v) else _fmt_int(v) for v in values], None
    arr = np.asarray(values)
    kind = arr.dtype.kind
    if kind == 'b':
        return 'logical', ['TRUE' if v else 'FALSE' for v in arr], None
    if kind in 'iu':
        return 'integer', [_fmt_int(v) for v in arr], None
    if kind == 'f':
        return 'double', [_fmt_double(v) for v in arr], None
    if kind in 'UO':
        return 'character', ['NA' if _is_missing(v) else _check_string(v) for v in arr], None
    raise TypeError(f'oracle input: unsupported dtype {arr.dtype}')


def _fmt_int(value):
    value = int(value)
    if abs(value) > 2147483647:
        raise ValueError(f'oracle input: integer {value} outside the R integer range; pass floats')
    return str(value)


def _default_index(index):
    return isinstance(index, pd.RangeIndex) and index.start == 0 and index.step == 1


def _write_tsv(path, header, columns):
    n = len(columns[0]) if columns else 0
    with open(path, 'w', encoding='utf-8', newline='\n') as handle:
        handle.write('\t'.join(header) + '\n')
        for i in range(n):
            handle.write('\t'.join(col[i] for col in columns) + '\n')


def _json_node(value):
    if value is None:
        return {'type': 'NULL'}
    if isinstance(value, dict):
        return {'type': 'list', 'names': [_check_string(str(k)) for k in value],
                'values': [_json_node(v) for v in value.values()]}
    if isinstance(value, (list, tuple)):
        return {'type': 'list', 'names': None, 'values': [_json_node(v) for v in value]}
    if isinstance(value, np.ndarray) and value.ndim == 1:
        rtype, values, levels = _encode_values(value)
        return {'type': rtype, 'values': values, 'levels': levels}
    if isinstance(value, (bool, np.bool_)):
        return {'type': 'logical', 'values': ['TRUE' if value else 'FALSE']}
    if isinstance(value, (int, np.integer)):
        return {'type': 'integer', 'values': [_fmt_int(value)]}
    if isinstance(value, (float, np.floating)):
        return {'type': 'double', 'values': [_fmt_double(value)]}
    if isinstance(value, str):
        return {'type': 'character', 'values': [_check_string(value)]}
    raise TypeError(f'oracle input: unsupported value of type {type(value).__name__}')


def _write_input(directory, name, value):
    if not _NAME.match(name):
        raise ValueError(f'oracle input: invalid name {name!r}')
    meta_path = directory / f'{name}.json'
    if isinstance(value, pd.DataFrame):
        encoded = [_encode_values(value.iloc[:, j]) for j in range(value.shape[1])]
        header = [_check_string(str(c)) for c in value.columns]
        _write_tsv(directory / f'{name}.tsv', header, [e[1] for e in encoded])
        meta = {'kind': 'data.frame', 'columns': header, 'types': [e[0] for e in encoded],
                'levels': [e[2] for e in encoded], 'nrow': len(value),
                'row_names': None if _default_index(value.index)
                else [_check_string(str(i)) for i in value.index]}
    elif isinstance(value, pd.Series):
        rtype, values, levels = _encode_values(value.array)
        _write_tsv(directory / f'{name}.tsv', ['value'], [values])
        meta = {'kind': 'vector', 'types': [rtype], 'levels': [levels],
                'names': None if _default_index(value.index)
                else [_check_string(str(i)) for i in value.index]}
    elif sp.issparse(value):
        coo = sp.coo_matrix(value)
        coo.sum_duplicates()
        if coo.dtype.kind not in 'biuf':
            raise TypeError(f'oracle input: unsupported sparse dtype {coo.dtype}')
        with open(directory / f'{name}.mtx', 'w', encoding='ascii', newline='\n') as handle:
            handle.write('%%MatrixMarket matrix coordinate real general\n')
            handle.write(f'{coo.shape[0]} {coo.shape[1]} {coo.nnz}\n')
            for i, j, x in zip(coo.row, coo.col, coo.data):
                handle.write(f'{i + 1} {j + 1} {_fmt_double(x)}\n')
        meta = {'kind': 'sparse'}
    elif isinstance(value, np.ndarray) and value.ndim >= 1:
        rtype, values, levels = _encode_values(value.ravel(order='F'))
        _write_tsv(directory / f'{name}.tsv', ['value'], [values])
        meta = {'kind': 'array', 'types': [rtype], 'levels': [levels], 'dim': list(value.shape)}
    else:
        meta = {'kind': 'json', 'value': _json_node(value)}
    meta_path.write_text(json.dumps(meta), encoding='utf-8')


# --------------------------------------------------------------------------
# R -> Python
# --------------------------------------------------------------------------
def _unhex(text):
    return math.nan if text in (None, 'NA') else float.fromhex(text)


def _atomic(node):
    kind, values = node['type'], node['values']
    if kind == 'double':
        return np.array([_unhex(v) for v in values], dtype=np.float64)
    if kind == 'integer':
        if any(v is None for v in values):
            return pd.array(values, dtype='Int64')
        return np.array(values, dtype=np.int64)
    if kind == 'logical':
        if any(v is None for v in values):
            return pd.array(values, dtype='boolean')
        return np.array(values, dtype=bool)
    if kind == 'character':
        out = np.empty(len(values), dtype=object)
        out[:] = values
        return out
    if kind == 'factor':
        return pd.Categorical(values, categories=node['levels'])
    raise ValueError(f'oracle output: unknown type {kind}')


def _decode(node):
    kind = node['type']
    if kind == 'NULL':
        return None
    if kind == 'list':
        values = [_decode(v) for v in node['values']]
        names = node.get('names')
        if names is None:
            return values
        if len(set(names)) != len(names) or '' in names:
            raise ValueError(f'oracle output: list names must be unique and non-empty: {names}')
        return dict(zip(names, values))
    if kind == 'data.frame':
        columns = [_decode(c) for c in node['columns']]
        index = (pd.RangeIndex(node['nrow']) if node.get('row_names') is None
                 else pd.Index(node['row_names']))
        frame = pd.DataFrame({i: c for i, c in enumerate(columns)}, index=index)
        frame.columns = node['names']
        return frame
    values = _atomic(node)
    dim = node.get('dim')
    if dim is not None:
        array = np.asarray(values).reshape(dim, order='F')
        dimnames = node.get('dimnames')
        if len(dim) == 2 and dimnames:
            rows, cols = (dimnames + [None, None])[:2]
            return pd.DataFrame(array, index=rows, columns=cols)
        return array
    if node.get('names') is not None:
        return pd.Series(values, index=node['names'])
    return values


def _native(value):
    if value is None or value is pd.NA:
        return None
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and math.isnan(value):
        return None
    return value


def unbox(obj, auto_unbox=True):
    """Plain Python values, as ``jsonlite::toJSON(auto_unbox, na = 'null')`` gave.

    Lists -> lists/dicts, vectors -> lists (length-1 vectors -> scalars when
    ``auto_unbox``), data frames -> dicts of column lists (never unboxed),
    ``NA`` -> None.
    """
    if isinstance(obj, dict):
        return {k: unbox(v, auto_unbox) for k, v in obj.items()}
    if isinstance(obj, list):
        return [unbox(v, auto_unbox) for v in obj]
    if isinstance(obj, pd.DataFrame):
        return {c: [_native(v) for v in obj[c].astype(object)] for c in obj.columns}
    if isinstance(obj, np.ndarray) and obj.ndim > 1:
        return [unbox(row, False) for row in obj]
    if isinstance(obj, (pd.Series, pd.Categorical, pd.api.extensions.ExtensionArray, np.ndarray)):
        values = [_native(v) for v in pd.Series(obj).astype(object)]
        return values[0] if auto_unbox and len(values) == 1 else values
    return _native(obj)


# --------------------------------------------------------------------------
# run_r
# --------------------------------------------------------------------------
def r_environment():
    env = _paths.r_env()
    env.pop('R_LIBS', None)
    env['LC_ALL'] = 'C'
    for name in _THREADS:
        env[name] = '1'
    return env


def _script(code_or_path, required, workdir):
    if isinstance(code_or_path, os.PathLike):
        path = Path(code_or_path).resolve()
        body, user = f'source({_r_str(path)})\n', path.read_text(encoding='utf-8')
    else:
        body = user = str(code_or_path)
    head = (f'.sctidy_dir <- {_r_str(Path(workdir).resolve())}\n' + _PREAMBLE
            + f'.sctidy_required <- {_r_named_chr(required)}\n'
            + '.sctidy_check_versions(.sctidy_required)\n')
    tail = '\n.sctidy_epilogue(.sctidy_required)\n'
    return head + '## ---- oracle code ----\n' + body + tail, user


def _sha_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _cache_key(user_code, workdir, args, required, depends):
    workdir = Path(workdir)
    sourced = [Path(p) for p in _SOURCE_CALL.findall(user_code)]
    deps = {}
    for path in [*sourced, *map(Path, depends)]:
        path = path if path.is_absolute() else workdir / path
        if path.is_file():
            deps[str(path.resolve())] = _sha_file(path)
    files = {}
    for path in sorted(workdir.rglob('*')):
        rel = path.relative_to(workdir)
        if path.is_file() and rel.parts[0] not in (OUT_DIR, SCRIPT, '_oracle_versions.R'):
            files[rel.as_posix()] = _sha_file(path)
    payload = {'preamble': _PREAMBLE, 'code': user_code, 'depends': deps, 'files': files,
               'args': [str(a) for a in args], 'rscript': os.path.realpath(_paths.RSCRIPT),
               'packages': dict(sorted(required.items()))}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def _rscript(argv, workdir, timeout):
    return subprocess.run([_paths.RSCRIPT, '--vanilla', *argv], cwd=workdir, capture_output=True,
                          text=True, env=r_environment(), timeout=timeout)


def _fail(proc, what):
    raise OracleError(f'{what}: Rscript exited with status {proc.returncode}\n{proc.stderr[-4000:]}')


def _check_versions_only(required, workdir, timeout):
    code = (f'.sctidy_dir <- {_r_str(Path(workdir).resolve())}\n' + _PREAMBLE
            + f'.sctidy_check_versions({_r_named_chr(required)})\n')
    path = Path(workdir) / '_oracle_versions.R'
    path.write_text(code, encoding='utf-8')
    proc = _rscript([path.name], workdir, timeout)
    if proc.returncode != 0:
        _fail(proc, 'R package version check (cache hit)')


def _read_outputs(out_dir):
    outputs = {}
    for path in sorted(out_dir.glob('*.json')):
        if path.name.startswith('.'):
            continue
        outputs[path.stem] = _decode(json.loads(path.read_text(encoding='utf-8')))
    versions_path, session_path = out_dir / _META_VERSIONS, out_dir / _META_SESSION
    if not versions_path.is_file() or not session_path.is_file():
        raise OracleError('R finished without writing versions/sessionInfo (did the code call quit()?)')
    return outputs, json.loads(versions_path.read_text(encoding='utf-8')), session_path.read_text(encoding='utf-8')


def _current_test():
    current = os.environ.get('PYTEST_CURRENT_TEST', '')
    return current.rsplit(' (', 1)[0] if current else None


def run_r(code_or_path, *, inputs=None, packages=None, timeout=600, args=(), workdir, depends=()):
    """Run R code (a string, or a path to an R file that is sourced) on the reference Rscript.

    ``inputs`` are readable in R with ``sctidy_in(name)``; R returns values with
    ``sctidy_out(name, obj)``. ``packages`` maps package -> required version
    (fails on mismatch). ``depends`` lists extra files that only enter the cache
    key (literal ``source("...")`` paths are added automatically).
    """
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    required = {str(k): str(v) for k, v in (packages or {}).items()}
    in_dir, out_dir = workdir / IN_DIR, workdir / OUT_DIR
    for directory in (in_dir, out_dir):
        if directory.exists():
            shutil.rmtree(directory)
        directory.mkdir()
    for name, value in (inputs or {}).items():
        _write_input(in_dir, name, value)
    script, user_code = _script(code_or_path, required, workdir)

    cache_root = os.environ.get(CACHE_ENV, '').strip()
    entry = None
    if cache_root:
        entry = Path(cache_root) / _cache_key(user_code, workdir, args, required, depends)
        if (entry / 'meta.json').is_file():
            if required:
                _check_versions_only(required, workdir, timeout)
            for path in (entry / 'outputs').iterdir():
                shutil.copy2(path, out_dir / path.name)
            outputs, versions, session = _read_outputs(out_dir)
            meta = json.loads((entry / 'meta.json').read_text(encoding='utf-8'))
            _LAST.update(test=_current_test(), versions=versions)
            return OracleResult(outputs, versions, session, meta['seconds'], cached=True, workdir=workdir)

    (workdir / SCRIPT).write_text(script, encoding='utf-8')
    start = time.perf_counter()
    proc = _rscript([SCRIPT, *map(str, args)], workdir, timeout)
    seconds = time.perf_counter() - start
    if proc.returncode != 0:
        _fail(proc, 'R oracle failed')
    outputs, versions, session = _read_outputs(out_dir)
    _LAST.update(test=_current_test(), versions=versions)

    if entry is not None:
        entry.parent.mkdir(parents=True, exist_ok=True)
        tmp = Path(tempfile.mkdtemp(prefix='.tmp-', dir=entry.parent))
        shutil.copytree(out_dir, tmp / 'outputs')
        (tmp / 'meta.json').write_text(json.dumps({'seconds': seconds, 'versions': versions}), encoding='utf-8')
        try:
            os.replace(tmp, entry)
        except OSError:          # another process stored the same entry first
            shutil.rmtree(tmp, ignore_errors=True)
    return OracleResult(outputs, versions, session, seconds, cached=False, workdir=workdir)


# --------------------------------------------------------------------------
# compare
# --------------------------------------------------------------------------
def _as_array(value):
    if isinstance(value, pd.DataFrame):
        return value.to_numpy()
    if isinstance(value, (pd.Series, pd.Index, pd.api.extensions.ExtensionArray)):
        dtype = value.dtype
        if pd.api.types.is_bool_dtype(dtype) or pd.api.types.is_numeric_dtype(dtype):
            if np.asarray(pd.isna(value)).any():
                return np.asarray(value.to_numpy(dtype=float, na_value=np.nan))
            return np.asarray(value.to_numpy())
        return np.asarray(value, dtype=object)
    return np.asarray(value)


def to_float(value):
    """Decoded R output as a float64 array (integer/logical ``NA`` -> nan)."""
    return np.asarray(_as_array(value), dtype=float)


def _deviation(actual, expected):
    try:
        a, e = np.broadcast_arrays(actual.astype(float), expected.astype(float))
    except ValueError:
        return None, None
    ok = np.isfinite(a) & np.isfinite(e)
    if not ok.any():
        return None, None
    diff = np.abs(a[ok] - e[ok])
    scale = np.abs(e[ok])
    nonzero = scale > 0
    max_rel = float(np.max(diff[nonzero] / scale[nonzero])) if nonzero.any() else (0.0 if not diff.any() else None)
    return float(diff.max()), max_rel


def record(label, actual, expected, *, rtol=0, atol=0, exact=False, passed=None, versions=None):
    """Append one JSON line to $SCTIDY_ORACLE_REPORT (no-op when unset); returns the record."""
    a, e = _as_array(actual), _as_array(expected)
    numeric = a.dtype.kind in 'biuf' and e.dtype.kind in 'biuf'
    max_abs, max_rel = _deviation(a, e) if numeric else (None, None)
    exact_match = bool(a.shape == e.shape and (np.array_equal(a, e, equal_nan=True) if numeric
                                               else np.array_equal(a, e)))
    test = _current_test()
    if versions is None and _LAST['test'] == test:
        versions = _LAST['versions']
    entry = {'test': test, 'label': label, 'shape': list(e.shape), 'rtol': rtol, 'atol': atol,
             'exact': exact, 'max_abs': max_abs, 'max_rel': max_rel, 'exact_match': exact_match,
             'passed': passed, 'versions': versions,
             'time': datetime.now(timezone.utc).isoformat(timespec='seconds')}
    path = os.environ.get(REPORT_ENV, '').strip()
    if path:
        with open(path, 'a', encoding='utf-8') as handle:
            handle.write(json.dumps(entry) + '\n')
    return entry


def compare(label, actual, expected, *, rtol=0, atol=0, exact=False, versions=None):
    """Assert like ``np.testing.assert_allclose`` (NaN positions equal) and record the deviation.

    ``exact=True`` requires equal values (``assert_array_equal``); non-numeric
    arrays are always compared exactly. The tolerance is relative to
    ``expected``, as in ``assert_allclose(actual, desired)``.
    """
    a, e = _as_array(actual), _as_array(expected)
    numeric = a.dtype.kind in 'biuf' and e.dtype.kind in 'biuf'
    try:
        if exact or not numeric:
            np.testing.assert_array_equal(a, e, err_msg=label)
        else:
            np.testing.assert_allclose(a, e, rtol=rtol, atol=atol, equal_nan=True, err_msg=label)
    except AssertionError:
        record(label, a, e, rtol=rtol, atol=atol, exact=exact, passed=False, versions=versions)
        raise
    return record(label, a, e, rtol=rtol, atol=atol, exact=exact, passed=True, versions=versions)
