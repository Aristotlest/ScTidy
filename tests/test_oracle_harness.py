"""Shared R-oracle harness (tests/_oracle.py): transport, versions, compare/report, cache, markers.

The transport and version tests run R (reference Rscript); compare/report, input
validation and marker detection do not.
"""
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from tests import _oracle
from tests import conftest

TESTS = Path(__file__).resolve().parent
ROOT = TESTS.parent
PILOTS = ['test_gsva_r_oracle.py', 'test_gsva_groups_r_oracle.py', 'test_edger_estimate_disp.py',
          'test_ucell_r_oracle.py', 'test_regulon_select_r_oracle.py', 'test_monocle3_r_oracle.py']


def _bits(a):
    return np.ascontiguousarray(a, dtype=np.float64).view(np.uint64)


def _assert_bitwise(got, want):
    got, want = np.asarray(got, dtype=np.float64), np.asarray(want, dtype=np.float64)
    assert got.shape == want.shape
    nan = np.isnan(want)
    assert np.array_equal(np.isnan(got), nan)
    assert np.array_equal(_bits(got)[~nan], _bits(want)[~nan])


# --------------------------------------------------------------------------
# transport (R)
# --------------------------------------------------------------------------
def test_doubles_round_trip_bitwise(tmp_path):
    rng = np.random.default_rng(20261129)
    bits = rng.integers(0, 2 ** 64, 4000, dtype=np.uint64, endpoint=False)
    py = bits.view(np.float64)
    py = np.concatenate([py[np.isfinite(py)], rng.standard_normal(500),
                         [0.0, -0.0, 5e-324, -5e-324, 2.2250738585072014e-308, 2.225073858507201e-308,
                          1.7976931348623157e308, -1.7976931348623157e308, 0.1, 1 / 3,
                          np.nan, np.inf, -np.inf]])
    assert (np.abs(py[np.isfinite(py)]) < 2.2250738585072014e-308).sum() > 2      # subnormals present
    res = _oracle.run_r('''
x <- sctidy_in("x")
writeBin(x, "py_parsed.bin", endian = "little")
set.seed(1)
r <- c(0, -0, 2^-1074, -2^-1074, 0.75 * 2^-1022, .Machine$double.xmin, .Machine$double.xmax,
       -.Machine$double.xmax, NA, NaN, Inf, -Inf, 1/3, pi, exp(1), 0.1,
       rnorm(1000), runif(1000) * 10^sample(-320:300, 1000, TRUE) * sample(c(-1, 1), 1000, TRUE))
writeBin(r, "r.bin", endian = "little")
sctidy_out("x", x)
sctidy_out("r", r)
sctidy_out("m", matrix(r[1:12], 3))''', inputs={'x': py}, workdir=tmp_path)
    r_bits = np.fromfile(tmp_path / 'r.bin', dtype='<f8')
    # R -> Python: every R double incl. +-0, subnormals, extremes and +-Inf; NA and NaN -> nan.
    _assert_bitwise(res.outputs['r'], r_bits)
    assert np.signbit(res.outputs['r'][1]) and not np.signbit(res.outputs['r'][0])
    assert res.outputs['r'][2] == 5e-324 and np.isnan(res.outputs['r'][8:10]).all()
    assert (np.abs(r_bits[np.isfinite(r_bits)]) < 2.2250738585072014e-308).sum() >= 3
    _assert_bitwise(res.outputs['m'], r_bits[:12].reshape(3, 4, order='F'))
    # Python -> R (%.17g) and back (hex): bitwise, NaN positions kept.
    _assert_bitwise(np.fromfile(tmp_path / 'py_parsed.bin', dtype='<f8'), py)
    _assert_bitwise(res.outputs['x'], py)


def test_typed_inputs_and_outputs_round_trip(tmp_path):
    frame = pd.DataFrame({
        'd': [1.5, np.nan, -0.0, np.inf], 'i': [1, -2, 3, 2147483647], 'b': [True, False, True, False],
        's': ['a', None, '', 'café "q" \\x'], 'f': pd.Categorical(['x', 'y', None, 'x'], categories=['y', 'x']),
        'I': pd.array([1, None, 3, 4], dtype='Int64'), 'B': pd.array([True, None, False, True], dtype='boolean')},
        index=['r1', 'r2', 'r3', 'r4'])
    series = pd.Series([0.25, -1.0], index=['p', 'q'])
    matrix = np.arange(6, dtype=np.int64).reshape(2, 3)
    strings = np.array([['a', 'b'], ['c', 'd']], dtype=object)
    sparse = sp.csr_matrix(np.array([[0, 1.5, 0], [2.0, 0, 1 / 3]]))
    js = {'x': 0.1, 'n': None, 'k': [1, 'a', True], 'arr': np.array([1.5, np.nan])}
    res = _oracle.run_r('''
want_frame <- data.frame(d = c(1.5, NA, -0, Inf), i = c(1L, -2L, 3L, 2147483647L), b = c(TRUE, FALSE, TRUE, FALSE),
  s = c("a", NA, "", "caf\\u00e9 \\"q\\" \\\\x"), f = factor(c("x", "y", NA, "x"), levels = c("y", "x")),
  I = c(1L, NA, 3L, 4L), B = c(TRUE, NA, FALSE, TRUE), row.names = c("r1", "r2", "r3", "r4"))
ok <- c(frame = identical(sctidy_in("frame"), want_frame),
        auto_rownames = identical(sctidy_in("plain"), data.frame(a = c(1.5, 2))),
        series = identical(sctidy_in("series"), c(p = 0.25, q = -1)),
        matrix = identical(sctidy_in("matrix"), matrix(0:5, 2, byrow = TRUE)),
        strings = identical(sctidy_in("strings"), matrix(c("a", "c", "b", "d"), 2)),
        vector = identical(sctidy_in("vector"), c(TRUE, FALSE)),
        sparse = identical(sctidy_in("sparse"), Matrix::sparseMatrix(i = c(2, 1, 2), j = c(1, 2, 3),
                                                                      x = c(2, 1.5, 1/3), dims = c(2L, 3L))),
        json = identical(sctidy_in("js"), list(x = 0.1, n = NULL, k = list(1L, "a", TRUE), arr = c(1.5, NA))),
        scalar = identical(sctidy_in("scalar"), 3L))
sctidy_out("ok", ok)
sctidy_out("frame", want_frame)
sctidy_out("named", c(a = 1, b = NA))
sctidy_out("dimnamed", matrix(1:4, 2, dimnames = list(c("r1", "r2"), c("c1", "c2"))))
sctidy_out("nested", list(a = list(1L, NULL, "z"), b = character(0), c = NA))''',
        inputs={'frame': frame, 'plain': pd.DataFrame({'a': [1.5, 2.0]}), 'series': series, 'matrix': matrix,
                'strings': strings, 'vector': np.array([True, False]), 'sparse': sparse, 'js': js, 'scalar': 3},
        packages={'Matrix': '1.7.6'}, workdir=tmp_path)
    ok = res.outputs['ok']
    assert ok.all(), ok[~ok.to_numpy()]
    out = res.outputs['frame']
    assert list(out.index) == ['r1', 'r2', 'r3', 'r4'] and list(out.columns) == list(frame.columns)
    _assert_bitwise(out['d'], frame['d'])
    assert out['i'].dtype == np.int64 and out['i'].tolist() == frame['i'].tolist()
    assert out['b'].dtype == bool and out['b'].tolist() == frame['b'].tolist()
    assert out['s'].tolist() == frame['s'].tolist()
    assert list(out['f'].cat.categories) == ['y', 'x'] and out['f'].isna().tolist() == [False, False, True, False]
    assert str(out['I'].dtype) == 'Int64' and out['I'].isna().tolist() == [False, True, False, False]
    assert str(out['B'].dtype) == 'boolean' and out['B'].isna().tolist() == [False, True, False, False]
    named = res.outputs['named']
    assert isinstance(named, pd.Series) and named.index.tolist() == ['a', 'b'] and np.isnan(named['b'])
    dimnamed = res.outputs['dimnamed']
    assert dimnamed.index.tolist() == ['r1', 'r2'] and dimnamed.columns.tolist() == ['c1', 'c2']
    assert dimnamed.to_numpy().tolist() == [[1, 3], [2, 4]]
    assert _oracle.unbox(res.outputs['nested']) == {'a': [1, None, 'z'], 'b': [], 'c': None}
    assert _oracle.unbox(res.outputs['frame'], auto_unbox=False)['I'] == [1, None, 3, 4]


@pytest.mark.parametrize('bad', ['NA', 'a\tb', 'a\nb'])
def test_ambiguous_strings_are_rejected(tmp_path, bad):
    with pytest.raises(ValueError, match='cannot be transported'):
        _oracle.run_r('1', inputs={'s': pd.DataFrame({'s': ['x', bad]})}, workdir=tmp_path)


def test_integer_outside_r_range_is_rejected(tmp_path):
    with pytest.raises(ValueError, match='R integer range'):
        _oracle.run_r('1', inputs={'i': np.array([2 ** 31])}, workdir=tmp_path)


# --------------------------------------------------------------------------
# versions, errors, environment (R)
# --------------------------------------------------------------------------
def test_version_mismatch_fails_not_skips(tmp_path):
    with pytest.raises(_oracle.OracleError, match='version mismatch: jsonlite is .*, required 0.0.1'):
        _oracle.run_r('sctidy_out("x", 1)', packages={'jsonlite': '0.0.1'}, workdir=tmp_path)
    with pytest.raises(_oracle.OracleError, match='notapackage is not installed'):
        _oracle.run_r('sctidy_out("x", 1)', packages={'notapackage': '1.0'}, workdir=tmp_path)


def test_versions_session_and_environment_are_recorded(tmp_path):
    res = _oracle.run_r('''suppressPackageStartupMessages(library(Matrix))
sctidy_out("env", c(LC_ALL = Sys.getenv("LC_ALL"), OMP = Sys.getenv("OMP_NUM_THREADS"),
  OPENBLAS = Sys.getenv("OPENBLAS_NUM_THREADS"), MKL = Sys.getenv("MKL_NUM_THREADS"),
  R_LIBS = Sys.getenv("R_LIBS", "<unset>"), collate = Sys.getlocale("LC_COLLATE")))
sctidy_out("args", commandArgs(trailingOnly = TRUE))''', packages={'jsonlite': '2.0.0'}, args=('a b', 2),
                        workdir=tmp_path)
    env = res.outputs['env']
    assert env['LC_ALL'] == 'C' and env['collate'] == 'C'
    assert env['OMP'] == env['OPENBLAS'] == env['MKL'] == '1' and env['R_LIBS'] == '<unset>'
    assert res.outputs['args'].tolist() == ['a b', '2']
    assert res.versions['R'] == '4.6.2' and res.versions['jsonlite'] == '2.0.0'
    assert res.versions['Matrix'] == '1.7.6'                     # attached packages are recorded
    assert 'R version 4.6.2' in res.session_info and not res.cached and res.seconds > 0


def test_r_error_fails_with_stderr(tmp_path):
    with pytest.raises(_oracle.OracleError, match='boom-20261129'):
        _oracle.run_r('stop("boom-20261129")', workdir=tmp_path)


def test_r_file_is_sourced(tmp_path):
    script = tmp_path / 'code.R'
    script.write_text('sctidy_out("y", sctidy_in("x") * 2)\n')
    res = _oracle.run_r(script, inputs={'x': np.array([1.5])}, workdir=tmp_path / 'run')
    assert res.outputs['y'].tolist() == [3.0]


# --------------------------------------------------------------------------
# cache
# --------------------------------------------------------------------------
CACHED_CODE = 'writeLines("ran", "side_effect.txt"); sctidy_out("y", sctidy_in("x") + 1)'


def test_cache_miss_hit_and_version_recheck(tmp_path, monkeypatch):
    monkeypatch.setenv(_oracle.CACHE_ENV, str(tmp_path / 'cache'))
    checks = []
    original = _oracle._check_versions_only
    monkeypatch.setattr(_oracle, '_check_versions_only',
                        lambda *a, **k: (checks.append(a[0]), original(*a, **k)))
    first = _oracle.run_r(CACHED_CODE, inputs={'x': np.array([0.1])}, packages={'jsonlite': '2.0.0'},
                          workdir=tmp_path / 'a')
    assert not first.cached and (tmp_path / 'a' / 'side_effect.txt').is_file()
    second = _oracle.run_r(CACHED_CODE, inputs={'x': np.array([0.1])}, packages={'jsonlite': '2.0.0'},
                           workdir=tmp_path / 'b')
    assert second.cached and not (tmp_path / 'b' / 'side_effect.txt').exists()   # R code not rerun
    assert checks == [{'jsonlite': '2.0.0'}]                                      # versions re-checked
    _assert_bitwise(second.outputs['y'], first.outputs['y'])
    assert second.versions == first.versions and second.session_info == first.session_info
    changed = _oracle.run_r(CACHED_CODE, inputs={'x': np.array([0.2])}, packages={'jsonlite': '2.0.0'},
                            workdir=tmp_path / 'c')
    assert not changed.cached and changed.outputs['y'].tolist() == [0.2 + 1]
    # A version requirement is part of the key; a mismatch is never served from the cache.
    with pytest.raises(_oracle.OracleError, match='version mismatch'):
        _oracle.run_r(CACHED_CODE, inputs={'x': np.array([0.1])}, packages={'jsonlite': '0.0.1'},
                      workdir=tmp_path / 'd')


def test_cache_key_covers_code_inputs_files_args_and_sources(tmp_path):
    work = tmp_path / 'w'
    (work / _oracle.IN_DIR).mkdir(parents=True)
    src = tmp_path / 'lib.R'
    src.write_text('f <- 1\n')
    code = f'source("{src}")\nsctidy_out("x", f)'
    base = _oracle._cache_key(code, work, (), {}, ())
    assert _oracle._cache_key(code, work, (), {}, ()) == base
    assert _oracle._cache_key(code + ' ', work, (), {}, ()) != base
    assert _oracle._cache_key(code, work, ('1',), {}, ()) != base
    assert _oracle._cache_key(code, work, (), {'jsonlite': '2.0.0'}, ()) != base
    src.write_text('f <- 2\n')                                  # sourced file content
    assert _oracle._cache_key(code, work, (), {}, ()) != base
    key = _oracle._cache_key(code, work, (), {}, ())
    (work / 'sets.gmt').write_text('a\tna\tg1\n')                # extra file in workdir
    assert _oracle._cache_key(code, work, (), {}, ()) != key
    key = _oracle._cache_key(code, work, (), {}, ())
    (work / _oracle.IN_DIR / 'x.tsv').write_text('value\n1\n')   # serialized input
    assert _oracle._cache_key(code, work, (), {}, ()) != key


def test_cache_is_off_by_default(tmp_path, monkeypatch):
    monkeypatch.delenv(_oracle.CACHE_ENV, raising=False)
    a = _oracle.run_r('sctidy_out("x", 1)', workdir=tmp_path / 'a')
    b = _oracle.run_r('sctidy_out("x", 1)', workdir=tmp_path / 'b')
    assert not a.cached and not b.cached


# --------------------------------------------------------------------------
# compare and report (no R)
# --------------------------------------------------------------------------
def _lines(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def test_compare_asserts_like_assert_allclose_and_reports(tmp_path, monkeypatch):
    report = tmp_path / 'report.jsonl'
    monkeypatch.setenv(_oracle.REPORT_ENV, str(report))
    want = np.array([1.0, 2.0, np.nan, np.inf])
    got = want * (1 + np.array([1e-11, -2e-11, 0, 0]))
    _oracle.compare('close', got, want, rtol=1e-10, versions={'R': 'x'})
    with pytest.raises(AssertionError, match='tight'):
        _oracle.compare('tight', got, want, rtol=1e-12)
    with pytest.raises(AssertionError):
        _oracle.compare('nan position', np.array([1.0, np.nan]), np.array([np.nan, 1.0]), rtol=1)
    with pytest.raises(AssertionError):
        _oracle.compare('inf', np.array([np.inf]), np.array([1e308]), rtol=1)
    _oracle.compare('exact', np.array([0.5, np.nan]), np.array([0.5, np.nan]), exact=True)
    with pytest.raises(AssertionError):
        _oracle.compare('not exact', np.array([0.5 + 1e-16 * 2]), np.array([0.5]), rtol=1e-6, exact=True)
    _oracle.compare('strings', np.array(['a', 'b'], dtype=object), ['a', 'b'])
    _oracle.compare('nullable', pd.array([1, None], dtype='Int64'), np.array([1.0, np.nan]))
    # Same verdict as np.testing.assert_allclose(actual, desired): tolerance relative to `expected`.
    np.testing.assert_allclose(got, want, rtol=1e-10)
    entries = _lines(report)
    assert [e['label'] for e in entries] == ['close', 'tight', 'nan position', 'inf', 'exact', 'not exact',
                                             'strings', 'nullable']
    assert [e['passed'] for e in entries] == [True, False, False, False, True, False, True, True]
    close = entries[0]
    assert close['test'].endswith('test_compare_asserts_like_assert_allclose_and_reports')
    assert close['shape'] == [4] and close['rtol'] == 1e-10 and close['atol'] == 0
    assert close['max_abs'] == pytest.approx(4e-11, rel=1e-3) and close['max_rel'] == pytest.approx(2e-11, rel=1e-3)
    assert close['exact_match'] is False and close['versions'] == {'R': 'x'}
    assert entries[4]['exact_match'] is True and entries[4]['max_abs'] == 0.0


def test_compare_without_report_env_writes_nothing(tmp_path, monkeypatch):
    monkeypatch.delenv(_oracle.REPORT_ENV, raising=False)
    monkeypatch.chdir(tmp_path)
    entry = _oracle.compare('x', np.array([1.0]), np.array([1.0]))
    assert entry['passed'] and entry['exact_match'] and list(tmp_path.iterdir()) == []


def test_compare_records_versions_of_the_last_oracle_run(tmp_path, monkeypatch):
    report = tmp_path / 'report.jsonl'
    monkeypatch.setenv(_oracle.REPORT_ENV, str(report))
    res = _oracle.run_r('sctidy_out("x", 0.1)', packages={'jsonlite': '2.0.0'}, workdir=tmp_path / 'w')
    _oracle.compare('x', np.array([0.1]), res.outputs['x'], exact=True)
    (entry,) = _lines(report)
    assert entry['versions'] == res.versions and entry['versions']['jsonlite'] == '2.0.0'


def test_oracle_report_script_summarises(tmp_path, monkeypatch):
    report = tmp_path / 'report.jsonl'
    monkeypatch.setenv(_oracle.REPORT_ENV, str(report))
    _oracle.compare('a', np.array([1.0 + 1e-12]), np.array([1.0]), rtol=1e-10, versions={'edgeR': '5.0.0'})
    _oracle.compare('a', np.array([2.0 + 1e-11]), np.array([2.0]), rtol=1e-10, versions={'R': '4.6.2'})
    _oracle.compare('b', np.array([3.0]), np.array([3.0]), exact=True)
    script = ROOT / 'scripts' / 'oracle_report.py'
    tsv = subprocess.run([sys.executable, '-B', str(script), str(report)], capture_output=True, text=True,
                         check=True).stdout.splitlines()
    assert tsv[0].split('\t') == ['test', 'label', 'n', 'rtol', 'atol', 'max_abs', 'max_rel', 'all_exact',
                                  'all_passed', 'versions']
    rows = {line.split('\t')[1]: line.split('\t') for line in tsv[1:]}
    assert rows['a'][2] == '2' and float(rows['a'][5]) == pytest.approx(1e-11, rel=1e-2)
    assert rows['a'][7] == 'False' and rows['a'][8] == 'True' and rows['a'][9] == 'R=4.6.2 edgeR=5.0.0'
    assert rows['b'][7] == 'True' and rows['b'][5] == '0'
    out = tmp_path / 'summary.md'
    subprocess.run([sys.executable, '-B', str(script), str(report), '--format', 'md', '-o', str(out)], check=True)
    md = out.read_text().splitlines()
    assert md[0].startswith('| test | label |') and md[1].startswith('| --- |') and len(md) == 4


# --------------------------------------------------------------------------
# r_oracle marker detection (no R)
# --------------------------------------------------------------------------
@pytest.mark.parametrize('text, uses_r', [
    ('subprocess.run(["Rscript", "-e", "1"])', True),
    ('from tests import _paths\nR = _paths.RSCRIPT\n', True),
    ('src = _paths.r_script("run_gsva.R")\n', True),
    ('from tests import _oracle\n', True),
    ('from tests._oracle import run_r\n', True),
    ('import numpy as np\n# rscript in lower case and _oracle_like names do not count\nx = 1\n', False),
    ('from tests import _oracle_tools\n', False),
])
def test_marker_detection(tmp_path, text, uses_r):
    path = tmp_path / 'test_module.py'
    path.write_text(text)
    assert conftest._module_calls_r(path) is uses_r


def test_pilot_and_rscript_constant_modules_are_marked():
    for name in PILOTS + ['test_oracle_harness.py']:
        assert conftest._module_calls_r(next(TESTS.rglob(name))), name
    # Uses only _paths.RSCRIPT (no literal 'Rscript'); missed before the robust detection.
    assert 'Rscript' not in (TESTS / 'stats' / 'test_gsva_r_oracle.py').read_text()
