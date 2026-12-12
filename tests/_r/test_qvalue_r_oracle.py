"""R oracle: qvalue::pi0est / qvalue::qvalue, enrichit::calculate_qvalue, smooth.spline.

Frozen fixture from ``benchmarks/qvalue/exporter.R`` (R 4.6.2, qvalue 2.46.0,
enrichit 0.2.7, OpenBLAS 0.3.34). Synthetic p-values only.
"""
import csv
import math
import warnings
from pathlib import Path

import numpy as np
import pytest

from sctidy._r import qvalue as Q
from sctidy._r import smooth_spline as S

FIX = Path(__file__).parents[1] / 'fixtures' / 'qvalue' / 'fixture'
RTOL = 1e-10

_TOKENS = {'NA': math.nan, 'NaN': math.nan, 'Inf': math.inf, '-Inf': -math.inf}


def _num(s):
    return _TOKENS[s] if s in _TOKENS else float(s)


def _vec(s):
    return np.array([_num(v) for v in s.split(';')], dtype=np.float64) if s else np.array([])


def _read(name):
    with open(FIX / name, newline='') as fh:
        return list(csv.DictReader(fh, delimiter='\t', quoting=csv.QUOTE_NONE))


def _close(py, r):
    py = np.asarray(py, dtype=np.float64)
    r = np.asarray(r, dtype=np.float64)
    assert py.shape == r.shape
    np.testing.assert_array_equal(np.isnan(py), np.isnan(r))
    np.testing.assert_allclose(py, r, rtol=RTOL, atol=0, equal_nan=True)


CASES = {row['case']: _vec(row['p']) for row in _read('cases.tsv')}
RESULTS = {row['case']: row for row in _read('result.tsv')}
QVALS = {row['case']: _vec(row['q']) for row in _read('qvalues.tsv')}
STEPS = _read('steps.tsv')
SPLINES = _read('splines.tsv')
SEQS = _read('seqs.tsv')
STEP_ARGS = {
    'smoother': dict(lambda_=None, pi0_method='smoother'),
    'bootstrap_0.05': dict(lambda_=np.array([0.05]), pi0_method='bootstrap'),
    'bootstrap_seq0_0.9': dict(lambda_=Q.r_seq(0, 0.9, 0.05), pi0_method='bootstrap'),
    'bootstrap_seq0_0.95': dict(lambda_=Q.r_seq(0, 0.95, 0.05), pi0_method='bootstrap'),
}


def test_fixture_versions():
    v = {row['item']: row['version'] for row in _read('versions.tsv')}
    assert v['R'].startswith('R version 4.6.2')
    assert v['qvalue'] == '2.46.0'
    assert v['enrichit'] == '0.2.7'


@pytest.mark.parametrize('row', SEQS, ids=lambda r: f"{r['from']}:{r['to']}:{r['by']}")
def test_r_seq_bitwise(row):
    got = Q.r_seq(_num(row['from']), _num(row['to']), _num(row['by']))
    np.testing.assert_array_equal(got, _vec(row['values']))


@pytest.mark.parametrize('case', sorted(CASES))
def test_calculate_qvalue(case):
    r = RESULTS[case]
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter('always')
        det = Q._calculate_qvalue_details(CASES[case])
    texts = [str(w.message) for w in rec]
    assert all(issubclass(w.category, UserWarning) for w in rec)
    assert det['step'] == r['step']
    _close(det['qvalues'], QVALS[case])
    assert isinstance(det['qvalues'], np.ndarray) and det['qvalues'].dtype == np.float64
    expected = [t for t in r['warnings'].split('|') if t] + [t for t in r['messages'].split('|') if t]
    assert texts == expected
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter('always')
        q = Q.calculate_qvalue(CASES[case])
    assert [str(w.message) for w in rec] == expected
    _close(q, QVALS[case])


@pytest.mark.parametrize('row', STEPS, ids=lambda r: f"{r['case']}-{r['step']}")
def test_cascade_step(row):
    p = CASES[row['case']]
    p = p[np.isfinite(p) & (p >= 0) & (p <= 1)]
    if row['status'] == 'error':
        with pytest.raises(ValueError) as exc:
            Q.qvalue(p, **STEP_ARGS[row['step']])
        assert str(exc.value) == row['error']
        return
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        est = Q.qvalue(p, **STEP_ARGS[row['step']])
    assert row['warnings'] == ''
    _close([est['pi0']], [_num(row['pi0'])])
    _close(est['pi0_lambda'], _vec(row['pi0_lambda']))
    if row['pi0_smooth']:
        _close(est['pi0_smooth'], _vec(row['pi0_smooth']))
    else:
        assert est['pi0_smooth'] is None
    if row['qvalues']:
        _close(est['qvalues'], _vec(row['qvalues']))


@pytest.mark.parametrize('row', SPLINES, ids=lambda r: r['set'])
def test_smooth_spline(row):
    x, y = _vec(row['x']), _vec(row['y'])
    fit = S.smooth_spline_df(x, y, _num(row['df_target']))
    assert fit['iter'] == int(row['iter'])
    for key in ('df', 'lambda', 'spar', 'crit', 'ratio'):
        _close([fit[key]], [_num(row[key])])
    _close(S.predict_fitted(fit, x), _vec(row['fitted']))
    _close(fit['fit']['coef'], _vec(row['coef']))


def test_smooth_spline_rejects_unported_inputs():
    x = Q.r_seq(0.05, 0.95, 0.05)
    y = np.linspace(1, 0.5, x.size)
    with pytest.raises(S.SmoothSplineUnsupported):
        S.smooth_spline_df(np.r_[x[:5], x[4:]], np.r_[y[:5], y[4:]], 3)   # duplicated x
    with pytest.raises(S.SmoothSplineUnsupported):
        S.smooth_spline_df(x[::-1], y, 3)                                 # unsorted x
    with pytest.raises(S.SmoothSplineUnsupported):
        S.smooth_spline_df(np.arange(60.0), np.arange(60.0), 3)           # nx >= 50
    with pytest.raises(S.SmoothSplineUnsupported):
        S.smooth_spline_df(x, y, 1)                                       # invalid df
    with pytest.raises(S.SmoothSplineUnsupported):
        S.predict_fitted(S.smooth_spline_df(x, y, 3), [0.0])              # extrapolation
    with pytest.raises(S.SmoothSplineError, match='missing or infinite'):
        S.smooth_spline_df(x, np.r_[y[:-1], np.nan], 3)
    with pytest.raises(S.SmoothSplineError, match='four unique'):
        S.smooth_spline_df(x[:3], y[:3], 2)
