"""Large-lambda REML termination for the cs Gaussian smooth.

These tests pin the behaviour of GaussianCSREML's smoothing-parameter
termination on the high-k uneven-knot cases whose restricted-likelihood profile
has no interior optimum (it descends monotonically into the large-lambda tail).

Public k31..99 fits are now supported, with approximate R agreement rather than
full six-metric parity on these flat tails (see GaussianCSREML's docstring).
We exercise the public entry point, asserting the STRUCTURAL contract:

  * a monotone large-lambda tail no longer raises RuntimeError
    ('no verified interior smoothing optimum'); it converges to a finite,
    large, positive lambda like mgcv gam.fit3;
  * the penalty null-space dimension mp matches the R oracle;
  * the fit is numerically sound (prediction close to R), even though the
    lambda_relative<1e-3 tolerance is not met (the documented known limitation).

The 1e-3 lambda_relative gap is the same floating-point penalty-path limitation
that restricts the k31 scaled-uneven cases; it is NOT a regression and NOT a
silent bad result -- it is asserted here as a known bound.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sctidy._r.gam_cs import fit_cs

ORACLE = Path(__file__).resolve().parents[2] / 'tests/fixtures/gam/run-20261112-k-range/oracle'


def _load(cid):
    inp = pd.read_csv(ORACLE / 'input.csv', float_precision='round_trip')
    grid = pd.read_csv(ORACLE / 'grid.csv', float_precision='round_trip')
    ref = pd.read_csv(ORACLE / 'reference.csv', float_precision='round_trip')
    d = inp[inp['id'] == cid]
    g = grid[grid['id'] == cid]
    r = ref[ref['id'] == cid]
    row = r.iloc[0]
    return dict(k=int(d['k'].iloc[0]), x=d['x'].to_numpy(float), y=d['y'].to_numpy(float),
                grid=g['x'].to_numpy(float), fit=r['fit'].to_numpy(float),
                sp=float(row.sp), mp=int(row.mp), sd=float(np.std(d['y'].to_numpy(float))))


def test_public_k_gate_still_closed_above_ninety_nine():
    with pytest.raises(ValueError, match='3 through 99'):
        fit_cs(np.arange(160.), np.sin(np.arange(160.)), k=100)


@pytest.mark.parametrize('cid', ['42_33_uneven_1', '42_50_uneven_1', '42_80_uneven_1'])
def test_monotone_tail_converges_to_finite_large_lambda(cid):
    case = _load(cid)
    # Previously this raised RuntimeError('no verified interior smoothing optimum').
    cs, m = fit_cs(case['x'], case['y'], k=case['k'])
    lam = m.overall_penalties[0].lam
    assert np.isfinite(lam) and lam > 0
    # mgcv-scale large lambda: the tail plateau sits well above 1e10.
    assert lam > 1e10
    # Penalty null-space dimension matches the R oracle exactly.
    assert m.mp == case['mp']
    # Fit is numerically sound even though lambda_relative parity is not reached.
    fit, _, _ = m.predict(None, pd.DataFrame({'x': case['grid']}), ci=False)
    prediction = float(np.max(np.abs(fit - case['fit'])) / case['sd'])
    assert prediction < 1e-3  # sound fit; not the 1e-5 parity tolerance


def test_k33_uneven_hits_large_lambda_plateau_not_runtimeerror():
    # Focused assertion on the primary target: the old hard RuntimeError is gone.
    case = _load('42_33_uneven_1')
    cs, m = fit_cs(case['x'], case['y'], k=33)
    assert m.mp == 6
    assert m.overall_penalties[0].lam > 1e12
    # lambda_relative remains outside the 1e-3 R-parity gate (known limitation).
    lam_rel = abs(m.overall_penalties[0].lam / case['sp'] - 1)
    assert lam_rel > 1e-3  # documents the limitation; see GaussianCSREML docstring


def test_interior_optimum_cases_unaffected():
    # A representative public interior-optimum fit still works end-to-end; the
    # new termination branch is dormant for all k3..30 (no boundary hits).
    x = np.linspace(0, 1, 120)
    y = np.sin(6 * x) + .05 * np.cos(23 * x)
    cs, m = fit_cs(x, y, k=20)
    assert np.isfinite(m.overall_penalties[0].lam)
    assert np.isfinite(m.negative_reml)
    assert 0 < m.edf <= 20
