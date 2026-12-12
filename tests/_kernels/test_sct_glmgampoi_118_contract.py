"""Test-only SCT 1b contract; no SCT integration or public estimator.

Run with SCT_1B_REFERENCE_DIR pointing at independently generated glmGamPoi
inputs.csv/reference.csv (pinned default: 1.26.0; identical to 1.18.0).
The reference test skips explicitly without fixtures.
"""
import csv
import math
import os
from pathlib import Path

import numpy as np
import pytest

from tests._sct_glmgampoi_118_contract import _fixed_mu_objective_score
from tests import r_oracle_switch


def test_validation_and_nonmutation():
    y = np.array([0., 1., 3.]); mu = np.array([0., 1., 2.])
    original = (y.copy(), mu.copy())
    out = _fixed_mu_objective_score(y, mu, .5)
    assert set(out) == {'objective', 'score_log_alpha'}
    np.testing.assert_array_equal(y, original[0])
    np.testing.assert_array_equal(mu, original[1])
    for alpha in (0., -1., np.inf, np.nan, True, [1.]):
        with pytest.raises(ValueError):
            _fixed_mu_objective_score(y, mu, alpha)
    for bad_y, bad_mu in (([], []), ([1], [1, 2]), ([-1], [1]),
                           ([.5], [1]), ([np.nan], [1]), ([1], [-1]),
                           ([[1]], [[1]]), ([1], [np.inf])):
        with pytest.raises(ValueError):
            _fixed_mu_objective_score(bad_y, bad_mu, .5)


def test_zero_information_floor_and_score_ridge():
    out = _fixed_mu_objective_score(np.zeros(4), np.zeros(4), 1.)
    assert out['objective'] == pytest.approx(-.495*math.log(1e-50), abs=1e-12)
    assert out['score_log_alpha'] == 0.
    # Even for huge dispersion the score ridge must not be replaced by 1/B.
    out = _fixed_mu_objective_score(np.zeros(4), np.ones(4), 1e12)
    assert 0 < out['score_log_alpha'] < 1e-5


def test_compiled_reference_grid():
    directory = r_oracle_switch.oracle_dir('SCT_1B_REFERENCE_DIR')
    if directory is None:
        pytest.skip('Explicit independent glmGamPoi fixture directory required')
    root = Path(directory)
    with (root/'inputs.csv').open() as stream:
        inputs = list(csv.DictReader(stream))
    with (root/'reference.csv').open() as stream:
        references = list(csv.DictReader(stream))
    cases, alphas, errors = set(), set(), []
    for row in references:
        alpha = float(row['alpha']); case = row['case']
        subset = [r for r in inputs if r['case'] == case]
        y = np.array([float(r['y']) for r in subset])
        mu = np.array([float(r['mu']) for r in subset])
        if not 0 < alpha < np.inf:
            with pytest.raises(ValueError):
                _fixed_mu_objective_score(y, mu, alpha)
            continue
        actual = _fixed_mu_objective_score(y, mu, alpha)
        size = 1/alpha
        # Compiled objective is ill-conditioned near alpha=0: bound derives
        # from double precision cancellation scale, fixed before comparison.
        objective_bound = max(1e-9,64*np.finfo(float).eps*len(y)*size*(1+abs(math.log(size))))
        score_bound = max(1e-9,64*np.finfo(float).eps*len(y)*size*(1+abs(math.log(size))))
        oe = abs(actual['objective']-float(row['objective']))
        se = abs(actual['score_log_alpha']-float(row['score']))
        assert oe <= objective_bound, (case, alpha, oe, objective_bound)
        assert se <= min(score_bound, 1e-8), (case, alpha, se, score_bound)
        # Isolate the disputed correction from NB special-function roundoff.
        effective_alpha = math.exp(math.log(alpha))
        with np.errstate(divide='ignore'):
            w = 1/(1/mu+effective_alpha)
        expected_cr = -.495*math.log(max(float(w.sum()), 1e-50))
        expected_cr_score = .495*effective_alpha*float((w*w).sum())/(float(w.sum())+1e-6)
        assert abs(float(row['objective'])-float(row['unadjusted'])-expected_cr) < 1e-10
        assert abs(float(row['score'])-float(row['unadjusted_score'])-expected_cr_score) < 1e-10
        errors.append((oe,se)); cases.add(case); alphas.add(alpha)
    assert len(cases) >= 7 and min(alphas) <= 1e-8 and max(alphas) >= 1e60
    print('compiled grid:',len(errors),'max objective/score errors:',np.max(errors,axis=0).tolist())
