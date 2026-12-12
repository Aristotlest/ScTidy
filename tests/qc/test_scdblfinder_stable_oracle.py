"""Hand-computed .optimThreshold cost oracle for the 1.28.0 defaults (dbr.sd = 0.5*dbr + 0.025).

The threshold itself is R optimize()'s (Brent) minimum of this cost on [0, 1];
R's value for these inputs is in brent_oracle.json (toy_threshold, exporter_brent.R)
and checked in tests/qc/test_scdblfinder_donorm.py. Here the returned diagnostics are
checked against the hand-computed cost at the returned threshold.
"""
import numpy as np
import pytest
from sctidy.qc._scdblfinder import _threshold


def _hand_cost(scores, n, include, rate, t):
    sd = .5*rate+.025
    lo, hi = np.array([max(0, rate-sd), min(1, rate+sd)])*n+1
    observed = 1+sum(scores[:n] >= t)
    deviation = (lo-observed)/lo if observed < lo else (observed-hi)/hi if observed > hi else 0.
    fnr = np.mean(scores[n:] < t); fpr = np.mean(scores[:n][include[:n]] >= t)
    return .25*deviation**2+.6*fnr+1.4*fpr


@pytest.mark.parametrize('rate', [0., .05, .3])
def test_threshold_cost_oracle_at_brent_minimum(rate):
    scores = np.array([.1, .3, .3, .8, .2, .3, .7, .95]); n = 4
    include = np.array([True, False, True, True, True, True, True, True])
    threshold, parts = _threshold(scores, n, rate, include, importance=.25, stringency=.7)
    assert 0. < threshold < 1.
    assert parts['cost'] == pytest.approx(_hand_cost(scores, n, include, rate, threshold), abs=1e-14)
    assert parts['sd_rate_fraction'] == .5
