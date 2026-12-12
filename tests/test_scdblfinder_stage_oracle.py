"""Deterministic-stage oracle: Python _cxds / _threshold vs real scDblFinder 1.28.0.

Fixtures under benchmarks/scdblfinder/stage-oracle/fixture are produced by
exporter.R (real cxds2 and .optimThreshold on FIXED inputs). This test feeds
the SAME inputs to the Python stages and checks:

  * _cxds reproduces R cxds2 per-cell scores to tight tolerance;
  * the shared threshold COST function matches R .optimThreshold pointwise on a
    common grid; and
  * the product _threshold (exact R optimize()/Brent_fmin port) returns R's
    optimize() threshold bitwise.

Threshold cases use the 1.28.0 dbr.sd = 0.5*dbr + 0.025 and dbr.importance in
{1, 0.5, 0.25}. If the fixture is absent, the test is skipped.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from sctidy.qc._scdblfinder import _cxds

FIX = Path(__file__).resolve().parent.parent / 'tests' / 'fixtures' / 'scdblfinder' / 'stage-oracle' / 'fixture'

pytestmark = pytest.mark.skipif(
    not (FIX / 'cxds_score.csv').exists() or not (FIX / 'threshold_score.json').exists(),
    reason='stage-oracle fixture not generated (needs R scDblFinder 1.28.0)')


def test_cxds_matches_r_cxds2():
    meta = json.loads((FIX / 'cxds_meta.json').read_text())
    nreal = int(meta['nreal'])
    counts = pd.read_csv(FIX / 'cxds_counts.csv', index_col=0)   # genes x cells
    merged = sparse.csr_matrix(counts.to_numpy().T.astype(float))  # cells x genes
    py = _cxds(merged, nreal, ntop=int(meta['ntop']))
    r = pd.read_csv(FIX / 'cxds_score.csv')['cxds_score'].to_numpy(dtype=float)
    assert py.shape == r.shape == (merged.shape[0],)
    # cxds2 is deterministic; both apply the same binomial-tail pair statistic.
    np.testing.assert_allclose(py, r, rtol=1e-9, atol=1e-9)


def _r_prop_dev(real_mask, score, expected, th):
    # Exact port of R .prop.dev with its OPEN interval and +1 offsets.
    x = 1 + int(np.sum((score >= th) & real_mask))
    exp = np.asarray(expected, float) + 1
    if exp.size > 1 and x > exp.min() and x < exp.max():
        return 0.0
    return float(np.min(np.abs(x - exp) / exp))


def _r_fnr(real_mask, score, th, efn=0.0):
    art = ~real_mask
    return max(0.0, float(np.sum(art & (score < th))) - efn) / float(np.sum(art))


def _r_fpr(real_mask, score, th):
    if real_mask.size == 0:
        return 0.0
    return float(np.sum(real_mask & (score >= th))) / float(np.sum(real_mask))


@pytest.mark.parametrize('case_index', [0, 1, 2, 3, 4])
def test_threshold_cost_matches_r_optimThreshold(case_index):
    ts = json.loads((FIX / 'threshold_score.json').read_text())
    score = np.asarray(ts['score'], float)
    real_mask = np.asarray([t == 'real' for t in ts['type']])
    include = np.asarray(ts['include'], bool)
    grid = np.asarray(ts['ths_grid'], float)
    case = ts['cases'][case_index]
    dbr, sd, stringency = case['dbr'], case['dbr_sd'], case['stringency']
    nreal = int(real_mask.sum())
    expected = np.array([max(0.0, dbr - sd), min(1.0, dbr + sd)]) * nreal
    fdr_real = real_mask & include                         # FPR set = included reals
    r_cost = np.asarray(case['cost'], float)
    r_fnr = np.asarray(case['FNR'], float)
    r_fpr = np.asarray(case['FPR'], float)
    for i, th in enumerate(grid):
        dev = _r_prop_dev(real_mask, score, expected, th)
        fnr = _r_fnr(real_mask, score, th)
        fpr = _r_fpr(fdr_real, score, th)
        cost = case['importance'] * dev ** 2 + 2 * (1 - stringency) * fnr + 2 * stringency * fpr
        assert fnr == pytest.approx(r_fnr[i], abs=1e-12)
        assert fpr == pytest.approx(r_fpr[i], abs=1e-12)
        assert cost == pytest.approx(r_cost[i], abs=1e-12)


def _grid_row(grid, th):
    # The cost is a step function of the threshold: on (grid[k-1], grid[k]] it
    # equals its value at grid[k] (counts use score >= th / score < th).
    return int(np.searchsorted(grid, th, 'left'))


@pytest.mark.parametrize('case_index', [0, 1, 2, 3, 4])
def test_product_threshold_equals_r_brent(case_index):
    # Drive the product _threshold with the fixture inputs: it must return R's
    # optimize() minimum bitwise, with FNR/FPR/cost equal to R's at that point.
    from sctidy.qc._scdblfinder import THRESHOLD_SEARCH, _threshold
    ts = json.loads((FIX / 'threshold_score.json').read_text())
    case = ts['cases'][case_index]
    score = np.asarray(ts['score'], float)
    real_mask = np.asarray([t == 'real' for t in ts['type']])
    include = np.asarray(ts['include'], bool)
    dbr, stringency = case['dbr'], case['stringency']
    nreal = int(real_mask.sum())
    # _threshold expects reals first then artificials; the fixture is already
    # ordered real-block then doublet-block, so indices line up with nreal.
    assert real_mask[:nreal].all() and not real_mask[nreal:].any()
    th, diag = _threshold(score, nreal, dbr, include, importance=case['importance'],
                          stringency=stringency, raw_rate=dbr)
    # _threshold's default sd is the 1.28.0 0.5*raw+0.025 == case dbr_sd here.
    assert diag['sd_rate_fraction'] == pytest.approx(0.5)
    assert case['dbr_sd'] == 0.5 * dbr + 0.025
    assert th == float(case['brent_threshold'])
    assert diag['search'] == THRESHOLD_SEARCH
    grid = np.asarray(ts['ths_grid'], float)
    row = _grid_row(grid, th)
    assert grid[row - 1] < th <= grid[row]
    assert diag['fnr'] == pytest.approx(case['FNR'][row], abs=1e-12)
    assert diag['fpr'] == pytest.approx(case['FPR'][row], abs=1e-12)
    assert diag['cost'] == pytest.approx(case['cost'][row], abs=1e-12)


EFN = FIX / 'threshold_efn.json'


@pytest.mark.skipif(not EFN.exists(), reason='eFN fixture not generated (exporter_efn.R)')
@pytest.mark.parametrize('case_index', [0, 1])
def test_product_homotypic_allowance_matches_r(case_index):
    # Multi-cluster table with rDbl.* (allowance-eligible) and dbl.* rows: the
    # product expected_fn and the product _threshold must return R's optimize()
    # threshold, with FNR/FPR/cost equal to R .optimThreshold at that point.
    from sctidy.qc._scdblfinder import _threshold
    from sctidy.qc._scdblfinder_cluster import expected_fn
    ts = json.loads(EFN.read_text())
    assert ts['scDblFinder_version'] == '1.28.0'
    score = np.asarray(ts['score'], float)
    real = np.asarray([t == 'real' for t in ts['type']])
    nreal = int(real.sum())
    assert real[:nreal].all() and not real[nreal:].any()
    ids = np.asarray(ts['ids'])
    clusters = np.asarray(ts['cluster'])
    efn = expected_fn(ids[nreal:], clusters[:nreal])
    assert efn > 0
    assert efn == pytest.approx(float(ts['eFN']), rel=1e-12)
    case = ts['cases'][case_index]
    th, diag = _threshold(score, nreal, case['dbr'], np.asarray(ts['include'], bool),
                          importance=1.0, stringency=case['stringency'], raw_rate=case['dbr'],
                          expected_fn=efn)
    assert case['dbr_sd'] == pytest.approx(0.5 * case['dbr'] + 0.025)
    assert th == float(case['brent_threshold'])  # R optimize(), bitwise
    grid = np.asarray(ts['ths_grid'], float)
    row = _grid_row(grid, th)
    assert grid[row - 1] < th <= grid[row]
    assert diag['fnr'] == pytest.approx(case['FNR'][row], abs=1e-12)
    assert diag['fpr'] == pytest.approx(case['FPR'][row], abs=1e-12)
    assert diag['cost'] == pytest.approx(case['cost'][row], abs=1e-12)
