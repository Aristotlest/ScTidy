"""scDblFinder 1.28.0 size-dependent normalisation and R optimize()/Brent threshold search.

Fixtures (tests/fixtures/scdblfinder/stage-oracle/fixture) come from
benchmarks/scdblfinder/stage-oracle/exporter_brent.R and exporter_donorm.R run
with R 4.6.2 / scDblFinder 1.28.0:

  * brent_oracle.json: every abscissa R ``optimize()`` evaluates (hex floats)
    for fixed unimodal, multimodal, piecewise-constant, NaN-valued and constant
    functions; the private ``_brent_fmin`` port must reproduce them bitwise.
  * donorm_oracle.json: ``.defaultProcessing`` on deterministic 50001- and
    50000-column count matrices, with the traced branch (scDblFinder
    ``logNormCounts`` calls, raw ``calculatePCA`` input) and irlba PCs.
"""
import json
import math
from pathlib import Path

import numpy as np
import pytest
from scipy import sparse

from sctidy.qc import _scdblfinder as sdf

FIX = Path(__file__).resolve().parents[1] / 'fixtures' / 'scdblfinder' / 'stage-oracle' / 'fixture'
BRENT = FIX / 'brent_oracle.json'
DONORM = FIX / 'donorm_oracle.json'
_STEP = [3., 1., 2., .5, 2., 1.5, 3., 4.]
# Same operation order as exporter_brent.R; x %% 1 == x - floor(x) for finite x >= 0.
FUNCTIONS = {
    'quadratic': lambda x: (x - 0.3) * (x - 0.3),
    'quartic_two_minima': lambda x: (x - 0.15) * (x - 0.15) * (x - 0.85) * (x - 0.85) + 0.02 * x,
    'quartic_wide': lambda x: (x - 0.15) * (x - 0.15) * (x - 0.85) * (x - 0.85) + 0.02 * x,
    'step_plateaus': lambda x: _STEP[math.floor(x * 7)],
    'sawtooth': lambda x: abs((x * 5) - math.floor(x * 5) - 0.5) + 0.1 * x,
    'abs_tol': lambda x: abs(x - 1 / 3),
    'sqrt2': lambda x: (x * x - 2) * (x * x - 2),
    'constant': lambda x: 1.,
    'nan_left': lambda x: math.nan if x < 0.5 else (x - 0.7) * (x - 0.7),
}


def _hex(values):
    return [float.fromhex(v) for v in (values if isinstance(values, list) else [values])]


@pytest.fixture(scope='module')
def brent():
    if not BRENT.exists():
        pytest.skip('brent oracle fixture not generated (exporter_brent.R)')
    return json.loads(BRENT.read_text())


def test_default_tolerance_is_r_machine_eps_quarter(brent):
    assert sdf._R_OPTIMIZE_TOL == float.fromhex(brent['default_tol']) == 2. ** -13


@pytest.mark.parametrize('name', list(FUNCTIONS))
def test_brent_fmin_reproduces_r_optimize_bitwise(brent, name):
    case = next(c for c in brent['cases'] if c['name'] == name)
    seen = []

    def f(x):
        seen.append(x)
        return FUNCTIONS[name](x)

    lower, upper = _hex(case['lower'])[0], _hex(case['upper'])[0]
    tol = _hex(case['tol'])[0]
    got = sdf._brent_fmin(f, lower, upper) if case['default_tol'] else sdf._brent_fmin(f, lower, upper, tol)
    r_eval = _hex(case['evaluations'])
    minimum = _hex(case['minimum'])[0]
    assert got == minimum
    # optimize() evaluates f once more at the minimum for $objective.
    assert seen == r_eval[:-1] and r_eval[-1] == minimum
    if name == 'step_plateaus':  # R stops on a local plateau (1.5), not the global 0.5
        assert FUNCTIONS[name](got) == 1.5 > min(_STEP[:7])


def test_brent_fmin_rejects_invalid_arguments():
    for args in [(0., 0.), (1., 0.), (math.nan, 1.), (0., math.inf)]:
        with pytest.raises(ValueError):
            sdf._brent_fmin(lambda x: x, *args)
    with pytest.raises(ValueError):
        sdf._brent_fmin(lambda x: x, 0., 1., 0.)


def test_toy_threshold_matches_r_optimthreshold(brent):
    scores = np.array([.1, .3, .3, .8, .2, .3, .7, .95])
    include = np.array([True, False, True, True, True, True, True, True])
    for case in brent['toy_threshold']:
        rate = _hex(case['rate'])[0]
        assert .5 * rate + .025 == _hex(case['dbr_sd'])[0]
        th, diag = sdf._threshold(scores, 4, rate, include, importance=case['importance'],
                                  stringency=case['stringency'])
        assert th == _hex(case['threshold'])[0]
        assert diag['search'] == sdf.THRESHOLD_SEARCH
        assert diag['evaluations'] > 0


def _r_counts(n, genes=40):
    """exporter_donorm.R make_counts, transposed to cells x genes CSR."""
    i = np.repeat(np.arange(n, dtype=np.int64)[None, :], genes, axis=0)
    j = np.repeat(np.arange(genes, dtype=np.int64)[:, None], n, axis=1)
    grp = np.array([0, 0, 0, 0, 0, 1, 1, 1, 2, 3])[i % 10]
    u = ((i * 1103515245 + j * 12345 + 2531011) % 2147483648) / 2147483648
    base = 1 + (j % 3)
    boost = np.where(j % 4 == grp, 2 + grp + (j % 5), 0)
    s = 1 + (i % 7) / 3
    v = np.floor(u * (base + boost) * s)
    return sparse.csr_matrix(v.T)


def test_donorm_boundary_counts_merged_rows():
    rng = np.random.default_rng(0)
    for n, expect in [(50000, True), (50001, False)]:
        merged = sparse.random(n, 6, density=.4, format='csr', random_state=rng, dtype=float)
        merged.data = np.ceil(merged.data * 5)
        z, do_norm = sdf._pca_input(merged)
        assert do_norm is expect
        reference = sdf._pca_normalize(merged) if expect else merged
        assert abs(z - reference).max() == 0 and z.dtype == float and sparse.isspmatrix_csr(z)
    assert sdf._DONORM_MAX_CELLS == 50000


def test_donorm_branch_and_pca_match_r_default_processing():
    if not DONORM.exists():
        pytest.skip('donorm oracle fixture not generated (exporter_donorm.R)')
    oracle = json.loads(DONORM.read_text())
    assert oracle['scDblFinder_version'] == '1.28.0'
    for case in oracle['cases']:
        merged = _r_counts(case['n_cells'], case['n_genes'])
        assert (merged.nnz, merged.sum()) == (case['nnz'], case['total'])
        z, do_norm = sdf._pca_input(merged)
        # R's traced branch: rule value, scDblFinder logNormCounts calls, raw calculatePCA input.
        assert do_norm == case['doNorm_rule'] == (case['logNormCounts_calls'] == 1)
        assert case['pca_input_is_raw_counts'] is (not do_norm)
        if not do_norm:
            assert abs(z - merged).max() == 0
        pcs, rank = sdf._pca_scores(z, oracle['dims'], 0)
        assert rank == oracle['dims']
        sdev = pcs.std(axis=0, ddof=1)
        r_sdev = np.asarray(case['sdev'])
        # irlba vs ARPACK (not bitwise); observed agreement ~1e-13 relative on all 10 components.
        np.testing.assert_allclose(sdev, r_sdev, rtol=1e-10)
        r_pcs = np.asarray(case['pcs_first300'])
        corr = [abs(np.corrcoef(pcs[:300, k], r_pcs[:, k])[0, 1]) for k in range(oracle['dims'])]
        assert min(corr) >= 1 - 1e-10, corr


def test_score_library_feeds_raw_counts_to_pca_above_50000(monkeypatch):
    pytest.importorskip('xgboost')  # optional 'doublets' extra, absent in CI
    # 40000 real + 10001 artificial = 50001 merged rows: R doNorm is FALSE.
    x = _r_counts(40000, 12)
    seen = {}

    class Stop(Exception):
        pass

    def capture(z, dims, seed):
        seen['z'] = z
        raise Stop

    monkeypatch.setattr(sdf, '_pca_scores', capture)
    with pytest.raises(Stop):
        sdf._score_library(x, rate=.1, clusters=None, n_features=12, n_components=5,
                           n_artificial=10001, n_iterations=1, seed=0, n_jobs=1)
    z = seen['z']
    assert z.shape == (50001, 12)
    assert abs(z[:40000] - x).max() == 0           # raw counts, not log-normalised
    assert np.array_equal(z.data, np.round(z.data))
