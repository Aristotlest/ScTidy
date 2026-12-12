"""Live R oracle: edgeR 5.0.0 ``calcNormFactors`` (TMM, TMMwsp) versus
``sctidy._vendor.tmm.tmm_normalization``.

One ``_oracle.run_r`` call of unmodified edgeR 5.0.0 (reference Rscript,
R 4.6.2) on fixed-seed synthetic gene x sample integer counts:

* negative binomial counts with all-zero rows, a block of genes absent in two
  libraries and one up-shifted library; automatic reference and an explicit
  ``refColumn``, for ``method = "TMM"`` and ``"TMMwsp"``;
* the paired-singleton case (genes expressed in one library only, so TMMwsp
  pairs observed and reference singletons in decreasing order);
* a sparse matrix whose upper quartiles are 0 (edgeR falls back to the
  ``colSums(sqrt(x))`` reference rule);
* non-default ``logratioTrim``/``sumTrim``, ``doWeighting = FALSE`` and
  ``Acutoff``.

Normalisation factors are compared with ``rtol=1e-10, atol=1e-12``. The
automatic reference choice is checked through R alone: R's factors with the
reference scTidy chose (``refColumn``) must equal R's automatic factors
bitwise. Runs whenever the reference Rscript exists (also under
``SCTIDY_RUN_R_ORACLES=1``); ``SCTIDY_SKIP_R_ORACLES=1`` or a missing Rscript
skips it. Synthetic data only.
"""
from tests import _oracle
from tests import _paths
import os

import numpy as np
import pandas as pd
import pytest

from sctidy._vendor.tmm import tmm_normalization

pytestmark = pytest.mark.skipif(not os.path.exists(_paths.RSCRIPT),
                                reason=f'R reference Rscript missing: {_paths.RSCRIPT}')

RTOL, ATOL = 1e-10, 1e-12


def _nb(seed, n=400, m=6):
    rng = np.random.default_rng(seed)
    mu = rng.gamma(0.7, 60, n)[:, None] * rng.uniform(0.5, 2.0, m)[None, :]
    x = rng.negative_binomial(5, 5 / (5 + mu))
    x[:30, :2] = 0        # absent in two libraries (TMMwsp singletons)
    x[30:40] = 0          # all-zero rows
    x[40:60, 3] *= 6      # composition shift in one library
    return x


def _singletons(seed):
    rng = np.random.default_rng(seed)
    v = np.zeros((500, 5), dtype=int)
    v[:100] = rng.poisson(15, (100, 5)) + 1
    for j in range(5):
        v[100 + 40 * j:140 + 40 * j, j] = rng.poisson(12, 40) + 1
    return v


def _sparse_zero_quartile():
    v = np.zeros((210, 5), dtype=int)
    v[:10] = np.random.default_rng(7).poisson(20, (10, 5)) + 1
    for j in range(5):
        v[10 + 40 * j:50 + 40 * j, j] = j + 1
    return v


# name: (counts, method, reference column index or None for automatic, options)
CASES = {}
for _seed in (1, 2):
    for _method in ('TMM', 'TMMwsp'):
        CASES[f'nb{_seed}_{_method}_auto'] = (_nb(_seed), _method, None, {})
        CASES[f'nb{_seed}_{_method}_ref4'] = (_nb(_seed), _method, 4, {})
for _seed in (7, 42, 101):
    CASES[f'singletons{_seed}_TMMwsp_auto'] = (_singletons(_seed), 'TMMwsp', None, {})
    CASES[f'singletons{_seed}_TMMwsp_ref2'] = (_singletons(_seed), 'TMMwsp', 2, {})
    CASES[f'singletons{_seed}_TMM_auto'] = (_singletons(_seed), 'TMM', None, {})
CASES['zero_quartile_TMM_auto'] = (_sparse_zero_quartile(), 'TMM', None, {})
CASES['zero_quartile_TMMwsp_auto'] = (_sparse_zero_quartile(), 'TMMwsp', None, {})
CASES['nb3_TMM_trim_unweighted'] = (_nb(3), 'TMM', 1, dict(trim_lfc=0.2, trim_sum=0.1, do_weighting=False))
CASES['nb3_TMMwsp_trim_unweighted'] = (_nb(3), 'TMMwsp', 1,
                                       dict(trim_lfc=0.2, trim_sum=0.1, do_weighting=False))
CASES['nb3_TMM_acutoff'] = (_nb(3), 'TMM', None, dict(a_cutoff=-20.0))

R_CODE = '''
suppressPackageStartupMessages(library(edgeR))
cases <- sctidy_in("cases")
for (nm in names(cases)) {
  cc <- cases[[nm]]
  x <- sctidy_in(nm)
  args <- list(object = x, method = cc$method, logratioTrim = cc$trim_lfc, sumTrim = cc$trim_sum,
               doWeighting = cc$do_weighting, Acutoff = cc$a_cutoff)
  if (!is.null(cc$ref)) args$refColumn <- cc$ref
  sctidy_out(nm, do.call(calcNormFactors, args))
  # Same call with the reference column scTidy chose (1-based).
  args$refColumn <- cc$py_ref
  sctidy_out(paste0(nm, "__py_ref"), do.call(calcNormFactors, args))
}
'''


def _frame(values):
    return pd.DataFrame(values, index=[f'g{i}' for i in range(values.shape[0])],
                        columns=[f's{j}' for j in range(values.shape[1])])


def _python(name):
    values, method, ref, options = CASES[name]
    counts = _frame(values)
    return tmm_normalization(counts, reference_sample=None if ref is None else counts.columns[ref],
                             method=method, **options)


@pytest.fixture(scope='module')
def oracle(tmp_path_factory):
    inputs, meta = {}, {}
    for name, (values, method, ref, options) in CASES.items():
        chosen = _python(name)['diagnostics']['reference_sample']
        inputs[name] = np.ascontiguousarray(values.astype(np.int64))
        meta[name] = dict(method=method, ref=None if ref is None else ref + 1,
                          py_ref=int(_frame(values).columns.get_loc(chosen)) + 1,
                          trim_lfc=options.get('trim_lfc', 0.3), trim_sum=options.get('trim_sum', 0.05),
                          do_weighting=options.get('do_weighting', True),
                          a_cutoff=options.get('a_cutoff', -1e10))
    inputs['cases'] = meta
    return _oracle.run_r(R_CODE, inputs=inputs, packages={'edgeR': '5.0.0'},
                         workdir=tmp_path_factory.mktemp('tmm_oracle'))


@pytest.mark.parametrize('name', list(CASES))
def test_tmm_factors_match_edger(oracle, name):
    got = _python(name)['norm_factors'].to_numpy()
    _oracle.compare(f'{name} norm.factors', got, oracle.outputs[name], rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize('name', [n for n, case in CASES.items() if case[2] is None])
def test_automatic_reference_matches_edger(oracle, name):
    # R with refColumn = scTidy's automatic choice reproduces R's automatic factors bitwise.
    _oracle.compare(f'{name} refColumn', _oracle.to_float(oracle.outputs[f'{name}__py_ref']),
                    oracle.outputs[name], exact=True)


def test_cases_cover_singleton_pairing_and_reference_rules():
    policies = {name: _python(name)['diagnostics'] for name in CASES}
    paired = sum(row['paired_singletons'] for row in policies['singletons7_TMMwsp_auto']['samples'])
    assert paired > 0
    assert policies['zero_quartile_TMM_auto']['reference_policy'] == 'auto_sqrt_sum'
    assert policies['nb1_TMM_auto']['reference_policy'] == 'auto_upper_quartile'
    assert policies['nb1_TMMwsp_auto']['reference_policy'] == 'auto_sqrt_sum'
    assert policies['nb1_TMM_ref4']['reference_policy'] == 'explicit'


def test_oracle_versions(oracle):
    assert oracle.versions['edgeR'] == '5.0.0'
    assert oracle.versions['R'] == '4.6.2'
