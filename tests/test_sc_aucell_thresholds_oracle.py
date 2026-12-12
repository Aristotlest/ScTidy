"""sc_aucell_thresholds vs AUCell 1.36.0 AUCell_exploreThresholds (mixtools 2.0.0.1, R 4.6.2).

Fixture: benchmarks/aucell_thresholds (exporter.R, set.seed before each call).
"""
import json
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import pytest

from sctidy.annotation import aucell_thresholds as aut
from sctidy.pp.cell_cycle import _RRandom

FIX = Path(__file__).resolve().parents[1] / 'tests' / 'fixtures' / 'aucell_thresholds' / 'fixture'
CASES = {'large': 123, 'small': 42, 'mid': 7}


def _auc(case):
    if not (FIX / f'auc_{case}.tsv').exists():
        pytest.skip('AUCell threshold fixture not generated (needs the reference R)')
    return pd.read_csv(FIX / f'auc_{case}.tsv', sep='\t', index_col=0,
                       float_precision='round_trip').T


@pytest.mark.parametrize('case', list(CASES))
def test_explore_thresholds_matches_aucell(case):
    auc = _auc(case)
    with pytest.warns(UserWarning, match='allzero'):
        res = aut.explore_aucell_thresholds(auc, random_seed=CASES[case])
    sel = pd.read_csv(FIX / f'selected_{case}.tsv', sep='\t', index_col=0, keep_default_na=False)
    got = res['selected']
    assert list(got.index) == list(auc.columns)
    assert np.isnan(got.loc['allzero', 'threshold'])
    got = got.loc[sel.index]
    assert got['method'].fillna('').tolist() == sel['method'].tolist()
    assert got['comment'].tolist() == sel['comment'].tolist()
    np.testing.assert_allclose(got['threshold'], sel['selected'].astype(float), rtol=1e-10)
    cand = pd.read_csv(FIX / f'candidates_{case}.tsv', sep='\t')
    gc = res['candidates']
    assert gc['regulon'].tolist() == cand['regulon'].tolist()
    assert gc['method'].tolist() == cand['method'].tolist()
    assert gc['n_cells'].astype(int).tolist() == cand['n_cells'].tolist()
    np.testing.assert_allclose(gc['threshold'].astype(float), cand['threshold'], rtol=1e-10)


@pytest.mark.parametrize('case', list(CASES))
def test_rng_stream_consumption_matches_r(case):
    auc = _auc(case)
    rng = _RRandom(CASES[case])
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        for col in auc.columns:
            values = auc[col].to_numpy(float)
            if values.sum() > 0:
                aut._assign_threshold(col, values, rng, 0.01, 0.25, 2.0)
    after = np.loadtxt(FIX / f'after_{case}.txt')
    np.testing.assert_array_equal([rng.unif_rand() for _ in range(3)], after)


def test_components_match_r():
    if not (FIX / 'components.json').exists():
        pytest.skip('fixture not generated')
    comp = json.loads((FIX / 'components.json').read_text())
    rng = _RRandom(99)
    np.testing.assert_array_equal([aut._exp_rand(rng) for _ in range(2000)],
                                  np.loadtxt(FIX / 'rexp_seed99.txt'))
    x = _auc('large')['bimodal'].to_numpy(float)
    gx, gy = aut._density(x, 2.0)
    np.testing.assert_array_equal(gx, np.loadtxt(FIX / 'density_bimodal_x.txt'))
    np.testing.assert_allclose(gy, np.loadtxt(FIX / 'density_bimodal_y.txt'), rtol=1e-12,
                               atol=1e-12 * gy.max())
    np.testing.assert_array_equal(np.arange(101) * 0.01, [float(b) for b in comp['hist_breaks']])
    rng = _RRandom(3)
    for em in comp['em']:
        fit = aut._fit(np.sort(x), em['k'], rng)
        assert (fit['n_iter'], fit['restarts']) == (em['n_iter'], em['restarts'])
        for key, ref in (('mu', 'mu'), ('sigma', 'sigma'), ('lam', 'lambda')):
            np.testing.assert_allclose(fit[key], np.array(em[ref], float), rtol=1e-10)


def test_input_contract():
    auc = pd.DataFrame({'A': [0.1, 0.2, 0.3], 'B': [0.0, 0.0, 0.0]}, index=['c1', 'c2', 'c3'])
    with pytest.raises(TypeError):
        aut.explore_aucell_thresholds(auc.to_numpy())
    with pytest.raises(ValueError, match='nonnegative'):
        aut.explore_aucell_thresholds(auc.assign(A=[-1.0, 0.2, 0.3]))
    with pytest.raises(ValueError, match='seed'):
        aut.explore_aucell_thresholds(auc, random_seed=1.5)
    with pytest.raises(ValueError, match='threshold_p_value'):
        aut.explore_aucell_thresholds(auc, threshold_p_value=0)
    dup = auc.copy()
    dup.columns = ['A', 'A']
    with pytest.raises(ValueError, match='regulon labels'):
        aut.explore_aucell_thresholds(dup)
