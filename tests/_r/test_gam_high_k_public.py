"""Public high-k fits stay close to the existing R mgcv oracle."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sctidy._r.gam_cs import fit_cs


ORACLE = Path(__file__).resolve().parents[2] / 'tests/fixtures/gam/run-20261112-k-range/oracle'
INPUT = pd.read_csv(ORACLE / 'input.csv', float_precision='round_trip')
GRID = pd.read_csv(ORACLE / 'grid.csv', float_precision='round_trip')
REFERENCE = pd.read_csv(ORACLE / 'reference.csv', float_precision='round_trip')
CASES = sorted(INPUT.loc[INPUT['k'].between(31, 99), 'id'].unique())


def test_high_k_oracle_coverage():
    assert len(CASES) == 36
    assert set(CASES) <= set(REFERENCE['id'])


@pytest.mark.parametrize('cid', CASES)
def test_public_high_k_matches_r_approximately(cid):
    data = INPUT[INPUT['id'] == cid]
    grid = GRID[GRID['id'] == cid]
    reference = REFERENCE[REFERENCE['id'] == cid]
    row = reference.iloc[0]
    y = data['y'].to_numpy(float)
    _, model = fit_cs(data['x'].to_numpy(float), y, k=int(data['k'].iloc[0]))
    prediction, _, _ = model.predict(None, pd.DataFrame({'x': grid['x'].to_numpy(float)}), ci=False)
    assert model.mp == int(row.mp)
    assert np.max(np.abs(prediction - reference['fit'].to_numpy(float))) / np.std(y) <= 2e-3
    assert abs(model.edf - float(row.edf)) <= 5e-2


def test_public_k100_rejected():
    x = np.linspace(0, 1, 160)
    with pytest.raises(ValueError, match='3 through 99'):
        fit_cs(x, np.sin(6 * x), k=100)
