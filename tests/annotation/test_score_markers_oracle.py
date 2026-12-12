"""R oracle for sc_markers.score_markers (scran 1.42.0 / scuttle 1.24.0 scoreMarkers defaults, R 4.6.2).

Fixtures: benchmarks/score_markers/exporter.R (synthetic log-normalized data).
"""
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from sctidy.annotation.markers import score_markers, _SCORE_EFFECT_PUBLIC

FIX = Path(__file__).resolve().parents[2] / 'tests' / 'fixtures' / 'score_markers' / 'fixture'


def _read(name):
    return pd.read_csv(FIX / name, sep='\t', float_precision='round_trip', keep_default_na=False,
                       na_values=['NA'])


def _adata(case, dense=False):
    x = _read(f'{case}_x.tsv').set_index('gene')
    groups = _read(f'{case}_groups.tsv')
    levels = (FIX / f'{case}_levels.txt').read_text().split()
    values = x.to_numpy().T
    obs = pd.DataFrame({'g': pd.Categorical(groups['group'], categories=levels)},
                       index=groups['cell'].astype(str).to_numpy())
    return ad.AnnData(values if dense else sparse.csr_matrix(values), obs=obs,
                      var=pd.DataFrame(index=x.index.astype(str)))


_SCRAN_NAMES = {f'{stat}_{new}': f'{stat}.{old}' for old, new in _SCORE_EFFECT_PUBLIC.items()
                for stat in ('mean', 'min', 'median', 'max', 'rank')}
_SCRAN_NAMES.update({f'{side}_{what}': f'{side}.{what}' for side in ('self', 'other')
                     for what in ('average', 'detected')})


def _check(table, ref):
    # Compare under scran's own column names: map scTidy names back.
    table = table.rename(columns=_SCRAN_NAMES)
    assert list(table.columns) == list(ref.columns)
    assert list(table.index) == list(ref.index)
    for col in ref.columns:
        got, want = table[col].to_numpy(float), ref[col].to_numpy(float)
        np.testing.assert_array_equal(np.isnan(got), np.isnan(want))
        if col.startswith('rank.'):
            np.testing.assert_array_equal(got, want)
        else:
            finite = np.isfinite(want)
            np.testing.assert_array_equal(got[~finite & ~np.isnan(want)], want[~finite & ~np.isnan(want)])
            np.testing.assert_allclose(got[finite], want[finite], rtol=1e-12, atol=1e-300)


@pytest.mark.parametrize('case', ['main', 'tiny'])
def test_matches_scran_score_markers(case):
    a = _adata(case)
    before = a.X.copy()
    got = score_markers(a, source='X', groupby='g')
    assert list(got) == (FIX / f'{case}_names.txt').read_text().split()
    for group, table in got.items():
        _check(table, _read(f'{case}_{group}.tsv').set_index('gene'))
        assert table.attrs['group'] == group
    assert (a.X != before).nnz == 0


def test_dense_input_and_string_labels():
    sparse_result = score_markers(_adata('tiny'), source='X', groupby='g')
    dense = _adata('tiny', dense=True)
    dense.obs['g'] = dense.obs['g'].astype(str)
    dense_result = score_markers(dense, source='X', groupby='g')
    assert list(dense_result) == sorted(sparse_result)
    for group in sparse_result:
        pd.testing.assert_frame_equal(dense_result[group], sparse_result[group], check_exact=False,
                                      rtol=1e-14)


def test_features_subset_ranks_within_subset():
    a = _adata('main')
    full = score_markers(a, source='X', groupby='g')
    subset = list(a.var_names[10:40])
    part = score_markers(a, source='X', groupby='g', features=subset)
    for group, table in part.items():
        assert list(table.index) == subset
        np.testing.assert_allclose(table['mean_auc'], full[group].loc[subset, 'mean_auc'], rtol=0)
        assert table['rank_auc'].max() <= len(subset)


def test_input_contract():
    a = _adata('tiny')
    with pytest.raises(ValueError, match='groupby'):
        score_markers(a, source='X', groupby='missing')
    one = a.copy()
    one.obs['g'] = 'same'
    with pytest.raises(ValueError, match='at least two groups'):
        score_markers(one, source='X', groupby='g')
    with pytest.raises(ValueError, match='features'):
        score_markers(a, source='X', groupby='g', features=['nope'])
    neg = a.copy()
    neg.X = neg.X.toarray() - 1
    with pytest.raises(ValueError):
        score_markers(neg, source='X', groupby='g')
