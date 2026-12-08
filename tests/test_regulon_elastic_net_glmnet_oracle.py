'''Oracle tests for select_pyscenic_elastic_net(backend='glmnet') against the R
function in r_scripts (glmnet 5.2 cv.glmnet, R 4.6.2; fixture regenerated
2026-11-30, values identical to the earlier glmnet 4.1.10 / R 4.4.3 fixture). End to end: the same seed must
give R's exact sample-grouped fold ids (ported R set.seed stream), then the
tuning results and selections are compared.
Fixtures: benchmarks/regulon_elastic_net/exporter.R.
'''
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sctidy import sc_regulon_elastic_net as en

FIX = Path(__file__).resolve().parents[1] / 'tests' / 'fixtures' / 'regulon_elastic_net' / 'fixture'
PROV = json.loads((FIX / 'provenance.json').read_text())
CASES = {'balanced_1se': ('1se', True), 'unbalanced_min': ('min', False)}


def _data():
    d = pd.read_csv(FIX / 'data.tsv', sep='\t', index_col='cell', float_precision='round_trip')
    # R fixture column orig.ident is the scTidy sample_id column.
    meta = d[['celltype', 'orig.ident']].rename(columns={'orig.ident': 'sample_id'})
    auc = d.drop(columns=['celltype', 'orig.ident'])
    return auc, meta


def _read(name, kind):
    return pd.read_csv(FIX / f'{name}_{kind}.tsv', sep='\t', float_precision='round_trip')


def _run(name, auc=None, meta=None, **kw):
    if auc is None:
        auc, meta = _data()
    rule, balance = CASES[name]
    return en.select_pyscenic_elastic_net(auc, meta, alpha=0.5, n_folds=3, n_repeats=3,
        selection_rule=rule, class_balance=balance, backend='glmnet',
        random_seed=PROV['cases'][name]['seed'], **kw)


@pytest.mark.parametrize('name', list(CASES))
def test_glmnet_backend_matches_r_end_to_end(name):
    out = _run(name)
    keys = ['enet_targetgroup', 'enet_repeat', 'enet_cell_id']
    folds = out['fold_assignments'].merge(_read(name, 'folds'), on=keys, suffixes=('', '_r'))
    assert len(folds) == len(out['fold_assignments']) == 9 * 180
    assert (folds.enet_fold == folds.enet_fold_r).all()
    assert (folds.enet_sample_id == folds.enet_sample_id_r).all()

    cv_r = _read(name, 'cv')
    cv = out['cv_summary']
    assert cv.enet_reason.isna().all()
    assert cv[['cell_group', 'enet_repeat']].astype(str).values.tolist() == \
        cv_r[['cell_group', 'enet_repeat']].astype(str).values.tolist()
    # The data-derived lambda path is deterministic; the chosen lambda is exact.
    assert np.allclose(cv.enet_lambda, cv_r.enet_lambda, rtol=1e-10, atol=0)
    assert np.abs(cv.enet_deviance - cv_r.enet_deviance).max() < 2e-3
    assert np.abs(cv.enet_deviance_sd - cv_r.enet_deviance_sd).max() < 2e-3

    rc_r = _read(name, 'repeat_coef')
    rc = out['repeat_coefficients'].merge(rc_r, on=['cell_group', 'enet_repeat', 'regulon'],
                                          suffixes=('', '_r'))
    assert len(rc) == len(rc_r) == len(out['repeat_coefficients'])
    scale = max(1.0, rc.enet_coef_r.abs().max())
    assert np.abs(rc.enet_coef - rc.enet_coef_r).max() < 1e-3 * scale
    assert ((rc.enet_coef != 0) == (rc.enet_coef_r != 0)).all()

    df_r = _read(name, 'df')
    df = out['df'].astype({'cell_group': str}).merge(df_r, on=['regulon', 'cell_group'],
                                                     suffixes=('', '_r'))
    assert len(df) == len(df_r) == len(out['df'])
    assert (df.enet_selected == df.enet_selected_r).all()
    assert (df.enet_direction == df.enet_direction_r).all()
    assert (df.enet_constant == df.enet_constant_r).all()
    assert np.allclose(df.enet_selection_frequency, df.enet_selection_frequency_r)
    assert out['regulon_names'] == list(pd.unique(df.loc[df.enet_selected, 'regulon']))
    assert out['settings']['backend'] == 'glmnet'
    assert PROV['glmnet'] == '5.2'
    assert int(df.enet_selected.sum()) == PROV['cases'][name]['n_selected']


def test_glmnet_cv_path_is_complete():
    out = _run('balanced_1se')
    path = out['cv_path']
    assert list(path.columns) == en._PATH_GLMNET
    assert set(path.enet_fold) == {1, 2, 3}
    assert path.groupby(['cell_group', 'enet_repeat']).ngroups == 9


def test_glmnet_folds_follow_auc_order_like_r_and_ignore_metadata_order():
    auc, meta = _data()
    a = _run('balanced_1se', auc, meta)
    b = _run('balanced_1se', auc, meta.iloc[::-1])
    pd.testing.assert_frame_equal(a['fold_assignments'], b['fold_assignments'])
    pd.testing.assert_frame_equal(a['cv_summary'], b['cv_summary'])
    per_sample = a['fold_assignments'].groupby(
        ['enet_targetgroup', 'enet_repeat', 'enet_sample_id']).enet_fold.nunique()
    assert (per_sample == 1).all()
    # Categorical levels set the group (and RNG consumption) order, as R factors do.
    cat = meta.assign(celltype=pd.Categorical(meta.celltype, categories=['G3', 'G2', 'G1']))
    c = _run('balanced_1se', auc, cat)
    assert c['cv_summary'].cell_group.astype(str).tolist()[::3] == ['G3', 'G2', 'G1']


def test_glmnet_backend_rejects_sklearn_only_args_and_reports_insufficient_features():
    auc, meta = _data()
    for kw in (dict(cs=(1., 2.)), dict(max_iter=10), dict(tol=1e-3)):
        with pytest.raises(ValueError, match='sklearn-only'):
            en.select_pyscenic_elastic_net(auc, meta, backend='glmnet', **kw)
    with pytest.raises(ValueError, match='backend must be'):
        en.select_pyscenic_elastic_net(auc, meta, backend='glmnet_r')
    with pytest.raises(ValueError, match='2\\*\\*31'):
        en.select_pyscenic_elastic_net(auc, meta, backend='glmnet', random_seed=2**31)
    one = en.select_pyscenic_elastic_net(auc[['Reg01', 'Const']], meta, backend='glmnet')
    assert set(one['cv_summary'].enet_reason) == {'insufficient_nonconstant_features'}
    assert not one['df'].enet_selected.any()
    assert one['fold_assignments'].empty
