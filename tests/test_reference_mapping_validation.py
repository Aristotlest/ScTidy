"""Synthetic donor partitions; empirical rules are not probability calibration."""
import copy

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from sctidy.annotation import reference_mapping_validation as v


def data():
    rows, donors, labels, ids = [], [], [], []
    for j, donor in enumerate(['t0', 't1', 'c0', 'c1', 'e0', 'e1']):
        for label, center in [(0, 1.), (1, 10.), (2, 30.)]:
            for i in range(2):
                rows.append([center + i*.2 + j*.01, 0.])
                donors.append(donor); labels.append(label); ids.append(f'{donor}_{label}_{i}')
    return ad.AnnData(sparse.csr_matrix(rows),
                      obs=pd.DataFrame({'donor': donors,
                                        'label': pd.Categorical(labels, categories=[2, 0, 1, 7], ordered=True)},
                                       index=ids), var=pd.DataFrame(index=['g0', 'g1']))


def args():
    return dict(donor_column='donor', label_column='label', genes=['g0', 'g1'], source='X',
                expression_scale='log_normalized', n_components=1, k=1, random_seed=8,
                max_dense_bytes=2**24, train_donors=['t0', 't1'],
                calibration_donors=['c0', 'c1'], evaluation_donors=['e0', 'e1'],
                thresholds=[dict(min_support=None, max_distance=None),
                            dict(min_support=1., max_distance=1.)], max_empirical_error=0.,
                withheld_label=2)


def run(a=None, **kwargs):
    options = args(); options.update(kwargs)
    return v.evaluate_reference_mapping(data() if a is None else a, **options)


def test_real_end_to_end_donor_spy_and_perturbation(monkeypatch):
    a = data(); before = a.copy(); rng = copy.deepcopy(np.random.get_state())
    fits = []; bases = []
    original = v.fit_reference_mapping
    def spy(ref, **kw):
        fits.append(ref.obs_names.tolist())
        assert set(ref.obs.donor) == {'t0', 't1'}
        assert not (ref.obs.label == 2).any()
        m = original(ref, **kw); bases.append(m['components'].copy())
        assert 'X' not in m
        return m
    monkeypatch.setattr(v, 'fit_reference_mapping', spy)
    result = run(a)
    assert len(fits) == 1
    assert result['rule']['threshold_id'] == 1
    p = result['predictions']
    assert p.index.tolist() == a.obs_names[a.obs.donor.isin(['e0', 'e1'])].tolist()
    assert p.candidate_label.cat.categories.tolist() == [2, 0, 1, 7]
    assert p.loc[p.is_unknown, 'candidate_label'].notna().all()
    assert not p.loc[p.is_unknown, 'accepted'].any()
    assert p.loc[p.is_unknown, 'reason'].eq('max_distance').all()
    assert p.loc[p.is_unknown, 'predicted_label'].isna().all()
    assert p.loc[~p.is_unknown, 'predicted_label'].tolist() == [0, 0, 1, 1]*2
    assert result['per_donor'].coverage.tolist() == [2/3]*2
    assert result['per_donor'].selective_accuracy.tolist() == [1., 1.]
    assert result['per_donor'].unknown_rejection_rate.tolist() == [1., 1.]
    assert result['per_class'].label.tolist() == [0, 1, 2]
    assert result['per_class'].set_index('label').loc[2, 'n_accepted'] == 0
    assert pd.isna(result['per_class'].set_index('label').loc[2, 'selective_accuracy'])
    assert result['confusion'].n_cells.sum() == len(p)
    perturbed = a.copy(); x = perturbed.X.toarray()
    x[perturbed.obs.donor.isin(['e0', 'e1']), 0] += 100
    perturbed.X = sparse.csr_matrix(x)
    other = run(perturbed)
    assert result['rule'] == other['rule']
    pd.testing.assert_frame_equal(result['threshold_family'], other['threshold_family'])
    pd.testing.assert_frame_equal(result['calibration_predictions'], other['calibration_predictions'])
    np.testing.assert_array_equal(bases[0], bases[1])
    pd.testing.assert_frame_equal(a.obs, before.obs)
    np.testing.assert_array_equal(a.X.toarray(), before.X.toarray())
    assert a.uns == before.uns
    now = np.random.get_state()
    assert now[0] == rng[0] and now[2:] == rng[2:]
    np.testing.assert_array_equal(now[1], rng[1])


def hand():
    return pd.DataFrame(dict(candidate_label=pd.array([0, 1, 1, 0], dtype='Int64'),
                             predicted_label=pd.array([0, 1, 1, 0], dtype='Int64'),
                             accepted=[True]*4, support=[1., .8, .6, .5],
                             margin=[1., .6, .2, 0.], nearest_distance=[0., 1., 2., 3.],
                             reason=['accepted']*4, donor=['a', 'a', 'b', 'b'],
                             truth=[0, 0, 1, 2], is_unknown=[False, False, False, True],
                             unseen_in_training=[False, False, False, True]),
                        index=pd.Index(['x0', 'x1', 'x2', 'x3'], name='cell'))


def test_hand_metrics_threshold_family_and_na():
    h = hand()
    family = [dict(min_support=None, max_distance=None),
              dict(min_support=.9, max_distance=None),
              dict(min_support=.9, max_distance=None)]
    rule, table = v._select(h, family, 0.)
    assert table.n_accepted.tolist() == [3, 1, 1]
    assert table.n_errors_accepted.tolist() == [1, 0, 0]
    assert table.feasible.tolist() == [False, True, True]
    assert rule['threshold_id'] == 1
    assert table.macro_donor_coverage.tolist() == [.75, .25, .25]
    applied = v.apply_reference_mapping_rule(h, rule=rule)
    pd.testing.assert_series_equal(applied.candidate_label, h.candidate_label)
    assert applied.predicted_label.iloc[0] == 0
    assert applied.reason.tolist() == ['accepted', 'low_support', 'low_support', 'vote_tie']
    metrics = v.summarize_reference_mapping(applied)
    d = metrics['per_donor'].set_index('donor')
    assert d.loc['a', 'coverage'] == .5 and d.loc['b', 'coverage'] == 0
    assert pd.isna(d.loc['b', 'selective_accuracy'])
    assert pd.isna(d.loc['a', 'unknown_rejection_rate'])
    m = metrics['macro_donor'].set_index('metric')
    assert m.loc['coverage', 'value'] == .25
    assert m.loc['selective_accuracy', 'n_donors_defined'] == 1
    assert metrics['confusion'].n_cells.sum() == 4


def test_infeasible_rule_and_unseen_not_low_support():
    result = run(thresholds=[dict(min_support=1., max_distance=0.)])
    assert result['rule']['status'] == 'infeasible'
    assert result['rule']['parameters'] is None
    assert result['predictions'].accepted.isna().all()
    assert result['predictions'].reason.eq('calibration_unavailable').all()
    assert result['per_donor'].empty
    assert result['folds'].status.eq('calibration_infeasible').all()
    with pytest.raises(ValueError, match='unavailable'):
        v.apply_reference_mapping_rule(hand(), rule=result['rule'])
    a = data(); a.obs['label'] = a.obs.label.astype(int)
    a.obs.loc[a.obs.donor.isin(['e0', 'e1']) & a.obs.label.eq(2), 'label'] = 3
    r = run(a, withheld_label=None,
            thresholds=[dict(min_support=None, max_distance=None)])
    unseen = r['predictions'].query('truth == 3')
    assert unseen.truth_status.eq('unseen_in_training').all()
    assert not unseen.is_unknown.any()
    assert unseen.reason.eq('accepted').all()
    assert r['per_donor'].selective_accuracy.eq(2/3).all()


@pytest.mark.parametrize('options,match', [
    ({'calibration_donors': ['t0']}, 'overlap'),
    ({'evaluation_donors': ['absent']}, 'exactly cover'),
    ({'train_donors': ['t0', 't0']}, 'unique'),
    ({'k': 100}, 'k exceeds'), ({'k': True}, 'integer'),
    ({'n_components': 3}, 'dimensions'), ({'n_components': 2}, 'degenerate'),
    ({'max_empirical_error': None}, 'explicit'),
    ({'max_empirical_error': -1}, 'max_empirical_error'),
    ({'thresholds': []}, 'thresholds'),
    ({'genes': ['g0', 'g0']}, 'unique'),
    ({'genes': ['missing']}, 'missing')])
def test_invalid_parameters(options, match):
    with pytest.raises(ValueError, match=match):
        run(**options)


def test_withholding_leaves_one_class_and_no_accepted_calibration_support():
    a = data(); a.obs['label'] = a.obs.label.astype(int).replace({2: 0})
    with pytest.raises(ValueError, match='two training classes'):
        run(a, withheld_label=1)
    h = hand(); h['margin'] = 0.; h['support'] = .5
    rule, family = v._select(h, [dict(min_support=None, max_distance=None)], 1.)
    assert rule['status'] == 'infeasible'
    assert family.n_accepted.iloc[0] == 0
    assert pd.isna(family.empirical_error.iloc[0])


def test_axes_na_columns_confounding_preflight(monkeypatch):
    for key in ['donor', 'label']:
        a = data(); a.obs.loc[a.obs_names[0], key] = None
        with pytest.raises(ValueError, match='NA donor/truth'):
            run(a)
    a = data(); a.obs_names = ['same']*a.n_obs
    with pytest.raises(ValueError, match='unique'):
        run(a)
    a = data(); a.obs.index = pd.Index([None] + a.obs_names[1:].tolist())
    with pytest.raises(ValueError):
        run(a)
    a = data(); a.obs = pd.concat([a.obs, a.obs[['label']]], axis=1)
    with pytest.raises(ValueError, match='unique|duplicate'):
        run(a)
    a = data(); a.obs['label'] = a.obs.label.astype(int)
    a.obs.loc[a.obs.donor.isin(['t0','t1']), 'label'] = 0
    with pytest.raises(ValueError, match='two training classes'):
        run(a, withheld_label=None)
    calls = []
    def forbidden(*args, **kw):
        calls.append(1); raise AssertionError('densified before guard')
    monkeypatch.setattr(sparse.csr_matrix, 'toarray', forbidden)
    with pytest.raises(ValueError, match='max_dense_bytes'):
        run(max_dense_bytes=1)
    assert not calls


def test_raw_axes_colliding_metadata_and_gene_order():
    a = data()
    for key in ['fold','truth','candidate_label','accepted','support','reason','is_unknown']:
        a.obs[key] = 'original'
    raw = ad.AnnData(sparse.hstack([a.X, sparse.csr_matrix(np.ones((a.n_obs,1)))]).tocsr(),
                     obs=a.obs.copy(), var=pd.DataFrame(index=['g0','g1','extra']))
    a.raw = raw
    baseline = run(a)
    reordered = a[:, ::-1].copy()
    reordered.obs['label'] = reordered.obs.label.astype(a.obs.label.dtype)
    result = run(reordered, source='raw', genes=['g1', 'g0'])
    pd.testing.assert_frame_equal(result['predictions'], baseline['predictions'])
    assert a.obs.support.eq('original').all()
    raw.var_names = ['g0','g1','g1']; a.raw = raw
    with pytest.raises(ValueError, match='unique'):
        run(a, source='raw')


def test_map_rule_equivalence_and_row_ties():
    from sctidy.annotation.label_prediction import fit_reference_mapping, map_query_labels
    a = data(); train = a[a.obs.donor.isin(['t0','t1']) & ~a.obs.label.eq(2)]
    model = fit_reference_mapping(train, label_column='label', source='X', genes=['g0','g1'],
                                  expression_scale='log_normalized', n_components=1)
    q = a[a.obs.donor.eq('e0')]
    kw = dict(reference_model=model, source='X', expression_scale='log_normalized', k=2)
    raw = map_query_labels(q, **kw)['predictions']
    rule = dict(status='ok', parameters=dict(min_support=.8, max_distance=1.))
    expected = map_query_labels(q, **kw, **rule['parameters'])['predictions']
    actual = v.apply_reference_mapping_rule(raw, rule=rule)
    pd.testing.assert_frame_equal(actual, expected)
    reverse = v.apply_reference_mapping_rule(raw.iloc[::-1], rule=rule)
    pd.testing.assert_frame_equal(reverse, actual.iloc[::-1])
    # Existing mapper contracts, including reference-row and class-order ties,
    # are reused rather than replaced by validation-specific neighbor code.
    tiny = ad.AnnData(np.array([[0.,0.],[2.,0.],[8.,0.],[10.,0.]]),
                      obs=pd.DataFrame({'label':[0,0,1,1]}, index=['a','b','c','d']),
                      var=pd.DataFrame(index=['g0','g1']))
    m = fit_reference_mapping(tiny,label_column='label',source='X',genes=['g0','g1'],
                              expression_scale='log_normalized',n_components=1)
    query = tiny[:1].copy(); query.X = np.array([[5.,0.]])
    raw = map_query_labels(query, reference_model=m,source='X',expression_scale='log_normalized',k=2)['predictions']
    out = v.apply_reference_mapping_rule(raw,rule=rule)
    assert out.candidate_label.iloc[0] == 0
    assert out.reason.iloc[0] == 'vote_tie'
