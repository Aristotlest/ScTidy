import numpy as np
import pandas as pd
import pytest
from sctidy.trajectory.monocle2_branch_metrics import (
    calculate_monocle2_abcs,
    calculate_monocle2_ilrs,
    detect_monocle2_bifurcation_points,
    _basis_predict,
)
from sctidy.trajectory.monocle2_smooth import NaturalSplineBasis


def curves(times=(2., 3., 5.), a=(1., 4., 2.), b=(2., 1., 2.)):
    return pd.DataFrame([dict(gene_id='g', group=branch, Pseudotime=t, fitted_mean=v)
        for branch, vals in [('A', a), ('B', b)] for t, v in zip(times, vals)])


def test_signed_trapezoid_and_swap():
    p = curves()
    # delta=[-1,3,0], widths=[1,2]: signed=1+3=4; abs=2+3=5
    r = calculate_monocle2_abcs(p, grid=[2., 3., 5.])
    assert r.loc['g', 'signed_abc'] == 4
    assert r.loc['g', 'absolute_abc'] == 5
    s = calculate_monocle2_abcs(p, grid=[2., 3., 5.], branches=['B', 'A'])
    assert s.loc['g', 'signed_abc'] == -4
    assert s.loc['g', 'absolute_abc'] == 5
    assert r.loc['g', 'branch_a'] == 'A'


def test_ilr_raw_clipped_normalization_swap():
    p = curves(a=(0, 31, 0), b=(0, 0, 31))
    r = calculate_monocle2_ilrs(p, grid=[2., 3., 5.], limit=2)
    np.testing.assert_allclose(r['raw_ilr'], [[0, 5, -5]])
    np.testing.assert_allclose(r['clipped_ilr'], [[0, 2, -2]])
    s = calculate_monocle2_ilrs(p, grid=[2., 3., 5.], branches=['B', 'A'], limit=2)
    np.testing.assert_allclose(s['raw_ilr'], -r['raw_ilr'])
    assert r['normalized_ilr'].iloc[0, 1] == pytest.approx(2/np.log2(311))
    zero = calculate_monocle2_ilrs(curves(a=(0, 0, 0), b=(0, 0, 0)))
    assert zero['normalized_ilr'].isna().all().all()
    assert zero['normalized_divergence'].isna().all().all()
    assert (zero['raw_ilr'] == 0).all().all()


def test_asymmetric_common_grid_no_positional_subtraction():
    p = pd.DataFrame(dict(gene_id=['g']*6, group=['A']*3+['B']*3,
        Pseudotime=[1., 3., 5., 2., 4., 8.], fitted_mean=[1., 3., 5., 2., 4., 8.]))
    r = calculate_monocle2_ilrs(p, n_grid_points=7)
    np.testing.assert_allclose(r['raw_ilr'], 0)
    np.testing.assert_allclose(r['branch_a'].columns, np.linspace(2, 5, 7))
    with pytest.raises(ValueError):
        calculate_monocle2_ilrs(p, grid=[1., 3.])
    with pytest.raises(ValueError):
        calculate_monocle2_ilrs(p, mode='reference')


def test_na_stays_na_and_after_anchor_uses_pt():
    p = curves(a=(1, np.nan, 2))
    r = calculate_monocle2_ilrs(p, grid=[2., 3., 5.])
    assert np.isnan(r['raw_ilr'].iloc[0, 1])
    assert np.isnan(calculate_monocle2_abcs(p, grid=[2., 3., 5.]).signed_abc.iloc[0])
    r = calculate_monocle2_ilrs(curves(), grid=[2., 3., 5.],
        output_type='after_bifurcation', ancestor_anchor=3.5)
    assert list(r['raw_ilr'].columns) == [5.]


@pytest.mark.parametrize('cross', [True, False])
def test_peak_zero_threshold_semantics(cross):
    # Last zero interval BEFORE the global peak, not the first threshold episode.
    t = [0., 2., 4., 6., 8., 10., 12.]
    x = pd.DataFrame([[0, .5, -.2, 0, .05, .3, .9]], index=['g'], columns=t)
    r = detect_monocle2_bifurcation_points(x, threshold=.1, return_cross_point=cross)
    assert r.Pseudotime.iloc[0] == (6 if cross else 10)
    assert r.direction.iloc[0] == 1
    s = detect_monocle2_bifurcation_points(-x, threshold=.1, return_cross_point=cross)
    assert s.Pseudotime.iloc[0] == r.Pseudotime.iloc[0]
    assert s.direction.iloc[0] == -1


def test_ties_never_crossing_zero_na_and_detect_all():
    x = pd.DataFrame([[0, .2, .2, -.1], [1, 2, 3, 4], [0, 0, 0, 0],
        [np.nan]*4, [0, np.nan, 1, 2], [0, .02, .03, .05], [0, .1, .1, .1]],
        index=['tie', 'never', 'zero', 'missing', 'partial', 'below', 'equal'], columns=[0., 3., 8., 12.])
    r = detect_monocle2_bifurcation_points(x)
    assert r.loc['tie', 'tied_peak']
    assert r.loc['tie', 'peak_time'] == 3
    assert r.loc['tie', 'Pseudotime'] == 0
    assert r.loc[['never', 'zero', 'missing', 'partial'], 'Pseudotime'].isna().all()
    r = detect_monocle2_bifurcation_points(x, return_cross_point=False)
    assert r.loc['below', 'Pseudotime'] == 12
    assert np.isnan(r.loc['equal', 'Pseudotime'])
    r = detect_monocle2_bifurcation_points(x, return_cross_point=False, detect_all=False)
    assert np.isnan(r.loc['below', 'Pseudotime'])


def test_frozen_basis_explicit_linear_extrapolation():
    basis = NaturalSplineBasis(np.linspace(2, 10, 40))
    p = basis.parameters()
    np.testing.assert_allclose(_basis_predict(p, np.array([2., 5., 10.])), basis.transform([2., 5., 10.]))
    outside = _basis_predict(p, np.array([0., 1., 2.]), True)
    np.testing.assert_allclose(outside[0]-outside[1], outside[1]-outside[2], atol=1e-14)
    with pytest.raises(ValueError):
        basis.transform([0.])
    with pytest.raises(ValueError):
        _basis_predict(p, np.array([0.]))


def test_real_nb_details_reference_scale_and_reuse():
    from sctidy.trajectory.monocle2_smooth import compare_monocle2_smooth_groups
    t = np.r_[np.linspace(2, 8, 30), np.linspace(2, 12, 30)]
    cells = [f'c{i}' for i in range(len(t))]
    m = pd.DataFrame({'Pseudotime': t, 'group': ['A']*30+['B']*30}, index=cells)
    x = pd.DataFrame([np.rint(np.exp(.1*t)*(1+np.r_[np.ones(30), np.full(30, 2)])), np.zeros(60)],
                     index=['g', 'zero'], columns=cells)
    d = compare_monocle2_smooth_groups(x, m, groupby='group',
        size_factors=pd.Series(1., index=cells), dispersion_function=lambda mean:.1)
    observed = calculate_monocle2_ilrs(d, n_grid_points=20)
    assert observed['branch_a'].columns.min() == 2
    assert observed['branch_a'].columns.max() == 8
    r = calculate_monocle2_abcs(d, mode='reference', n_grid_points=50)
    assert r.attrs['diagnostics']['prediction_range'] == [0., 12.]
    assert r.attrs['diagnostics']['extrapolated_ranges'][1]['below']
    assert r.attrs['diagnostics']['extrapolated_ranges'][0]['above']
    assert r.loc['g', 'signed_abc_unrounded'] == pytest.approx(r.loc['g', 'signed_abc_pt_units']*100/12)
    swapped = calculate_monocle2_abcs(d, mode='reference', n_grid_points=50, branches=['B','A'])
    assert swapped.loc['g', 'signed_abc'] == -r.loc['g', 'signed_abc']
    assert swapped.loc['g', 'absolute_abc'] == pytest.approx(r.loc['g', 'absolute_abc'])
    assert r.loc['zero', 'signed_abc'] == 0
    assert d['diagnostics']['extrapolation'] is False


def test_missing_fit_gene_not_silently_dropped():
    from sctidy.trajectory.monocle2_smooth import compare_monocle2_smooth_groups
    t = np.tile(np.linspace(2, 10, 20), 2)
    c = [f'c{i}' for i in range(len(t))]
    x = pd.DataFrame([np.rint(3+t)], index=['bad'], columns=c)
    d = compare_monocle2_smooth_groups(x, pd.DataFrame({'Pseudotime':t,'group':['A']*20+['B']*20},index=c),
        groupby='group',size_factors=pd.Series(1.,index=c),dispersion_function=lambda mean:0.)
    r = calculate_monocle2_abcs(d)
    assert list(r.index) == ['bad'] and np.isnan(r.signed_abc.iloc[0])
    ilr = calculate_monocle2_ilrs(d)
    assert ilr['raw_ilr'].isna().all().all()
    assert ilr['diagnostics']['failed_genes']['bad'] == 'fit_unavailable'


@pytest.mark.parametrize('kwargs', [{'threshold': -1}, {'threshold': True},
    {'detect_all': 1}, {'return_cross_point': 'yes'}])
def test_detection_parameter_validation(kwargs):
    with pytest.raises(ValueError):
        detect_monocle2_bifurcation_points(pd.DataFrame([[0,1]], columns=[0.,1.]), **kwargs)


@pytest.mark.parametrize('kwargs', [{'n_grid_points': True}, {'n_grid_points': 1}, {'limit': 0},
    {'limit': np.inf}, {'grid': [3, 2]}, {'branches': ['A', 'C']}])
def test_validation(kwargs):
    with pytest.raises(ValueError):
        calculate_monocle2_ilrs(curves(), **kwargs)
