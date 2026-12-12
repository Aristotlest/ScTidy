import unittest

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal
from scipy.stats import spearmanr

from sctidy.core.pipeline import exec_pipeline
from sctidy.regulon.pseudotime import (
    analyze_pyscenic_pseudotime_by_sample as analyze,
    summarize_pyscenic_pseudotime as curves,
)


def fixture(ranges=None):
    ranges = ranges or [np.linspace(0, 1, 40)] * 2
    x = np.concatenate(ranges)
    m = pd.DataFrame({'celltype': 'T', 'State': 0, 'Pseudotime': x,
        'sample_id': np.concatenate([[f's{i}'] * len(v) for i, v in enumerate(ranges)])}, index=[f'c{i:04}' for i in range(len(x))])
    a = pd.DataFrame({'TF(+)': x - min(0, x.min()), 'TF(-)': x.max() - x}, index=m.index)
    return a, m


class AssociationTests(unittest.TestCase):
    def test_main_scipy_and_levels(self):
        a, m = fixture()
        state, sample = analyze(a, m), analyze(a, m, level='sample')
        self.assertTrue(state.pt_main_eligible.all())
        self.assertEqual(list(state.pt_shared_bins), [4, 4])
        self.assertEqual(list(state.pt_n_cells_valid), [80, 80])
        for reg in a:
            rows = sample[sample.regulon == reg]
            self.assertEqual(rows.pt_n_cells_valid.sum(), state[state.regulon == reg].iloc[0].pt_n_cells_valid)
            for row in rows.itertuples():
                ix = m['sample_id'] == row.sample_id
                self.assertAlmostEqual(row.pt_rho, spearmanr(m.loc[ix, 'Pseudotime'], a.loc[ix, reg]).statistic)
        self.assertTrue(state.pt_reason.isna().all())

    def test_shared_branch_live(self):
        a, m = fixture([np.linspace(0, .6, 40), np.linspace(.4, 1, 40)])
        self.assertTrue(analyze(a, m, level='sample').pt_coverage_adequate.all())
        out = analyze(a, m)
        self.assertFalse(out.pt_main_eligible.any())
        np.testing.assert_allclose(out.pt_shared_span_fraction, .2)
        self.assertTrue(out.pt_reason.str.contains('insufficient_shared_span').all())

    def test_disjoint_and_actual_bins(self):
        a, m = fixture([np.linspace(0, .49, 40), np.linspace(.51, 1, 40)])
        self.assertFalse(analyze(a, m).pt_main_eligible.any())
        a, m = fixture([np.tile([0., .3, 1.], 20), np.tile([0., .6, 1.], 20)])
        out = analyze(a, m)
        self.assertTrue(analyze(a, m, level='sample').pt_coverage_adequate.all())
        self.assertEqual(out.iloc[0].pt_shared_bins, 2)
        self.assertFalse(out.pt_main_eligible.any())

    def test_shared_bins_only_inside_intersection(self):
        a, m = fixture([np.tile([0., .26, .51, .7], 10), np.tile([.3, .49, .6, 1.], 10)])
        out = analyze(a, m, min_shared_pt_coverage=.3, min_shared_bins=2)
        self.assertEqual(out.iloc[0].pt_n_samples_adequate, 2)
        self.assertEqual(out.iloc[0].pt_shared_bins, 1)
        self.assertFalse(out.pt_main_eligible.any())

    def test_all_adequate_samples_not_best_pair(self):
        for mode in ('reverse', 'weak', 'constant'):
            with self.subTest(mode=mode):
                a, m = fixture([np.linspace(0, 1, 40)] * 3)
                ix = m['sample_id'] == 's2'
                a.loc[ix, 'TF(+)'] = np.linspace(1, 0, 40) if mode == 'reverse' else (np.linspace(-1, 1, 40) ** 2 if mode == 'weak' else 0)
                out = analyze(a, m).iloc[0]
                self.assertEqual(out.pt_n_samples_adequate, 3)
                self.assertFalse(out.pt_main_eligible)

    def test_poor_sample_and_single_exploratory(self):
        a, m = fixture([np.linspace(0, 1, 40)] * 2 + [np.zeros(40)])
        self.assertTrue(analyze(a, m).pt_main_eligible.all())
        a, m = fixture([np.linspace(0, 1, 40)])
        a[:] = 0
        out = analyze(a, m)
        self.assertTrue((out.pt_support_level == 'single_sample_exploratory').all())
        self.assertTrue(out.pt_shared_bins.isna().all())
        self.assertFalse(out.pt_main_eligible.any())

    def test_reference_missing_endpoints(self):
        a, m = fixture()
        a.loc[(m.Pseudotime < .3) | (m.Pseudotime > .7), 'TF(+)'] = np.nan
        out = analyze(a, m, level='sample')
        self.assertTrue((out.pt_reference_min == 0).all())
        self.assertTrue((out.pt_reference_max == 1).all())
        self.assertFalse(out[out.regulon == 'TF(+)'].pt_coverage_adequate.any())
        self.assertTrue(analyze(a, m).iloc[1].pt_main_eligible)

    def test_zero_na_constant_and_negative_pt(self):
        a, m = fixture([np.linspace(-1, 0, 40)] * 2)
        self.assertTrue(analyze(a, m).pt_main_eligible.all())
        for mode in ('na_auc', 'zero_auc', 'constant_pt', 'na_pt'):
            aa, mm = a.copy(), m.copy()
            if mode == 'na_auc': aa[:] = np.nan
            if mode == 'zero_auc': aa[:] = 0
            if mode == 'constant_pt': mm.Pseudotime = 0.
            if mode == 'na_pt': mm.Pseudotime = np.nan
            out = analyze(aa, mm)
            self.assertTrue(out.pt_rho_pooled.isna().all())
            self.assertFalse(out.pt_main_eligible.any())
            if mode in ('constant_pt', 'na_pt'):
                self.assertTrue(analyze(aa, mm, level='sample').pt_covered_bins.isna().all())

    def test_boundary_counts_and_parameters(self):
        for n in (19, 20):
            a, m = fixture([np.linspace(0, 1, n)] * 2)
            self.assertEqual(bool(analyze(a, m).iloc[0].pt_main_eligible), n == 20)
        a, m = fixture([np.tile([0., .25, .5, .75, 1.], 4)] * 2)
        self.assertTrue(analyze(a, m, min_abs_rho=1, min_pt_coverage=1, min_shared_pt_coverage=1, min_covered_bins=4, min_shared_bins=4).pt_main_eligible.all())
        for key, vals in {'min_samples':[1, True, np.inf, '2'], 'min_cells_for_association':[2, False, np.nan], 'min_abs_rho':[0, True, np.inf, '0.3'], 'n_coverage_bins':[1, True], 'min_covered_bins':[5, False], 'min_shared_bins':[0, 5], 'min_pt_coverage':[0, np.nan], 'min_shared_pt_coverage':[2, True]}.items():
            for v in vals:
                with self.subTest(key=key, value=v), self.assertRaises((ValueError, TypeError)): analyze(a, m, **{key:v})

    def test_types_alignment_categories_grid(self):
        a, m = fixture()
        m.State = pd.Categorical(m.State, categories=[0, 1], ordered=True)
        m.Pseudotime = pd.array(m.Pseudotime, dtype='Float64')
        direct = analyze(a, m)
        assert_frame_equal(direct, analyze(a.iloc[::-1], m))
        self.assertEqual(direct.State.dtype, m.State.dtype)
        mm = m.copy(); mm.loc[mm['sample_id'] == 's1', 'celltype'] = 'B'
        sample = analyze(a, mm, level='sample')
        self.assertEqual(len(sample), 8)
        self.assertEqual((sample.pt_n_cells_total == 0).sum(), 4)
        self.assertEqual(sample.pt_n_cells_total.dtype, 'Int64')
        for values in ([True] * 80, [np.inf] * 80, [None] * 80, [0, 0.] + ['A'] * 78):
            mm = m.copy(); mm.State = pd.Series(values, index=m.index, dtype=object)
            with self.assertRaises(ValueError): analyze(a, mm)
        for col in ('Pseudotime', 'sample_id', 'celltype'):
            mm = m.copy(); mm[col] = '2' if col == 'Pseudotime' else None
            with self.assertRaises((ValueError, TypeError)): analyze(a, mm)
        with self.assertRaises(ValueError): analyze(a.iloc[:-1], m)
        with self.assertRaises(ValueError): analyze(a, m, sample_column=None)

    def test_invalid_auc_pt_overflow(self):
        a, m = fixture()
        for value in (np.inf, -1, True, '2', 1j):
            aa = a.copy(); aa['TF(+)'] = value
            with self.assertRaises((ValueError, TypeError)): analyze(aa, m)
        mm = m.copy(); mm.Pseudotime = np.tile([-1.7e308, 1.7e308], 40)
        with self.assertRaisesRegex(ValueError, 'overflows'): analyze(a, mm)
        a[:] = 1.7e308
        self.assertTrue(np.isfinite(curves(a, m, n_bins=1).mean_auc).all())

    def test_u_shape_limitation_and_pipeline(self):
        a, m = fixture([np.arange(40, dtype=float) - 19.5] * 2)
        a['TF(+)'] = m.Pseudotime.to_numpy() ** 2
        self.assertAlmostEqual(analyze(a, m).iloc[0].pt_rho_pooled, 0)
        self.assertFalse(analyze(a, m).iloc[0].pt_main_eligible)
        ns = exec_pipeline('result = a >>> analyze(m)', {'a':a, 'm':m, 'analyze':analyze})
        assert_frame_equal(ns['result'], analyze(a, m))


class CurveTests(unittest.TestCase):
    def test_balanced_vs_pooled_oracle(self):
        a, m = fixture([np.linspace(0, .2, 20), np.linspace(.6, 1, 80)])
        a.loc[m['sample_id'] == 's0', :] = 0
        a.loc[m['sample_id'] == 's1', :] = 10
        b = curves(a, m, level='group', n_bins=1).iloc[0]
        p = curves(a, m, level='group', n_bins=1, group_weighting='pooled').iloc[0]
        self.assertAlmostEqual(b.mean_auc, 5); self.assertAlmostEqual(p.mean_auc, 8)
        self.assertAlmostEqual(b.pt_mean, .45); self.assertAlmostEqual(p.pt_mean, .66)
        self.assertEqual(b.pt_n_cells_valid, 100); self.assertEqual(b.pt_n_samples_participating, 2)

    def test_equalcount_tails(self):
        for n, expected in [(20,[20]), (40,[20,20]), (45,[20,25]), (19,[19])]:
            a, m = fixture([np.linspace(0, 1, n)])
            out = curves(a, m, binning='equal_count')
            self.assertEqual(list(out[out.regulon == 'TF(+)'].pt_n_cells_valid), expected)
            self.assertEqual(out.pt_mean.isna().all(), n == 19)

    def test_actual_coordinates_valid_set_empty(self):
        a, m = fixture([np.array([0., 0., 1.])])
        a['TF(+)'] = [0., 2., 4.]
        out = curves(a, m, n_bins=1, min_cells_per_bin=1).iloc[0]
        self.assertAlmostEqual(out.pt_mean, 1/3); self.assertEqual(out.mean_auc, 2)
        a.iloc[-1, 0] = np.nan
        out = curves(a, m, n_bins=1, min_cells_per_bin=1).iloc[0]
        self.assertEqual(out.pt_mean, 0); self.assertEqual(out.pt_n_cells_valid, 2)
        m.Pseudotime = np.nan
        out = curves(a, m)
        self.assertEqual(len(out), 0); self.assertEqual(out.pt_bin.dtype, 'Int64')
        for kwargs in ({'n_bins':False}, {'min_cells_per_bin':np.inf}, {'n_bins':0, 'binning':'equal_count'}):
            with self.assertRaises(ValueError): curves(a, m, **kwargs)

    def test_common_group_equalcount_and_empty_width(self):
        a, m = fixture([np.zeros(20), np.ones(20)])
        out = curves(a, m, level='group', binning='equal_count', min_cells_per_bin=20)
        self.assertEqual(list(out[out.regulon == 'TF(+)'].pt_mean), [0, 1])
        out = curves(a, m, n_bins=4, min_cells_per_bin=1)
        empty = out[out.pt_n_cells_valid == 0]
        self.assertTrue(empty.pt_mean.isna().all()); self.assertTrue(empty.mean_auc.isna().all())


class AdditionalContractTests(unittest.TestCase):
    def test_input_isolation_and_permutation_equivalence(self):
        a, m = fixture()
        m['nested'] = [{'items': []} for _ in range(len(m))]
        m.attrs['nested'] = {'items': []}
        original_a, original_m = a.copy(deep=True), m.copy(deep=True)
        expected = analyze(a, m).sort_values(['regulon', 'cell_group', 'State']).reset_index(drop=True)
        actual = analyze(a.iloc[::-1, ::-1], m.iloc[::-1]).sort_values(['regulon', 'cell_group', 'State']).reset_index(drop=True)
        assert_frame_equal(expected, actual)
        curves(a, m)
        assert_frame_equal(a, original_a); assert_frame_equal(m, original_m)
        self.assertEqual(m.attrs, {'nested': {'items': []}})
        self.assertFalse(any(isinstance(v, (pd.DataFrame, dict, list)) for v in expected.attrs.values()))

    def test_nullable_states_strings_and_duplicate_ids(self):
        a, m = fixture()
        for labels in (pd.array([0] * len(m), dtype='Int64'), ['NA'] * len(m), ['状态'] * len(m)):
            mm = m.copy(); mm.State = labels
            out = analyze(a, mm)
            self.assertEqual(out.State.dtype, mm.State.dtype)
            self.assertTrue(out.pt_main_eligible.all())
        for target in ('auc', 'metadata'):
            aa, mm = a.copy(), m.copy()
            if target == 'auc': aa.index = ['same'] * len(aa)
            else: mm.index = ['same'] * len(mm)
            with self.assertRaises(ValueError): analyze(aa, mm)
        mm = m.copy(); mm.Pseudotime = np.inf
        with self.assertRaises(ValueError): analyze(a, mm)

    def test_curve_valid_counts_and_nonparticipating_samples(self):
        a, m = fixture([np.linspace(0, .2, 20), np.linspace(.8, 1, 19)])
        a.loc[m['sample_id'] == 's0', 'TF(+)'] = 2
        a.loc[m['sample_id'] == 's1', 'TF(+)'] = 10
        b = curves(a, m, level='group', n_bins=1).iloc[0]
        self.assertEqual(b.pt_n_cells_valid, 39)
        self.assertEqual(b.pt_n_samples_participating, 1)
        self.assertEqual(b.mean_auc, 2)
        self.assertAlmostEqual(b.pt_mean, .1)
        pooled = curves(a, m, level='group', n_bins=1, group_weighting='pooled').iloc[0]
        self.assertAlmostEqual(pooled.mean_auc, (20 * 2 + 19 * 10) / 39)
        a.iloc[0, 0] = np.nan
        sample = curves(a, m, n_bins=1)
        self.assertEqual(sample.iloc[0].pt_n_cells_total, 20)
        self.assertEqual(sample.iloc[0].pt_n_cells_valid, 19)
        self.assertTrue(pd.isna(sample.iloc[0].pt_mean))

    def test_stable_ties_and_group_common_bins(self):
        a, m = fixture([np.zeros(45), np.ones(45)])
        expected = curves(a, m, binning='equal_count')
        actual = curves(a.iloc[::-1], m.iloc[::-1], binning='equal_count')
        keys = ['regulon', 'cell_group', 'State', 'sample_id', 'pt_bin']
        assert_frame_equal(expected.sort_values(keys).reset_index(drop=True), actual.sort_values(keys).reset_index(drop=True))
        group = curves(a, m, level='group', binning='equal_count', group_weighting='pooled')
        self.assertEqual(list(group[group.regulon == 'TF(+)'].pt_n_cells_total), [20, 20, 20, 30])
        for kwargs in ({'level':None}, {'binning':False}, {'group_weighting':'unknown'}, {'n_bins':'4'}, {'min_cells_per_bin':True}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError): curves(a, m, **kwargs)

    def test_all_missing_stable_counts_and_zero_shared(self):
        a, m = fixture()
        m.Pseudotime = pd.array([pd.NA] * len(m), dtype='Float64')
        out = analyze(a, m)
        self.assertEqual(list(out.pt_n_cells_valid), [0, 0])
        self.assertTrue(out.pt_reference_min.isna().all())
        self.assertTrue(out.pt_shared_bins.isna().all())
        self.assertTrue(out.pt_rho_pooled.isna().all())
        empty = curves(a, m, level='group')
        self.assertEqual(len(empty), 0)
        self.assertEqual(empty.pt_n_samples_participating.dtype, 'Int64')
        a, m = fixture([np.tile([0., .25, .5], 10), np.tile([.5, .75, 1.], 10)])
        out = analyze(a, m, min_covered_bins=2)
        self.assertTrue((out.pt_n_samples_adequate == 2).all())
        self.assertTrue((out.pt_shared_span_fraction == 0).all())
        self.assertTrue((out.pt_shared_bins == 0).all())
        self.assertFalse(out.pt_main_eligible.any())


if __name__ == '__main__':
    unittest.main()
