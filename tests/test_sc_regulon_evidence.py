import unittest

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal

from sctidy.sc_regulon_evidence import integrate_pyscenic_evidence as integrate
from sctidy.sc_regulon_pseudotime import analyze_pyscenic_pseudotime_by_sample as analyze_native_pt

ADDED = ['hc_selection_rank', 'hc_evidence', 'pt_max_abs_rho', 'pt_min_fdr', 'pt_any_dynamic',
         'pseudotime_evidence', 'evidence_count', 'evidence_tier', 'evidence_sources']


def table():
    """Native select_pyscenic_candidates-like rows (only the columns the R rule reads + extras)."""
    return pd.DataFrame({
        'regulon': ['B(+)', 'A(+)', 'C(-)', 'B(+)', 'A(+)', 'C(-)'],
        'cell_group': ['T', 'T', 'T', 'M', 'M', 'M'],
        'hc_tree_eligible': [True, True, True, True, True, False],
        'mean_auc': [.4, .5, .2, .1, .2, .3], 'delta_auc': [.2, .3, -.1, .05, .02, .1],
        'rss': [.6, .6, .3, .5, .7, .4],
        'module': pd.array([1, 2, 1, 1, 2, pd.NA], dtype='Int64'),
        'row_order': pd.array([1, 2, 3, 1, 2, pd.NA], dtype='Int64'),
        'nearest_group_gap': [.3, .1, 0., .02, -.01, .5],
        'candidate_exploratory': [True, True, False, True, True, False],
        'nested': [{'a': []} for _ in range(6)]}, index=['dup'] * 6)


def association(rows):
    return pd.DataFrame(rows, columns=['cell_group', 'State', 'regulon', 'pt_rho', 'pt_fdr', 'pt_dynamic'])


PT = association([('T', 'S1', 'B(+)', .5, .01, True), ('T', 'S2', 'B(+)', -.7, .2, False),
                  ('M', 'S1', 'A(+)', .1, .9, False), ('X', 'S1', 'A(+)', .9, .0, True)])


class EvidenceTests(unittest.TestCase):
    def test_rows_columns_index_and_isolation(self):
        base = table(); base.attrs['nested'] = {'a': []}; before = base.copy(deep=True)
        pt = PT.copy()
        out = integrate(base, {'association_df': pt, 'other': None})
        self.assertEqual(list(out), ['integrated_df', 'tier1_regulons', 'tier2_regulons', 'settings'])
        df = out['integrated_df']
        self.assertEqual(list(df.columns), list(base.columns) + ADDED)
        assert_frame_equal(df[base.columns], base)
        assert_frame_equal(base, before); assert_frame_equal(pt, PT)
        df.iloc[0]['nested']['a'].append(1); df.attrs['nested']['a'].append(1)
        self.assertEqual(base.iloc[0]['nested'], {'a': []}); self.assertEqual(base.attrs['nested'], {'a': []})
        # HC: eligible & candidate & module & gap > 0. Unknown pseudotime group X is dropped (R left join).
        self.assertEqual(df.hc_evidence.tolist(), [True, True, False, True, False, False])
        self.assertEqual(df.evidence_tier.tolist(), ['Tier1_both', 'Tier2_single_line', 'no_evidence',
                                                     'Tier2_single_line', 'no_evidence', 'no_evidence'])
        self.assertEqual(df.evidence_sources.tolist(), ['HC,pseudotime', 'HC', '', 'HC', '', ''])
        self.assertEqual(out['settings'], dict(hc_min_gap=0, hc_require_candidate=True, hc_require_module=True,
                                               pseudotime_require_dynamic=True, has_pseudotime_data=True,
                                               n_total_rows=6, n_tier1=1, n_tier2=2))
        for key in ('tier1_regulons', 'tier2_regulons'):
            self.assertTrue(out[key].index.equals(pd.RangeIndex(len(out[key]))))

    def test_any_state_summary_and_missing_pseudotime(self):
        pt = pd.concat([PT, association([('M', 'S1', 'B(+)', np.inf, np.nan, None),
                                         ('M', 'S2', 'B(+)', np.nan, .3, None),
                                         ('T', 'S1', 'C(-)', np.nan, np.nan, False)])], ignore_index=True)
        pt['pt_dynamic'] = pd.array(pt.pt_dynamic, dtype='boolean')
        df = integrate(table(), pt)['integrated_df']
        # T/B: max |rho| over States, min FDR, any dynamic. M/B: Inf max -> NA; NA dynamic -> False.
        np.testing.assert_allclose(df.pt_max_abs_rho, [.7, np.nan, np.nan, np.nan, .1, np.nan])
        np.testing.assert_allclose(df.pt_min_fdr, [.01, np.nan, np.nan, .3, .9, np.nan])
        self.assertEqual(df.pt_any_dynamic.tolist(), [True, pd.NA, False, False, False, pd.NA])
        rho_rule = integrate(table(), pt, pseudotime_require_dynamic=False)['integrated_df']
        self.assertEqual(rho_rule.pseudotime_evidence.tolist(), [True, False, False, False, True, False])
        for value in (None, PT.iloc[:0]):
            df = integrate(table(), value)['integrated_df']
            self.assertFalse(df.pseudotime_evidence.any())
            self.assertTrue(np.isnan(df.pt_max_abs_rho).all() and np.isnan(df.pt_min_fdr).all())
            # R: FALSE without pseudotime data, NA (no matching row) with an empty table.
            self.assertEqual(df.pt_any_dynamic.tolist(), [False] * 6 if value is None else [pd.NA] * 6)
        self.assertFalse(integrate(table())['settings']['has_pseudotime_data'])

    def test_hc_options_and_legacy_celltype(self):
        base = table()
        base['hc_tree_eligible'] = pd.array([True, pd.NA, True, True, True, False], dtype='boolean')
        df = integrate(base, None, hc_min_gap=.02)['integrated_df']
        self.assertEqual(df.hc_evidence.tolist(), [True, False, False, False, False, False])   # strict gap
        relaxed = integrate(table(), None, hc_min_gap=-.05, hc_require_candidate=False,
                            hc_require_module=False)['integrated_df']
        self.assertEqual(relaxed.hc_evidence.tolist(), [True, True, True, True, True, False])
        legacy = integrate(table(), PT.rename(columns={'cell_group': 'celltype'}))['integrated_df']
        assert_frame_equal(legacy, integrate(table(), PT)['integrated_df'])

    def test_selection_rank_and_tier_order(self):
        base = table()
        out = integrate(base, PT, hc_require_candidate=False, hc_min_gap=-1, pseudotime_require_dynamic=False)
        df = out['integrated_df']
        # R select_pyscenic_candidates rank: per group among candidates by -rss, -delta, regulon.
        self.assertEqual(df.hc_selection_rank.tolist(), [2, 1, pd.NA, 2, 1, pd.NA])
        t1, t2 = out['tier1_regulons'], out['tier2_regulons']
        self.assertEqual(list(zip(t1.regulon, t1.cell_group)), [('A(+)', 'M'), ('B(+)', 'T')])
        # Rank first, NA rank last.
        self.assertEqual(list(zip(t2.regulon, t2.cell_group)), [('A(+)', 'T'), ('B(+)', 'M'), ('C(-)', 'T')])
        # All ranks NA: regulon decides, by code point for strings and by codes for categoricals (R factor).
        none = base.assign(candidate_exploratory=False)
        kw = dict(hc_require_candidate=False, hc_min_gap=-1, pseudotime_require_dynamic=False)
        t2 = integrate(none, PT, **kw)['tier2_regulons']
        self.assertTrue(t2.hc_selection_rank.isna().all())
        self.assertEqual(list(zip(t2.regulon, t2.cell_group)), [('A(+)', 'T'), ('B(+)', 'M'), ('C(-)', 'T')])
        cat = none.assign(regulon=pd.Categorical(none.regulon, categories=['C(-)', 'B(+)', 'A(+)']))
        t2 = integrate(cat, PT, **kw)['tier2_regulons']
        self.assertEqual(list(zip(t2.regulon, t2.cell_group)), [('C(-)', 'T'), ('B(+)', 'M'), ('A(+)', 'T')])

    def test_validation(self):
        base = table()
        for kwargs in (dict(hc_min_gap=np.nan), dict(hc_min_gap=True), dict(hc_min_gap='0'),
                       dict(hc_require_candidate=None), dict(hc_require_module=1),
                       dict(pseudotime_require_dynamic='yes')):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                integrate(base, PT, **kwargs)
        for col in ('nearest_group_gap', 'candidate_exploratory', 'module', 'row_order'):
            with self.subTest(col=col), self.assertRaises(ValueError):
                integrate(base.drop(columns=col), PT)
        with self.assertRaises(ValueError):
            integrate(pd.concat([base, base.iloc[[0]]]), PT)
        with self.assertRaises(ValueError):
            integrate(base.assign(evidence_tier='x'), PT)
        with self.assertRaises(TypeError):
            integrate(base.assign(hc_tree_eligible=1), PT)
        with self.assertRaises(TypeError):
            integrate(base.assign(nearest_group_gap='0.1'), PT)
        for wrong in (PT.drop(columns='pt_fdr'), PT.drop(columns='cell_group'), {'other': PT}):
            with self.assertRaises(ValueError):
                integrate(base, wrong)
        with self.assertRaises(TypeError):            # stricter than R `%in% TRUE` coercion
            integrate(base, PT.assign(pt_dynamic=1))
        with self.assertRaises(TypeError):
            integrate(base, PT.assign(pt_rho='0.5'))
        with self.assertRaises(ValueError):           # legacy as.character() of numbers not reproduced
            integrate(base, PT.rename(columns={'cell_group': 'celltype'}).assign(celltype=1.0))
        # The State-level native analyze_pyscenic_pseudotime_by_sample schema has no pt_fdr/pt_dynamic.
        x = np.linspace(0, 1, 40)
        meta = pd.DataFrame({'celltype': 'T', 'State': 0, 'Pseudotime': np.r_[x, x], 'sample_id': ['s0'] * 40 + ['s1'] * 40},
                            index=[f'c{i:03}' for i in range(80)])
        native = analyze_native_pt(pd.DataFrame({'B(+)': meta.Pseudotime}, index=meta.index), meta)
        with self.assertRaises(ValueError):
            integrate(base, native)


if __name__ == '__main__':
    unittest.main()
