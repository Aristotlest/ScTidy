"""Synthetic contract checks; no research data or file-writing API."""
import inspect
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from sctidy.annotation import marker_similarity as ms


def table(features=('a', 'b', 'c'), fc=(-1., 0., 1.), group='001'):
    return pd.DataFrame({'cluster': group, 'gene_id': list(features), 'adjusted_p_value': 0.001,
                         'pct_1': 0.8, 'pct_2': 0.1, 'avg_log2_fc': list(fc)})


def compare(q=None, r=None, **kwargs):
    return ms.compare_marker_sets(table() if q is None else q, table() if r is None else r,
                                  background=kwargs.pop('background', ['a', 'b', 'c', 'd', 'e']), **kwargs)


class MarkerSimilarityTests(unittest.TestCase):
    def test_known_fixture(self):
        row = compare()['statistics'].iloc[0]
        self.assertEqual(row.jaccard, 1)
        self.assertEqual(row.weighted, 1)
        self.assertEqual(row.top_match, .3)
        self.assertEqual(row.composite_score, .767)
        self.assertEqual((row.intersection, row.union, row.query_size), (3, 3, 3))

    def test_direct_scipy_oracle_feature_join_and_negative(self):
        q = table(('a', 'b', 'c', 'd', 'e'), (-2, 0, 0, 2, 5))
        r = table(('e', 'c', 'a', 'b'), (-4, 1, 3, 2))
        row = compare(q, r)['statistics'].iloc[0]
        expected = spearmanr(q.set_index('gene_id').loc[r.gene_id, 'avg_log2_fc'], r.avg_log2_fc).statistic
        self.assertAlmostEqual(row.spearman, expected)
        self.assertAlmostEqual(row.weighted_raw, expected)
        self.assertLess(row.weighted, 0)
        reordered = compare(q, r.iloc[::-1])['statistics'].iloc[0]
        self.assertEqual(row.weighted, reordered.weighted)

    def test_partial_overlap_weight_and_round_before_mean(self):
        q = table(('a', 'b', 'c', 'd'), (-1, 0, 1, 2))
        r = table(('a', 'b', 'c', 'e'), (-1, 0, 1, 5))
        row = compare(q, r)['statistics'].iloc[0]
        self.assertEqual(row.jaccard_raw, 3 / 5)
        self.assertEqual(row.weighted_raw, 3 / 4)
        self.assertEqual(row.top_match_raw, 3 / 10)
        self.assertEqual(row.composite_score, .55)
        # Distinguishes round-components-first from rounding only the final mean.
        q = table(('a',), (0,))
        r = table(('a', 'b'), (0, 1))
        row = compare(q, r, top_n=16)['statistics'].iloc[0]
        self.assertEqual(row.composite_score, .187)
        self.assertEqual(row.jaccard, .5)
        self.assertEqual(row.top_match, .062)
        self.assertEqual(np.round((row.jaccard_raw + row.weighted_raw + row.top_match_raw) / 3, 3), .188)

    def test_zero_correlation_and_signed_fc(self):
        q = table(('a', 'b', 'c', 'd'), (-2, -1, 0, 1))
        r = table(('a', 'b', 'c', 'd'), (-1, 1, -2, 0))
        row = compare(q, r)['statistics'].iloc[0]
        self.assertEqual(row.weighted_raw, 0)
        self.assertEqual(row.weighted_reason, 'defined')
        self.assertEqual(row.query_size, 4)

    def test_constant_common_fc_weights_zero(self):
        # R cor() is NA on a constant vector; the helper leaves weighted at 0.
        r = table(fc=(0, 0, 0))
        row = compare(r=r)['statistics'].iloc[0]
        self.assertEqual(row.weighted, 0)
        self.assertTrue(np.isnan(row.spearman))
        self.assertEqual(row.weighted_reason, 'constant_common_log2fc')
        self.assertEqual(row.composite_score, .433)

    def test_common_below_min_shared_genes(self):
        row = compare(r=table(('a', 'b'), (0, 0)))['statistics'].iloc[0]
        self.assertEqual(row.weighted, 0)
        self.assertTrue(np.isnan(row.spearman))
        self.assertEqual(row.weighted_reason, 'shared_below_minimum')
        self.assertEqual(row.top_match, .2)
        self.assertEqual(compare()['parameters']['min_shared_genes'], 3)
        q = table(('a', 'b'), (0, 1))
        r = table(('a', 'b'), (0, 2))
        row = compare(q, r, min_shared_genes=2)['statistics'].iloc[0]
        self.assertEqual(row.weighted_reason, 'defined')
        self.assertAlmostEqual(row.weighted_raw, 1)
        row = compare(q, r, min_shared_genes=3)['statistics'].iloc[0]
        self.assertEqual(row.weighted_reason, 'shared_below_minimum')
        for value in (0, -1, 2.0, True, '3'):
            with self.subTest(min_shared_genes=value), self.assertRaises(ValueError):
                compare(min_shared_genes=value)

    def test_zero_overlap_and_both_empty_cartesian(self):
        q = pd.concat([table(('a',), (0,), '001'), table(('b',), (0,), 'NA')], ignore_index=True)
        q.loc[q.cluster == 'NA', 'adjusted_p_value'] = .01
        r = pd.concat([table(('c',), (0,), 'NA'), table(('d',), (0,), '001')], ignore_index=True)
        r.loc[r.cluster == '001', 'pct_1'] = .25
        s = compare(q, r)['statistics']
        self.assertEqual(len(s), 4)
        self.assertEqual(list(s['query'].drop_duplicates()), ['001', 'NA'])
        both = s[(s['query'] == 'NA') & (s.reference == '001')].iloc[0]
        self.assertTrue(np.isnan(both.jaccard))
        self.assertEqual(both.jaccard_reason, 'both_empty')
        self.assertEqual(both.top_match, 0)
        self.assertEqual(s.iloc[0].jaccard, 0)

    def test_strict_filters_na_reasons_and_background_counts(self):
        q = table(('a', 'b', 'c', 'd', 'e'), (0, -1, 2, 3, 4))
        q.loc[0, 'adjusted_p_value'] = .01
        q.loc[1, 'pct_1'] = .25
        q.loc[2, 'avg_log2_fc'] = np.nan
        q.loc[3, 'pct_2'] = np.nan
        result = compare(q, background=['a', 'b', 'c', 'd', 'a'])
        support = result['support'].query("side == 'query'")
        self.assertEqual(support.included.sum(), 0)
        self.assertIn('adjusted_p_value_not_below_cutoff', support.iloc[0].reason)
        self.assertIn('fraction_not_above_minimum', support.iloc[1].reason)
        self.assertIn('missing_avg_log2_fc', support.iloc[2].reason)
        self.assertIn('missing_pct_2', support.iloc[3].reason)
        self.assertIn('outside_background', support.iloc[4].reason)
        counts = result['diagnostics']['group_counts'].iloc[0]
        self.assertEqual((counts.raw_count, counts.background_count, counts.filtered_count), (5, 4, 0))
        self.assertEqual(result['parameters']['background_size'], 4)

    def test_all_numeric_na_fields(self):
        for col in ['adjusted_p_value', 'pct_1', 'pct_2', 'avg_log2_fc']:
            with self.subTest(col=col):
                q = table().astype({col: object})
                q.loc[0, col] = pd.NA
                s = compare(q)['support'].iloc[0]
                self.assertFalse(s.included)
                self.assertIn('missing_' + col, s.reason)

    def test_top_stable_tie_fixed_denominator_not_fc(self):
        q = table(('a', 'b', 'c'), (100, -20, 5))
        r = table(('c', 'b', 'a'), (5, -20, 100))
        row = compare(q, r, top_n=1)['statistics'].iloc[0]
        self.assertEqual(row.top_match, 0)
        self.assertEqual(compare(q, r)['statistics'].iloc[0].top_match, .3)
        q.loc[2, 'pct_2'] = 0
        self.assertEqual(compare(q, r, top_n=1)['statistics'].iloc[0].top_match, 1)

    def test_duplicate_rejected_even_if_filtered(self):
        q = pd.concat([table(), table().iloc[[0]]], ignore_index=True)
        q['adjusted_p_value'] = 1
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            compare(q)

    def test_retired_seurat_column_is_not_an_alias(self):
        with self.assertRaisesRegex(ValueError, "'p_val_adj' was renamed to 'adjusted_p_value'"):
            compare(table().rename(columns={'adjusted_p_value': 'p_val_adj'}))

    def test_no_guessing_and_ids(self):
        with self.assertRaises(ValueError):
            compare(table().rename(columns={'adjusted_p_value': 'pvalue_adj'}))
        for value in [None, '', ' ', 1, True]:
            for col in ['cluster', 'gene_id']:
                q = table(); q[col] = q[col].astype(object); q.loc[0, col] = value
                with self.assertRaises(ValueError):
                    compare(q)
        for bg in [[], ['a', None], 'abc', {'a': 1}, iter(['a'])]:
            with self.assertRaises((TypeError, ValueError)):
                compare(background=bg)

    def test_invalid_numerics(self):
        for col in ['adjusted_p_value', 'pct_1', 'pct_2', 'avg_log2_fc']:
            for value in [True, np.bool_(False), 1+0j, np.inf, -np.inf, '0.1']:
                with self.subTest(col=col, value=value):
                    q = table().astype({col: object}); q.loc[0, col] = value
                    with self.assertRaises(ValueError):
                        compare(q)
        for col in ['adjusted_p_value', 'pct_1', 'pct_2']:
            for value in [-.1, 1.1]:
                q = table(); q.loc[0, col] = value
                with self.assertRaises(ValueError):
                    compare(q)

    def test_parameters_invalid(self):
        for key, values in [('top_n', [0, -1, True, 1.5]),
                            ('adjusted_p_value_cutoff', [True, np.nan, 1.1, -1, 1j]),
                            ('min_fraction', [False, np.inf, -.1])]:
            for value in values:
                with self.assertRaises(ValueError):
                    compare(**{key: value})

    def test_rounding_order_stable_sort_nan_last(self):
        q = table(('a', 'b', 'c'), (0, 1, 2), group='z')
        r = pd.concat([table(fc=(0, 0, 0), group='constant'),
                       table(group='tie2'), table(group='tie1')], ignore_index=True)
        s = compare(q, r)['statistics']
        self.assertEqual(list(s.reference), ['tie2', 'tie1', 'constant'])
        for _, row in s.iloc[:2].iterrows():
            components = np.round([row.jaccard_raw, row.weighted_raw, row.top_match_raw], 3)
            self.assertEqual(row.composite_score, np.round(components.mean(), 3))
        # Explicit decimal tie boundary: allow 0.001 versus R, not bitwise parity.
        row = compare(table(('a',), (0,)), table(('a',), (0,)), top_n=16)['statistics'].iloc[0]
        self.assertAlmostEqual(row.top_match_raw, .0625)
        self.assertEqual(row.top_match, .062)
        self.assertEqual(row.composite_score, .354)

    def test_empty_input_schema(self):
        s = compare(table().iloc[:0])
        self.assertEqual(len(s['statistics']), 0)
        self.assertIn('composite_score', s['statistics'])
        self.assertEqual(len(s['support']), 3)

    def test_input_unchanged_and_no_io(self):
        q = table(); q.index = [9, 9, 3]
        q['metadata'] = ['NA', '001', 'untouched']
        r = table(); bg = ['a', 'b', 'c', 'a']
        before_q, before_r, before_bg = q.copy(deep=True), r.copy(deep=True), bg.copy()
        # The first single-threaded call of a process lets threadpoolctl read /proc/self/maps;
        # make that happen here so the check covers only compare's own IO, in any test order.
        from sctidy.core._threads import single_thread
        with single_thread():
            pass
        with patch('builtins.open', side_effect=AssertionError('unexpected IO')), \
             patch.object(pd.DataFrame, 'to_csv', side_effect=AssertionError('unexpected save')):
            result = compare(q, r, background=bg)
        pd.testing.assert_frame_equal(q, before_q)
        pd.testing.assert_frame_equal(r, before_r)
        self.assertEqual(bg, before_bg)
        self.assertEqual(set(result), {'statistics', 'support', 'parameters', 'diagnostics'})

    def test_preflight_budgets_before_prepare(self):
        with patch.object(ms, '_MAX_INPUT_ROWS', 5), patch.object(ms, '_prepare', side_effect=AssertionError):
            with self.assertRaisesRegex(ValueError, 'input row budget'):
                compare()
        with patch.object(ms, '_MAX_PAIRS', 0), patch.object(ms, '_prepare', side_effect=AssertionError):
            with self.assertRaisesRegex(ValueError, 'MiB budget'):
                compare()
        with patch.object(ms, '_MAX_ESTIMATED_MIB', 0), patch.object(ms, '_prepare', side_effect=AssertionError):
            with self.assertRaisesRegex(ValueError, 'MiB budget'):
                compare()

    def test_inventory_ast_manifest(self):
        from scripts.source_inventory import inventory
        root = Path(__file__).resolve().parents[2]
        entry = inventory()['annotation.marker_similarity']
        manifest = json.loads((root / 'docs/api_manifest.json').read_text())
        self.assertEqual(manifest['annotation.marker_similarity'], entry)
        self.assertEqual(set(entry['public']), {'compare_marker_sets'})

    def test_inventory_runtime_signature(self):
        from scripts.source_inventory import inventory
        entry = inventory()['annotation.marker_similarity']
        self.assertEqual(entry['public']['compare_marker_sets'], str(inspect.signature(ms.compare_marker_sets))[1:-1])


if __name__ == '__main__':
    unittest.main()
