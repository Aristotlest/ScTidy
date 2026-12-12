"""Synthetic regressions for independently reported retention/copy defects."""
import unittest
import warnings
import anndata as ad
import numpy as np
import pandas as pd
from sctidy.qc.metrics import calculate_gene_qc
from sctidy.qc.flags import filter_flagged_cells, summarize_cell_retention
from sctidy.qc.doublets import remove_doublets, VERSION


class IndependentFixTests(unittest.TestCase):
    def filtered(self, column='sample', labels=('S1', 'S2', 'S2')):
        a = ad.AnnData(np.ones((3, 1)), obs=pd.DataFrame(
            {'qc_flag': [True, False, False], column: list(labels)}, index=['a', 'b', 'c']))
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            return filter_flagged_cells(a, sample_column=column)

    def removed(self):
        a = self.filtered()
        a.obs['scrublet_class'] = pd.Categorical(['doublet', 'singlet'])
        a.obs['scrublet_score'] = [0.9, 0.1]
        a.uns['sctidy']['scrublet'] = {
            'algorithm_version': VERSION, 'score_column': 'scrublet_score',
            'class_column': 'scrublet_class', 'cells': pd.DataFrame(
                {'class': ['doublet', 'singlet'], 'score': [0.9, 0.1],
                 'reason': ['', ''], 'library': ['L', 'L']}, index=['b', 'c'])}
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            return remove_doublets(a)

    def test_missing_doublet_cells_never_verified(self):
        a = self.filtered()
        a.uns['sctidy']['scrublet'] = {'removal': {'unassessed': 'keep'}}
        self.assertFalse(summarize_cell_retention(a)['chain_verified'])

    def test_actual_removal_then_unrecorded_singlet_loss(self):
        a = self.removed()
        self.assertTrue(summarize_cell_retention(a)['chain_verified'])
        report = summarize_cell_retention(a.adata[[], :].copy())
        self.assertFalse(report['chain_verified'])
        self.assertEqual(report['stages'].set_index('stage').at['removed_unknown', 'n_cells'], 1)

    def test_reserved_audit_column_rejected_atomically(self):
        for column in ('flag', 'review', 'keep', 'reasons'):
            with self.subTest(column=column):
                with self.assertRaisesRegex(ValueError, 'reserved'):
                    self.filtered(column)

    def test_numeric_samples_preserve_removed_identity(self):
        a = self.filtered(labels=(1, 2, 2))
        r = summarize_cell_retention(a, sample_column='sample')
        self.assertEqual(r['cells'].at['a', 'sample_id'], 1)
        self.assertEqual(r['cells'].at['b', 'sample_id'], 2)
        self.assertNotIn('unknown', r['cells']['sample_id'].tolist())

    def test_gene_qc_detaches_nested_obs_without_call_mutation(self):
        a = ad.AnnData(np.ones((2, 1)), obs=pd.DataFrame(
            {'payload': [{'tags': ['source']}, ['source']]}, index=['a', 'b']))
        a.uns['sctidy'] = {'sources': {'X': {'kind': 'counts'}}}
        b = calculate_gene_qc(a, source='X')
        self.assertEqual(a.obs.at['a', 'payload'], {'tags': ['source']})
        self.assertNotIn('gene_qc_total_counts', a.var)
        b.obs.at['a', 'payload']['tags'].append('child')
        b.obs.at['b', 'payload'].append('child')
        self.assertEqual(a.obs.at['a', 'payload'], {'tags': ['source']})
        self.assertEqual(a.obs.at['b', 'payload'], ['source'])

    def test_two_qc_stages_require_contiguous_ordered_axes(self):
        a = self.removed()
        a.uns['sctidy']['qc_filter'] = {'cells': pd.DataFrame(
            {'keep': [False, True, True, True]}, index=['prior', 'a', 'b', 'c'])}
        self.assertTrue(summarize_cell_retention(a)['chain_verified'])
        a.uns['sctidy']['qc_filter']['cells'] = pd.DataFrame(
            {'keep': [False, True, True]}, index=['unexplained', 'b', 'c'])
        self.assertFalse(summarize_cell_retention(a)['chain_verified'])

    def test_incomplete_qc_and_unknown_doublet_class_not_verified(self):
        for bad in ('missing_qc', 'missing_keep', 'invalid_class'):
            with self.subTest(bad=bad):
                a = self.removed()
                if bad == 'missing_qc':
                    a.uns['sctidy']['qc_filter'] = {}
                elif bad == 'missing_keep':
                    del a.uns['sctidy']['qc_flag_filter']['cells']['keep']
                else:
                    a.uns['sctidy']['scrublet']['cells'].at['c', 'class'] = 'invalid'
                self.assertFalse(summarize_cell_retention(a)['chain_verified'])

    def test_missing_sample_history_stays_unknown_not_capture_or_zero(self):
        a = self.filtered(labels=(1, 2, 2))
        audit = a.uns['sctidy']['qc_flag_filter']['cells']
        del audit['sample']
        audit['library'] = [9, 9, 9]
        r = summarize_cell_retention(a, sample_column='sample')
        self.assertEqual(r['cells'].at['a', 'sample_id'], 'unknown')
        self.assertEqual(r['cells'].at['b', 'sample_id'], 2)
        self.assertEqual(r['stages'].set_index('stage').at['removed_qc', 'n_cells'], 1)
