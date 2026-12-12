"""Synthetic regressions for the thin official Scrublet adapter."""
import inspect
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import anndata as ad
import numpy as np
import pandas as pd

from sctidy.core.pipeline import exec_pipeline
from sctidy.qc.doublets import run_scrublet, remove_doublets, VERSION
from sctidy.core.tidy_object import sctidy_object


def synthetic(n=300, libraries=None):
    rng = np.random.default_rng(42)
    a = ad.AnnData(rng.poisson(rng.lognormal(0, 1, (n, 200))),
        obs=pd.DataFrame({'library': ['L'] * n if libraries is None else libraries,
                          'sample': ['S'] * n, 'celltype': ['synthetic'] * n},
                         index=[f'c{i:04}' for i in range(n)]))
    a.layers['counts'] = a.X.copy()
    a.raw = a.copy()
    a.uns['sctidy'] = {'sources': {'X': {'kind': 'counts'}}}
    return a


class ScrubletTests(unittest.TestCase):
    def test_official_synthetic_chain_facade_roundtrip(self):
        a = synthetic()
        state = np.random.get_state()
        b = run_scrublet(a, source='X', library_column='library', n_prin_comps=10)
        self.assertTrue(all(np.array_equal(x, y) for x, y in zip(state, np.random.get_state())))
        self.assertEqual(b.obs['scrublet_score'].notna().sum(), 300)
        self.assertNotIn('scrublet_score', a.obs)
        np.testing.assert_array_equal(b.layers['counts'], a.layers['counts'])
        np.testing.assert_array_equal(b.raw.X, a.raw.X)
        ns = dict(a=a, run_scrublet=run_scrublet, remove_doublets=remove_doublets)
        exec_pipeline("result = a >>> run_scrublet(source='X', library_column='library', n_prin_comps=10) >>> remove_doublets()", namespace=ns)
        wrapped = sctidy_object(a).run_scrublet(source='X', library_column='library', n_prin_comps=10).remove_doublets()
        self.assertEqual(list(ns['result'].obs_names), list(wrapped.adata.obs_names))
        from sctidy.qc.flags import summarize_cell_retention
        from sctidy.annotation.manual_labels import summarize_celltype_qc
        self.assertTrue(summarize_cell_retention(ns['result'])['reconciles'])
        self.assertEqual(int(summarize_celltype_qc(b, sample_column='sample', cell_type_column='celltype').n_cells.sum()), 300)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'synthetic.h5ad'
            b.write_h5ad(path)
            loaded = ad.read_h5ad(path)
            self.assertEqual(remove_doublets(loaded).n_obs, ns['result'].n_obs)

    def test_alias_and_facade_signature(self):
        params = list(inspect.signature(run_scrublet).parameters.values())[1:]
        other = list(inspect.signature(sctidy_object.run_scrublet).parameters.values())[1:]
        self.assertEqual(params, other)
        from sctidy.qc import doublets as sc_doublets
        self.assertTrue(hasattr(sc_doublets, 'run_scdblfinder'))
        self.assertFalse(hasattr(sc_doublets, 'RunScDblFinder'))
        sdf = list(inspect.signature(sc_doublets.run_scdblfinder).parameters.values())[1:]
        sdf_facade = list(inspect.signature(sctidy_object.run_scdblfinder).parameters.values())[1:]
        self.assertEqual(sdf, sdf_facade)

    def test_no_threshold_keeps_finite_scores(self):
        a = synthetic()
        with patch('sctidy._vendor.scrublet._threshold.threshold_minimum', side_effect=RuntimeError('no threshold')):
            b = run_scrublet(a, source='X', library_column='library', n_prin_comps=10)
        self.assertTrue(b.obs['scrublet_class'].isna().all())
        self.assertTrue(b.obs['scrublet_score'].notna().all())
        self.assertEqual(remove_doublets(b).n_obs, 300)
        self.assertEqual(remove_doublets(b, unassessed='drop').n_obs, 0)
        with self.assertRaises(ValueError):
            remove_doublets(b, unassessed='error')

    def test_small_zero_and_atomic_failure(self):
        a = synthetic(4)
        a.X[0] = 0
        b = run_scrublet(a, source='X', library_column='library')
        self.assertTrue(b.obs['scrublet_class'].isna().all())
        self.assertEqual(b.uns['sctidy']['scrublet']['cells'].iloc[0].reason, 'zero_counts')
        a = synthetic()
        state = np.random.get_state()
        with patch('sctidy._vendor.scrublet.Scrublet.scrub_doublets', side_effect=ValueError('backend error')):
            with self.assertRaisesRegex(ValueError, 'backend error'):
                run_scrublet(a, source='X', library_column='library', inplace=True)
        self.assertNotIn('scrublet_score', a.obs)
        self.assertNotIn('scrublet', a.uns['sctidy'])
        self.assertTrue(all(np.array_equal(x, y) for x, y in zip(state, np.random.get_state())))

    def test_independent_libraries_seed_order_threshold(self):
        a = synthetic(300, ['A'] * 150 + ['B'] * 150)
        opts = dict(source='X', library_column='library', n_prin_comps=10,
                    threshold={'A': 0.2, 'B': 0.3}, expected_doublet_rate={'A': .1, 'B': .15})
        b = run_scrublet(a, **opts)
        c = run_scrublet(a[::-1].copy(), **opts)
        np.testing.assert_array_equal(b.obs['scrublet_score'], c.obs.loc[b.obs_names, 'scrublet_score'])
        one = run_scrublet(a[:150].copy(), source='X', library_column='library', n_prin_comps=10, threshold=.2)
        np.testing.assert_array_equal(b.obs['scrublet_score'].iloc[:150], one.obs['scrublet_score'])
        removed = remove_doublets(b)
        self.assertEqual(remove_doublets(removed).n_obs, removed.n_obs)
        b.obs.iloc[0, b.obs.columns.get_loc('scrublet_score')] = .987
        with self.assertRaises(ValueError):
            remove_doublets(b)


if __name__ == '__main__':
    unittest.main()
