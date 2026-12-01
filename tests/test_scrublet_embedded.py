"""Independent upstream oracle and dependency-denial synthetic tests."""
import ast
import importlib.abc
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys
import importlib.util
import unittest
from unittest.mock import patch

import numpy as np
from scipy import sparse

from test_sc_doublets import synthetic
from sctidy.sc_doublets import run_scrublet, _library_seed
from sctidy._vendor.scrublet import Scrublet
from sctidy._vendor.scrublet import helper_functions as embedded_helpers


class EmbeddedOracleTests(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec('scrublet'), 'optional upstream scrublet (oracle) not installed')
    def test_original_source_and_function_bodies(self):
        import scrublet.scrublet as original
        import scrublet.helper_functions as helpers
        base = Path(embedded_helpers.__file__).parent
        self.assertEqual((base / 'upstream/scrublet.py.txt').read_bytes(), Path(original.__file__).read_bytes())
        self.assertEqual((base / 'upstream/helper_functions.py.txt').read_bytes(), Path(helpers.__file__).read_bytes())
        for filename, upstream in [('helper_functions.py', helpers), ('scrublet.py', original)]:
            old = ast.parse(Path(upstream.__file__).read_text())
            new = ast.parse((base / filename).read_text().replace('from ._annoy import AnnoyIndex', 'from annoy import AnnoyIndex')
                            .replace('from ._threshold import threshold_minimum',
                                     'from skimage.filters import threshold_minimum'))
            if filename == 'scrublet.py':
                old = next(n for n in old.body if isinstance(n, ast.ClassDef))
                new = next(n for n in new.body if isinstance(n, ast.ClassDef))
            old_functions = {n.name: ast.dump(n) for n in old.body if isinstance(n, ast.FunctionDef)}
            for n in new.body:
                if isinstance(n, ast.FunctionDef):
                    self.assertEqual(ast.dump(n), old_functions[n.name], n.name)

    @unittest.skipUnless(importlib.util.find_spec('scrublet'), 'optional upstream scrublet (oracle) not installed')
    def test_original_score_call_preprocess_oracle(self):
        import scrublet as upstream
        x = synthetic().X
        state = np.random.get_state()
        try:
            for opts in ({}, {'use_approx_neighbors': False},
                         {'mean_center': False}, {'normalize_variance': False},
                         {'mean_center': False, 'normalize_variance': False, 'log_transform': True},
                         {'synthetic_doublet_umi_subsampling': .7}):
                with self.subTest(opts=opts):
                    old = upstream.Scrublet(x.copy(), random_state=12345)
                    new = Scrublet(x.copy(), random_state=12345)
                    try:
                        old.scrub_doublets(n_prin_comps=10, verbose=False, **opts)
                    except TypeError as exc:
                        # Preserve upstream's np.matrix incompatibility on this nondefault branch.
                        self.assertIn('np.matrix is not supported', str(exc))
                        with self.assertRaisesRegex(TypeError, 'np.matrix is not supported'):
                            new.scrub_doublets(n_prin_comps=10, verbose=False, **opts)
                        continue
                    new.scrub_doublets(n_prin_comps=10, verbose=False, **opts)
                    for name in ('_gene_filter', 'doublet_parents_', '_total_counts_sim',
                                 'manifold_obs_', 'manifold_sim_', 'doublet_scores_obs_',
                                 'doublet_scores_sim_', 'doublet_errors_obs_', 'doublet_errors_sim_',
                                 'predicted_doublets_'):
                        np.testing.assert_array_equal(getattr(old, name), getattr(new, name), err_msg=name)
                    for name in ('_E_obs', '_E_sim', '_E_obs_norm', '_E_sim_norm'):
                        a, b = getattr(old, name), getattr(new, name)
                        np.testing.assert_array_equal(a.toarray() if sparse.issparse(a) else a,
                                                      b.toarray() if sparse.issparse(b) else b)
                    for threshold in (.15, .3):
                        np.testing.assert_array_equal(old.call_doublets(threshold, verbose=False),
                                                      new.call_doublets(threshold, verbose=False))
                        np.testing.assert_array_equal(old.z_scores_, new.z_scores_)
                        self.assertEqual(old.threshold_, new.threshold_)
        finally:
            np.random.set_state(state)

    @unittest.skipUnless(importlib.util.find_spec('scrublet'), 'optional upstream scrublet (oracle) not installed')
    def test_original_neighbor_oracle(self):
        from scrublet.helper_functions import get_knn_graph
        x = np.random.default_rng(82).normal(size=(400, 12))
        for approx in (False, True):
            for metric in ('euclidean', 'cosine', 'manhattan'):
                for seed in (0, 12345):
                    opts = dict(k=20, approx=approx, dist_metric=metric, random_seed=seed)
                    edges, old = get_knn_graph(x, **opts)
                    edges2, new = embedded_helpers.get_knn_graph(x, **opts)
                    self.assertEqual(edges, edges2)
                    np.testing.assert_array_equal(old, new)

    @unittest.skipUnless(importlib.util.find_spec('scrublet'), 'optional upstream scrublet (oracle) not installed')
    def test_wrapper_original_per_capture_oracle(self):
        import scrublet as upstream
        a = synthetic(300, ['A'] * 150 + ['B'] * 150)
        b = run_scrublet(a, source='X', library_column='library', n_prin_comps=10,
                         expected_doublet_rate={'A': .1, 'B': .15}, threshold={'A': .2, 'B': .3})
        state = np.random.get_state()
        try:
            for label, rate, threshold in [('A', .1, .2), ('B', .15, .3)]:
                ids = a.obs_names[a.obs.library == label].sort_values()
                old = upstream.Scrublet(a[ids].X, random_state=_library_seed(42, label), expected_doublet_rate=rate)
                scores, _ = old.scrub_doublets(n_prin_comps=10)
                calls = old.call_doublets(threshold)
                np.testing.assert_array_equal(b.obs.loc[ids, 'scrublet_score'], scores)
                np.testing.assert_array_equal(b.obs.loc[ids, 'scrublet_class'].eq('doublet'), calls)
        finally:
            np.random.set_state(state)

    def test_denied_external_packages(self):
        # Fresh isolated interpreter: deny imports AND external version lookups.
        script = Path(__file__).with_name('scrublet_isolated_probe.py')
        result = subprocess.run([sys.executable, '-B', '-I', str(script), str(Path(__file__).parents[1])],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn('ISOLATED_CONTRACT_OK', result.stdout)


if __name__ == '__main__':
    unittest.main()
