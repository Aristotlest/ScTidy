"""Synthetic regression tests for UMAP graph-source representation protection."""
import importlib
from pathlib import Path
import pickle
import sys
import unittest
from unittest.mock import patch
import warnings

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


class UmapSourceProtectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            cls.ad = importlib.import_module('anndata')
            cls.np = importlib.import_module('numpy')
            cls.sc = importlib.import_module('scanpy')
            importlib.import_module('umap')
            importlib.import_module('scipy.sparse')
            importlib.import_module('pandas')
        except ImportError as exc:
            raise unittest.SkipTest(f'Optional UMAP dependencies unavailable: {exc}') from exc
        cls.dim = importlib.import_module('sctidy.pp.dimensionality')
        cls.graphs = {}
        for native in (False, True):
            for neighbors_key in ('neighbors', 'custom_knn'):
                cls.graphs[native, neighbors_key] = cls._make_graph(native, neighbors_key)

    @classmethod
    def _make_graph(cls, native, neighbors_key, use_rep='X_alt'):
        rng = cls.np.random.default_rng(402)
        a = cls.ad.AnnData(rng.random((12, 6)))
        a.obsm[use_rep] = rng.random((12, 3))
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', UserWarning)
            if native:
                cls.sc.pp.neighbors(
                    a, use_rep=use_rep, n_neighbors=3,
                    key_added=None if neighbors_key == 'neighbors' else neighbors_key)
            else:
                cls.dim.build_neighbors(
                    a, route='scanpy', reduction=use_rep[2:].lower(), n_neighbors=3, key_added=neighbors_key, inplace=True)
        return a

    def _assert_rejected(self, graph, neighbors_key, key_added):
        for copy in (False, True):
            for overwrite in (False, True):
                with self.subTest(copy=copy, overwrite=overwrite):
                    a = graph.copy()
                    before = pickle.dumps(a)
                    # Rejection must happen before either the backend or commit.
                    with patch.object(self.sc.tl, 'umap') as backend, \
                            patch.object(self.dim, '_finish') as commit:
                        with self.assertRaisesRegex(
                                ValueError, 'source representation.*different key_added'):
                            self.dim.run_scanpy_umap(
                                a, neighbors_key=neighbors_key, key_added=key_added,
                                inplace=not copy, overwrite=overwrite)
                        backend.assert_not_called()
                        commit.assert_not_called()
                    self.assertEqual(pickle.dumps(a), before)

    def test_source_collision_rejected_for_all_flags_and_graph_schemas(self):
        for (native, neighbors_key), graph in self.graphs.items():
            with self.subTest(native=native, neighbors_key=neighbors_key):
                self._assert_rejected(graph, neighbors_key, 'alt')

    def test_default_umap_source_is_also_protected(self):
        for native in (False, True):
            with self.subTest(native=native):
                graph = self._make_graph(native, 'neighbors', use_rep='X_umap')
                self._assert_rejected(graph, 'neighbors', 'umap')

    def _assert_graph_and_source_equal(self, result, original, neighbors_key):
        self.assertEqual(pickle.dumps(result.uns[neighbors_key]),
                         pickle.dumps(original.uns[neighbors_key]))
        rep = original.uns[neighbors_key]['params']['use_rep']
        self.np.testing.assert_array_equal(result.obsm[rep], original.obsm[rep])
        self.np.testing.assert_array_equal(result.X, original.X)
        self.assertEqual(set(result.obsp), set(original.obsp))
        for name in original.obsp:
            left, right = result.obsp[name], original.obsp[name]
            self.assertIs(type(left), type(right))
            self.assertEqual(left.shape, right.shape)
            for attr in ('data', 'indices', 'indptr'):
                self.np.testing.assert_array_equal(getattr(left, attr), getattr(right, attr))

    def test_other_output_keys_and_same_name_recomputation_are_allowed(self):
        for (native, neighbors_key), graph in self.graphs.items():
            for key_added in ('umap', 'custom_embedding'):
                for copy in (False, True):
                    with self.subTest(native=native, neighbors_key=neighbors_key,
                                      key_added=key_added, copy=copy):
                        a = graph.copy()
                        before = pickle.dumps(a)
                        first = self.dim.run_scanpy_umap(
                            a, neighbors_key=neighbors_key, key_added=key_added, inplace=not copy)
                        self.assertEqual(first is a, not copy)
                        if copy:
                            self.assertEqual(pickle.dumps(a), before)
                        self._assert_graph_and_source_equal(first, graph, neighbors_key)
                        before_recompute = pickle.dumps(first)
                        result = self.dim.run_scanpy_umap(
                            first, neighbors_key=neighbors_key, key_added=key_added,
                            inplace=not copy, overwrite=True)
                        self.assertEqual(result is first, not copy)
                        if copy:
                            self.assertEqual(pickle.dumps(first), before_recompute)
                        self._assert_graph_and_source_equal(result, graph, neighbors_key)
                        coords = result.obsm['X_' + key_added]
                        self.assertEqual(coords.shape, (12, 2))
                        self.assertTrue(self.np.isfinite(coords).all())
                        self.assertEqual(result.uns[key_added]['params']['init_pos'], 'random')
                        self.assertEqual(result.uns[key_added]['params']['maxiter'], 200)

    def test_graph_schema_validation_is_preserved(self):
        for key_added in ('alt', 'custom_embedding'):
            a = self.graphs[False, 'neighbors'].copy()
            a.uns['neighbors']['params']['method'] = 'invalid'
            before = pickle.dumps(a)
            with self.subTest(key_added=key_added), self.assertRaisesRegex(
                    ValueError, "method='umap'"):
                self.dim.run_scanpy_umap(a, neighbors_key='neighbors',
                                  key_added=key_added, overwrite=True)
            self.assertEqual(pickle.dumps(a), before)


if __name__ == '__main__':
    unittest.main()
