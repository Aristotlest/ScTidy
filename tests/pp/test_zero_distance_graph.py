"""Synthetic regression tests for valid zero-distance neighbors graphs."""
import importlib
from pathlib import Path
import pickle
import sys
import unittest
import warnings

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


class ZeroDistanceGraphTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            cls.ad = importlib.import_module('anndata')
            cls.np = importlib.import_module('numpy')
            cls.sparse = importlib.import_module('scipy.sparse')
            for name in ('pandas', 'scanpy', 'umap', 'igraph'):
                importlib.import_module(name)
        except ImportError as exc:
            raise unittest.SkipTest(f'Optional graph dependencies unavailable: {exc}') from exc
        cls.dim = importlib.import_module('sctidy.pp.dimensionality')
        cls.gc = importlib.import_module('sctidy.clustering.graph_clusters')

    def _make_graph(self, empty_distances=False):
        source = self.ad.AnnData(self.np.ones((8, 3)))
        source.obsm['rep'] = self.np.zeros((8, 2))
        before = pickle.dumps(source)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', UserWarning)
            graph = self.dim.build_neighbors(
                source, route='scanpy', reduction='rep', n_neighbors=3, inplace=False)
        self.assertIsNot(graph, source)
        self.assertEqual(pickle.dumps(source), before)
        self.assertFalse(self.np.any(graph.obsp['distances'].data != 0))
        self.assertTrue(self.np.any(graph.obsp['connectivities'].data > 0))
        if empty_distances:
            graph.obsp['distances'] = self.sparse.csr_matrix((8, 8))
            self.assertEqual(graph.obsp['distances'].nnz, 0)
        return graph

    def _assert_success(self, empty_distances=False):
        graph = self._make_graph(empty_distances)
        before = pickle.dumps(graph)
        for operation in (self.dim.run_scanpy_umap, self.gc._cluster_leiden):
            with self.subTest(operation=operation.__name__):
                result = operation(graph, neighbors_key='neighbors', inplace=False)
                self.assertIsNot(result, graph)
                if operation is self.dim.run_scanpy_umap:
                    self.assertEqual(result.obsm['X_umap'].shape, (8, 2))
                    self.assertTrue(self.np.isfinite(result.obsm['X_umap']).all())
                else:
                    self.assertEqual(len(result.obs['scanpy_leiden_res_1_0']), 8)
                    self.assertTrue(result.obs['scanpy_leiden_res_1_0'].notna().all())
                self.assertEqual(pickle.dumps(graph), before)

    def _assert_empty_connectivity_rejected(self, empty_distances=False):
        graph = self._make_graph(empty_distances)
        graph.obsp['connectivities'] = self.sparse.csr_matrix((8, 8))
        before = pickle.dumps(graph)
        for operation in (self.dim.run_scanpy_umap, self.gc._cluster_leiden):
            with self.subTest(operation=operation.__name__):
                with self.assertRaisesRegex(ValueError, 'positive connections'):
                    operation(graph, neighbors_key='neighbors', inplace=False)
                self.assertEqual(pickle.dumps(graph), before)

    def test_native_zero_distances_succeed_without_mutating_input(self):
        self._assert_success()

    def test_empty_csr_distances_succeed_without_mutating_input(self):
        self._assert_success(empty_distances=True)

    def test_native_zero_distances_still_require_connectivity(self):
        self._assert_empty_connectivity_rejected()

    def test_empty_csr_distances_still_require_connectivity(self):
        self._assert_empty_connectivity_rejected(empty_distances=True)


if __name__ == '__main__':
    unittest.main()
