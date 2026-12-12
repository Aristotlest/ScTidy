"""Fixture parity for the pure-Python port of R harmony 2.1.0 (backend='harmony_r').

Reference outputs were produced by benchmarks/harmony_r/exporter.R with R 4.6.2,
harmony 2.1.0 and RcppArmadillo 15.8.0.1 (single-threaded OpenBLAS).
"""
import json
import unittest
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

from sctidy.integration import _harmony_r as h
from sctidy._r.random import _RUnif
from sctidy.integration.harmony import run_harmony

F = Path(__file__).parents[1] / 'fixtures' / 'harmony_r' / 'fixture'
PROV = json.loads((F / 'provenance.json').read_text())
N, D = PROV['n_cells'], PROV['dims']
Z = np.fromfile(F / 'Z.f64', '<f8').reshape(N, D)
BATCH = (F / 'batch.txt').read_text().split()
DONOR = (F / 'donor.txt').read_text().split()

CONFIGS = {
    'seurat': dict(random_seed=42, batches=[BATCH], lambda_=1, max_iter_cluster=20,
                   epsilon_cluster=1e-5, epsilon_harmony=0.01),
    'defaults': dict(random_seed=1, batches=[BATCH]),
    'twocov': dict(random_seed=3, batches=[BATCH, DONOR], theta=[2, 1], lambda_=[1, 0.5],
                   max_iter_cluster=20, epsilon_cluster=1e-5),
}


def _reference(name):
    return np.fromfile(F / f'harmony_{name}.f64', '<f8').reshape(N, D)


class HarmonyRPortFixtureTests(unittest.TestCase):
    def test_kmeans_centers_bitwise(self):
        zn = (Z / np.sqrt((Z ** 2).sum(1))[:, None]).T.astype(np.float32)
        got = h._kmeans_centers(zn, 25, h._ArmaRng(_RUnif(7)))
        ref = np.fromfile(F / 'kmeans_centers_seed7_K25.f64', '<f8').reshape(25, D).T
        np.testing.assert_array_equal(np.asarray(got, dtype=np.float64), ref)

    def test_configs_match_r(self):
        for name, cfg in CONFIGS.items():
            with self.subTest(config=name):
                kw = dict(cfg)
                out = h.run_harmony_r(Z, kw.pop('batches'), **kw)
                ref = _reference(name)
                # float32 arithmetic in R vs NumPy summation order: ~1e-5 relative.
                self.assertLess(np.abs(out['embedding'] - ref).max() / np.abs(ref).max(), 1e-4)
                self.assertEqual(list(out['kmeans_rounds']), PROV['configs'][name]['kmeans_rounds'])
                self.assertEqual(out['nclust'], PROV['configs'][name]['K'])
                np.testing.assert_allclose(out['objective_harmony'],
                                           [float(v) for v in PROV['configs'][name]['objective_harmony']],
                                           rtol=1e-4)

    def test_validation(self):
        with self.assertRaises((ValueError, TypeError)):
            h.run_harmony_r(Z, [BATCH[:-1]], random_seed=1)
        with self.assertRaises((ValueError, TypeError)):
            h.run_harmony_r(Z, [BATCH], random_seed=1, theta=[1, 2])


class HarmonyRBackendApiTests(unittest.TestCase):
    def _adata(self):
        a = ad.AnnData(np.zeros((N, 3), dtype=np.float32),
                       obs=pd.DataFrame({'batch': pd.Categorical(BATCH)}, index=[f'c{i}' for i in range(N)]))
        a.obsm['X_pca'] = Z.copy()
        return a

    def test_public_backend_reproduces_seurat_config(self):
        a = self._adata()
        out = run_harmony(a, batch_column='batch', backend='harmony_r', random_seed=42, lamb=1)
        emb = out.obsm['X_pca_harmony']
        ref = _reference('seurat')
        self.assertLess(np.abs(emb - ref).max() / np.abs(ref).max(), 1e-4)
        cfg = out.uns['sctidy']['integration']['run_harmony']
        self.assertEqual(cfg['backend'], 'harmony_r')
        self.assertEqual(cfg['backend_version'], h.VERSION)
        self.assertEqual(cfg['epsilon_harmony'], 1e-2)
        self.assertIn(cfg['convergence'], ('converged', 'max_iter_reached'))
        self.assertNotIn('X_pca_harmony', a.obsm)

    def test_backend_validation(self):
        a = self._adata()
        with self.assertRaises(ValueError):
            run_harmony(a, batch_column='batch', backend='nope')
        with self.assertRaises(ValueError):
            run_harmony(a, batch_column='batch', backend='harmony_r', random_seed=2 ** 31)


if __name__ == '__main__':
    unittest.main()
