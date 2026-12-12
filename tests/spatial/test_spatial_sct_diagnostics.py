"""Independent score/closed-form and gene-axis diagnostic coverage; no R."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import anndata as ad
import numpy as np
from scipy import sparse
from scipy.special import digamma

from sctidy._kernels import sct_kernels as kernels
from sctidy.spatial.sct import sctransform_nb
from tests.spatial.test_spatial_sct import fixture


def run(a, **kwargs):
    options = dict(source='X', library_column=None, covariates=[], random_seed=812)
    options.update(kwargs)
    return sctransform_nb(a, **options)


class TestSCTDiagnostics(unittest.TestCase):
    def test_two_group_closed_form_poisson_and_fixed_theta(self):
        # A saturated two-depth model has group means as its exact MLE, also
        # for NB with fixed theta. This oracle does not use fitted coefficients.
        y = np.array([1, 3, 2, 2, 5, 9, 6, 8], dtype=float)
        depth = np.repeat([10., 100.], 4)
        design = np.column_stack([np.ones(8), np.log10(depth)])
        expected_slope = np.log(y[4:].mean()/y[:4].mean())
        expected_beta = [np.log(y[:4].mean())-expected_slope, expected_slope]
        for theta in (np.inf, 3.):
            diag = {}
            beta, mu, limited = kernels._glm_nb_log(y, design, theta, diagnostics=diag)
            np.testing.assert_allclose(beta, expected_beta, atol=1e-8)
            np.testing.assert_allclose(mu, np.repeat([2., 7.], 4), atol=1e-8)
            score = design.T @ ((y-mu)/(1+mu/theta))
            np.testing.assert_allclose(score, 0, atol=1e-8)
            self.assertFalse(limited)
            self.assertFalse(diag['iteration_limit'])
            self.assertTrue(1 <= diag['iterations'] <= 25)

    def test_raw_nb_independent_score(self):
        # Non-Poisson two-group data: coefficients have a closed-form oracle,
        # theta has an independent NB likelihood score oracle.
        y = np.tile([0., 0., 1., 1., 2., 8.], 10)
        y = np.r_[y, 3*y]
        depth = np.repeat([10., 100.], 60)
        diag = {}
        theta, intercept, slope, limited = kernels._nb(y, depth, diagnostics=diag)
        expected = [np.log(y[:60].mean())-np.log(3), np.log(3)]
        np.testing.assert_allclose([intercept, slope], expected, atol=1e-8)
        mu = np.repeat([y[:60].mean(), y[60:].mean()], 60)
        score = np.sum(digamma(theta+y)-digamma(theta)+np.log(theta)
                       -np.log(theta+mu)+(mu-y)/(theta+mu))
        self.assertLess(abs(score), 1e-7)
        self.assertTrue(np.isfinite(theta) and theta > 0)
        self.assertFalse(limited)
        self.assertFalse(diag['iteration_limit'])
        self.assertTrue(1 <= diag['alternations'] <= 25)
        self.assertTrue(1 <= diag['max_theta_updates'] <= 24)

    def test_boundary_alignment_residual_oracle(self):
        a = fixture()
        counts = a.X.toarray()
        counts[:, 0] = 0
        counts[:, 1] = 1
        counts[:, 2] = 0
        counts[:4, 2] = 1
        a.X = sparse.csr_matrix(counts)
        a.var_names = [f'gene-{j}' for j in range(a.n_vars)]
        out = run(a)
        meta = out.uns['sct_nb']
        diag = meta['diagnostics']['pooled']
        g = diag['gene']
        pars = meta['models']['pooled']
        np.testing.assert_array_equal(meta['gene_names'], a.var_names)
        np.testing.assert_array_equal(g['detected_cells'], (counts > 0).sum(0))
        np.testing.assert_array_equal(g['eligible'], (counts > 0).sum(0) >= 5)
        np.testing.assert_array_equal(g['parameter_valid'], g['eligible'])
        for j in (0, 2):
            self.assertEqual(g['fit_status'][j], 'ineligible')
            self.assertEqual(g['alternations'][j], -1)
            self.assertTrue(np.isnan(g['raw_parameters'][j]).all())
            self.assertTrue(np.isnan(out.layers['sct_residuals'][:, j]).all())
            self.assertEqual(out.layers['sct_corrected'][:, j].nnz, 0)
        self.assertEqual(g['fit_status'][1], 'poisson_replacement')
        self.assertEqual(g['iteration_limit'][1], -1)
        self.assertTrue(np.isnan(g['raw_parameters'][1]).all())
        self.assertTrue(np.isposinf(pars[1, 0]))
        self.assertEqual(pars[1, 2], np.log(10))
        # Independent public-output oracle from source counts and model equation.
        eligible = g['eligible']
        theta, intercept, slope = pars[eligible, :3].T
        depth = counts.sum(1)
        mu = np.exp(intercept + np.log10(depth[:, None])*slope)
        floor = (np.median(counts[:, eligible][counts[:, eligible] > 0])/5)**2
        self.assertEqual(diag['min_variance'], floor)
        pearson = (counts[:, eligible]-mu)/np.sqrt(np.maximum(mu+mu**2/theta, floor))
        clipped = np.clip(pearson, -np.sqrt(a.n_obs/30), np.sqrt(a.n_obs/30))
        expected = clipped-clipped.mean(0)
        np.testing.assert_allclose(out.layers['sct_residuals'][:, eligible], expected, atol=1e-12)
        target = np.exp(np.median(np.log(depth)))
        mu0 = np.exp(intercept+np.log10(target)*slope)
        corrected = np.maximum(0, np.rint(mu0+pearson*np.sqrt(mu0+mu0**2/theta)))
        np.testing.assert_array_equal(out.layers['sct_corrected'][:, eligible].toarray(), corrected)
        self.assertTrue(np.isfinite(expected).all())
        attempted = g['iteration_limit'] >= 0
        self.assertEqual(diag['iteration_flags'], g['iteration_limit'][attempted].sum())
        self.assertTrue(np.isfinite(g['raw_parameters'][attempted]).all())
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'diagnostics.h5ad'
            out.write_h5ad(path)
            restored = ad.read_h5ad(path).uns['sct_nb']['diagnostics']['pooled']['gene']
            for key in g:
                np.testing.assert_equal(restored[key], g[key])

    def test_library_isolation_and_gene_permutation(self):
        a = fixture()
        a.obs['library'] = ['A']*50+['B']*50
        out = run(a, library_column='library')
        for label, rows in [('A', slice(0, 50)), ('B', slice(50, 100))]:
            independent = run(a[rows].copy())
            actual = out.uns['sct_nb']['diagnostics'][label]['gene']
            expected = independent.uns['sct_nb']['diagnostics']['pooled']['gene']
            for key in actual:
                np.testing.assert_equal(actual[key], expected[key])
        permutation = np.random.default_rng(42).permutation(a.n_vars)
        # Reordering features must reorder every gene-level diagnostic, not labels.
        original = run(a)
        reordered = run(a[:, permutation].copy())
        for key, value in original.uns['sct_nb']['diagnostics']['pooled']['gene'].items():
            np.testing.assert_equal(reordered.uns['sct_nb']['diagnostics']['pooled']['gene'][key], value[permutation])

    def test_iteration_limit_distinct_from_failure(self):
        original = kernels._theta_ml

        def flag_limit(y, mu, diagnostics=None):
            theta, _ = original(y, mu, diagnostics=diagnostics)
            if diagnostics is not None:
                diagnostics.update(updates=24, iteration_limit=True)
            return theta, True

        a = fixture()
        with patch.object(kernels, '_theta_ml', side_effect=flag_limit):
            with self.assertWarnsRegex(RuntimeWarning, 'iteration/fallback'):
                out = run(a)
        diag = out.uns['sct_nb']['diagnostics']['pooled']
        g = diag['gene']
        attempted = np.isfinite(g['raw_parameters'][:, 0])
        self.assertTrue((g['fit_status'][attempted] == 'iteration_limit').all())
        self.assertTrue((g['theta_limit'][attempted] == 1).all())
        self.assertTrue((g['max_theta_updates'][attempted] == 24).all())
        self.assertEqual(diag['iteration_flags'], attempted.sum())
        self.assertNotIn('sct_nb', a.uns)
        # Invalid fits are not returned as converged, zero residuals or Poisson.
        for result in ((np.nan, 0., 1., False), (-1., 0., 1., False)):
            with patch.object(kernels, '_nb', return_value=result):
                with self.assertRaisesRegex(ValueError, 'raw parameters'):
                    run(a)
        with patch.object(kernels, '_nb', side_effect=ValueError('numerical failure')):
            with self.assertRaisesRegex(ValueError, 'numerical failure'):
                run(a)
        self.assertNotIn('sct_residuals', a.layers)


if __name__ == '__main__':
    unittest.main()
