"""Synthetic-only quadrature oracle, boundary and solver stability tests; no R."""
import unittest
from unittest.mock import patch

import numpy as np
from scipy.integrate import quad
from scipy.special import gammaln, ndtr
from scipy.interpolate import CubicSpline

from sctidy._vendor.rctd import likelihood, tables, fit
from sctidy._vendor.rctd.extension import official_row, extended_spline
from tests.spatial.test_spatial_deconvolution import fixture, run


def integral_oracle(k, lam, sigma):
    """Independent adaptive integral of P, P', P'' split at density joins."""
    sigma /= 100
    a = 4 / 9 * np.exp(-4.5) / np.sqrt(2 * np.pi)
    c = 7 / 3
    normalizer = 1 / (1 + 2 * (a / (3 - c) - ndtr(-3)))
    def integrand(z, order):
        u = z / sigma
        density = (np.exp(-u*u/2) / np.sqrt(2*np.pi) if abs(u) < 3
                   else a / (abs(u)-c)**2) * normalizer / sigma
        rate = np.exp(z)
        p = np.exp(-lam*rate + k*(np.log(lam)+z) - gammaln(k+1)) * density
        d = k/lam-rate
        return p * (1 if order == 0 else d if order == 1 else d*d-k/lam**2)
    # Resolve the increasingly narrow Poisson peak independently of production
    # quadrature; a single long adaptive interval can miss it at K=1000.
    peak = np.log(k / lam)
    width = 1 / np.sqrt(k)
    cuts = sorted(set([-20, -3*sigma, 0, 3*sigma, 20] +
                      [float(np.clip(peak + d*width, -20, 20))
                       for d in (-12, -6, -2, 0, 2, 6, 12)]))
    values = [sum(quad(integrand, lo, hi, args=(order,), epsabs=1e-16,
                       epsrel=2e-9, limit=300)[0] for lo,hi in zip(cuts,cuts[1:]))
              for order in range(3)]
    p, dp, ddp = values
    return np.array([np.log(p), dp/p, ddp/p-(dp/p)**2])


class TestCountExtension(unittest.TestCase):
    def test_official_row_agreement(self):
        sigmas, x, q = tables()
        for sigma in (10,21,100,200):
            for count in (0,1,100,101,102):
                np.testing.assert_allclose(official_row(count,sigma,x),
                    q[np.flatnonzero(sigmas==sigma)[0],count], atol=3e-12,rtol=0)

    def test_independent_adaptive_integration(self):
        for sigma in (10,21,100,200):
            for count in (101,200,500,999,1000):
                for lam in (.0001,2.,80.,200.,500.,999.,1000.,1599.):
                    got = np.array(likelihood([count],[lam],sigma))[:,0]
                    oracle = integral_oracle(count,lam,sigma)
                    # Natural-spline interpolation and finite .004 quadrature
                    # differ from the independent adaptive integral, not an NB fit.
                    np.testing.assert_allclose(got[0],oracle[0],atol=.003,rtol=0)
                    if lam > .0001:
                        np.testing.assert_allclose(got[1:],oracle[1:],atol=3e-4,rtol=.02)

    def test_full_official_sigma_grid(self):
        expected = np.r_[np.arange(10, 71), np.arange(72, 201, 2)]
        np.testing.assert_array_equal(tables()[0], expected)
        lam = np.array([.0001, 2., 80., 200., 500., 999., 1000., 1599.9999])
        for sigma in expected:
            for count in (101, 200, 500, 999, 1000):
                values = likelihood(np.full(lam.shape, count), lam, int(sigma))
                self.assertTrue(np.isfinite(values).all(), (count, sigma))

    def test_cache_bound_and_eviction(self):
        from sctidy._vendor.rctd.extension import SPLINE_CACHE_ROWS
        extended_spline.cache_clear()
        x = tables()[1]
        with patch('sctidy._vendor.rctd.extension.official_row', return_value=-np.log1p(x)):
            for sigma in (10, 11, 12):
                for count in range(101, 1001):
                    extended_spline(count, sigma)
            self.assertEqual(extended_spline.cache_info().currsize, SPLINE_CACHE_ROWS)
            before = extended_spline.cache_info()
            extended_spline(1000, 12)
            self.assertEqual(extended_spline.cache_info().hits, before.hits + 1)
            extended_spline(101, 10)
            self.assertEqual(extended_spline.cache_info().misses, before.misses + 1)
        # Mock rows must never survive into another numerical or public-fit test.
        extended_spline.cache_clear()

    def test_count_boundary_and_lambda_continuity(self):
        sigmas,x,q=tables()
        lam=np.array([.0001,.02,5.,100.,1599.])
        for count in (100,101,102):
            old=CubicSpline(x,q[np.flatnonzero(sigmas==21)[0],count],bc_type='natural')
            got=likelihood(np.full(len(lam),count),lam,21)
            for order in range(3):
                np.testing.assert_allclose(got[order],old(lam,order),atol=1e-7,rtol=1e-8)
        knots=x[(x>1)&(x<300)][::30]
        for count in (101,200):
            h=1e-5
            v,d1,d2=likelihood(np.full(len(knots),count),knots,21)
            plus=likelihood(np.full(len(knots),count),knots+h,21)
            minus=likelihood(np.full(len(knots),count),knots-h,21)
            np.testing.assert_allclose(d1,(plus[0]-minus[0])/(2*h),atol=1e-6,rtol=1e-5)
            np.testing.assert_allclose(d2,(plus[1]-minus[1])/(2*h),atol=1e-5,rtol=1e-4)

    def test_extremes_and_validation(self):
        for count in (0,101,200):
            for lam in (0,1e-300,1600,1e300):
                self.assertTrue(np.isfinite(likelihood([count],[lam],200)).all())
        for y in (-1,.1,np.nan,np.inf):
            with self.assertRaises(ValueError): likelihood([y],[1],21)
        # spacexr calc_Q_all truncates Y > K_val (1000) to K_val; bitwise identical rows.
        lam = np.array([1e-4, 2., 80., 999., 1599.])
        cap = likelihood(np.full(5, 1000), lam, 21)
        for y in (1001, 1832, 10**6):
            for got, want in zip(likelihood(np.full(5, y), lam, 21), cap):
                np.testing.assert_array_equal(got, want)
        for lam in (-1,np.nan,np.inf):
            with self.assertRaises(ValueError): likelihood([101],[lam],21)
        for sigma in (True,21.5,0,201):
            with self.assertRaises(ValueError): likelihood([101],[1],sigma)

    def test_qp_and_iteration_diagnostics(self):
        s=np.ones((12,3))*10; y=np.full(12,10)
        w,ok,n=fit(s,y,1000)
        self.assertTrue(np.isfinite(w).all()); self.assertTrue((w>=0).all())
        w,ok,n=fit(s,y,1000,iterations=1,tolerance=1e-12)
        self.assertFalse(ok); self.assertEqual(n,1)
        for value in (np.nan,np.inf,-1):
            bad=s.copy();bad[0,0]=value
            with self.assertRaises(ValueError): fit(bad,y,1000)
        # Batch 20: the exact active-set QP replaces SLSQP; its failures still raise from fit.
        with patch('sctidy._vendor.rctd.cho_solve',side_effect=lambda c,b,**k: np.full(np.shape(b),np.nan)):
            with self.assertRaisesRegex(RuntimeError,'KKT verification failed'): fit(s,y,1000)
        with patch('sctidy._vendor.rctd.cho_factor',side_effect=np.linalg.LinAlgError('synthetic failure')):
            with self.assertRaisesRegex(RuntimeError,'not positive definite'): fit(s,y,1000)

    def test_dense_budget_before_allocation(self):
        with patch('sctidy.spatial.deconvolution._dense',side_effect=AssertionError('allocated')):
            with self.assertRaisesRegex(ValueError,'max_dense_bytes'):
                run(*fixture(),max_dense_bytes=1)


    def test_dense_budget_counts_only_densified_genes(self):
        # 2000 extra unexpressed common genes never reach the dense fit; a budget
        # below spots x common genes (6 x 2030) still runs, bit-identically.
        import anndata as ad
        import pandas as pd
        from scipy import sparse
        r, a = fixture()
        extra = [f'z{i}' for i in range(2000)]
        def widen(x):
            out = ad.AnnData(sparse.hstack([x.X, sparse.csr_matrix((x.n_obs, len(extra)))]).tocsr(),
                             obs=x.obs.copy(), var=pd.DataFrame(index=list(x.var_names)+extra))
            out.obsm.update(x.obsm)
            return out
        r, a = widen(r), widen(a)
        small = 5000
        self.assertGreater(a.n_obs*a.n_vars, small)
        z_small = run(r, a, max_dense_bytes=8 * small)
        z_default = run(r, a)
        np.testing.assert_array_equal(z_small['weights'].to_numpy(), z_default['weights'].to_numpy())
        self.assertEqual(z_small['fit'], z_default['fit'])


if __name__ == '__main__':
    unittest.main()
