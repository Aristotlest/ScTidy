"""Synthetic contracts and offline-frozen real spacexr numerical oracle."""
import unittest
import warnings
import numpy as np
import pandas as pd
import anndata as ad
from scipy import sparse
from sctidy.spatial_deconvolution import run_rctd
from sctidy._vendor.rctd import likelihood


def fixture():
    rng = np.random.default_rng(81)
    p = np.ones((30, 2)); p[:15, 0] = 8; p[15:, 1] = 8
    p /= p.sum(axis=0)
    rc = np.array([rng.multinomial(1500, p[:, i//25]) for i in range(50)])
    w = np.array([[.9,.1],[.7,.3],[.5,.5],[.3,.7],[.1,.9],[.8,.2]])
    pr = (w @ p.T)*np.linspace(.7, 1.3, 30); pr /= pr.sum(axis=1)[:, None]
    y = np.array([rng.multinomial(1200, v) for v in pr])
    r = ad.AnnData(sparse.csr_matrix(rc), obs=pd.DataFrame({'type':['A']*25+['B']*25}, index=[f'c{i}' for i in range(50)]), var=pd.DataFrame(index=[f'g{i}' for i in range(30)]))
    a = ad.AnnData(sparse.csr_matrix(y), obs=pd.DataFrame({'lib':['L']*6},index=[f's{i}' for i in range(6)]),var=r.var.copy())
    a.obsm['spatial'] = np.arange(12).reshape(6,2)
    return r, a


def run(r, a, **kw):
    args = dict(cell_type_column='type', reference_source='X', spatial_source='X', coordinate_key='spatial',library_column='lib',library='L', units='um')
    args.update(kw)
    return run_rctd(r, a, **args)


class TestRCTD(unittest.TestCase):
    def test_real_r_full_oracle(self):
        r, a = fixture(); before = a.copy()
        with warnings.catch_warnings(record=True) as caught:
            z = run(r, a)
        self.assertEqual(len(caught), 0)
        # Frozen official spacexr 2.2.1 oracle. Batch 20 (exact bounded QP + L1 stopping) reproduces
        # it to ~2e-15; atol 1e-10 leaves headroom for CPU-dependent last bits. The former SLSQP/L2
        # port was frozen separately at atol 1e-6 and matched R to 7e-4.
        expected_r = np.array([[.8254933204483,.166257036577869], [.607754736590156,.38197500895963], [.375130718550962,.613131477001874], [.251357024073124,.735978403513248], [.0470475156144216,.940772215108778], [.707896855000023,.277365307451265]])
        np.testing.assert_allclose(z['weights'], expected_r, rtol=0, atol=1e-10)
        self.assertEqual(z['fit']['sigma'], .21)
        self.assertTrue(z['fit']['all_converged'])
        self.assertGreater(np.ptp(z['platform']), .1)
        self.assertEqual((a.X != before.X).nnz, 0)
        pd.testing.assert_frame_equal(a.obs, before.obs)

    def test_feature_order_and_raw(self):
        r, a = fixture(); r.raw = r.copy(); r.X = r.X*.1
        z = run(r, a[:, ::-1].copy(), reference_source='raw')
        base = run(fixture()[0], fixture()[1])
        np.testing.assert_allclose(z['weights'], base['weights'], atol=1e-9)

    def test_filtered_and_other_library_na(self):
        r, a = fixture(); a.obs.loc['s0','lib'] = 'other'; a.X[1] = 0
        z = run(r, a)
        self.assertTrue(z['weights'].loc[['s0','s1']].isna().all().all())
        self.assertEqual(z['diagnostics'].loc['s0','status'], 'other_library')

    def test_no_fake_modes(self):
        for mode in ['singlet', 'unknown', None]:
            with self.assertRaises(ValueError): run(*fixture(),mode=mode)

    def test_bad_counts(self):
        for v in [-1, .5, np.nan, np.inf]:
            r,a=fixture(); a.X=a.X.astype(float); a.X[0,0]=v
            with self.assertRaises(ValueError): run(r,a)

    def test_bad_labels(self):
        r,a=fixture(); r.obs.loc['c0','type']=None
        with self.assertRaises(ValueError): run(r,a)

    def test_zero_reference(self):
        # spacexr Reference(min_UMI = 100) drops the zero-UMI cell, leaving type A with 24 < 25 cells.
        r,a=fixture(); r.X[0]=0
        with self.assertRaisesRegex(ValueError, r'>=25 cells with UMI >= 100 per cell type.*below: A \(24\)'): run(r,a)

    def test_reference_cells_below_min_umi_are_excluded(self):
        # Zero- and 99-UMI cells are dropped as by spacexr Reference(); a 100-UMI cell is kept.
        r,a=fixture(); base=run(r,a)
        extra=np.zeros((3,30)); extra[1,:3]=33; extra[2,:4]=25   # 0, 99 and 100 UMI
        rr=ad.AnnData(sparse.vstack([r.X, sparse.csr_matrix(extra)]).tocsr(),
                      obs=pd.DataFrame({'type':['A']*25+['B']*25+['A','B','A']}, index=[f'c{i}' for i in range(53)]),
                      var=r.var.copy())
        np.testing.assert_array_equal(np.asarray(rr.X.sum(axis=1)).ravel()[50:], [0, 99, 100])
        z=run(rr[:52].copy(),a)
        pd.testing.assert_frame_equal(z['weights'], base['weights'])
        pd.testing.assert_frame_equal(z['profiles'], base['profiles'])
        self.assertEqual((z['fit']['reference_cells'], z['fit']['reference_cells_below_min_umi'],
                          z['fit']['reference_cells_per_type'], z['fit']['reference_dropped_types']),
                         (50, 2, {'A': 25, 'B': 25}, []))
        self.assertEqual(base['fit']['reference_cells_below_min_umi'], 0)
        z=run(rr,a)
        self.assertEqual(z['fit']['reference_cells_per_type'], {'A': 26, 'B': 25})
        self.assertFalse(np.allclose(z['profiles'], base['profiles'], rtol=1e-6, atol=0))
        r,a=fixture(); r.X=r.X.multiply(0).tocsr()
        with self.assertRaisesRegex(ValueError, 'no reference cell has UMI >= 100'): run(r,a)

    def test_coordinates_and_library(self):
        r,a=fixture(); a.obsm['spatial']=a.obsm['spatial'].astype(float); a.obsm['spatial'][0,0]=np.nan
        with self.assertRaises(ValueError): run(r,a)
        with self.assertRaises(ValueError): run(*fixture(),library='absent')

    def test_budget_and_genes(self):
        with self.assertRaises(ValueError): run(*fixture(),max_dense_bytes=1)
        with self.assertRaises(ValueError): run(*fixture(),genes=['missing'])
        with self.assertRaises(ValueError): run(*fixture(),genes=['g0','g0'])

    def test_large_counts_extended_and_budget(self):
        r,a=fixture()
        # 30 high entries, including the exact supported boundary in each fit.
        a.X = a.X.toarray()
        a.X[:, :5] = np.array([101, 200, 500, 999, 1000])
        before = a.copy()
        for mode in ('full', 'doublet', 'multi'):
            z = run(r, a, mode=mode)
            self.assertTrue(np.isfinite(z['weights'].to_numpy()).all())
            self.assertEqual(z['diagnostics'].loc['s0','status'], 'fitted')
            self.assertIn('g0', z['fit']['regression_genes'])
            if mode != 'full':
                np.testing.assert_allclose(z['weights'].sum(axis=1),1,atol=1e-14)
        np.testing.assert_array_equal(a.X, before.X)
        pd.testing.assert_frame_equal(a.obs,before.obs)
        np.testing.assert_array_equal(a.obsm['spatial'],before.obsm['spatial'])
        self.assertEqual(z['fit']['count_range'], (0, 1000))
        self.assertEqual(z['fit']['high_count_entries'], 30)
        self.assertEqual(z['fit']['count_cap'], 1000)
        self.assertEqual((z['fit']['truncated_entries'], z['fit']['truncated_spots'],
                          z['fit']['truncated_genes']), (0, 0, []))
        # spacexr K_val truncation: 1001 is fitted as 1000 (non-bulk only), not rejected.
        for mode in ('full', 'doublet', 'multi'):
            r,a=fixture(); a.X[0,0]=1001; before=a.copy()
            z = run(r,a,mode=mode,return_type='both')
            self.assertEqual((z['rctd']['fit']['truncated_entries'], z['rctd']['fit']['truncated_spots'],
                              z['rctd']['fit']['truncated_genes']), (1, 1, ['g0']))
            self.assertEqual(z['rctd']['diagnostics'].loc['s0','status'], 'fitted')
            self.assertEqual((a.X != before.X).nnz, 0)
            pd.testing.assert_frame_equal(a.obs,before.obs)
            np.testing.assert_array_equal(a.obsm['spatial'],before.obsm['spatial'])
        self.assertTrue(np.isfinite(likelihood(np.full(100,1000),np.full(100,2.),21)).all())
        with self.assertRaises(ValueError):
            likelihood(np.array([101.5]),np.array([2.]),21)

    def test_real_r_likelihood_boundaries(self):
        actual = likelihood(np.array([0,1,20,100]), np.array([.0001,.1,5.,80.]), 21)
        expected = [
            [-.0001759563515668,-2.38622945059778,-10.0010463250145,-4.5113641823613],
            [-1.09035644118539,8.92384934534914,.946347755270942,.0503908533505881],
            [0.,-99.957261679204,.382702695105044,-.0034944478112136]]
        np.testing.assert_allclose(actual, expected, atol=3e-12, rtol=1e-12)

    def test_likelihood_derivatives(self):
        y=np.array([0,1,20,100]); x=np.array([.02,.1,5.,80.]); h=1e-5
        v,d1,d2=likelihood(y,x,21)
        np.testing.assert_allclose(d1,(likelihood(y,x+h,21)[0]-likelihood(y,x-h,21)[0])/(2*h),rtol=1e-5,atol=1e-6)
        np.testing.assert_allclose(d2,(likelihood(y,x+h,21)[1]-likelihood(y,x-h,21)[1])/(2*h),rtol=1e-5,atol=1e-5)

if __name__ == '__main__': unittest.main()
