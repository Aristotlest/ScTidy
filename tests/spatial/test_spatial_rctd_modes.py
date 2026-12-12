"""Restricted mode contracts; real frozen R outputs plus synthetic boundaries."""
import unittest
from unittest.mock import patch
import warnings

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

from tests.spatial.test_spatial_deconvolution import fixture, run
from sctidy._vendor.rctd.modes import restricted


def multi_fixture():
    rng = np.random.default_rng(219)
    p = np.ones((60, 4))
    for k in range(4):
        p[k*15:(k+1)*15, k] = 12
    p /= p.sum(axis=0)
    rc = np.array([rng.multinomial(1400, p[:, i//25]) for i in range(100)])
    mixtures = np.array([[1,0,0,0], [.5,.5,0,0], [.34,.33,.33,0], [.25]*4,
                         [0,0,.1,.9], [.7,0,.3,0]])
    q = (mixtures @ p.T)*np.linspace(.75,1.25,60)
    q /= q.sum(axis=1)[:,None]
    y = np.array([rng.multinomial(1000, v) for v in q])
    r = ad.AnnData(sparse.csr_matrix(rc), obs=pd.DataFrame({'type':np.repeat(list('ABCD'),25)},index=[f'c{i}' for i in range(100)]),var=pd.DataFrame(index=[f'g{i}' for i in range(60)]))
    a = ad.AnnData(sparse.csr_matrix(y), obs=pd.DataFrame({'lib':['L']*6},index=[f's{i}' for i in range(6)]),var=r.var.copy())
    a.obsm['spatial'] = np.arange(12).reshape(6,2)
    return r,a


class TestRestrictedModes(unittest.TestCase):
    def test_real_r_two_types(self):
        # Live spacexr 2.2.1 (r46, 2026-11-30) weights_doublet / multi sub_weights; the exact
        # QP + L1 port matches to <1e-14, and atol 1e-10 leaves headroom for CPU-dependent last
        # bits. The former 5-decimal values (.83233,...) were 3e-5 off R.
        expected = np.array([[.83235999321805,.16764000678195],[.614061302413977,.385938697586023],
                             [.379586227459721,.620413772540279],[.254581185937578,.745418814062422],
                             [.047627633009487,.952372366990513],[.718485781732252,.281514218267748]])
        for mode in ('doublet','multi'):
            z = run(*fixture(),mode=mode)
            target = expected.copy()
            if mode == 'multi':
                target[4] = [0,1]
            np.testing.assert_allclose(z['weights'],target,rtol=0,atol=1e-10)
            np.testing.assert_allclose(z['weights'].sum(axis=1),1,atol=1e-14)
            self.assertEqual(z['fit']['mode'],mode)
            self.assertEqual(z['fit']['class_mapping'],'identity')
            if mode == 'doublet':
                self.assertEqual(z['diagnostics'].loc['s4','spot_class'],'singlet')
                # Classification does not discard the second fitted component.
                self.assertGreater(z['weights'].loc['s4','A'],0)

    def test_real_r_four_types(self):
        expected = {
            'doublet': [[.957960055,0,0,.042039945],[.413710822,.586289178,0,0],
                        [0,.430269068,.569730932,0],[0,0,.335943993,.664056007],
                        [0,0,.086876616,.913123384],[.621346986,0,.378653014,0]],
            'multi': [[1,0,0,0],[.413710822,.586289178,0,0],
                      [.289166898,.325596687,.385236415,0],[0,0,0,1],
                      [0,0,0,1],[.621346986,0,.378653014,0]]}
        for mode in ('doublet','multi'):
            with self.assertWarnsRegex(RuntimeWarning,'iteration limits'):
                z=run(*multi_fixture(),mode=mode)
            # R values are rounded to 9 decimals (rounding error <= 5e-10).
            np.testing.assert_allclose(z['weights'],expected[mode],rtol=0,atol=1e-9)
            self.assertTrue(z['diagnostics']['conv_all'].all())
            self.assertTrue(z['diagnostics']['conv_sub'].all())
            self.assertFalse(z['diagnostics']['score_converged'].all())
            if mode == 'multi':
                self.assertEqual(z['diagnostics'].loc['s2','cell_types'],('C','B','A'))
            else:
                self.assertEqual(z['diagnostics']['spot_class'].tolist(),
                                 ['singlet','doublet_certain','doublet_certain','singlet','singlet','doublet_certain'])

    def test_modes_sparse_dense_raw_and_nonmutation(self):
        for mode in ('doublet','multi'):
            r,a = fixture()
            r.obs['type'] = r.obs['type'].astype('category')
            a.obs['lib'] = a.obs['lib'].astype('category')
            a.uns['nested'] = {'x':np.array([1,2])}
            r.raw = r.copy(); a.raw = a.copy()
            r.X = r.X*.1; a.X = a.X*.1
            rb,ab = r.copy(),a.copy()
            z = run(r,a,mode=mode,reference_source='raw',spatial_source='raw')
            rd,sd = fixture(); rd.X=rd.X.toarray(); sd.X=sd.X.toarray()
            dense = run(rd,sd,mode=mode)
            np.testing.assert_allclose(z['weights'],dense['weights'],atol=1e-10)
            for obj,before in [(r,rb),(a,ab)]:
                self.assertEqual((obj.X != before.X).nnz,0)
                self.assertEqual((obj.raw.X != before.raw.X).nnz,0)
                pd.testing.assert_frame_equal(obj.obs,before.obs)
                pd.testing.assert_frame_equal(obj.var,before.var)
            np.testing.assert_array_equal(a.obsm['spatial'],ab.obsm['spatial'])
            np.testing.assert_array_equal(a.uns['nested']['x'],[1,2])

    def test_filtered_na_and_type_support(self):
        for mode in ('doublet','multi'):
            r,a=multi_fixture(); a.obs.loc['s0','lib']='other'; a.X[1]=0
            z=run(r,a,mode=mode)
            self.assertTrue(z['weights'].iloc[:2].isna().all().all())
            self.assertTrue(z['diagnostics']['min_score'].iloc[:2].isna().all())
            self.assertTrue((z['weights'].iloc[2:].gt(0).sum(axis=1) <= (2 if mode=='doublet' else 4)).all())
            limited=run(*multi_fixture(),mode='multi',max_multi_types=1)
            self.assertTrue((limited['weights'].gt(0).sum(axis=1)==1).all())

    def test_parameter_bounds(self):
        for name,values in [('max_multi_types',[0,1.2,True]),
                            ('confidence_threshold',[0,-1,np.inf,True,'x']),
                            ('doublet_threshold',[0,np.nan,False])]:
            for value in values:
                with self.assertRaises(ValueError):
                    run(*fixture(),mode='multi',**{name:value})
        with self.assertRaisesRegex(ValueError,'no singlet mode'):
            run(*fixture(),mode='singlet')

    def test_no_candidates_and_failed_normalization(self):
        s=np.ones((12,3)); y=np.ones(12)
        with patch('sctidy._vendor.rctd.modes.fit',return_value=(np.zeros(3),True,1)):
            with self.assertRaisesRegex(RuntimeError,'no cell types'):
                restricted(s,y,1000,21,'multi')
        # Doublet has the official fallback, not multi's hard error.
        def fake_fit(design,*args,**kw):
            k=design.shape[1]
            return (np.zeros(k) if k==3 else np.ones(k)/k),True,1
        with patch('sctidy._vendor.rctd.modes.fit',side_effect=fake_fit):
            w,d=restricted(s,y,1000,21,'doublet')
            self.assertEqual(d['candidate_indices'],(0,1,2))
            self.assertAlmostEqual(w.sum(),1)

    def test_ambiguity_and_single_candidate_fallback(self):
        # Identical profiles deliberately make every pair equally plausible.
        s=np.ones((12,4))*10; y=np.full(12,10)
        w,d=restricted(s,y,1000,21,'doublet')
        self.assertEqual(d['spot_class'],'reject')
        self.assertEqual(np.count_nonzero(w),2)
        w,d=restricted(s,y,1000,21,'multi')
        self.assertEqual(len(d['cell_type_indices']),1)
        self.assertEqual(d['confidence'],(False,))
        def fake_fit(design,*args,**kw):
            k=design.shape[1]
            return (np.array([0.,0.,1.]) if k==3 else np.ones(k)/k),True,1
        with patch('sctidy._vendor.rctd.modes.fit',side_effect=fake_fit):
            w,d=restricted(s[:,:3],y,1000,21,'doublet')
            self.assertEqual(d['candidate_indices'],(2,0))


if __name__ == '__main__':
    unittest.main()
