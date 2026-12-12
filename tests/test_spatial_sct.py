"""Synthetic native SCT contracts; R fixtures are independently generated offline."""
import copy
import unittest
import warnings
import numpy as np
import pandas as pd
import anndata as ad
from scipy import sparse
from sctidy.spatial.sct import sctransform_nb_offset
from sctidy._kernels.sct_kernels import _bw_sj, _smooth


def fixture():
    rng = np.random.default_rng(812)
    n, p = 100, 100
    depth = np.exp(rng.normal(0,.35,n))
    mu = depth[:,None]*np.exp(np.linspace(-.5,3.5,p))[None,:]
    counts = rng.negative_binomial(4,4/(4+mu))
    a = ad.AnnData(sparse.csr_matrix(counts))
    a.obs['pct_mt'] = rng.normal(size=n)
    a.obs['library'] = 'L1'
    a.obsm['spatial'] = rng.normal(size=(n,2))
    a.uns['nested'] = {'items':[1,2]}
    a.layers['counts'] = a.X.copy()
    return a


def run(a, **kwargs):
    return sctransform_nb_offset(a,source=kwargs.pop('source','X'),
        library_column=kwargs.pop('library_key',None),covariates=kwargs.pop('covariates',[]),random_seed=812,**kwargs)


class TestSCT(unittest.TestCase):
    def test_nonmutation_covariate_counts_metadata(self):
        a = fixture(); original = a.copy()
        r = run(a,covariates=['pct_mt'])
        self.assertEqual(r.uns['sct_nb_offset']['parameter_columns'],
                         ['theta','intercept','log_umi','poisson','outlier'])
        self.assertEqual((a.X != original.X).nnz,0)
        self.assertNotIn('sct_residuals',a.layers)
        self.assertTrue(sparse.issparse(r.X))
        np.testing.assert_array_equal(r.obsm['spatial'],a.obsm['spatial'])
        np.testing.assert_array_equal(r.layers['counts'].toarray(),a.X.toarray())
        design = np.column_stack([np.ones(a.n_obs),a.obs.pct_mt])
        self.assertLess(np.max(abs(design.T@r.layers['sct_residuals'])),1e-10)
        c = r.layers['sct_corrected'].data
        self.assertTrue(np.all(c >= 0) and np.all(c == np.rint(c)))
        r.uns['nested']['items'][0] = 9
        self.assertEqual(a.uns['nested']['items'][0],1)
        np.testing.assert_array_equal(run(a).layers['sct_corrected'].toarray(),r.layers['sct_corrected'].toarray())

    def test_dense_sparse_and_sources(self):
        a = fixture(); b = a.copy(); b.X = b.X.toarray()
        x,y = run(a),run(b,source='layer:counts')
        np.testing.assert_allclose(x.layers['sct_residuals'],y.layers['sct_residuals'],atol=1e-12)
        a.raw = a.copy()
        np.testing.assert_allclose(run(a,source='raw').layers['sct_residuals'],x.layers['sct_residuals'])

    def test_unmodeled_zero_gene(self):
        a = fixture(); x = a.X.toarray(); x[:,0]=0; x[:,1]=1; a.X=sparse.csr_matrix(x)
        r = run(a)
        self.assertTrue(np.isnan(r.layers['sct_residuals'][:,0]).all())
        self.assertEqual(r.layers['sct_corrected'][:,0].nnz,0)
        self.assertTrue(np.isinf(r.uns['sct_nb_offset']['models']['pooled'][1,0]))
        self.assertTrue(np.isfinite(r.layers['sct_residuals'][:,1]).all())

    def test_invalid_counts_covariates_and_zero_spots(self):
        for value in (np.nan,-1,.5,np.inf):
            a=fixture(); a.X=a.X.astype(float); a.X[0,0]=value
            with self.assertRaises(ValueError): run(a)
        a=fixture(); a.obs.iloc[0,a.obs.columns.get_loc('pct_mt')]=np.nan
        with self.assertRaises(ValueError): run(a,covariates=['pct_mt'])
        a=fixture(); a.X=sparse.csr_matrix(np.zeros(a.shape))
        with self.assertRaisesRegex(ValueError,'zero-total'): run(a)
        a=fixture(); a.obs['constant']=1.
        with self.assertRaisesRegex(ValueError,'rank-deficient'): run(a,covariates=['constant'])

    def test_libraries_and_output_collision(self):
        a=fixture(); a.obs['library']=['L1']*50+['L2']*50
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',RuntimeWarning)
            r=run(a,library_key='library')
            first=run(a[:50].copy())
        np.testing.assert_allclose(r.layers['sct_residuals'][:50],first.layers['sct_residuals'])
        self.assertEqual(set(r.uns['sct_nb_offset']['models']),{'L1','L2'})
        with self.assertRaises(ValueError): run(r)
        a.obs.loc[a.obs.index[0],'library']=None
        with self.assertRaises(ValueError): run(a,library_key='library')

    def test_degenerate_sj_rejected(self):
        with self.assertRaises(ValueError): _bw_sj(np.ones(20))
        self.assertAlmostEqual(_bw_sj(np.linspace(-2,3,240)+np.sin(np.arange(1,241))*.01),.39416099717092179,places=12)
        np.testing.assert_allclose(_smooth(np.array([0.,1.]),np.array([2.,2.]),np.array([.3,.6]),2),2)

    def test_h5ad(self):
        import tempfile
        from pathlib import Path
        r=run(fixture())
        with tempfile.TemporaryDirectory() as directory:
            p=Path(directory)/'sct.h5ad';r.write_h5ad(p)
            q=ad.read_h5ad(p)
            np.testing.assert_allclose(q.layers['sct_residuals'],r.layers['sct_residuals'])


if __name__ == '__main__':
    unittest.main()
