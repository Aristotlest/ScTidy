"""Synthetic free-slope SCT contracts and real offline R 0.4.3 oracle.

R is used only by the oracle test, never by the Python implementation.
"""
from tests import _paths
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
import warnings

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

from sctidy.spatial.sct import sctransform_nb
from sctidy._kernels.sct_kernels import _nb, _fit_library
from tests.spatial.test_spatial_sct import fixture
from tests import r_oracle_switch


def run(a, **kwargs):
    options = dict(source='X', library_column=None, covariates=[], random_seed=812)
    options.update(kwargs)
    return sctransform_nb(a, **options)


R_ORACLE = r'''
library(sctransform)
library(Matrix)
stopifnot(packageVersion('sctransform') == '0.4.3')
a <- commandArgs(TRUE)[1]
y <- t(as.matrix(read.csv(file.path(a,'counts.csv'), header=FALSE)))
rownames(y) <- paste0('g',seq_len(nrow(y)))
colnames(y) <- paste0('c',seq_len(ncol(y)))
umi <- as(y,'dgCMatrix')
set.seed(812)
v <- vst(umi, method='nb', latent_var='log_umi', n_genes=nrow(umi),
 n_cells=NULL, do_regularize=TRUE, theta_regularization='od_factor',
 res_clip_range=c(-Inf,Inf), min_cells=5, residual_type='pearson',
 return_cell_attr=TRUE, return_gene_attr=TRUE, return_corrected_umi=TRUE,
 min_variance='umi_median', bw_adjust=3, gmean_eps=1,
 theta_estimation_fun='theta.ml', exclude_poisson=TRUE,
 use_geometric_mean=TRUE, use_geometric_mean_offset=FALSE,
 fix_intercept=FALSE, fix_slope=FALSE, verbosity=0)
print(class(v$umi_corrected)); str(v$umi_corrected)
write.csv(v$model_pars,file.path(a,'vst_raw.csv'))
# vst replaces very high theta by Inf after MASS fitting; retain both stages.
raw <- t(vapply(rownames(v$model_pars), function(g) {
 fit <- MASS::glm.nb(y ~ log_umi, data=data.frame(y=y[g,],
                    log_umi=log10(colSums(umi))))
 c(theta=fit$theta, intercept=coef(fit)[1], slope=coef(fit)[2])
}, numeric(3)))
write.csv(raw,file.path(a,'raw.csv'))
write.csv(v$model_pars_fit,file.path(a,'regularized.csv'))
write.csv(t(v$y),file.path(a,'residual.csv'))
write.csv(t(as.matrix(v$umi_corrected)),file.path(a,'corrected.csv'))
z <- t(v$y)
z[] <- pmax(-sqrt(nrow(z)/30),pmin(sqrt(nrow(z)/30),z))
write.csv(scale(z,center=TRUE,scale=FALSE),file.path(a,'postprocessed.csv'))
cov <- read.csv(file.path(a,'covariate.csv'),header=FALSE)[,1]
write.csv(qr.resid(qr(cbind(1,cov)),z),file.path(a,'covariate_residual.csv'))
writeLines(capture.output(sessionInfo()),file.path(a,'session.txt'))
'''


class TestSCTNB(unittest.TestCase):
    def test_dense_csr_csc_sources(self):
        a = fixture()
        baseline = run(a)
        for matrix in (a.X.toarray(), a.X.tocsc(), a.X.copy()):
            b = a.copy(); b.X = matrix; b.raw = b.copy()
            for source in ('X', 'raw', 'layer:counts'):
                out = run(b, source=source)
                np.testing.assert_allclose(out.layers['sct_residuals'], baseline.layers['sct_residuals'], atol=1e-12)
                np.testing.assert_array_equal(out.layers['sct_corrected'].toarray(), baseline.layers['sct_corrected'].toarray())
        self.assertEqual(baseline.uns['sct_nb']['parameter_columns'], ['theta','intercept','slope','poisson','outlier'])

    def test_raw_axis_rejected(self):
        a = fixture(); a.raw = a[:, ::-1].copy()
        with self.assertRaisesRegex(ValueError, 'feature axis'): run(a, source='raw')
        a.raw = ad.AnnData(sparse.csr_matrix(np.ones((a.n_obs, a.n_vars+1))), obs=a.obs.copy())
        with self.assertRaisesRegex(ValueError, 'feature axis'): run(a, source='raw')

    def test_libraries(self):
        a = fixture(); a.obs['library'] = ['A']*50+['B']*50
        out = run(a, library_column='library')
        for label, sl in [('A',slice(0,50)),('B',slice(50,100))]:
            expected = run(a[sl].copy())
            np.testing.assert_allclose(out.layers['sct_residuals'][sl], expected.layers['sct_residuals'])
            np.testing.assert_allclose(out.uns['sct_nb']['models'][label], expected.uns['sct_nb']['models']['pooled'])

    def test_covariates_nonmutation(self):
        a = fixture(); old = a.copy(); out = run(a, covariates=['pct_mt'])
        np.testing.assert_array_equal(a.X.toarray(), old.X.toarray())
        np.testing.assert_array_equal(a.layers['counts'].toarray(), old.layers['counts'].toarray())
        pd.testing.assert_frame_equal(a.obs,old.obs); pd.testing.assert_frame_equal(a.var,old.var)
        self.assertEqual(a.uns, old.uns); self.assertNotIn('sct_residuals',a.layers)
        np.testing.assert_array_equal(out.obsm['spatial'],a.obsm['spatial'])
        design = np.column_stack([np.ones(a.n_obs),a.obs.pct_mt])
        self.assertLess(np.max(abs(design.T @ out.layers['sct_residuals'])),1e-10)
        np.testing.assert_array_equal(out.layers['sct_corrected'].toarray(),run(a).layers['sct_corrected'].toarray())
        out.uns['nested']['items'][0] = 99
        self.assertEqual(a.uns['nested']['items'][0],1)

    def test_nan_zero_poisson_h5ad(self):
        a = fixture(); x = a.X.toarray(); x[:,0]=0; x[:,1]=1; a.X=sparse.csr_matrix(x)
        out = run(a)
        self.assertTrue(np.isnan(out.layers['sct_residuals'][:,0]).all())
        self.assertEqual(out.layers['sct_corrected'][:,0].nnz,0)
        self.assertTrue(np.isinf(out.uns['sct_nb']['models']['pooled'][1,0]))
        self.assertEqual(out.uns['sct_nb']['models']['pooled'][1,2],np.log(10))
        self.assertTrue(np.isfinite(out.layers['sct_residuals'][:,1]).all())
        self.assertTrue(np.all(out.layers['sct_corrected'].data >= 0))
        np.testing.assert_array_equal(out.layers['sct_corrected'].data,np.rint(out.layers['sct_corrected'].data))
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'sct.h5ad'; out.write_h5ad(path); restored=ad.read_h5ad(path)
            np.testing.assert_allclose(restored.layers['sct_residuals'],out.layers['sct_residuals'],equal_nan=True)
            np.testing.assert_array_equal(restored.layers['sct_corrected'].toarray(),out.layers['sct_corrected'].toarray())

    def test_errors(self):
        for value in (np.nan,np.inf,-1,.5):
            a=fixture(); a.X=a.X.astype(float); a.X[0,0]=value
            with self.assertRaises(ValueError): run(a)
        for kw in (dict(random_seed=True),dict(random_seed=-1),dict(min_cells=0),dict(covariates=None),dict(covariates=['pct_mt','pct_mt']),dict(source='missing'),dict(library_column='missing')):
            with self.subTest(kw=kw), self.assertRaises((ValueError,KeyError)): run(fixture(),**kw)
        a=fixture(); a.obs['bad']=np.nan
        with self.assertRaises(ValueError): run(a,covariates=['bad'])
        a.obs['bad']=1.
        with self.assertRaisesRegex(ValueError,'rank-deficient'): run(a,covariates=['bad'])
        a=fixture(); a.X=sparse.csr_matrix(np.ones(a.shape))
        with self.assertRaisesRegex(ValueError,'rank-deficient'): run(a)
        a=fixture(); a.X=sparse.csr_matrix(np.zeros(a.shape))
        with self.assertRaisesRegex(ValueError,'zero-total'): run(a)
        a=fixture(); a.obs.loc[a.obs.index[0],'library']=None
        with self.assertRaises(ValueError): run(a,library_column='library')
        a=fixture(); a.obs['library']=['small']*2+['large']*98
        with self.assertRaisesRegex(ValueError,'too few spots'): run(a,library_column='library')
        out=run(fixture())
        with self.assertRaises(ValueError): run(out)

    @unittest.skipUnless(r_oracle_switch.opt_in('SCT_RUN_R_ORACLE'),
                         r_oracle_switch.reason('SCT_RUN_R_ORACLE'))
    def test_real_r_nb_oracle(self):
        import json
        # Fixed tolerances before comparison: no rounding/tolerance search.
        # Raw theta is ill-conditioned near the Poisson boundary; full-chain
        # parameters and residuals must independently meet 1e-8, counts exact.
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(os.environ.get('SCT_NB_ORACLE_DIR',tmp)); path.mkdir(parents=True,exist_ok=True)
            a=fixture(); counts=a.X.toarray(); np.savetxt(path/'counts.csv',counts,delimiter=',',fmt='%d')
            np.savetxt(path/'covariate.csv',a.obs['pct_mt'].to_numpy(),delimiter=',')
            (path/'oracle.R').write_text(R_ORACLE)
            with (path/'r.log').open('w') as log:
                subprocess.run([_paths.RSCRIPT,'--vanilla',str(path/'oracle.R'),str(path)],stdout=log,stderr=subprocess.STDOUT,check=True)
            read=lambda name: pd.read_csv(path/(name+'.csv'),index_col=0)
            raw=read('raw'); ix=[int(k[1:])-1 for k in raw.index]
            fitted=np.array([_nb(counts[:,j],counts.sum(1)) for j in ix])
            r,c,pars,diag=_fit_library(sparse.csr_matrix(counts),5,method='nb')
            public=run(a)
            pairs={'raw':(fitted[:,:3],raw.to_numpy()), 'regularized':(pars[:,:3],read('regularized').to_numpy()),
                   'residual':(r,read('residual').to_numpy()), 'corrected':(c,read('corrected').to_numpy()),
                   'postprocessed':(public.layers['sct_residuals'],read('postprocessed').to_numpy()),
                   'covariate_residual':(run(a,covariates=['pct_mt']).layers['sct_residuals'],read('covariate_residual').to_numpy())}
            metrics={}
            for name,(actual,expected) in pairs.items():
                finite=np.isfinite(actual)&np.isfinite(expected)
                delta=abs(actual[finite]-expected[finite])
                metrics[name]=dict(max_absolute=float(delta.max()),max_relative=float((delta/np.maximum(abs(expected[finite]),1e-12)).max()))
            metrics['raw_columns']=[dict(column=key,max_absolute=float(np.max(abs(fitted[:,j]-raw.to_numpy()[:,j]))),max_relative=float(np.max(abs(fitted[:,j]-raw.to_numpy()[:,j])/abs(raw.to_numpy()[:,j])))) for j,key in enumerate(['theta','intercept','slope'])]
            metrics['iteration_flags']=int(diag['iteration_flags'])
            metrics['raw_iteration_genes']=[raw.index[j] for j in np.flatnonzero(fitted[:,3])]
            (path/'metrics.json').write_text(json.dumps(metrics,indent=2))
            with self.subTest(stage='raw_theta'):
                np.testing.assert_allclose(fitted[:,0],raw.to_numpy()[:,0],rtol=1e-6,atol=1e-8)
            with self.subTest(stage='raw_coefficients'):
                np.testing.assert_allclose(fitted[:,1:3],raw.to_numpy()[:,1:3],rtol=1e-8,atol=1e-8)
            vst_raw=read('vst_raw').to_numpy()
            adjusted=fitted[:,:3].copy()
            mean=counts[:,ix].mean(axis=0); var=counts[:,ix].var(axis=0,ddof=1)
            adjusted[mean**2/(var-mean)/adjusted[:,0] < .001,0]=np.inf
            with self.subTest(stage='vst_raw_poisson_threshold'):
                np.testing.assert_allclose(adjusted,vst_raw,rtol=1e-6,atol=1e-8)
            for key in ('regularized','residual','postprocessed','covariate_residual'):
                with self.subTest(stage=key):
                    np.testing.assert_allclose(*pairs[key],rtol=1e-8,atol=1e-8)
            with self.subTest(stage='corrected'):
                np.testing.assert_array_equal(*pairs['corrected'])


if __name__ == '__main__':
    unittest.main()
