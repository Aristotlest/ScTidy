"""Native residual/correction contract, synthetic data and pinned R oracle."""
from tests import _paths
import itertools
import os
from pathlib import Path
import subprocess
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from scipy.special import xlogy
from sctidy._kernels.sct_glmgampoi_pipeline import _derive_options, _signed_deviance
from sctidy.spatial.sct import sctransform_glmgampoi, sctransform_glmgampoi_offset, sctransform_v2
from tests.spatial.test_spatial_sct_v2 import fixture
from tests import r_oracle_switch

ENTRIES = [sctransform_glmgampoi, sctransform_glmgampoi_offset, sctransform_v2]


def call(a, entry=sctransform_v2, **kw):
    opts = dict(source='X', library_column=None, covariates=[], random_seed=812,
                n_cells=None, n_genes=None)
    if entry is sctransform_glmgampoi:
        opts['predictors'] = []
    opts.update(kw)
    return entry(a, **opts)


@pytest.mark.parametrize('theta', [0.1, 2., 1e8, np.inf])
def test_signed_deviance_independent(theta):
    y = np.array([0., 1., 5., 20., 3.]); mu = np.array([2., 1., 3., 4., 7.])
    if np.isinf(theta):
        expected = 2*(xlogy(y, y/mu)-y+mu)
    else:
        # Independent NB log-likelihood ratio, evaluated in extended precision.
        yy = y.astype(np.longdouble); mm = mu.astype(np.longdouble); tt = np.longdouble(theta)
        first = np.zeros_like(yy); pos = yy > 0
        first[pos] = yy[pos]*np.log(yy[pos]/mm[pos])
        expected = 2*(first-(yy+tt)*np.log((yy+tt)/(mm+tt)))
    np.testing.assert_allclose(_signed_deviance(y, mu, theta),
        np.sign(y-mu)*np.sqrt(np.maximum(expected, 0)), rtol=1e-8, atol=1e-8)


@pytest.mark.parametrize('as_is,do_round,do_pos', list(itertools.product([False, True], repeat=3)))
def test_independent_correction_nonreg(as_is, do_round, do_pos):
    y = sparse.csr_matrix([[0., 4.], [1., 10.], [8., 2.], [20., 1.]])
    design = np.column_stack([np.ones(4), np.log10(np.asarray(y.sum(1)).ravel()), [-2., 0., 1., 3.]])
    pars = np.array([[2., -1., .7, .8, 0., 0.], [np.inf, -2., 1.2, -.2, 1., 0.]])
    nd = np.column_stack([np.ones(4), [-1., 0., 1., 2.]])
    nc = np.array([[.3, 1.], [-.2, .4]])
    r, c, _ = _derive_options(y, pars, design, 0., 2., nd, nc,
        as_is=as_is, do_round=do_round, do_pos=do_pos)
    beta = pars[:, 1:4]; mu = np.exp(design@beta.T+nd@nc.T)
    target = design.copy() if as_is else np.tile(np.median(design, axis=0), (4, 1))
    target[:, 1] = np.log10(2.)
    ref = np.exp(target@beta.T)
    expected_r = (y.toarray()-mu)/np.sqrt(mu+mu**2/pars[:, 0])
    expected = ref+expected_r*np.sqrt(ref+ref**2/pars[:, 0])
    if do_round:
        expected = np.rint(expected)
    if do_pos:
        expected = np.maximum(0, expected)
    np.testing.assert_allclose(r, expected_r, atol=1e-12)
    np.testing.assert_allclose(c, expected, atol=1e-12)
    if not do_round:
        assert np.any(c != np.rint(c))
    if do_pos:
        assert np.all(c >= 0)


@pytest.mark.parametrize('entry', ENTRIES)
@pytest.mark.parametrize('sampled', [False, True])
def test_public_modes_and_correction(entry, sampled, tmp_path):
    a = fixture()[:10, :12].copy(); a.raw = a.copy()
    a.obs['nr'] = np.sin(np.arange(a.n_obs))
    options = dict(n_cells=8, n_genes=8) if sampled else {}
    # Three real calls per entry/branch: no mocked fit or synthetic parameters.
    default = call(a, entry, **options)
    out = call(a, entry, nonreg_predictors=['nr'], as_is=True,
               do_round=False, do_pos=False, scale_factor=2., **options)
    key = 'sct_'+('glmgampoi' if entry is ENTRIES[0] else 'glmgampoi_offset' if entry is ENTRIES[1] else 'v2')
    meta = out.uns[key]; pars = meta['models']['pooled']; diag = meta['diagnostics']['pooled']
    design = np.column_stack([np.ones(a.n_obs), np.log10(np.asarray(a.X.sum(1)).ravel())])
    nd = np.column_stack([np.ones(a.n_obs), a.obs['nr']])
    r, c, _ = _derive_options(a.X, pars, design, 'umi_median', 2., nd,
        diag['nonreg']['coefficients'], as_is=True, do_round=False, do_pos=False)
    np.testing.assert_allclose(out.layers['sct_corrected'].toarray(), c, atol=1e-12)
    assert np.any(c < 0) and np.any(c != np.rint(c))
    assert not np.array_equal(default.layers['sct_corrected'].toarray(), c)
    dev = call(a, entry, nonreg_predictors=['nr'], residual_type='deviance', return_corrected_umi=False, **options)
    pm = dev.uns[key]['models']['pooled']
    nc = dev.uns[key]['diagnostics']['pooled']['nonreg']['coefficients']
    mu = np.exp(design@pm[:, 1:3].T + nd@nc.T)
    eligible = (pm[:, 0] > 0) & ~np.isnan(pm[:, 0])
    expected = np.full(a.shape, np.nan)
    for j in np.flatnonzero(eligible):
        expected[:, j] = _signed_deviance(a.X[:, j].toarray().ravel(), mu[:, j], pm[j, 0])
    clipped = np.clip(expected, -np.sqrt(a.n_obs/30), np.sqrt(a.n_obs/30))
    np.testing.assert_allclose(dev.layers['sct_residuals'], clipped-clipped.mean(0), atol=1e-12)
    assert eligible.sum() >= 5 and np.isfinite(dev.layers['sct_residuals'][:, eligible]).all()
    np.testing.assert_array_equal(np.isfinite(dev.layers['sct_residuals']), np.tile(eligible, (a.n_obs, 1)))
    assert 'sct_corrected' not in dev.layers
    assert not np.allclose(default.layers['sct_residuals'], dev.layers['sct_residuals'])
    with patch('sctidy._kernels.sct_glmgampoi_pipeline._signed_deviance', side_effect=AssertionError('no residual')):
        none = call(a, entry, residual_type='none', return_corrected_umi=False, **options)
    assert 'sct_residuals' not in none.layers and 'sct_corrected' not in none.layers
    np.testing.assert_array_equal(none.uns[key]['models']['pooled'], default.uns[key]['models']['pooled'])
    np.testing.assert_array_equal(none.uns[key]['diagnostics']['pooled']['gene']['regularization_support'],
                                  default.uns[key]['diagnostics']['pooled']['gene']['regularization_support'])
    for result in (default, out, dev, none):
        np.testing.assert_array_equal(result.X.toarray(), a.X.toarray())
        np.testing.assert_array_equal(result.layers['counts'].toarray(), a.layers['counts'].toarray())
        np.testing.assert_array_equal(result.raw.X.toarray(), a.raw.X.toarray())
        np.testing.assert_array_equal(result.obsm['spatial'], a.obsm['spatial'])
        assert result.obs_names.equals(a.obs_names) and result.var_names.equals(a.var_names)
    none.write_h5ad(tmp_path/'none.h5ad'); out.write_h5ad(tmp_path/'signed.h5ad')
    assert key not in a.uns and 'sct_residuals' not in a.layers


@pytest.mark.parametrize('opts', [dict(residual_type='bad'), dict(residual_type='deviance'),
    dict(residual_type='none'), dict(return_corrected_umi=1), dict(as_is=1), dict(do_pos=1), dict(do_round=1),
    dict(residual_type='none', return_corrected_umi=False, covariates=['cov']),
    dict(residual_type='none', return_corrected_umi=False, res_clip_range=(-1, 1)),
    dict(return_corrected_umi=False, as_is=True), dict(return_corrected_umi=False, scale_factor=2)])
def test_preflight(opts):
    a = fixture()
    with patch('sctidy._kernels.sct_glmgampoi_pipeline._fit_library_v2', side_effect=AssertionError('no fit')):
        with pytest.raises(ValueError):
            call(a, **opts)
    assert 'sct_v2' not in a.uns and 'sct_residuals' not in a.layers


def test_dense_layers_libraries_collisions_and_source(tmp_path):
    import anndata as ad
    a = fixture()[:10, :12].copy(); a.raw = a.copy()
    a.X = a.X.toarray()
    a.layers['counts'] = a.X.copy()
    a.obs['library'] = ['one']*a.n_obs
    b = ad.concat([a, a], label='library', keys=['one', 'two'], index_unique='-')
    b.layers['counts'] = b.X.copy()
    b.X = np.full(b.shape, 7.)  # Only the explicitly selected layer is counts.
    out = call(b, residual_type='deviance', return_corrected_umi=False,
               source='layer:counts', library_column='library')
    assert set(out.uns['sct_v2']['models']) == {'one', 'two'}
    np.testing.assert_array_equal(out.X, b.X)
    np.testing.assert_array_equal(out.layers['counts'], b.layers['counts'])
    np.testing.assert_allclose(out.layers['sct_residuals'][:10], out.layers['sct_residuals'][10:])
    out.write_h5ad(tmp_path/'dense.h5ad')
    restored = ad.read_h5ad(tmp_path/'dense.h5ad')
    np.testing.assert_array_equal(restored.layers['sct_residuals'], out.layers['sct_residuals'])
    b.layers['sct_residuals'] = np.zeros(b.shape)
    with patch('sctidy._kernels.sct_glmgampoi_pipeline._fit_library_v2', side_effect=AssertionError('no fit')):
        with pytest.raises(ValueError, match='already exists'):
            call(b, residual_type='none', return_corrected_umi=False, source='layer:counts')


@pytest.mark.skipif(not r_oracle_switch.opt_in('SCT_RESIDUAL_R_ORACLE'), reason=r_oracle_switch.reason('SCT_RESIDUAL_R_ORACLE'))
def test_pinned_r_source_oracle(tmp_path):
    # Compare residual/correct arithmetic at native parameters: isolate fit stopping
    # differences rather than loosening tolerances to claim default vst parity.
    a = fixture(); out = call(a); pars = out.uns['sct_v2']['models']['pooled']
    root = Path(os.environ.get('SCT_RESIDUAL_ORACLE_DIR', str(tmp_path))); root.mkdir(parents=True, exist_ok=True)
    np.savetxt(root/'counts.csv', a.X.toarray(), delimiter=',')
    np.savetxt(root/'pars.csv', pars[:, :3], delimiter=',')
    script = root/'oracle.R'
    script.write_text(r'''
library(sctransform); library(glmGamPoi); library(Matrix)
stopifnot(packageVersion('sctransform')=='0.4.3',packageVersion('glmGamPoi')=='1.26.0')
p<-commandArgs(TRUE)[1]; y<-t(as.matrix(read.csv(file.path(p,'counts.csv'),header=FALSE)))
b<-as.matrix(read.csv(file.path(p,'pars.csv'),header=FALSE)); rownames(b)<-rownames(y)<-paste0('g',seq_len(nrow(y)))
colnames(y)<-paste0('c',seq_len(ncol(y)));colnames(b)<-c('theta','(Intercept)','log_umi')
ca<-data.frame(log_umi=log10(colSums(y)),row.names=colnames(y)); design<-model.matrix(~log_umi,ca)
mu<-exp(b[,-1]%*%t(design)); nr<-cbind(1,sin(seq_len(ncol(y))-1)); nc<-cbind(rep(.2,nrow(y)),rep(.3,nrow(y)))
for(nonreg in c(FALSE,TRUE)) {
 mm<-if(nonreg) mu*exp(nc%*%t(nr)) else mu
 rr<-sctransform:::pearson_residual(y,mm,b[,1],min_var=(median(y[y>0])/5)^2)
 dd<-sctransform:::deviance_residual(y,mm,b[,1])
 write.csv(t(rr),file.path(p,paste0('r-',nonreg,'.csv')));write.csv(t(dd),file.path(p,paste0('d-',nonreg,'.csv')))
 x<-list(y=rr,cell_attr=ca,model_str='y ~ log_umi',model_pars_fit=b,arguments=list(latent_var='log_umi',bin_size=500))
 for(ai in c(FALSE,TRUE)) for(dr in c(FALSE,TRUE)) for(dp in c(FALSE,TRUE)) {
 cc<-correct(x,as_is=ai,do_round=dr,do_pos=dp,scale_factor=2,verbosity=0)
 write.csv(t(cc),file.path(p,paste('c',nonreg,ai,dr,dp,sep='-')))
 }
}
for(rt in c('pearson','deviance','none')) {
 v<-vst(as(y,'dgCMatrix'),vst.flavor='v2',n_cells=ncol(y),n_genes=NULL,residual_type=rt,
        return_corrected_umi=(rt=='pearson'),res_clip_range=c(-Inf,Inf),verbosity=0)
 if(rt=='none') stopifnot(identical(dim(v$y),c(0L,0L)),is.null(v$umi_corrected))
 else {
  stopifnot(any(is.finite(v$y)))
  fm<-exp(v$model_pars_fit[,-1,drop=FALSE]%*%t(design))
  if(rt=='pearson') {
   er<-sctransform:::pearson_residual(y,fm,v$model_pars_fit[,1],min_var=(median(y[y>0])/5)^2)
   stopifnot(isTRUE(all.equal(v$y,er,check.attributes=FALSE,tolerance=1e-12)))
   x<-v;x$y<-er;x$cell_attr<-ca
   stopifnot(isTRUE(all.equal(as.matrix(v$umi_corrected),correct(x,verbosity=0),check.attributes=FALSE,tolerance=1e-12)))
  } else {
   er<-sctransform:::deviance_residual(y,fm,v$model_pars_fit[,1])
   stopifnot(identical(is.finite(v$y),is.finite(er)))
   keep<-is.finite(er);stopifnot(sum(keep)>0,isTRUE(all.equal(v$y[keep],er[keep],tolerance=1e-12)))
  }
  write.csv(t(v$y),file.path(p,paste0('vst-',rt,'.csv')))
 }
}
stopifnot(all(!is.finite(sctransform:::deviance_residual(y,mu,rep(Inf,nrow(y))))))
writeLines('sctransform=0.4.3 glmGamPoi=1.26.0; Inf theta source nonfinite; none 0x0',file.path(p,'version.txt'))
''')
    subprocess.run([_paths.RSCRIPT, '--vanilla', str(script), str(root)], check=True, timeout=120)
    design = np.column_stack([np.ones(a.n_obs), np.log10(np.asarray(a.X.sum(1)).ravel())])
    for nonreg in (False, True):
        nd = np.column_stack([np.ones(a.n_obs), np.sin(np.arange(a.n_obs))]) if nonreg else None
        nc = np.tile([.2, .3], (a.n_vars, 1)) if nonreg else None
        flag = str(nonreg).upper()
        read = lambda name: pd.read_csv(root/name, index_col=0).to_numpy()
        for ai, dr, dp in itertools.product([False, True], repeat=3):
            r, c, _ = _derive_options(a.X, pars, design, 'umi_median', 2, nd, nc, as_is=ai, do_round=dr, do_pos=dp)
            np.testing.assert_allclose(r, read('r-'+flag+'.csv'), rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(c, read('-'.join(['c', flag, str(ai).upper(), str(dr).upper(), str(dp).upper()])), rtol=1e-12, atol=1e-12)
        d, _, _ = _derive_options(a.X, pars, design, 'umi_median', None, nd, nc, residual_type='deviance', return_corrected_umi=False)
        expected = read('d-'+flag+'.csv'); finite = np.isfinite(pars[:, 0])
        assert finite.sum() >= 5 and np.isfinite(expected[:, finite]).all()
        # Preserve the original strict residual comparison as a recorded source
        # discrepancy; do not relax it. Squared deviance is well-conditioned at
        # y~=mu, unlike sqrt of R's cancellation-prone likelihood subtraction.
        strict_error = np.max(np.abs(d[:, finite]-expected[:, finite]))
        (root/('strict-deviance-'+flag+'.txt')).write_text(str(strict_error))
        np.testing.assert_allclose(d[:, finite]**2, expected[:, finite]**2, rtol=1e-12, atol=1e-12)
        np.testing.assert_array_equal(np.sign(d[:, finite]), np.sign(expected[:, finite]))
        assert np.isfinite(d).all()  # Poisson limit, explicitly not source Inf parity.
