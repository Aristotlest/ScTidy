"""Synthetic source-option checks; actual R reference requires explicit opt-in."""
from tests import _paths
import os
import subprocess
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from sctidy.spatial.sct import sctransform_v2
from tests.spatial.test_spatial_sct_v2 import fixture
from sctidy._kernels.sct_glmgampoi_pipeline import _derive_options
from tests import r_oracle_switch


def call(a, **options):
    return sctransform_v2(a, source='X', library_column=None, covariates=[], random_seed=812,
                          n_cells=None, n_genes=None, **options)


@pytest.fixture(scope='module')
def fitted():
    a = fixture()
    out = call(a, theta_regularization='log_theta', bw_adjust=2,
               min_variance='model_mean', res_clip_range=(-.4, .7), scale_factor=300)
    return a, out


def test_real_log_theta_fit_and_arithmetic(fitted, tmp_path):
    a, out = fitted
    meta = out.uns['sct_v2']; pars = meta['models']['pooled']
    d = meta['diagnostics']['pooled']; y = a.X.toarray()
    assert d['gene']['regularization_support'].sum() >= 5
    assert np.isfinite(pars[:, 1:3]).all()
    mu = y.sum(1)[:, None]*np.exp(pars[:, 1])
    floor = mu.mean(0)
    r = (y-mu)/np.sqrt(np.maximum(mu+mu**2/pars[:, 0], floor))
    ref = 300*np.exp(pars[:, 1])
    c = np.maximum(0, np.rint(ref+r*np.sqrt(ref+ref**2/pars[:, 0])))
    np.testing.assert_array_equal(c, out.layers['sct_corrected'].toarray())
    clipped = np.clip(r, -.4, .7)
    np.testing.assert_allclose(clipped-clipped.mean(0), out.layers['sct_residuals'], atol=1e-12)
    np.testing.assert_allclose(d['variance_floor_by_gene'], floor, atol=1e-12)
    assert meta['theta_regularization'] == 'log_theta' and meta['bw_adjust'] == 2
    np.testing.assert_array_equal(a.X.toarray(), out.X.toarray())
    assert 'sct_v2' not in a.uns
    out.write_h5ad(tmp_path/'options.h5ad')


@pytest.mark.parametrize('floor', [-np.inf, 0., 9., 'umi_median', 'model_mean', 'model_median'])
def test_independent_floor_arithmetic(fitted, floor):
    a, out = fitted; y = a.X.toarray(); pars = out.uns['sct_v2']['models']['pooled']
    r, c, diag = _derive_options(a.X, pars, None, floor, None)
    mu = y.sum(1)[:, None]*np.exp(pars[:, 1]); var = mu+mu**2/pars[:, 0]
    f = ((np.median(y[y > 0])/5)**2 if floor == 'umi_median' else
         mu.mean(0) if floor == 'model_mean' else np.median(mu, axis=0) if floor == 'model_median' else floor)
    np.testing.assert_allclose(r, (y-mu)/np.sqrt(np.maximum(var, f)), atol=1e-12)
    assert np.isfinite(r).all() and np.isfinite(c).all()


@pytest.mark.parametrize('options', [dict(theta_regularization='invalid'), dict(bw_adjust=True),
    dict(bw_adjust=0), dict(bw_adjust=np.inf), dict(min_variance=True),
    dict(min_variance='bad'), dict(min_variance=np.nan), dict(min_variance=np.inf),
    dict(res_clip_range=(2, 1)), dict(res_clip_range=(np.nan, 2)),
    dict(res_clip_range=(False, 2)), dict(scale_factor=0), dict(scale_factor=True)])
def test_invalid_options_fail_before_fit(options):
    with patch('sctidy._kernels.sct_glmgampoi_pipeline._fit_library_v2', side_effect=AssertionError('must not fit')):
        with pytest.raises(ValueError):
            call(fixture(), **options)


def test_free_design_options_with_actual_sampling():
    from sctidy.spatial.sct import sctransform_glmgampoi
    a = fixture()
    out = sctransform_glmgampoi(a, source='X', library_column=None, predictors=[],
        covariates=[], random_seed=812, n_cells=14, n_genes=15,
        theta_regularization='log_theta', bw_adjust=2,
        min_variance='model_median', res_clip_range=(-np.inf, np.inf), scale_factor=250)
    meta = out.uns['sct_glmgampoi']; pars = meta['models']['pooled']
    assert meta['diagnostics']['pooled']['sampling']['active']
    design = np.column_stack([np.ones(a.n_obs), np.log10(np.asarray(a.X.sum(axis=1)).ravel())])
    r, c, d = _derive_options(a.X, pars, design, 'model_median', 250)
    np.testing.assert_allclose(out.layers['sct_residuals'], r-r.mean(0), atol=1e-12)
    np.testing.assert_array_equal(out.layers['sct_corrected'].toarray(), c)
    assert meta['diagnostics']['pooled']['gene']['regularization_support'].sum() >= 5


def test_v2_floor_override(fitted):
    # Upstream v2 only replaces the -Inf sentinel, preserving explicit numeric floors.
    from sctidy.spatial.sct import _sctransform
    with patch('sctidy._kernels.sct_glmgampoi_pipeline._fit_library_v2', side_effect=ValueError('reached fit')):
        with pytest.raises(ValueError, match='reached fit'):
            call(fixture(), min_variance=-np.inf)


@pytest.mark.skipif(not r_oracle_switch.opt_in('SCT_OPTIONS_R_ORACLE'), reason=r_oracle_switch.reason('SCT_OPTIONS_R_ORACLE'))
def test_actual_versioned_r_oracle(fitted, tmp_path):
    a, out = fitted
    root = Path(os.environ.get('SCT_OPTIONS_ORACLE_DIR', str(tmp_path)))
    root.mkdir(parents=True, exist_ok=True)
    np.savetxt(root/'counts.csv', a.X.toarray(), delimiter=',', fmt='%d')
    script = root/'oracle.R'
    script.write_text(r'''
library(sctransform); library(glmGamPoi); library(Matrix)
stopifnot(packageVersion('sctransform')=='0.4.3',packageVersion('glmGamPoi')=='1.26.0')
p<-commandArgs(TRUE)[1]; y<-t(as.matrix(read.csv(file.path(p,'counts.csv'),header=FALSE)))
rownames(y)<-paste0('g',seq_len(nrow(y)));colnames(y)<-paste0('c',seq_len(ncol(y)))
v<-vst(as(y,'dgCMatrix'),vst.flavor='v2',n_cells=ncol(y),n_genes=NULL,
 theta_regularization='log_theta',bw_adjust=2,min_variance='model_mean',
 res_clip_range=c(-.4,.7),scale_factor=300,return_corrected_umi=TRUE,verbosity=0)
write.csv(v$model_pars_fit,file.path(p,'pars.csv'))
write.csv(t(v$y),file.path(p,'residual.csv'))
write.csv(t(as.matrix(v$umi_corrected)),file.path(p,'corrected.csv'))
for (mode in c('umi_median','model_mean','model_median','numeric')) {
 f<-if(mode=='numeric') 9 else mode
 w<-vst(as(y,'dgCMatrix'),vst.flavor='v2',n_cells=ncol(y),n_genes=NULL,
  theta_regularization='log_theta',bw_adjust=2,min_variance=f,
  res_clip_range=c(-Inf,Inf),scale_factor=300,return_corrected_umi=TRUE,verbosity=0)
 write.csv(t(w$y),file.path(p,paste0(mode,'-residual.csv')))
 write.csv(t(as.matrix(w$umi_corrected)),file.path(p,paste0(mode,'-corrected.csv')))
}
''')
    subprocess.run([_paths.RSCRIPT, '--vanilla', str(script), str(root)], check=True)
    read = lambda name: pd.read_csv(root/(name+'.csv'), index_col=0).to_numpy()
    pars = out.uns['sct_v2']['models']['pooled'][:, :3]
    actual_r = out.layers['sct_residuals']
    expected_r = read('residual'); expected_r -= expected_r.mean(0)
    for actual, expected in [(pars, read('pars')), (actual_r, expected_r)]:
        np.testing.assert_array_equal(np.isfinite(actual), np.isfinite(expected))
        assert np.isfinite(actual).sum() >= actual.size*.9
        np.testing.assert_allclose(actual, expected, rtol=.03, atol=.03)
    np.testing.assert_allclose(out.layers['sct_corrected'].toarray(), read('corrected'), rtol=0, atol=1)
    for mode in ('umi_median', 'model_mean', 'model_median', 'numeric'):
        floor = 9 if mode == 'numeric' else mode
        r, c, _ = _derive_options(a.X, out.uns['sct_v2']['models']['pooled'], None, floor, 300)
        expected = read(mode+'-residual')
        np.testing.assert_array_equal(np.isfinite(r), np.isfinite(expected))
        assert np.isfinite(r).all()
        np.testing.assert_allclose(r, expected, rtol=.03, atol=.03)
        np.testing.assert_allclose(c, read(mode+'-corrected'), rtol=0, atol=1)
