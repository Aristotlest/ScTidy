"""Fixed-theta nonregularized NB acceptance on synthetic counts only."""
from tests import _paths
import json
import os
from pathlib import Path
import subprocess
from unittest.mock import patch

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from scipy.special import gammaln
from scipy.optimize import minimize, root

from sctidy.spatial.sct import sctransform_v2, sctransform_glmgampoi, sctransform_glmgampoi_offset
from sctidy._kernels.sct_glmgampoi_pipeline import _fit_nonreg, _derive_options
from tests.spatial.test_spatial_sct_v2 import fixture


def data():
    a = fixture()
    a.obs['z'] = np.sin(np.arange(a.n_obs)*1.7)
    a.obs['w'] = np.cos(np.arange(a.n_obs)*.9)
    return a


def call(a, kind='v2', **kw):
    options = dict(source='X', library_column=None, covariates=[], random_seed=812,
                   n_cells=None, n_genes=None, nonreg_predictors=['z', 'w'])
    options.update(kw)
    if kind == 'design':
        options.setdefault('predictors', [])
        return sctransform_glmgampoi(a, **options)
    return (sctransform_v2 if kind == 'v2' else sctransform_glmgampoi_offset)(a, **options)


@pytest.fixture(scope='module')
def fitted():
    a = data()
    out = call(a, min_variance='model_mean', scale_factor=300, res_clip_range=(-.4, .7))
    return a, out


def test_score_objective_arithmetic_nonmutation(fitted, tmp_path):
    a, out = fitted
    m = out.uns['sct_v2']; p = m['models']['pooled']; d = m['diagnostics']['pooled']
    b = d['nonreg']['coefficients']; x = np.column_stack([np.ones(a.n_obs), a.obs[['z','w']]])
    y = a.X.toarray(); off = np.log(y.sum(1))[:, None]+p[:, 1]
    mu = np.exp(off+x@b.T); alpha = 1/p[:, 0]
    score = x.T@((y-mu)/(1+alpha*mu))
    assert np.max(np.abs(score)/np.maximum(1, y.sum(0))) < 1e-5
    assert np.max(np.abs(b[:, 1:])) > .1
    ols = np.linalg.lstsq(x, np.log1p(y)-off, rcond=None)[0]
    def objective(eta):
        mu = np.exp(eta); result = np.empty(y.shape)
        for j in range(y.shape[1]):
            if alpha[j] == 0:
                result[:, j] = y[:, j]*eta[:, j]-mu[:, j]-gammaln(y[:, j]+1)
            else:
                t = 1/alpha[j]
                result[:, j] = (gammaln(y[:, j]+t)-gammaln(t)-gammaln(y[:, j]+1)
                    +t*np.log(t)-(t+y[:, j])*np.log(t+mu[:, j])+y[:, j]*eta[:, j])
        return result.sum(0)
    gain = objective(off+x@b.T)-objective(off+x@ols)
    assert gain.min() > -1e-7 and gain.max() > .1
    r = (y-mu)/np.sqrt(np.maximum(mu+alpha*mu**2, mu.mean(0)))
    ref = 300*np.exp(p[:, 1])
    c = np.maximum(0, np.rint(ref+r*np.sqrt(ref+alpha*ref**2)))
    np.testing.assert_array_equal(c, out.layers['sct_corrected'].toarray())
    clipped = np.clip(r, -.4, .7)
    np.testing.assert_allclose(clipped-clipped.mean(0), out.layers['sct_residuals'], atol=1e-12)
    assert not np.allclose(r, (y-np.exp(off))/np.sqrt(np.exp(off)))
    for source in [a.X, a.layers['counts'], a.raw.X]:
        np.testing.assert_array_equal(source.toarray(), y)
    np.testing.assert_array_equal(a.obsm['spatial'], out.obsm['spatial'])
    assert 'sct_v2' not in a.uns and out is not a
    assert sparse.isspmatrix_csr(out.layers['sct_corrected'])
    out.write_h5ad(tmp_path/'nonreg.h5ad')
    restored = ad.read_h5ad(tmp_path/'nonreg.h5ad')
    np.testing.assert_array_equal(restored.uns['sct_v2']['diagnostics']['pooled']['nonreg']['coefficients'], b)


@pytest.mark.parametrize('kind', ['v2', 'offset', 'design'])
def test_actual_sampled_converged_correctness_and_default_evidence(kind, tmp_path):
    a = data()
    out = call(a, kind, n_cells=14, n_genes=15, res_clip_range=(-np.inf, np.inf))
    key = {'v2':'sct_v2','offset':'sct_glmgampoi_offset','design':'sct_glmgampoi'}[kind]
    m = out.uns[key]; d = m['diagnostics']['pooled']; p = m['models']['pooled']
    assert d['sampling']['active'] and len(d['sampling']['selected_cell_ids']) == 14
    assert d['nonreg']['n_cells'] == a.n_obs
    assert d['nonreg']['residual_df'] == a.n_obs-3
    r, c, _ = _derive_options(a.X, p, None if kind != 'design' else
        np.column_stack([np.ones(a.n_obs), np.log10(np.asarray(a.X.sum(1)).ravel())]),
        'umi_median', None, np.column_stack([np.ones(a.n_obs), a.obs[['z','w']]]), d['nonreg']['coefficients'])
    np.testing.assert_allclose(out.layers['sct_residuals'], r-r.mean(0), atol=1e-12)
    np.testing.assert_array_equal(out.layers['sct_corrected'].toarray(), c)
    run_r_same(a, out, key, tmp_path, 'umi_median', None)


def independent_fixed_alpha(a, p, native, default, tight, floor, scale, tmp_path):
    """Independent unpenalized NB likelihood/score/observed information oracle.

    No production mean solver, derivative, initialization or derive helper is used.
    Positive observed information certifies strict concavity at these finite fits;
    score-root refinement removes objective cancellation near machine precision.
    """
    y = a.X.toarray()
    x = np.column_stack([np.ones(a.n_obs), a.obs[['z', 'w']]])
    design = np.column_stack([np.ones(a.n_obs), np.log10(y.sum(1))])
    off = design @ p[:, 1:3].T
    oracle = np.empty_like(native); rows = []
    for j in range(y.shape[1]):
        alpha = 1/p[j, 0]; yy = y[:, j]
        def terms(beta):
            eta = off[:, j]+x@beta; mu = np.exp(eta)
            if alpha == 0:
                ll = np.sum(yy*eta-mu-gammaln(yy+1))
            else:
                t = 1/alpha
                ll = np.sum(gammaln(yy+t)-gammaln(t)-gammaln(yy+1)
                            +yy*np.log(alpha*mu)-(yy+t)*np.log1p(alpha*mu))
            score = x.T@((yy-mu)/(1+alpha*mu))
            info = x.T@((mu*(1+alpha*yy)/(1+alpha*mu)**2)[:, None]*x)
            return -float(ll), -score, info
        opt = minimize(lambda b: terms(b)[0], np.zeros(x.shape[1]),
                       jac=lambda b: terms(b)[1], hess=lambda b: terms(b)[2],
                       method='trust-exact', options={'gtol': 1e-10, 'maxiter': 100})
        refined = root(lambda b: terms(b)[1], opt.x,
                       jac=lambda b: terms(b)[2], tol=1e-11)
        oracle[j] = refined.x
        assert np.max(np.abs(terms(refined.x)[1])) < 1e-8
        for name, beta in [('native', native[j]), ('default', default[j]), ('tight', tight[j])]:
            nll, gradient, info = terms(beta)
            assert np.linalg.eigvalsh(info).min() > 0
            rows.append(dict(gene=j, reference=name, nll=nll,
                nll_excess=nll-terms(refined.x)[0], score_inf=float(abs(gradient).max()),
                scaled_score=float(abs(gradient).max()/max(1, yy.sum())),
                information_min=float(np.linalg.eigvalsh(info).min()),
                beta_error=float(abs(beta-refined.x).max()),
                newton_decrement=float(gradient@np.linalg.solve(info, gradient)),
                optimizer_success=bool(opt.success), root_success=bool(refined.success)))
    pd.DataFrame(rows).to_csv(tmp_path/'independent-all-genes.csv', index=False)
    np.savetxt(tmp_path/'independent-beta.csv', oracle, delimiter=',')
    np.testing.assert_allclose(native, oracle, rtol=3e-5, atol=3e-5)
    np.testing.assert_allclose(tight, oracle, rtol=3e-5, atol=3e-5)
    target = np.median(design, axis=0); target[0] = 1
    if scale is not None: target[1] = np.log10(scale)
    mu0 = np.exp(p[:, 1:3]@target); sd0 = np.sqrt(mu0+mu0**2/p[:, 0])
    def derived(beta):
        mu = np.exp(off+x@beta.T)
        f = mu.mean(0) if floor == 'model_mean' else (np.median(y[y > 0])/5)**2
        r = (y-mu)/np.sqrt(np.maximum(mu+mu**2/p[:, 0], f))
        u = mu0+r*sd0
        return mu, r, u, np.maximum(0, np.rint(u))
    mo, ro, uo, co = derived(oracle); metrics = {}
    distance = abs(uo-(np.floor(uo)+.5))
    for name, beta in [('native', native), ('default', default), ('tight', tight)]:
        mu, r, u, c = derived(beta); movement = abs(u-uo)
        eta_error = float(abs(x@(beta-oracle).T).max())
        # Exact exp link bound, not an enlarged coefficient-parity tolerance.
        assert np.max(abs(mu/mo-1)) <= np.expm1(eta_error)+1e-12
        metrics[name] = dict(beta_max=float(abs(beta-oracle).max()),
            mu_relative=float(abs(mu/mo-1).max()), eta_error=eta_error,
            residual_max=float(abs(r-ro).max()), unrounded_umi_max=float(movement.max()),
            rounding_boundary_min=float(distance.min()),
            boundary_crossing_candidates=int(np.count_nonzero(movement >= distance)),
            rounded_umi_changes=int(np.count_nonzero(c != co)))
        if name != 'default':
            np.testing.assert_allclose(r, ro, rtol=3e-5, atol=3e-5)
            np.testing.assert_allclose(c, co, rtol=0, atol=1)
        # Fixture-specific scientific equivalence evidence: <0.001 UMI perturbation
        # and no half-integer crossing. This is NOT default numeric parity.
        assert movement.max() < .001
        assert np.all(movement < distance)
        np.testing.assert_array_equal(c, co)
    (tmp_path/'independent-prediction.json').write_text(json.dumps(metrics, indent=2))


def run_r_same(a, out, key, tmp_path, floor, scale):
    """Actual pinned get_model_pars_nonreg, residual and correct at same theta/offset."""
    p = out.uns[key]['models']['pooled'][:, :3]
    np.savetxt(tmp_path/'counts.csv', a.X.toarray(), delimiter=',', fmt='%d')
    np.savetxt(tmp_path/'pars.csv', p, delimiter=',')
    np.savetxt(tmp_path/'obs.csv', a.obs[['z','w']], delimiter=',')
    script = tmp_path/'oracle.R'
    script.write_text(r'''
library(sctransform); library(glmGamPoi); library(Matrix)
stopifnot(packageVersion('sctransform')=='0.4.3',packageVersion('glmGamPoi')=='1.26.0')
p<-commandArgs(TRUE)[1]; floor<-commandArgs(TRUE)[2]; sf<-if(commandArgs(TRUE)[3]=='NA') NA_real_ else as.numeric(commandArgs(TRUE)[3])
y<-t(as.matrix(read.csv(file.path(p,'counts.csv'),header=FALSE)))
rownames(y)<-paste0('g',seq_len(nrow(y))); colnames(y)<-paste0('c',seq_len(ncol(y)))
b<-as.matrix(read.csv(file.path(p,'pars.csv'),header=FALSE));rownames(b)<-rownames(y)
colnames(b)<-c('theta','(Intercept)','log_umi')
z<-as.matrix(read.csv(file.path(p,'obs.csv'),header=FALSE))
a<-data.frame(log_umi=as.numeric(log10(colSums(y))),z=z[,1],w=z[,2],row.names=colnames(y))
x<-model.matrix(~log_umi,a)
finite<-is.finite(b[,1]);nr<-matrix(NA_real_,nrow(y),3,dimnames=list(rownames(y),c('(Intercept)','z','w')))
nr[finite,]<-sctransform:::get_model_pars_nonreg(rownames(y)[finite],500,b,x,as(y,'dgCMatrix'),'y ~ z + w',a,0)
# Pinned MASS negative.binomial(Inf) can fail initialization; verify its mathematical limit separately.
for(j in which(!finite)) nr[j,]<-coef(glm(y[j,] ~ z + w,data=a,family=poisson(),offset=as.numeric(b[j,-1] %*% t(x))))
mu<-exp(tcrossprod(b[,-1,drop=FALSE],x)+tcrossprod(nr,model.matrix(~z+w,a)))
f<-if(floor=='model_mean') rowMeans(mu) else (median(y[y>0])/5)^2
r<-sctransform:::pearson_residual2(y,mu,b[,1],min_vars=rep(f,length.out=nrow(y)))
v<-list(y=r,model_str='y ~ log_umi',model_pars_fit=b,cell_attr=a,
 arguments=list(latent_var='log_umi',bin_size=500))
c<-sctransform::correct(v,scale_factor=sf,verbosity=0)
write.csv(nr,file.path(p,'nonreg-default.csv'))
write.csv(t(r),file.path(p,'residual-default.csv'));write.csv(t(c),file.path(p,'corrected-default.csv'))
# Separate tight-stopping diagnostic; preserve the actual default reference above.
for(j in which(finite)) nr[j,]<-coef(glm(y[j,] ~ z + w,data=a,
 family=MASS::negative.binomial(b[j,1]),offset=as.numeric(b[j,-1] %*% t(x)),
 control=glm.control(epsilon=1e-12,maxit=100)))
mu<-exp(tcrossprod(b[,-1,drop=FALSE],x)+tcrossprod(nr,model.matrix(~z+w,a)))
f<-if(floor=='model_mean') rowMeans(mu) else (median(y[y>0])/5)^2
r<-sctransform:::pearson_residual2(y,mu,b[,1],min_vars=rep(f,length.out=nrow(y)))
v$y<-r;c<-sctransform::correct(v,scale_factor=sf,verbosity=0)
write.csv(nr,file.path(p,'nonreg-tight.csv'));write.csv(t(r),file.path(p,'residual.csv'))
write.csv(t(c),file.path(p,'corrected.csv'))
''')
    subprocess.run([_paths.RSCRIPT,'--vanilla',str(script),str(tmp_path),
                    floor, 'NA' if scale is None else str(scale)], check=True)
    read = lambda f: pd.read_csv(tmp_path/(f+'.csv'), index_col=0).to_numpy()
    b = out.uns[key]['diagnostics']['pooled']['nonreg']['coefficients']
    default_error = float(np.max(np.abs(b-read('nonreg-default'))))
    # Default R stopping and a tight converged reference are reported separately.
    # Record the unchanged frozen comparison even when converged correctness passes.
    (tmp_path/'default-stopping.json').write_text(json.dumps(dict(max_error=default_error,
        frozen_pass=bool(np.allclose(b, read('nonreg-default'), rtol=3e-5, atol=3e-5)))))
    np.testing.assert_allclose(b, read('nonreg-tight'), rtol=3e-5, atol=3e-5)
    r = read('residual'); clip = out.uns[key]['res_clip_range']
    if isinstance(clip, str): clip = (-np.sqrt(a.n_obs/30), np.sqrt(a.n_obs/30))
    r = np.clip(r, *clip); r -= r.mean(0)
    actual = out.layers['sct_residuals']
    np.testing.assert_array_equal(np.isfinite(actual), np.isfinite(r))
    assert np.isfinite(actual).mean() > .9
    np.testing.assert_allclose(actual, r, rtol=3e-5, atol=3e-5)
    np.testing.assert_allclose(out.layers['sct_corrected'].toarray(), read('corrected'), atol=1, rtol=0)
    metrics = dict(max_coefficient_error=float(np.max(np.abs(b-read('nonreg-tight')))),
                   max_residual_error=float(np.max(np.abs(actual-r))), finite=int(np.isfinite(r).sum()))
    (tmp_path/'metrics.json').write_text(json.dumps(metrics, indent=2))
    independent_fixed_alpha(a, p, b, read('nonreg-default'), read('nonreg-tight'),
                            floor, scale, tmp_path)
    rd = np.clip(read('residual-default'), *clip); rd -= rd.mean(0)
    # Frozen default comparisons remain evidence, never a claimed default pass.
    # Scientific correctness above uses BOTH tight R and an independent optimum.
    evidence = dict(coefficient_max_error=default_error,
        coefficient_frozen_pass=bool(np.allclose(b, read('nonreg-default'), rtol=3e-5, atol=3e-5)),
        residual_max_error=float(np.max(np.abs(actual-rd))),
        residual_frozen_pass=bool(np.allclose(actual, rd, rtol=3e-5, atol=3e-5)),
        corrected_frozen_pass=bool(np.allclose(out.layers['sct_corrected'].toarray(),
                                             read('corrected-default'), atol=1, rtol=0)),
        decision='converged scientific correctness only; default numeric parity is separate')
    (tmp_path/'default-parity-evidence.json').write_text(json.dumps(evidence, indent=2))
    if os.environ.get('SCT_REQUIRE_DEFAULT_NONREG_PARITY') == '1':
        # Optional exact old contract: deliberately still fails for sampled design.
        np.testing.assert_allclose(b, read('nonreg-default'), rtol=3e-5, atol=3e-5)
        np.testing.assert_allclose(actual, rd, rtol=3e-5, atol=3e-5)
        np.testing.assert_allclose(out.layers['sct_corrected'].toarray(), read('corrected-default'), atol=1, rtol=0)


def test_actual_all_cell_r(fitted, tmp_path):
    a, out = fitted
    run_r_same(a, out, 'sct_v2', tmp_path, 'model_mean', 300)


def test_default_upstream_regularized_pipeline(fitted, tmp_path):
    a, out = fitted
    np.savetxt(tmp_path/'counts.csv', a.X.toarray(), delimiter=',', fmt='%d')
    np.savetxt(tmp_path/'obs.csv', a.obs[['z','w']], delimiter=',')
    script = tmp_path/'upstream.R'
    script.write_text(r'''
library(sctransform); library(glmGamPoi); library(Matrix)
stopifnot(packageVersion('sctransform')=='0.4.3',packageVersion('glmGamPoi')=='1.26.0')
p<-commandArgs(TRUE)[1];y<-t(as.matrix(read.csv(file.path(p,'counts.csv'),header=FALSE)))
rownames(y)<-paste0('g',seq_len(nrow(y)));colnames(y)<-paste0('c',seq_len(ncol(y)))
z<-as.matrix(read.csv(file.path(p,'obs.csv'),header=FALSE))
a<-data.frame(log_umi=as.numeric(log10(colSums(y))),z=z[,1],w=z[,2],row.names=colnames(y))
v<-vst(as(y,'dgCMatrix'),vst.flavor='v2',n_cells=ncol(y),n_genes=NULL,
 cell_attr=a,return_cell_attr=TRUE,min_variance='model_mean',res_clip_range=c(-Inf,Inf),verbosity=0)
b<-v$model_pars_fit;x<-model.matrix(~log_umi,a);finite<-is.finite(b[,1])
nr<-matrix(NA_real_,nrow(y),3)
nr[finite,]<-sctransform:::get_model_pars_nonreg(rownames(y)[finite],500,b,x,as(y,'dgCMatrix'),'y ~ z + w',a,0)
# Explicit Poisson limit only where pinned NB(Inf) cannot initialize.
for(j in which(!finite)) nr[j,]<-coef(glm(y[j,] ~ z + w,data=a,family=poisson(),offset=as.numeric(b[j,-1] %*% t(x))))
mu<-exp(tcrossprod(b[,-1,drop=FALSE],x)+tcrossprod(nr,model.matrix(~z+w,a)))
v$y<-sctransform:::pearson_residual2(y,mu,b[,1],min_vars=rowMeans(mu))
c<-sctransform::correct(v,scale_factor=300,verbosity=0)
clipped<-v$y;clipped[clipped< -.4]<- -.4;clipped[clipped> .7]<- .7
write.csv(t(clipped),file.path(p,'residual.csv'))
write.csv(t(c),file.path(p,'corrected.csv'));write.csv(b,file.path(p,'pars.csv'))
''')
    subprocess.run([_paths.RSCRIPT,'--vanilla',str(script),str(tmp_path)],check=True)
    read = lambda f: pd.read_csv(tmp_path/(f+'.csv'), index_col=0).to_numpy()
    r = read('residual'); r -= r.mean(0)
    np.testing.assert_array_equal(np.isfinite(out.layers['sct_residuals']),np.isfinite(r))
    assert np.isfinite(r).mean() > .9
    np.testing.assert_allclose(out.layers['sct_residuals'],r,rtol=.03,atol=.03)
    np.testing.assert_allclose(out.layers['sct_corrected'].toarray(),read('corrected'),rtol=0,atol=1)


@pytest.mark.parametrize('bad', ['missing','nan','inf','constant','rank','overlap','ols','reserved','duplicate','bool'])
def test_invalid_preflight(bad):
    a = data(); options = {}
    if bad == 'missing': options['nonreg_predictors']=['absent']
    if bad in ('nan','inf'): a.obs.loc[a.obs_names[0], 'z'] = np.nan if bad == 'nan' else np.inf
    if bad == 'constant': a.obs['z']=1.
    if bad == 'rank': a.obs['w']=a.obs['z']*2
    if bad == 'overlap': options.update(kind='design', predictors=['z'])
    if bad == 'ols': options['covariates']=['z']
    if bad == 'reserved': options['nonreg_predictors']=['log_umi']
    if bad == 'duplicate': options['nonreg_predictors']=['z','z']
    if bad == 'bool': a.obs['z']=True
    # Each public fit route is forbidden, including failures in later libraries.
    with patch('sctidy._kernels.sct_glmgampoi_pipeline._fit_library_v2', side_effect=AssertionError('fit started')):
        with pytest.raises((ValueError, TypeError)):
            call(a, **options)


def test_poisson_ineligible_and_injected_failure():
    rng = np.random.default_rng(7); x = np.column_stack([np.ones(40), np.linspace(-1,1,40)])
    y = sparse.csr_matrix(np.column_stack([rng.poisson(np.exp(.5+x[:,1])),np.zeros(40)]))
    pars = np.array([[np.inf,.5,0.,1.,0.],[np.nan,np.nan,np.nan,np.nan,np.nan]])
    b,d = _fit_nonreg(y,pars,np.ones((40,1)),x)
    assert d['fit_status'].tolist() == ['poisson_supplied','ineligible']
    assert np.isnan(b[1]).all() and np.isfinite(b[0]).all()
    with patch('sctidy._kernels.sct_glmgampoi_model.fit_glmgampoi', return_value=dict(
            diagnostics=[dict(usable=False,status='injected')],beta=np.zeros((1,2)))):
        with pytest.raises(ValueError,match='injected'):
            _fit_nonreg(y,pars,np.ones((40,1)),x)


def test_library_sources_isolation_dense_failure(tmp_path):
    a = data(); b = data(); b.obs_names = ['b'+v for v in b.obs_names]
    b.obs['z'] = b.obs['z']*.7 + .1
    both = ad.concat({'A': a, 'B': b}, label='library', index_unique=None)
    # All-data isolates library/source behavior from the protected raw-CR sampled boundary.
    full = call(both, kind='design', library_column='library')
    a.obs['library'] = 'A'
    single = call(a, kind='design', library_column='library')
    np.testing.assert_array_equal(full.layers['sct_residuals'][:16], single.layers['sct_residuals'])
    np.testing.assert_array_equal(full.layers['sct_corrected'][:16].toarray(), single.layers['sct_corrected'].toarray())
    for source in ['layer:counts', 'raw']:
        other = call(a, kind='design', library_column='library', source=source)
        np.testing.assert_array_equal(other.layers['sct_residuals'], single.layers['sct_residuals'])
    dense = a.copy(); dense.X = dense.X.toarray()
    other = call(dense, kind='design', library_column='library')
    np.testing.assert_array_equal(other.layers['sct_residuals'], single.layers['sct_residuals'])
    before = a.X.copy()
    with patch('sctidy._kernels.sct_glmgampoi_pipeline._fit_nonreg', side_effect=ValueError('injected nonreg failure')):
        with pytest.raises(ValueError, match='injected nonreg failure'):
            call(a, kind='design')
    assert 'sct_glmgampoi' not in a.uns and 'sct_residuals' not in a.layers
    assert (a.X != before).nnz == 0


def test_library_preflight_before_any_fit():
    a=data(); a.obs['library']=['A']*8+['B']*8
    a.obs.loc[a.obs_names[8:],'z']=1.
    with patch('sctidy._kernels.sct_glmgampoi_pipeline._fit_library_v2',side_effect=AssertionError('fit started')):
        with pytest.raises(ValueError,match='nonreg design'):
            call(a,library_column='library')
