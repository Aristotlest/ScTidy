"""Source fixed controls: arithmetic, fixed-theta likelihood, synthetic R."""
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

from sctidy.spatial.sct import (
    sctransform_glmgampoi,
    sctransform_glmgampoi_offset,
    sctransform_v2,
    sctransform_nb_theta_given,
)
from sctidy._kernels.sct_glmgampoi_pipeline import _fixed_intercept, _fit_library_design


def fixture(n=12, p=8):
    rng = np.random.default_rng(421)
    y = rng.negative_binomial(2, np.linspace(.12, .65, p), (n, p))+1
    a = ad.AnnData(sparse.csr_matrix(y))
    a.obs_names = [f'c{i}' for i in range(n)]
    a.var_names = [f'g{i}' for i in range(p)]
    return a


def call(a, kind='design', **kw):
    f = dict(design=sctransform_glmgampoi, offset=sctransform_glmgampoi_offset,
             v2=sctransform_v2, given=sctransform_nb_theta_given)[kind]
    opts = dict(source='X', library_column=None, covariates=[], random_seed=3, n_genes=None,
                res_clip_range=(-np.inf, np.inf))
    if kind in ('design', 'given'):
        opts['predictors'] = []
    if kind == 'given':
        opts['theta_given'] = pd.Series(np.linspace(2, 8, a.n_vars), index=a.var_names)
    opts.update(kw)
    return f(a, **opts)


def meta(out, kind):
    return out.uns['sct_'+dict(design='glmgampoi', offset='glmgampoi_offset',
                              v2='v2', given='nb_theta_given')[kind]]


@pytest.mark.parametrize('geo', [False, True])
def test_independent_offset_arithmetic(geo):
    y = np.array([[0, 3, 7], [2, 9, 1], [0, 2, 4]], dtype=float)
    mean = np.expm1(np.log1p(y).mean(0)) if geo else y.mean(0)
    expected = np.log(mean)-np.log(y.sum(1).mean())
    np.testing.assert_allclose(_fixed_intercept(sparse.csr_matrix(y), geo), expected, rtol=1e-14)


@pytest.mark.parametrize('kind', ['design', 'offset', 'v2', 'given'])
@pytest.mark.parametrize('flags', [(True, False), (False, True), (True, True)])
def test_fixed_replacements(kind, flags):
    a = fixture()
    out = call(a, kind, fix_intercept=flags[0], fix_slope=flags[1],
               use_geometric_mean_offset=True)
    m = meta(out, kind); pars = m['models']['pooled']
    if flags[0]:
        np.testing.assert_allclose(pars[:, 1], _fixed_intercept(a.X, True), rtol=1e-13)
    if flags[1]:
        np.testing.assert_array_equal(pars[:, 2], np.full(a.n_vars, np.log(10)))
    assert m['effective_controls']['fixed_mu_raw'] == (kind == 'design')
    assert m['requested_controls']['fix_intercept'] == flags[0]
    assert np.isfinite(out.layers['sct_residuals']).all()


@pytest.mark.parametrize('sampled', [False, True])
def test_fixed_theta_score_likelihood_outputs(sampled):
    a = fixture(n=18,p=4); supplied = pd.Series([2., np.inf, 5., 3.], index=a.var_names)
    out = call(a, 'given', theta_given=supplied.iloc[::-1], do_regularize=False,
               exclude_poisson=False, n_cells=12 if sampled else None,
               do_round=False, do_pos=False)
    m = meta(out, 'given'); pars = m['models']['pooled']; d = m['diagnostics']['pooled']
    np.testing.assert_array_equal(pars[:, 0], supplied)
    ids = a.obs_names.get_indexer(d['sampling']['selected_cell_ids'])
    y = a.X.toarray(); x = np.column_stack([np.ones(a.n_obs), np.log10(y.sum(1))])
    for j in range(a.n_vars):
        theta = supplied.iloc[j]; beta = pars[j, 1:3]; mu = np.exp(x@beta)
        score = x[ids].T@((y[ids,j]-mu[ids])/(1+mu[ids]/theta))
        np.testing.assert_allclose(score, 0, atol=1e-6)
        def ll(b):
            z=x[ids]@b
            return (y[ids,j]*z-np.exp(z)).sum() if np.isinf(theta) else (y[ids,j]*z-(y[ids,j]+theta)*np.logaddexp(np.log(theta),z)).sum()
        for v in [np.array([.001, 0]), np.array([0, .001])]:
            assert ll(beta) >= ll(beta+v)-1e-9
            assert ll(beta) >= ll(beta-v)-1e-9
        floor=(np.median(y[y>0])/5)**2
        r=(y[:,j]-mu)/np.sqrt(np.maximum(mu+mu**2/theta,floor))
        np.testing.assert_allclose(out.layers['sct_residuals'][:,j],r-r.mean(),atol=1e-9)
        mu0=np.exp(np.median(x,axis=0)@beta)
        expected=mu0+r*np.sqrt(mu0+mu0**2/theta)
        np.testing.assert_allclose(out.layers['sct_corrected'].toarray()[:,j],expected,atol=1e-9)
    np.testing.assert_array_equal(supplied.to_numpy(), [2,np.inf,5,3])


@pytest.mark.parametrize('bad', [None, [1,2], {'g0':2}, {'g0':True},
                               pd.Series([1,2],index=['g0','g0']),
                               pd.Series([2,3,4,0],index=['g0','g1','g2','g3']),
                               pd.Series([2,3,4,np.nan],index=['g0','g1','g2','g3']),
                               pd.Series([2,3,4,-np.inf],index=['g0','g1','g2','g3'])])
def test_theta_preflight(bad):
    with patch('sctidy._kernels.sct_glmgampoi_pipeline._fit_library_design', side_effect=AssertionError('fit called')):
        with pytest.raises(ValueError,match='theta_given'):
            call(fixture(p=4),'given',theta_given=bad,do_regularize=False)


@pytest.mark.parametrize('kind', ['design','offset','v2','given'])
def test_dense_sparse_libraries_nonmutation_h5ad(kind,tmp_path):
    a=fixture(n=20,p=4); a.layers['counts']=a.X.copy();a.raw=a.copy()
    a.obs['lib']=['a']*10+['b']*10
    a.obsm['spatial']=np.arange(40).reshape(20,2)
    before=a.X.toarray().copy(); dense=a.copy();dense.X=dense.X.toarray()
    opts=dict(do_regularize=False,exclude_poisson=False,fix_intercept=True,
              fix_slope=True,use_geometric_mean_offset=True,library_column='lib')
    one=call(a,kind,**opts);two=call(dense,kind,**opts)
    np.testing.assert_allclose(one.layers['sct_residuals'],two.layers['sct_residuals'])
    for y in (a.X,a.layers['counts'],a.raw.X,one.X):np.testing.assert_array_equal(y.toarray(),before)
    np.testing.assert_array_equal(one.obsm['spatial'],a.obsm['spatial'])
    one.write_h5ad(tmp_path/'fixed.h5ad')
    loaded=ad.read_h5ad(tmp_path/'fixed.h5ad')
    np.testing.assert_allclose(loaded.layers['sct_residuals'],one.layers['sct_residuals'])


R_ORACLE = r'''
library(sctransform);library(glmGamPoi);library(Matrix)
stopifnot(packageVersion('sctransform')=='0.4.3',packageVersion('glmGamPoi')=='1.26.0')
a<-commandArgs(TRUE);p<-a[1];method<-a[2];fi<-a[3]=='True';fs<-a[4]=='True';geo<-a[5]=='True';regularize<-a[6]=='True'
y<-t(as.matrix(read.csv(file.path(p,'counts.csv'),header=FALSE)))
rownames(y)<-paste0('g',0:(nrow(y)-1));colnames(y)<-paste0('c',0:(ncol(y)-1));y<-as(y,'dgCMatrix')
cs<-readLines(file.path(p,'cells.txt'));gs<-readLines(file.path(p,'genes.txt'))
ca<-data.frame(log_umi=log10(colSums(y)),umi=colSums(y),row.names=colnames(y))
theta<-setNames(seq(2,8,length.out=nrow(y)),rownames(y))
run<-function(label){
 raw<-sctransform:::get_model_pars(gs,500,y,'y ~ log_umi',cs,method,ca[cs,,drop=FALSE],if(method=='nb_theta_given')theta else NULL,'theta.ml',FALSE,fi,fs,TRUE,geo,0)
 write.csv(raw,file.path(p,paste0(label,'raw.csv')))
 raw[,1]<-pmax(raw[,1],1e-7)
 if(regularize){
  lg<-log10(sctransform:::row_gmean(y))
  fit<-sctransform:::reg_model_pars(raw,lg[gs],lg,ca,NULL,cs,gs,y,3,1,'od_factor',rowMeans(y),sctransform:::row_var(y),FALSE,fi,fs,TRUE,geo,0)
  write.csv(data.frame(gene=gs,outlier=attr(fit,'outliers')),file.path(p,paste0(label,'support.csv')),row.names=FALSE)
 }else fit<-raw
 write.csv(fit,file.path(p,paste0(label,'fit.csv')))
 x<-model.matrix(~log_umi,ca);mu<-exp(tcrossprod(fit[,-1,drop=FALSE],x))
 r<-sctransform:::pearson_residual2(y[rownames(fit),,drop=FALSE],mu,fit[,1],min_vars=rep((median(y[y>0])/5)^2,nrow(fit)))
 r<-as.matrix(r);dimnames(r)<-list(rownames(fit),colnames(y))
 v<-list(y=r,model_str='y ~ log_umi',model_pars_fit=fit,cell_attr=ca,arguments=list(latent_var='log_umi',bin_size=500))
 write.csv(t(r),file.path(p,paste0(label,'residual.csv')))
 write.csv(t(as.matrix(sctransform::correct(v,verbosity=0))),file.path(p,paste0(label,'corrected.csv')))
}
run('default-')
if(method=='glmGamPoi' && (fi||fs)){
 # Fixed-Mu raw path: the reference is real glmGamPoi 1.26.0 overdispersion_mle
 # (nlminb fallback chain), called by sctransform:::fit_overdisp_mle; no injection.
}else if(method=='nb_theta_given'){
 ns<-asNamespace('sctransform');unlockBinding('fit_nb_theta_given',ns)
 assign('fit_nb_theta_given',function(umi,model_str,data,theta_given){
  t(vapply(seq_len(nrow(umi)),function(j){y<-umi[j,];f<-glm(as.formula(model_str),data=data,family=MASS::negative.binomial(theta_given[j]),control=glm.control(epsilon=1e-12,maxit=200));c(theta_given[j],coef(f))},numeric(3)))
 },ns);lockBinding('fit_nb_theta_given',ns)
}else{
 ns<-asNamespace('glmGamPoi');original<-get('fitBeta_fisher_scoring',ns);unlockBinding('fitBeta_fisher_scoring',ns)
 assign('fitBeta_fisher_scoring',function(Y,model_matrix,exp_offset_matrix,thetas,beta_matSEXP,ridge_penalty_nl,tolerance,max_rel_mu_change,max_iter,...)original(Y,model_matrix,exp_offset_matrix,thetas,beta_matSEXP,ridge_penalty_nl,1e-14,max_rel_mu_change,max_iter,...),ns);lockBinding('fitBeta_fisher_scoring',ns)
}
run('reference-')
'''


@pytest.mark.parametrize('kind,fi,fs,geo,regularize', [
    ('design',True,False,False,True),('design',False,True,True,True),
    ('design',True,True,True,False),('offset',True,False,True,True),
    ('v2',True,True,True,True),('given',True,True,True,True),
    ('given',False,False,False,False)])
@pytest.mark.parametrize('sampled',[False,True])
def test_actual_pinned_r(kind,fi,fs,geo,regularize,sampled,tmp_path):
    a=fixture(n=16,p=10)
    # v2 forces exclusion, so compare its raw wrapper using the same R exclusion
    # below via an explicit source argument replacement.
    out=call(a,kind,fix_intercept=fi,fix_slope=fs,use_geometric_mean_offset=geo,
             do_regularize=regularize,exclude_poisson=False,
             n_cells=12 if sampled else None,n_genes=7 if sampled else None)
    m=meta(out,kind);d=m['diagnostics']['pooled'];sel=d['sampling']
    root=Path(os.environ.get('SCT_FIXED_ORACLE_DIR',str(tmp_path)))/f'{kind}-{fi}-{fs}-{geo}-{regularize}-{sampled}'
    root.mkdir(parents=True,exist_ok=True)
    np.savetxt(root/'counts.csv',a.X.toarray(),delimiter=',',fmt='%d')
    np.savetxt(root/'cells.txt',sel['selected_cell_ids'],fmt='%s')
    np.savetxt(root/'genes.txt',sel['selected_gene_ids'],fmt='%s')
    script=R_ORACLE
    if kind=='v2':
        script=script.replace("'theta.ml',FALSE,fi,fs", "'theta.ml',TRUE,fi,fs").replace("row_var(y),FALSE,fi,fs", "row_var(y),TRUE,fi,fs")
    (root/'oracle.R').write_text(script)
    method=dict(design='glmGamPoi',offset='glmGamPoi_offset',v2='glmGamPoi_offset',given='nb_theta_given')[kind]
    cmd=[_paths.RSCRIPT,'--vanilla',str(root/'oracle.R'),str(root),method,str(fi),str(fs),str(geo),str(regularize)]
    proc=subprocess.run(cmd,capture_output=True,text=True,timeout=80)
    (root/'R.log').write_text(proc.stdout+proc.stderr)
    (root/'command.json').write_text(json.dumps(dict(command=cmd,exit=proc.returncode)))
    assert proc.returncode==0,proc.stderr
    actual=m['models']['pooled'][:,:3]
    reference=pd.read_csv(root/'reference-fit.csv',index_col=0)
    ids=a.var_names.get_indexer(reference.index)
    expected=reference.to_numpy();actual=actual[ids]
    default=pd.read_csv(root/'default-fit.csv',index_col=0).to_numpy()
    finite=np.isfinite(expected)&np.isfinite(actual)
    raw=pd.read_csv(root/'reference-raw.csv',index_col=0)
    rawids=a.var_names.get_indexer(raw.index)
    raw_expected=raw.to_numpy()[:, :2] if kind in ('offset','v2') else raw.to_numpy()
    raw_actual=d['gene']['raw_parameters'][rawids].copy()
    if kind=='offset':
        cells=a.obs_names.get_indexer(sel['selected_cell_ids'])
        mean_exposure=a.X.toarray().sum(1)[cells].mean()
        raw_actual[:,0]=np.minimum(raw_actual[:,0],np.exp(raw_actual[:,1])*mean_exposure/1e-4)
    rr=pd.read_csv(root/'reference-residual.csv',index_col=0).to_numpy();rr-=rr.mean(0)
    cc=pd.read_csv(root/'reference-corrected.csv',index_col=0).to_numpy()
    rawfin=np.isfinite(raw_expected)&np.isfinite(raw_actual)
    def _mx(x):
        return float(np.max(x)) if x.size else 0.
    record=dict(default_max_absolute=_mx(np.abs(actual[finite]-default[finite])),
                reference_max_absolute=_mx(np.abs(actual[finite]-expected[finite])),
                reference_max_relative=_mx(np.abs(actual[finite]-expected[finite])/np.maximum(np.abs(expected[finite]),1e-300)),
                raw_max_absolute=_mx(np.abs(raw_actual[rawfin]-raw_expected[rawfin])),
                raw_max_relative=_mx(np.abs(raw_actual[rawfin]-raw_expected[rawfin])/np.maximum(np.abs(raw_expected[rawfin]),1e-300)),
                residual_max_absolute=_mx(np.abs(out.layers['sct_residuals'][:,ids]-rr)),
                corrected_max_absolute=_mx(np.abs(out.layers['sct_corrected'].toarray()[:,ids]-cc)),
                strict_1e_6_pass=bool(np.allclose(actual,expected,rtol=1e-6,atol=1e-6)),
                strict_default_1e_6_pass=bool(np.allclose(actual,default,rtol=1e-6,atol=1e-6)))
    (root/'comparison.json').write_text(json.dumps(record,indent=2))
    np.testing.assert_array_equal(np.isinf(actual),np.isinf(expected))
    np.testing.assert_allclose(actual,expected,rtol=1e-6,atol=1e-6)
    np.testing.assert_allclose(raw_actual,raw_expected,rtol=.01,atol=.01)
    if regularize:
        support=pd.read_csv(root/'reference-support.csv')
        np.testing.assert_array_equal(d['gene']['regularization_support'][rawids],~support.outlier.to_numpy())
    np.testing.assert_allclose(out.layers['sct_residuals'][:,ids],rr,rtol=.01,atol=.01)
    np.testing.assert_allclose(out.layers['sct_corrected'].toarray()[:,ids],cc,rtol=0,atol=1)
    if kind in ('design','offset','v2'):
        # glmGamPoi 1.26.0 overdispersion_mle / glm_gp offset path are exact ports (batch10c,
        # observed: fit and raw rel <= 9e-15, residual abs <= 1e-14, corrected identical).
        # rtol/atol 1e-10: frozen R values, whose last bits vary with the CPU.
        np.testing.assert_allclose(actual,expected,rtol=1e-10,atol=0)
        np.testing.assert_allclose(raw_actual,raw_expected,rtol=1e-10,atol=0)
        np.testing.assert_allclose(out.layers['sct_residuals'][:,ids],rr,rtol=0,atol=1e-10)
        np.testing.assert_array_equal(out.layers['sct_corrected'].toarray()[:,ids],cc)


@pytest.mark.parametrize('opts',[dict(fix_intercept=1),dict(fix_slope=None),
    dict(use_geometric_mean_offset=True),dict(fix_intercept=True,predictors=['z'])])
def test_fixed_preflight(opts):
    a=fixture();a.obs['z']=np.sin(np.arange(a.n_obs))
    with patch('sctidy._kernels.sct_glmgampoi_pipeline._fit_library_design',side_effect=AssertionError('fit')):
        with pytest.raises(ValueError):call(a,**opts)


def test_geo_eps_independence_and_real_effect():
    a=fixture(p=3)
    opts=dict(fix_intercept=True,fix_slope=True,do_regularize=False)
    arithmetic=call(a,**opts)
    one=call(a,use_geometric_mean_offset=True,gmean_eps=.1,**opts)
    two=call(a,use_geometric_mean_offset=True,gmean_eps=5,use_geometric_mean=False,**opts)
    np.testing.assert_array_equal(one.layers['sct_residuals'],two.layers['sct_residuals'])
    np.testing.assert_array_equal(meta(one,'design')['models']['pooled'],meta(two,'design')['models']['pooled'])
    assert not np.allclose(arithmetic.layers['sct_residuals'],one.layers['sct_residuals'])


def test_given_extra_predictor_and_source_axis():
    a=fixture(p=3);a.obs['z']=np.sin(np.arange(a.n_obs));a.layers['counts']=a.X.copy()
    theta=pd.Series(dict(zip(a.var_names,[3.,4.,5.])))
    out=call(a,'given',theta_given=theta,predictors=['z'],source='layer:counts',do_regularize=False,exclude_poisson=False)
    m=meta(out,'given');assert m['models']['pooled'].shape==(3,6)
    np.testing.assert_array_equal(m['models']['pooled'][:,0],theta)
    # A full source key contract is deliberately not a fitting-subset contract.
    with pytest.raises(ValueError,match='theta_given'):
        call(a,'given',theta_given=theta.iloc[:2],n_genes=2)


def test_poisson_replacement_then_fixed_intercept():
    a=fixture(n=12,p=10)
    y=a.X.toarray();y[:,-1]=2;a.X=sparse.csr_matrix(y)
    out=call(a,'given',fix_intercept=True,use_geometric_mean_offset=True)
    m=meta(out,'given');pars=m['models']['pooled'];d=m['diagnostics']['pooled']['gene']
    assert pars[-1,3]==1 and np.isinf(pars[-1,0])
    assert not d['regularization_support'][-1]
    np.testing.assert_allclose(pars[:,1],_fixed_intercept(a.X,True))


def test_fixed_mu_raw_flag_independence():
    a=fixture(p=3)
    one=call(a,fix_intercept=True,do_regularize=False)
    two=call(a,fix_slope=True,do_regularize=False)
    np.testing.assert_array_equal(meta(one,'design')['models']['pooled'],meta(two,'design')['models']['pooled'])
    pars=meta(one,'design')['models']['pooled']
    np.testing.assert_allclose(pars[:,1],_fixed_intercept(a.X))
    np.testing.assert_allclose(pars[:,2],np.log(10))
