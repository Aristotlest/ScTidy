"""Portable deterministic synthetic checks; R oracles generated only in tmp_path.

Predeclared tight VGAM tolerances: matrix/response 3e-13; LL/LR 2e-8;
p/BH 2e-9 absolute + 2e-7 relative; predictions/coordinate-identical beta
3e-6 absolute + 3e-7 relative. Raw epsilon=.1 differences measured, not fitted.
"""
from tests import _paths
from tests._monocle2_dplyr_shim import MONOCLE2_DPLYR_SHIM
from pathlib import Path
import json
import subprocess

import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from scipy.special import gammaln
from scipy.stats import chi2, nbinom, false_discovery_control
from scipy.optimize import minimize
from scipy.optimize._numdiff import approx_derivative

from sctidy.trajectory.monocle2_smooth import (
    run_monocle2_design_test,
    NaturalSplineBasis,
    fit_monocle2_fixed_size_nb_glm,
    _loglik_score_info,
    _design_check,
)
from sctidy.trajectory.monocle2_differential import run_monocle2_differential_gene_test


@pytest.fixture
def data():
    rng = np.random.default_rng(404)
    n = 192
    pt = np.tile(np.linspace(0, 1, n//2), 2)
    condition = np.repeat(['A', 'B'], n//2)
    batch = np.tile(['X', 'Y', 'Z'], n//3)
    age = rng.normal(size=n)
    sf = np.exp(.18*np.sin(np.arange(n)))
    nuisance = .25*(batch == 'Y')-.15*(batch == 'Z')+.18*age
    eta = np.array([1.7+nuisance+.7*(condition == 'B'),
                    1.5+nuisance+pt+.5*(condition == 'B'),
                    1.6+nuisance+pt+3*(condition == 'B')*(pt-.5)])
    raw = rng.negative_binomial(5, 5/(5+np.exp(eta)*sf))
    cells = pd.Index([f'cell_{i}' for i in range(n)])
    counts = pd.DataFrame(raw, index=['condition', 'additive', 'interaction'], columns=cells)
    meta = pd.DataFrame(dict(condition=condition, batch=batch, age=age,
        Pseudotime=pt, State=pd.Categorical(np.tile([0, 1, 2], n//3), categories=[0,1,2,9]),
        celltype='T', unused_NA=np.nan), index=cells)
    return counts, meta, pd.Series(sf, index=cells)


def run(data, **kw):
    y,m,sf = data
    return run_monocle2_design_test(y,m,condition_column='condition',size_factors=sf,
        dispersion_function=lambda mu:.2,**kw)


def test_nested_actual_fits_and_independent_math(data):
    y,m,sf=data
    for test in ('condition','interaction'):
        r=run(data,test=test,batch_column='batch',numeric_covariates=['age'])
        d=r.attrs['design']; X=d['full']; R=d['reduced']
        assert r.full_converged.all() and r.reduced_converged.all()
        assert r.df.eq(1 if test=='condition' else 3).all()
        np.testing.assert_allclose(X@np.linalg.lstsq(X,R,rcond=None)[0],R,atol=1e-13)
        np.testing.assert_allclose(r.LR,2*(r.full_loglik-r.reduced_loglik),atol=1e-12)
        np.testing.assert_allclose(r.p_value,chi2.sf(r.LR,r.df))
        np.testing.assert_allclose(r.fdr,false_discovery_control(r.p_value))
        response=np.rint(y.iloc[0].to_numpy()/sf.to_numpy())
        b=np.linspace(-.1,.3,X.shape[1]); mu=np.exp(X@b); size=5.
        # Independent fixed-r formula and analytic score, not optimizer helper.
        ll=np.sum(gammaln(response+size)-gammaln(size)-gammaln(response+1)
                  +size*np.log(size/(size+mu))+response*np.log(mu/(size+mu)))
        score=X.T@(size*(response-mu)/(size+mu))
        got=_loglik_score_info(b,X,response,size)
        assert got[0]==pytest.approx(ll,abs=1e-11)
        np.testing.assert_allclose(got[1],score,atol=1e-12)
        np.testing.assert_allclose(score,approx_derivative(lambda v:nbinom.logpmf(
            response,size,size/(size+np.exp(X@v))).sum(),b).ravel(),atol=3e-7,rtol=3e-7)
        independent=minimize(lambda v:-nbinom.logpmf(response,size,size/(size+np.exp(X@v))).sum(),
                             np.zeros(X.shape[1]),method='BFGS',options={'gtol':1e-7})
        native=fit_monocle2_fixed_size_nb_glm(X,response,size)
        assert native['loglik']==pytest.approx(-independent.fun,abs=2e-8)
        np.testing.assert_allclose(native['fitted'],np.exp(X@independent.x),atol=2e-5,rtol=3e-6)
    assert run(data,test='interaction',batch_column='batch',numeric_covariates=['age']).loc['interaction','p_value']<1e-5


def test_simple_category_and_spline_reduction(data):
    y,m,sf=data
    r=run(data)
    old=run_monocle2_differential_gene_test(y,m,cell_type_column='condition',size_factors=sf,dispersion_function=lambda mu:.2)
    np.testing.assert_allclose(r.LR,old.LR,atol=2e-10)
    r=run(data,test='interaction')
    B=NaturalSplineBasis(m.Pseudotime).transform(m.Pseudotime)
    d=r.attrs['design']; dummy=(m.condition=='B').to_numpy()[:,None]
    np.testing.assert_allclose(d['reduced'],np.c_[np.ones(len(m)),B,dummy],atol=1e-14)
    np.testing.assert_allclose(d['full'],np.c_[d['reduced'],B*dummy],atol=1e-14)
    np.testing.assert_allclose(d['basis']['knots'],np.quantile(m.Pseudotime,[1/3,2/3]))


@pytest.mark.parametrize('test',['condition','interaction'])
def test_alignment_reversal_sparse_nonmutation(data,test):
    y,m,sf=data
    originals=[v.copy(deep=True) for v in data]
    kw=dict(test=test,batch_column='batch',numeric_covariates=['age'])
    a=run(data,**kw)
    b=run((y.iloc[::-1,::-1],m.sample(frac=1,random_state=7),sf.iloc[::-1]),**kw)
    np.testing.assert_allclose(a.LR,b.loc[y.index,'LR'],atol=3e-10)
    m2=m.copy(); m2['Pseudotime']=1-m.Pseudotime
    m2['condition']=pd.Categorical(m.condition.map({'A':'z','B':'a'}),categories=['unused','a','z'])
    c=run((y,m2,sf),**kw)
    np.testing.assert_allclose(a.LR,c.LR,atol=3e-10)
    s=run_monocle2_design_test(sparse.csc_matrix(y),m,condition_column='condition',size_factors=sf,
        dispersion_function=lambda mu:.2,gene_ids=y.index,cell_ids=y.columns,**kw)
    pd.testing.assert_frame_equal(a,s)
    for value,original in zip(data,originals):
        if isinstance(value,pd.DataFrame): pd.testing.assert_frame_equal(value,original)
        else: pd.testing.assert_series_equal(value,original)
    assert m.unused_NA.isna().all() and 9 in m.State.cat.categories


@pytest.mark.parametrize('what',['confounded','numeric_category','numeric_string','NA','inf',
    'condition_numeric','batch_na','duplicate_column','constant','support','no_overlap','barcode','sf'])
def test_structural_rejection(data,what):
    y,m,sf=data; m=m.copy(); sf=sf.copy()
    kw=dict(batch_column='batch',numeric_covariates=['age'])
    if what=='confounded': m['batch']=m.condition
    if what=='numeric_category': m['age']=pd.Categorical(m.age)
    if what=='numeric_string': m['age']=m.age.astype(str)
    if what=='NA': m.loc[m.index[0],'age']=np.nan
    if what=='inf': m.loc[m.index[0],'age']=np.inf
    if what=='condition_numeric': m['condition']=(m.condition=='B').astype(int)
    if what=='batch_na': m.loc[m.index[0],'batch']=None
    if what=='duplicate_column': kw['numeric_covariates']=['age','age']
    if what=='constant': m['age']=1.
    if what=='support': m['condition']=['A']+['B']*(len(m)-1)
    if what=='no_overlap':
        m.loc[m.condition=='B','Pseudotime']+=2; kw['test']='interaction'
    if what=='barcode': m=m.rename(index={m.index[0]:'wrong'})
    if what=='sf': sf.iloc[0]=0
    with pytest.raises(ValueError): run((y,m,sf),**kw)


def test_low_df_non_nested_and_budget(data):
    with pytest.raises(MemoryError,match='estimate'): run(data,max_memory_bytes=1024)
    y,m,sf=data
    with pytest.raises(ValueError): run((y.iloc[:,:4],m.iloc[:4],sf.iloc[:4]),test='interaction')
    with pytest.raises(ValueError,match='support'):
        mm=m.copy(); mm.loc[mm.condition=='B','Pseudotime']=.5
        run((y,mm,sf),test='interaction')
    X=np.c_[np.ones(8),np.arange(8)]
    assert _design_check(X,(np.arange(8)**2)[:,None])[1]=='non_nested_design'
    assert _design_check(np.eye(8),np.ones((8,1)))[1]=='insufficient_cells'


def test_boundaries_na_bh_nonconvergence(data):
    y,m,sf=data; y=y.copy(); y.loc['zero']=0
    y.loc['factor_zero']=y.iloc[0]; y.loc['factor_zero',m.condition=='B']=0
    r=run((y,m,sf),batch_column='batch',numeric_covariates=['age'])
    assert r.loc['zero','reason']=='all_zero_boundary'
    assert r.loc['factor_zero','reason']=='zero_only_factor_level_boundary'
    assert r.loc[['zero','factor_zero'],['LR','p_value','fdr']].isna().all().all()
    ok=r.p_value.notna(); np.testing.assert_allclose(r.loc[ok,'fdr'],false_discovery_control(r.loc[ok,'p_value']))
    fail=run(data,max_iter=1,test='interaction')
    assert fail.p_value.isna().all() and fail.reason.str.contains('max_iter').all()
    for alpha in [0,-1,np.nan,np.inf,True,1j,None]:
        failed=run_monocle2_design_test(y,m,condition_column='condition',size_factors=sf,dispersion_function=lambda mu:alpha)
        assert failed.p_value.isna().all() and failed.reason.notna().all()


def test_round_response_hint_source_default_and_explicit_zero(data):
    y,m,sf=data; y=y.astype(float)+.25
    seen=[]
    r=run_monocle2_design_test(y,m,condition_column='condition',size_factors=sf,
        dispersion_function=lambda v:seen.append(v) or .2,count_mode='rounded_reference')
    np.testing.assert_allclose(seen,np.rint(y).mean(axis=1))
    np.testing.assert_allclose(r['mean'],np.rint(y/sf).mean(axis=1))
    absolute=run((y,m,sf),count_mode='rounded_reference',relative_expression=False)
    np.testing.assert_allclose(absolute['mean'],np.rint(y).mean(axis=1))
    low=y.iloc[:1]*0+.4; low.loc[:,m.condition=='A']=.1
    def forbidden(mu): raise AssertionError('NULL hint must not call trend')
    inf=run_monocle2_design_test(low,m,condition_column='condition',size_factors=sf*0+.1,
        dispersion_function=forbidden,count_mode='rounded_reference')
    assert inf['size'].eq(np.inf).all() and inf.reason.eq('source_default_size_infinite').all()
    assert inf.p_value.notna().all()
    X=inf.attrs['design']['full']; response=np.rint(low.iloc[0]/.1)
    mu=np.where(m.condition=='A',1.,4.)
    from scipy.stats import poisson
    ll=poisson.logpmf(response,mu).sum()
    assert inf.full_loglik.iloc[0]==pytest.approx(ll,abs=1e-10)
    bad=run_monocle2_design_test(y,m,condition_column='condition',size_factors=sf,
        dispersion_function=lambda mu:0,count_mode='rounded_reference')
    assert bad.p_value.isna().all()


@pytest.mark.parametrize('bad',[True,1j,np.nan,-1.,np.inf])
@pytest.mark.parametrize('as_sparse',[False,True])
def test_invalid_counts_no_lossy_conversion(data,bad,as_sparse):
    y,m,sf=data
    dtype=complex if isinstance(bad,complex) else bool if isinstance(bad,bool) else float
    values=y.to_numpy().astype(dtype); values[0,0]=bad
    x=sparse.csr_matrix(values) if as_sparse else pd.DataFrame(values,index=y.index,columns=y.columns)
    ids=dict(gene_ids=y.index,cell_ids=y.columns) if as_sparse else {}
    with pytest.raises(ValueError,match='counts must be finite nonnegative real'):
        run_monocle2_design_test(x,m,condition_column='condition',size_factors=sf,
                    dispersion_function=lambda mu:.2,**ids)


def test_three_levels_numeric_only_no_pt_and_residual_df(data):
    y,m,sf=data; m=m.copy(); m['condition']=np.tile(['A','B','C'],len(m)//3)
    m=m.drop(columns=['Pseudotime'])
    r=run((y,m,sf),numeric_covariates=['age'])
    assert r.df.eq(2).all() and r.p_value.notna().all()
    assert r.attrs['design']['full'].shape[1]==4
    # Four cells with four independent columns: no residual degrees of freedom.
    small=y.iloc[:,:4]; mm=m.iloc[:4].copy(); mm['condition']=['A','B','A','B']
    mm['z']=[0.,0.,1.,0.]; mm['age']=[0.,0.,0.,1.]
    with pytest.raises(ValueError,match='insufficient_cells'):
        run((small,mm,sf.iloc[:4]),numeric_covariates=['age','z'])


def test_negative_lr_roundoff_policy(data,monkeypatch):
    from sctidy.trajectory import monocle2_smooth as mod
    actual=mod.fit_monocle2_fixed_size_nb_glm
    def broken(X,y,size,**kw):
        r=actual(X,y,size,**kw)
        r['loglik']=-100.-(1e-13 if X.shape[1]>1 else 0)
        return r
    monkeypatch.setattr(mod,'fit_monocle2_fixed_size_nb_glm',broken)
    r=run(data)
    assert r.LR.eq(0).all() and r.p_value.eq(1).all()
    def material(X,y,size,**kw):
        r=actual(X,y,size,**kw); r['loglik']=-100.-(1e-4 if X.shape[1]>1 else 0); return r
    monkeypatch.setattr(mod,'fit_monocle2_fixed_size_nb_glm',material)
    r=run(data)
    assert r.p_value.isna().all() and r.reason.eq('invalid_likelihood_ratio').all()


# No dependency-based skips: missing R/VGAM is a visible failure of this oracle.
R_ORACLE = MONOCLE2_DPLYR_SHIM + r'''
suppressPackageStartupMessages(library(monocle))
suppressPackageStartupMessages(library(VGAM))
args <- commandArgs(TRUE); setwd(args[1])
meta <- read.csv('meta.csv',row.names=1,check.names=FALSE)
raw <- as.matrix(read.csv('counts.csv',row.names=1,check.names=FALSE))
meta$condition <- factor(meta$condition,levels=unique(meta$condition))
meta$batch <- factor(meta$batch,levels=unique(meta$batch))
B <- sm.ns(meta$Pseudotime,df=3)
write.csv(B,'basis.csv',row.names=FALSE)
ans <- list()
for (test in c('condition','interaction')) {
 if (test=='condition') {
  full <- ~ batch+age+condition; reduced <- ~batch+age
 } else {
  full <- ~ batch+age+sm.ns(Pseudotime,df=3)*condition
  reduced <- ~batch+age+sm.ns(Pseudotime,df=3)+condition
 }
 # Explicit same frozen basis for both likelihood fits, plus direct formula
 # matrices for verification that VGAM's sm.ns produces this same basis.
 F <- model.matrix(full,meta); R <- model.matrix(reduced,meta)
 if (test=='interaction') {
   frozen <- cbind(1,model.matrix(~batch+age,meta)[,-1],B,
                    as.numeric(meta$condition=='B'),B*as.numeric(meta$condition=='B'))
   stopifnot(max(abs(F-frozen))<1e-13)
   stopifnot(max(abs(R-frozen[,seq_len(ncol(R))]))<1e-13)
 }
 write.csv(F,paste0(test,'-full-matrix.csv'),row.names=FALSE)
 write.csv(R,paste0(test,'-reduced-matrix.csv'),row.names=FALSE)
 for (epsilon in c(.1,1e-12)) for (i in seq_len(nrow(raw))) {
  y <- round(raw[i,]/meta$sf)
  hint <- monocle:::calculate_NB_dispersion_hint(function(mu).2,round(raw[i,]))
  stopifnot(identical(hint,.2))
  size <- 1/hint
  # vglm with matrix predictors preserves F/R and their shared basis.
  f <- vglm(y ~ F-1,negbinomial.size(size=size),epsilon=epsilon,maxit=200)
  r <- vglm(y ~ R-1,negbinomial.size(size=size),epsilon=epsilon,maxit=200)
  llf <- as.numeric(logLik(f)); llr <- as.numeric(logLik(r))
  lr <- 2*(llf-llr); d <- qr(F)$rank-qr(R)$rank
  ans[[length(ans)+1]] <- data.frame(test=test,epsilon=epsilon,gene=rownames(raw)[i],
     raw_mean=mean(round(raw[i,])),mean=mean(y),size=size,full_loglik=llf,reduced_loglik=llr,
     LR=lr,df=d,pval=pchisq(lr,d,lower.tail=FALSE))
  # Direct sm.ns formula fits must optimize the same frozen nested matrices.
  dat <- meta; dat$y <- y
  direct_full <- update(full,y~.)
  direct_reduced <- update(reduced,y~.)
  ff <- vglm(direct_full,data=dat,negbinomial.size(size=size),epsilon=epsilon,maxit=200)
  rr <- vglm(direct_reduced,data=dat,negbinomial.size(size=size),epsilon=epsilon,maxit=200)
  stopifnot(abs(as.numeric(logLik(ff))-llf)<2e-8)
  stopifnot(abs(as.numeric(logLik(rr))-llr)<2e-8)
  if (epsilon==.1) {
    # Run the actual installed Monocle helper in a local environment supplying
    # its free metadata/size-factor variables, without modifying its namespace.
    helper <- monocle:::diff_test_helper
    local_env <- list2env(as.list(meta),parent=environment(helper))
    local_env$Size_Factor <- meta$sf; environment(helper) <- local_env
    hr <- helper(raw[i,],paste(deparse(full),collapse=''),
        paste(deparse(reduced),collapse=''),negbinomial.size(),TRUE,NULL,function(mu).2)
    stopifnot(abs(hr$pval-pchisq(lr,d,lower.tail=FALSE))<2e-9)
  }
  prefix <- paste(test,i,if(epsilon==.1)'default' else 'tight',sep='-')
  write.csv(data.frame(y=y,full=fitted(f)[,1],reduced=fitted(r)[,1]),paste0(prefix,'-fitted.csv'),row.names=FALSE)
  write.csv(data.frame(full=coef(f)),paste0(prefix,'-coef.csv'),row.names=FALSE)
 }
}
a <- do.call(rbind,ans); a$qval <- NA_real_
for(test in unique(a$test)) for(e in unique(a$epsilon)) {
 j <- a$test==test & a$epsilon==e; a$qval[j]<-p.adjust(a$pval[j],'BH')
}
write.csv(a,'oracle.csv',row.names=FALSE)
cat('monocle',as.character(packageVersion('monocle')),'VGAM',as.character(packageVersion('VGAM')),'\n')
cat('licenses',packageDescription('monocle')$License,packageDescription('VGAM')$License,'\n')
'''


def test_actual_vgam_nested_oracle(data,tmp_path):
    y,m,sf=data
    m.assign(sf=sf).to_csv(tmp_path/'meta.csv'); y.to_csv(tmp_path/'counts.csv')
    script=tmp_path/'oracle.R'; script.write_text(R_ORACLE)
    proc=subprocess.run([_paths.RSCRIPT,'--vanilla',str(script),str(tmp_path)],
        capture_output=True,text=True,timeout=180)
    (tmp_path/'R.log').write_text(proc.stdout+proc.stderr)
    assert proc.returncode==0,proc.stdout+proc.stderr
    ref=pd.read_csv(tmp_path/'oracle.csv').rename(columns={'pval':'p_value','qval':'fdr'})  # R monocle names
    metrics={}
    for test in ('condition','interaction'):
        native=run(data,test=test,batch_column='batch',numeric_covariates=['age'])
        d=native.attrs['design']
        for kind in ['full','reduced']:
            np.testing.assert_allclose(d[kind],pd.read_csv(tmp_path/f'{test}-{kind}-matrix.csv'),atol=3e-13)
        tight=ref[(ref.test==test)&(ref.epsilon==1e-12)].set_index('gene').loc[y.index]
        default=ref[(ref.test==test)&(ref.epsilon==.1)].set_index('gene').loc[y.index]
        for col in ['full_loglik','reduced_loglik','LR','df','size','mean','raw_rounded_mean','p_value','fdr']:
            expected=tight['raw_mean' if col=='raw_rounded_mean' else col]
            np.testing.assert_allclose(native[col],expected,atol=2e-9 if col in ['p_value','fdr'] else 2e-8,rtol=2e-7)
        for i in range(len(y)):
            prediction=pd.read_csv(tmp_path/f'{test}-{i+1}-tight-fitted.csv')
            response=np.rint(y.iloc[i].to_numpy()/sf)
            np.testing.assert_allclose(response,prediction.y,atol=0)
            for kind in ['full','reduced']:
                fit=fit_monocle2_fixed_size_nb_glm(d[kind],response,5.)
                np.testing.assert_allclose(fit['fitted'],prediction[kind],atol=3e-6,rtol=3e-7)
                if kind=='full':
                    coef=pd.read_csv(tmp_path/f'{test}-{i+1}-tight-coef.csv')['full']
                    np.testing.assert_allclose(fit['coefficients'],coef,atol=3e-6,rtol=3e-7)
        metrics[test]={col:dict(tight_max_abs=float(np.max(np.abs(native[col]-tight[col]))),
                                default_max_abs=float(np.max(np.abs(native[col]-default[col]))))
                       for col in ['full_loglik','reduced_loglik','LR','p_value','fdr']}
    print('VGAM_METRICS',json.dumps(metrics,sort_keys=True))
    (tmp_path/'metrics.json').write_text(json.dumps(metrics,indent=2))
