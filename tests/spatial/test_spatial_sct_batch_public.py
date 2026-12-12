"""Public batch integration tests with actual synthetic fits, never mock success."""
from tests import _paths
import inspect
import json
import subprocess
import hashlib
import importlib.util
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from anndata import AnnData, read_h5ad
from sctidy.spatial import sct


def data(batches=2):
    rng = np.random.default_rng(1783)
    n, p = 48, 72
    means = np.exp(rng.uniform(.5, 4, p))
    y = rng.negative_binomial(3, 3/(3+means*rng.lognormal(0, .3, (n, p))))+1
    obs = pd.DataFrame({'z': rng.normal(size=n), 'w': rng.normal(size=n)},
                       index=[f'cell_{j*7}' for j in range(n)])
    levels = ['B', 'A', 'C'][:batches]
    obs['batch'] = pd.Categorical(np.resize(levels, n), categories=levels)
    obs['group'] = pd.Categorical(np.resize(['Y','X'], n), categories=['Y','X'])
    # Nonreg factors must vary within every batch.
    obs['group'] = pd.Categorical(np.repeat(np.resize(['Y','X'], n//2), 2), categories=['Y','X'])
    a = AnnData(sparse.csr_matrix(y), obs=obs)
    a.var_names = [f'g{j*11}' for j in range(p)]
    a.layers['counts'] = a.X.copy()
    return a


def call(a, method='nb_theta_given', sampled=False, **kw):
    opts = dict(source='layer:counts', library_column=None, covariates=[], random_seed=19,
                min_cells=1, n_cells=36 if sampled else None,
                n_genes=56 if sampled else None, batch_column='batch', exclude_poisson=False)
    if method in ('glmgampoi', 'nb_theta_given'):
        opts['predictors'] = ['z']
    if method == 'nb_theta_given':
        opts['theta_given'] = pd.Series(np.linspace(2,8,a.n_vars), index=a.var_names)
    opts.update(kw)
    return getattr(sct, 'sctransform_'+method)(a, **opts)


@pytest.mark.parametrize('method', ['glmgampoi','glmgampoi_offset','v2','nb_theta_given'])
@pytest.mark.parametrize('sampled', [False, True])
def test_public_chain(method, sampled, tmp_path):
    a = data()
    before = a.X.copy()
    out = call(a, method, sampled, nonreg_predictors=['w'])
    meta = out.uns['sct_'+method]
    assert out is not a and 'sct_residuals' not in a.layers
    assert (a.X != before).nnz == 0 and (out.X != before).nnz == 0
    assert np.isfinite(out.layers['sct_residuals']).all()
    assert meta['slope_estimation'].startswith('free batch-specific')
    assert meta['effective_controls']['regularization_exclude_poisson'] is False
    d = meta['diagnostics']['pooled']
    assert d['sampling']['actual_cells'] == (36 if sampled else 48)
    assert len(d['regularization']['step1_gene_ids']) == (56 if sampled else 72)
    out.write_h5ad(tmp_path/'out.h5ad')
    restored = read_h5ad(tmp_path/'out.h5ad')
    np.testing.assert_array_equal(restored.uns['sct_'+method]['models']['pooled'], meta['models']['pooled'])


@pytest.mark.parametrize('categorical', [False, True])
@pytest.mark.parametrize('sampled', [False, True])
def test_independent_arithmetic_score(categorical, sampled):
    a = data(3)
    nr = 'group' if categorical else 'w'
    out = call(a, sampled=sampled, nonreg_predictors=[nr], do_round=False, do_pos=False,
               res_clip_range=[-np.inf,np.inf])
    m = out.uns['sct_nb_theta_given'];d = m['diagnostics']['pooled']
    pars = m['models']['pooled'];names = m['coefficient_names']
    depth = np.log10(np.asarray(a.X.sum(1)).ravel()); b = a.obs.batch
    # Reconstruct columns without either private model-matrix or derive helper.
    x = np.column_stack([(b==v).astype(float) for v in b.cat.categories] +
        [depth*(b==v) for v in b.cat.categories] + [a.obs.z*(b==v) for v in b.cat.categories])
    nv = (a.obs.group=='X').astype(float) if categorical else a.obs.w.to_numpy()
    nd = np.column_stack([(b==v).astype(float) for v in b.cat.categories] + [nv*(b==v) for v in b.cat.categories])
    beta = d['nonreg_coefficients'];mu = np.exp(x@pars[:,1:-2].T + nd@beta.T)
    y = a.X.toarray();theta = pars[:,0];var = mu+mu**2/theta
    floor = (np.median(y[y>0])/5)**2
    r = (y-mu)/np.sqrt(np.maximum(var,floor))
    score = nd.T@((y-mu)/(1+mu/theta))
    assert np.max(abs(score)) < 2e-4
    target = x.copy();k=len(b.cat.categories)
    for j,v in enumerate(b.cat.categories):
        target[:,k+j]=np.median(depth)*(b==v)
        target[:,2*k+j]=np.median(a.obs.z)*(b==v)
    mu0=np.exp(target@pars[:,1:-2].T)
    np.testing.assert_allclose(out.layers['sct_corrected'].toarray(),mu0+r*np.sqrt(mu0+mu0**2/theta),rtol=1e-12,atol=1e-10)
    np.testing.assert_allclose(out.layers['sct_residuals'],r-r.mean(0),rtol=1e-12,atol=1e-10)


@pytest.mark.parametrize('bad', ['missing','unused','rank','regex','notcategorical','sampled_missing'])
def test_all_libraries_preflight(bad, monkeypatch):
    from sctidy._kernels import sct_glmgampoi_pipeline as pipe
    a=data();a.obs['lib']=np.repeat(['ok','bad'],24)
    if bad=='missing': a.obs.loc[a.obs_names[-1],'batch']=np.nan
    if bad=='unused': a.obs['batch']=a.obs.batch.cat.add_categories(['C'])
    if bad=='rank': a.obs.loc[a.obs_names[24:],'z']=1.
    if bad=='regex': a.obs['batch']=a.obs.batch.cat.rename_categories(['B.','A'])
    if bad=='notcategorical': a.obs['batch']=a.obs.batch.astype(str)
    def forbidden(*args,**kwargs): pytest.fail('fit before all-library preflight')
    monkeypatch.setattr(pipe,'_fit_batch_raw',forbidden)
    with pytest.raises(ValueError):
        call(a,library_column='lib',n_cells=3 if bad=='sampled_missing' else None)


def test_rng_and_library_isolation():
    a=data();np.random.seed(731);state=np.random.get_state()
    x=call(a,sampled=True);y=call(a,sampled=True);z=call(a,sampled=True,random_seed=20)
    np.testing.assert_array_equal(state[1],np.random.get_state()[1])
    np.testing.assert_array_equal(x.layers['sct_corrected'].toarray(),y.layers['sct_corrected'].toarray())
    dx=x.uns['sct_nb_theta_given']['diagnostics']['pooled']['sampling']
    dz=z.uns['sct_nb_theta_given']['diagnostics']['pooled']['sampling']
    assert not np.array_equal(dx['selected_cell_ids'],dz['selected_cell_ids'])
    from anndata import concat
    b=a.copy();a.obs['lib']='L';b.obs['lib']='M';b.obs_names=['other_'+s for s in b.obs_names]
    joined=concat([a,b]);joint=call(joined,library_column='lib',sampled=True)
    solo=call(a,library_column='lib',sampled=True)
    np.testing.assert_array_equal(joint.layers['sct_corrected'][:48].toarray(),solo.layers['sct_corrected'].toarray())


@pytest.mark.parametrize('source', ['X','raw','layer:counts'])
def test_source_eligibility_unregularized(source):
    a=data();a.raw=a.copy();a.X=sparse.csr_matrix(np.ones(a.shape)*99)
    if source=='X':a.X=a.layers['counts'].copy()
    out=call(a,source=source,do_regularize=False,n_cells=36,n_genes=5,nonreg_predictors=['group'])
    d=out.uns['sct_nb_theta_given']['diagnostics']['pooled']
    assert 'regularization' not in d
    assert d['sampling']['actual_genes']==72
    assert (out.X!=a.X).nnz==0
    assert out.raw is not None and (out.raw.X!=a.raw.X).nnz==0


@pytest.mark.parametrize('as_is,correction', [(True,True),(False,False)])
def test_categorical_regularized(as_is,correction):
    a=data(3)
    out=call(a,predictors=['group'],nonreg_predictors=['w'],as_is=as_is,
             return_corrected_umi=correction)
    assert np.isfinite(out.layers['sct_residuals']).all()
    assert ('sct_corrected' in out.layers)==correction


def test_ineligible_gene_and_original_depth():
    a=data();a.layers['counts'][:,0]=0
    out=call(a,nonreg_predictors=['w'])
    assert np.isnan(out.layers['sct_residuals'][:,0]).all()
    assert (out.layers['sct_corrected'][:,0].toarray()==0).all()
    d=out.uns['sct_nb_theta_given']['diagnostics']['pooled']
    assert a.var_names[0] not in d['modeled_gene_ids']
    # An excluded low-detection gene still contributes to original source depth.
    a.layers['counts'][0,0]=1000
    out=call(a,min_cells=2,nonreg_predictors=['w'])
    assert np.isnan(out.layers['sct_residuals'][:,0]).all()
    m=out.uns['sct_nb_theta_given'];pars=m['models']['pooled'][1:,:-2]
    y=a.layers['counts'].toarray()[:,1:];depth=np.log10(np.asarray(a.layers['counts'].sum(1)).ravel())
    b=a.obs.batch;k=len(b.cat.categories)
    x=np.column_stack([(b==v).astype(float) for v in b.cat.categories]+[depth*(b==v) for v in b.cat.categories]+[a.obs.z*(b==v) for v in b.cat.categories])
    nd=np.column_stack([(b==v).astype(float) for v in b.cat.categories]+[a.obs.w*(b==v) for v in b.cat.categories])
    mu=np.exp(x@pars[:,1:].T+nd@m['diagnostics']['pooled']['nonreg_coefficients'].T)
    score=nd.T@((y-mu)/(1+mu/pars[:,0]))
    assert np.max(abs(score))<2e-4


def test_nonfinite_smooth_rejected(monkeypatch):
    from sctidy._kernels import sct_glmgampoi_pipeline as p
    old=p._regularize_batch
    def invalid(*args,**kw):
        ans=old(*args,**kw);ans['parameters'][0,1]=np.nan;return ans
    monkeypatch.setattr(p,'_regularize_batch',invalid)
    with pytest.raises(ValueError,match='nonfinite smooth'):call(data(),residual_type='none',return_corrected_umi=False)


@pytest.mark.parametrize('method', ['nb','nb_offset'])
def test_unsupported_public_method(method):
    with pytest.raises(TypeError,match='batch_column'):
        getattr(sct,'sctransform_'+method)(data(),source='X',library_column=None,covariates=[],random_seed=1,batch_column='batch')


@pytest.mark.parametrize('kw', [dict(fix_intercept=True),dict(fix_slope=True),dict(predictors=['group']),dict(predictors=['batch'])])
def test_source_illegal(kw):
    with pytest.raises(ValueError):call(data(),**kw)


@pytest.mark.parametrize('method,sampled', [('glmgampoi',False),('glmgampoi_offset',True),('v2',True),('nb_theta_given',True)])
def test_fresh_source_end_to_end(method, sampled, tmp_path):
    a=data();out=call(a,method,sampled,nonreg_predictors=['w'],do_round=False,do_pos=False,
                       min_variance=-np.inf,res_clip_range=[-np.inf,np.inf])
    m=out.uns['sct_'+method];d=m['diagnostics']['pooled'];sel=d['sampling']
    pd.DataFrame(a.X.toarray().T,index=a.var_names,columns=a.obs_names).to_csv(tmp_path/'counts.csv')
    attrs=a.obs.copy();attrs['log_umi']=np.log10(np.asarray(a.X.sum(1)).ravel());attrs.to_csv(tmp_path/'obs.csv')
    pd.Series(sel['selected_cell_ids']).to_csv(tmp_path/'cells.csv',index=False,header=False)
    pd.Series(sel['selected_gene_ids']).to_csv(tmp_path/'genes.csv',index=False,header=False)
    script=tmp_path/'source.R'
    script.write_text(r'''
    library(sctransform);library(glmGamPoi);library(Matrix)
    stopifnot(packageVersion('sctransform')=='0.4.3',packageVersion('glmGamPoi')=='1.26.0')
    a<-commandArgs(TRUE);p<-a[1];method<-a[2];lv<-strsplit(a[3],',')[[1]];ex<-as.logical(a[4]);floor<-as.numeric(a[5])
    ns<-asNamespace('sctransform')
    y<-as.matrix(read.csv(file.path(p,'counts.csv'),row.names=1,check.names=FALSE))
    d<-read.csv(file.path(p,'obs.csv'),row.names=1,check.names=FALSE);d$batch<-factor(d$batch,levels=c('B','A'))
    cs<-scan(file.path(p,'cells.csv'),what='',quiet=TRUE);gs<-scan(file.path(p,'genes.csv'),what='',quiet=TRUE)
    form<-paste0('y ~ (',paste(lv,collapse=' + '),') : batch + batch + 0');X<-model.matrix(as.formula(sub('y','',form)),d)
    gm<-log10(get('row_gmean',ns)(y));th<-setNames(seq(2,8,length.out=nrow(y)),rownames(y))
    run<-function(label,orth=FALSE){
      if(orth){
        qrX<-qr(X[cs,,drop=FALSE]);Q<-qr.Q(qrX);R<-qr.R(qrX)
        f<-glm_gp(y[gs,cs],design=Q,size_factors=FALSE)
        be<-t(solve(R,t(f$Beta)));colnames(be)<-colnames(X)
        theta<-1/f$overdispersions;if(!ex)theta<-pmin(theta,rowMeans(f$Mu)/1e-4)
        raw<-cbind(theta=theta,be);rownames(raw)<-gs
        if(ex){mn<-rowMeans(y)[gs];va<-apply(y,1,var)[gs];raw[mn^2/(va-mn)/raw[,1]<.001,1]<-Inf}
      }else raw<-get('get_model_pars',ns)(gs,500,y,form,cs,method,d[cs,,drop=FALSE],th,'theta.ml',ex,FALSE,FALSE,TRUE,FALSE,0)
      raw[,1]<-pmax(raw[,1],1e-7);write.csv(raw,file.path(p,paste0(label,'raw.csv')))
      pars<-get('reg_model_pars',ns)(raw,gm[gs],gm,d,'batch',cs,gs,y,3,1,'od_factor',rowMeans(y),apply(y,1,var),ex,FALSE,FALSE,TRUE,FALSE,0)
      nb<-get('get_model_pars_nonreg',ns)(rownames(y),500,pars,X,y,'y ~ (w) : batch + batch + 0',d,0)
      N<-model.matrix(~(w):batch+batch+0,d);mu<-exp(pars[,-1,drop=FALSE]%*%t(X)+nb%*%t(N))
      r<-get('pearson_residual',ns)(y,mu,pars[,1],min_var=floor)
      xx<-list(y=r,cell_attr=d,model_str=form,model_pars_fit=pars,arguments=list(latent_var=lv,bin_size=500))
      co<-sctransform::correct(xx,do_round=FALSE,do_pos=FALSE,verbosity=0)
      write.csv(pars,file.path(p,paste0(label,'regularized.csv')));write.csv(r,file.path(p,paste0(label,'residual.csv')));write.csv(co,file.path(p,paste0(label,'corrected.csv')))
    }
    run('default-')
    nf<-get('get_model_pars_nonreg',ns);ne<-new.env(parent=environment(nf));ne$glm<-function(...)do.call(stats::glm,c(list(...),list(control=glm.control(epsilon=1e-12,maxit=200))))
    environment(nf)<-ne;unlockBinding('get_model_pars_nonreg',ns);assign('get_model_pars_nonreg',nf,ns);lockBinding('get_model_pars_nonreg',ns)
    if(method=='nb_theta_given'){
      for(name in c('fit_nb_theta_given','get_model_pars_nonreg')){
        f<-get(name,ns);e<-new.env(parent=environment(f));e$glm<-function(...)do.call(stats::glm,c(list(...),list(control=glm.control(epsilon=1e-12,maxit=200))))
        environment(f)<-e;unlockBinding(name,ns);assign(name,f,ns);lockBinding(name,ns)
      }
    }else{
      gn<-asNamespace('glmGamPoi');f<-get('fitBeta_fisher_scoring',gn);unlockBinding('fitBeta_fisher_scoring',gn)
      assign('fitBeta_fisher_scoring',function(Y,model_matrix,exp_offset_matrix,thetas,beta_matSEXP,ridge_penalty_nl,tolerance,max_rel_mu_change,max_iter,...)f(Y,model_matrix,exp_offset_matrix,thetas,beta_matSEXP,ridge_penalty_nl,1e-14,max_rel_mu_change,max_iter,...),gn);lockBinding('fitBeta_fisher_scoring',gn)
    }
    run('tight-');if(method!='nb_theta_given')run('orthogonal-tight-',TRUE)
    ''')
    floor=(np.median(a.X.data)/5)**2 if method=='v2' else -np.inf
    cmd=[_paths.RSCRIPT,'--vanilla',str(script),str(tmp_path),m['method'],
         ','.join(['log_umi']+(['z'] if method in ('glmgampoi','nb_theta_given') else [])),
         str(m['effective_controls']['raw_exclude_poisson']).upper(),str(floor)]
    proc=subprocess.run(cmd,capture_output=True,text=True,timeout=100)
    (tmp_path/'R.log').write_text(proc.stdout+proc.stderr)
    assert proc.returncode==0,proc.stderr
    evidence={}
    for label in ['default-','tight-']+([] if method=='nb_theta_given' else ['orthogonal-tight-']):
        diffs={}
        for stage,actual in [('raw',d['raw_parameters']),('regularized',m['models']['pooled'][:,:-2]),
                              ('residual',out.layers['sct_residuals']),('corrected',out.layers['sct_corrected'].toarray())]:
            ref=pd.read_csv(tmp_path/(label+stage+'.csv'),index_col=0)
            if stage=='raw':ref=ref.loc[d['raw_gene_ids']]
            if stage in ('residual','corrected'):
                ref=ref.to_numpy().T
                if stage=='residual':ref=ref-ref.mean(0)
            else:ref=ref.to_numpy()
            with np.errstate(invalid='ignore'):
                delta=abs(actual-ref)
            delta[np.isinf(actual) & (actual == ref)] = 0
            diffs[stage]=dict(max_abs=float(delta.max()),rms=float(np.sqrt(np.mean(delta**2))),
                              passed=bool(np.allclose(actual,ref,rtol=5e-4,atol=2e-5)))
        evidence[label]=diffs
    (tmp_path/'comparison.json').write_text(json.dumps(evidence,indent=2))
    target='tight-' if method=='nb_theta_given' else 'orthogonal-tight-'
    assert all(v['passed'] for v in evidence[target].values()),evidence
