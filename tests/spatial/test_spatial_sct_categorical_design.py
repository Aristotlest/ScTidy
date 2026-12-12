"""Explicit treatment design, native fitting and actual pinned R evidence."""
from tests import _paths
import json
import subprocess
from unittest.mock import patch

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from sctidy._kernels.sct_glmgampoi_design import _predictor_matrix
from tests.spatial.test_spatial_sct_fixed_controls import fixture, call, meta


def data(n=24, p=8):
    a = fixture(n=n, p=p)
    a.obs['group'] = pd.Categorical(np.resize(['B', 'A', 'C'], n), categories=['B', 'A', 'C'])
    a.obs['z'] = np.sin(np.arange(a.n_obs)*1.7)
    a.layers['counts'] = a.X.copy()
    a.obsm['spatial'] = np.arange(a.n_obs*2).reshape(-1, 2)
    return a


def test_actual_r_model_matrix(tmp_path):
    a = data()
    a.obs['group'] = a.obs['group'].cat.as_ordered()
    x, cols, factors = _predictor_matrix(a.obs, ['z', 'group'])
    a.obs[['z', 'group']].to_csv(tmp_path/'obs.csv', index=False)
    script = tmp_path/'design.R'
    script.write_text('''library(sctransform)
stopifnot(packageVersion('sctransform')=='0.4.3')
p<-commandArgs(TRUE)[1]; a<-read.csv(file.path(p,'obs.csv'))
a$group<-ordered(a$group,levels=c('B','A','C'))
x<-model.matrix(~ z + group,a,contrasts.arg=list(group=contr.treatment(c('B','A','C'))))
write.csv(x,file.path(p,'design.csv'),row.names=FALSE)
''')
    subprocess.run([_paths.RSCRIPT, '--vanilla', str(script), str(tmp_path)], check=True)
    r = pd.read_csv(tmp_path/'design.csv')
    assert r.columns.tolist() == ['(Intercept)']+cols
    np.testing.assert_allclose(r.to_numpy(), np.column_stack([np.ones(a.n_obs), x]), atol=1e-14)
    assert factors['group']['reference'] == 'B'


@pytest.mark.parametrize('kind', ['given', 'design', 'offset', 'v2'])
@pytest.mark.parametrize('sampled', [False, True])
def test_public_dummy_equivalence(kind, sampled, tmp_path):
    a = data(n=15, p=3); original = a.copy()
    # Offset methods accept categories only in the separate nonregularized stage.
    regular = kind in ('given', 'design')
    options = dict(n_cells=12 if sampled else None, do_regularize=False,
                   exclude_poisson=False, nonreg_predictors=['group'] if not regular else [],
                   do_round=False, do_pos=False)
    if regular:
        options.update(predictors=['z', 'group'], as_is=True)
    out = call(a, kind, source='layer:counts', **options)
    numeric = a.copy()
    numeric.obs['groupA'] = (numeric.obs['group'] == 'A').astype(float)
    numeric.obs['groupC'] = (numeric.obs['group'] == 'C').astype(float)
    if regular: options['predictors'] = ['z', 'groupA', 'groupC']
    else: options['nonreg_predictors'] = ['groupA', 'groupC']
    expected = call(numeric, kind, source='layer:counts', **options)
    m = meta(out, kind); e = meta(expected, kind)
    np.testing.assert_array_equal(m['models']['pooled'], e['models']['pooled'])
    np.testing.assert_array_equal(out.layers['sct_residuals'], expected.layers['sct_residuals'])
    np.testing.assert_array_equal(out.layers['sct_corrected'].toarray(), expected.layers['sct_corrected'].toarray())
    np.testing.assert_array_equal(a.X.toarray(), original.X.toarray())
    pd.testing.assert_frame_equal(a.obs, original.obs)
    assert out.obs_names.equals(a.obs_names) and out.var_names.equals(a.var_names)
    np.testing.assert_array_equal(out.obsm['spatial'], a.obsm['spatial'])
    assert 'categorical_design' not in e
    out.write_h5ad(tmp_path/'factor.h5ad')
    restored = ad.read_h5ad(tmp_path/'factor.h5ad')
    schema = meta(restored, kind)['categorical_design']
    factor = schema['regularized' if regular else 'nonregularized']['group']
    assert list(factor['levels']) == ['B', 'A', 'C'] and factor['reference'] == 'B'


@pytest.mark.parametrize('bad', ['missing', 'one', 'unused', 'object', 'local', 'rank', 'collision', 'correction'])
@pytest.mark.parametrize('stage', ['regular', 'nonreg'])
def test_invalid_before_fit(bad, stage):
    a = data(); opts = dict(do_regularize=False, exclude_poisson=False)
    names = ['group']
    if bad == 'missing': a.obs.loc[a.obs_names[0], 'group'] = np.nan
    if bad == 'one': a.obs['group'] = pd.Categorical(['B']*a.n_obs)
    if bad == 'unused': a.obs['group'] = a.obs['group'].cat.add_categories(['D'])
    if bad == 'object': a.obs['group'] = a.obs['group'].astype(str)
    if bad == 'local':
        a.obs['library'] = np.where(a.obs['group'] == 'B', 'one', 'two'); opts['library_column'] = 'library'
    if bad == 'rank': a.obs['same'] = a.obs['group']; names += ['same']
    if bad == 'collision': a.obs['groupA'] = np.arange(a.n_obs); names += ['groupA']
    if stage == 'regular': opts.update(predictors=names, as_is=bad != 'correction')
    else:
        opts.update(nonreg_predictors=names)
        if bad == 'correction': pytest.skip('nonreg categories have a numeric regularized target; no invalid case')
    with patch('sctidy._kernels.sct_glmgampoi_pipeline._fit_library_design', side_effect=AssertionError('fit started')):
        with pytest.raises(ValueError): call(a, 'given', **opts)


def test_fixed_theta_independent_score_and_pearson():
    a = data()
    out = call(a, 'given', predictors=['z', 'group'], as_is=True,
               do_regularize=False, exclude_poisson=False, do_round=False, do_pos=False)
    m = meta(out, 'given'); p = m['models']['pooled']
    y = a.X.toarray()
    # Independent construction: do not reuse the production design helper.
    x = np.column_stack([np.ones(a.n_obs), np.log10(y.sum(1)), a.obs.z,
                         a.obs.group == 'A', a.obs.group == 'C']).astype(float)
    mu = np.exp(x@p[:, 1:-2].T); theta = p[:, 0]
    score = x.T@((y-mu)/(1+mu/theta))
    np.testing.assert_allclose(score, 0, atol=1e-6)
    def objective(beta, j):
        eta = x@beta; t = theta[j]
        return (y[:, j]*eta-(y[:, j]+t)*np.logaddexp(np.log(t), eta)).sum()
    for j in range(a.n_vars):
        beta = p[j, 1:-2]
        for v in np.eye(x.shape[1])*.001:
            assert objective(beta, j) >= objective(beta+v, j)-1e-9
            assert objective(beta, j) >= objective(beta-v, j)-1e-9
    floor = (np.median(y[y>0])/5)**2
    r = (y-mu)/np.sqrt(np.maximum(mu+mu**2/theta, floor))
    np.testing.assert_allclose(out.layers['sct_residuals'], r-r.mean(0), atol=1e-9)
    np.testing.assert_allclose(out.layers['sct_corrected'].toarray(), mu+r*np.sqrt(mu+mu**2/theta), atol=1e-9)


@pytest.mark.parametrize('kind,regularize,sampled', [('given', False, False), ('given', True, True), ('design', False, True), ('design', True, False)])
def test_actual_pinned_fit(kind, regularize, sampled, tmp_path):
    a = data()
    out = call(a, kind, predictors=['z', 'group'], as_is=True,
               do_regularize=regularize, exclude_poisson=False,
               n_cells=18 if sampled else None, n_genes=None)
    m = meta(out, kind); sel = m['diagnostics']['pooled']['sampling']
    np.savetxt(tmp_path/'counts.csv', a.X.toarray(), delimiter=',', fmt='%d')
    a.obs[['z', 'group']].to_csv(tmp_path/'obs.csv', index=False)
    np.savetxt(tmp_path/'cells.txt', sel['selected_cell_ids'], fmt='%s')
    np.savetxt(tmp_path/'genes.txt', sel['selected_gene_ids'], fmt='%s')
    script = tmp_path/'oracle.R'
    script.write_text(r'''
library(sctransform);library(glmGamPoi);library(Matrix)
stopifnot(packageVersion('sctransform')=='0.4.3',packageVersion('glmGamPoi')=='1.26.0')
a<-commandArgs(TRUE);p<-a[1];method<-a[2];regularize<-a[3]=='True'
y<-t(as.matrix(read.csv(file.path(p,'counts.csv'),header=FALSE)))
rownames(y)<-paste0('g',0:(nrow(y)-1));colnames(y)<-paste0('c',0:(ncol(y)-1));y<-as(y,'dgCMatrix')
ca<-read.csv(file.path(p,'obs.csv'));ca$group<-factor(ca$group,levels=c('B','A','C'))
contrasts(ca$group)<-contr.treatment(c('B','A','C'))
ca$log_umi<-log10(colSums(y));rownames(ca)<-colnames(y)
cs<-readLines(file.path(p,'cells.txt'));gs<-readLines(file.path(p,'genes.txt'))
theta<-setNames(seq(2,8,length.out=nrow(y)),rownames(y))
run<-function(label){
 raw<-sctransform:::get_model_pars(gs,500,y,'y ~ log_umi + z + group',cs,method,ca[cs,,drop=FALSE],if(method=='nb_theta_given')theta else NULL,'theta.ml',FALSE,FALSE,FALSE,TRUE,FALSE,0)
 write.csv(raw,file.path(p,paste0(label,'raw.csv')))
 raw[,1]<-pmax(raw[,1],1e-7)
 if(regularize){lg<-log10(sctransform:::row_gmean(y));fit<-sctransform:::reg_model_pars(raw,lg[gs],lg,ca,NULL,cs,gs,y,3,1,'od_factor',rowMeans(y),sctransform:::row_var(y),FALSE,FALSE,FALSE,TRUE,FALSE,0)}else fit<-raw
 write.csv(fit,file.path(p,paste0(label,'fit.csv')))
 x<-model.matrix(~log_umi+z+group,ca);mu<-exp(tcrossprod(fit[,-1,drop=FALSE],x))
 r<-as.matrix(sctransform:::pearson_residual2(y[rownames(fit),,drop=FALSE],mu,fit[,1],min_vars=rep((median(y[y>0])/5)^2,nrow(fit))))
 dimnames(r)<-list(rownames(fit),colnames(y))
 v<-list(y=r,model_str='y ~ log_umi + z + group',model_pars_fit=fit,cell_attr=ca,arguments=list(latent_var=c('log_umi','z','group'),bin_size=500))
 write.csv(t(r),file.path(p,paste0(label,'residual.csv')))
 write.csv(t(as.matrix(sctransform::correct(v,as_is=TRUE,verbosity=0))),file.path(p,paste0(label,'corrected.csv')))
}
run('default-')
if(method=='nb_theta_given'){
 ns<-asNamespace('sctransform');unlockBinding('fit_nb_theta_given',ns)
 assign('fit_nb_theta_given',function(umi,model_str,data,theta_given){t(vapply(seq_len(nrow(umi)),function(j){y<-umi[j,];f<-glm(as.formula(model_str),data=data,family=MASS::negative.binomial(theta_given[j]),control=glm.control(epsilon=1e-12,maxit=200));c(theta_given[j],coef(f))},numeric(6)))},ns);lockBinding('fit_nb_theta_given',ns)
}else{
 ns<-asNamespace('glmGamPoi');original<-get('fitBeta_fisher_scoring',ns);unlockBinding('fitBeta_fisher_scoring',ns)
 assign('fitBeta_fisher_scoring',function(Y,model_matrix,exp_offset_matrix,thetas,beta_matSEXP,ridge_penalty_nl,tolerance,max_rel_mu_change,max_iter,...)original(Y,model_matrix,exp_offset_matrix,thetas,beta_matSEXP,ridge_penalty_nl,1e-14,max_rel_mu_change,max_iter,...),ns);lockBinding('fitBeta_fisher_scoring',ns)
}
run('tight-')
if(method=='glmGamPoi'){
 ns<-asNamespace('sctransform');unlockBinding('fit_glmGamPoi',ns)
 assign('fit_glmGamPoi',function(umi,model_str,data,allow_inf_theta=FALSE){
 X<-model.matrix(as.formula(sub('^y','',model_str)),data);q<-qr(X);Q<-qr.Q(q);R<-qr.R(q)
 f<-glmGamPoi::glm_gp(umi,design=Q,size_factors=FALSE)
 B<-t(solve(R,t(f$Beta)));colnames(B)<-colnames(X);theta<-1/f$overdispersions
 if(!allow_inf_theta)theta<-pmin(theta,rowMeans(f$Mu)/1e-4)
 cbind(theta,B)},ns);lockBinding('fit_glmGamPoi',ns)
 run('orthogonal-tight-')
}
''')
    cmd = [_paths.RSCRIPT, '--vanilla', str(script), str(tmp_path),
           'nb_theta_given' if kind == 'given' else 'glmGamPoi', str(regularize)]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=80)
    (tmp_path/'R.log').write_text(proc.stdout+proc.stderr)
    assert proc.returncode == 0, proc.stderr
    evidence = {}
    reference_label = 'orthogonal-tight-' if kind == 'design' else 'tight-'
    for label in ['default-', 'tight-'] + (['orthogonal-tight-'] if kind == 'design' else []):
        ref = pd.read_csv(tmp_path/(label+'fit.csv'), index_col=0)
        ids = a.var_names.get_indexer(ref.index); actual = m['models']['pooled'][ids, :-2]
        r = pd.read_csv(tmp_path/(label+'residual.csv'), index_col=0).to_numpy(); r -= r.mean(0)
        c = pd.read_csv(tmp_path/(label+'corrected.csv'), index_col=0).to_numpy()
        evidence[label] = dict(coefficient_max=float(abs(actual-ref.to_numpy()).max()),
            coefficient_pass=bool(np.allclose(actual, ref, rtol=5e-4, atol=2e-5)),
            residual_pass=bool(np.allclose(out.layers['sct_residuals'][:, ids], r, rtol=5e-4, atol=2e-5)),
            corrected_pass=bool(np.allclose(out.layers['sct_corrected'].toarray()[:, ids], c, rtol=0, atol=1)))
        (tmp_path/'comparison.json').write_text(json.dumps(evidence, indent=2))
        if label == reference_label:
            np.testing.assert_allclose(actual, ref, rtol=5e-4, atol=2e-5)
            np.testing.assert_allclose(out.layers['sct_residuals'][:, ids], r, rtol=5e-4, atol=2e-5)
            np.testing.assert_allclose(out.layers['sct_corrected'].toarray()[:, ids], c, rtol=0, atol=1)


def test_reordering_and_reference():
    a = data(); x, names, f = _predictor_matrix(a.obs, ['group'])
    assert names == ['groupA', 'groupC']
    reordered = a.obs.iloc[::-1]
    np.testing.assert_array_equal(_predictor_matrix(reordered, ['group'])[0], x[::-1])
    a.obs['group'] = a.obs.group.cat.reorder_categories(['C', 'B', 'A'])
    xx, names, f = _predictor_matrix(a.obs, ['group'])
    assert names == ['groupB', 'groupA'] and f['group']['reference'] == 'C'
    np.testing.assert_array_equal(xx[:, 0], (a.obs.group == 'B').astype(float))


@pytest.mark.parametrize('sampled', [False, True])
def test_actual_pinned_nonreg(sampled, tmp_path):
    a = data(n=15, p=3)
    out = call(a, 'given', nonreg_predictors=['group'], do_regularize=False,
               exclude_poisson=False, n_cells=12 if sampled else None,
               do_round=False, do_pos=False)
    m = meta(out, 'given'); d = m['diagnostics']['pooled']
    np.savetxt(tmp_path/'counts.csv', a.X.toarray(), delimiter=',', fmt='%d')
    a.obs[['group']].to_csv(tmp_path/'obs.csv', index=False)
    np.savetxt(tmp_path/'cells.txt', d['sampling']['selected_cell_ids'], fmt='%s')
    np.savetxt(tmp_path/'genes.txt', d['sampling']['selected_gene_ids'], fmt='%s')
    script = tmp_path/'nonreg.R'
    script.write_text(r'''
library(sctransform);library(Matrix)
stopifnot(packageVersion('sctransform')=='0.4.3')
p<-commandArgs(TRUE)[1]
y<-t(as.matrix(read.csv(file.path(p,'counts.csv'),header=FALSE)))
rownames(y)<-paste0('g',0:(nrow(y)-1));colnames(y)<-paste0('c',0:(ncol(y)-1));y<-as(y,'dgCMatrix')
ca<-read.csv(file.path(p,'obs.csv'));ca$group<-factor(ca$group,levels=c('B','A','C'))
contrasts(ca$group)<-contr.treatment(c('B','A','C'))
ca$log_umi<-log10(colSums(y));rownames(ca)<-colnames(y)
cs<-readLines(file.path(p,'cells.txt'));gs<-readLines(file.path(p,'genes.txt'))
theta<-setNames(seq(2,8,length.out=nrow(y)),rownames(y));x<-model.matrix(~log_umi,ca)
run<-function(label){
 fit<-sctransform:::get_model_pars(gs,500,y,'y ~ log_umi',cs,'nb_theta_given',ca[cs,,drop=FALSE],theta,'theta.ml',FALSE,FALSE,FALSE,TRUE,FALSE,0)
 fit[,1]<-pmax(fit[,1],1e-7)
 nr<-sctransform:::get_model_pars_nonreg(gs,500,fit,x,y,'y ~ group',ca,0)
 stopifnot(identical(rownames(nr),gs),identical(colnames(nr),c('(Intercept)','groupA','groupC')))
 # Fixed-theta nonreg uses LINEAR regularized predictor as offset, not exp(offset).
 offs<-tcrossprod(fit[,-1,drop=FALSE],x)
 mu<-exp(offs+tcrossprod(nr,model.matrix(~group,ca)))
 r<-as.matrix(sctransform:::pearson_residual2(y[gs,,drop=FALSE],mu,fit[,1],min_vars=rep((median(y[y>0])/5)^2,length(gs))))
 dimnames(r)<-list(gs,colnames(y))
 v<-list(y=r,model_str='y ~ log_umi',model_pars_fit=fit,cell_attr=ca,arguments=list(latent_var='log_umi',bin_size=500))
 write.csv(fit,file.path(p,paste0(label,'fit.csv')))
 write.csv(nr,file.path(p,paste0(label,'nonreg.csv')))
 write.csv(t(offs),file.path(p,paste0(label,'offset.csv')))
 write.csv(t(r),file.path(p,paste0(label,'residual.csv')))
 write.csv(t(as.matrix(sctransform::correct(v,do_round=FALSE,do_pos=FALSE,verbosity=0))),file.path(p,paste0(label,'corrected.csv')))
}
run('default-')
# Only tighten glm convergence; retain actual pinned get_model_pars_nonreg body.
ns<-asNamespace('sctransform');unlockBinding('get_model_pars_nonreg',ns)
f<-get('get_model_pars_nonreg',ns);e<-new.env(parent=environment(f))
e$glm<-function(...)do.call(stats::glm,c(list(...),list(control=stats::glm.control(epsilon=1e-12,maxit=200))))
environment(f)<-e;assign('get_model_pars_nonreg',f,ns);lockBinding('get_model_pars_nonreg',ns)
unlockBinding('fit_nb_theta_given',ns)
assign('fit_nb_theta_given',function(umi,model_str,data,theta_given){t(vapply(seq_len(nrow(umi)),function(j){y<-umi[j,];f<-glm(as.formula(model_str),data=data,family=MASS::negative.binomial(theta_given[j]),control=glm.control(epsilon=1e-12,maxit=200));c(theta_given[j],coef(f))},numeric(3)))},ns)
lockBinding('fit_nb_theta_given',ns)
run('tight-')
''')
    cmd = [_paths.RSCRIPT, '--vanilla', str(script), str(tmp_path)]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=80)
    (tmp_path/'R.log').write_text(proc.stdout+proc.stderr)
    assert proc.returncode == 0, proc.stderr
    evidence = {}
    for label in ['default-', 'tight-']:
        fit = pd.read_csv(tmp_path/(label+'fit.csv'), index_col=0)
        nr = pd.read_csv(tmp_path/(label+'nonreg.csv'), index_col=0)
        ids = a.var_names.get_indexer(fit.index)
        assert fit.index.tolist() == d['sampling']['selected_gene_ids'].tolist()
        x = np.column_stack([np.ones(a.n_obs), np.log10(a.X.toarray().sum(1))])
        r = pd.read_csv(tmp_path/(label+'residual.csv'), index_col=0).to_numpy(); r -= r.mean(0)
        pairs = dict(fit=(m['models']['pooled'][ids, :3], fit.to_numpy()),
                     nonreg=(d['nonreg']['coefficients'][ids], nr.to_numpy()),
                     offset=(x@m['models']['pooled'][ids, 1:3].T,
                             pd.read_csv(tmp_path/(label+'offset.csv'), index_col=0).to_numpy()),
                     residual=(out.layers['sct_residuals'][:, ids], r),
                     corrected=(out.layers['sct_corrected'].toarray()[:, ids],
                                pd.read_csv(tmp_path/(label+'corrected.csv'), index_col=0).to_numpy()))
        evidence[label] = {key: dict(max_abs=float(np.max(abs(v-w))),
            passed=bool(np.allclose(v, w, rtol=0 if key == 'corrected' else 5e-4,
                                  atol=1 if key == 'corrected' else 2e-5)))
                           for key, (v, w) in pairs.items()}
        (tmp_path/'comparison.json').write_text(json.dumps(evidence, indent=2))
        if label == 'tight-':
            for key, (v, w) in pairs.items():
                np.testing.assert_allclose(v, w, rtol=0 if key == 'corrected' else 5e-4,
                                           atol=1 if key == 'corrected' else 2e-5)


@pytest.mark.parametrize('stage', ['regular', 'nonreg'])
def test_two_library_isolation(stage):
    a = data(n=30, p=3)
    a.obs['library'] = ['one']*15+['two']*15
    opts = dict(do_regularize=False, exclude_poisson=False, do_round=False, do_pos=False)
    opts.update(dict(predictors=['z', 'group'], as_is=True) if stage == 'regular'
                else dict(nonreg_predictors=['group']))
    out = call(a, 'given', library_column='library', **opts)
    # Perturb only the second library: the first library must be identical.
    changed = a.copy(); changed.X[15:] = changed.X[15:]*2
    other = call(changed, 'given', library_column='library', **opts)
    for label in ['one', 'two']:
        rows = np.flatnonzero(a.obs.library == label)
        solo = call(a[rows].copy(), 'given', **opts)
        np.testing.assert_array_equal(meta(out, 'given')['models'][label], meta(solo, 'given')['models']['pooled'])
        for layer in ['sct_residuals', 'sct_corrected']:
            v = out.layers[layer][rows]; w = solo.layers[layer]
            np.testing.assert_array_equal(v.toarray() if sparse.issparse(v) else v,
                                          w.toarray() if sparse.issparse(w) else w)
    np.testing.assert_array_equal(out.layers['sct_residuals'][:15], other.layers['sct_residuals'][:15])
    schema = meta(out, 'given')['categorical_design']
    assert schema['regularized' if stage == 'regular' else 'nonregularized']['group']['levels'] == ['B', 'A', 'C']


def test_sampled_missing_level_before_any_model():
    a = data(n=15, p=3)
    a.obs['group'] = pd.Categorical(['B', 'A', 'C']+['B', 'A']*6,
                                     categories=['B', 'A', 'C'])
    from sctidy._kernels.sct_sampling import _select, _library_rng
    sel = _select(a.X, 5, 10, None, _library_rng(3, 'pooled'),
                  do_regularize=False, exclude_poisson=False,
                  gmean_eps=1, use_geometric_mean=True)
    assert 'C' not in a.obs.group.iloc[sel['cells']].tolist()
    # Actual fixed-seed sampling loses C; the valid global schema is retained.
    with patch('sctidy._kernels.sct_glmgampoi_pipeline._fit_library_design',
               side_effect=AssertionError('model started')) as fit:
        with pytest.raises(ValueError, match='sampled design'):
            call(a, 'given', predictors=['group'], as_is=True, do_regularize=False,
                 exclude_poisson=False, n_cells=10)
        fit.assert_not_called()

