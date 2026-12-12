"""Full-library abundance arithmetic and actual pinned synthetic R oracles."""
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
from sctidy._kernels.sct_sampling import _gene_abundance, _select, _density_probabilities
from tests.spatial.test_spatial_sct_fit_options import call, meta
from tests.spatial.test_spatial_sct_v2 import fixture


@pytest.mark.parametrize('eps', [1., .01, 3., 1e-100, 1e100])
def test_independent_arithmetic(eps):
    y = np.array([[0., 0., 2., 7.], [0., 3., 2., 0.], [0., 0., 2., 1.]])
    # Long double oracle includes implicit zeros and avoids cancellation.
    z = y.astype(np.longdouble)
    expected = eps*np.expm1(np.log1p(z/eps).mean(0))
    actual = _gene_abundance(sparse.csr_matrix(y), eps)
    np.testing.assert_allclose(actual, expected.astype(float), rtol=3e-13, atol=0)
    np.testing.assert_array_equal(_gene_abundance(sparse.csr_matrix(y), eps, False), y.mean(0))
    if eps == 1:
        legacy = sparse.csr_matrix(y); legacy.data = np.log1p(legacy.data)
        np.testing.assert_array_equal(actual, np.expm1(np.asarray(legacy.mean(0)).ravel()))


@pytest.mark.parametrize('options', [dict(gmean_eps=v) for v in [True, 0, -1, np.nan, np.inf, -np.inf, '1', 1j, 10**400]] +
                         [dict(use_geometric_mean=v) for v in [0, None, 'false', np.nan]] +
                         [dict(use_geometric_mean_offset=v) for v in [True, 1, None]])
def test_preflight(options):
    with patch('sctidy._kernels.sct_glmgampoi_pipeline._fit_library', side_effect=AssertionError('fit')):
        with pytest.raises(ValueError, match='gmean_eps|geometric_mean'):
            call(fixture(), 'offset', **options)


def test_allzero_rare_poisson_and_sparse_nonmutation():
    y = sparse.csr_matrix(np.column_stack([np.zeros(12), np.full(12, 3),
        np.r_[1., np.zeros(11)], np.arange(12)**2]))
    before = y.copy()
    for geo in (True, False):
        s = _select(y, 5, None, None, np.random.default_rng(1), do_regularize=False,
                    gmean_eps=np.float64(.25), use_geometric_mean=np.bool_(geo))
        assert s['gene_abundance'][0] == 0
        assert s['genes'].tolist() == [1, 3]
        assert s['candidates'].tolist() == [1, 3]
    np.testing.assert_array_equal(y.data, before.data)
    np.testing.assert_array_equal(y.indices, before.indices)


def test_selection_full_source_and_ties():
    a = fixture(); y = a.X.toarray()
    for geo, eps in [(True, .2), (False, 4.)]:
        s = _select(a.X, 5, 14, 12, np.random.default_rng(42), gmean_eps=eps, use_geometric_mean=geo)
        expected = eps*np.expm1(np.log1p(y/eps).mean(0)) if geo else y.mean(0)
        np.testing.assert_allclose(s['gene_abundance'], expected, rtol=1e-13)
        np.testing.assert_allclose(s['candidate_probabilities'], _density_probabilities(np.log10(expected[s['candidates']])), rtol=1e-12)
        assert not np.allclose(expected, (eps*np.expm1(np.log1p(y[s['cells']]/eps).mean(0)) if geo else y[s['cells']].mean(0)))
    with pytest.raises(ValueError, match='tied'):
        _select(sparse.csr_matrix(np.tile([1, 9, 1, 9], (8, 1)).T), 1, None, 5, np.random.default_rng(1))


@pytest.mark.parametrize('kind', ['design', 'offset', 'v2'])
def test_nonreg_inactive_arithmetic_and_preservation(kind, tmp_path):
    rng = np.random.default_rng(24)
    a = ad.AnnData(sparse.csr_matrix(rng.negative_binomial(2, .25, (10, 3))+1))
    a.layers['counts'] = a.X.copy(); a.raw = a.copy()
    a.obsm['spatial'] = rng.normal(size=(10, 2)); a.obs['z'] = np.sin(np.arange(a.n_obs))
    y = a.X.toarray().copy()
    options = dict(do_regularize=False, exclude_poisson=False, use_geometric_mean=False,
                   nonreg_predictors=['z'], do_round=False, do_pos=False, source='layer:counts')
    one = call(a, kind, gmean_eps=.1, **options)
    two = call(a, kind, gmean_eps=10., **options)
    np.testing.assert_array_equal(one.layers['sct_residuals'], two.layers['sct_residuals'])
    np.testing.assert_array_equal(one.layers['sct_corrected'].toarray(), two.layers['sct_corrected'].toarray())
    m = meta(one, kind)
    assert not m['effective_controls']['gmean_eps_active']
    assert m['requested_controls']['exclude_poisson'] is False
    assert m['effective_controls']['exclude_poisson'] == (kind == 'v2')
    assert not m['diagnostics']['pooled']['gene']['regularization_support'].any()
    for matrix in (a.X, a.layers['counts'], a.raw.X, one.X):
        np.testing.assert_array_equal(matrix.toarray(), y)
    np.testing.assert_array_equal(one.obsm['spatial'], a.obsm['spatial'])
    one.write_h5ad(tmp_path/'abundance.h5ad')
    assert ad.read_h5ad(tmp_path/'abundance.h5ad').shape == a.shape


R_ORACLE = r'''
library(sctransform); library(glmGamPoi); library(Matrix)
stopifnot(packageVersion('sctransform')=='0.4.3',packageVersion('glmGamPoi')=='1.26.0')
a<-commandArgs(TRUE);p<-a[1];method<-a[2];eps<-as.numeric(a[3]);geo<-a[4]=='True';sampled<-a[5]=='True'
y<-t(as.matrix(read.csv(file.path(p,'counts.csv'),header=FALSE)))
rownames(y)<-paste0('g',0:(nrow(y)-1));colnames(y)<-paste0('c',0:(ncol(y)-1));y<-as(y,'dgCMatrix')
ca<-data.frame(log_umi=log10(colSums(y)),row.names=colnames(y))
cs<-readLines(file.path(p,'cells.txt'));gs<-readLines(file.path(p,'genes.txt'))
lg<-log10(if(geo)sctransform:::row_gmean(y,eps=eps) else rowMeans(y))
write.csv(10^lg,file.path(p,'abundance.csv'))
run<-function(label){
 if(!sampled){
  v<-vst(y,method=method,n_genes=NULL,n_cells=NULL,exclude_poisson=TRUE,gmean_eps=eps,use_geometric_mean=geo,
    min_variance='umi_median',res_clip_range=c(-Inf,Inf),return_corrected_umi=TRUE,verbosity=0)
  fit<-v$model_pars_fit;r<-v$y;c<-v$umi_corrected
 }else{
  raw<-sctransform:::get_model_pars(gs,500,y,'y ~ log_umi',cs,method,ca[cs,,drop=FALSE],NULL,'theta.ml',TRUE,FALSE,FALSE,geo,FALSE,0)
  raw[,1]<-pmax(raw[,1],1e-7)
  fit<-sctransform:::reg_model_pars(raw,lg[gs],lg,ca,NULL,cs,gs,y,3,eps,'od_factor',rowMeans(y),sctransform:::row_var(y),TRUE,FALSE,FALSE,geo,FALSE,0)
  x<-model.matrix(~log_umi,ca);mu<-exp(tcrossprod(fit[,-1,drop=FALSE],x))
  r<-sctransform:::pearson_residual2(y[rownames(fit),],mu,fit[,1],min_vars=rep((median(y[y>0])/5)^2,nrow(fit)))
  r<-as.matrix(r);dimnames(r)<-list(rownames(fit),colnames(y))
  v<-list(y=r,model_str='y ~ log_umi',model_pars_fit=fit,cell_attr=ca,arguments=list(latent_var='log_umi',bin_size=500))
  c<-sctransform::correct(v,verbosity=0)
 }
 write.csv(fit,file.path(p,paste0(label,'fit.csv')))
 outliers<-if(!sampled)v$model_pars_outliers else attr(fit,'outliers')
 write.csv(data.frame(gene=gs,outlier=outliers),file.path(p,paste0(label,'support.csv')),row.names=FALSE)
 write.csv(t(r),file.path(p,paste0(label,'residual.csv')))
 write.csv(t(as.matrix(c)),file.path(p,paste0(label,'corrected.csv')))
}
run('default-')
ns<-asNamespace('glmGamPoi');original<-get('fitBeta_fisher_scoring',ns)
unlockBinding('fitBeta_fisher_scoring',ns)
assign('fitBeta_fisher_scoring',function(Y,model_matrix,exp_offset_matrix,thetas,beta_matSEXP,ridge_penalty_nl,tolerance,max_rel_mu_change,max_iter,...) original(Y,model_matrix,exp_offset_matrix,thetas,beta_matSEXP,ridge_penalty_nl,1e-14,max_rel_mu_change,max_iter,...),ns)
lockBinding('fitBeta_fisher_scoring',ns)
if(method=='glmGamPoi'){
 sn<-asNamespace('sctransform');unlockBinding('fit_glmGamPoi',sn)
 assign('fit_glmGamPoi',function(umi,model_str,data,allow_inf_theta=FALSE){
  X<-model.matrix(as.formula(sub('^y','',model_str)),data);qrX<-qr(X);Q<-qr.Q(qrX);R<-qr.R(qrX)
  f<-glmGamPoi::glm_gp(umi,design=Q,size_factors=FALSE)
  B<-t(solve(R,t(f$Beta)));colnames(B)<-colnames(X)
  theta<-1/f$overdispersions;if(!allow_inf_theta)theta<-pmin(theta,rowMeans(f$Mu)/1e-4)
  cbind(theta,B)
 },sn);lockBinding('fit_glmGamPoi',sn)
}
run('reference-')
'''


@pytest.mark.parametrize('kind', ['design', 'offset', 'v2'])
@pytest.mark.parametrize('geo,eps', [(True, .2), (False, 3.)])
@pytest.mark.parametrize('sampled', [False, True])
def test_actual_r_abundance(kind, geo, eps, sampled, tmp_path):
    a = fixture(); a.obs_names = [f'c{i}' for i in range(a.n_obs)]; a.var_names = [f'g{i}' for i in range(a.n_vars)]
    out = call(a, kind, gmean_eps=eps, use_geometric_mean=geo,
               n_cells=14 if sampled else None, n_genes=15 if sampled else None)
    m = meta(out, kind); d = m['diagnostics']['pooled']; s = d['sampling']; actual = m['models']['pooled'][:, :3]
    root = Path(os.environ.get('SCT_ABUNDANCE_ORACLE_DIR', str(tmp_path)))/f'{kind}-{geo}-{sampled}'
    root.mkdir(parents=True, exist_ok=True)
    np.savetxt(root/'counts.csv', a.X.toarray(), delimiter=',', fmt='%d')
    np.savetxt(root/'cells.txt', s['selected_cell_ids'], fmt='%s'); np.savetxt(root/'genes.txt', s['selected_gene_ids'], fmt='%s')
    (root/'oracle.R').write_text(R_ORACLE)
    command = [_paths.RSCRIPT, '--vanilla', str(root/'oracle.R'), str(root),
               'glmGamPoi' if kind == 'design' else 'glmGamPoi_offset', str(eps), str(geo), str(sampled)]
    p = subprocess.run(command, capture_output=True, text=True, timeout=90)
    (root/'R.log').write_text(p.stdout+p.stderr)
    (root/'command.json').write_text(json.dumps(dict(command=command, exit=p.returncode)))
    assert p.returncode == 0, p.stderr
    read = lambda label, name: pd.read_csv(root/f'{label}-{name}.csv', index_col=0).to_numpy()
    abundance = pd.read_csv(root/'abundance.csv', index_col=0).to_numpy().ravel()
    np.testing.assert_allclose(s['gene_abundance'], abundance, rtol=1e-12)
    reference = read('reference', 'fit')
    np.testing.assert_array_equal(np.isinf(actual), np.isinf(reference))
    np.testing.assert_allclose(actual, reference, rtol=.03, atol=.03)
    rr = read('reference', 'residual'); rr -= rr.mean(0)
    np.testing.assert_allclose(out.layers['sct_residuals'], rr, rtol=.03, atol=.03)
    np.testing.assert_allclose(out.layers['sct_corrected'].toarray(), read('reference','corrected'), rtol=0, atol=1)
    support_file = root/'reference-support.csv'
    support = pd.read_csv(support_file)
    expected_support = a.var_names.isin(support.loc[~support['outlier'], 'gene'])
    np.testing.assert_array_equal(d['gene']['regularization_support'], expected_support)
    evidence = dict(reference='coordinate-stable tight design / tight offset; not default parity',
        default_parameter_match=bool(np.allclose(actual,read('default','fit'),rtol=.03,atol=.03)),
        reference_residual_max=float(abs(out.layers['sct_residuals']-rr).max()),
        support_ids=a.var_names[d['gene']['regularization_support']].tolist(),
        regularization_support_mask=d['gene']['regularization_support'].tolist(),
        selected_ids=s['selected_gene_ids'].tolist(), gmean_eps=eps, use_geometric_mean=geo)
    (root/'comparison.json').write_text(json.dumps(evidence, indent=2))
