"""Synthetic fit-control combinations, pinned source and arithmetic oracles."""
from tests import _paths
import os
import subprocess
from pathlib import Path
from unittest.mock import patch

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from sctidy.spatial.sct import sctransform_glmgampoi, sctransform_glmgampoi_offset, sctransform_v2
from sctidy._kernels.sct_sampling import _select
from tests.spatial.test_spatial_sct_v2 import fixture


def boundary_evidence(a, diagnostics, actual, reference, ids, root):
    """Independent full fixed-initial-Mu CR objective, not a mean-only score."""
    import json
    from scipy.optimize import minimize, minimize_scalar
    from scipy.special import gammaln

    yall = a.X.toarray()
    x = np.column_stack([np.ones(a.n_obs), np.log10(yall.sum(1))])
    records = []
    for k in np.flatnonzero(np.isinf(actual[:, 0]) != np.isinf(reference[:, 0])):
        j = ids[k]; y = yall[:, j]
        moment = max(0., (np.var(y, ddof=1)-y.mean())/y.mean()**2)
        def mean_terms(beta):
            eta = x@beta; mu = np.exp(eta)
            value = (mu-y*eta if moment == 0 else
                     (y+1/moment)*np.log1p(moment*mu)-y*eta).sum()
            return value, x.T@((mu-y)/(1+moment*mu))
        initial = minimize(lambda b: mean_terms(b)[0], actual[k, 1:],
                           jac=lambda b: mean_terms(b)[1], method='BFGS',
                           options={'gtol': 1e-10, 'maxiter': 200})
        assert abs(mean_terms(initial.x)[1]).max()/max(1, y.sum()) < 1e-8
        mu = np.exp(x@initial.x)
        constants = gammaln(y+1).sum()
        def terms(alpha):
            # Integer-count NB identity avoids cancellation of two lgamma(1/alpha).
            aa = np.longdouble(alpha); mm = mu.astype(np.longdouble)
            info = x.T@((mu/(1+alpha*mu))[:, None]*x)
            logdet = np.linalg.slogdet(info)[1]
            if alpha == 0:
                ll = np.sum(y*np.log(mm)-mm)-constants
                nb_score = .5*np.sum((y-mu)**2-y)
            else:
                kk = [np.arange(int(v), dtype=np.longdouble) for v in y]
                ll = sum(np.log1p(aa*t).sum() for t in kk)
                ll += np.sum(y*np.log(mm)-(y+1/aa)*np.log1p(aa*mm))-constants
                nb_score = sum((t/(1+aa*t)).sum() for t in kk)
                nb_score += np.sum(np.log1p(aa*mm)/aa**2-(y+1/aa)*mm/(1+aa*mm))
            correction = .495*np.trace(np.linalg.solve(
                info, x.T@((mu**2/(1+alpha*mu)**2)[:, None]*x)))
            return float(ll-.495*logdet), float(nb_score+correction)
        alpha_r = 1/reference[k, 0]
        # Below 1e-8 the O(alpha) objective difference reaches float64
        # logdet resolution; use the analytic right derivative there instead.
        grid = np.r_[0., np.geomspace(1e-8, 1e4, 257)]
        values = np.array([terms(v)[0] for v in grid])
        opt = minimize_scalar(lambda z: -terms(np.exp(z))[0],
                              bounds=(np.log(1e-8), np.log(1e4)), method='bounded',
                              options={'xatol': 1e-10, 'maxiter': 200})
        zero, score0 = terms(0.)
        best_alpha = 0. if zero >= -opt.fun else float(np.exp(opt.x))
        one_sided = [(terms(h)[0]-zero)/h for h in (1e-4, 1e-5, 1e-6)]
        assert score0 < 0 and abs(one_sided[-1]-score0) < 1e-3
        assert opt.success and best_alpha == 0 and values.max()-zero < 1e-10
        assert diagnostics['gene']['raw_alpha'][j] == 0
        np.testing.assert_allclose(0., alpha_r, rtol=.03, atol=.03)
        mu_native = np.exp(x@actual[k, 1:]); mu_r = np.exp(x@reference[k, 1:])
        np.testing.assert_allclose(mu_native, mu_r, rtol=.03, atol=.03)
        records.append(dict(gene=str(a.var_names[j]), native_alpha=0., reference_alpha=float(alpha_r),
            strict_theta_infinity_mask_equal=False, initial_mean_scaled_score=float(abs(mean_terms(initial.x)[1]).max()/y.sum()),
            objective_zero=zero, objective_reference=terms(alpha_r)[0], score_zero=score0,
            score_reference=terms(alpha_r)[1], one_sided_derivatives=one_sided,
            grid_max_alpha=float(grid[values.argmax()]), optimizer_success=bool(opt.success),
            interior_optimizer_alpha=float(np.exp(opt.x)), constrained_optimum_alpha=best_alpha,
            prediction_max_absolute=float(abs(mu_native-mu_r).max()),
            criterion='original alpha rtol=atol=.03 plus independent boundary optimum and prediction checks; boundary cases need separate scientific review'))
    (root/'independent-boundary.json').write_text(json.dumps(records, indent=2))


def call(a, kind, **kw):
    args = dict(source='X', library_column=None, covariates=[], random_seed=812,
                n_cells=None, n_genes=None, res_clip_range=(-np.inf, np.inf))
    args.update(kw)
    if kind == 'design':
        args.setdefault('predictors', [])
    return {'design': sctransform_glmgampoi, 'offset': sctransform_glmgampoi_offset,
            'v2': sctransform_v2}[kind](a, **args)


def meta(out, kind):
    return out.uns[{'design':'sct_glmgampoi','offset':'sct_glmgampoi_offset','v2':'sct_v2'}[kind]]


@pytest.mark.parametrize('kind', ['design', 'offset', 'v2'])
@pytest.mark.parametrize('exclude', [False, True])
def test_unregularized_small_and_arithmetic(kind, exclude, tmp_path):
    rng = np.random.default_rng(24)
    y = np.column_stack([rng.negative_binomial(2, .25, 18)+1, np.full(18, 3),
                         np.zeros(18), np.r_[1, np.zeros(17)]])
    a = ad.AnnData(sparse.csr_matrix(y)); a.obs['z'] = np.sin(np.arange(18))
    a.obsm['spatial'] = rng.normal(size=(18, 2)); a.layers['counts'] = a.X.copy(); a.raw = a.copy()
    out = call(a, kind, do_regularize=False, exclude_poisson=exclude, n_genes=1,
               min_variance='model_mean', scale_factor=100, nonreg_predictors=['z'])
    m = meta(out, kind); p = m['models']['pooled']; d = m['diagnostics']['pooled']
    assert m['requested_controls']['n_genes'] == 1 and m['effective_controls']['n_genes'] == 'all'
    assert m['exclude_poisson'] == (exclude or kind == 'v2')
    assert d['gene']['parameter_valid'].tolist() == [True, True, False, False]
    assert not d['gene']['regularization_support'].any()
    assert np.isnan(p[2:, 0]).all() and np.isfinite(p[:2, 1:3]).all()
    x = np.column_stack([np.ones(18), np.log10(y.sum(1))])
    z = np.column_stack([np.ones(18), a.obs['z']])
    b = d['nonreg']['coefficients'][:2]
    mu = np.exp(x@p[:2, 1:3].T+z@b.T)
    alpha = 1/p[:2, 0]
    score = z.T@((y[:, :2]-mu)/(1+alpha*mu))
    assert np.max(abs(score)/np.maximum(1, y[:, :2].sum(0))) < 1e-5
    r = (y[:, :2]-mu)/np.sqrt(np.maximum(mu+alpha*mu**2, mu.mean(0)))
    ref = np.exp(np.array([1., 2.])@p[:2, 1:3].T)
    c = np.maximum(0, np.rint(ref+r*np.sqrt(ref+alpha*ref**2)))
    np.testing.assert_array_equal(out.layers['sct_corrected'].toarray()[:, :2], c)
    np.testing.assert_allclose(out.layers['sct_residuals'][:, :2], r-r.mean(0), atol=1e-12)
    assert np.isnan(out.layers['sct_residuals'][:, 2:]).all()
    for v in (a.X, a.layers['counts'], a.raw.X, out.X):
        np.testing.assert_array_equal(v.toarray(), y)
    np.testing.assert_array_equal(out.obsm['spatial'], a.obsm['spatial'])
    out.write_h5ad(tmp_path/'fit.h5ad')
    assert ad.read_h5ad(tmp_path/'fit.h5ad').shape == a.shape


def test_rank_failure_and_sampled_detection_status():
    rng = np.random.default_rng(19)
    y = np.column_stack([rng.negative_binomial(2, .3, 14)+1,
                         np.r_[np.ones(5), np.zeros(9)], np.full(14, 2)])
    a = ad.AnnData(sparse.csr_matrix(y)); a.obs['constant'] = 1.
    with pytest.raises(ValueError, match='rank'):
        call(a, 'design', do_regularize=False, predictors=['constant'])
    with pytest.raises(ValueError, match='rank'):
        call(a, 'offset', do_regularize=False, nonreg_predictors=['constant'])
    # Five full-data detections can fail the sampled min_cells threshold.
    out = call(a, 'offset', do_regularize=False, n_cells=5, n_genes=1)
    d = meta(out, 'offset')['diagnostics']['pooled']
    assert d['gene']['eligible'][1] and not d['gene']['parameter_valid'][1]
    assert d['gene']['fit_status'][1] == 'sampled_detection_ineligible'
    assert np.isnan(out.layers['sct_residuals'][:,1]).all()
    assert out.layers['sct_corrected'][:,1].nnz == 0


def test_no_fallback_and_multilibrary():
    from sctidy._kernels import sct_glmgampoi_pipeline as pipe
    a = ad.AnnData(sparse.csr_matrix(np.column_stack([np.arange(1,13), np.full(12,3)])))
    a.obs['library'] = ['A']*6+['B']*6
    out = call(a, 'offset', do_regularize=False, exclude_poisson=False, library_column='library')
    assert set(meta(out, 'offset')['models']) == {'A','B'}
    original = pipe._fit_depth_offset_model
    def broken(*args, **kw):
        fit = original(*args, **kw)
        fit['diagnostics'][0]['status'] = 'injected_failure'
        return fit
    with patch.object(pipe, '_fit_depth_offset_model', broken):
        with pytest.raises(ValueError, match='injected_failure.*no fallback'):
            call(a, 'offset', do_regularize=False)
    assert 'sct_corrected' not in a.layers


def test_candidate_rules():
    y = sparse.csr_matrix(np.column_stack([np.arange(1, 21), np.full(20, 3),
                                          np.r_[2, np.zeros(19)], np.zeros(20)]))
    for reg in (False, True):
        for exclude in (False, True):
            if reg:
                continue  # Small support rejection belongs to smoothing, not eligibility.
            s = _select(y, 2, 12, 1, np.random.default_rng(1),
                        do_regularize=reg, exclude_poisson=exclude)
            assert s['genes'].tolist() == [0, 1] and s['effective_genes'] == 'all'


@pytest.mark.parametrize('options', [dict(do_regularize=0), dict(exclude_poisson='false'),
                                    dict(do_regularize=None), dict(exclude_poisson=1)])
def test_invalid_before_fit(options):
    with patch('sctidy._kernels.sct_glmgampoi_pipeline._fit_library', side_effect=AssertionError('fit')):
        with pytest.raises(ValueError, match='boolean'):
            call(fixture(), 'offset', **options)


@pytest.mark.parametrize('kind', ['design', 'offset', 'v2'])
@pytest.mark.parametrize('reg', [False, True])
@pytest.mark.parametrize('exclude', [False, True])
def test_actual_pinned_r_all_and_selected(kind, reg, exclude, tmp_path):
    """Actual source wrapper oracle; same-ID fit with native RNG, not R RNG parity."""
    a = fixture()
    # Explicit shared IDs avoid positional/numeric CSV name conversion ambiguity.
    a.obs_names = [f'c{i}' for i in range(a.n_obs)]
    a.var_names = [f'g{i}' for i in range(a.n_vars)]
    sampled = os.environ.get('SCT_FIT_SAMPLED') == '1'
    out = call(a, kind, do_regularize=reg, exclude_poisson=exclude,
               n_cells=14 if sampled else None, n_genes=15 if sampled else None)
    m = meta(out, kind); d = m['diagnostics']['pooled']; p = m['models']['pooled']
    root = Path(os.environ.get('SCT_FIT_ORACLE_DIR', str(tmp_path)))/(f'{kind}-{reg}-{exclude}')
    root.mkdir(parents=True, exist_ok=True)
    np.savetxt(root/'counts.csv', a.X.toarray(), delimiter=',', fmt='%d')
    cells = d['sampling']['selected_cell_ids']; genes = d['sampling']['selected_gene_ids']
    np.savetxt(root/'cells.txt', cells, fmt='%s'); np.savetxt(root/'genes.txt', genes, fmt='%s')
    (root/'oracle.R').write_text(r'''
    library(sctransform); library(glmGamPoi); library(Matrix)
    stopifnot(packageVersion('sctransform')=='0.4.3',packageVersion('glmGamPoi')=='1.26.0')
    args<-commandArgs(TRUE);p<-args[1];method<-args[2];reg<-args[3]=='True';ex<-args[4]=='True';sampled<-args[5]=='True'
    y<-t(as.matrix(read.csv(file.path(p,'counts.csv'),header=FALSE)))
    rownames(y)<-paste0('g',0:(nrow(y)-1));colnames(y)<-paste0('c',0:(ncol(y)-1));y<-as(y,'dgCMatrix')
    ca<-data.frame(log_umi=log10(colSums(y)),row.names=colnames(y))
    cs<-readLines(file.path(p,'cells.txt'));gs<-readLines(file.path(p,'genes.txt'))
    run<-function(label){
    raw<-sctransform:::get_model_pars(gs,500,y,'y ~ log_umi',cs,method,ca[cs,,drop=FALSE],NULL,'theta.ml',ex,FALSE,FALSE,TRUE,FALSE,0)
    if(!sampled){
      v<-vst(y,method=method,n_genes=NULL,n_cells=NULL,do_regularize=reg,exclude_poisson=ex,
        min_variance='umi_median',res_clip_range=c(-Inf,Inf),return_corrected_umi=TRUE,verbosity=0)
      fit<-v$model_pars_fit;r<-v$y;c<-v$umi_corrected
    }else{
      raw[,1]<-pmax(raw[,1],1e-7);lg<-log10(sctransform:::row_gmean(y))
      fit<-if(reg) sctransform:::reg_model_pars(raw,lg[gs],lg,ca,NULL,cs,gs,y,3,1,'od_factor',rowMeans(y),sctransform:::row_var(y),ex,FALSE,FALSE,TRUE,FALSE,0) else raw
      x<-model.matrix(~log_umi,ca);mu<-exp(tcrossprod(fit[,-1,drop=FALSE],x))
      r<-sctransform:::pearson_residual2(y[rownames(fit),],mu,fit[,1],min_vars=rep((median(y[y>0])/5)^2,nrow(fit)))
      r<-as.matrix(r);dimnames(r)<-list(rownames(fit),colnames(y))
      v<-list(y=r,model_str='y ~ log_umi',model_pars_fit=fit,cell_attr=ca,arguments=list(latent_var='log_umi',bin_size=500))
      c<-sctransform::correct(v,verbosity=0)
    }
    write.csv(raw,file.path(p,paste0(label,'raw.csv')));write.csv(fit,file.path(p,paste0(label,'fit.csv')))
    write.csv(t(r),file.path(p,paste0(label,'residual.csv')));write.csv(t(as.matrix(c)),file.path(p,paste0(label,'corrected.csv')))
    }
    run('default-')
    # Separately labelled adjudicated coordinate-stable/tight reference.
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
    ''')
    proc = subprocess.run([_paths.RSCRIPT,'--vanilla',str(root/'oracle.R'),
        str(root), 'glmGamPoi' if kind == 'design' else 'glmGamPoi_offset', str(reg),
        str(exclude or kind == 'v2'), str(sampled)], capture_output=True, text=True)
    (root/'R.log').write_text(proc.stdout+proc.stderr)
    assert proc.returncode == 0, proc.stderr
    import json
    read = lambda name: pd.read_csv(root/('reference-'+name+'.csv'), index_col=0)
    default = pd.read_csv(root/'default-fit.csv', index_col=0).to_numpy()
    default_res = pd.read_csv(root/'default-residual.csv', index_col=0).to_numpy()
    default_res -= default_res.mean(0)
    evidence = dict(reference='orthogonal tight (design) / tight (offset); default untouched',
        default_parameter_comparison=bool(np.allclose(p[:,:3],default,rtol=.03,atol=.03)),
        default_parameter_max=float(np.max(abs(np.nan_to_num(p[:,:3], posinf=1e300)-np.nan_to_num(default,posinf=1e300)))),
        default_residual_comparison=bool(np.allclose(out.layers['sct_residuals'],default_res,rtol=.03,atol=.03)),
        default_residual_max=float(np.max(abs(out.layers['sct_residuals']-default_res))))
    (root/'default-comparison.json').write_text(json.dumps(evidence,indent=2))
    rf = read('fit'); rr = read('residual'); rc = read('corrected')
    ids = a.var_names.get_indexer(rf.index)
    actual = p[ids, :3]
    if not reg:
        assert not d['gene']['regularization_support'].any()
        assert np.all(p[ids,-1] == 0)
    elif not (exclude or kind == 'v2'):
        assert np.isfinite(p[:,0]).all()
        assert not np.any(d['gene']['fit_status'] == 'poisson_replacement')
    assert np.isfinite(actual[:,1:]).all() and np.isfinite(rr.to_numpy()).all()
    strict_mask_equal = bool(np.array_equal(np.isinf(actual), np.isinf(rf.to_numpy())))
    boundary = np.isinf(actual[:, 0]) != np.isinf(rf.to_numpy()[:, 0])
    if boundary.any():
        assert kind == 'design' and not reg and exclude and not sampled
        boundary_evidence(a, d, actual, rf.to_numpy(), ids, root)
    evidence['reference_strict_infinity_mask_equal'] = strict_mask_equal
    evidence['default_strict_infinity_mask_equal'] = bool(
        np.array_equal(np.isinf(p[:, :3]), np.isinf(default)))
    evidence['scientific_boundary_adjudication'] = 'requires separate scientific review; not strict parity'
    (root/'default-comparison.json').write_text(json.dumps(evidence, indent=2))
    np.testing.assert_allclose(actual[~boundary], rf.to_numpy()[~boundary], rtol=.03, atol=.03)
    np.testing.assert_allclose(actual[boundary, 1:], rf.to_numpy()[boundary, 1:], rtol=.03, atol=.03)
    expected = rr.to_numpy(); expected -= expected.mean(0)
    np.testing.assert_allclose(out.layers['sct_residuals'][:,ids], expected, rtol=.03, atol=.03)
    np.testing.assert_allclose(out.layers['sct_corrected'].toarray()[:,ids], rc, rtol=0, atol=1)
    evidence['reference_residual_max'] = float(abs(out.layers['sct_residuals'][:, ids]-expected).max())
    evidence['reference_corrected_umi_changes'] = int(np.count_nonzero(
        out.layers['sct_corrected'].toarray()[:, ids] != rc.to_numpy()))
    (root/'default-comparison.json').write_text(json.dumps(evidence, indent=2))
    if os.environ.get('SCT_REQUIRE_STRICT_THETA_PARITY') == '1':
        np.testing.assert_array_equal(np.isinf(actual), np.isinf(rf.to_numpy()))
    gids = a.var_names.get_indexer(genes)
    assert np.isfinite(d['gene']['raw_parameters'][gids,1:]).all()
    raw_r = read('raw').to_numpy()
    native_raw = d['gene']['raw_parameters'][gids]
    native_raw = native_raw.copy()
    if kind != 'design':
        native_raw = np.column_stack([native_raw, np.full(len(gids), np.log(10))])
    # Compare wrapper theta separately from genuinely raw inverse alpha.
    if not reg:
        wrapped = d['gene']['wrapper_parameters'][gids, 0]
        raw_boundary = np.isinf(wrapped) != np.isinf(raw_r[:, 0])
        assert np.isin(gids[raw_boundary], ids[boundary]).all()
        np.testing.assert_allclose(wrapped[~raw_boundary], np.maximum(raw_r[~raw_boundary,0], 1e-7), rtol=.03, atol=.03)
        np.testing.assert_allclose(1/wrapped[raw_boundary], 1/raw_r[raw_boundary,0], rtol=.03, atol=.03)
    np.testing.assert_allclose(native_raw[:,1:], raw_r[:,1:], rtol=.03, atol=.03)
    if exclude or kind == 'v2':
        raw_boundary = np.isinf(native_raw[:, 0]) != np.isinf(raw_r[:, 0])
        allowed_genes = ids[boundary]
        assert np.isin(gids[raw_boundary], allowed_genes).all()
        np.testing.assert_array_equal(np.isinf(native_raw[~raw_boundary, 0]),
                                      np.isinf(raw_r[~raw_boundary, 0]))
        np.testing.assert_allclose(1/native_raw[raw_boundary, 0],
                                   1/raw_r[raw_boundary, 0], rtol=.03, atol=.03)
    else:
        assert np.isfinite(raw_r[:,0]).all()
    np.testing.assert_array_equal(d['sampling']['selected_gene_mask'], np.isin(np.arange(a.n_vars), gids))
    assert np.count_nonzero(d['gene']['parameter_valid']) == a.n_vars
    # Independent NB mean score/objective at glm_gp's own mean-trend alpha,
    # not raw CR alpha (the source uses different dispersion in its mean refit).
    from scipy.optimize import minimize
    import json
    rows = a.obs_names.get_indexer(cells)
    yy = a.X.toarray()[rows][:,gids]
    depth = a.X.toarray().sum(1)[rows]
    xx = (np.column_stack([np.ones(len(rows)), np.log10(depth)]) if kind == 'design'
          else np.ones((len(rows),1)))
    off = 0 if kind == 'design' else np.log(depth)
    bb = d['gene']['raw_parameters'][gids,1:]
    aa = d['gene']['nb_alpha_trend'][gids]
    metrics = []
    for j in range(len(gids)):
        def terms(b):
            eta = xx@b+off; mu = np.exp(eta); alpha = aa[j]
            # Constants independent of beta omitted; Poisson limit explicit.
            value = (mu-yy[:,j]*eta if alpha == 0 else
                     (yy[:,j]+1/alpha)*np.log1p(alpha*mu)-yy[:,j]*eta).sum()
            gradient = xx.T@((mu-yy[:,j])/(1+alpha*mu))
            return float(value), gradient
        fit = minimize(lambda b: terms(b)[0], bb[j]+.01, jac=lambda b: terms(b)[1],
                       method='BFGS', options={'gtol':1e-9, 'maxiter':100})
        val, score = terms(bb[j]); scaled = abs(score).max()/max(1, yy[:,j].sum())
        assert scaled < 1e-5
        assert val-fit.fun < 1e-6
        metrics.append(dict(gene=int(gids[j]), scaled_score=float(scaled),
                            objective_excess=float(val-fit.fun), independent_success=bool(fit.success)))
    (root/'independent-mean.json').write_text(json.dumps(metrics,indent=2))

