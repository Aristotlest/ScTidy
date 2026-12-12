"""Private source batch design/raw fitting/regularization, synthetic only."""
from tests import _paths
import json
import subprocess
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from sctidy._kernels.sct_glmgampoi_design import _batch_design
from sctidy._kernels.sct_glmgampoi_pipeline import _fit_batch_raw



def fixture():
    rng = np.random.default_rng(1203)
    y = rng.negative_binomial(3, np.linspace(.15, .6, 6), size=(48, 6)) + 1
    obs = pd.DataFrame(dict(log_umi=np.log10(y.sum(1)), z=rng.normal(size=48)))
    obs['batch'] = pd.Categorical(np.resize(['B', 'A'], 48), categories=['B', 'A'])
    obs['group'] = pd.Categorical(np.resize(['Y', 'X', 'Z'], 48), categories=['Y', 'X', 'Z'], ordered=True)
    return y, obs


def independent(obs, terms):
    # Independently reconstruct R term order, not via the production helper.
    b = [(obs.batch == k).to_numpy(float) for k in ['B', 'A']]
    cols = b.copy()
    names = ['batchB', 'batchA']
    for term in terms:
        raw = ([('groupX', (obs.group == 'X').to_numpy(float)),
                ('groupZ', (obs.group == 'Z').to_numpy(float))] if term == 'group'
               else [(term, obs[term].to_numpy(float))])
        for label, indicator in zip(['B', 'A'], b):
            for name, value in raw:
                cols.append(indicator * value)
                names.append(name + ':batch' + label)
    return np.column_stack(cols), names


@pytest.mark.parametrize('terms', [['log_umi', 'z'], ['log_umi', 'group', 'z'], ['group', 'z']])
def test_source_matrix(terms, tmp_path):
    y, obs = fixture()
    actual = _batch_design(obs, terms, 'batch')
    expected, names = independent(obs, terms)
    np.testing.assert_array_equal(actual['matrix'], expected)
    assert actual['coefficient_names'] == names
    assert np.all(actual['matrix'][:, :2].sum(1) == 1)
    obs.to_csv(tmp_path/'obs.csv', index=False)
    script = tmp_path/'design.R'
    script.write_text('''library(sctransform)
stopifnot(packageVersion('sctransform')=='0.4.3')
a<-commandArgs(TRUE);p<-a[1];d<-read.csv(file.path(p,'obs.csv'))
d$batch<-factor(d$batch,levels=c('B','A'))
d$group<-ordered(d$group,levels=c('Y','X','Z'))
contrasts(d$group)<-contr.treatment(levels(d$group))
x<-model.matrix(as.formula(a[2]),d)
write.csv(x,file.path(p,'design.csv'),row.names=FALSE)
''')
    proc = subprocess.run([_paths.RSCRIPT, '--vanilla', str(script), str(tmp_path), actual['formula']], capture_output=True, text=True, timeout=80)
    (tmp_path/'R.log').write_text(proc.stdout+proc.stderr)
    assert proc.returncode == 0, proc.stderr
    r = pd.read_csv(tmp_path/'design.csv')
    assert r.columns.tolist() == names
    np.testing.assert_allclose(actual['matrix'], r, atol=1e-14)


@pytest.mark.parametrize('bad', ['missing', 'unused', 'one', 'object', 'rank', 'same', 'sampled_missing'])
def test_batch_preflight(bad):
    y, obs = fixture()
    terms = ['log_umi', 'z']
    if bad == 'missing': obs.loc[0, 'batch'] = np.nan
    if bad == 'unused': obs['batch'] = obs.batch.cat.add_categories(['C'])
    if bad == 'one': obs['batch'] = pd.Categorical(['B']*len(obs))
    if bad == 'object': obs['batch'] = obs.batch.astype(str)
    if bad == 'rank': obs['z'] = 1.
    if bad == 'same': terms += ['batch']
    if bad == 'sampled_missing': obs = obs[obs.batch == 'B']
    with patch('sctidy._kernels.sct_glmgampoi_model.fit_glmgampoi', side_effect=AssertionError('fit started')) as fit:
        with pytest.raises(ValueError): _batch_design(obs, terms, 'batch')
        fit.assert_not_called()


@pytest.mark.parametrize('sampled', [False, True])
@pytest.mark.parametrize('dense', [False, True])
def test_fixed_theta_score_objective_nonmutation(sampled, dense):
    y, obs = fixture(); original = obs.copy(deep=True); yy = y.copy()
    ids = np.random.default_rng(3).choice(len(obs), 36, replace=False) if sampled else np.arange(len(obs))
    design = _batch_design(obs.iloc[ids], ['log_umi', 'z', 'group'], 'batch')
    theta = np.array([2., 3., np.inf, 5., 6., 7.])
    counts = y[ids].T.copy() if dense else sparse.csr_matrix(y[ids].T)
    raw = _fit_batch_raw(counts, design, method='nb_theta_given', theta_given=theta)
    x, names = independent(obs.iloc[ids], ['log_umi', 'z', 'group'])
    np.testing.assert_array_equal(raw['parameters'][:, 0], theta)
    beta = raw['parameters'][:, 1:]
    mu = np.exp(x@beta.T)
    np.testing.assert_allclose(x.T@((y[ids]-mu)/(1+mu/theta)), 0, atol=2e-6)
    for j, t in enumerate(theta):
        def objective(b):
            eta = x@b
            return np.sum(y[ids, j]*eta-np.exp(eta)) if np.isinf(t) else np.sum(y[ids, j]*eta-(y[ids, j]+t)*np.logaddexp(np.log(t), eta))
        for v in np.eye(x.shape[1])*.001:
            assert objective(beta[j]) >= objective(beta[j]+v)-1e-9
            assert objective(beta[j]) >= objective(beta[j]-v)-1e-9
    np.testing.assert_array_equal(y, yy)
    pd.testing.assert_frame_equal(obs, original)


@pytest.mark.parametrize('method', ['poisson', 'nb', 'nb_offset', 'qpoisson', 'nb_fast'])
def test_unsupported_raw_method(method):
    y, obs = fixture()
    with pytest.raises(ValueError, match='unsupported'):
        _fit_batch_raw(sparse.csr_matrix(y.T), _batch_design(obs, ['log_umi'], 'batch'), method=method)


def test_batch_raw_isolation_serialization(tmp_path):
    import anndata as ad
    y, obs = fixture()
    original = y.copy()
    results = []
    for rows in [np.arange(24), np.arange(24, 48)]:
        d = _batch_design(obs.iloc[rows], ['log_umi'], 'batch')
        r = _fit_batch_raw(sparse.csr_matrix(y[rows].T), d, method='nb_theta_given', theta_given=np.full(6, 3.))
        results.append(r['parameters'])
    changed = y.copy(); changed[24:] *= 2
    r = _fit_batch_raw(sparse.csr_matrix(changed[:24].T), _batch_design(obs.iloc[:24], ['log_umi'], 'batch'),
                       method='nb_theta_given', theta_given=np.full(6, 3.))
    np.testing.assert_array_equal(r['parameters'], results[0])
    a = ad.AnnData(sparse.csr_matrix(y), obs=obs.copy())
    a.uns['batch_partition1'] = dict(design=_batch_design(obs, ['log_umi'], 'batch'), parameters=results[0])
    a.write_h5ad(tmp_path/'private-schema.h5ad')
    restored = ad.read_h5ad(tmp_path/'private-schema.h5ad')
    np.testing.assert_array_equal(restored.uns['batch_partition1']['parameters'], results[0])
    np.testing.assert_array_equal(restored.uns['batch_partition1']['design']['matrix'], independent(obs, ['log_umi'])[0])
    np.testing.assert_array_equal(y, original)


def test_batch_poisson_tie_is_opt_in():
    from sctidy._kernels.sct_glmgampoi_design import _fit_glmgampoi
    y, obs = fixture()
    x = _batch_design(obs, ['log_umi'], 'batch')['matrix']
    # Retain the original default failure as evidence; do not alter non-batch.
    default = _fit_glmgampoi(sparse.csr_matrix(y.T), x, size_factors=False)
    assert default['diagnostics'][5]['status'] == 'lower_search_boundary'
    batch = _fit_batch_raw(sparse.csr_matrix(y.T), _batch_design(obs, ['log_umi'], 'batch'))
    assert batch['model']['diagnostics'][5]['status'] == 'poisson_boundary'
    assert batch['model']['alpha'][5] == 0


@pytest.mark.parametrize('sampled', [False, True])
@pytest.mark.parametrize('method', ['nb_theta_given', 'glmGamPoi', 'glmGamPoi_offset'])
def test_actual_r_raw_oracle(method, sampled, tmp_path):
    y, obs = fixture()
    ids = np.random.default_rng(3).choice(len(obs), 36, replace=False) if sampled else np.arange(len(obs))
    # Full-source depth is computed before cell/gene selection; never recomputed.
    terms = ['log_umi'] if method == 'glmGamPoi_offset' else ['log_umi', 'z', 'group']
    design = _batch_design(obs.iloc[ids], terms, 'batch')
    theta = np.linspace(2, 8, y.shape[1])
    raw = _fit_batch_raw(sparse.csr_matrix(y[ids].T), design, method=method,
                         theta_given=theta if method == 'nb_theta_given' else None)
    np.savetxt(tmp_path/'counts.csv', y, delimiter=',', fmt='%d')
    obs.to_csv(tmp_path/'obs.csv', index=False)
    np.savetxt(tmp_path/'cells.txt', ids+1, fmt='%d')
    script = tmp_path/'oracle.R'
    script.write_text(r'''
library(sctransform);library(glmGamPoi);library(Matrix)
stopifnot(packageVersion('sctransform')=='0.4.3',packageVersion('glmGamPoi')=='1.26.0')
a<-commandArgs(TRUE);p<-a[1];method<-a[2];form<-a[3]
y<-t(as.matrix(read.csv(file.path(p,'counts.csv'),header=FALSE)))
d<-read.csv(file.path(p,'obs.csv'));d$batch<-factor(d$batch,levels=c('B','A'))
d$group<-ordered(d$group,levels=c('Y','X','Z'));contrasts(d$group)<-contr.treatment(levels(d$group))
cs<-scan(file.path(p,'cells.txt'),quiet=TRUE);d<-d[cs,,drop=FALSE];y<-y[,cs,drop=FALSE]
theta<-seq(2,8,length.out=nrow(y))
run<-function(label){
 f<-get(paste0('fit_',method),asNamespace('sctransform'))
 fit<-if(method=='nb_theta_given') f(y,paste('y',form),d,theta) else f(y,paste('y',form),d,FALSE)
 write.csv(fit,file.path(p,paste0(label,'raw.csv')))
}
run('default-')
if(method=='nb_theta_given'){
 ns<-asNamespace('sctransform');f<-get('fit_nb_theta_given',ns);e<-new.env(parent=environment(f))
 e$glm<-function(...)do.call(stats::glm,c(list(...),list(control=glm.control(epsilon=1e-12,maxit=200))))
 environment(f)<-e;unlockBinding('fit_nb_theta_given',ns);assign('fit_nb_theta_given',f,ns);lockBinding('fit_nb_theta_given',ns)
}else{
 ns<-asNamespace('glmGamPoi');f<-get('fitBeta_fisher_scoring',ns);unlockBinding('fitBeta_fisher_scoring',ns)
 assign('fitBeta_fisher_scoring',function(Y,model_matrix,exp_offset_matrix,thetas,beta_matSEXP,ridge_penalty_nl,tolerance,max_rel_mu_change,max_iter,...)f(Y,model_matrix,exp_offset_matrix,thetas,beta_matSEXP,ridge_penalty_nl,1e-14,max_rel_mu_change,max_iter,...),ns);lockBinding('fitBeta_fisher_scoring',ns)
}
run('tight-')
if(method!='nb_theta_given'){
 X<-model.matrix(as.formula(form),d);qrX<-qr(X);Q<-qr.Q(qrX);R<-qr.R(qrX)
 fit<-glm_gp(y,design=Q,size_factors=FALSE)
 beta<-t(solve(R,t(fit$Beta)));colnames(beta)<-colnames(X)
 pars<-cbind(theta=pmin(1/fit$overdispersions,rowMeans(fit$Mu)/1e-4),beta)
 write.csv(pars,file.path(p,'orthogonal-tight-raw.csv'))
}
''')
    command = [_paths.RSCRIPT, '--vanilla', str(script), str(tmp_path), method, design['formula']]
    proc = subprocess.run(command, capture_output=True, text=True, timeout=80)
    (tmp_path/'R.log').write_text(proc.stdout+proc.stderr)
    assert proc.returncode == 0, proc.stderr
    evidence = {}
    labels = ['default-', 'tight-'] + ([] if method == 'nb_theta_given' else ['orthogonal-tight-'])
    for label in labels:
        ref = pd.read_csv(tmp_path/(label+'raw.csv'), index_col=0)
        assert ref.columns.tolist()[1:] == design['coefficient_names']
        evidence[label] = dict(max_abs=float(np.max(abs(raw['parameters']-ref.to_numpy()))),
                              passed=bool(np.allclose(raw['parameters'], ref, rtol=5e-4, atol=2e-5)))
        (tmp_path/'comparison.json').write_text(json.dumps(evidence, indent=2))
    target = 'tight-' if method == 'nb_theta_given' else 'orthogonal-tight-'
    np.testing.assert_allclose(raw['parameters'], pd.read_csv(tmp_path/(target+'raw.csv'), index_col=0), rtol=5e-4, atol=2e-5)


def regularization_fixture(sampled=False, batches=2):
    rng = np.random.default_rng(1783)
    n, p = 90, 240
    means = np.exp(rng.uniform(-2, 4, p))
    y = rng.poisson(means * rng.lognormal(0, .3, (n, p)))
    obs = pd.DataFrame({'log_umi': np.log10(y.sum(1)), 'z': rng.normal(size=n)},
                       index=[f'cell_{j*7}' for j in range(n)])
    levels = ['B', 'A', 'C'][:batches]
    obs['batch'] = pd.Categorical(np.resize(levels, n), categories=levels)
    obs['group'] = pd.Categorical(np.repeat(np.resize(['Y', 'X', 'Z'], n//3), 3), categories=['Y', 'X', 'Z'])
    design = _batch_design(obs, ['log_umi', 'z', 'group'], 'batch')
    cells = rng.permutation(n)[:60] if sampled else np.arange(n)
    genes = rng.permutation(p)[:180] if sampled else np.arange(p)
    # Identical supplied parameters isolate reg_model_pars from fit convergence.
    raw = np.column_stack([rng.uniform(1, 10, len(genes)),
                           rng.normal(size=(len(genes), len(design['coefficient_names'])))])
    raw[7, 3] = 1e6
    raw[11, 0] = np.inf
    return y, obs, design, cells, genes, raw


@pytest.mark.parametrize('sampled,batches,geometric,eps,mode,bw', [
    (False, 2, True, 1., 'od_factor', 3.),
    (True, 2, True, 1., 'od_factor', 3.),
    (True, 3, True, .5, 'od_factor', 1.5),
    (False, 3, False, 1., 'od_factor', 3.),
    (True, 2, False, 1., 'log_theta', 2.),
    (False, 2, True, 1., 'poisson_boundary', 3.),
    (True, 3, True, 1., 'od_factor', .05),
])
def test_actual_r_batch_regularization(sampled, batches, geometric, eps, mode, bw, tmp_path):
    from sctidy._kernels.sct_glmgampoi_pipeline import _regularize_batch
    y, obs, design, cells, genes, raw = regularization_fixture(sampled, batches)
    boundary = mode == 'poisson_boundary'
    if boundary:
        mode = 'od_factor'
        raw[:, 0] = np.inf
    if mode == 'log_theta': raw[11, 0] = 4.
    ids = np.array([f'gene_{i*11}' for i in range(y.shape[1])])
    original = raw.copy(); yy = y.copy(); oo = obs.copy(deep=True)
    options = dict(gene_ids=ids, step1_gene_ids=ids[genes], step1_cell_ids=obs.index[cells],
                   use_geometric_mean=geometric, gmean_eps=eps, theta_regularization=mode, bw_adjust=bw)
    actual = _regularize_batch(raw, sparse.csr_matrix(y), obs, design, **options)
    overrides = _regularize_batch(raw, y, obs, design, exclude_poisson=True, fix_slope=True, **options)
    np.testing.assert_array_equal(actual['parameters'], overrides['parameters'])
    assert overrides['effective_controls'] == dict(exclude_poisson=False, fix_slope=False)
    assert overrides['requested_controls'] == dict(exclude_poisson=True, fix_slope=True)
    assert actual['outliers'][7]
    if boundary:
        assert np.isposinf(actual['parameters'][:, 0]).all()
    assert actual['parameters'].shape == (len(ids), len(design['coefficient_names'])+1)
    np.testing.assert_array_equal(actual['support_gene_ids'], ids[genes][~actual['outliers']])
    np.testing.assert_array_equal(actual['step1_cell_ids'], obs.index[cells])
    # Independent abundance reconstruction on full genes/cells and support axes.
    def abundance(a):
        return np.exp(np.log(a+eps).mean(0))-eps if geometric else a.mean(0)
    np.testing.assert_allclose(actual['global_log_abundance'], np.log10(abundance(y)), atol=2e-14)
    support = genes[~actual['outliers']]
    for b, info in actual['batch_abundance'].items():
        rows = (obs.batch == b).to_numpy()
        with np.errstate(divide='ignore'):
            sx = np.log10(abundance(y[np.intersect1d(np.flatnonzero(rows), cells)][:, support]))
            sx[np.isneginf(sx)] = sx[np.isfinite(sx)].min()
            px = np.maximum(np.log10(abundance(y[rows])), sx.min())
        np.testing.assert_allclose(info['support_log_abundance'], sx, atol=2e-14)
        np.testing.assert_allclose(info['evaluation_log_abundance'], px, atol=2e-14)
    pd.DataFrame(y.T, index=ids, columns=obs.index).to_csv(tmp_path/'counts.csv')
    obs.to_csv(tmp_path/'obs.csv')
    pd.DataFrame(raw, index=ids[genes], columns=['theta']+design['coefficient_names']).to_csv(tmp_path/'raw.csv')
    pd.Series(obs.index[cells]).to_csv(tmp_path/'cells.csv', index=False, header=False)
    script = tmp_path/'regularization.R'
    script.write_text(r'''
    library(sctransform);library(Matrix)
    stopifnot(packageVersion('sctransform')=='0.4.3')
    a<-commandArgs(TRUE);p<-a[1];geo<-a[2]=='True';eps<-as.numeric(a[3]);mode<-a[4];bw<-as.numeric(a[5])
    y<-as(as.matrix(read.csv(file.path(p,'counts.csv'),row.names=1,check.names=FALSE)),'dgCMatrix')
    d<-read.csv(file.path(p,'obs.csv'),row.names=1,check.names=FALSE)
    d$batch<-factor(d$batch,levels=unique(d$batch))
    raw<-as.matrix(read.csv(file.path(p,'raw.csv'),row.names=1,check.names=FALSE))
    cs<-scan(file.path(p,'cells.csv'),what='character',quiet=TRUE)
    x<-if(geo)log10(get('row_gmean',asNamespace('sctransform'))(y,eps=eps)) else log10(rowMeans(y))
    names(x)<-rownames(y);gs<-rownames(raw)
    result<-get('reg_model_pars',asNamespace('sctransform'))(
      raw,x[gs],x,d,'batch',cs,gs,y,bw,eps,mode,
      exclude_poisson=TRUE,fix_slope=TRUE,use_geometric_mean=geo,verbosity=0)
    write.csv(result,file.path(p,'regularized.csv'))
    write.csv(data.frame(gene=gs,outlier=attr(result,'outliers')),file.path(p,'outliers.csv'),row.names=FALSE)
    write.csv(data.frame(gene=gs[!attr(result,'outliers')]),file.path(p,'support.csv'),row.names=FALSE)
    write.csv(data.frame(bandwidth=bw.SJ(x[gs[!attr(result,'outliers')]])*bw),file.path(p,'bandwidth.csv'),row.names=FALSE)
    ''')
    command = [_paths.RSCRIPT, '--vanilla', str(script), str(tmp_path),
               str(geometric), str(eps), mode, str(bw)]
    proc = subprocess.run(command, text=True, capture_output=True, timeout=80)
    (tmp_path/'R.log').write_text(proc.stdout+proc.stderr)
    assert proc.returncode == 0, proc.stderr
    ref = pd.read_csv(tmp_path/'regularized.csv', index_col=0)
    assert ref.index.tolist() == ids.tolist()
    assert ref.columns.tolist() == actual['parameter_names']
    np.testing.assert_array_equal(actual['outliers'], pd.read_csv(tmp_path/'outliers.csv').outlier)
    np.testing.assert_array_equal(actual['support_gene_ids'], pd.read_csv(tmp_path/'support.csv').gene)
    np.testing.assert_array_equal(np.isfinite(actual['parameters']), np.isfinite(ref))
    np.testing.assert_array_equal(np.isnan(actual['parameters']), np.isnan(ref))
    np.testing.assert_allclose(actual['bandwidth'], pd.read_csv(tmp_path/'bandwidth.csv').iloc[0, 0], rtol=1e-10)
    finite = np.isfinite(ref.to_numpy())
    error = float(np.max(abs(actual['parameters'][finite]-ref.to_numpy()[finite])))
    (tmp_path/'comparison.json').write_text(json.dumps(dict(max_abs=error, raw_fit='not used; identical supplied raw',
        support_count=len(support), outlier_count=int(actual['outliers'].sum()), command=command, exit=proc.returncode), indent=2))
    np.testing.assert_allclose(actual['parameters'], ref, rtol=1e-8, atol=1e-10)
    np.testing.assert_array_equal(raw, original); np.testing.assert_array_equal(y, yy)
    pd.testing.assert_frame_equal(obs, oo)


@pytest.mark.parametrize('bad', ['duplicate_gene', 'unknown_gene', 'unknown_cell', 'duplicate_cell',
    'shape', 'raw_shape', 'negative_theta', 'nan_beta', 'bw', 'eps', 'mode', 'fix_intercept',
    'dropped_batch', 'bool_control'])
def test_batch_regularization_preflight(bad):
    from sctidy._kernels.sct_glmgampoi_pipeline import _regularize_batch
    y, obs, design, cells, genes, raw = regularization_fixture(True)
    ids = np.array([f'g{i}' for i in range(y.shape[1])])
    kw = dict(gene_ids=ids, step1_gene_ids=ids[genes], step1_cell_ids=obs.index[cells])
    if bad == 'duplicate_gene': kw['gene_ids'] = ['g0']*len(ids)
    if bad == 'unknown_gene': kw['step1_gene_ids'] = ['absent']
    if bad == 'unknown_cell': kw['step1_cell_ids'] = ['absent']
    if bad == 'duplicate_cell': kw['step1_cell_ids'] = [obs.index[0]]*2
    if bad == 'shape': y = y[:-1]
    if bad == 'raw_shape': raw = raw[:-1]
    if bad == 'negative_theta': raw[0, 0] = -1
    if bad == 'nan_beta': raw[0, 1] = np.nan
    if bad == 'bw': kw['bw_adjust'] = 0
    if bad == 'eps': kw['gmean_eps'] = False
    if bad == 'mode': kw['theta_regularization'] = 'unknown'
    if bad == 'fix_intercept': kw['fix_intercept'] = True
    if bad == 'dropped_batch': kw['step1_cell_ids'] = obs.index[obs.batch == 'B']
    if bad == 'bool_control': kw['exclude_poisson'] = 1
    with patch('sctidy._kernels.sct_glmgampoi_pipeline._outliers', side_effect=AssertionError('smoothing started')) as smooth:
        with pytest.raises(ValueError): _regularize_batch(raw, y, obs, design, **kw)
        smooth.assert_not_called()


def nonreg_fixture(sampled=False, categorical=False, batches=2):
    y, obs = fixture()
    obs.index = [f'cell_{i*7}' for i in range(len(obs))]
    if batches == 3:
        obs['batch'] = pd.Categorical(np.resize(['B', 'A', 'C'], len(obs)), categories=['B', 'A', 'C'])
        # Avoid confounding batch with the original period-three factor.
        obs['group'] = pd.Categorical(np.repeat(['Y', 'X', 'Z'], 16), categories=['Y', 'X', 'Z'])
    obs['w'] = np.random.default_rng(44).normal(size=len(obs))
    latent = ['log_umi', 'group'] if categorical else ['log_umi', 'z']
    terms = ['w', 'group'] if not categorical else ['w', 'z']
    d = _batch_design(obs, latent, 'batch')
    rng = np.random.default_rng(47)
    pars = np.column_stack([np.linspace(2, 8, y.shape[1]), rng.normal(0, .12, (y.shape[1], len(d['coefficient_names'])))])
    pars[:, 1:1+batches] += 1.5
    rows = rng.permutation(len(obs))[:39] if sampled else np.arange(len(obs))
    return sparse.csr_matrix(y[rows]), obs.iloc[rows].copy(), latent, terms, pars


@pytest.mark.parametrize('sampled,categorical,batches', [(False, False, 2), (True, False, 2), (True, True, 3)])
def test_actual_r_batch_nonreg_correct(sampled, categorical, batches, tmp_path):
    from sctidy._kernels.sct_glmgampoi_pipeline import _fit_batch_nonreg, _derive_batch
    c, obs, latent, terms, pars = nonreg_fixture(sampled, categorical, batches)
    ids = [f'gene_{j*11}' for j in range(c.shape[1])]
    original = obs.copy(deep=True); pp = pars.copy(); cc = c.copy()
    fit = _fit_batch_nonreg(c, pars, obs, latent, terms, 'batch', gene_ids=ids)
    d = _batch_design(obs, latent, 'batch'); nd = _batch_design(obs, terms, 'batch')
    offset = pars[:, 1:] @ d['matrix'].T
    np.testing.assert_array_equal(fit['log_mu_offset'], offset)
    mu = np.exp(offset.T + nd['matrix'] @ fit['coefficients'].T)
    np.testing.assert_allclose(nd['matrix'].T @ ((c.toarray()-mu)/(1+mu/pars[:, 0])), 0, atol=2e-6)
    for j, theta in enumerate(pars[:, 0]):
        def objective(b):
            eta = offset[j]+nd['matrix']@b
            return np.sum(c.toarray()[:, j]*eta-(c.toarray()[:, j]+theta)*np.logaddexp(np.log(theta), eta))
        for delta in np.eye(nd['matrix'].shape[1])*.001:
            assert objective(fit['coefficients'][j]) >= objective(fit['coefficients'][j]+delta)-1e-9
            assert objective(fit['coefficients'][j]) >= objective(fit['coefficients'][j]-delta)-1e-9
    pd.DataFrame(c.toarray().T, index=ids, columns=obs.index).to_csv(tmp_path/'counts.csv')
    obs.to_csv(tmp_path/'obs.csv')
    pd.DataFrame(pars, index=ids, columns=['theta']+d['coefficient_names']).to_csv(tmp_path/'pars.csv')
    script = tmp_path/'nonreg-correct.R'
    script.write_text(r'''
    library(sctransform);library(MASS);library(future)
    stopifnot(packageVersion('sctransform')=='0.4.3')
    a<-commandArgs(TRUE);p<-a[1];form<-a[2];nf<-a[3];lv<-strsplit(a[4],',')[[1]]
    d<-read.csv(file.path(p,'obs.csv'),row.names=1,check.names=FALSE)
    d$batch<-factor(d$batch,levels=strsplit(a[5],',')[[1]])
    d$group<-factor(d$group,levels=c('Y','X','Z'))
    y<-as.matrix(read.csv(file.path(p,'counts.csv'),row.names=1,check.names=FALSE))
    pars<-as.matrix(read.csv(file.path(p,'pars.csv'),row.names=1,check.names=FALSE))
    X<-model.matrix(as.formula(form),d);N<-model.matrix(as.formula(nf),d)
    f<-get('get_model_pars_nonreg',asNamespace('sctransform'))
    run<-function(label,fun){
      b<-fun(rownames(y),3,pars,X,y,paste('y',nf),d,0)
      write.csv(b,file.path(p,paste0(label,'nonreg.csv')))
      mu<-exp(pars[,-1,drop=FALSE]%*%t(X)+b%*%t(N))
      r<-get('pearson_residual',asNamespace('sctransform'))(y,mu,pars[,1],min_var=-Inf)
      dev<-get('deviance_residual',asNamespace('sctransform'))(y,mu,pars[,1])
      write.csv(r,file.path(p,paste0(label,'pearson.csv')))
      write.csv(dev,file.path(p,paste0(label,'deviance.csv')))
      x<-list(y=r,cell_attr=d,model_str=paste('y',form),model_pars_fit=pars,arguments=list(latent_var=lv,bin_size=3))
      if(!('group' %in% lv))write.csv(sctransform::correct(x,do_round=FALSE,do_pos=FALSE,verbosity=0),file.path(p,paste0(label,'median.csv')))
      for(asis in c(TRUE,FALSE))for(round in c(TRUE,FALSE))for(pos in c(TRUE,FALSE)){
        out<-tryCatch(sctransform::correct(x,as_is=asis,do_round=round,do_pos=pos,scale_factor=500,verbosity=0),error=function(e)e)
        name<-paste0(label,asis,'-',round,'-',pos)
        if(inherits(out,'error'))writeLines(conditionMessage(out),file.path(p,paste0(name,'.error'))) else write.csv(out,file.path(p,paste0(name,'.csv')))
      }
    }
    run('default-',f)
    e<-new.env(parent=environment(f));e$glm<-function(...)do.call(stats::glm,c(list(...),list(control=glm.control(epsilon=1e-12,maxit=200))))
    environment(f)<-e;run('tight-',f)
    ''')
    command = [_paths.RSCRIPT, '--vanilla', str(script), str(tmp_path), d['formula'], nd['formula'], ','.join(latent), ','.join(obs.batch.cat.categories)]
    proc = subprocess.run(command, capture_output=True, text=True, timeout=80)
    (tmp_path/'R.log').write_text(proc.stdout+proc.stderr)
    assert proc.returncode == 0, proc.stderr
    evidence = dict(command=command, exit=proc.returncode, comparisons={})
    for label in ['default-', 'tight-']:
        ref = pd.read_csv(tmp_path/(label+'nonreg.csv'), index_col=0)
        assert ref.index.tolist() == ids and ref.columns.tolist() == fit['coefficient_names']
        evidence['comparisons'][label] = float(np.max(abs(ref.to_numpy()-fit['coefficients'])))
        np.testing.assert_allclose(fit['coefficients'], ref, rtol=5e-4, atol=2e-5)
        if not categorical:
            median_output = _derive_batch(c, pars, obs, latent, 'batch', gene_ids=ids,
                nonreg_var=terms, nonreg_coefficients=ref.to_numpy(), do_round=False, do_pos=False)
            np.testing.assert_allclose(median_output['corrected'].T, pd.read_csv(tmp_path/(label+'median.csv'), index_col=0), rtol=1e-10, atol=1e-10)
            # Median of the metadata is not median of each sparse interaction.
            expected = _batch_design(obs.assign(log_umi=obs.log_umi.median(), z=obs.z.median()), latent, 'batch', _check_rank=False)
            np.testing.assert_array_equal(median_output['correction_design']['matrix'], expected['matrix'])
            assert not np.allclose(expected['matrix'], np.median(d['matrix'], axis=0))
        # Isolate arithmetic from the source optimizer stopping convention.
        for residual_type in ['pearson', 'deviance']:
            actual = _derive_batch(c, pars, obs, latent, 'batch', gene_ids=ids, nonreg_var=terms,
                nonreg_coefficients=ref.to_numpy(), residual_type=residual_type, return_corrected_umi=False)
            np.testing.assert_allclose(actual['residual'].T, pd.read_csv(tmp_path/(label+residual_type+'.csv'), index_col=0), rtol=1e-10, atol=1e-10)
        for asis in [True, False]:
            for rounding in [True, False]:
                for positive in [True, False]:
                    name = f'{label}{str(asis).upper()}-{str(rounding).upper()}-{str(positive).upper()}'
                    kw = dict(gene_ids=ids, nonreg_var=terms, nonreg_coefficients=ref.to_numpy(), as_is=asis,
                              do_round=rounding, do_pos=positive, scale_factor=500)
                    if categorical and not asis:
                        assert 'not numeric' in (tmp_path/(name+'.error')).read_text()
                        with pytest.raises(ValueError, match='numeric'): _derive_batch(c, pars, obs, latent, 'batch', **kw)
                    else:
                        actual = _derive_batch(c, pars, obs, latent, 'batch', **kw)
                        np.testing.assert_allclose(actual['corrected'].T, pd.read_csv(tmp_path/(name+'.csv'), index_col=0), rtol=1e-10, atol=1e-10)
                        target = actual['correction_design']['matrix']
                        np.testing.assert_array_equal(target[:, :batches], d['matrix'][:, :batches])
                        if not asis:
                            for k, level in enumerate(obs.batch.cat.categories):
                                np.testing.assert_allclose(target[:, batches+k], (obs.batch == level).to_numpy()*np.log10(500))
    (tmp_path/'comparison.json').write_text(json.dumps(evidence, indent=2))
    pd.testing.assert_frame_equal(obs, original); np.testing.assert_array_equal(pars, pp)
    np.testing.assert_array_equal(c.toarray(), cc.toarray())


def test_batch_nonreg_poisson_isolation_schema(tmp_path):
    import anndata as ad
    from sctidy._kernels.sct_glmgampoi_pipeline import _fit_batch_nonreg, _derive_batch
    c, obs, latent, terms, pars = nonreg_fixture()
    pars[2, 0] = np.inf
    ids = [f'g{i}' for i in range(c.shape[1])]
    def run(rows):
        return _fit_batch_nonreg(c[rows], pars, obs.iloc[rows], latent, terms, 'batch', gene_ids=ids)
    rows = np.arange(24)
    fit = run(rows)
    nd = fit['design']['matrix']; offset = fit['log_mu_offset']
    mu = np.exp(offset[2]+nd@fit['coefficients'][2])
    np.testing.assert_allclose(nd.T@(c[rows, 2].toarray().ravel()-mu), 0, atol=2e-6)
    assert fit['diagnostics']['fit_status'][2] == 'poisson_supplied'
    # No other library's counts/metadata may affect this explicit library call.
    c[24:] = c[24:]*3
    obs.loc[obs.index[24:], 'w'] += 7
    np.testing.assert_array_equal(fit['coefficients'], run(rows)['coefficients'])
    outputs = _derive_batch(c[rows], pars, obs.iloc[rows], latent, 'batch', gene_ids=ids,
                           nonreg_var=terms, nonreg_coefficients=fit['coefficients'])
    dev = _derive_batch(c[rows], pars, obs.iloc[rows], latent, 'batch', gene_ids=ids,
                       nonreg_var=terms, nonreg_coefficients=fit['coefficients'],
                       residual_type='deviance', return_corrected_umi=False)
    from scipy.special import xlogy
    y = c[rows, 2].toarray().ravel()
    expected = np.sign(y-mu)*np.sqrt(np.maximum(2*(xlogy(y, y/mu)-(y-mu)), 0))
    np.testing.assert_allclose(dev['residual'][:, 2], expected, atol=1e-12)
    assert np.isfinite(outputs['corrected']).all()
    a = ad.AnnData(c[rows], obs=obs.iloc[rows].copy())
    a.uns['private_batch_nonreg'] = fit
    a.uns['private_batch_outputs'] = outputs
    a.write_h5ad(tmp_path/'private.h5ad')
    restored = ad.read_h5ad(tmp_path/'private.h5ad')
    np.testing.assert_array_equal(restored.uns['private_batch_nonreg']['coefficients'], fit['coefficients'])
    np.testing.assert_array_equal(restored.uns['private_batch_outputs']['residual'], outputs['residual'])
    np.testing.assert_array_equal(restored.uns['private_batch_nonreg']['cell_ids'], obs.index[rows])


@pytest.mark.parametrize('bad', ['rank', 'missing', 'ids', 'shape', 'theta', 'smooth', 'count', 'nonreg', 'scale', 'floor', 'flag'])
def test_batch_nonreg_output_preflight(bad):
    from sctidy._kernels.sct_glmgampoi_pipeline import _fit_batch_nonreg, _derive_batch
    c, obs, latent, terms, pars = nonreg_fixture()
    kw = dict(gene_ids=[f'g{i}' for i in range(c.shape[1])])
    if bad == 'rank': obs['w'] = 1.
    if bad == 'missing': obs.loc[obs.index[0], 'batch'] = np.nan
    if bad == 'ids': kw['gene_ids'] = ['g']*c.shape[1]
    if bad == 'shape': pars = pars[:-1]
    if bad == 'theta': pars[0, 0] = -1
    if bad == 'smooth': pars[0, 1] = np.nan
    if bad == 'count': c.data[0] = -1
    with patch('sctidy._kernels.sct_glmgampoi_model.fit_glmgampoi', side_effect=AssertionError('fit started')) as fitter:
        if bad in ['rank', 'missing', 'ids', 'shape', 'theta', 'smooth', 'count']:
            with pytest.raises(ValueError): _fit_batch_nonreg(c, pars, obs, latent, terms, 'batch', **kw)
        else:
            if bad == 'nonreg': kw.update(nonreg_var=terms, nonreg_coefficients=np.zeros((1, 1)))
            if bad == 'scale': kw['scale_factor'] = -1
            if bad == 'floor': kw['min_variance'] = 'bad'
            if bad == 'flag': kw['as_is'] = 1
            with pytest.raises(ValueError): _derive_batch(c, pars, obs, latent, 'batch', **kw)
        fitter.assert_not_called()
