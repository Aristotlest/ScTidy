"""Portable synthetic public SCT compositions; R is an oracle, never a backend."""
from tests import _paths
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from anndata import AnnData
from scipy import sparse
from sctidy.spatial import sct


CASES = ('factor_given', 'sampled_given', 'factor_glm')


def fixture():
    rng = np.random.default_rng(1783)
    n, p = 48, 32
    means = np.exp(rng.uniform(.5, 4, p))
    y = rng.negative_binomial(3, 3/(3+means*rng.lognormal(0, .3, (n, p))))+1
    obs = pd.DataFrame({'z': rng.normal(size=n), 'w': rng.normal(size=n)},
                       index=[f'cell_{j*7}' for j in range(n)])
    obs['batch'] = pd.Categorical(np.resize(['B', 'A'], n), categories=['B', 'A'])
    obs['group'] = pd.Categorical(np.resize(['Y', 'Y', 'X', 'X'], n),
                                  categories=['Y', 'X'], ordered=True)
    obs['nuisance'] = pd.Categorical(np.resize(['N']*4+['M']*4, n), categories=['N', 'M'])
    a = AnnData(sparse.csr_matrix(y), obs=obs)
    a.var_names = [f'g{j*11}' for j in range(p)]
    a.layers['counts'] = a.X.copy()
    a.raw = a.copy()
    a.obsm['spatial'] = rng.normal(size=(n, 2))
    a.uns['original'] = {'value': np.array([3, 7])}
    return a


def options(a, case):
    sampled = case == 'sampled_given'
    opts = dict(source='layer:counts', library_column=None, covariates=[], random_seed=19,
                min_cells=1, batch_column='batch', exclude_poisson=False,
                predictors=['z'] if sampled else ['group', 'z'],
                nonreg_predictors=['w'] if sampled else ['nuisance'],
                n_cells=36 if sampled else None, n_genes=24 if sampled else None,
                as_is=not sampled)
    if sampled:
        opts.update(min_variance='model_mean', scale_factor=500, do_round=False, do_pos=True)
    if case != 'factor_glm':
        theta = np.linspace(2, 8, a.n_vars)
        theta[0] = np.inf
        opts['theta_given'] = pd.Series(theta, index=a.var_names)
    return opts


def run(a, case, **extra):
    opts = options(a, case)
    opts.update(extra)
    fn = sct.sctransform_glmgampoi if case == 'factor_glm' else sct.sctransform_nb_theta_given
    return fn(a, **opts)


def metadata(out, case):
    return out.uns['sct_glmgampoi' if case == 'factor_glm' else 'sct_nb_theta_given']


def matrix(obs, terms, depth):
    """Independent explicit source treatment coding, without production helpers."""
    indicators = [(obs.batch == b).to_numpy(float) for b in ['B', 'A']]
    values, names = indicators.copy(), ['batchB', 'batchA']
    for term in terms:
        columns = ([(term+level, (obs[term] == level).to_numpy(float))
                    for level in list(obs[term].cat.categories)[1:]]
                   if isinstance(obs[term].dtype, pd.CategoricalDtype)
                   else [(term, depth if term == 'log_umi' else obs[term].to_numpy(float))])
        for level, indicator in zip(['B', 'A'], indicators):
            for name, value in columns:
                values.append(indicator*value)
                names.append(name+':batch'+level)
    return np.column_stack(values), names


def reconstruct(a, out, case):
    opts = options(a, case)
    m = metadata(out, case)
    d = m['diagnostics']['pooled']
    pars = m['models']['pooled'][:, :-2]
    obs = a.obs.copy()
    depth = np.log10(np.asarray(a.layers['counts'].sum(1)).ravel())
    obs['log_umi'] = depth
    x, names = matrix(obs, ['log_umi']+opts['predictors'], depth)
    nd, nn = matrix(obs, opts['nonreg_predictors'], depth)
    assert list(m['coefficient_names']) == names
    assert list(d['nonreg_coefficient_names']) == nn
    theta, beta = pars[:, 0], pars[:, 1:]
    mu = np.exp(x@beta.T+nd@d['nonreg_coefficients'].T)
    y = a.layers['counts'].toarray()
    floor = mu.mean(0) if case == 'sampled_given' else (np.median(y[y > 0])/5)**2
    residual = (y-mu)/np.sqrt(np.maximum(mu+mu**2/theta, floor))
    target_obs = obs.copy(deep=True)
    if not opts['as_is']:
        for term in ['log_umi']+opts['predictors']:
            target_obs[term] = np.median(target_obs[term])
    if opts.get('scale_factor'):
        target_obs['log_umi'] = np.log10(opts['scale_factor'])
    tx, _ = matrix(target_obs, ['log_umi']+opts['predictors'], target_obs.log_umi.to_numpy())
    target = np.exp(tx@beta.T)  # Nonreg intentionally excluded, including intercepts.
    unrounded = target+residual*np.sqrt(target+target**2/theta)
    corrected = np.rint(unrounded) if opts.get('do_round', True) else unrounded
    if opts.get('do_pos', True):
        corrected = np.maximum(corrected, 0)
    clipped = np.clip(residual, -np.sqrt(a.n_obs/30), np.sqrt(a.n_obs/30))
    centered = clipped-clipped.mean(0)
    np.testing.assert_allclose(out.layers['sct_corrected'].toarray(), corrected, rtol=1e-12, atol=1e-10)
    np.testing.assert_allclose(out.layers['sct_residuals'], centered, rtol=1e-12, atol=1e-10)
    score = nd.T@((y-mu)/(1+mu/theta))
    assert np.max(abs(score)) <= 2e-4
    sel = d['sampling']
    cs = a.obs_names.get_indexer(sel['selected_cell_ids'])
    gs = a.var_names.get_indexer(sel['selected_gene_ids'])
    if case != 'factor_glm':
        raw = d['raw_parameters']
        np.testing.assert_array_equal(raw[:, 0], opts['theta_given'].iloc[gs])
        raw_mu = np.exp(x[cs]@raw[:, 1:].T)
        assert np.max(abs(x[cs].T@((y[cs][:, gs]-raw_mu)/(1+raw_mu/raw[:, 0])))) <= 2e-4
    return dict(mu=mu, residual=residual, clipped=centered, corrected=corrected,
                floor=np.broadcast_to(floor, (a.n_vars,)), unrounded=unrounded)


def unchanged(a, before):
    for key in ['X', 'raw']:
        x = a.raw.X if key == 'raw' else a.X
        y = before.raw.X if key == 'raw' else before.X
        np.testing.assert_array_equal(x.toarray(), y.toarray())
    np.testing.assert_array_equal(a.layers['counts'].toarray(), before.layers['counts'].toarray())
    pd.testing.assert_frame_equal(a.obs, before.obs)
    pd.testing.assert_frame_equal(a.var, before.var)
    np.testing.assert_array_equal(a.obsm['spatial'], before.obsm['spatial'])
    np.testing.assert_array_equal(a.uns['original']['value'], before.uns['original']['value'])
    assert list(a.layers) == list(before.layers)
    assert list(a.uns) == list(before.uns)


@pytest.mark.parametrize('case', CASES)
def test_composition(case, tmp_path):
    a = fixture()
    before = a.copy()
    out = run(a, case)
    assert out is not a
    unchanged(a, before)
    for name in ['X', 'counts']:
        x = out.X if name == 'X' else out.layers[name]
        np.testing.assert_array_equal(x.toarray(), before.layers['counts'].toarray())
    np.testing.assert_array_equal(out.raw.X.toarray(), before.raw.X.toarray())
    pd.testing.assert_frame_equal(out.obs, before.obs)
    pd.testing.assert_frame_equal(out.var, before.var)
    evidence = reconstruct(a, out, case)
    # Store all stages for inspectable bounded evidence, never external dependencies.
    m = metadata(out, case)
    d = m['diagnostics']['pooled']
    np.savez(tmp_path/'native.npz', raw=d['raw_parameters'], regularized=m['models']['pooled'],
             nonreg=d['nonreg_coefficients'], **evidence)
    source_oracle(a, out, case, evidence, tmp_path)


def comparison(actual, ref, *, rounded=False):
    actual, ref = np.asarray(actual), np.asarray(ref)
    masks = all(np.array_equal(f(actual), f(ref)) for f in [np.isnan, np.isposinf, np.isneginf])
    finite = np.isfinite(actual) & np.isfinite(ref)
    delta = abs(actual[finite]-ref[finite])
    return dict(masks_equal=masks, max_abs=float(delta.max(initial=0)),
                rms=float(np.sqrt(np.mean(delta**2))) if delta.size else 0.,
                passed=bool(masks and np.allclose(actual, ref, rtol=0 if rounded else 5e-4,
                                                atol=1 if rounded else 2e-5, equal_nan=True)))


def source_oracle(a, out, case, stages, path):
    m = metadata(out, case)
    d = m['diagnostics']['pooled']
    pd.DataFrame(a.layers['counts'].toarray().T, index=a.var_names, columns=a.obs_names).to_csv(path/'counts.csv')
    attrs = a.obs.copy()
    attrs['log_umi'] = np.log10(np.asarray(a.layers['counts'].sum(1)).ravel())
    attrs.to_csv(path/'obs.csv')
    sel = d['sampling']
    for axis, key in [('cells', 'selected_cell_ids'), ('genes', 'selected_gene_ids')]:
        pd.Series(sel[key]).to_csv(path/(axis+'.csv'), index=False, header=False)
    script = path/'source.R'
    script.write_text(R_ORACLE)
    command = [_paths.RSCRIPT, '--vanilla', str(script), str(path), case]
    proc = subprocess.run(command, capture_output=True, text=True, timeout=120)
    (path/'R.log').write_text(proc.stdout+proc.stderr)
    (path/'command.json').write_text(json.dumps(dict(command=command, exit=proc.returncode)))
    assert proc.returncode == 0, proc.stderr
    actuals = dict(raw=d['raw_parameters'], regularized=m['models']['pooled'][:, :-2],
                   nonreg=d['nonreg_coefficients'], **{k: stages[k] for k in ['mu', 'residual', 'clipped', 'corrected']})
    evidence = {}
    for label in ['default', 'tight']+(['orthogonal-tight'] if case == 'factor_glm' else []):
        evidence[label] = {}
        for stage, actual in actuals.items():
            ref = pd.read_csv(path/f'{label}-{stage}.csv', index_col=0)
            if stage == 'raw':
                ref = ref.loc[d['raw_gene_ids']]
            elif stage in ('regularized', 'nonreg'):
                ref = ref.loc[a.var_names]
            else:
                ref = ref.loc[a.var_names, a.obs_names].T
            if stage == 'raw':
                assert ref.columns.tolist() == ['theta']+list(d['coefficient_names'])
            if stage == 'nonreg':
                assert ref.columns.tolist() == list(d['nonreg_coefficient_names'])
            evidence[label][stage] = comparison(actual, ref, rounded=stage == 'corrected' and case != 'sampled_given')
    (path/'comparison.json').write_text(json.dumps(evidence, indent=2))
    if case == 'sampled_given':
        probabilities = pd.read_csv(path/'probabilities.csv', index_col=0).iloc[:, 0]
        np.testing.assert_allclose(d['sampling']['density_probabilities'], probabilities,
                                   rtol=1e-12, atol=1e-14)
    target = 'orthogonal-tight' if case == 'factor_glm' else 'tight'
    assert all(v['passed'] for v in evidence[target].values()), evidence


R_ORACLE = r'''
library(sctransform);library(glmGamPoi);library(Matrix)
stopifnot(packageVersion('sctransform')=='0.4.3',packageVersion('glmGamPoi')=='1.26.0')
a<-commandArgs(TRUE);p<-a[1];sampled<-a[2]=='sampled_given';estimated<-a[2]=='factor_glm'
ns<-asNamespace('sctransform')
y<-as.matrix(read.csv(file.path(p,'counts.csv'),row.names=1,check.names=FALSE))
d<-read.csv(file.path(p,'obs.csv'),row.names=1,check.names=FALSE)
d$batch<-factor(d$batch,levels=c('B','A'))
d$group<-ordered(d$group,levels=c('Y','X'));contrasts(d$group)<-contr.treatment(levels(d$group))
d$nuisance<-factor(d$nuisance,levels=c('N','M'));contrasts(d$nuisance)<-contr.treatment(levels(d$nuisance))
cs<-scan(file.path(p,'cells.csv'),what='',quiet=TRUE);gs<-scan(file.path(p,'genes.csv'),what='',quiet=TRUE)
lv<-if(sampled)c('log_umi','z') else c('log_umi','group','z')
nr<-if(sampled)'w' else 'nuisance'
form<-paste0('y ~ (',paste(lv,collapse=' + '),') : batch + batch + 0')
nform<-paste0('y ~ (',nr,') : batch + batch + 0')
X<-model.matrix(as.formula(sub('y','',form)),d);N<-model.matrix(as.formula(sub('y','',nform)),d)
gm<-log10(get('row_gmean',ns)(y));th<-setNames(seq(2,8,length.out=nrow(y)),rownames(y));th[1]<-Inf
if(sampled){
 de<-density(gm,bw='nrd',adjust=1,n=512)
 pr<-1/(approx(de$x,de$y,xout=gm)$y+.Machine$double.eps)
 write.csv(setNames(pr/sum(pr),rownames(y)),file.path(p,'probabilities.csv'))
}
run<-function(label,orth=FALSE){
 if(orth){
   qrX<-qr(X[cs,,drop=FALSE]);Q<-qr.Q(qrX);R<-qr.R(qrX)
   fit<-glm_gp(y[gs,cs],design=Q,size_factors=FALSE)
   beta<-t(solve(R,t(fit$Beta)));colnames(beta)<-colnames(X)
   raw<-cbind(theta=pmin(1/fit$overdispersions,rowMeans(fit$Mu)/1e-4),beta);rownames(raw)<-gs
 }else raw<-get('get_model_pars',ns)(gs,500,y,form,cs,if(estimated)'glmGamPoi' else 'nb_theta_given',d[cs,,drop=FALSE],th,'theta.ml',FALSE,FALSE,FALSE,TRUE,FALSE,0)
 raw[,1]<-pmax(raw[,1],1e-7)
 pars<-get('reg_model_pars',ns)(raw,gm[gs],gm,d,'batch',cs,gs,y,3,1,'od_factor',rowMeans(y),apply(y,1,var),FALSE,FALSE,FALSE,TRUE,FALSE,0)
 nb<-get('get_model_pars_nonreg',ns)(rownames(y),500,pars,X,y,nform,d,0)
 mu<-exp(pars[,-1,drop=FALSE]%*%t(X)+nb%*%t(N))
 floor<-if(sampled)rowMeans(mu) else (median(y[y>0])/5)^2
 r<-if(sampled)get('pearson_residual2',ns)(y,mu,pars[,1],min_vars=floor) else get('pearson_residual',ns)(y,mu,pars[,1],min_var=floor)
 xx<-list(y=r,cell_attr=d,model_str=form,model_pars_fit=pars,arguments=list(latent_var=lv,bin_size=500))
 co<-sctransform::correct(xx,as_is=!sampled,scale_factor=if(sampled)500 else NA,do_round=!sampled,do_pos=TRUE,verbosity=0)
 clipped<-r;clipped[]<-pmax(-sqrt(ncol(y)/30),pmin(sqrt(ncol(y)/30),r));clipped<-clipped-rowMeans(clipped)
 for(n in c('raw','regularized','nonreg','mu','residual','clipped','corrected')){
   v<-switch(n,raw=raw,regularized=pars,nonreg=nb,mu=mu,residual=r,clipped=clipped,corrected=co)
   write.csv(v,file.path(p,paste0(label,'-',n,'.csv')))
 }
}
run('default')
for(name in c('fit_nb_theta_given','get_model_pars_nonreg')){
 f<-get(name,ns);e<-new.env(parent=environment(f))
 e$glm<-function(...)do.call(stats::glm,c(list(...),list(control=glm.control(epsilon=1e-12,maxit=200))))
 environment(f)<-e;unlockBinding(name,ns);assign(name,f,ns);lockBinding(name,ns)
}
if(estimated){
 gn<-asNamespace('glmGamPoi');f<-get('fitBeta_fisher_scoring',gn);unlockBinding('fitBeta_fisher_scoring',gn)
 assign('fitBeta_fisher_scoring',function(Y,model_matrix,exp_offset_matrix,thetas,beta_matSEXP,ridge_penalty_nl,tolerance,max_rel_mu_change,max_iter,...)f(Y,model_matrix,exp_offset_matrix,thetas,beta_matSEXP,ridge_penalty_nl,1e-14,max_rel_mu_change,max_iter,...),gn);lockBinding('fitBeta_fisher_scoring',gn)
}
run('tight');if(estimated)run('orthogonal-tight',TRUE)
'''


def test_sampled_axes_rng_and_dense(tmp_path):
    from sctidy._kernels.sct_sampling import _select, _library_rng
    a = fixture()
    np.random.seed(713)
    state = np.random.get_state()
    out = run(a, 'sampled_given')
    np.testing.assert_array_equal(state[1], np.random.get_state()[1])
    sel = _select(a.layers['counts'], 1, 36, 24, _library_rng(19, 'pooled'),
                  do_regularize=True, exclude_poisson=False)
    d = metadata(out, 'sampled_given')['diagnostics']['pooled']
    np.testing.assert_array_equal(d['sampling']['selected_cell_ids'], a.obs_names[sel['cells']])
    np.testing.assert_array_equal(d['sampling']['selected_gene_ids'], a.var_names[sel['genes']])
    assert len(sel['cells']) == 36 and len(sel['genes']) == 24
    full_abundance = np.expm1(np.log1p(a.layers['counts'].toarray()).mean(0))
    np.testing.assert_allclose(d['sampling']['gene_abundance'], full_abundance, rtol=1e-12)
    dense = a.copy()
    dense.layers['counts'] = dense.layers['counts'].toarray()
    other = run(dense, 'sampled_given')
    for layer in ['sct_residuals', 'sct_corrected']:
        x, y = out.layers[layer], other.layers[layer]
        if sparse.issparse(x):
            x, y = x.toarray(), y.toarray()
        np.testing.assert_allclose(x, y, rtol=1e-9, atol=1e-8)


def test_full_axis_permutation_and_theta_keys():
    a = fixture()
    out = run(a, 'factor_given')
    perm = a[np.arange(a.n_obs)[::-1], np.arange(a.n_vars)[::-1]].copy()
    theta = options(a, 'factor_given')['theta_given']
    other = run(perm, 'factor_given', theta_given=theta)
    for layer in ['sct_residuals', 'sct_corrected']:
        x, y = out.layers[layer], other.layers[layer][::-1, ::-1]
        if sparse.issparse(x):
            x, y = x.toarray(), y.toarray()
        np.testing.assert_allclose(x, y, rtol=1e-9, atol=1e-8)
    with pytest.raises(ValueError, match='exact source gene keys'):
        run(a, 'factor_given', theta_given=theta.iloc[:-1])


@pytest.mark.parametrize('bad', ['median_factor', 'fix_intercept', 'fix_slope', 'sample_batch', 'sample_factor'])
def test_rejected_before_fit(bad, monkeypatch):
    from sctidy._kernels import sct_glmgampoi_pipeline as pipe
    from sctidy._kernels.sct_sampling import _select, _library_rng
    a = fixture()
    extra = {}
    if bad == 'median_factor':
        extra['as_is'] = False
    elif bad.startswith('fix_'):
        extra[bad] = True
    else:
        # A full-rank full design with a rare level; actual uniform sampling
        # must reject losing it, not silently drop it or enlarge the budget.
        term = 'batch' if bad == 'sample_batch' else 'group'
        levels = ['B', 'A'] if term == 'batch' else ['Y', 'X']
        a.obs[term] = pd.Categorical([levels[0]]*40+[levels[1]]*8, categories=levels)
        for seed in range(2000):
            selected = _select(a.layers['counts'], 1, 12, 24, _library_rng(seed, 'pooled'),
                               do_regularize=True, exclude_poisson=False)
            if not (a.obs.iloc[selected['cells']][term] == levels[1]).any():
                extra.update(random_seed=seed, n_cells=12, n_genes=24)
                break
        assert extra, 'bounded seed search did not find missing level'
        attrs = a.obs.copy()
        attrs['log_umi'] = np.log10(np.asarray(a.layers['counts'].sum(1)).ravel())
        sct._batch_design(attrs, ['log_umi', 'group', 'z'], 'batch')
    def forbidden(*args, **kwargs):
        pytest.fail('raw fitting started before composition preflight')
    monkeypatch.setattr(pipe, '_fit_batch_raw', forbidden)
    with pytest.raises(ValueError):
        run(a, 'factor_given', **extra)
