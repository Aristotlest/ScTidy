"""Bounded synthetic public fixed-offset SCT tests; R is oracle only."""
from tests import _paths
import os
from pathlib import Path
import subprocess
import tempfile
from unittest.mock import patch

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from sctidy.spatial.sct import sctransform_glmgampoi_offset
from sctidy._kernels.sct_glmgampoi_pipeline import _fit_library
from tests import r_oracle_switch


def fixture():
    rng = np.random.default_rng(812)
    mu = np.exp(np.linspace(-.6, .6, 16))[:, None]*np.geomspace(1, 35, 20)
    a = ad.AnnData(sparse.csr_matrix(rng.negative_binomial(2, 2/(2+mu))))
    a.layers['counts'] = a.X.copy(); a.raw = a.copy()
    a.obs['cov'] = np.linspace(-1, 1, 16)**2
    a.obsm['spatial'] = rng.normal(size=(16, 2))
    a.uns['nested'] = {'items': [1, 2]}
    return a


def run(a, **kw):
    options = dict(source='X', library_column=None, covariates=[], random_seed=812)
    options.update(kw)
    return sctransform_glmgampoi_offset(a, **options)


@pytest.fixture(scope='module')
def fitted():
    a = fixture()
    return a, run(a)


def test_arithmetic_before_after_and_nonmutation(fitted):
    a, out = fitted
    meta = out.uns['sct_glmgampoi_offset']; pars = meta['models']['pooled']
    diag = meta['diagnostics']['pooled']; counts = a.X.toarray()
    theta, beta = pars[:, 0], pars[:, 1]
    mu = counts.sum(1)[:, None]*np.exp(beta)
    floor = (np.median(counts[counts > 0])/5)**2
    r = (counts-mu)/np.sqrt(np.maximum(mu+mu**2/theta, floor))
    target = np.exp(np.median(np.log(counts.sum(1))))
    mu0 = target*np.exp(beta)
    corrected = np.maximum(0, np.rint(mu0+r*np.sqrt(mu0+mu0**2/theta)))
    np.testing.assert_array_equal(corrected, out.layers['sct_corrected'].toarray())
    clipped = np.clip(r, -np.sqrt(16/30), np.sqrt(16/30))
    np.testing.assert_allclose(clipped-clipped.mean(0), out.layers['sct_residuals'], atol=1e-14)
    np.testing.assert_array_equal(a.X.toarray(), fixture().X.toarray())
    np.testing.assert_array_equal(out.layers['counts'].toarray(), a.layers['counts'].toarray())
    np.testing.assert_array_equal(out.raw.X.toarray(), a.raw.X.toarray())
    np.testing.assert_array_equal(out.obsm['spatial'], a.obsm['spatial'])
    pd.testing.assert_frame_equal(a.obs, out.obs); pd.testing.assert_frame_equal(a.var, out.var)
    assert 'sct_residuals' not in a.layers
    assert diag['gene']['regularization_support'].sum() >= 5
    assert np.isfinite(diag['gene']['raw_alpha']).sum() >= 5
    assert 'mu' not in diag['gene']
    out.uns['nested']['items'][0] = 99
    assert a.uns['nested']['items'][0] == 1


def test_serialization(fitted):
    a, out = fitted
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)/'sct.h5ad'
        out.write_h5ad(path)
        restored = ad.read_h5ad(path)
        np.testing.assert_allclose(restored.layers['sct_residuals'], out.layers['sct_residuals'])
        np.testing.assert_array_equal(restored.layers['sct_corrected'].toarray(), out.layers['sct_corrected'].toarray())
        assert 'mu' not in restored.uns['sct_glmgampoi_offset']['diagnostics']['pooled']['gene']


def _r_on_input(b, root):
    """Live pinned R (R_ORACLE below) on the AnnData ``b`` as given (same cell/gene order)."""
    root.mkdir(parents=True, exist_ok=True)
    np.savetxt(root/'counts.csv', b.X.toarray(), delimiter=',', fmt='%d')
    np.savetxt(root/'cov.csv', b.obs['cov'], delimiter=',')
    (root/'oracle.R').write_text(R_ORACLE)
    proc = subprocess.run([_paths.RSCRIPT, '--vanilla', str(root/'oracle.R'), str(root)],
                          capture_output=True, text=True, timeout=300)
    assert proc.returncode == 0, proc.stderr
    read = lambda name: pd.read_csv(root/(name+'.csv'), index_col=0)
    return read('post').to_numpy(), read('regularized'), read('corrected').to_numpy()


def test_libraries_permutations_covariates(fitted, tmp_path):
    a, expected = fitted
    # Identical library A, genuinely different B; joint equals separate fits.
    b = fixture(); b.X = sparse.csr_matrix(b.X.toarray()[:, ::-1])
    joint = ad.concat([a, b], label='lib', keys=['A', 'B'], index_unique='-')
    both = run(joint, library_column='lib', covariates=['cov'])
    for label, part in [('A', a), ('B', b)]:
        one = run(part, covariates=['cov']); rows = (joint.obs['lib'] == label).to_numpy()
        np.testing.assert_allclose(both.layers['sct_residuals'][rows], one.layers['sct_residuals'], atol=1e-12)
        np.testing.assert_array_equal(both.layers['sct_corrected'][rows].toarray(), one.layers['sct_corrected'].toarray())
    order = np.random.default_rng(71).permutation(a.n_obs)
    genes = np.arange(a.n_vars)[::-1]
    perm = run(a[order, genes].copy())
    # glmGamPoi itself is cell-order dependent (R overdispersion shift 1.38e-7; fix2/probe/perm).
    np.testing.assert_array_equal(perm.layers['sct_corrected'][np.argsort(order)][:, ::-1].toarray(), expected.layers['sct_corrected'].toarray())
    if r_oracle_switch.opt_in('SCT_RUN_R_ORACLE'):
        post, reg, corrected = _r_on_input(a[order, genes].copy(), tmp_path/'perm')
        ids = [int(name[1:])-1 for name in reg.index]
        pars = perm.uns['sct_glmgampoi_offset']['models']['pooled'][ids, :3]
        np.testing.assert_allclose(pars, reg.to_numpy(), rtol=1e-10, atol=0)
        np.testing.assert_allclose(perm.layers['sct_residuals'], post, rtol=0, atol=1e-10)
        np.testing.assert_array_equal(perm.layers['sct_corrected'].toarray(), corrected)
    cov = run(a, covariates=['cov'])
    design = np.column_stack([np.ones(a.n_obs), a.obs['cov']])
    assert np.max(abs(design.T @ cov.layers['sct_residuals'])) < 1e-11
    np.testing.assert_array_equal(cov.layers['sct_corrected'].toarray(), expected.layers['sct_corrected'].toarray())


def test_zero_poisson_ineligible_and_failure():
    a = fixture(); counts = a.X.toarray(); counts[:, 0] = 0; counts[:, 1] = 1
    counts[:, 2] = 0; counts[0, 2] = 3; a.X = sparse.csr_matrix(counts)
    out = run(a); diag = out.uns['sct_glmgampoi_offset']['diagnostics']['pooled']['gene']
    assert diag['fit_status'][0] == 'all_zero_ineligible'
    assert diag['fit_status'][2] == 'ineligible'
    assert diag['fit_status'][1] == 'poisson_replacement'
    assert np.isnan(out.layers['sct_residuals'][:, [0, 2]]).all()
    assert out.layers['sct_corrected'][:, [0, 2]].nnz == 0
    assert np.isposinf(out.uns['sct_glmgampoi_offset']['models']['pooled'][1, 0])
    assert np.isfinite(out.layers['sct_residuals'][:, 1]).all()
    from sctidy._kernels import sct_glmgampoi_pipeline as pipe
    original = pipe._fit_depth_offset_model
    def fail(*args, **kw):
        result = original(*args, **kw)
        result['diagnostics'][0]['status'] = 'dispersion_failure'
        return result
    with patch.object(pipe, '_fit_depth_offset_model', side_effect=fail):
        with pytest.raises(ValueError, match='dispersion_failure; no fallback'):
            run(fixture())
    assert 'sct_residuals' not in a.layers


def test_original_depth_moment_and_poisson_boundary_kernel():
    from sctidy._kernels import sct_glmgampoi_pipeline as pipe
    counts = sparse.csr_matrix([[0, 2, 6, 1, 8, 3]])
    depth = np.array([100., 200., 400., 250., 500., 150.])
    # Keep the dispersion stage (glmGamPoi 1.26.0 port) out of this independent scale check.
    fake = dict(alpha=0., status='poisson_boundary', converged=False,
                boundary='poisson_boundary', search_domain=(0., 1e-16, 1e16))
    with patch.object(pipe, '_glmgampoi_dispersion', return_value=fake):
        result = pipe._fit_depth_offset_model(counts, np.log(depth))
    expected = max(0., (np.var(counts.toarray(), ddof=1)-counts.mean()/depth.mean())/float(counts.mean())**2)
    assert result['diagnostics'][0]['initial_alpha'] == pytest.approx(expected)
    assert result['diagnostics'][0]['status'] == 'poisson_boundary'
    assert not result['diagnostics'][0]['converged']
    assert result['alpha'][0] == 0 and np.isposinf(result['theta'][0])
    # The original absolute depth, not normalized exposures, determines a0.
    normalized = depth/np.exp(np.mean(np.log(depth)))
    wrong = max(0., (np.var(counts.toarray(), ddof=1)-counts.mean()/normalized.mean())/float(counts.mean())**2)
    assert abs(expected-wrong) > .1


def test_sources(fitted):
    a, expected = fitted
    for matrix, source in [(a.X.toarray(), 'X'), (a.X.tocsc(), 'X'), (a.X, 'raw'), (a.X, 'layer:counts')]:
        b = a.copy(); b.X = matrix
        actual = run(b, source=source)
        np.testing.assert_allclose(actual.layers['sct_residuals'], expected.layers['sct_residuals'])


def test_invalid_and_collisions():
    for key in ('sct_nb', 'sct_nb_offset', 'sct_glmgampoi_offset'):
        for slot in ('uns', 'varm'):
            a = fixture(); getattr(a, slot)[key] = {} if slot == 'uns' else np.zeros((a.n_vars, 1))
            with pytest.raises(ValueError, match='metadata'): run(a)
    for key in ('sct_residuals', 'sct_corrected'):
        a = fixture(); a.layers[key] = a.X.copy()
        with pytest.raises(ValueError, match='layer'): run(a)
    for opts in [dict(random_seed=True), dict(random_seed=-1), dict(min_cells=0), dict(covariates=None),
                 dict(covariates=['cov', 'cov']), dict(library_column='missing'), dict(source='bad')]:
        with pytest.raises(ValueError): run(fixture(), **opts)
    for value in [-1, .5, np.nan, np.inf]:
        a = fixture(); x = a.X.toarray().astype(float); x[0, 0] = value; a.X = x
        with pytest.raises(ValueError): run(a)
    a = fixture(); a.obs['cov'] = 1.
    with pytest.raises(ValueError, match='rank-deficient'): run(a, covariates=['cov'])
    a = fixture(); a.obs['cov'] = np.nan
    with pytest.raises(ValueError, match='finite numeric'): run(a, covariates=['cov'])
    a = fixture(); a.raw = a[:, ::-1].copy()
    with pytest.raises(ValueError, match='feature axis'): run(a, source='raw')
    a = fixture(); x = a.X.toarray(); x[0] = 0; a.X = x
    with pytest.raises(ValueError, match='zero-total'): run(a)
    a = fixture(); a.obs['lib'] = ['A']*14+['B']*2
    with pytest.raises(ValueError, match='too few spots'): run(a, library_column='lib')
    a.obs['lib'] = ['A']*15+[None]
    with pytest.raises(ValueError, match='labels'): run(a, library_column='lib')
    for shape in [(0, 20), (16, 0)]:
        with pytest.raises(ValueError, match='nonempty'): run(ad.AnnData(sparse.csr_matrix(shape)))
    a = fixture()
    with pytest.raises(ValueError, match='max_dense_bytes exceeded'):
        run(a, max_dense_bytes=48*a.n_obs*a.n_vars-1)
    for value in (0, True, 1.5):
        with pytest.raises(ValueError, match='max_dense_bytes must'): run(fixture(), max_dense_bytes=value)


R_ORACLE = r'''
library(sctransform); library(glmGamPoi); library(Matrix)
stopifnot(packageVersion('sctransform')=='0.4.3', packageVersion('glmGamPoi')=='1.26.0')
p <- commandArgs(TRUE)[1]
y <- t(as.matrix(read.csv(file.path(p,'counts.csv'),header=FALSE)))
rownames(y)<-paste0('g',seq_len(nrow(y))); colnames(y)<-paste0('c',seq_len(ncol(y)))
umi<-as(y,'dgCMatrix')
set.seed(812)
v<-vst(umi,method='glmGamPoi_offset',latent_var='log_umi',n_genes=nrow(y),n_cells=NULL,
 do_regularize=TRUE,theta_regularization='od_factor',res_clip_range=c(-Inf,Inf),min_cells=5,
 residual_type='pearson',return_cell_attr=TRUE,return_gene_attr=TRUE,return_corrected_umi=TRUE,
 min_variance='umi_median',bw_adjust=3,gmean_eps=1,exclude_poisson=TRUE,
 use_geometric_mean=TRUE,use_geometric_mean_offset=FALSE,fix_intercept=FALSE,fix_slope=TRUE,verbosity=0)
write.csv(v$model_pars,file.path(p,'raw.csv')); write.csv(v$model_pars_fit,file.path(p,'regularized.csv'))
write.csv(t(v$y),file.path(p,'residual.csv'));write.csv(t(as.matrix(v$umi_corrected)),file.path(p,'corrected.csv'))
clipped<-t(v$y)
clipped[]<-pmax(-sqrt(ncol(y)/30),pmin(sqrt(ncol(y)/30),clipped))
write.csv(scale(clipped,center=TRUE,scale=FALSE),file.path(p,'post.csv'))
cov<-read.csv(file.path(p,'cov.csv'),header=FALSE)[,1]
write.csv(qr.resid(qr(cbind(1,cov)),clipped),file.path(p,'ols.csv'))
writeLines(capture.output(sessionInfo()),file.path(p,'session.txt'))
'''


@pytest.mark.skipif(not r_oracle_switch.opt_in('SCT_RUN_R_ORACLE'), reason=r_oracle_switch.reason('SCT_RUN_R_ORACLE'))
def test_actual_r_oracle():
    import json
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(os.environ.get('SCT_GLMP_ORACLE_DIR', tmp)); path.mkdir(exist_ok=True, parents=True)
        a = fixture(); np.savetxt(path/'counts.csv', a.X.toarray(), delimiter=',', fmt='%d')
        np.savetxt(path/'cov.csv', a.obs['cov'], delimiter=',')
        (path/'oracle.R').write_text(R_ORACLE)
        with (path/'r.log').open('w') as log:
            subprocess.run([_paths.RSCRIPT, '--vanilla', str(path/'oracle.R'), str(path)], stdout=log, stderr=subprocess.STDOUT, check=True)
        read = lambda name: pd.read_csv(path/(name+'.csv'), index_col=0).to_numpy()
        r, c, pars, diag = _fit_library(a.X, 5); public = run(a); cov = run(a, covariates=['cov'])
        raw_table = pd.read_csv(path/'raw.csv', index_col=0)
        raw_indices = [int(name[1:])-1 for name in raw_table.index]
        pairs = dict(raw=(diag['gene']['raw_parameters'][raw_indices], raw_table.to_numpy()[:, :2]),
                     regularized=(pars[:, :3], read('regularized')), residual=(r, read('residual')),
                     corrected=(c, read('corrected')), post=(public.layers['sct_residuals'], read('post')),
                     ols=(cov.layers['sct_residuals'], read('ols')))
        metrics = {}
        for name, (actual, expected) in pairs.items():
            assert actual.shape == expected.shape
            finite = np.isfinite(actual) & np.isfinite(expected)
            assert finite.sum() >= actual.size*.9, name
            metrics[name] = dict(finite=int(finite.sum()), total=actual.size,
                                 max_absolute=float(np.max(abs(actual[finite]-expected[finite]))),
                                 max_relative=float(np.max(abs(actual[finite]-expected[finite])/np.maximum(abs(expected[finite]), 1e-12))))
        (path/'comparison.json').write_text(json.dumps(metrics, indent=2))
        # Scientific equivalence, not ridged optimizer parity: fixed before run.
        for name in ('raw', 'regularized', 'residual', 'post', 'ols'):
            np.testing.assert_allclose(*pairs[name], rtol=.03, atol=.03, err_msg=name)
        np.testing.assert_allclose(*pairs['corrected'], rtol=0, atol=1)
