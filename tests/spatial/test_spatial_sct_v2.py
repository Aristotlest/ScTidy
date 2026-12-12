"""Pinned vst v2 synthetic acceptance; no runtime R backend."""
from tests import _paths
import json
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
from sctidy.spatial.sct import (
    sctransform_v2,
    sctransform_nb,
    sctransform_nb_offset,
    sctransform_glmgampoi_offset,
)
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
    options = dict(source='X', library_column=None, covariates=[], random_seed=812,
                   n_cells=None, n_genes=None)
    options.update(kw)
    return sctransform_v2(a, **options)


@pytest.fixture(scope='module')
def fitted():
    a = fixture()
    return a, run(a)


def test_arithmetic_nonmutation_metadata_serialization(fitted, tmp_path):
    a, out = fitted
    meta = out.uns['sct_v2']; pars = meta['models']['pooled']
    d = meta['diagnostics']['pooled']; y = a.X.toarray()
    theta, beta = pars[:, 0], pars[:, 1]
    mu = y.sum(1)[:, None]*np.exp(beta)
    floor = (np.median(y[y > 0])/5)**2
    r = (y-mu)/np.sqrt(np.maximum(mu+mu**2/theta, floor))
    mu0 = np.exp(np.median(np.log(y.sum(1))))*np.exp(beta)
    c = np.maximum(0, np.rint(mu0+r*np.sqrt(mu0+mu0**2/theta)))
    np.testing.assert_array_equal(c, out.layers['sct_corrected'].toarray())
    clipped = np.clip(r, -np.sqrt(16/30), np.sqrt(16/30))
    np.testing.assert_allclose(clipped-clipped.mean(0), out.layers['sct_residuals'], atol=1e-12)
    assert d['min_variance'] == pytest.approx(floor, abs=1e-12)
    assert d['gene']['regularization_support'].sum() >= 5
    assert meta['vst_flavor'] == 'v2' and meta['sctransform_version'] == '0.4.3'
    assert meta['n_cells'] == 'all' and not meta['subsampling']
    assert 'sct_glmgampoi_offset' not in out.uns
    for matrix in ('X',):
        np.testing.assert_array_equal(getattr(a, matrix).toarray(), getattr(out, matrix).toarray())
    np.testing.assert_array_equal(out.layers['counts'].toarray(), a.layers['counts'].toarray())
    np.testing.assert_array_equal(out.raw.X.toarray(), a.raw.X.toarray())
    np.testing.assert_array_equal(out.obsm['spatial'], a.obsm['spatial'])
    pd.testing.assert_frame_equal(a.obs, out.obs); pd.testing.assert_frame_equal(a.var, out.var)
    assert 'sct_residuals' not in a.layers
    out.write_h5ad(tmp_path/'v2.h5ad'); restored = ad.read_h5ad(tmp_path/'v2.h5ad')
    np.testing.assert_allclose(restored.layers['sct_residuals'], out.layers['sct_residuals'])
    out.uns['nested']['items'][0] = 99
    assert a.uns['nested']['items'][0] == 1


def test_preflight_and_cross_entry_collisions():
    from sctidy._kernels import sct_glmgampoi_pipeline as pipe
    with patch.object(pipe, '_fit_library_v2', side_effect=AssertionError('must not fit')):
        for opts in [dict(n_cells=-1), dict(n_genes=-1), dict(n_cells=False),
                     dict(n_genes=True), dict(n_cells='all'), dict(n_genes=1.5),
                     dict(sctransform_version='0.4.2'), dict(random_seed=True), dict(random_seed=-1),
                     dict(min_cells=0), dict(covariates=None), dict(library_column='missing')]:
            with pytest.raises(ValueError): run(fixture(), **opts)
        for invalid in ('false', 0, 1, None, []):
            with pytest.raises(ValueError, match='boolean'):
                run(fixture(), exclude_poisson=invalid)
        for key in ('sct_v2', 'sct_nb', 'sct_nb_offset', 'sct_glmgampoi_offset'):
            for slot in ('uns', 'varm'):
                a = fixture(); getattr(a, slot)[key] = {} if slot == 'uns' else np.zeros((20, 1))
                for fn in (sctransform_v2, sctransform_nb, sctransform_nb_offset, sctransform_glmgampoi_offset):
                    with pytest.raises(ValueError, match='metadata'):
                        fn(a, source='X', library_column=None, covariates=[], random_seed=1)
        for key in ('sct_residuals', 'sct_corrected'):
            a = fixture(); a.layers[key] = a.X.copy()
            with pytest.raises(ValueError, match='layer'): run(a)
        a = fixture(); a.obs['cov'] = 1.
        with pytest.raises(ValueError, match='rank-deficient'): run(a, covariates=['cov'])
        for value in (-1, .5, np.nan, np.inf):
            a = fixture(); y = a.X.toarray().astype(float); y[0, 0] = value; a.X = y
            with pytest.raises(ValueError): run(a)
        a = fixture(); y = a.X.toarray(); y[0] = 0; a.X = sparse.csr_matrix(y)
        with pytest.raises(ValueError, match='zero-total'): run(a)
        a = fixture()
        with pytest.raises(ValueError, match='max_dense_bytes exceeded'):
            run(a, max_dense_bytes=48*a.n_obs*a.n_vars-1)
        for value in (0, True, 1.5):
            with pytest.raises(ValueError, match='max_dense_bytes must'): run(fixture(), max_dense_bytes=value)


def test_v2_forces_poisson_exclusion_with_requested_metadata(fitted):
    a, expected = fitted
    actual = run(a, exclude_poisson=False)
    metadata = actual.uns['sct_v2']
    assert metadata['requested_controls']['exclude_poisson'] is False
    assert metadata['effective_controls']['exclude_poisson'] is True
    assert metadata['exclude_poisson'] is True
    np.testing.assert_array_equal(metadata['models']['pooled'],
                                  expected.uns['sct_v2']['models']['pooled'])
    np.testing.assert_array_equal(actual.layers['sct_residuals'],
                                  expected.layers['sct_residuals'])
    np.testing.assert_array_equal(actual.layers['sct_corrected'].toarray(),
                                  expected.layers['sct_corrected'].toarray())


def test_sources_match_explicit_counts(fitted):
    a, expected = fitted
    for source in ('layer:counts', 'raw'):
        out = run(a, source=source)
        np.testing.assert_allclose(out.layers['sct_residuals'], expected.layers['sct_residuals'], atol=1e-12)
        np.testing.assert_array_equal(out.layers['sct_corrected'].toarray(), expected.layers['sct_corrected'].toarray())
        assert out.uns['sct_v2']['source'] == source
    b = a.copy(); b.raw = b[:, ::-1].copy()
    with pytest.raises(ValueError, match='feature axis'): run(b, source='raw')


def test_seed_forwarding_without_rng():
    from sctidy.spatial import sct as spatial_sct
    with patch.object(spatial_sct, '_sctransform', return_value='sentinel') as f:
        assert run(fixture(), random_seed=73) == 'sentinel'
        assert f.call_args.kwargs['seed'] == 73 and f.call_args.kwargs['method'] == 'v2'


def test_boundaries_and_explicit_failure():
    a = fixture(); y = a.X.toarray(); y[:, 0] = 0; y[:, 1] = 1; y[:, 2] = 0; y[0, 2] = 3
    a.X = sparse.csr_matrix(y); out = run(a)
    pars = out.uns['sct_v2']['models']['pooled']
    assert np.isposinf(pars[1, 0])
    assert np.isnan(out.layers['sct_residuals'][:, [0, 2]]).all()
    assert out.layers['sct_corrected'][:, [0, 2]].nnz == 0
    assert np.isfinite(out.layers['sct_residuals'][:, 1]).all()
    from sctidy._kernels import sct_glmgampoi_pipeline as pipe
    with patch.object(pipe, '_fit_depth_offset_model', side_effect=ValueError('scientific failure')):
        with pytest.raises(ValueError, match='scientific failure'): run(fixture())
    assert 'sct_v2' not in a.uns
    with pytest.raises(ValueError, match='Too few overdispersed'):
        run(ad.AnnData(sparse.csr_matrix(np.ones((16, 20)))))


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


def test_libraries_alignment_covariates_seed(fitted, tmp_path):
    a, expected = fitted
    b = fixture(); b.X = sparse.csr_matrix(b.X.toarray()[:, ::-1])
    joint = ad.concat([a, b], label='lib', keys=['A', 'B'], index_unique='-')
    both = run(joint, library_column='lib', covariates=['cov'])
    for label, part in [('A', a), ('B', b)]:
        one = run(part, covariates=['cov']); rows = (joint.obs['lib'] == label).to_numpy()
        np.testing.assert_allclose(both.layers['sct_residuals'][rows], one.layers['sct_residuals'], atol=1e-12)
        np.testing.assert_array_equal(both.layers['sct_corrected'][rows].toarray(), one.layers['sct_corrected'].toarray())
        design = np.column_stack([np.ones(16), part.obs['cov']])
        assert np.max(abs(design.T @ one.layers['sct_residuals'])) < 1e-11
    order = np.random.default_rng(71).permutation(16); genes = np.arange(20)[::-1]
    perm = run(a[order, genes].copy(), random_seed=19)
    # glmGamPoi itself is cell-order dependent (R overdispersion shift 1.38e-7; fix2/probe/perm).
    if r_oracle_switch.opt_in('SCT_RUN_R_ORACLE'):
        post, reg, corrected = _r_on_input(a[order, genes].copy(), tmp_path/'perm')
        ids = [int(name[1:])-1 for name in reg.index]
        pars = perm.uns['sct_v2']['models']['pooled'][ids, :3]
        np.testing.assert_allclose(pars, reg.to_numpy(), rtol=1e-10, atol=0)
        np.testing.assert_allclose(perm.layers['sct_residuals'], post, rtol=0, atol=1e-10)
        np.testing.assert_array_equal(perm.layers['sct_corrected'].toarray(), corrected)
    np.testing.assert_array_equal(perm.layers['sct_corrected'][np.argsort(order)][:, ::-1].toarray(), expected.layers['sct_corrected'].toarray())


R_ORACLE = r'''
library(sctransform); library(glmGamPoi); library(Matrix)
stopifnot(packageVersion('sctransform')=='0.4.3',packageVersion('glmGamPoi')=='1.26.0')
p<-commandArgs(TRUE)[1]
y<-t(as.matrix(read.csv(file.path(p,'counts.csv'),header=FALSE)))
rownames(y)<-paste0('g',seq_len(nrow(y))); colnames(y)<-paste0('c',seq_len(ncol(y)))
umi<-as(y,'dgCMatrix'); set.seed(812)
v<-vst(umi,vst.flavor='v2',n_genes=NULL,n_cells=ncol(umi),min_cells=5,
 res_clip_range=c(-Inf,Inf),return_cell_attr=TRUE,return_gene_attr=TRUE,
 return_corrected_umi=TRUE,verbosity=0)
write.csv(v$model_pars,file.path(p,'raw.csv'))
write.csv(v$model_pars_fit,file.path(p,'regularized.csv'))
write.csv(t(v$y),file.path(p,'residual.csv'))
write.csv(t(as.matrix(v$umi_corrected)),file.path(p,'corrected.csv'))
write.csv(t(get_residuals(v,umi,res_clip_range=c(-Inf,Inf),verbosity=0)),file.path(p,'get_residuals.csv'))
write.csv(t(as.matrix(correct_counts(v,umi,verbosity=0))),file.path(p,'correct_counts.csv'))
clipped<-t(v$y); clipped[]<-pmax(-sqrt(ncol(y)/30),pmin(sqrt(ncol(y)/30),clipped))
write.csv(scale(clipped,center=TRUE,scale=FALSE),file.path(p,'post.csv'))
cov<-read.csv(file.path(p,'cov.csv'),header=FALSE)[,1]
write.csv(qr.resid(qr(cbind(1,cov)),clipped),file.path(p,'ols.csv'))
writeLines(as.character(v$arguments$set_min_var),file.path(p,'floor.txt'))
writeLines(capture.output(dput(v$arguments)),file.path(p,'arguments.txt'))
writeLines(capture.output(sessionInfo()),file.path(p,'session.txt'))
set.seed(812)
o<-vst(umi,method='glmGamPoi_offset',n_genes=NULL,n_cells=ncol(umi),min_cells=5,
 exclude_poisson=TRUE,min_variance='umi_median',fix_slope=TRUE,
 res_clip_range=c(-Inf,Inf),return_cell_attr=TRUE,return_corrected_umi=TRUE,verbosity=0)
stopifnot(isTRUE(all.equal(v$model_pars_fit,o$model_pars_fit)),
 isTRUE(all.equal(v$y,o$y)),isTRUE(all.equal(v$umi_corrected,o$umi_corrected)))
writeLines('Actual v2 equals explicit offset under pinned all-cell/all-gene options.',file.path(p,'offset-equivalence.txt'))
'''


@pytest.mark.skipif(not r_oracle_switch.opt_in('SCT_RUN_R_ORACLE'), reason=r_oracle_switch.reason('SCT_RUN_R_ORACLE'))
def test_actual_pinned_v2_r_oracle(fitted, tmp_path):
    # Frozen tolerances in SPEC.md: 3%/0.03 scientific estimates, one integer UMI.
    from sctidy._kernels.sct_glmgampoi_pipeline import _fit_library_v2
    root = Path(os.environ.get('SCT_V2_ORACLE_DIR', str(tmp_path)))
    root.mkdir(parents=True, exist_ok=True)
    a, public = fitted
    np.savetxt(root/'counts.csv', a.X.toarray(), delimiter=',', fmt='%d')
    np.savetxt(root/'cov.csv', a.obs['cov'], delimiter=',')
    (root/'oracle.R').write_text(R_ORACLE)
    subprocess.run([_paths.RSCRIPT, '--vanilla', str(root/'oracle.R'), str(root)], check=True)
    r, c, pars, diag = _fit_library_v2(a.X, 5)
    cov = run(a, covariates=['cov'])
    read = lambda name: pd.read_csv(root/(name+'.csv'), index_col=0).to_numpy()
    raw = pd.read_csv(root/'raw.csv', index_col=0)
    indices = [int(name[1:])-1 for name in raw.index]
    pairs = dict(raw=(diag['gene']['raw_parameters'][indices], raw.to_numpy()[:, :2]),
                 regularized=(pars[:, :3], read('regularized')), residual=(r, read('residual')),
                 corrected=(c, read('corrected')), post=(public.layers['sct_residuals'], read('post')),
                 ols=(cov.layers['sct_residuals'], read('ols')))
    metrics = {}
    for name, (actual, expected) in pairs.items():
        assert actual.shape == expected.shape
        np.testing.assert_array_equal(np.isfinite(actual), np.isfinite(expected))
        finite = np.isfinite(actual) & np.isfinite(expected)
        assert finite.sum() >= actual.size*.9
        metrics[name] = dict(finite=int(finite.sum()), total=actual.size,
                             max_absolute=float(np.max(abs(actual[finite]-expected[finite]))))
    (root/'comparison.json').write_text(json.dumps(metrics, indent=2))
    for name in ('raw', 'regularized', 'residual', 'post', 'ols'):
        np.testing.assert_allclose(*pairs[name], rtol=.03, atol=.03, err_msg=name)
    np.testing.assert_allclose(*pairs['corrected'], rtol=0, atol=1)
    np.testing.assert_allclose(read('get_residuals'), read('residual'), atol=1e-12)
    y = a.X.toarray(); mu = y.sum(1)[:, None]*np.exp(pars[:, 1])
    mu0 = np.exp(np.median(np.log(y.sum(1))))*np.exp(pars[:, 1])
    unfloored = (y-mu)/np.sqrt(mu+mu**2/pars[:, 0])
    cc = np.maximum(0, np.rint(mu0+unfloored*np.sqrt(mu0+mu0**2/pars[:, 0])))
    np.testing.assert_allclose(cc, read('correct_counts'), rtol=0, atol=1)
    floor = (np.median(y[y > 0])/5)**2
    assert float((root/'floor.txt').read_text()) == pytest.approx(floor, abs=1e-12)
    assert np.sum(mu+mu**2/pars[:, 0] < floor) > 0
    assert np.sum(read('correct_counts') != read('corrected')) > 0
    assert 'set_min_var' in (root/'arguments.txt').read_text()
