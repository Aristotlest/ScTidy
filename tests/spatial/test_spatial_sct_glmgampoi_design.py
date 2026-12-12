"""Synthetic public full-design SCT tests; no R runtime dependency."""
import os
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from sctidy.spatial.sct import sctransform_glmgampoi
from tests import r_oracle_switch


def fixture():
    rng = np.random.default_rng(6042)
    n, g = 28, 20
    z = np.linspace(-1, 1, n)
    group = np.tile([0., 1., 1., 0.], n//4)
    mu = np.exp(np.linspace(1, 3, g)[None, :] + z[:, None]*.6 + group[:, None]*.2)
    y = rng.negative_binomial(2, 2/(2+mu))
    a = ad.AnnData(sparse.csr_matrix(y), obs=pd.DataFrame(
        {'z': z, 'group': group, 'ols': np.sin(np.arange(n))}, index=[f'c{i}' for i in range(n)]))
    a.var_names = [f'g{i}' for i in range(g)]
    a.layers['counts'] = a.X.copy()
    a.obsm['spatial'] = rng.normal(size=(n, 2))
    a.uns['spatial'] = {'sample': {'scalefactors': {'spot_diameter_fullres': 2.}}}
    a.raw = a.copy()
    return a


def run(a, **kwargs):
    args = dict(source='layer:counts', library_column=None, predictors=['z', 'group'], covariates=[], random_seed=11)
    args.update(kwargs)
    return sctransform_glmgampoi(a, **args)


@pytest.fixture(scope='module')
def fitted():
    a = fixture()
    return a, run(a, covariates=['ols'])


def test_arithmetic_nonmutation_and_schema(fitted):
    a, out = fitted
    original = fixture()
    np.testing.assert_array_equal(a.X.toarray(), original.X.toarray())
    np.testing.assert_array_equal(out.X.toarray(), a.X.toarray())
    np.testing.assert_array_equal(out.raw.X.toarray(), a.raw.X.toarray())
    np.testing.assert_array_equal(out.layers['counts'].toarray(), a.layers['counts'].toarray())
    np.testing.assert_array_equal(out.obsm['spatial'], a.obsm['spatial'])
    pd.testing.assert_frame_equal(out.obs, a.obs)
    pd.testing.assert_frame_equal(out.var, a.var)
    meta = out.uns['sct_glmgampoi']; diag = meta['diagnostics']['pooled']
    pars = meta['models']['pooled']; theta = pars[:, 0]; beta = pars[:, 1:-2]
    assert meta['coefficient_names'] == ['intercept', 'log10_depth', 'z', 'group']
    assert 'fixed_slope' not in meta
    assert diag['residual_df'] == a.n_obs-4
    assert diag['gene']['regularization_support'].sum() >= 5
    assert np.ptp(beta[:, 1]) > .001
    x = np.column_stack([np.ones(a.n_obs), np.log10(np.asarray(a.X.sum(axis=1)).ravel()), a.obs[['z', 'group']]])
    mu = np.exp(x@beta.T)
    r = (a.X.toarray()-mu)/np.sqrt(np.maximum(mu+mu**2/theta, diag['min_variance']))
    target = np.exp(np.median(x, axis=0)@beta.T)
    corrected = np.maximum(0, np.rint(target+r*np.sqrt(target+target**2/theta)))
    np.testing.assert_array_equal(corrected, out.layers['sct_corrected'].toarray())
    r = np.clip(r, -np.sqrt(a.n_obs/30), np.sqrt(a.n_obs/30))
    ols = np.column_stack([np.ones(a.n_obs), a.obs.ols])
    r -= ols@np.linalg.lstsq(ols, r, rcond=None)[0]
    np.testing.assert_allclose(r, out.layers['sct_residuals'], rtol=1e-12, atol=1e-12)
    out.uns['spatial']['sample']['scalefactors']['spot_diameter_fullres'] = 7
    assert a.uns['spatial']['sample']['scalefactors']['spot_diameter_fullres'] == 2


def test_serialization(fitted, tmp_path):
    _, out = fitted
    path = tmp_path/'design.h5ad'
    out.write_h5ad(path)
    restored = ad.read_h5ad(path)
    np.testing.assert_allclose(restored.layers['sct_residuals'], out.layers['sct_residuals'])
    np.testing.assert_array_equal(restored.uns['sct_glmgampoi']['models']['pooled'], out.uns['sct_glmgampoi']['models']['pooled'])


def test_libraries_permutations_sparse_and_source():
    a = fixture(); b = fixture()
    b.obs_names = [f'b{i}' for i in range(b.n_obs)]
    b.layers['counts'] = b.layers['counts']*2
    pooled = ad.concat({'A': a, 'B': b}, label='library', index_unique=None)
    out = run(pooled, library_column='library')
    single = run(a)
    np.testing.assert_allclose(out.layers['sct_residuals'][:a.n_obs], single.layers['sct_residuals'], atol=1e-11)
    np.testing.assert_array_equal(out.layers['sct_corrected'][:a.n_obs].toarray(), single.layers['sct_corrected'].toarray())
    order = np.arange(a.n_obs)[::-1]; genes = np.roll(np.arange(a.n_vars), 3)
    perm = run(a[order, genes].copy())
    np.testing.assert_allclose(perm.layers['sct_residuals'], single.layers['sct_residuals'][order][:, genes], atol=1e-9)
    np.testing.assert_array_equal(perm.layers['sct_corrected'].toarray(), single.layers['sct_corrected'][order][:, genes].toarray())
    dense = a.copy(); dense.X = a.X.toarray(); dense.layers['counts'] = a.X.toarray()
    for source in ['X', 'raw', 'layer:counts']:
        same = run(dense, source=source)
        np.testing.assert_allclose(same.layers['sct_residuals'], single.layers['sct_residuals'], atol=1e-11)


@pytest.mark.parametrize('kwargs', [dict(predictors=['missing']), dict(predictors=['z', 'z']),
    dict(predictors=['intercept']), dict(predictors=None), dict(random_seed=True), dict(min_cells=0)])
def test_invalid_inputs(kwargs):
    with pytest.raises(ValueError):
        run(fixture(), **kwargs)


def test_rank_df_and_all_libraries_preflight(monkeypatch):
    from sctidy._kernels import sct_glmgampoi_pipeline as pipeline
    def forbidden(*args, **kwargs):
        raise AssertionError('fit must not start')
    monkeypatch.setattr(pipeline, '_fit_library_design', forbidden)
    a = fixture(); a.obs['z'] = 1.
    with pytest.raises(ValueError, match='rank'):
        run(a)
    a = fixture()
    for j in range(a.n_obs-2):
        a.obs[f'p{j}'] = np.eye(a.n_obs)[:, j]
    with pytest.raises(ValueError, match='rank|residual|degrees|n_cells'):
        run(a, predictors=[f'p{j}' for j in range(a.n_obs-2)])


@pytest.mark.parametrize('slot,key', [('uns','sct_glmgampoi'), ('uns','sct_v2'),
    ('varm','sct_glmgampoi'), ('layers','sct_corrected')])
def test_collisions(slot, key):
    a = fixture()
    getattr(a, slot)[key] = {} if slot == 'uns' else np.zeros((a.n_vars, 1) if slot == 'varm' else a.shape)
    with pytest.raises(ValueError, match='already exists'):
        run(a)


def test_old_entries_symmetric_collisions():
    from sctidy.spatial.sct import (
        sctransform_nb,
        sctransform_nb_offset,
        sctransform_glmgampoi_offset,
        sctransform_v2,
    )
    a = fixture(); a.uns['sct_glmgampoi'] = {}
    for fun in [sctransform_nb, sctransform_nb_offset, sctransform_glmgampoi_offset, sctransform_v2]:
        with pytest.raises(ValueError, match='already exists'):
            fun(a, source='X', library_column=None, covariates=[], random_seed=1)


def test_ineligible_allzero_and_poisson():
    a = fixture()
    extra = ad.AnnData(sparse.csr_matrix(np.column_stack([np.zeros(a.n_obs), np.ones(a.n_obs)])), obs=a.obs.copy())
    extra.var_names = ['allzero', 'poisson']
    a = ad.concat([a, extra], axis=1, join='outer', merge='first')
    out = run(a, source='X')
    diag = out.uns['sct_glmgampoi']['diagnostics']['pooled']['gene']
    assert diag['fit_status'][-2] == 'all_zero_ineligible'
    assert np.isnan(out.layers['sct_residuals'][:, -2]).all()
    assert out.layers['sct_corrected'][:, -2].nnz == 0
    pars = out.uns['sct_glmgampoi']['models']['pooled']
    assert np.isposinf(pars[-1, 0]) and pars[-1, -2] == 1
    np.testing.assert_array_equal(pars[-1, 3:5], [0., 0.])
    assert np.isfinite(out.layers['sct_residuals'][:, -1]).all()


def test_failure_no_partial_result(monkeypatch):
    from sctidy._kernels import sct_glmgampoi_design as design
    original = design._fit_glmgampoi
    def failing(*args, **kwargs):
        fit = original(*args, **kwargs)
        fit['diagnostics'][0].update(usable=False, status='injected_mean_failure')
        return fit
    monkeypatch.setattr(design, '_fit_glmgampoi', failing)
    a = fixture()
    with pytest.raises(ValueError, match='injected_mean_failure'):
        run(a)
    assert 'sct_glmgampoi' not in a.uns
    assert 'sct_corrected' not in a.layers


@pytest.mark.parametrize('name,predictors', [('depth', []), ('multi', ['continuous', 'group'])])
def test_actual_upstream_equivalent(name, predictors):
    directory = r_oracle_switch.oracle_dir('SCT_PUBLIC_DESIGN_ORACLE')
    if directory is None:
        pytest.skip('set SCT_PUBLIC_DESIGN_ORACLE to actual pinned synthetic R outputs '
                    '(or SCTIDY_RUN_R_ORACLES=1 for the pinned default)')
    p = Path(directory)
    y = np.loadtxt(p/'counts.csv', delimiter=',').T
    a = ad.AnnData(sparse.csr_matrix(y), obs=pd.read_csv(p/'obs.csv', index_col=0))
    out = run(a, source='X', predictors=predictors)
    pars = out.uns['sct_glmgampoi']['models']['pooled']
    expected = np.loadtxt(p/f'{name}_orthogonal_tight_regularized.csv', delimiter=',')
    np.testing.assert_allclose(pars[:, :-2], expected, rtol=5e-4, atol=2e-5)
    expected = np.loadtxt(p/f'{name}_orthogonal_tight_residual.csv', delimiter=',').T
    clipped = np.clip(expected, -np.sqrt(a.n_obs/30), np.sqrt(a.n_obs/30))
    clipped -= clipped.mean(axis=0)
    np.testing.assert_allclose(out.layers['sct_residuals'], clipped, rtol=5e-4, atol=2e-5)
    np.testing.assert_array_equal(out.layers['sct_corrected'].toarray(), np.loadtxt(p/f'{name}_orthogonal_tight_corrected.csv', delimiter=',').T)
    assert np.isfinite(out.layers['sct_residuals']).sum() == y.size


def test_near_poisson_gene_is_fitted_at_the_poisson_boundary_not_aborted():
    # A Poisson gene whose objective at alpha=1e-16 beats alpha=0 only by float roundoff used to
    # abort the non-batch fit with 'lower_search_boundary'; the batch path already treated it as
    # the Poisson boundary (alpha = 0).
    from sctidy._kernels.sct_glmgampoi_pipeline import _fit_library_design
    rng = np.random.default_rng(0)
    n = 2000
    depth = rng.lognormal(8, .5, n)
    design = np.column_stack([np.ones(n), np.log10(depth)])
    columns = [np.random.default_rng(7).poisson(1.4*depth/depth.mean())]
    for _ in range(30):
        mu = rng.uniform(.5, 5)*depth/depth.mean()
        columns.append(rng.negative_binomial(2., 2./(2.+mu)))
    counts = sparse.csr_matrix(np.column_stack(columns).astype(float))
    _, _, pars, diagnostics = _fit_library_design(counts, 5, design)
    assert diagnostics['gene']['raw_alpha'][0] == 0
    assert np.isfinite(pars[:, :3]).all()
