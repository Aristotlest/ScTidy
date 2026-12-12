"""Synthetic contract tests; do not require an R installation."""
import copy
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from sctidy._r.gam_cs import CardinalCS, fit_cs
from sctidy.trajectory.monocle2_plotting import plot_monocle2_gene_trends


@pytest.mark.parametrize('case', json.loads(
    (Path(__file__).parents[1]/'data/gam_cs_r_reference.json').read_text())['cases'],
    ids=lambda case: case['id'])
def test_original_mgcv_reference(case):
    """Frozen original-R outputs, not outputs synthesized from this backend."""
    cs, model = fit_cs(np.asarray(case['x']), np.asarray(case['y']))
    fit, _, halfwidth = model.predict(None, pd.DataFrame({'x': case['grid']}), ci=True)
    scale = np.std(case['y'])
    assert np.max(abs(np.asarray(fit).ravel()-case['fit']))/scale <= 1e-5
    assert np.max(abs(np.asarray(halfwidth).ravel()/1.959963984540054-case['se']))/scale <= 1e-5
    assert abs(model.edf-case['edf']) <= 1e-4
    assert abs(model.scale/case['scale']-1) <= 1e-4
    assert abs(float(model.overall_penalties[0].lam)/cs.penalty_scale/case['raw_lambda']-1) <= 1e-3
    assert abs(-model.get_reml()-case['negative_reml']) <= 1e-4


def inputs():
    rng = np.random.default_rng(42)
    x = np.tile(np.round(np.linspace(0, 1, 60), 2), 2)
    cells = [f'c{j}' for j in range(len(x))]
    meta = pd.DataFrame({'cell_id': cells, 'Pseudotime': x,
                         'State': ['1']*60+['2']*60,
                         'celltype': ['CAF']*120, 'orig.ident': ['p1']*60+['p2']*60})
    a = np.sin(2*np.pi*x)+rng.normal(0, .1, len(x))
    b = x**2+rng.normal(0, .05, len(x))
    a[4] = 0.0
    a[3] = np.nan
    meta.loc[2, 'Pseudotime'] = np.nan
    expr = pd.DataFrame([a, b], index=['idA','idB'], columns=cells)
    features = pd.DataFrame({'gene_short_name': ['A','B']}, index=expr.index)
    return expr, meta, features


@pytest.mark.parametrize('case', json.loads(
    (Path(__file__).parents[1]/'data/gam_cs_k25_r_reference.json').read_text())['cases'],
    ids=lambda case: case['id'])
def test_k25_original_mgcv_reference(case):
    from sctidy._r.gam_cs import GaussianCSREML
    x, y = np.asarray(case['x']), np.asarray(case['y'])
    before = (x.copy(), y.copy())
    cs, model = fit_cs(x, y, k=25)
    assert isinstance(model, GaussianCSREML)
    assert model.mp == case['mp']
    grid = pd.DataFrame({'x': case['grid']})
    pred, _, half = model.predict(None, grid, ci=True)
    sd = np.std(y)
    assert np.max(abs(pred-case['fit']))/sd <= 1e-5
    assert np.max(abs(half/1.959963984540054-case['se']))/sd <= 1e-5
    assert abs(model.edf-case['edf']) <= 1e-4
    assert abs(model.scale/case['scale']-1) <= 1e-4
    assert abs(model.overall_penalties[0].lam/case['sp']-1) <= 1e-3
    assert abs(-model.get_reml()-case['negative_reml']) <= 1e-4
    np.testing.assert_array_equal(x, before[0])
    np.testing.assert_array_equal(y, before[1])
    reversed_pred, _, reversed_half = model.predict(None, grid.iloc[::-1], ci=True)
    np.testing.assert_allclose(reversed_pred[::-1], pred, atol=1e-12)
    np.testing.assert_allclose(reversed_half[::-1], half, atol=1e-12)
    with pytest.raises(ValueError, match='finite'):
        model.predict(None, pd.DataFrame({'x': [np.nan]}))


def test_k25_plot_draw_and_save(tmp_path):
    case = json.loads((Path(__file__).parents[1]/'data/gam_cs_k25_r_reference.json').read_text())['cases'][2]
    x, y = np.asarray(case['x']), np.asarray(case['y'])
    cells = [f'c{i}' for i in range(len(x))]
    expression = pd.DataFrame([y], index=['idA'], columns=cells)
    meta = pd.DataFrame({'cell_id': cells, 'Pseudotime': x, 'State': '1'})
    features = pd.DataFrame({'gene_short_name': ['A']}, index=['idA'])
    out = plot_monocle2_gene_trends(expression, meta, features, ['A'], ['1'],
                                   smooth_method='gam', gam_k=25)
    _, model = fit_cs(x, y, k=25)
    curve = out.layers[-1]._data
    pred, _, _ = model.predict(None, pd.DataFrame({'x': curve.Pseudotime}))
    np.testing.assert_allclose(curve.expression, pred, atol=1e-12)
    out.draw()
    path = tmp_path/'k25.png'
    out.save(path, width=4, height=3, dpi=60, verbose=False)
    assert path.stat().st_size > 1000
    plt.close('all')


def test_basis_penalty_and_linear_tails():
    cs = CardinalCS(np.round(np.linspace(0, 1, 120), 1))
    np.testing.assert_allclose(cs.basis(cs.knots), np.eye(10), atol=1e-14)
    grid = np.linspace(-.2, 1.2, 31)
    np.testing.assert_allclose(cs.basis(grid).sum(axis=1), 1, atol=1e-13)
    np.testing.assert_allclose(cs.basis(grid) @ cs.knots, grid, atol=1e-13)
    assert np.linalg.eigvalsh(cs.penalty).min() > 0
    np.testing.assert_allclose(cs.penalty, cs.penalty.T, atol=1e-12)


@pytest.mark.parametrize('mode', ['overall','by_state'])
@pytest.mark.parametrize('outline', [False,True])
def test_gam_alignment_grouping_zero_na_draw_save(mode, outline, tmp_path):
    expr, meta, features = inputs()
    # Identifier alignment must not depend on expression or metadata row order.
    expr = expr.iloc[:, ::-1]
    meta = meta.sample(frac=1, random_state=7)
    before = copy.deepcopy((expr, meta, features))
    rng_before = np.random.get_state()
    with pytest.warns(UserWarning, match='These genes were not found: Missing'):
        result = plot_monocle2_gene_trends(expr, meta, features, ['B','A','Missing'], ['2','1'],
            trend_mode=mode, smooth_method='gam', show_curve_outline=outline,
            line_colors={'1':'green','2':'purple'}, color_column='cohort')
    df = result.data
    assert {'celltype','orig.ident'} <= set(df)
    assert set(df.loc[df.cell_id == 'c4', 'expression']) >= {0.0}
    assert not ((df.cell_id == 'c3') & (df.gene == 'A')).any()
    assert 'c2' not in set(df.cell_id)
    assert df.gene.cat.categories.tolist() == ['A','B']   # R facet_wrap sorts gene names
    assert df.state_value.cat.categories.tolist() == ['2','1']
    layers = result.layers[1:]
    # R: one white outline layer (all groups), then the coloured curves; Python
    # splits the by_state curves into one layer per State (exact R colours).
    assert len(layers) == int(outline) + (2 if mode == 'by_state' else 1)
    if outline:
        outline_data = layers[0]._data
        assert layers[0].geom.aes_params['color'] == '#FFFFFF'
        layers = layers[1:]
        pd.testing.assert_frame_equal(
            outline_data.reset_index(drop=True),
            pd.concat([layer._data for layer in layers]).sort_index().reset_index(drop=True))
    if mode == 'by_state':
        assert [layer.geom.aes_params['color'] for layer in layers] == ['#A020F0', '#00FF00']
    for j, layer in enumerate(layers):
        data = layer._data
        for gene, curve in data.groupby('gene', observed=True):
            part = df.loc[df.gene == gene]
            if mode == 'by_state':
                state = ['2', '1'][j]
                assert set(curve.state_value.astype(str)) == {state}
                part = part.loc[part.state_value == state]
            _, model = fit_cs(part.Pseudotime.to_numpy(), part.expression.to_numpy())
            pred, _, _ = model.predict(None, pd.DataFrame({'x': curve.Pseudotime.to_numpy()}), ci=False)
            assert len(curve) == 80
            assert curve.Pseudotime.min() == part.Pseudotime.min()
            assert curve.Pseudotime.max() == part.Pseudotime.max()
            np.testing.assert_allclose(curve.expression, np.asarray(pred).ravel(), atol=1e-10)
    result.draw()
    output = tmp_path/'trend.png'
    result.save(output, width=6, height=3, dpi=60, verbose=False)
    assert output.stat().st_size > 1000
    for original, current in zip(before, (expr,meta,features)):
        pd.testing.assert_frame_equal(original,current)
    rng_after = np.random.get_state()
    assert rng_before[0] == rng_after[0]
    np.testing.assert_array_equal(rng_before[1],rng_after[1])
    assert rng_before[2:] == rng_after[2:]
    plt.close('all')


def test_gam_degenerate_context_and_missing_cells():
    expr, meta, features = inputs()
    with pytest.raises(ValueError, match='10 distinct'):
        plot_monocle2_gene_trends(expr, meta.iloc[:8], features, ['A'], ['1'], smooth_method='gam')
    expr.loc['idA'] = 0.0
    with pytest.raises(ValueError, match='GAM group.*Constant response'):
        plot_monocle2_gene_trends(expr, meta, features, ['A'], ['1'], smooth_method='gam')
    with pytest.raises(ValueError, match='absent from expression'):
        plot_monocle2_gene_trends(expr.drop(columns='c1'), meta, features, ['B'], ['1'], smooth_method='gam')


def test_native_rejects_nonconvergence(monkeypatch):
    from types import SimpleNamespace
    from sctidy._r import gam_cs as _gam_cs
    monkeypatch.setattr(_gam_cs, 'minimize_scalar',
                        lambda *args, **kwargs: SimpleNamespace(success=False))
    x = np.linspace(0, 1, 60)
    with pytest.raises(RuntimeError, match='did not converge'):
        fit_cs(x, np.sin(6*x))


def test_k20_uses_accepted_shared_kernel():
    x = np.linspace(0, 1, 160)
    y = np.sin(6*x)+np.random.default_rng(42).normal(0,.1,len(x))
    cs, model = fit_cs(x, y, k=20)
    assert len(cs.knots) == 20
    assert model.info.code == 0


@pytest.mark.parametrize('case', [c for c in json.loads(
    (Path(__file__).parents[1]/'data/gam_cs_native_r_reference.json').read_text())['cases']
    ], ids=lambda case: case['id'])
def test_native_solver_all_validated_dimensions(case):
    """All public dimensions must use the Python profile REML, with R accuracy."""
    from sctidy._r.gam_cs import GaussianCSREML
    cs, model = fit_cs(np.asarray(case['x']), np.asarray(case['y']), k=case['k'])
    assert isinstance(model, GaussianCSREML)
    pred, _, half = model.predict(None, pd.DataFrame({'x': case['grid']}), ci=True)
    sd = np.std(case['y'])
    assert np.max(abs(pred-case['fit']))/sd <= 1e-5
    assert np.max(abs(half/1.959963984540054-case['se']))/sd <= 1e-5
    assert abs(model.edf-case['edf']) <= 1e-4
    assert abs(model.scale/case['scale']-1) <= 1e-4
    assert abs(model.overall_penalties[0].lam/case['sp']-1) <= 1e-3
    assert abs(-model.get_reml()-case['negative_reml']) <= 1e-4
    assert model.mp == case['mp']


@pytest.mark.parametrize('case', json.loads(
    (Path(__file__).parents[1]/'data/gam_cs_k20_fixed_penalty_r_reference.json').read_text())['cases'],
    ids=lambda case: case['id'])
def test_k20_reml_with_fixed_original_penalty(case):
    """Isolate REML from the independently documented near-null orientation gap."""
    from sctidy._r.gam_cs import GaussianCSREML
    x, y = np.asarray(case['x']), np.asarray(case['y'])
    cs = CardinalCS(x, k=20)
    cs.penalty = np.asarray(case['raw_penalty'])
    cs.penalty_scale = np.linalg.norm(cs.penalty, 1)/np.linalg.norm(cs.basis(x), np.inf)**2
    model = GaussianCSREML(cs, x, y)
    pred, _, half = model.predict(None, pd.DataFrame({'x': case['grid']}), ci=True)
    sd = np.std(y)
    assert np.max(abs(pred-case['fit']))/sd <= 1e-5
    assert np.max(abs(half/1.959963984540054-case['se']))/sd <= 1e-5
    assert abs(model.edf-case['edf']) <= 1e-4
    assert abs(model.scale/case['scale']-1) <= 1e-4
    assert abs(model.overall_penalties[0].lam/case['sp']-1) <= 1e-3
    assert abs(-model.get_reml()-case['negative_reml']) <= 1e-4


@pytest.mark.parametrize('k', [3, 4, 10, 15, 25])
def test_native_does_not_report_boundary_optimum_as_converged(k):
    x = np.linspace(0, 1, 160)
    with pytest.raises(RuntimeError, match='no verified interior smoothing optimum'):
        fit_cs(x, 2+3*x, k=k)
