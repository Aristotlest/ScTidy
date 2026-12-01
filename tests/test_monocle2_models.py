"""Synthetic formula, likelihood and boundary checks for the general core."""
import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from sctidy.monocle2_models import (fit_monocle2_models, predict_monocle2_models,
                             run_monocle2_model_tests)


@pytest.fixture
def data():
    rng = np.random.default_rng(712)
    n = 120
    cells = pd.Index([f'c{i}' for i in range(n)])
    meta = pd.DataFrame({'pt': np.linspace(0, 1, n),
                         'group': pd.Categorical(np.tile(['a', 'b', 'c'], n//3)),
                         'nuisance': rng.normal(size=n)}, index=cells)
    mu = np.exp(1+.8*meta.pt+.4*(meta.group == 'b')+.1*meta.nuisance)
    expr = pd.DataFrame([rng.negative_binomial(3, 3/(3+mu)) for _ in range(3)],
                        index=['g2', 'g1', 'g3'], columns=cells)
    return expr, meta


def fit(expr, meta, formula='~ pt*group+nuisance', **kw):
    kw.setdefault('family', 'nb_fixed')
    if kw['family'] == 'nb_fixed':
        kw.setdefault('size', 3.)
    kw.setdefault('relative_expression', False)
    return fit_monocle2_models(expr, meta, formula, **kw)


def test_formula_prediction_input_sparse_permutation(data):
    expr, meta = data
    before, before_meta = expr.copy(deep=True), meta.copy(deep=True)
    a = fit(expr, meta)
    b = fit_monocle2_models(sparse.csr_matrix(expr), meta.iloc[::-1], '~ pt*group+nuisance',
                            family='nb_fixed', size=3, relative_expression=False,
                            gene_ids=expr.index, cell_ids=expr.columns)
    assert a['statistics'].converged.all()
    np.testing.assert_allclose(a['coefficients'], b['coefficients'], atol=1e-10)
    np.testing.assert_allclose(predict_monocle2_models(a), predict_monocle2_models(b))
    reordered = fit(expr.iloc[::-1, ::-1], meta)
    np.testing.assert_allclose(predict_monocle2_models(a),
                               predict_monocle2_models(reordered).loc[expr.index, expr.columns])
    pd.testing.assert_frame_equal(expr, before)
    pd.testing.assert_frame_equal(meta, before_meta)
    c = fit(expr, meta, '~ 0+group+pt:group+nuisance')
    np.testing.assert_allclose(predict_monocle2_models(a), predict_monocle2_models(c), atol=1e-7)
    # Prediction never re-estimates categories.
    new = meta.iloc[:3].copy()
    new['group'] = ['a', 'b', 'unknown']
    with pytest.raises(Exception, match='expected levels|does not match'):
        predict_monocle2_models(a, new)
    new = meta.iloc[:3].copy()
    new.loc[new.index[0], 'pt'] = np.nan
    with pytest.raises(Exception, match='missing'):
        predict_monocle2_models(a, new)


def test_safe_formula_na_and_ids(data):
    expr, meta = data
    for formula in ['~ __import__("os").system("true")', '~ np.log(pt)', '~ I(pt**2)', '~ pt[0]', '~ ns(pt,df=__import__("os"))']:
        with pytest.raises(ValueError):
            fit(expr, meta, formula)
    meta['strange name'] = meta.pt
    a = fit(expr, meta, '~ Q("strange name")+C(group)')
    assert a['statistics'].converged.all()
    missing = meta.copy()
    missing.loc[missing.index[0], 'pt'] = np.nan
    with pytest.raises(Exception):
        fit(expr, missing)
    with pytest.raises(ValueError, match='match'):
        fit(expr, meta.iloc[1:])
    with pytest.raises(MemoryError):
        fit(expr, meta, max_dense_bytes=10)
    with pytest.raises(MemoryError):
        predict_monocle2_models(a, max_dense_bytes=10)


def test_ns_frozen_and_linear_extension(data):
    expr, meta = data
    a = fit(expr, meta, '~ ns(pt,df=3)*group+nuisance')
    p = predict_monocle2_models(a)
    np.testing.assert_allclose(p.iloc[:, :9], predict_monocle2_models(a, meta.iloc[:9]))
    new = meta.iloc[:2].copy()
    new['pt'] = [-.2, 1.2]
    with pytest.raises(Exception, match='training range'):
        predict_monocle2_models(a, new)
    b = fit(expr, meta, '~ ns(pt,df=3)*group+nuisance', allow_extrapolation=True)
    assert np.isfinite(predict_monocle2_models(b, new)).all().all()
    new['pt'] = [-.1, -.2]
    p1 = predict_monocle2_models(b, new.assign(group='a', nuisance=0), response_type='link')
    p0 = predict_monocle2_models(b, new.assign(pt=[0, 0], group='a', nuisance=0), response_type='link')
    np.testing.assert_allclose(p1.iloc[:, 1]-p0.iloc[:, 1], 2*(p1.iloc[:, 0]-p0.iloc[:, 0]), atol=1e-9)


def test_nested_rank_bh_and_parameter_count(data):
    expr, meta = data
    out = run_monocle2_model_tests(expr, meta, '~ pt*group+nuisance', '~ pt+group+nuisance',
                  family='nb_fixed', size=3, relative_expression=False, return_detail=True)
    table = out['statistics']
    assert list(table.index) == list(expr.index)
    assert (table.df == 2).all()
    assert table.p_value.notna().all()
    filtered = run_monocle2_model_tests(expr, meta, '~ pt*group+nuisance', '~ pt+group+nuisance',
                       family='nb_fixed', size=3, relative_expression=False, fdr_cutoff=.5)
    pd.testing.assert_frame_equal(filtered, table.loc[table.fdr <= .5])
    for full, reduced, match in [('~ pt+group', '~ nuisance', 'non_nested'),
                                  ('~ pt', '~ pt', 'degrees'),
                                  ('~ pt+group', '~ pt+group+nuisance', 'non_nested')]:
        with pytest.raises(ValueError, match=match):
            run_monocle2_model_tests(expr, meta, full, reduced, family='nb_fixed', size=3, relative_expression=False)
    meta['duplicate'] = meta.pt
    a = fit(expr, meta, '~ pt+duplicate')
    assert (a['statistics'].reason == 'rank_deficient').all()
    meta['confounded'] = (meta.group == 'b').astype(int)
    a = fit(expr, meta, '~ group+confounded')
    assert (a['statistics'].reason == 'rank_deficient').all()
    with pytest.raises(ValueError):
        fit(expr, meta, family='poisson', size=3)


def test_response_scales_and_boundaries(data):
    expr, meta = data
    sf = pd.Series(np.linspace(.6, 1.7, len(meta)), index=meta.index)
    calls = []
    def dispersion(mean):
        calls.append(mean)
        return 1/3
    a = fit_monocle2_models(expr+.2, meta, '~pt+group', family='nb_fixed',
                            dispersion_function=dispersion, size_factors=sf)
    b = fit(np.rint((expr+.2).div(sf, axis=1)), meta, '~pt+group')
    np.testing.assert_allclose(a['coefficients'], b['coefficients'])
    np.testing.assert_allclose(calls, np.rint(expr+.2).mean(axis=1))
    with pytest.raises(ValueError, match='binary'):
        fit(expr, meta, family='binomial')
    zero = expr*0
    assert (fit(zero, meta)['statistics'].reason == 'all_zero_boundary').all()
    constant = expr*0+3.
    assert (fit(constant, meta, family='gaussian')['statistics'].reason == 'zero_sigma_boundary').all()
    assert (fit(constant, meta, '~1', family='nb_estimated')['statistics'].reason == 'estimated_size_infinite_boundary').all()
    separated = pd.DataFrame([(meta.pt > .5).astype(int)], index=['sep'], columns=meta.index)
    out = fit(separated, meta, '~pt', family='binomial')
    assert out['statistics'].reason.iloc[0] == 'complete_or_quasi_separation'
    assert predict_monocle2_models(out).isna().all().all()
    assert fit(zero, meta, family='tobit', censor_limit=-.25)['statistics'].reason.eq('all_censored_boundary').all()
    with pytest.raises(ValueError, match='censor_limit'):
        fit(expr, meta, family='tobit')


def test_gaussian_and_tobit_ml(data):
    expr, meta = data
    rng = np.random.default_rng(411)
    y = pd.DataFrame([.4+meta.pt+.2*meta.nuisance+rng.normal(0,.5,len(meta))], columns=meta.index, index=['g'])
    g = fit(y, meta, '~pt+nuisance', family='gaussian')
    t = fit(10**y, meta, '~pt+nuisance', family='tobit', censor_limit=-5)
    assert t['statistics'].converged.all()
    np.testing.assert_allclose(g['statistics'].loglik, t['statistics'].loglik, atol=1e-8)
    np.testing.assert_allclose(g['statistics'].sigma, t['statistics'].sigma, atol=1e-7)
    np.testing.assert_allclose(10**predict_monocle2_models(g), predict_monocle2_models(t), atol=1e-6)
    out = run_monocle2_model_tests(y, meta, '~pt+nuisance', '~nuisance', family='gaussian', relative_expression=False)
    assert out.full_n_parameters.iloc[0] == 4
    assert out.reduced_n_parameters.iloc[0] == 3
    assert out.df.iloc[0] == 1


def test_numeric_category_explicit(data):
    expr, meta = data
    meta['code'] = np.tile([0, 1, 2], len(meta)//3)
    continuous = fit(expr, meta, '~code')
    categorical = fit(expr, meta, '~C(code)')
    assert continuous['design']['rank'] == 2
    assert categorical['design']['rank'] == 3
    two = meta.group != 'c'
    out = fit(expr.loc[:, two], meta.loc[two], '~pt*group+nuisance')
    # Retained unused categories create a rank deficient design, never hidden drops.
    assert out['statistics'].reason.eq('rank_deficient').all()
    clean = meta.loc[two].copy()
    clean['group'] = clean.group.cat.remove_unused_categories()
    assert fit(expr.loc[:, two], clean)['statistics'].converged.all()


@pytest.mark.parametrize('family', ['gaussian', 'binomial', 'poisson', 'tobit', 'nb_estimated'])
def test_family_dense_sparse_and_diagnostics(data, family):
    expr, meta = data
    rng = np.random.default_rng(823)
    kw = {}
    if family == 'gaussian':
        expr = expr*.13-.8
    elif family == 'binomial':
        expr = pd.DataFrame(rng.binomial(5, .35, size=expr.shape),index=expr.index,columns=expr.columns)
        kw['trials'] = pd.Series(5,index=meta.index)
    elif family == 'tobit':
        expr = 10**(.2*expr-.5)
        expr[expr < 1] = 0
        kw['censor_limit'] = 0
    a = fit(expr, meta, '~pt+group+nuisance',family=family,**kw)
    b = fit_monocle2_models(sparse.csr_matrix(expr),meta,'~pt+group+nuisance',family=family,
                            relative_expression=False,gene_ids=expr.index,cell_ids=expr.columns,**kw)
    assert a['statistics'].converged.all(), a['statistics'].to_string()
    np.testing.assert_allclose(a['statistics'].loglik,b['statistics'].loglik,atol=1e-9)
    np.testing.assert_allclose(predict_monocle2_models(a),predict_monocle2_models(b),atol=1e-8)
    if family == 'nb_estimated':
        assert (a['statistics'].n_parameters == 6).all()
        assert len(a['statistics']['size'].unique()) == 3
        with pytest.raises(ValueError,match='only for nb_fixed'):
            fit(expr,meta,family=family,size=3)
    if family == 'binomial':
        assert ((predict_monocle2_models(a)>0)&(predict_monocle2_models(a)<1)).all().all()
    assert all('fitted' not in m for m in a['models'].values())


@pytest.mark.parametrize('values', [
    [1+2j, 2+3j, 1+4j, 4+2j, 2+1j, 4+3j, 3+2j, 5+1j],
    [True, False, True, False, True, False, True, False],
    [1., 2., np.nan, 4., 2., 4., 3., 5.],
    [1., 2., np.inf, 4., 2., 4., 3., 5.],
])
@pytest.mark.parametrize('storage', ['dense', 'csr', 'csc', 'coo', 'lil', 'dok'])
def test_reject_original_expression_dtype_nonfinite(values, storage):
    expr = pd.DataFrame([values], index=['g'], columns=[f'c{i}' for i in range(8)])
    expr.index = expr.index.map(str)
    expr.columns = [f'c{i}' for i in range(8)]
    meta = pd.DataFrame({'x': np.arange(8)}, index=expr.columns)
    before, before_meta = expr.copy(deep=True), meta.copy(deep=True)
    matrix = expr if storage == 'dense' else getattr(sparse, storage + '_matrix')(expr.to_numpy())
    original = None if storage == 'dense' else matrix.toarray().copy()
    kw = {} if storage == 'dense' else dict(gene_ids=expr.index, cell_ids=expr.columns)
    for operation in (fit_monocle2_models, run_monocle2_model_tests):
        formulas = ('~x',) if operation is fit_monocle2_models else ('~x', '~1')
        with pytest.raises(ValueError, match='finite real nonboolean'):
            operation(matrix, meta, *formulas, family='gaussian', **kw)
    pd.testing.assert_frame_equal(expr, before)
    pd.testing.assert_frame_equal(meta, before_meta)
    if original is not None:
        np.testing.assert_array_equal(matrix.toarray(), original)


@pytest.mark.parametrize('storage', ['dense', 'sparse'])
@pytest.mark.parametrize('family', ['nb_fixed', 'poisson', 'gaussian', 'tobit'])
def test_zero_hint_boundary_isolated_and_no_fake_parameters(storage, family):
    expr = pd.DataFrame([[1, 2, 1, 4, 2, 4, 3, 5], [0]*8], index=['good', 'zero'])
    expr.index = expr.index.map(str)
    expr.columns = [f'c{i}' for i in range(8)]
    meta = pd.DataFrame({'x': np.arange(8)}, index=expr.columns)
    sf = pd.Series(1., index=expr.columns)
    before, before_meta, before_sf = expr.copy(), meta.copy(), sf.copy()
    calls = []
    def hint(mu):
        calls.append(mu)
        return .1 + 1/mu
    kw = dict(family=family)
    if family == 'nb_fixed':
        kw.update(dispersion_function=hint, size_factors=sf)
    if family == 'tobit':
        kw['censor_limit'] = -1.
    matrix = expr
    if storage == 'sparse':
        matrix = sparse.csr_matrix(expr)
        kw.update(gene_ids=expr.index, cell_ids=expr.columns)
    result = run_monocle2_model_tests(matrix, meta, '~x', '~1', return_detail=True, **kw)
    table = result['statistics']
    assert np.isfinite(table.loc['good', ['statistic', 'p_value', 'fdr']].astype(float)).all()
    assert table.loc['zero', ['statistic', 'p_value', 'fdr']].isna().all()
    boundary = {'nb_fixed': 'all_zero_boundary', 'poisson': 'all_zero_boundary',
                'gaussian': 'zero_sigma_boundary', 'tobit': 'all_censored_boundary'}[family]
    assert boundary in table.loc['zero', 'reason']
    for hypothesis in ['full', 'reduced']:
        out = result[hypothesis]
        assert out['models']['zero']['coefficients'] is None
        assert out['coefficients'].loc['zero'].isna().all()
        assert np.isnan(out['statistics'].loc['zero', 'size'])
        if family in ('nb_fixed', 'poisson'):
            assert out['models']['zero']['boundary_loglik'] == 0.
    if family == 'nb_fixed':
        assert calls == [expr.loc['good'].mean()]*2
    pd.testing.assert_frame_equal(expr, before)
    pd.testing.assert_frame_equal(meta, before_meta)
    pd.testing.assert_series_equal(sf, before_sf)
    if storage == 'sparse':
        np.testing.assert_array_equal(matrix.toarray(), before.to_numpy())


@pytest.mark.parametrize('failure', [ValueError, ZeroDivisionError, OverflowError, FloatingPointError,
                                     np.nan, np.inf, 0., -1., True, 1+2j, [0.2], 1e-320])
def test_hint_numeric_failures_are_gene_local_with_complete_bh(failure):
    from sctidy._r_stats import p_adjust_bh
    expr = pd.DataFrame([[1, 2, 1, 4, 2, 4, 3, 5], [2]*8,
                         [2, 4, 1, 3, 6, 2, 4, 7]], index=['good1', 'bad', 'good2'])
    expr.index = expr.index.map(str)
    expr.columns = [f'c{i}' for i in range(8)]
    meta = pd.DataFrame({'x': np.arange(8)}, index=expr.columns)
    before, before_meta = expr.copy(), meta.copy()
    def hint(mu):
        if mu == 2.:
            if isinstance(failure, type):
                raise failure('numeric domain failure')
            return failure
        return .2
    kw = dict(family='nb_fixed', dispersion_function=hint, relative_expression=False)
    result = run_monocle2_model_tests(expr, meta, '~x', '~1', return_detail=True, **kw)
    table = result['statistics']
    assert table.loc['bad', ['statistic', 'p_value', 'fdr']].isna().all()
    assert 'invalid_dispersion_hint' in table.loc['bad', 'reason']
    good = table.loc[['good1', 'good2']]
    assert good.p_value.notna().all()
    np.testing.assert_allclose(good.fdr, p_adjust_bh(good.p_value.to_numpy()))
    filtered = run_monocle2_model_tests(expr, meta, '~x', '~1', fdr_cutoff=.5, **kw)
    pd.testing.assert_frame_equal(filtered, table.loc[table.fdr <= .5])
    for hypothesis in ['full', 'reduced']:
        assert result[hypothesis]['coefficients'].loc['bad'].isna().all()
        assert np.isnan(result[hypothesis]['statistics'].loc['bad', 'size'])
    pd.testing.assert_frame_equal(expr, before)
    pd.testing.assert_frame_equal(meta, before_meta)


@pytest.mark.parametrize('error', [SyntaxError, KeyboardInterrupt, TypeError, RuntimeError])
def test_hint_programming_errors_and_interrupts_propagate(error):
    expr = pd.DataFrame([[1, 2, 1, 4, 2, 4, 3, 5]])
    expr.index = expr.index.map(str)
    expr.columns = [f'c{i}' for i in range(8)]
    meta = pd.DataFrame({'x': np.arange(8)}, index=expr.columns)
    def hint(mu):
        raise error('must propagate')
    with pytest.raises(error, match='must propagate'):
        run_monocle2_model_tests(expr, meta, '~x', '~1', family='nb_fixed', relative_expression=False,
                dispersion_function=hint)


@pytest.mark.parametrize('bad', [True, 1+2j, np.nan, np.inf, [1.], '1'])
@pytest.mark.parametrize('control', ['size', 'tol', 'censor_limit', 'fdr_cutoff'])
def test_adjacent_scalar_validation_no_lossy_coercion(bad, control):
    expr = pd.DataFrame([[1, 2, 1, 4, 2, 4, 3, 5]])
    expr.index = expr.index.map(str)
    expr.columns = [f'c{i}' for i in range(8)]
    meta = pd.DataFrame({'x': np.arange(8)}, index=expr.columns)
    kw = dict(family='gaussian')
    if control == 'size':
        kw.update(family='nb_fixed', relative_expression=False)
    elif control == 'censor_limit':
        kw['family'] = 'tobit'
    kw[control] = bad
    with pytest.raises(ValueError):
        run_monocle2_model_tests(expr, meta, '~x', '~1', **kw)


def test_tobit_uncensored_zero_sigma_not_p_one():
    expr = pd.DataFrame([[3.]*8])
    expr.index = expr.index.map(str)
    expr.columns = [f'c{i}' for i in range(8)]
    meta = pd.DataFrame({'x': np.arange(8)}, index=expr.columns)
    table = run_monocle2_model_tests(expr, meta, '~x', '~1', family='tobit', censor_limit=-1.)
    assert 'zero_sigma_boundary' in table.iloc[0].reason
    assert table[['statistic', 'p_value', 'fdr']].isna().all().all()
