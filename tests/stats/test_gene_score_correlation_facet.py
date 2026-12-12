"""facet_column sync for gene-score correlation (R grouping = unique(c(group_column, facet_column)))."""
import copy
import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy.stats import pearsonr, spearmanr

from sctidy.stats.gene_score_correlation import calculate_gene_score_correlation, correlate_gene_scores
from sctidy.stats.gene_score_correlation_plotting import plot_gene_score_correlation


def scores():
    rng = np.random.default_rng(7)
    n = 48
    return pd.DataFrame({
        'cell_id': [f'c{i}' for i in range(n)],
        'celltype': ['T'] * 24 + ['B'] * 24,
        'sample': (['s1'] * 4 + ['s2'] * 4 + ['s3'] * 4) * 4,
        # facet appearance order: ctl first, but factor levels put trt first.
        'cond': pd.Categorical((['ctl'] * 12 + ['trt'] * 12) * 2, categories=['trt', 'unused', 'ctl']),
        'tissue': ['lung', 'gut', 'lung', 'gut'] * 12,
        'one': rng.normal(size=n), 'two': rng.normal(size=n)})


@pytest.mark.parametrize('method', ['spearman', 'pearson'])
def test_gene_score_facet_correlation_within_group_x_facet(method):
    frame = scores(); before = copy.deepcopy(frame)
    r = correlate_gene_scores(frame, score_names=['one', 'two'], groupby='celltype',
                              sample_column='sample', correlation_method=method, facet_column='tissue')
    c = r['correlation']
    assert c.columns.tolist() == ['celltype', 'tissue', 'n_cells', 'correlation', 'r_squared', 'p_value', 'reason']
    assert len(c) == 4  # 2 groups x 2 facets
    # R lex.order nesting: group appearance, then facet appearance.
    assert list(zip(c.celltype, c.tissue.astype(str))) == [('T', 'lung'), ('T', 'gut'), ('B', 'lung'), ('B', 'gut')]
    test = spearmanr if method == 'spearman' else pearsonr
    for row in c.itertuples():
        part = frame.loc[(frame.celltype == row.celltype) & (frame.tissue == row.tissue)]
        exp = test(part.one, part.two)
        np.testing.assert_allclose([row.correlation, row.p_value], [exp.statistic, exp.pvalue])
        np.testing.assert_allclose(row.r_squared, pearsonr(part.one, part.two).statistic ** 2)
        assert row.n_cells == 12
    s = r['sample_scores']
    assert s.columns.tolist() == ['celltype', 'tissue', 'sample', 'n_cells', 'one', 'two']
    assert len(s) == 12 and s.n_cells.eq(4).all()
    for row in s.itertuples():
        part = frame.loc[(frame.celltype == row.celltype) & (frame.tissue == row.tissue) & (frame['sample'] == row.sample)]
        np.testing.assert_allclose([row.one, row.two], part[['one', 'two']].mean())
    sc = r['sample_correlation']
    assert len(sc) == 4 and sc.n_samples.eq(3).all()
    for row in sc.itertuples():
        part = s.loc[(s.celltype == row.celltype) & (s.tissue == row.tissue)]
        exp = test(part.one, part.two)
        np.testing.assert_allclose([row.correlation, row.p_value], [exp.statistic, exp.pvalue])
    assert r['parameters']['facet_column'] == 'tissue'
    for table in (r['cell_scores'], c, s, sc):
        assert list(table.tissue.cat.categories) == ['lung', 'gut']
    pd.testing.assert_frame_equal(frame, before)


def test_gene_score_facet_only_and_factor_levels():
    frame = scores()
    r = correlate_gene_scores(frame, score_names=['one', 'two'], facet_column='cond')
    c = r['correlation']
    assert c.columns.tolist()[0] == 'cond' and len(c) == 2
    assert list(c.cond.cat.categories) == ['trt', 'ctl']  # droplevels on factor levels
    assert c.cond.astype(str).tolist() == ['ctl', 'trt']  # rows in appearance order (R split)
    for row in c.itertuples():
        part = frame.loc[frame.cond == row.cond]
        np.testing.assert_allclose(row.correlation, spearmanr(part.one, part.two).statistic)
    p = plot_gene_score_correlation(r)
    assert list(p.facet.vars) == ['facet']
    p.draw()
    assert len(p.layout.layout) == 2


def test_gene_score_facet_equal_to_group_dedups():
    frame = scores()
    r = correlate_gene_scores(frame, score_names=['one', 'two'], groupby='tissue', facet_column='tissue')
    assert r['correlation'].columns.tolist()[:2] == ['tissue', 'n_cells'] and len(r['correlation']) == 2


@pytest.mark.parametrize('sample_level', [False, True])
def test_gene_score_facet_plot_wrap_group_x_facet(sample_level):
    r = correlate_gene_scores(scores(), score_names=['one', 'two'], groupby='celltype',
                              sample_column='sample', facet_column='tissue')
    p = plot_gene_score_correlation(r, sample_level=sample_level, plot_n_columns=2)
    assert list(p.facet.vars) == ['facet', '_facet'] and p.facet._ncol == 2
    labels = p.layers[-1]._data
    assert len(labels) == 4
    assert list(zip(labels.facet, labels['_facet'].astype(str))) == [('T', 'lung'), ('T', 'gut'), ('B', 'lung'), ('B', 'gut')]
    p.draw()
    assert len(p.layout.layout) == 4 and p.layout.layout['COL'].max() == 2


def test_gene_score_facet_fit_only_for_defined_cells():
    frame = scores()
    frame.loc[(frame.celltype == 'B') & (frame.tissue == 'gut'), 'two'] = 1.0  # constant score
    r = correlate_gene_scores(frame, score_names=['one', 'two'], groupby='celltype', facet_column='tissue')
    row = r['correlation'].set_index(['celltype', r['correlation'].tissue.astype(str)]).loc[('B', 'gut')]
    assert row.reason == 'constant_score' and np.isnan(row.correlation)
    p = plot_gene_score_correlation(r)
    fit = p.layers[1]._data
    assert len(fit) == 36
    assert not ((fit.facet == 'B') & (fit['_facet'].astype(str) == 'gut')).any()
    p.draw()


def test_gene_score_facet_none_regression():
    frame = scores()
    r0 = correlate_gene_scores(frame, score_names=['one', 'two'], groupby='celltype', sample_column='sample')
    r1 = correlate_gene_scores(frame, score_names=['one', 'two'], groupby='celltype', sample_column='sample',
                               facet_column=None)
    assert 'facet_column' not in r0['parameters'] and r0['parameters'] == r1['parameters']
    for key in ('cell_scores', 'correlation', 'sample_scores', 'sample_correlation'):
        pd.testing.assert_frame_equal(r0[key], r1[key])
    assert r0['correlation'].columns.tolist() == ['celltype', 'n_cells', 'correlation', 'r_squared', 'p_value', 'reason']
    p = plot_gene_score_correlation(r0)
    assert list(p.facet.vars) == ['facet'] and '_facet' not in p.data


def test_gene_score_facet_validation_errors():
    frame = scores()
    frame['with_na'] = ['a'] * 47 + [None]
    frame['blank'] = ['a'] * 47 + [' ']
    frame['nonscalar'] = [[i] for i in range(48)]
    frame['reason'] = 'x'
    for column in ['missing', '', '  ', 3, ['tissue'], 'with_na', 'blank', 'nonscalar', 'one', 'reason']:
        with pytest.raises(ValueError):
            correlate_gene_scores(frame, score_names=['one', 'two'], facet_column=column)


def test_calculate_gene_score_facet_passthrough_and_validation():
    rng = np.random.default_rng(3)
    obs = scores().set_index('cell_id').drop(columns=['one', 'two'])
    a = ad.AnnData(X=rng.integers(0, 8, (48, 10)).astype(float), obs=obs,
                   var=pd.DataFrame(index=[f'g{i}' for i in range(10)]))
    before = a.copy()
    r = calculate_gene_score_correlation(a, ['g0', 'g1', 'g2'], ['g3', 'g4', 'g5'], groupby='celltype',
                                         facet_column='tissue', max_rank=10)
    c = r['correlation']
    assert len(c) == 4 and r['parameters']['facet_column'] == 'tissue'
    cells = r['cell_scores']
    for row in c.itertuples():
        part = cells.loc[(cells.celltype == row.celltype) & (cells.tissue == row.tissue)]
        np.testing.assert_allclose(row.correlation, spearmanr(part.score1, part.score2).statistic)
    r0 = calculate_gene_score_correlation(a, ['g0', 'g1', 'g2'], ['g3', 'g4', 'g5'], groupby='celltype', max_rank=10)
    assert 'facet_column' not in r0['parameters']
    pd.testing.assert_frame_equal(a.obs, before.obs)
    np.testing.assert_array_equal(a.X, before.X)
    bad = a.copy(); bad.obs['blank'] = ['x'] * 47 + ['']
    for column in ['missing', 'blank']:
        with pytest.raises(ValueError):
            calculate_gene_score_correlation(bad, ['g0'], ['g3'], facet_column=column)
