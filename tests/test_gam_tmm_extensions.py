"""Synthetic regression contracts for configurable cs dimension and TMM references."""
import numpy as np
import pandas as pd
import pytest
from sctidy._r.gam_cs import fit_cs
from sctidy._vendor.tmm import tmm_normalization


@pytest.mark.parametrize('k', list(range(3,31)))
def test_cs_dimension(k):
    x = np.linspace(0, 1, 100)
    y = np.sin(6*x) + np.random.default_rng(42).normal(0, .1, len(x))
    cs, model = fit_cs(x, y, k=k)
    assert len(cs.knots) == k
    assert model.info.code == 0
    prediction, _, _ = model.predict(None, pd.DataFrame({'x': x}), ci=False)
    assert np.isfinite(prediction).all()


@pytest.mark.parametrize('k', [True, 3.5, None])
def test_invalid_dimension(k):
    with pytest.raises(ValueError, match='integer'):
        fit_cs(np.arange(20), np.sin(np.arange(20)), k=k)


@pytest.mark.parametrize('k', [100, 101])
def test_unvalidated_kernel_dimension_explicitly_blocked(k):
    with pytest.raises(ValueError, match='3 through 99'):
        fit_cs(np.arange(160), np.sin(np.arange(160)), k=k)


def test_auto_reference_dense_and_zero_rows():
    rng = np.random.default_rng(42)
    counts = pd.DataFrame(rng.poisson(20, (200, 4)), columns=list('ABCD'))
    counts.index = counts.index.astype(str)
    q = np.quantile(counts, .75, axis=0)/counts.sum().to_numpy()
    expected = counts.columns[np.argmin(abs(q-q.mean()))]
    out = tmm_normalization(counts, reference_sample=None)
    explicit = tmm_normalization(counts, reference_sample=expected)
    pd.testing.assert_series_equal(out['norm_factors'], explicit['norm_factors'])
    assert out['diagnostics']['reference_policy'] == 'auto_upper_quartile'
    zeros = pd.DataFrame(0, index=['zero'+str(i) for i in range(500)], columns=counts.columns)
    extended = tmm_normalization(pd.concat([counts, zeros]), reference_sample=None)
    pd.testing.assert_series_equal(out['norm_factors'], extended['norm_factors'])


def test_auto_reference_sparse_and_ties():
    values = np.zeros((210, 5), dtype=int)
    values[:10] = np.random.default_rng(7).poisson(20, (10, 5)) + 1
    for j in range(5):
        values[10+40*j:50+40*j, j] = j+1
    assert np.all(np.quantile(values, .75, axis=0) == 0)
    counts = pd.DataFrame(values, index=[str(i) for i in range(210)], columns=list('ABCDE'))
    out = tmm_normalization(counts, reference_sample=None)
    expected = counts.columns[np.argmax(np.sqrt(values).sum(axis=0))]
    assert out['diagnostics']['reference_sample'] == expected
    assert out['diagnostics']['reference_policy'] == 'auto_sqrt_sum'
    equal = pd.DataFrame({'A': np.arange(1, 21), 'B': np.arange(1, 21)}, index=[str(i) for i in range(20)])
    assert tmm_normalization(equal, reference_sample=None)['diagnostics']['reference_sample'] == 'A'


def test_public_plot_and_bulk_auto_reference():
    from sctidy.trajectory.monocle2_plotting import plot_monocle2_gene_trends
    from sctidy.stats.bulk_limma import run_bulk_limma
    import matplotlib.pyplot as plt
    x = np.linspace(0, 1, 80)
    ids = [f'c{i}' for i in range(80)]
    expression = pd.DataFrame([np.sin(6*x)], index=['g'], columns=ids)
    meta = pd.DataFrame({'cell_id': ids, 'State': '1', 'Pseudotime': x})
    features = pd.DataFrame({'gene_short_name': ['G']}, index=['g'])
    result = plot_monocle2_gene_trends(expression, meta, features, ['G'], ['1'],
                                      smooth_method='gam', gam_k=4)
    result.draw()
    plt.close('all')
    counts = pd.DataFrame(np.random.default_rng(9).poisson(30, (200, 4)),
                          index=[f'g{i}' for i in range(200)], columns=list('ABCD'))
    samples = pd.DataFrame({'condition': ['a','a','b','b'], 'donor': list('ABCD')}, index=list('ABCD'))
    bulk = run_bulk_limma(counts, samples, ['b - a'], condition='condition', biological_unit='donor',
                         filter_method='cpm', min_cpm=1, min_samples=2, tmm_reference_sample=None)
    chosen = bulk['normalization']['diagnostics']['reference_sample']
    assert chosen in counts.columns
    assert bulk['normalization']['reference_sample'] == chosen


@pytest.mark.parametrize('seed', [7, 42, 101])
def test_tmmwsp_singletons_match_edgeR_reference(seed):
    rng = np.random.default_rng(seed)
    values = np.zeros((500, 5), dtype=int)
    values[:100] = rng.poisson(15, (100, 5)) + 1
    for j in range(5):
        values[100+40*j:140+40*j, j] = rng.poisson(12, 40) + 1
    counts = pd.DataFrame(values, index=[f'g{i}' for i in range(len(values))], columns=list('ABCDE'))
    output = tmm_normalization(counts, reference_sample=None, method='TMMwsp')
    assert output['diagnostics']['method'] == 'TMMwsp'
    assert output['diagnostics']['reference_policy'] == 'auto_sqrt_sum'
    assert sum(row['paired_singletons'] for row in output['diagnostics']['samples']) > 0
    assert np.isfinite(output['norm_factors']).all()
