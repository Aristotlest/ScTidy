import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from scipy.cluster.hierarchy import cut_tree
from sctidy.trajectory.monocle2_heatmap import (
    _prepare,
    prepare_monocle2_pseudotime_heatmap,
    prepare_monocle2_branched_heatmap,
    plot_monocle2_heatmap,
)
from sctidy.trajectory.monocle2_smooth import fit_monocle2_gene_trends


def fixture():
    t = np.linspace(2, 12, 60)
    c = [f'c{i}' for i in range(len(t))]
    x = pd.DataFrame(np.rint([10+4*t, 100-5*t, 10+2*(t-6)**2, np.full(len(t), 8), np.zeros(len(t))]),
        index=['up', 'down', 'curve', 'constant', 'zero'], columns=c)
    return x, pd.DataFrame({'Pseudotime': t, 'unused': [np.nan]*len(t)}, index=c), pd.Series(1., index=c)


def test_scale_independent_oracle_modules_and_bad_rows():
    x = pd.DataFrame([[0, 1, 3, 7], [7, 3, 1, 0], [0, 2, 4, 8], [2]*4,
                      [np.nan]*4, [0]*4], index=['a', 'b', 'c', 'constant', 'missing', 'zero'], columns=['x','y','z','w'])
    cm = pd.DataFrame(dict(Pseudotime=[2,3,4,5], branch='trajectory', region='trajectory'), index=pd.Index(x.columns, name='column_id'))
    r = _prepare(x, cm, genes=x.index.tolist(), n_clusters=2,
        symbols=pd.Series(['dup', 'dup', 'c', 'd', 'e', 'f'], index=x.index))
    z = np.log10(x.loc[['a', 'b', 'c']].to_numpy()+1)
    expected = (z-z.mean(axis=1)[:, None])/z.std(axis=1, ddof=1)[:, None]
    np.testing.assert_allclose(r['matrix'].loc[['a','b','c']], expected)
    np.testing.assert_allclose(r['row_distance'], (1-np.corrcoef(expected))/2, atol=1e-15)
    modules = r['gene_modules'].module
    assert modules.a == modules.c and modules.a != modules.b
    assert r['gene_modules'].symbol.tolist().count('dup') == 2
    assert r['diagnostics']['row_diagnostics'].loc['missing','reason'] == 'all_missing_prediction'
    assert set(r['matrix'].index) == {'a','b','c'}


def test_sparse_selected_first_no_mutation_reuse_and_draw():
    x, m, sf = fixture()
    before = x.copy(deep=True)
    kw = dict(genes=['up','down','curve','constant','zero'], size_factors=sf,
              dispersion_function=lambda mu:.1, n_grid_points=30, n_clusters=2)
    r = prepare_monocle2_pseudotime_heatmap(x, m, **kw)
    s = prepare_monocle2_pseudotime_heatmap(sparse.csr_matrix(x), m,
        gene_ids=x.index, cell_ids=x.columns, **kw)
    np.testing.assert_allclose(r['matrix'], s['matrix'])
    pd.testing.assert_frame_equal(x, before)
    assert 'zero' not in r['matrix'].index
    assert 'constant' not in r['matrix'].index
    d = fit_monocle2_gene_trends(x, m, size_factors=sf, dispersion_function=lambda mu:.1)
    reuse = prepare_monocle2_pseudotime_heatmap(d, genes=['up','down','curve'], n_grid_points=30, n_clusters=2)
    np.testing.assert_allclose(r['matrix'].loc[reuse['matrix'].index], reuse['matrix'])
    import matplotlib.pyplot as plt
    fig = plot_monocle2_heatmap(r).draw()
    plt.close(fig)


def test_branched_layout_true_anchor_and_draw():
    t = [2., 3., 5., 9.]
    p = pd.DataFrame([dict(gene_id=g, group=b, Pseudotime=v,
        fitted_mean=(v if g == 'up' else 12-v)*(1 if b == 'A' else 2))
        for g in ['up','down'] for b in ['A','B'] for v in t])
    r = prepare_monocle2_branched_heatmap(p, genes=['up','down'], grid=t,
        ancestor_anchor=3., n_clusters=2)
    np.testing.assert_allclose(r['column_metadata'].Pseudotime, [9,5,3,2,2,3,5,9])
    assert r['column_metadata'].region.tolist() == ['A','A','Pre-branch','Pre-branch','Pre-branch','Pre-branch','B','B']
    np.testing.assert_allclose(r['smoothed_matrix'].loc['up'], [9,5,3,2,4,6,10,18])
    import matplotlib.pyplot as plt
    fig = plot_monocle2_heatmap(r).draw()
    plt.close(fig)


@pytest.mark.parametrize('kwargs', [{'genes':['unknown']}, {'genes':[]},
    {'genes':['up','up']}, {'genes':['up'], 'pseudocount':0},
    {'genes':['up'], 'scale_min':4}, {'genes':['up'], 'n_clusters':True}])
def test_errors(kwargs):
    x, m, sf = fixture()
    with pytest.raises(ValueError):
        prepare_monocle2_pseudotime_heatmap(x, m, size_factors=sf,
            dispersion_function=lambda mu:.1, **kwargs)
