import copy
import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from sctidy.monocle2_beam import (build_monocle2_branch_dataset, run_monocle2_branch_test,
                           identify_monocle2_branch_genes)


def fixture():
    # Root r -> a -> j; j -> b -> c, j -> d -> e (asymmetric PT).
    vertex = ['r', 'a', 'j', 'b', 'c', 'd', 'e']
    near = np.repeat(vertex, 6)
    ids = pd.Index([f'c{i}' for i in range(len(near))])
    pt = np.concatenate([np.linspace(lo, hi, 6) for lo, hi in
                         [(2, 3), (4, 5), (6, 7), (8, 12), (13, 20), (8, 10), (11, 15)]])
    states = np.repeat([1, 1, 1, 2, 2, 3, 3], 6)
    meta = pd.DataFrame({'pseudotime': pt, 'State': states, 'sample': 'synthetic',
                         'unused': np.nan}, index=ids)
    t = dict(cells=meta, nodes=pd.DataFrame(index=vertex),
             edges=pd.DataFrame([('r', 'a'), ('a', 'j'), ('j', 'b'), ('b', 'c'),
                                 ('j', 'd'), ('d', 'e')], columns=['source', 'target']),
             projections=pd.DataFrame({'nearest_vertex': near}, index=ids),
             trajectory_graph={'principal_root': 'r', 'cell_root': ids[0]})
    rng = np.random.default_rng(123)
    mu = np.vstack([10+pt, 15+pt*(states == 2)*4, np.repeat(20., len(ids))])
    counts = pd.DataFrame(rng.negative_binomial(10, 10/(10+mu)),
                          index=['trend', 'branch', 'flat'], columns=ids)
    sf = pd.Series(np.linspace(.8, 1.2, len(ids)), index=ids)
    return t, counts, sf


def build(**kwargs):
    t, x, sf = fixture()
    return build_monocle2_branch_dataset(t, x, size_factors=sf, **kwargs)


def test_duplicate_membership_stretch_and_metadata():
    t, x, sf = fixture()
    saved = copy.deepcopy(t)
    d = build_monocle2_branch_dataset(t, x, size_factors=sf)
    assert sparse.isspmatrix_csr(d['counts'])
    assert d['topology']['branch_points'].to_dict('list') == {'ordinal': [1], 'node_id': ['j']}
    assert d['topology']['common_ancestor_cells'] == x.columns[:18].tolist()
    assert len(d['cell_ids']) == 60
    for original, n in d['original_cell_mapping'].value_counts().items():
        assert n == (2 if original in x.columns[:18] else 1)
    np.testing.assert_array_equal(d['counts'].toarray(), x.loc[:, d['original_cell_mapping']].to_numpy())
    np.testing.assert_array_equal(d['size_factors'], sf.loc[d['original_cell_mapping']])
    m = d['metadata']
    np.testing.assert_array_equal(m.pseudotime, t['cells'].loc[m.original_cell_id].pseudotime)
    assert m.beam_weight.eq(1).all() and m.unused.isna().all()
    assert m.beam_pseudotime.min() == 10  # no root subtraction
    assert m.groupby('Branch', observed=True).beam_pseudotime.max().eq(100).all()
    k = m.index[m.original_cell_id == 'c30'][0]
    expected = ((8-7)*(20-7)/(15-7)+7)*5
    assert m.loc[k, 'beam_pseudotime'] == pytest.approx(expected)
    for key in ('cells', 'nodes', 'edges', 'projections'):
        pd.testing.assert_frame_equal(t[key], saved[key])


def test_sequential_split():
    d = build(progenitor_method='sequential_split', stretch=False)
    m = d['metadata']
    assert len(m) == 43 and m.index[-1] == 'duplicate_root'
    assert m.original_cell_id.iloc[-1] == 'c0' and m.Branch.iloc[-1] == 'd'
    assert m.Branch.iloc[:18].tolist() == ['b', 'd']*9
    np.testing.assert_array_equal(m.pseudotime, m.beam_pseudotime)


def test_states_paths_and_swap_invariance():
    a = build(branch_states=[2, 3], branch_labels=['A', 'B'])
    b = build(branch_states=[3, 2], branch_labels=['B', 'A'])
    assert a['topology']['terminal_nodes'] == ['c', 'e']
    sa = run_monocle2_branch_test(a, dispersion_function=lambda m: .1+1/m)
    sb = run_monocle2_branch_test(b, dispersion_function=lambda m: .1+1/m)
    assert sa.p_value.notna().all(), sa.reason
    np.testing.assert_allclose(sa.p_value, sb.p_value, rtol=1e-7, atol=1e-10)
    assert sa.df.eq(4).all()
    np.testing.assert_allclose(sa.raw_rounded_mean, a['counts'].mean(axis=1).A.ravel())
    assert sa.attrs['beam_details']['diagnostics']['beam']
    assert sa.attrs['beam_details']['predictions'].group.isin(['A', 'B']).all()


def test_dense_sparse_gene_order_and_collision():
    t, x, sf = fixture()
    t['cells']['Branch'] = 'input'; t['cells']['original_cell_id'] = 'original'
    t['cells']['beam_pseudotime'] = 999
    x.columns = ['duplicate_1_1'] + x.columns[1:].tolist()
    old = t['cells'].index
    t['cells'].index = x.columns
    t['projections'].index = x.columns
    t['trajectory_graph']['cell_root'] = x.columns[0]
    sf.index = x.columns
    d = build_monocle2_branch_dataset(t, x, size_factors=sf)
    assert d['cell_ids'].is_unique and '_duplicate_1_1' in d['cell_ids']
    assert d['metadata']['metadata:Branch'].eq('input').all()
    assert d['metadata']['metadata:beam_pseudotime'].eq(999).all()
    e = build_monocle2_branch_dataset(t, sparse.csr_matrix(x.to_numpy()[::-1]),
                                      size_factors=sf, gene_ids=x.index[::-1], cell_ids=x.columns)
    np.testing.assert_array_equal(e['counts'].toarray(), d['counts'].toarray()[::-1])
    a = run_monocle2_branch_test(d, dispersion_function=lambda m: .2)
    b = run_monocle2_branch_test(e, dispersion_function=lambda m: .2)
    np.testing.assert_allclose(a.p_value, b.loc[a.index].p_value)


@pytest.mark.parametrize('bad', [True, 1+2j, np.nan, -1])
def test_invalid_counts(bad):
    t, x, sf = fixture()
    x = x.astype(object); x.iloc[0, 0] = bad
    with pytest.raises(ValueError):
        build_monocle2_branch_dataset(t, x, size_factors=sf)


@pytest.mark.parametrize('kwargs', [dict(branch_point=0), dict(branch_point=True),
    dict(branch_point='missing'), dict(branch_states=[2, 99]), dict(branch_states=[2, 2]),
    dict(branch_states=[1, 2]), dict(branch_states=[2, 3], branch_point=1),
    dict(branch_labels=['A', 'A']), dict(stretch=1)])
def test_invalid_selection(kwargs):
    with pytest.raises(ValueError):
        build(**kwargs)


def test_structural_rejections():
    t, x, sf = fixture()
    def check():
        return build_monocle2_branch_dataset(t, x, size_factors=sf)
    t['cells'].loc[x.columns[:18], 'pseudotime'] = 100
    with pytest.raises(ValueError, match='coverage'): check()
    t, x, sf = fixture()
    t['projections'].loc[x.columns[:18], 'nearest_vertex'] = 'b'
    with pytest.raises(ValueError, match='root-State'): check()
    t, x, sf = fixture()
    t['nodes'].loc['f', :] = []
    t['edges'].loc[len(t['edges'])] = ['j', 'f']
    with pytest.raises(ValueError, match='trifurcation'): check()
    with pytest.raises(ValueError, match='binary'):
        build_monocle2_branch_dataset(t, x, size_factors=sf, branch_states=[2, 3])


def test_all_genes_zero_failure_and_description_original_means():
    t, x, sf = fixture()
    x.loc['zero'] = 0
    d = build_monocle2_branch_dataset(t, x, size_factors=sf)
    s = run_monocle2_branch_test(d, dispersion_function=lambda m: .2)
    assert s.index.tolist() == x.index.tolist()
    assert s.loc['zero', 'reason'] == 'all_zero_boundary'
    out = identify_monocle2_branch_genes(t, x, size_factors=sf, state_values=[2, 3],
                                         dispersion_function=lambda m: .2)
    for j, state in enumerate([2, 3]):
        mask = t['cells'].State == state
        np.testing.assert_allclose(out[f'mean_group{j+1}'], x.loc[:, mask].div(sf[mask]).mean(axis=1))
    np.testing.assert_allclose(out.fdr, s.fdr)
    d['metadata']['beam_pseudotime'] = 1.
    failure = run_monocle2_branch_test(d, dispersion_function=lambda m: .2)
    assert failure.p_value.isna().all()


@pytest.mark.parametrize('as_sparse', [False, True])
def test_runner_direct_preprocessing_counts(as_sparse):
    t, x, sf = fixture()
    raw = sparse.csr_matrix(x.to_numpy()) if as_sparse else x.to_numpy()
    t.update(size_factors=sf, preprocessing=dict(counts=raw, gene_ids=x.index,
                                                 cell_ids=x.columns, size_factors=sf))
    d = build_monocle2_branch_dataset(t)
    np.testing.assert_array_equal(d['counts'].toarray(), build()['counts'].toarray())
    out = identify_monocle2_branch_genes(t, state_values=[2, 3], dispersion_function=lambda m: .2)
    assert out.index.tolist() == x.index.tolist()


def test_linear_root_unknown_and_nonfinite():
    t, x, sf = fixture()
    t['edges'] = pd.DataFrame(list(zip(['r','a','j','b','c','d'],['a','j','b','c','d','e'])),
                              columns=['source','target'])
    with pytest.raises(ValueError, match='linear'):
        build_monocle2_branch_dataset(t, x, size_factors=sf)
    t, x, sf = fixture()
    t['trajectory_graph']['principal_root'] = 'a'
    with pytest.raises(ValueError, match='root-State'):
        build_monocle2_branch_dataset(t, x, size_factors=sf)
    for value in [np.nan, True, 2+1j]:
        t, x, sf = fixture()
        t['cells']['pseudotime'] = value
        with pytest.raises(ValueError):
            build_monocle2_branch_dataset(t, x, size_factors=sf)
    for value in [0, np.nan, True, 1+2j]:
        t, x, sf = fixture()
        sf = pd.Series(value, index=sf.index)
        with pytest.raises(ValueError):
            build_monocle2_branch_dataset(t, x, size_factors=sf)


def test_no_common_ancestors_and_insufficient_coverage():
    t, x, sf = fixture()
    # root/junction path exists but no cells map there. root State still has root
    # leaf candidate via a root-mapped cell outside selected State paths is not
    # possible: root cell must be shared. Reject explicitly before any fake fit.
    t['projections']['nearest_vertex'] = np.where(np.arange(len(x.columns)) % 2, 'c', 'e')
    with pytest.raises(ValueError, match='root-State'):
        build_monocle2_branch_dataset(t, x, size_factors=sf)
    d = build()
    m = d['metadata']
    m.loc[m.Branch == 'b', 'beam_pseudotime'] = 10.
    s = run_monocle2_branch_test(d, dispersion_function=lambda mean: .2)
    assert s.p_value.isna().all()
    assert s.reason.notna().all()


def test_fractional_explicit_and_unit_hint_recalculation():
    t, x, sf = fixture()
    x = x + .2
    with pytest.raises(ValueError, match='noninteger'):
        build_monocle2_branch_dataset(t, x, size_factors=sf)
    d = build_monocle2_branch_dataset(t, x, size_factors=sf, count_mode='rounded_reference')
    seen = []
    def dispersion(mean):
        seen.append(mean)
        return .1+1/mean
    s = run_monocle2_branch_test(d, dispersion_function=dispersion)
    expected = np.rint(d['counts'].toarray()).mean(axis=1)
    np.testing.assert_array_equal(seen, expected)
    np.testing.assert_allclose(s.dispersion, .1+1/expected)
    assert not np.allclose(expected, np.rint(x.to_numpy()).mean(axis=1))


def test_existing_ordering_to_plotnine_example():
    import runpy
    from pathlib import Path
    run = runpy.run_path(str(Path(__file__).resolve().parents[1] / 'examples/monocle2_beam_example.py'))
    result = run['run_example']()
    assert result['statistics'].p_value.notna().all()
