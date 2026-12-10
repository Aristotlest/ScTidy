'''Seurat-exact options: LogNormalize (flavor='seurat'), split-layer HVG consensus
(batch_combine='seurat'), and presto p-values below the double underflow limit.

Oracles: tests/fixtures/seurat_cell_cycle/fixture data_* (Seurat 6.0.1 NormalizeData) and
tests/fixtures/seurat_vst/fixture vst_split_* (benchmarks/seurat_vst/exporter_split.R,
Seurat 6.0.1 FindVariableFeatures on split layers + VariableFeatures consensus).
'''
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import io, sparse

from sctidy import scanpy_workflow as w
from sctidy.sc_markers import _presto_pvalues

FIX = Path(__file__).resolve().parent / 'fixtures'
CC = FIX / 'seurat_cell_cycle' / 'fixture'
VST = FIX / 'seurat_vst' / 'fixture'


def _cc_counts():
    import anndata as ad
    counts = sparse.csr_matrix(io.mmread(CC / 'counts.mtx')).T.tocsr()   # cells x genes
    genes = (CC / 'genes.txt').read_text().split()
    cells = pd.read_csv(CC / 'cells.tsv', sep='\t')
    a = ad.AnnData(sparse.csr_matrix(counts.shape), obs=pd.DataFrame(index=cells['cell'].to_numpy()),
                   var=pd.DataFrame(index=genes))
    a.layers['counts'] = counts.astype(np.int64)
    return a


def _cc_seurat_data():
    genes = (CC / 'genes.txt').read_text().split()
    cells = pd.read_csv(CC / 'cells.tsv', sep='\t')
    x = np.fromfile(CC / 'data_x.f64', dtype='<f8')
    i = np.fromfile(CC / 'data_i.i32', dtype='<i4')
    p = np.fromfile(CC / 'data_p.i32', dtype='<i4')
    return sparse.csc_matrix((x, i, p), shape=(len(genes), len(cells))).T.tocsr()


def test_seurat_lognormalize_is_bitwise_seurat_601():
    a = w.normalize_log1p(_cc_counts(), source='layer:counts', target_sum=1e4, flavor='seurat')
    got, ref = a.layers['lognorm'].tocsr(), _cc_seurat_data()
    got.sort_indices(); ref.sort_indices()
    assert np.array_equal(got.indptr, ref.indptr) and np.array_equal(got.indices, ref.indices)
    assert np.array_equal(got.data, ref.data)
    assert a.uns['sctidy']['scanpy_workflow']['normalize_log1p']['flavor'] == 'seurat'


def test_seurat_flavor_is_the_default_and_close_to_scanpy():
    a = _cc_counts()
    default = w.normalize_log1p(a, source='layer:counts')
    explicit = w.normalize_log1p(a, source='layer:counts', flavor='seurat')
    scanpy = w.normalize_log1p(a, source='layer:counts', flavor='scanpy')
    assert default.uns['sctidy']['scanpy_workflow']['normalize_log1p']['flavor'] == 'seurat'
    assert (default.layers['lognorm'] != explicit.layers['lognorm']).nnz == 0
    np.testing.assert_allclose(default.layers['lognorm'].toarray(), scanpy.layers['lognorm'].toarray(),
                               rtol=1e-14, atol=0)


def test_seurat_lognormalize_compiled_kernel_equals_scalar_log1p(monkeypatch):
    # The numba loop must give the same bits as the per-element C log1p reference path, including
    # non-integer values, tiny scaled values (log1p's accurate range), empty cells and explicit zeros.
    import math
    rng = np.random.default_rng(7)
    m = sparse.random(300, 2000, density=0.05, format='csr', random_state=rng,
                      data_rvs=lambda n: np.exp(rng.uniform(-30, 8, n)))
    m[5] = 0
    m = sparse.csr_matrix(m); m.data[:50] = 0.0       # explicit zeros are dropped by both paths
    assert w._lognorm_kernel() is not None
    fast = w._seurat_log_normalize(m, 10000)
    monkeypatch.setattr(w, '_LOGNORM_KERNEL', [None])
    slow = w._seurat_log_normalize(m, 10000)
    assert np.array_equal(fast.indptr, slow.indptr) and np.array_equal(fast.indices, slow.indices)
    assert np.array_equal(fast.data.view(np.uint64), slow.data.view(np.uint64))
    x = np.exp(np.linspace(-40, 40, 200001))          # scaled values from ~1e-18 to ~1e+3
    out = np.empty_like(x)
    monkeypatch.setattr(w, '_LOGNORM_KERNEL', [])
    w._lognorm_kernel()(np.array([0, x.size], dtype=np.int64), x, 1e4, out)
    total = 0.0
    for v in x.tolist():                               # plain sequential sum (builtin sum() compensates)
        total += v
    mult = 1e4 / total
    want = np.array([math.log1p(v * mult) for v in x])
    assert np.array_equal(out.view(np.uint64), want.view(np.uint64))


def _bits_equal(x, y):
    return (x.shape == y.shape and x.indptr.dtype == y.indptr.dtype and x.indices.dtype == y.indices.dtype
            and np.array_equal(x.indptr, y.indptr) and np.array_equal(x.indices, y.indices)
            and x.data.dtype == y.data.dtype and np.array_equal(x.data.view(np.uint64), y.data.view(np.uint64)))


def _repeated_counts(dtype, seed=11):
    # Mostly small, heavily repeated counts (the per-cell log1p cache) plus values above the
    # cache size (direct path); one empty cell.
    rng = np.random.default_rng(seed)
    big = lambda n: np.where(rng.random(n) < 0.02, rng.integers(900, 5000, n), rng.geometric(0.4, n))
    m = sparse.random(400, 1500, density=0.04, format='csr', random_state=rng, data_rvs=big)
    m = sparse.csr_matrix(m); m[7] = 0; m = sparse.csr_matrix(m); m.eliminate_zeros(); m.sort_indices()
    assert m.has_canonical_format and m[7].nnz == 0 and m.data.max() >= w._LOGNORM_MEMO
    return m.astype(dtype)


@pytest.mark.parametrize('dtype', [np.int64, np.int32, np.float32, np.float64])
def test_fused_lognormalize_equals_general_path(dtype):
    m = _repeated_counts(dtype)
    fused, zero, finite = w._seurat_log_normalize_source(m, 10000)
    assert zero == 1 and finite
    ref = w._seurat_log_normalize(m.astype(np.int64).astype(np.float64), 10000)   # _counts route
    assert _bits_equal(fused, ref)
    assert not any(np.shares_memory(x, y) for x in (fused.data, fused.indices, fused.indptr)
                   for y in (m.data, m.indices, m.indptr))


def test_fused_lognormalize_hands_other_input_to_general_path():
    m = _repeated_counts(np.float64)
    def edit(f):
        x = m.copy(); f(x); return x
    def unsort(x):
        s, e = x.indptr[0], x.indptr[1]
        x.indices[s:e] = x.indices[s:e][::-1].copy(); x.data[s:e] = x.data[s:e][::-1].copy()
        x.has_sorted_indices = False
    others = [edit(lambda x: x.data.__setitem__(3, 0)), edit(unsort), m.astype(np.int16), m.tocsc(), m.toarray()]
    others += [edit(lambda x, v=v: x.data.__setitem__(5, v)) for v in (0.5, -1.0, np.nan, np.inf, 2.0**63)]
    others.append(sparse.csr_matrix(np.full((2, 3), 2.0**62)))                      # overflow bound
    for other in others:
        assert w._seurat_log_normalize_source(other, 10000) is None


def test_public_lognormalize_invalid_counts_raise_as_before():
    a = _cc_counts()
    for v in (0.5, -1.0, np.nan):
        bad = a.layers['counts'].astype(np.float32)
        bad.data[2] = v
        a.layers['bad'] = bad
        with pytest.raises(ValueError, match='finite nonnegative integers'):
            w.normalize_log1p(a, source='layer:bad', flavor='seurat')


@pytest.mark.parametrize('dtype', [np.int64, np.float32])
def test_public_lognormalize_fused_equals_general_and_leaves_counts_untouched(monkeypatch, dtype):
    a = _cc_counts()
    a.layers['counts'] = a.layers['counts'].astype(dtype)
    before = a.layers['counts'].copy()
    got = w.normalize_log1p(a, source='layer:counts', flavor='seurat').layers['lognorm']
    assert _bits_equal(a.layers['counts'], before)
    monkeypatch.setattr(w, '_LOGNORM_FUSED', [None])
    ref = w.normalize_log1p(a, source='layer:counts', flavor='seurat').layers['lognorm']
    assert _bits_equal(got, ref)


def test_hvg_seurat_vst_leaves_noncanonical_counts_untouched():
    a = _vst_adata()
    ref = w.select_highly_variable(a, source='layer:counts', flavor='seurat', n_top_genes=200)
    m = sparse.csr_matrix(a.layers['counts'], copy=True)
    for i in range(m.shape[0]):                       # reverse the stored order inside every cell
        s, e = m.indptr[i], m.indptr[i + 1]
        m.indices[s:e] = m.indices[s:e][::-1].copy(); m.data[s:e] = m.data[s:e][::-1].copy()
    m.has_sorted_indices = False
    a.layers['counts'] = m
    before = m.copy()
    got = w.select_highly_variable(a, source='layer:counts', flavor='seurat', n_top_genes=200)
    assert _bits_equal(a.layers['counts'], before) and not a.layers['counts'].has_sorted_indices
    pd.testing.assert_frame_equal(got.var, ref.var)


def test_seurat_lognormalize_validation_and_zero_library():
    a = _cc_counts()
    with pytest.raises(ValueError, match='flavor'):
        w.normalize_log1p(a, source='layer:counts', flavor='LogNormalize')
    with pytest.raises(ValueError, match='whole-number'):
        w.normalize_log1p(a, source='layer:counts', target_sum=1e4 + 0.5, flavor='seurat')
    counts = a.layers['counts'].tolil()
    counts[0, :] = 0
    a.layers['counts'] = counts.tocsr()
    with pytest.warns(UserWarning, match='zero-library'):
        b = w.normalize_log1p(a, source='layer:counts', flavor='seurat')
    assert b.layers['lognorm'][0].nnz == 0


def _vst_adata():
    import anndata as ad
    counts = sparse.csr_matrix(io.mmread(CC / 'counts.mtx'))
    genes = (CC / 'genes.txt').read_text().split()
    cells = pd.read_csv(CC / 'cells.tsv', sep='\t')
    x = sparse.vstack([counts, sparse.csr_matrix(np.full((1, counts.shape[1]), 3.0))]).T.tocsr()
    a = ad.AnnData(x.astype(np.int64), obs=pd.DataFrame({'sample': cells['sample'].values}, index=cells['cell'].values),
                   var=pd.DataFrame(index=genes + ['CONST00']))
    a.layers['counts'] = a.X.copy()
    return a


def _split_oracle():
    layers = pd.read_csv(VST / 'vst_split_layers.tsv', sep='\t', index_col=0, float_precision='round_trip')
    consensus = (VST / 'vst_split_consensus.txt').read_text().split()
    return layers, consensus


def test_consensus_rule_reproduces_seurat_order_from_seurat_ranks():
    layers, consensus = _split_oracle()
    pos = np.vstack([layers[f'vf_vst_counts.{s}_rank'].fillna(0).to_numpy(np.int64) for s in 'AB'])
    chosen = w._seurat_consensus_order(np.asarray(layers.index, dtype=object), pos, len(consensus))
    assert list(layers.index[chosen]) == consensus


def test_batch_combine_seurat_matches_seurat_consensus():
    layers, consensus = _split_oracle()
    a = w.select_highly_variable(_vst_adata(), source='layer:counts', flavor='seurat', n_top_genes=200,
                                 batch_column='sample', batch_combine='seurat')
    var = a.var
    assert set(var.index[var['highly_variable']]) == set(consensus)
    assert var['highly_variable'].sum() == 200
    rank = var.loc[var['highly_variable'], 'highly_variable_rank']
    assert sorted(rank.to_numpy().tolist()) == list(range(200))
    assert var.loc[~var['highly_variable'], 'highly_variable_rank'].isna().all()
    seurat_n = sum(layers[f'vf_vst_counts.{s}_rank'].notna().astype(int) for s in 'AB')
    assert (var['highly_variable_nbatches'] == seurat_n.loc[var.index]).all()
    assert 'highly_variable_intersection' not in var
    assert a.uns['hvg']['batch_combine'] == 'seurat'
    # Order agrees except where features have exactly tied standardized variance
    # (Seurat orders those by last-bit rounding noise): most positions match.
    got = list(rank.sort_values().index)
    assert sum(g == r for g, r in zip(got, consensus)) >= 180


def test_batch_combine_validation_and_default():
    a = _vst_adata()
    with pytest.raises(ValueError, match='batch_combine'):
        w.select_highly_variable(a, source='layer:counts', flavor='seurat', n_top_genes=50,
                                 batch_column='sample', batch_combine='union')
    a.layers['lognorm'] = w.normalize_log1p(a, source='layer:counts').layers['lognorm']
    with pytest.raises(ValueError, match="requires flavor='seurat'"):
        w.select_highly_variable(a, source='layer:lognorm', flavor='scanpy', n_top_genes=50,
                                 batch_column='sample', batch_combine='seurat')
    # batch_combine=None follows flavor.
    s = w.select_highly_variable(a, source='layer:lognorm', flavor='scanpy', n_top_genes=50,
                                 batch_column='sample')
    assert s.uns['hvg']['batch_combine'] == 'scanpy'
    with pytest.raises(ValueError, match="flavor='seurat_v3' was renamed"):
        w.select_highly_variable(a, source='layer:counts', flavor='seurat_v3', n_top_genes=50)
    # 'sctidy' workflow defaults: flavor='seurat' (vst), batch_combine follows (consensus, needs batch_column).
    b = w.select_highly_variable(a, source='layer:counts', n_top_genes=50, batch_column='sample')
    assert b.uns['hvg']['batch_combine'] == 'seurat' and b.uns['hvg']['flavor'] == 'seurat'
    assert b.uns['hvg']['scanpy_flavor'] == 'seurat_v3'
    single = w.select_highly_variable(a, source='layer:counts', n_top_genes=50)
    plain = w.select_highly_variable(a, source='layer:counts', n_top_genes=50, batch_combine='scanpy')
    pd.testing.assert_frame_equal(single.var, plain.var)


def test_presto_pvalues_below_double_underflow_keep_order():
    mpmath = pytest.importorskip('mpmath')
    n_per = 950
    rng = np.random.default_rng(0)
    high = rng.uniform(10, 11, n_per)
    block = sparse.csc_matrix(np.column_stack([np.concatenate([high, rng.uniform(1, 2, n_per)]),
                                               np.concatenate([high, rng.uniform(1, 10.5, n_per)])]))
    p = _presto_pvalues(block, n_per)
    assert (p > 0).all() and p[0] < p[1]
    # Feature 0: complete separation, no ties -> U = n1*n2.
    n = 2 * n_per
    n1n2 = n_per * n_per
    z = (n1n2 - n1n2 / 2 - 0.5) / mpmath.sqrt(mpmath.mpf(n1n2) * (n + 1) / 12)
    expected = float(mpmath.erfc(z / mpmath.sqrt(2)))
    assert p[0] < 2.3e-308       # below the normal double range: ndtr alone gives 0
    np.testing.assert_allclose(p[0], expected, rtol=1e-6)
