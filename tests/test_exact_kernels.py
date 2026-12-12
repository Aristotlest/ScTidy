"""The numba fast paths reproduce the former NumPy/scipy/scikit-learn code bit for bit.

Each reference below is the former implementation, kept verbatim, so these tests pin
the speed-ups of the scDblFinder simulation, kNN and cxds steps and the Seurat marker
prefilter and test blocks to unchanged output.
"""
import numpy as np
import pytest
from scipy import sparse

from sctidy.qc import _scdblfinder as S
from sctidy.annotation import markers as M


def _bits(x):
    x = np.ascontiguousarray(x)
    return x.view(np.uint64) if x.dtype == np.float64 else x


def _same(x, y):
    return x.shape == y.shape and x.dtype == y.dtype and np.array_equal(_bits(x), _bits(y))


# --- former implementations ------------------------------------------------------------------

def _former_simulate_partners(pool, a, rng):
    b = np.empty(len(a), dtype=int)
    for i in range(len(a)):
        b[i] = rng.choice(pool[pool != a[i]])
    return b


def _former_pair_sums(binary, weights):
    out = np.empty(binary.shape[0])
    for i in range(binary.shape[0]):
        genes = binary.indices[binary.indptr[i]:binary.indptr[i + 1]]
        out[i] = weights[np.ix_(genes, genes)].sum()
    return out


def _former_exact_neighbors(pcs, k):
    from sklearn.metrics import pairwise_distances
    n = len(pcs)
    indices = np.empty((n, k), dtype=int)
    distances = np.empty((n, k), dtype=float)
    for start in range(0, n, 128):
        block = pairwise_distances(pcs[start:start + 128], pcs, n_jobs=1)
        for row in range(len(block)):
            i = start + row
            block[row, i] = np.inf
            boundary = np.partition(block[row], k - 1)[k - 1]
            candidates = np.flatnonzero(block[row] <= boundary)
            chosen = candidates[np.lexsort((candidates, block[row, candidates]))[:k]]
            indices[i] = chosen
            distances[i] = block[row, chosen]
    return distances, indices


def _former_group_stats(csc, expm1, cells1, cells2):
    sums = tuple(np.asarray(expm1[c].sum(axis=0)).ravel() for c in (cells1, cells2))
    return sums, tuple(np.diff(csc[c].tocsc().indptr) for c in (cells1, cells2))


def _former_block(csc, rows, columns):
    block = csc[rows][:, columns].tocsc()
    block.sort_indices()
    return block


# --- data ------------------------------------------------------------------------------------

def _counts(seed, n=700, g=300, density=0.08):
    rng = np.random.default_rng(seed)
    x = sparse.random(n, g, density=density, format='csr', random_state=rng,
                      data_rvs=lambda k: rng.poisson(3, k) + 1.0)
    x.eliminate_zeros()
    return x


@pytest.mark.parametrize('seed', [0, 1, 2])
def test_simulate_partners_and_rng_stream_unchanged(seed):
    x = _counts(seed)
    n = 400
    ref_rng, new_rng = np.random.default_rng(seed), np.random.default_rng(seed)
    art, a, b = S._simulate(x, n, new_rng, None)
    totals = np.asarray(x.sum(axis=1)).ravel()
    pool = np.flatnonzero((totals > 0) & (totals >= np.quantile(totals, .05))
                          & (totals <= np.quantile(totals, .95)))
    a_ref = ref_rng.choice(pool, n)
    b_ref = _former_simulate_partners(pool, a_ref, ref_rng)
    assert np.array_equal(a, a_ref) and np.array_equal(b, b_ref)
    # the rest of _simulate draws from the same stream position
    subset = ref_rng.choice(n, int(np.ceil(.25 * n)), replace=False)
    scales = np.ones(n)
    scales[subset] = .5
    result = (sparse.diags(scales) @ (x[a_ref].astype(float) + x[b_ref]).tocsr()).tocsr()
    for i in subset:
        sl = slice(result.indptr[i], result.indptr[i + 1])
        result.data[sl] = ref_rng.poisson(result.data[sl])
    result.eliminate_zeros()
    assert (art != result).nnz == 0
    assert ref_rng.bit_generator.state == new_rng.bit_generator.state


@pytest.mark.parametrize('seed', [0, 3])
def test_cxds_pair_sums_unchanged(seed):
    rng = np.random.default_rng(seed)
    binary = _counts(seed, n=900, g=200, density=0.15)
    binary.data[:] = 1.0
    binary = binary.tocsr()
    weights = rng.standard_exponential((200, 200)) * rng.choice([1e-6, 1.0, 1e6], (200, 200))
    got = S._pair_sums(binary, weights, chunk=5000)  # small chunks exercise the chunk loop
    assert _same(got, _former_pair_sums(binary, weights))
    # rows with no genes sum to 0.0
    empty = sparse.csr_matrix((3, 200))
    assert _same(S._pair_sums(empty, weights), np.zeros(3))


@pytest.mark.parametrize('layout', ['contiguous', 'column_view', 'ties'])
def test_exact_neighbors_unchanged(layout):
    rng = np.random.default_rng(7)
    full = rng.standard_normal((517, 12))
    if layout == 'contiguous':
        pcs = np.ascontiguousarray(full[:, :10])
    elif layout == 'column_view':
        pcs = full[:, :9]  # the scDblFinder call passes pcs[:, :rank]
    else:
        pcs = np.round(full[:, :4], 1)
        pcs[100:140] = pcs[3]  # exact duplicates: zero distances and boundary ties
    for k in (1, 25, 60):
        d, i = S._exact_neighbors(pcs, k, 1)
        d_ref, i_ref = _former_exact_neighbors(pcs, k)
        assert _same(d, d_ref) and _same(i, i_ref), (layout, k)


@pytest.mark.parametrize('order', ['sorted', 'shuffled', 'subset'])
def test_marker_group_stats_and_block_unchanged(order):
    rng = np.random.default_rng(11)
    counts = _counts(5, n=1200, g=400, density=0.1)
    csc = counts.tocsc().astype(float)
    csc.data = np.log1p(csc.data / 7.0)
    expm1 = csc.copy()
    expm1.data = np.expm1(expm1.data)
    labels = rng.integers(0, 4, csc.shape[0])
    cells1, cells2 = np.flatnonzero(labels == 1), np.flatnonzero(labels != 1)
    if order == 'shuffled':
        cells1, cells2 = rng.permutation(cells1), rng.permutation(cells2)
    elif order == 'subset':
        cells2 = np.flatnonzero(labels == 3)
    (s1, s2), (c1, c2) = M._group_column_stats(csc, expm1, cells1, cells2)
    (r1, r2), (q1, q2) = _former_group_stats(csc, expm1, cells1, cells2)
    assert _same(s1, r1) and _same(s2, r2)
    assert np.array_equal(c1, q1) and np.array_equal(c2, q2)
    rows = np.concatenate([rng.permutation(cells1)[:150], rng.permutation(cells2)[:200]])
    columns = np.sort(rng.choice(csc.shape[1], 90, replace=False))
    got, ref = M._row_block(csc, rows, columns), _former_block(csc, rows, columns)
    assert got.shape == ref.shape and got.has_sorted_indices
    assert np.array_equal(got.indptr, ref.indptr) and np.array_equal(got.indices, ref.indices)
    assert _same(got.data, ref.data)
    assert _same(M._presto_pvalues(got, 150), M._presto_pvalues(ref, 150))


def test_overlapping_groups_fall_back_to_former_path():
    csc = _counts(9, n=300, g=50).tocsc()
    expm1 = csc.copy()
    expm1.data = np.expm1(expm1.data)
    cells1, cells2 = np.arange(0, 200), np.arange(150, 300)
    (s1, s2), (c1, c2) = M._group_column_stats(csc, expm1, cells1, cells2)
    (r1, r2), (q1, q2) = _former_group_stats(csc, expm1, cells1, cells2)
    assert _same(s1, r1) and _same(s2, r2)
    assert np.array_equal(c1, q1) and np.array_equal(c2, q2)
    rows = np.r_[np.arange(10), np.arange(5, 15)]  # repeated rows
    got, ref = M._row_block(csc, rows, np.arange(50)), _former_block(csc, rows, np.arange(50))
    assert (got != ref).nnz == 0
