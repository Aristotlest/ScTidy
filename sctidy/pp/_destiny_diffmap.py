"""Native port of destiny ``DiffusionMap`` as called by Seurat 6.0.1.

Ported from the destiny 3.24.0 source and validated against destiny 3.28.0
(R 4.6.2, Seurat 6.0.1).

Private numerical helpers for :func:`dimensionality.run_diffusion_map`.  The
port follows destiny's defaults exactly as Seurat's ``RunDiffusionMap`` uses
them (``sigma = "local"``, ``density_norm = TRUE``, ``rotate = FALSE``, no PCA,
``k = find_dm_k(n - 1)``, ``n_local = seq(to = min(k, 7), length.out = min(k, 3))``)
and knn.covertree 1.1 distance definitions:

* ``euclidean``: sqrt(sum((a - b)^2));
* ``cosine``: ``1 - cor(a, b)`` -- knn.covertree's "cosine" is one minus the
  Pearson correlation of the two cell vectors, *not* the uncentered cosine;
* ``rankcor``: the same on per-cell ``match(x, sort(x))`` (min) ranks.

The eigenproblem is solved exactly (dense ``eigh``) up to ``_DENSE_MAX`` cells,
otherwise with ARPACK ``eigsh`` at machine tolerance; destiny uses
``RSpectra::eigs`` on the same symmetric matrix, so agreement is limited by
RSpectra's convergence tolerance, not by the algorithm.
"""
import numpy as np
from scipy import sparse
from scipy.stats import rankdata

METRICS = ('euclidean', 'cosine', 'rankcor')
_DENSE_MAX = 3000
_CHUNK = 512


def find_dm_k(n, min_k=100, small=1000, big=10000):
    """destiny:::find_dm_k for a scalar n (= n_obs - 1)."""
    if n <= small:
        return int(n)
    if n >= big:
        return int(min_k)
    shifted = (n - small) / (big - small)
    k_rest = min_k + (np.cos(shifted * np.pi) + 1) / 2 * (n - min_k)
    # R round() is half-even at exact .5; float k_rest is almost never exact .5.
    return int(np.round(k_rest))


def n_local_columns(k):
    """0-based columns of ``seq(to = min(k, 7), length.out = min(k, 3))``."""
    to, length = min(k, 7), min(k, 3)
    return np.arange(to - length + 1, to + 1) - 1


def _prepare(x, metric):
    x = np.asarray(x, dtype=np.float64)
    if metric == 'rankcor':
        # knn.covertree rank(): match(x, sort(x)) -> 'min' ties, per cell.
        x = np.vstack([rankdata(row, method='min') for row in x]).astype(np.float64)
    if metric in ('cosine', 'rankcor'):
        n_feat = x.shape[1]
        s = x.sum(axis=1)
        ss = (x * x).sum(axis=1)
        spread = n_feat * ss - s * s
        if not (spread > 0).all() or n_feat < 2:
            raise ValueError(f'{metric} distance (1 - Pearson correlation) is undefined for cells '
                             'whose selected features are constant')
        return x, s, ss
    return x, None, None


def _block(prep, rows, metric):
    """Distances from cells ``rows`` to all cells (covertree arithmetic)."""
    x, s, ss = prep
    a = x[rows]
    if metric == 'euclidean':
        # Difference form like covertree (no expanded-square cancellation).
        out = np.empty((len(rows), x.shape[0]))
        for r, row in enumerate(a):
            diff = x - row
            out[r] = np.sqrt(np.einsum('ij,ij->i', diff, diff))
        return out
    n = x.shape[1]
    s12 = a @ x.T
    num = n * s12 - s[rows][:, None] * s[None, :]
    den = (n * ss[rows] - s[rows] ** 2)[:, None] * (n * ss - s * s)[None, :]
    return 1.0 - num / np.sqrt(den)


def knn_graph(x, metric, k):
    """Return (nn_dist n x k sorted ascending, symmetric max-distance graph).

    For k == n - 1 the graph is complete (all pairs), as in destiny for
    n <= 1001.  For smaller k exact brute-force neighbours are used; tie order
    among equidistant neighbours may differ from the cover tree (boundary).
    """
    prep = _prepare(x, metric)
    n = prep[0].shape[0]
    nn = np.empty((n, k))
    if k == n - 1:
        full = np.empty((n, n))
        for start in range(0, n, _CHUNK):
            rows = np.arange(start, min(start + _CHUNK, n))
            full[rows] = _block(prep, rows, metric)
        # covertree distances are symmetric in exact arithmetic; enforce the
        # elementwise max used by destiny's symmetricise() on any rounding.
        full = np.maximum(full, full.T)
        np.fill_diagonal(full, 0.0)
        off = full[~np.eye(n, dtype=bool)].reshape(n, n - 1)
        nn[:] = np.sort(off, axis=1)
        return nn, full
    rows_i, cols_j, vals = [], [], []
    for start in range(0, n, _CHUNK):
        rows = np.arange(start, min(start + _CHUNK, n))
        block = _block(prep, rows, metric)
        block[np.arange(len(rows)), rows] = np.inf          # skip self
        idx = np.argpartition(block, k - 1, axis=1)[:, :k]
        part = np.take_along_axis(block, idx, axis=1)
        order = np.argsort(part, axis=1, kind='stable')
        idx = np.take_along_axis(idx, order, axis=1)
        part = np.take_along_axis(part, order, axis=1)
        nn[rows] = part
        rows_i.append(np.repeat(rows, k))
        cols_j.append(idx.ravel())
        vals.append(part.ravel())
    graph = sparse.csr_matrix((np.concatenate(vals), (np.concatenate(rows_i), np.concatenate(cols_j))),
                              shape=(n, n))
    graph = graph.maximum(graph.T).tocsr()
    return nn, graph


def diffusion_map(x=None, *, metric='cosine', distance=None, n_eigs=20, random_state=101):
    """destiny DiffusionMap(...) defaults; returns dict(eigenvalues, eigenvectors, sigma, k).

    Exactly one of ``x`` (cells x features, duplicates rejected by the caller)
    or ``distance`` (dense symmetric n x n with zero diagonal) is used.
    Eigenvector signs are normalised so the largest-|entry| is positive.
    """
    if (x is None) == (distance is None):
        raise ValueError('provide exactly one of data or distance matrix')
    n = (x if distance is None else distance).shape[0]
    if n <= n_eigs + 1:
        raise ValueError(f'Eigen decomposition not possible if n <= n_eigs+1 (And {n} <= {n_eigs + 1})')
    k = find_dm_k(n - 1)
    cols = n_local_columns(k)
    if distance is None:
        nn, graph = knn_graph(x, metric, k)
    else:
        graph = np.array(distance, dtype=np.float64, copy=True)
        nn = np.sort(graph, axis=1)[:, 1:k]                 # R: sort(row)[2:k]
        if cols.max() >= nn.shape[1]:
            raise ValueError('destiny local sigma needs more neighbours than the distance '
                             f'matrix provides (n_local columns up to {cols.max() + 1}, '
                             f'available {nn.shape[1]}); R fails with subscript out of bounds')
    sigma = nn[:, cols].sum(axis=1) / len(cols) / 2
    if not (np.isfinite(sigma).all() and (sigma > 0).all()):
        raise ValueError('local sigma must be finite and positive (degenerate neighbour distances)')
    sig2 = sigma ** 2
    if sparse.issparse(graph):
        coo = graph.tocoo()
        i, j, d = coo.row, coo.col, coo.data
        s2 = sig2[i] + sig2[j]
        tp = np.sqrt(2 * sigma[i] * sigma[j] / s2) * np.exp(-(d * d) / s2)
        tp[i == j] = 0.0
        trans = sparse.csr_matrix((tp, (i, j)), shape=(n, n))
        trans.eliminate_zeros()
        if trans.nnz == 0 or trans.data.max() < np.finfo(float).eps:
            raise ValueError('The supplied sigma is not large enough (max transition < machine eps)')
        dvec = np.asarray(trans.sum(axis=1)).ravel() + 1
        coo = trans.tocoo()
        norm = sparse.csr_matrix((coo.data / (dvec[coo.row] * dvec[coo.col]), (coo.row, coo.col)),
                                 shape=(n, n))
        d_norm = np.asarray(norm.sum(axis=1)).ravel()
        rot = sparse.diags(d_norm ** -0.5)
        transitions = (rot @ norm @ rot).tocsr()
    else:
        s2 = sig2[:, None] + sig2[None, :]
        tp = np.sqrt(2 * np.outer(sigma, sigma) / s2) * np.exp(-(graph * graph) / s2)
        np.fill_diagonal(tp, 0.0)
        if tp.max() < np.finfo(float).eps:
            raise ValueError('The supplied sigma is not large enough (max transition < machine eps)')
        dvec = tp.sum(axis=1) + 1
        norm = tp / np.outer(dvec, dvec)
        d_norm = norm.sum(axis=1)
        r = d_norm ** -0.5
        transitions = norm * np.outer(r, r)
    values, vectors = _top_eigen(transitions, n_eigs + 1, random_state)
    return dict(eigenvalues=values[1:], eigenvectors=vectors[:, 1:], eigenvalue0=values[0],
                sigma=sigma, k=k, n_local=cols + 1)


def _top_eigen(m, n_top, random_state=101):
    n = m.shape[0]
    if n <= _DENSE_MAX:
        dense = m.toarray() if sparse.issparse(m) else np.asarray(m)
        dense = (dense + dense.T) / 2
        values, vectors = np.linalg.eigh(dense)
    else:
        from scipy.sparse.linalg import eigsh
        v0 = np.random.default_rng(random_state).uniform(-0.5, 0.5, n)
        sym = sparse.csr_matrix(m)
        values, vectors = eigsh((sym + sym.T) / 2, k=n_top, which='LM', v0=v0, tol=0)
    # RSpectra::eigs dispatches the symmetric matrix to eigs_sym: select the
    # n_top largest-magnitude ("LM") pairs, then Spectra returns them sorted
    # by algebraic value, descending (SortRule::LargestAlge).
    order = np.argsort(-np.abs(values), kind='stable')[:n_top]
    order = order[np.argsort(-values[order], kind='stable')]
    values, vectors = values[order], vectors[:, order]
    pivot = np.argmax(np.abs(vectors), axis=0)
    signs = np.sign(vectors[pivot, np.arange(vectors.shape[1])])
    signs[signs == 0] = 1.0
    return values, vectors * signs
