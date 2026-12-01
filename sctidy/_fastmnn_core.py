"""Core arithmetic of batchelor 1.30.0 ``fastMNN`` / ``reducedMNN`` (native port).

Ported from the R code of batchelor 1.30.0 (GPL-3; Aaron Lun, Laleh Haghverdi)
and the C++ routine it reaches through BiocNeighbors 2.8.0 ``findMutualNN``
(``find_mutual_nns``). The neighbour searches reproduce knncolle's exact
Euclidean search (raw distance = sequential sum over dimensions of squared
differences, reported distance = its square root) with either BiocNeighbors
neighbour-search parameter: ``nn_method='kmknn'`` (R default ``KmknnParam()``,
:mod:`sctidy._knncolle_kmknn`; exactly tied distances ordered by the KMKNN
index position) or ``nn_method='exhaustive'`` (``ExhaustiveParam()``; ties
broken by the lower data index). See licenses/batchelor/NOTICE.md and
docs/FASTMNN.md.

R function -> port:

* ``.process_single_matrix_for_pca`` + ``.multi_pca_single`` +
  ``.run_scaled_SVD`` + ``.make_pca_metadata`` -> :func:`multi_batch_pca`
  (exact SVD = BiocSingular ``ExactParam`` = base ``svd`` = LAPACK dgesdd)
* ``.construct_weight_vector`` / ``.get_list_weights`` -> :func:`batch_weights`
* ``.create_tree_predefined`` / ``.binarize_tree`` / ``.get_next_merge`` /
  ``.update_tree`` -> :func:`binarize_tree`, :func:`_next_merge`, :func:`_update_tree`
* ``.initialize_auto_search`` / ``.pick_best_merge`` / ``.update_remainders`` /
  ``.count_mnn_pairs`` -> auto-merge branch of :func:`fast_mnn`
* ``.fast_mnn_core`` -> :func:`fast_mnn`
* ``.restricted_mnn`` + ``BiocNeighbors::findMutualNN`` -> :func:`find_mutual_nns`
* ``.average_correction``, ``.center_along_batch_vector``,
  ``.orthogonalize_other``, ``.tricube_weighted_correction``,
  ``.compute_tricube_average``, ``.compute_perbatch_var``,
  ``.get_batch_magnitude``, ``.choose_k`` -> functions of the same name.
"""
import math
import warnings

import numpy as np
from scipy import linalg

from sctidy import _knncolle_kmknn
from sctidy._threads import SKIP_PACKAGE_FRAMES

BATCHELOR_VERSION = '1.30.0'
BIOCNEIGHBORS_VERSION = '2.8.0'
_KNN_BLOCK = 2 ** 22          # distance entries per kNN block (memory bound only)
_MUTUAL_BLOCK = 2 ** 23       # neighbour-list comparisons per block
NN_METHODS = ('kmknn', 'exhaustive')   # BiocNeighbors KmknnParam() / ExhaustiveParam()


def _warn(message):
    warnings.warn(message, UserWarning, skip_file_prefixes=SKIP_PACKAGE_FRAMES)


# ------------------------------------------------------------------ R arithmetic
# R accumulates sum(), mean(), colMeans() and rowSums() of doubles sequentially in
# C ``long double`` (x86-64: 80-bit extended), ``mean`` with a second
# refinement pass; ``x %*% v`` is BLAS dgemv on a column-major matrix and
# ``x^3`` is libm ``pow``. Following these rounding paths keeps the corrected
# values within a few ulp of R, so distances that were exactly tied before a
# merge (constructed grid data) still resolve as in R afterwards; with
# numpy's pairwise sums they did not. ``np.cumsum`` accumulates sequentially.

def _rsum(x):
    """R ``sum`` of a double vector (sequential long double), as float."""
    x = np.asarray(x, dtype=np.longdouble).ravel()
    return float(np.cumsum(x)[-1]) if len(x) else 0.


def _rmean(x):
    """R ``mean`` of a double vector (long double, two passes)."""
    x = np.asarray(x, dtype=np.longdouble).ravel()
    n = len(x)
    s = np.cumsum(x)[-1] / n
    if np.isfinite(s):
        s = s + np.cumsum(x - s)[-1] / n
    return float(s)


def _colmeans(m):
    """R ``colMeans`` (sequential long double per column, divided in long double)."""
    m = np.asarray(m, dtype=np.longdouble)
    return (np.cumsum(m, axis=0)[-1] / m.shape[0]).astype(np.float64)


def _rowsums(m):
    """R ``rowSums`` (sequential long double over columns)."""
    m = np.asarray(m, dtype=np.longdouble)
    return np.cumsum(m, axis=1)[:, -1].astype(np.float64)


def _rpow(x, y):
    """R ``x ^ y`` for y != 2: C ``pow`` (Python ``math.pow``), elementwise."""
    flat = np.asarray(x, dtype=np.float64).ravel()
    return np.fromiter((math.pow(v, y) for v in flat), dtype=np.float64, count=len(flat)).reshape(np.shape(x))


def _matvec(mat, vec):
    """R ``mat %*% vec`` (BLAS dgemv on column-major storage)."""
    return np.asfortranarray(mat) @ vec


# ------------------------------------------------------------------ neighbours

def _raw_distances(query, data):
    """knncolle EuclideanDistance::raw: sequential sum over dimensions of
    (x[d] - y[d])^2 (no pairwise/BLAS summation, so the rounding is identical)."""
    out = np.zeros((len(query), len(data)))
    for j in range(query.shape[1]):
        delta = query[:, j, None] - data[None, :, j]
        out += delta * delta
    return out


def query_knn(data, query, k, *, distances=False, nn_method='exhaustive'):
    """Exact k nearest neighbours of each ``query`` row among ``data`` rows.

    BiocNeighbors 2.8.0 ``queryKNN``: ``k`` above the number of data rows is
    capped with R's warning. ``nn_method='exhaustive'``: result rows are ordered
    by (raw distance, data index); among exactly equal distances the lower data
    index wins (knncolle NeighborQueue over data in input order =
    ``ExhaustiveParam``). ``nn_method='kmknn'``: the ``KmknnParam()`` index
    (:mod:`sctidy._knncolle_kmknn`); same neighbours and distances, exactly
    tied distances ordered by KMKNN index position.
    """
    n = len(data)
    if k > n:
        _warn("'k' capped at the number of observations")
        k = n
    if nn_method == 'kmknn':
        index, dist = _knncolle_kmknn.query_knn(data, query, k)
        return index.astype(np.intp, copy=False), (dist if distances else None)
    if nn_method != 'exhaustive':
        raise ValueError(f'nn_method must be one of {NN_METHODS}')
    nq = len(query)
    index = np.empty((nq, k), dtype=np.intp)
    dist = np.empty((nq, k)) if distances else None
    step = max(1, _KNN_BLOCK // max(1, n))
    for start in range(0, nq, step):
        d2 = _raw_distances(query[start:start + step], data)
        if k < n:
            part = np.argpartition(d2, k - 1, axis=1)[:, :k]
        else:
            part = np.broadcast_to(np.arange(n), d2.shape).copy()
        vals = np.take_along_axis(d2, part, 1)
        kth = vals.max(axis=1)
        sel = np.take_along_axis(part, np.lexsort((part, vals), axis=-1), 1)
        if k < n:
            # Equal distances straddling the k-th position: keep the lowest indices.
            for row in np.flatnonzero((d2 <= kth[:, None]).sum(axis=1) > k):
                cand = np.flatnonzero(d2[row] <= kth[row])
                sel[row] = cand[np.lexsort((cand, d2[row, cand]))][:k]
        index[start:start + len(d2)] = sel
        if distances:
            dist[start:start + len(d2)] = np.sqrt(np.take_along_axis(d2, sel, 1))
    return index, dist


def choose_k(k, prop_k, n):
    """batchelor ``.choose_k``."""
    if prop_k is None:
        return k
    return min(n, max(k, round(prop_k * n)))


def find_mutual_nns(left, right, k, prop_k, nn_method='exhaustive'):
    """``.restricted_mnn`` (no restriction) -> ``BiocNeighbors::findMutualNN``.

    ``W21`` = for every left row its ``k2`` nearest right rows, ``W12`` = for every
    right row its ``k1`` nearest left rows; the C++ ``find_mutual_nns`` emits
    (l, r) for left rows in order and, within a left row, its right neighbours
    in neighbour order, whenever l is among the neighbours of r.
    """
    k1 = choose_k(k, prop_k, len(left))
    k2 = choose_k(k, prop_k, len(right))
    w21, _ = query_knn(right, left, k2, nn_method=nn_method)
    w12, _ = query_knn(left, right, k1, nn_method=nn_method)
    firsts, seconds = [], []
    step = max(1, _MUTUAL_BLOCK // max(1, w21.shape[1] * w12.shape[1]))
    for start in range(0, len(left), step):
        block = w21[start:start + step]
        back = w12[block]                                   # rows x k2 x k1
        rows = np.arange(start, start + len(block))
        hit = (back == rows[:, None, None]).any(axis=2)
        li, rank = np.nonzero(hit)                           # row-major = C++ order
        firsts.append(rows[li])
        seconds.append(block[li, rank])
    return np.concatenate(firsts), np.concatenate(seconds)


# ------------------------------------------------------------------ correction

def average_correction(refdata, mnn1, curdata, mnn2):
    """``.average_correction``: per unique right cell (sorted), the mean of
    ``ref[mnn1] - cur[mnn2]`` over its pairs (``rowsum`` in pair order)."""
    corvec = refdata[mnn1] - curdata[mnn2]
    second, inverse, counts = np.unique(mnn2, return_inverse=True, return_counts=True)
    summed = np.zeros((len(second), corvec.shape[1]))
    np.add.at(summed, inverse, corvec)
    return summed / counts[:, None], second


def center_along_batch_vector(mat, batch_vec):
    """``.center_along_batch_vector`` with ``restrict = NULL``."""
    batch_vec = batch_vec / math.sqrt(_rsum(batch_vec * batch_vec))
    batch_loc = _matvec(mat, batch_vec)
    central_loc = _rmean(batch_loc)
    return mat + np.outer(central_loc - batch_loc, batch_vec)


def orthogonalize_other(data, vectors):
    """``.orthogonalize_other``."""
    for vec in vectors:
        data = center_along_batch_vector(data, vec)
    return data


def compute_tricube_average(vals, indices, distances, ndist):
    """``.compute_tricube_average`` with ``bandwidth = NULL``."""
    middle = math.ceil(indices.shape[1] / 2) - 1
    bandwidth = np.maximum(1e-8, distances[:, middle] * ndist)
    rel = distances / bandwidth[:, None]
    rel[rel > 1] = 1
    tricube = _rpow(1 - _rpow(rel, 3.), 3.)
    weight = tricube / _rowsums(tricube)[:, None]
    output = 0
    for kdx in range(indices.shape[1]):
        output = output + vals[indices[:, kdx]] * weight[:, kdx, None]
    return output


def tricube_weighted_correction(curdata, correction, in_mnn, k, ndist, nn_method='exhaustive'):
    """``.tricube_weighted_correction``."""
    cur_uniq = curdata[in_mnn]
    safe_k = min(k, len(cur_uniq))
    index, dist = query_knn(cur_uniq, curdata, safe_k, distances=True, nn_method=nn_method)
    return curdata + compute_tricube_average(correction, index, dist, ndist)


def compute_perbatch_var(data, index, origin):
    """``.compute_perbatch_var``: summed column variances (n - 1) per batch."""
    out = np.empty(len(index))
    for i, b in enumerate(index):
        rows = data[origin == b]
        out[i] = np.var(rows, axis=0, ddof=1).sum()
    return out


def get_batch_magnitude(correction, ave):
    """``.get_batch_magnitude``."""
    ave_l2sq = _rsum(_colmeans(correction * correction))
    if ave_l2sq == 0:
        return 0.
    return math.sqrt(_rsum(ave * ave) / ave_l2sq)


# ------------------------------------------------------------------ merge trees

class _Node:
    """``MNN_treenode`` (``restrict`` is always NULL here); ``cells`` are the
    original cell positions of the rows of ``data``."""
    __slots__ = ('index', 'data', 'origin', 'extras', 'cells')

    def __init__(self, index, data, origin, extras, cells):
        self.index, self.data, self.origin, self.extras, self.cells = index, data, origin, extras, cells


def binarize_tree(tree):
    """``.binarize_tree``: a list of more than two children merges progressively."""
    if not isinstance(tree, list):
        return tree
    if len(tree) == 1:
        return binarize_tree(tree[0])
    if len(tree) == 2:
        return [binarize_tree(tree[0]), binarize_tree(tree[1])]
    if len(tree) > 2:
        current = [binarize_tree(tree[0]), binarize_tree(tree[1])]
        for child in tree[2:]:
            current = [current, binarize_tree(child)]
        return current
    raise ValueError('merge tree contains a node with no children')


def tree_leaves(tree):
    if isinstance(tree, list):
        return [leaf for child in tree for leaf in tree_leaves(child)]
    return [tree]


def _next_merge(tree, path=()):
    """``.get_next_merge``: descend into the second child first."""
    first, second = tree
    if not isinstance(first, list) and not isinstance(second, list):
        return first, second, path
    if isinstance(second, list):
        return _next_merge(second, path + (1,))
    return _next_merge(first, path + (0,))


def _update_tree(tree, path, node):
    """``.update_tree``."""
    if not path:
        return node
    tree[path[0]] = _update_tree(tree[path[0]], path[1:], node)
    return tree


def _fill_tree(tree, leaves):
    if isinstance(tree, list):
        return [_fill_tree(tree[0], leaves), _fill_tree(tree[1], leaves)]
    return leaves[tree]


def _count_mnn_pairs(left, remainders, upto, k, prop_k, nn_method):
    """``.count_mnn_pairs`` (``orthogonalize = TRUE``); like R, the left data are
    re-orthogonalized cumulatively across the loop."""
    left_data = left.data
    counts = np.zeros(upto, dtype=np.int64)
    for j in range(upto):
        right = remainders[j]
        right_data = orthogonalize_other(right.data, left.extras)
        left_data = orthogonalize_other(left_data, right.extras)
        counts[j] = len(find_mutual_nns(left_data, right_data, k, prop_k, nn_method)[0])
    return counts


def fast_mnn(batches, cells, *, k=20, prop_k=None, ndist=3., merge_tree=None,
             auto_merge=False, min_batch_skip=0., nn_method='exhaustive'):
    """``.fast_mnn`` -> ``.fast_mnn_core`` on per-batch matrices (batch order).

    ``batches[b]`` holds the rows of batch ``b``; ``cells[b]`` their positions in
    the output. ``merge_tree`` is a binary nested list of batch indices
    (``None`` = progressive in batch order); ``min_batch_skip=None`` is R ``NA``;
    ``nn_method`` selects the BiocNeighbors search (``'kmknn'`` = R default).
    Returns the corrected matrix in output order and the merge information.
    """
    nb = len(batches)
    leaves = [_Node([b], batches[b], np.full(len(batches[b]), b), [], cells[b]) for b in range(nb)]
    if auto_merge:
        remainders = list(leaves)
        pairwise = np.zeros((nb, nb), dtype=np.int64)
        for i in range(nb):
            pairwise[i, :i] = _count_mnn_pairs(remainders[i], remainders, i, k, prop_k, nn_method)
    else:
        tree = _fill_tree(binarize_tree(list(range(nb)) if merge_tree is None else merge_tree), leaves)
    info = []
    lost = np.zeros((nb - 1, nb))
    final = None
    for mdx in range(nb - 1):
        if auto_merge:
            # .pick_best_merge: first maximum in column-major order of the lower triangle.
            cols, rows = np.nonzero(pairwise.T == pairwise.max())
            chosen = (int(rows[0]), int(cols[0]))
            left, right = remainders[chosen[0]], remainders[chosen[1]]
        else:
            left, right, path = _next_merge(tree)
        left_old = compute_perbatch_var(left.data, left.index, left.origin)
        right_old = compute_perbatch_var(right.data, right.index, right.origin)
        right_data = orthogonalize_other(right.data, left.extras)
        left_data = orthogonalize_other(left.data, right.extras)
        first, second = find_mutual_nns(left_data, right_data, k, prop_k, nn_method)
        if not len(first):
            raise ValueError('no mutual nearest neighbour pairs between batches '
                             f'{left.index} and {right.index}; R fastMNN fails here as well')
        averaged, _ = average_correction(left_data, first, right_data, second)
        overall = _colmeans(averaged)
        do_correct, skipped, magnitude = True, False, None
        if min_batch_skip is not None:
            magnitude = get_batch_magnitude(averaged, overall)
            if magnitude < min_batch_skip:
                do_correct, skipped = False, True
        if do_correct:
            left_data = center_along_batch_vector(left_data, overall)
            right_data = center_along_batch_vector(right_data, overall)
            to_add = [overall]
            re_avg, re_second = average_correction(left_data, first, right_data, second)
            left_new = compute_perbatch_var(left_data, left.index, left.origin)
            right_new = compute_perbatch_var(right_data, right.index, right.origin)
            right_data = tricube_weighted_correction(right_data, re_avg, re_second,
                                                     choose_k(k, prop_k, len(right_data)), ndist, nn_method)
        else:
            to_add = []
            left_new = compute_perbatch_var(left_data, left.index, left.origin)
            right_new = compute_perbatch_var(right_data, right.index, right.origin)
        lost[mdx, left.index] = 1 - left_new / left_old
        lost[mdx, right.index] = 1 - right_new / right_old
        info.append(dict(left=list(left.index), right=list(right.index),
                         pairs_left=left.cells[first], pairs_right=right.cells[second],
                         batch_size=magnitude, skipped=skipped))
        node = _Node(left.index + right.index, np.vstack([left_data, right_data]),
                     np.concatenate([left.origin, right.origin]),
                     left.extras + right.extras + to_add, np.concatenate([left.cells, right.cells]))
        if auto_merge:
            # .update_remainders
            remainders = [r for i, r in enumerate(remainders) if i not in chosen]
            keep = [i for i in range(len(pairwise)) if i not in chosen]
            if remainders:
                stats = _count_mnn_pairs(node, remainders, len(remainders), k, prop_k, nn_method)
                pairwise = np.vstack([pairwise[np.ix_(keep, keep)], stats[None, :]])
                pairwise = np.hstack([pairwise, np.zeros((len(pairwise), 1), dtype=np.int64)])
                remainders.append(node)
            else:
                final = node
        else:
            tree = _update_tree(tree, path, node)
            final = tree
    out = np.empty_like(final.data)
    out[final.cells] = final.data
    return out, info, lost


# ------------------------------------------------------------------ PCA

def batch_weights(levels, ncells, weights):
    """``.construct_weight_vector`` for batches in ``levels`` order.

    ``None``/``True``: equal weights; ``False``: cell counts; a mapping (dict or
    ``pandas.Series``) batch label -> weight (R named numeric vector); or a
    (nested) list tree of batch labels (R list ``weights``,
    ``.get_list_weights``). An unnamed numeric vector is rejected: R indexes the
    vector by batch name (``weights[b]``) in single-object mode, so unnamed
    weights give NA and ``svd`` fails there.
    """
    import pandas as pd
    n = len(levels)
    if weights is None or weights is True:
        return np.ones(n)
    if weights is False:
        return np.asarray(ncells, dtype=float)
    if isinstance(weights, pd.Series):
        if not weights.index.is_unique:
            raise ValueError('weights mapping must name every batch exactly once')
        weights = dict(zip(weights.index.tolist(), weights.tolist()))
    if isinstance(weights, dict):
        if len(weights) != n or any(level not in weights for level in levels):
            raise ValueError('weights mapping must name every batch exactly once')
        values = [weights[level] for level in levels]
    elif isinstance(weights, list) and any(isinstance(w, (list, str)) for w in weights):
        return _tree_weights(levels, weights)
    else:
        raise ValueError('weights must be None, bool, a batch-label mapping or a list tree of batch labels '
                         '(R single-object fastMNN indexes weights by batch name; unnamed numeric weights '
                         'give NA there)')
    out = []
    for value in values:
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)) \
                or not np.isfinite(value) or value <= 0:
            raise ValueError('weights must be finite positive reals')
        out.append(float(value))
    return np.array(out)


def _list_weights(tree, current=1.):
    """``.get_list_weights``: ``current`` split equally among the children."""
    reweight = current / len(tree)
    out = []
    for child in tree:
        if isinstance(child, list):
            if not child:
                raise ValueError("tree-like 'weights' contains an empty list")
            out.extend(_list_weights(child, reweight))
        else:
            out.append((child, reweight))
    return out


def _tree_weights(levels, tree):
    pairs = _list_weights(tree)
    lookup = {level: i for i, level in enumerate(levels)}
    try:
        idx = [lookup[label] for label, _ in pairs]
    except (KeyError, TypeError):
        raise ValueError("names in tree-like 'weights' do not match the batches") from None
    if sorted(idx) != list(range(len(levels))):
        raise ValueError("names in tree-like 'weights' do not match the batches")
    out = np.empty(len(levels))
    out[idx] = [w for _, w in pairs]
    return out


def multi_batch_pca(x, codes, nbatches, d, weights, *, get_variance=False, leftovers=None):
    """``.multi_pca_single`` with exact SVD (``.process_single_matrix_for_pca``).

    ``x``: cells x features (already cosine-normalized if requested); ``codes``:
    batch index per cell. Centres are the weighted mean of per-batch feature
    means; cells are scaled by ``sqrt(n_batch / weight_batch)`` for the SVD of
    the features x cells matrix; the PCs are ``centered^T u`` (unscaled).
    ``leftovers`` (cells x other features) gives their rotation as
    ``scaled_other %*% v / d`` (R ``get.all.genes``).
    """
    ncells = np.bincount(codes, minlength=nbatches).astype(float)
    centers = 0
    for b in range(nbatches):
        centers = centers + x[codes == b].mean(axis=0) * weights[b]
    centers = centers / weights.sum()
    w = np.sqrt(ncells[codes] / weights[codes])
    centered = x - centers
    scaled = centered / w[:, None]
    limit = min(scaled.shape)
    if d > limit:
        _warn('more singular values/vectors requested than available')
        d = limit
    # R: svd(as.matrix(scaled), nu = d, nv = ...) on the features x cells matrix
    # = LAPACK dgesdd JOBZ='S'; singular vector signs are LAPACK's, unchanged.
    u, s, vt = linalg.svd(scaled.T, full_matrices=False, lapack_driver='gesdd', check_finite=True)
    u = u[:, :d]
    pcs = centered @ u
    out = dict(pcs=pcs, rotation=u, centers=centers, d=d)
    if leftovers is not None:
        lc = 0
        for b in range(nbatches):
            lc = lc + leftovers[codes == b].mean(axis=0) * weights[b]
        lc = lc / weights.sum()
        left_scaled = (leftovers - lc) / w[:, None]
        out['leftover_rotation'] = (left_scaled.T @ vt[:d].T) / s[:d]
        out['leftover_centers'] = lc
    if get_variance:
        out['var_explained'] = s[:d] ** 2 / nbatches
        out['var_total'] = float(np.sum(scaled ** 2)) / nbatches
    return out

