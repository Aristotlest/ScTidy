"""Modified reducedMNN sequential core, 2026-11-13 (not the Standard Version).

Bio-Babel/Monocle3-python 11897dba, Jeffery Liu: Artistic-2.0.
Underlying batchelor (Aaron Lun, Laleh Haghverdi) / BiocNeighbors (Aaron Lun)
R algorithms: GPL-3. This modified core is distributed under GPL-3 with
upstream Artistic notices retained; see licenses/monocle3/ALIGNMENT-NOTICE.md.
No warranty. No monocle3-python/R runtime. Not Harmony or mean centering.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy import sparse
from sctidy.trajectory.monocle2_preprocessing import _integer
from sctidy.core._threads import single_threaded


def _knn(reference, query, k):
    """Exact Euclidean tree search; boundary ties resolve by reference row ID.

    Queries and tie expansions are rowwise: no dense cells-by-cells matrix,
    including when all coordinates coincide. Neighbor output is O(n*k).
    """
    k = min(k, len(reference))
    tree = cKDTree(reference)
    distances = np.empty((len(query), k)); indices = np.empty((len(query), k), dtype=int)
    for i, row in enumerate(query):
        d, ix = tree.query(row, k=min(k+1, len(reference)), workers=1)
        d, ix = np.atleast_1d(d), np.atleast_1d(ix)
        if len(d) > k and d[k] <= np.nextafter(d[k-1], np.inf):
            ix = np.asarray(tree.query_ball_point(row, np.nextafter(d[k-1], np.inf), workers=1), dtype=int)
        # Direct coordinate differences avoid cancellation under translation.
        dd = np.linalg.norm(reference[ix]-row, axis=1)
        order = np.lexsort((ix, dd))[:k]
        distances[i], indices[i] = dd[order], ix[order]
    return distances, indices


def _find_mutual_nn(left, right, k):
    _, lr = _knn(right, left, k)
    _, rl = _knn(left, right, k)
    li = np.repeat(np.arange(len(left)), lr.shape[1]); ri = lr.ravel()
    # Sparse intersection, not an n*k*k broadcast or n*n dense allocation.
    reverse = sparse.csr_matrix((np.ones(rl.size, dtype=bool),
        (np.repeat(np.arange(len(right)), rl.shape[1]), rl.ravel())),
        shape=(len(right), len(left)))
    mutual = np.asarray(reverse[ri, li]).ravel()
    return li[mutual], ri[mutual]


def _average(left, li, right, ri):
    ids, inverse, count = np.unique(ri, return_inverse=True, return_counts=True)
    out = np.zeros((len(ids), left.shape[1]))
    np.add.at(out, inverse, left[li]-right[ri])
    return out/count[:, None], ids


def _center(x, vector):
    norm = np.linalg.norm(vector)
    if not np.isfinite(norm) or norm == 0:
        raise ValueError('MNN batch direction is zero/nonfinite; R projection is undefined')
    unit = vector/norm
    loc = x @ unit
    return x + (loc.mean()-loc)[:, None]*unit


def _variance(x, origin, n_batches):
    out = np.full(n_batches, np.nan)
    for b in np.unique(origin):
        rows = x[origin == b]
        if len(rows) > 1:
            out[b] = np.var(rows, axis=0, ddof=1).sum()
    return out


def _batches(batch, n, batch_order):
    s = pd.Series(batch, copy=True)
    if len(s) != n or s.isna().any():
        raise ValueError('batch must match cells and contain no missing labels')
    if any(not isinstance(v, (str, int, float, np.integer, np.floating)) or isinstance(v, (bool, np.bool_)) for v in s):
        raise ValueError('batch labels must be strings or finite numbers, not booleans')
    if any(isinstance(v, (float, np.floating)) and not np.isfinite(v) for v in s):
        raise ValueError('batch labels must be finite')
    observed = list(pd.unique(s))
    if batch_order is not None:
        levels = list(batch_order)
        if len(levels) != len(observed) or len(set(levels)) != len(levels) or set(levels) != set(observed):
            raise ValueError('batch_order must contain each observed label exactly once')
    elif isinstance(s.dtype, pd.CategoricalDtype):
        levels = [v for v in s.cat.categories if v in observed]
    else:
        if len({isinstance(v, str) for v in observed}) > 1:
            raise ValueError('mixed string/numeric batches require explicit batch_order')
        levels = sorted(observed)
    indices = [np.flatnonzero(np.asarray(s == v)) for v in levels]
    return s, levels, indices


@single_threaded
def reduced_mnn(x, batch, *, k=20, ndist=3.0, batch_order=None):
    """Native exact sequential reducedMNN, cells x dimensions.

    k is capped independently by available cross-batch and MNN anchor counts
    as in R. No cosine normalization, PCA, auto-merge, restriction, prop.k or
    min.batch.skip alternative. Character batches sort by Python Unicode order;
    use ordered categorical/batch_order for explicit R factor order. Exact tie
    row ordering is deterministic here, not guaranteed identical to Kmknn.
    Zero correction direction and no-MNN merges raise, never silently skip.
    """
    if sparse.issparse(x):
        raise TypeError('reduced coordinates must be dense, not expression counts')
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or min(x.shape) < 1 or not np.isfinite(x).all():
        raise ValueError('x must be a nonempty finite cell-by-dimension matrix')
    k = _integer(k, 'k', 1)
    if isinstance(ndist, (bool, np.bool_)) or not np.isscalar(ndist) or not np.isfinite(ndist) or ndist < 1:
        raise ValueError('ndist must be finite and >= 1 (nonzero tricube support)')
    s, levels, ids = _batches(batch, len(x), batch_order)
    left = x[ids[0]].copy(); origin = np.zeros(len(left), dtype=int)
    original_ids = ids[0].copy(); extras = []; merges = []
    for b, rows in enumerate(ids[1:], 1):
        right = x[rows].copy()
        old = np.concatenate([_variance(left, origin, b+1)[:b],
                              _variance(right, np.full(len(right), b), b+1)[b:]])
        for vec in extras:
            right = _center(right, vec)
        li, ri = _find_mutual_nn(left, right, k)
        if not len(li):
            raise ValueError('MNN merge has no mutual pairs; refusing uncorrected concatenation')
        average, _ = _average(left, li, right, ri)
        overall = average.mean(axis=0)
        denom = np.mean(average**2, axis=0).sum()
        magnitude = np.sqrt(np.sum(overall**2)/denom) if denom > 0 else 0.
        left, right = _center(left, overall), _center(right, overall)
        new = np.concatenate([_variance(left, origin, b+1)[:b],
                              _variance(right, np.full(len(right), b), b+1)[b:]])
        average, anchors = _average(left, li, right, ri)
        dist, ix = _knn(right[anchors], right, k)
        bandwidth = np.maximum(1e-8, ndist*dist[:, (ix.shape[1]+1)//2-1])
        weights = (1-np.minimum(1, dist/bandwidth[:, None])**3)**3
        totals = weights.sum(axis=1)
        if np.any(totals <= 0):
            raise ValueError('tricube neighborhood has no positive support')
        weights /= totals[:, None]
        correction = np.zeros_like(right)
        for j in range(ix.shape[1]):
            correction += average[ix[:, j]]*weights[:, j, None]
        right += correction
        lost = np.full(len(levels), 0.)
        with np.errstate(divide='ignore', invalid='ignore'):
            lost[:b+1] = 1-new/old
        merges.append(dict(left_batches=np.arange(b), right_batch=b,
            pairs=np.column_stack((original_ids[li], rows[ri])),
            batch_vector=overall, batch_magnitude=float(magnitude), lost_variance=lost,
            effective_cross_k=np.array([min(k, len(left)), min(k, len(right))]),
            effective_smoothing_k=ix.shape[1]))
        left = np.vstack((left, right)); extras.append(overall)
        origin = np.concatenate((origin, np.full(len(right), b)))
        original_ids = np.concatenate((original_ids, rows))
    corrected = np.empty_like(x); corrected[original_ids] = left
    if not np.isfinite(corrected).all():
        raise ValueError('MNN correction produced nonfinite coordinates')
    return dict(corrected=corrected, batch=s.to_numpy(copy=True),
                batch_order=levels, merges=merges, k=k, ndist=float(ndist))
