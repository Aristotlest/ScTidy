"""Private numerics for the Seurat 6.0.1 scSLIDE sample-level ports.

Pure Python (numpy/scipy).  Each helper names the R routine it reproduces;
the public wrappers and their parity boundaries live in ``sc_sample_density``
and docs/SEURAT6_SAMPLE_LEVEL.md.
"""
import math
import warnings

import numpy as np
from scipy import linalg, sparse
from scipy.spatial import cKDTree

from sctidy._r.random import _RUnif, _r_sample, _sample_int_replace, _sample_prob_replace

__all__ = []

_SCALE_MAX = 10.0                                       # ScaleData / known-stats default


# --------------------------------------------------------------------------
# LeverageScore.default (Seurat 6.0.1 sketching.R)
# --------------------------------------------------------------------------
def _leverage_score(mat, ndims, seed, nsketch=5000, eps=0.5):
    """Leverage score of each column (cell) of a features x cells matrix.

    * ``ncells < 1.5 * nsketch``: R takes ``irlba(A, nv)$v``; the exact SVD is
      used here (same subspace, without irlba's Lanczos tolerance).
    * otherwise: CountSketch -> dense LINPACK-convention QR -> backsolve ->
      JLEmbed, with R's RNG streams reproduced draw for draw.
    """
    mat = np.asarray(mat, dtype=np.float64)
    nf, nc = mat.shape
    if nc < nsketch * 1.5:
        nv = min(50, nf - 1, nc - 1)
        if nv < 1:
            raise ValueError(f'Cannot compute leverage scores from {nf} features and {nc} cells: '
                             'at least two of each are needed')
        _, _, vt = np.linalg.svd(mat, full_matrices=False)
        v = vt[:nv].T
        return np.einsum('ij,ij->i', v, v)
    if nf > 5000:
        raise ValueError('too slow')
    if nf > nc / 1.1:
        raise ValueError('too square')
    ndims = nc if ndims is None else int(ndims)
    if nsketch < 1.1 * nf:
        nsketch = 1.1 * nf
        if nsketch != math.floor(nsketch):
            raise ValueError("nsketch = 1.1 * n_features is not a whole number; R's CountSketch would "
                             'draw sketch rows beyond the truncated sketch dimension. Not ported.')
        warnings.warn(f"'nsketch' is too close to the number of features, setting to {round(nsketch, 2)}",
                      UserWarning, stacklevel=3)
    nsketch = int(min(nsketch, ndims))
    # CountSketch: set.seed(seed); sample.int(nsketch, ncells, TRUE); sample(c(-1, 1), ncells, TRUE)
    unif = _RUnif(seed)
    rows = _sample_int_replace(unif, nsketch, nc)
    signs = np.array([-1.0, 1.0])[_sample_int_replace(unif, 2, nc)]
    sa = np.zeros((nsketch, nf))
    np.add.at(sa, rows, signs[:, None] * mat.T)
    # base::qr() on a dgCMatrix falls through to the dense LINPACK dqrdc2, whose
    # Householder sign convention (R[i, i] = -sign(x_ii) * norm) equals LAPACK
    # geqrf's.  dqrdc2 pivots near-degenerate columns (tol 1e-7); pivoting is
    # not ported, so such inputs are rejected (the caller retries without
    # zero-variance features, as R does after its backsolve failure).
    r = np.linalg.qr(sa, mode='r')
    col_norm = np.linalg.norm(sa, axis=0)
    if (np.abs(np.diag(r)) <= 1e-7 * np.where(col_norm > 0, col_norm, 1.0)).any() or (col_norm == 0).any():
        raise ValueError('rank-deficient sketch: LINPACK column pivoting is not ported')
    r_inv = linalg.solve_triangular(r, np.eye(nf), lower=False)
    # JLEmbed(nrow = nf, ncol = ndims, eps, seed), method "li"
    n_jl = int(math.floor(4 * math.log(ndims) / ((eps ** 2) / 2 - (eps ** 3 / 3))))
    s = math.ceil(math.sqrt(n_jl))
    prob = np.array([1 / (2 * s), 1 - (1 / s), 1 / (2 * s)])
    draws = _sample_prob_replace(_RUnif(seed), prob, nf * n_jl)
    jl = (draws - 1).astype(np.float64).reshape((nf, n_jl), order='F')
    z = mat.T @ (r_inv @ jl)
    return np.einsum('ij,ij->i', z, z)


def _row_var(mat_fc):
    """Seurat ``RowVarSparse`` / ``RowVar``: per-row variance with n - 1."""
    m = mat_fc.mean(axis=1, keepdims=True)
    return ((mat_fc - m) ** 2).sum(axis=1) / (mat_fc.shape[1] - 1)


def _leverage_with_retry(mat_fc, ndims, seed):
    """LeverageScore.StdAssay: on failure retry without zero-variance rows."""
    try:
        return _leverage_score(mat_fc, ndims, seed)
    except ValueError as first:
        keep = _row_var(mat_fc) > 0
        if keep.all():
            warnings.warn(f'LeverageScore failed on full matrix ({first}), retrying with same data '
                          '(no zero-variance features found).', UserWarning, stacklevel=3)
        else:
            warnings.warn(f'LeverageScore failed on full matrix ({first}). Removed {int((~keep).sum())} '
                          'zero-variance features and retrying.', UserWarning, stacklevel=3)
        return _leverage_score(mat_fc[keep], ndims, seed)


# --------------------------------------------------------------------------
# ScaleData.default (FastSparseRowScale / FastDenseRowScale) and known stats
# --------------------------------------------------------------------------
def _scale_rows(mat_cf, scale_max=_SCALE_MAX):
    """``ScaleData`` of a cells x features matrix (centre, scale with n - 1, clip above).

    Sums use the one-pass ``sumsq - sum^2 / n`` numerator of the C++ kernel;
    features with zero or undefined sigma become 0 everywhere.
    """
    if sparse.issparse(mat_cf):
        mat_cf = mat_cf.toarray()
    x = np.asarray(mat_cf, dtype=np.float64)
    n = x.shape[0]
    total = x.sum(axis=0)
    sumsq = (x * x).sum(axis=0)
    mean = total / n
    with np.errstate(invalid='ignore', divide='ignore'):
        sigma = np.sqrt((sumsq - total * total / n) / (n - 1))
    valid = (sigma > 0) & np.isfinite(sigma)
    inv = np.zeros_like(sigma)
    inv[valid] = 1.0 / sigma[valid]
    out = (x - mean) * inv
    out[:, ~valid] = 0.0
    np.minimum(out, scale_max, out=out)
    return out


def _scale_known(mat_cf, mean, sd, scale_max=_SCALE_MAX):
    """``FastSparseRowScaleWithKnownStats``: (x - mu) / sigma, clipped above only."""
    if sparse.issparse(mat_cf):
        mat_cf = mat_cf.toarray()
    out = (np.asarray(mat_cf, dtype=np.float64) - mean) / sd
    np.minimum(out, scale_max, out=out)
    return out


# --------------------------------------------------------------------------
# Nearest neighbours and WNN (Seurat clustering.R)
# --------------------------------------------------------------------------
def _l2norm(mat):
    """Seurat ``L2Norm`` by row; non-finite results set to 0."""
    mat = np.asarray(mat, dtype=np.float64)
    with np.errstate(invalid='ignore', divide='ignore'):
        out = mat / np.sqrt((mat ** 2).sum(axis=1))[:, None]
    out[~np.isfinite(out)] = 0.0
    return out


def _knn(ref, query, k):
    """Exact Euclidean kNN (RANN ``nn2`` searchtype 'standard', eps 0); 0-based indices."""
    dist, idx = cKDTree(ref).query(query, k=k, workers=1)
    if k == 1:
        dist, idx = dist[:, None], idx[:, None]
    return np.asarray(idx, dtype=np.int64), np.asarray(dist, dtype=np.float64)


def _row_dist(a, b):
    """Row-wise Euclidean distance (Seurat ``fast_dist`` / ``impute_dist`` core)."""
    d = a - b
    return np.sqrt((d * d).sum(axis=-1))


def _predict(emb_norm, nn_idx):
    """``PredictAssay`` on an embedding: neighbour mean, self column dropped if detected."""
    n = nn_idx.shape[0]
    check = _r_sample(n, min(50, n), 4273)          # set.seed(4273); sample(1:n, min(50, n))
    if (nn_idx[check, 0] == check).all():
        nn_idx = nn_idx[:, 1:]
    return emb_norm[nn_idx].mean(axis=1)


def _modality_weights(embeddings, k_nn, l2_norm, fixed):
    """``FindModalityWeights`` with ``snn.far.nn = FALSE`` and exact self-query kNN.

    Returns per-modality weights, sigma (k_nn-th neighbour distance minus the
    nearest non-self distance) and nearest distances.
    """
    norm = [_l2norm(e) if l2_norm else np.asarray(e, dtype=np.float64) for e in embeddings]
    nn = [_knn(e, e, k_nn) for e in norm]
    nearest = [d[:, 1] for _, d in nn]
    sigma = [d[:, k_nn - 1] - nd for (_, d), nd in zip(nn, nearest)]
    n = norm[0].shape[0]
    m = len(norm)
    if fixed is not None:
        weights = [np.full(n, float(w)) for w in fixed]
        return {'weights': weights, 'sigma': sigma, 'nearest_dist': nearest}
    within, cross = [], []
    for r in range(m):
        pred = _predict(norm[r], nn[r][0])
        within.append(np.maximum(_row_dist(norm[r], pred) - nearest[r], 0.0))
        cross.append([np.maximum(_row_dist(norm[r], _predict(norm[r], nn[r2][0])) - nearest[r], 0.0)
                      for r2 in range(m) if r2 != r])
    with np.errstate(invalid='ignore', divide='ignore', over='ignore'):
        scores = []
        for r in range(m):
            wk = np.exp(-(within[r] / sigma[r]))
            cols = [np.clip(wk / (np.exp(-(c / sigma[r])) + 1e-4), 0, 200) for c in cross[r]]
            scores.append(np.column_stack(cols))
        total = np.exp(np.column_stack(scores)).sum(axis=1)
        weights = [np.exp(s).sum(axis=1) / total for s in scores]
    return {'weights': weights, 'sigma': sigma, 'nearest_dist': nearest}


def _multimodal_nn(ref_embeddings, query_embeddings, weights, sigma, nearest, k_nn, knn_range,
                   l2_norm, kernel_power=1.0):
    """``MultiModalNN`` with a separate query and exact per-modality kNN."""
    if l2_norm:
        ref = [_l2norm(e) for e in ref_embeddings]
        qry = [_l2norm(e) for e in query_embeddings]
    else:
        ref = [np.asarray(e, dtype=np.float64) for e in ref_embeddings]
        qry = [np.asarray(e, dtype=np.float64) for e in query_embeddings]
    nq = qry[0].shape[0]
    per = [_knn(rf, q, knn_range)[0] for rf, q in zip(ref, qry)]
    out_idx = np.zeros((nq, k_nn), dtype=np.int64)
    out_w = np.zeros((nq, k_nn))
    for x in range(nq):
        cand = per[0][x]
        for other in per[1:]:                        # Reduce(union): keep first-seen order
            row = other[x]
            cand = np.concatenate([cand, row[~np.isin(row, cand)]])
        total = np.zeros(len(cand))
        for r in range(len(ref)):
            d = np.maximum(_row_dist(qry[r][x], ref[r][cand]) - nearest[r][x], 0.0)
            with np.errstate(invalid='ignore', divide='ignore'):
                total = total + np.exp(-((d / sigma[r][x]) ** kernel_power)) * weights[r][x]
        order = np.argsort(-total, kind='stable')[:k_nn]
        out_idx[x] = cand[order]
        out_w[x] = total[order]
    dist = np.sqrt(np.clip((1 - out_w) / 2, 0, 1))
    return out_idx, dist
