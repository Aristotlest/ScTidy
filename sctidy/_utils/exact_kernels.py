"""numba kernels that speed up exact code paths without changing a single bit of their output.

The kernels only gather, compare and select. Every sum that the former code left to
NumPy is still computed by NumPy on the same values in the same order, and the one
arithmetic kernel (:func:`block_topk`) repeats scikit-learn's elementwise operations one
at a time, compiled without ``fastmath``, so no operation is reassociated or contracted.
Bitwise equality with the former implementations is asserted in
``tests/test_exact_kernels.py``. Never compile these kernels with ``fastmath``.
"""
import math

import numpy as np
from numba import njit


@njit(cache=True)
def split_columns(indptr, indices, data, side, n1, n2):
    """Split the stored entries of each CSC column by row side (1 or 2; 0 = neither).

    Returns ``(data1, ptr1, data2, ptr2)``: the entries of side-1 and side-2 rows of every
    column, in stored order, with column pointers. This is the data scipy's row fancy
    indexing ``csc[rows]`` produces for unique ``rows`` (stored order, whatever the order
    of ``rows``). ``n1``/``n2`` are the totals from :func:`count_columns`.
    """
    ncol = len(indptr) - 1
    data1 = np.empty(n1, data.dtype)
    data2 = np.empty(n2, data.dtype)
    ptr1 = np.empty(ncol + 1, np.int64)
    ptr2 = np.empty(ncol + 1, np.int64)
    k1 = 0
    k2 = 0
    for j in range(ncol):
        ptr1[j] = k1
        ptr2[j] = k2
        for p in range(indptr[j], indptr[j + 1]):
            s = side[indices[p]]
            if s == 1:
                data1[k1] = data[p]
                k1 += 1
            elif s == 2:
                data2[k2] = data[p]
                k2 += 1
    ptr1[ncol] = k1
    ptr2[ncol] = k2
    return data1, ptr1, data2, ptr2


@njit(cache=True)
def count_columns(indptr, indices, side):
    """Stored entries of side-1 and side-2 rows in each CSC column."""
    ncol = len(indptr) - 1
    c1 = np.zeros(ncol, np.int64)
    c2 = np.zeros(ncol, np.int64)
    for j in range(ncol):
        for p in range(indptr[j], indptr[j + 1]):
            s = side[indices[p]]
            if s == 1:
                c1[j] += 1
            elif s == 2:
                c2[j] += 1
    return c1, c2


@njit(cache=True)
def gather_rows(indptr, indices, data, columns, position, nnz):
    """``csc[rows][:, columns].tocsc()`` with sorted indices, for unique ``rows``.

    ``position[r]`` is the output row of input row ``r`` (-1 if not selected); ``nnz`` is
    the number of selected entries. Values are copied, never combined.
    """
    out_ptr = np.empty(len(columns) + 1, np.int64)
    out_idx = np.empty(nnz, np.int64)
    out_data = np.empty(nnz, data.dtype)
    n = 0
    for c in range(len(columns)):
        j = columns[c]
        out_ptr[c] = n
        start = n
        for p in range(indptr[j], indptr[j + 1]):
            q = position[indices[p]]
            if q >= 0:
                out_idx[n] = q
                out_data[n] = data[p]
                n += 1
        if n - start > 1:
            order = np.argsort(out_idx[start:n])
            idx = out_idx[start:n][order]
            val = out_data[start:n][order]
            out_idx[start:n] = idx
            out_data[start:n] = val
    out_ptr[len(columns)] = n
    return out_ptr, out_idx, out_data


@njit(cache=True)
def count_selected(indptr, indices, columns, position):
    """Number of entries of ``columns`` whose row has ``position >= 0``."""
    n = 0
    for c in range(len(columns)):
        j = columns[c]
        for p in range(indptr[j], indptr[j + 1]):
            if position[indices[p]] >= 0:
                n += 1
    return n


@njit(cache=True)
def gather_pairs(indptr, indices, weights, first, last, offsets):
    """Concatenate ``weights[np.ix_(genes, genes)].ravel()`` for rows ``first..last-1``.

    ``genes`` are the stored column indices of each CSR row; ``offsets`` (length
    ``last - first + 1``) gives each row's slice of the returned buffer.
    """
    out = np.empty(offsets[-1], weights.dtype)
    for i in range(first, last):
        lo = indptr[i]
        g = indptr[i + 1] - lo
        k = offsets[i - first]
        for a in range(g):
            ra = indices[lo + a]
            for b in range(g):
                out[k] = weights[ra, indices[lo + b]]
                k += 1
    return out


@njit(cache=True)
def _greater(d1, i1, d2, i2):
    return d1 > d2 or (d1 == d2 and i1 > i2)


@njit(cache=True)
def _sift_down(hd, hi, pos, size):
    while True:
        left = 2 * pos + 1
        if left >= size:
            return
        big = left
        right = left + 1
        if right < size and _greater(hd[right], hi[right], hd[left], hi[left]):
            big = right
        if _greater(hd[big], hi[big], hd[pos], hi[pos]):
            hd[pos], hd[big] = hd[big], hd[pos]
            hi[pos], hi[big] = hi[big], hi[pos]
            pos = big
        else:
            return


@njit(cache=True)
def block_topk(gram, xx, yy, start, k, out_dist, out_idx):
    """Exact top-k of one block of scikit-learn Euclidean distances, self excluded.

    ``gram`` is ``X @ Y.T`` for block rows ``start..``; ``xx``/``yy`` are the squared row
    norms. Each distance is ``sqrt(maximum((-2*g + xx) + yy, 0))`` evaluated in
    scikit-learn's order (``maximum`` keeps ``-0.0``, as ``np.maximum`` does). The k
    smallest by (distance, index) are kept with a bounded max-heap and written in that
    order, the order the former partition + lexsort produced.
    """
    n = gram.shape[1]
    hd = np.empty(k)
    hi = np.empty(k, np.int64)
    for r in range(gram.shape[0]):
        i = start + r
        x2 = xx[r]
        size = 0
        for j in range(n):
            if j == i:
                continue
            t = -2.0 * gram[r, j]
            t = t + x2
            t = t + yy[j]
            if not (t >= 0.0 or t != t):
                t = 0.0
            d = math.sqrt(t)
            if size < k:
                pos = size
                hd[pos] = d
                hi[pos] = j
                size += 1
                while pos > 0:
                    parent = (pos - 1) // 2
                    if _greater(hd[pos], hi[pos], hd[parent], hi[parent]):
                        hd[pos], hd[parent] = hd[parent], hd[pos]
                        hi[pos], hi[parent] = hi[parent], hi[pos]
                        pos = parent
                    else:
                        break
            elif d < hd[0]:
                hd[0] = d
                hi[0] = j
                _sift_down(hd, hi, 0, size)
        # heap sort: repeatedly move the maximum to the end
        for end in range(size - 1, 0, -1):
            hd[0], hd[end] = hd[end], hd[0]
            hi[0], hi[end] = hi[end], hi[0]
            _sift_down(hd, hi, 0, end)
        for c in range(k):
            out_dist[i, c] = hd[c]
            out_idx[i, c] = hi[c]
