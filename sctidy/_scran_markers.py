"""numba kernels for sc_markers.score_markers (scran 1.34 scoreMarkers port)."""
import numpy as np
from numba import njit


@njit(cache=False)
def group_stats_and_auc(indptr, indices, data, codes, ncells, left, right):
    """Per gene (CSC column over cells): group sums, centred variances,
    detected counts and pairwise Mann-Whitney U (left > right, ties 0.5).

    ``data`` must be strictly positive (zeros eliminated); zeros are therefore
    the smallest value. ``codes`` is the 0-based group of each cell, -1 to skip.
    """
    n_genes = indptr.size - 1
    k = ncells.size
    n_pairs = left.size
    means = np.empty((n_genes, k))
    variances = np.empty((n_genes, k))
    detected = np.zeros((n_genes, k))
    u_stat = np.empty((n_genes, n_pairs))
    counts = np.zeros(k, np.int64)
    offsets = np.zeros(k + 1, np.int64)
    for g in range(n_genes):
        start, stop = indptr[g], indptr[g + 1]
        counts[:] = 0
        for p in range(start, stop):
            c = codes[indices[p]]
            if c >= 0:
                counts[c] += 1
        offsets[0] = 0
        for c in range(k):
            offsets[c + 1] = offsets[c] + counts[c]
        values = np.empty(offsets[k])
        fill = offsets[:k].copy()
        for p in range(start, stop):
            c = codes[indices[p]]
            if c >= 0:
                values[fill[c]] = data[p]
                fill[c] += 1
        for c in range(k):
            seg = values[offsets[c]:offsets[c + 1]]
            seg.sort()
            total = 0.0
            for v in seg:
                total += v
            n = ncells[c]
            m = total / n
            ss = 0.0
            for v in seg:
                ss += (v - m) * (v - m)
            ss += (n - counts[c]) * m * m
            means[g, c] = m
            variances[g, c] = ss / (n - 1) if n > 1 else np.nan
            detected[g, c] = counts[c]
        for q in range(n_pairs):
            a, b = left[q], right[q]
            za = ncells[a] - counts[a]
            zb = ncells[b] - counts[b]
            u = 0.5 * za * zb
            sa = values[offsets[a]:offsets[a + 1]]
            sb = values[offsets[b]:offsets[b + 1]]
            lt = 0
            le = 0
            nb = sb.size
            for v in sa:
                while lt < nb and sb[lt] < v:
                    lt += 1
                if le < lt:
                    le = lt
                while le < nb and sb[le] <= v:
                    le += 1
                u += zb + lt + 0.5 * (le - lt)
            u_stat[g, q] = u
    return means, variances, detected, u_stat
