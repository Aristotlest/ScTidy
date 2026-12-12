"""R stats::dist / hclust / cutree semantics in NumPy (private).

Ports the structure of R's distance.c, hclust.f (Murtagh NN-list
Lance-Williams update with first-minimum tie handling) and hcass2 (merge sign
convention and leaf ``order``). Validated against R 4.4 in
tests/_r/test_r_hclust_oracle.py, including tied distances; not a scipy wrapper,
because scipy's linkage/leaves_list order and tie choices differ from R.
"""
import numpy as np

DIST_METHODS = ('euclidean', 'maximum', 'manhattan', 'canberra', 'binary', 'minkowski')
HCLUST_METHODS = ('ward.D', 'single', 'complete', 'average', 'mcquitty', 'median', 'centroid', 'ward.D2')
# Public linkage names: 'ward' is R ward.D2 (Ward on Euclidean distances, as SciPy
# 'ward'); 'ward_d' is R ward.D (Ward update applied to unsquared distances).
LINKAGE_METHODS = ('ward_d', 'single', 'complete', 'average', 'mcquitty', 'median', 'centroid', 'ward')
_R_LINKAGE = {'ward_d': 'ward.D', 'ward': 'ward.D2'}


def r_linkage_name(method):
    """R hclust name for a public linkage name (``'ward'`` -> ``'ward.D2'``)."""
    return _R_LINKAGE.get(method, method)


_NA_METHODS = ('euclidean', 'maximum', 'manhattan', 'minkowski')


def r_dist(x, method='euclidean', p=2., allow_na=False):
    """Full symmetric distance matrix with R dist() per-pair arithmetic.

    Columns are accumulated sequentially like the C loops. By default inputs
    must be finite. ``allow_na=True`` applies R's NA rule for euclidean,
    maximum, manhattan and minkowski: a column is skipped for a pair when
    either value is NaN; sums are then rescaled by ``count / ncol``
    (``dist /= count/nc``), maximum is not rescaled, and a pair with no
    usable column is NA, which raises below like any non-finite distance.
    """
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or not (allow_na or np.isfinite(x).all()):
        raise ValueError('dist input must be a finite 2-D matrix')
    if method not in DIST_METHODS:
        raise ValueError(f'distance method must be one of {", ".join(DIST_METHODS)}')
    if allow_na and method not in _NA_METHODS:
        raise ValueError(f'allow_na supports only {", ".join(_NA_METHODS)} distances')
    n, nc = x.shape
    a, b = x[:, None, :], x[None, :, :]
    out = np.full((n, n), -np.finfo(float).max) if method == 'maximum' else np.zeros((n, n))
    count = np.zeros((n, n))
    if method in _NA_METHODS:
        for j in range(nc):
            dev = a[..., j] - b[..., j]
            use = ~np.isnan(dev)          # both_non_NA and !ISNAN(dev)
            if method == 'euclidean':
                out += np.where(use, dev * dev, 0.)
            elif method == 'maximum':
                out = np.where(use & (np.abs(dev) > out), np.abs(dev), out)
            elif method == 'manhattan':
                out += np.where(use, np.abs(dev), 0.)
            else:
                dev = np.abs(dev)
                out += np.where(use, dev * dev if p == 2 else np.power(dev, p), 0.)
            count += use
        if allow_na:
            if method != 'maximum':
                partial = (count != nc) & (count > 0)
                out[partial] /= count[partial] / nc
            out[count == 0] = np.nan
        if method == 'euclidean':
            out = np.sqrt(out)
        elif method == 'minkowski':
            out = np.power(out, 1. / p)
    elif method == 'canberra':
        count = np.zeros((n, n))
        tiny = np.finfo(float).tiny
        for j in range(nc):
            total = np.abs(a[..., j]) + np.abs(b[..., j])     # R >= 4: |x|+|y| denominator
            diff = np.abs(a[..., j] - b[..., j])
            use = (total > tiny) | (diff > tiny)
            with np.errstate(divide='ignore', invalid='ignore'):
                dev = np.where(use, diff / np.where(use, total, 1.), 0.)
            out += dev
            count += use
        with np.errstate(divide='ignore', invalid='ignore'):
            out = np.where(count != nc, out / (count / nc), out)
        out[count == 0] = np.nan
    else:  # binary
        nonzero = x != 0
        either = (nonzero[:, None, :] | nonzero[None, :, :]).sum(-1)
        one = (nonzero[:, None, :] ^ nonzero[None, :, :]).sum(-1)
        with np.errstate(divide='ignore', invalid='ignore'):
            out = np.where(either == 0, 0., one / np.where(either == 0, 1, either))
    np.fill_diagonal(out, 0.)
    if not np.isfinite(out).all():
        raise ValueError(f'{method} distance produced NA/NaN/Inf; hclust is undefined')
    return out


def r_hclust(distance, method='complete'):
    """Return (merge, height, order) exactly as R hclust: merge uses R's signed
    convention (-i singleton 1-based, +j earlier step), order is 0-based leaves."""
    if method not in HCLUST_METHODS:
        raise ValueError(f'hclust method must be one of {", ".join(HCLUST_METHODS)}')
    opt = HCLUST_METHODS.index(method) + 1          # ward.D=1 ... ward.D2=8
    diss = np.array(distance, dtype=float, copy=True)
    n = len(diss)
    if n < 2:
        raise ValueError('hclust requires at least two observations')
    if opt == 8:
        diss = diss * diss
    inf = 1e300
    membr = np.ones(n)
    flag = np.ones(n, dtype=bool)
    nn = np.zeros(n, dtype=int)
    disnn = np.full(n, inf)
    for i in range(n - 1):                          # NN to the RIGHT of i, first minimum
        dmin, jm = inf, 0
        for j in range(i + 1, n):
            if dmin > diss[i, j]:
                dmin, jm = diss[i, j], j
        nn[i], disnn[i] = jm, dmin
    ia, ib, crit = np.zeros(n - 1, dtype=int), np.zeros(n - 1, dtype=int), np.zeros(n - 1)
    for step in range(n - 1):
        dmin, im, jm = inf, 0, 0
        for i in range(n - 1):
            if flag[i] and disnn[i] < dmin:
                dmin, im, jm = disnn[i], i, nn[i]
        i2, j2 = min(im, jm), max(im, jm)
        ia[step], ib[step] = i2, j2
        crit[step] = np.sqrt(dmin) if opt == 8 else dmin
        flag[j2] = False
        dmin, jj = inf, 0
        xx = diss[i2, j2]
        for k in range(n):
            if not flag[k] or k == i2:
                continue
            d1, d2 = diss[i2, k], diss[j2, k]
            mi, mj, mk = membr[i2], membr[j2], membr[k]
            if opt in (1, 8):
                new = ((mi + mk) * d1 + (mj + mk) * d2 - mk * xx) / (mi + mj + mk)
            elif opt == 2:
                new = min(d1, d2)
            elif opt == 3:
                new = max(d1, d2)
            elif opt == 4:
                new = (mi * d1 + mj * d2) / (mi + mj)
            elif opt == 5:
                new = (d1 + d2) / 2
            elif opt == 6:
                new = ((d1 + d2) - xx / 2) / 2
            else:
                new = (mi * d1 + mj * d2 - mi * mj * xx / (mi + mj)) / (mi + mj)
            diss[i2, k] = diss[k, i2] = new
            if i2 < k:
                if new < dmin:
                    dmin, jj = new, k
            elif new < disnn[k]:                    # non-monotone fix: i2 may be k's NN
                disnn[k], nn[k] = new, i2
        membr[i2] += membr[j2]
        disnn[i2], nn[i2] = dmin, jj
        for i in range(n - 1):
            if flag[i] and (nn[i] == i2 or nn[i] == j2):
                dmin, jj = inf, 0
                for j in range(i + 1, n):
                    if flag[j] and diss[i, j] < dmin:
                        dmin, jj = diss[i, j], j
                nn[i], disnn[i] = jj, dmin
    merge, order = _hcass2(n, ia + 1, ib + 1)
    return merge, crit, order


def _hcass2(n, ia, ib):
    iia, iib = ia.astype(int).copy(), ib.astype(int).copy()
    for i in range(n - 2):
        k = min(ia[i], ib[i])
        for j in range(i + 1, n - 1):
            if ia[j] == k:
                iia[j] = -(i + 1)
            if ib[j] == k:
                iib[j] = -(i + 1)
    iia, iib = -iia, -iib
    for i in range(n - 1):
        if iia[i] > 0 and iib[i] < 0:
            iia[i], iib[i] = iib[i], iia[i]
        if iia[i] > 0 and iib[i] > 0:
            iia[i], iib[i] = min(iia[i], iib[i]), max(iia[i], iib[i])
    order = [iia[n - 2], iib[n - 2]]
    for i in range(n - 2, 0, -1):                   # expand cluster i (1-based) in place
        j = order.index(i)
        order[j:j + 1] = [iia[i - 1], iib[i - 1]]
    return np.c_[iia, iib], -np.asarray(order) - 1


def r_cutree(merge, k):
    """R cutree(tree, k): groups numbered by first appearance in observation order."""
    n = len(merge) + 1
    if not 1 <= k <= n:
        raise ValueError('k must be between 1 and the number of observations')
    parent = list(range(n))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    members = {}
    for step in range(n - k):
        sides = []
        for v in merge[step]:
            sides.append(-v - 1 if v < 0 else members[v])
        a, b = root(sides[0]), root(sides[1])
        parent[b] = a
        members[step + 1] = a
    labels, seen = np.zeros(n, dtype=int), {}
    for i in range(n):
        labels[i] = seen.setdefault(root(i), len(seen) + 1)
    return labels
