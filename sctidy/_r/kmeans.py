"""R ``stats::kmeans(algorithm = "Hartigan-Wong")`` port (R 4.6.2).

``_kmns`` translates the Fortran ``kmns.f`` of R 4.6.2 (src/library/stats/src;
AS 136, Hartigan & Wong 1979, double-precision version by B. D. Ripley,
identical to R trunk): subroutines KMNS, OPTRA and QTRAN, including the
single-precision ``BIG = 1.E30`` literal, the early-exit distance loops, the
Quick-TRANSfer step limit ``50 * m`` and the final centre / within-cluster
sum-of-squares loop order. ``r_kmeans`` reproduces the R wrapper
(``stats::kmeans``): initial centres are rows of ``unique(x)`` drawn with R's
``sample.int`` from the ``set.seed(seed)`` stream (``sctidy._r.random``), one draw
per start, and the start with the smallest ``sum(withinss)`` (long-double
accumulation, as R's ``sum``) wins, ties keeping the earlier start. R errors
(``ifault`` 1 and 3) raise ``ValueError``; R warnings (non-convergence,
Quick-TRANSfer limit) are emitted as ``UserWarning`` with R's text.
"""
import warnings

import numpy as np

from sctidy._r.random import _RUnif, _sample_int
from sctidy._utils.paths import SKIP_PACKAGE_FRAMES

try:  # numba is a hard dependency; plain Python is an identical slow fallback
    from numba import njit
except ImportError:  # pragma: no cover
    def njit(*args, **kwargs):
        return (lambda f: f) if not args or not callable(args[0]) else args[0]

# Fortran ``DATA BIG /1.E30/``: a default-REAL literal widened to double.
_BIG = float(np.float32(1e30))


@njit(cache=True)
def _optra(a, c, ic1, ic2, nc, an1, an2, ncp, d, itran, live, indx):
    """AS 136.1 optimal-transfer stage. Cluster ids are 0-based, step ids 1-based."""
    m, n = a.shape
    k = c.shape[0]
    for l in range(k):
        if itran[l] == 1:
            live[l] = m + 1
    for i0 in range(m):
        i = i0 + 1
        indx += 1
        l1 = ic1[i0]
        l2 = ic2[i0]
        ll = l2
        if nc[l1] != 1:
            if ncp[l1] != 0:
                de = 0.0
                for j in range(n):
                    df = a[i0, j] - c[l1, j]
                    de = de + df * df
                d[i0] = de * an1[l1]
            da = 0.0
            for j in range(n):
                db = a[i0, j] - c[l2, j]
                da = da + db * db
            r2 = da * an2[l2]
            for l in range(k):
                if (i >= live[l1] and i >= live[l]) or l == l1 or l == ll:
                    continue
                rr = r2 / an2[l]
                dc = 0.0
                skip = False
                for j in range(n):
                    dd = a[i0, j] - c[l, j]
                    dc = dc + dd * dd
                    if dc >= rr:
                        skip = True
                        break
                if skip:
                    continue
                r2 = dc * an2[l]
                l2 = l
            if r2 >= d[i0]:
                ic2[i0] = l2
            else:
                indx = 0
                live[l1] = m + i
                live[l2] = m + i
                ncp[l1] = i
                ncp[l2] = i
                al1 = float(nc[l1])
                alw = al1 - 1.0
                al2 = float(nc[l2])
                alt = al2 + 1.0
                for j in range(n):
                    c[l1, j] = (c[l1, j] * al1 - a[i0, j]) / alw
                    c[l2, j] = (c[l2, j] * al2 + a[i0, j]) / alt
                nc[l1] -= 1
                nc[l2] += 1
                an2[l1] = alw / al1
                an1[l1] = _BIG
                if alw > 1.0:
                    an1[l1] = alw / (alw - 1.0)
                an1[l2] = alt / al2
                an2[l2] = alt / (alt + 1.0)
                ic1[i0] = l2
                ic2[i0] = l1
        if indx == m:
            return indx
    for l in range(k):
        itran[l] = 0
        live[l] = live[l] - m
    return indx


@njit(cache=True)
def _qtran(a, c, ic1, ic2, nc, an1, an2, ncp, d, itran, indx, imaxqtr):
    """AS 136.2 quick-transfer stage; returns ``(indx, imaxqtr)`` (``-1`` on step limit)."""
    m, n = a.shape
    icoun = 0
    istep = 0
    while True:
        for i0 in range(m):
            icoun += 1
            istep += 1
            if istep >= imaxqtr:
                return indx, -1
            l1 = ic1[i0]
            l2 = ic2[i0]
            if nc[l1] != 1:
                if istep <= ncp[l1]:
                    da = 0.0
                    for j in range(n):
                        db = a[i0, j] - c[l1, j]
                        da = da + db * db
                    d[i0] = da * an1[l1]
                if istep < ncp[l1] or istep < ncp[l2]:
                    r2 = d[i0] / an2[l2]
                    dd = 0.0
                    moved = True
                    for j in range(n):
                        de = a[i0, j] - c[l2, j]
                        dd = dd + de * de
                        if dd >= r2:
                            moved = False
                            break
                    if moved:
                        icoun = 0
                        indx = 0
                        itran[l1] = 1
                        itran[l2] = 1
                        ncp[l1] = istep + m
                        ncp[l2] = istep + m
                        al1 = float(nc[l1])
                        alw = al1 - 1.0
                        al2 = float(nc[l2])
                        alt = al2 + 1.0
                        for j in range(n):
                            c[l1, j] = (c[l1, j] * al1 - a[i0, j]) / alw
                            c[l2, j] = (c[l2, j] * al2 + a[i0, j]) / alt
                        nc[l1] -= 1
                        nc[l2] += 1
                        an2[l1] = alw / al1
                        an1[l1] = _BIG
                        if alw > 1.0:
                            an1[l1] = alw / (alw - 1.0)
                        an1[l2] = alt / al2
                        an2[l2] = alt / (alt + 1.0)
                        ic1[i0] = l2
                        ic2[i0] = l1
            if icoun == m:
                return indx, imaxqtr


@njit(cache=True)
def _kmns(a, c, iter_max, imaxqtr):
    """AS 136 KMNS. ``c`` (k x n initial centres) is overwritten with the final centres.

    Returns ``(ic1, nc, wss, iter, ifault)`` with 0-based cluster ids.
    """
    m, n = a.shape
    k = c.shape[0]
    ic1 = np.zeros(m, dtype=np.int64)
    ic2 = np.zeros(m, dtype=np.int64)
    nc = np.zeros(k, dtype=np.int64)
    an1 = np.zeros(k)
    an2 = np.zeros(k)
    ncp = np.zeros(k, dtype=np.int64)
    d = np.zeros(m)
    itran = np.zeros(k, dtype=np.int64)
    live = np.zeros(k, dtype=np.int64)
    wss = np.zeros(k)
    if k <= 1 or k >= m:
        return ic1, nc, wss, iter_max, 3
    dt = np.zeros(2)
    for i in range(m):
        ic1[i] = 0
        ic2[i] = 1
        for il in range(2):
            dt[il] = 0.0
            for j in range(n):
                da = a[i, j] - c[il, j]
                dt[il] = dt[il] + da * da
        if dt[0] > dt[1]:
            ic1[i] = 1
            ic2[i] = 0
            temp = dt[0]
            dt[0] = dt[1]
            dt[1] = temp
        for l in range(2, k):
            db = 0.0
            skip = False
            for j in range(n):
                dc = a[i, j] - c[l, j]
                db = db + dc * dc
                if db >= dt[1]:
                    skip = True
                    break
            if skip:
                continue
            if db >= dt[0]:
                dt[1] = db
                ic2[i] = l
            else:
                dt[1] = dt[0]
                ic2[i] = ic1[i]
                dt[0] = db
                ic1[i] = l
    for l in range(k):
        nc[l] = 0
        for j in range(n):
            c[l, j] = 0.0
    for i in range(m):
        l = ic1[i]
        nc[l] += 1
        for j in range(n):
            c[l, j] = c[l, j] + a[i, j]
    for l in range(k):
        if nc[l] == 0:
            return ic1, nc, wss, iter_max, 1
        aa = float(nc[l])
        for j in range(n):
            c[l, j] = c[l, j] / aa
        an2[l] = aa / (aa + 1.0)
        an1[l] = _BIG
        if aa > 1.0:
            an1[l] = aa / (aa - 1.0)
        itran[l] = 1
        ncp[l] = -1
    indx = 0
    ifault = 2
    ij = iter_max + 1                      # Fortran DO variable after a normal loop exit
    for it in range(1, iter_max + 1):
        indx = _optra(a, c, ic1, ic2, nc, an1, an2, ncp, d, itran, live, indx)
        if indx == m:
            ij = it
            ifault = 0
            break
        indx, imaxqtr = _qtran(a, c, ic1, ic2, nc, an1, an2, ncp, d, itran, indx, imaxqtr)
        if imaxqtr < 0:
            ij = it
            ifault = 4
            break
        if k == 2:
            ij = it
            ifault = 0
            break
        for l in range(k):
            ncp[l] = 0
    for l in range(k):
        wss[l] = 0.0
        for j in range(n):
            c[l, j] = 0.0
    for i in range(m):
        ii = ic1[i]
        for j in range(n):
            c[ii, j] = c[ii, j] + a[i, j]
    for j in range(n):
        for l in range(k):
            c[l, j] = c[l, j] / float(nc[l])
        for i in range(m):
            ii = ic1[i]
            da = a[i, j] - c[ii, j]
            wss[ii] = wss[ii] + da * da
    return ic1, nc, wss, ij, ifault


def _r_sum(values):
    """R ``sum()`` of doubles: sequential long-double accumulation."""
    total = np.longdouble(0.0)
    for v in values:
        total += np.longdouble(v)
    return float(total)


def _unique_rows(x):
    """Row positions of R ``unique(x)`` (first occurrences; ``identical`` with -0 == 0)."""
    seen, keep = set(), []
    for i, row in enumerate(x + 0.0):
        key = row.tobytes()
        if key not in seen:
            seen.add(key)
            keep.append(i)
    return np.asarray(keep, dtype=np.int64)


def r_kmeans(x, k, *, nstart=1, iter_max=10, seed):
    """``set.seed(seed); kmeans(x, centers = k, iter.max, nstart)`` (Hartigan-Wong).

    Returns a dict with ``cluster`` (1-based int64), ``centers`` (k x p),
    ``withinss``, ``tot_withinss``, ``totss``, ``betweenss``, ``size``, ``iter``
    and ``ifault``, as R's ``kmeans`` object.
    """
    x = np.ascontiguousarray(x, dtype=np.float64)
    if x.ndim != 2 or not np.isfinite(x).all():
        raise ValueError('x must be a finite 2-D matrix')
    m = x.shape[0]
    k = int(k)
    nstart = int(nstart)
    iter_max = int(iter_max)
    if k < 2:
        raise ValueError('k must be at least 2 (R switches to MacQueen for k = 1)')
    if iter_max < 1:
        raise ValueError("'iter.max' must be positive")
    if nstart < 1:
        raise ValueError('nstart must be a positive integer')
    unif = _RUnif(seed)
    cn = None
    centers = None
    if nstart == 1:
        if m < k:
            raise ValueError('more cluster centers than data points')
        centers = x[_sample_int(unif, m, k)]
    if nstart >= 2 or len(_unique_rows(centers)) < k:
        cn = x[_unique_rows(x)]
        if cn.shape[0] < k:
            raise ValueError('more cluster centers than distinct data points.')
        centers = cn[_sample_int(unif, cn.shape[0], k)]
    isteps_qtran = int(min(2 ** 31 - 1, 50 * m))

    def do_one(start_centers):
        c = np.array(start_centers, dtype=np.float64, order='C')
        ic1, nc, wss, it, ifault = _kmns(x, c, iter_max, isteps_qtran)
        if ifault == 1:
            raise ValueError('empty cluster: try a better set of initial centers')
        if ifault == 3:
            raise ValueError('number of cluster centres must lie between 1 and nrow(x)')
        if ifault == 2:
            it = max(it, iter_max + 1)
        if ifault == 4:
            warnings.warn(f'Quick-TRANSfer stage steps exceeded maximum (= {isteps_qtran})',
                          UserWarning, skip_file_prefixes=SKIP_PACKAGE_FRAMES)
        if it > iter_max:
            word = 'iteration' if iter_max == 1 else 'iterations'
            warnings.warn(f'did not converge in {iter_max} {word}', UserWarning,
                          skip_file_prefixes=SKIP_PACKAGE_FRAMES)
        return dict(cluster=ic1 + 1, centers=c, withinss=wss, size=nc, iter=int(it),
                    ifault=int(ifault))

    best_fit = do_one(centers)
    best = _r_sum(best_fit['withinss'])
    if nstart >= 2 and cn is not None:
        for _ in range(2, nstart + 1):
            fit = do_one(cn[_sample_int(unif, cn.shape[0], k)])
            z = _r_sum(fit['withinss'])
            if z < best:
                best_fit, best = fit, z
    centred = x - x.mean(axis=0)
    totss = _r_sum((centred * centred).ravel(order='F'))
    best_fit.update(tot_withinss=best, totss=totss, betweenss=totss - best)
    return best_fit
