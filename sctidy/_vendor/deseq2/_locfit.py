"""locfit 1.5-9.12 local regression on the path used by DESeq2 1.54.0 ``localDispersionFit`` (private).

DESeq2 (R/core.R 2214-2223) calls

    fit <- locfit(logDisps ~ logMeans, data = d[disps >= minDisp*10, ], weights = means[disps >= minDisp*10])
    exp(predict(fit, data.frame(logMeans = log(means))))

with every other ``locfit`` argument at its default.  Only that path is ported, as literal translations of
the C code (locfit 1.5-9.12, ``src/``) in the same operation order; no general locfit API.

Defaults reached (R/locfit.r ``locfit`` 1-46, ``locfit.raw`` 48-235, ``rbox`` 499; S_enter.c ``slocfit``
257, ``guessnv`` 535): one predictor (d = 1); ``alpha = c(0.7, 0, 0)`` (nearest-neighbour fraction 0.7, no
fixed bandwidth, no penalty); ``deg = 2`` (``deg0 = deg``); tricube kernel (WTCUB), spherical kernel type
(KSPH); family ``"qgaussian"`` (response not logical: TGAUS + 64), link ``"default"`` -> identity
(family.c ``defaultlink`` 12); ``acri = "none"``; ``scale = FALSE`` -> scale 1 (``set_scales`` does
nothing); ``style = "none"``; no ``xlim``; ``base = 0``, ``cens = 0``; prior weights = ``means``; ``maxit =
20``, ``mk = 100``, ``dc = FALSE``, ``renorm = FALSE``, ``geth = 0``; ``ev = rbox()``: adaptive tree,
``cut = 0.8``, fitting box = data range (startlf.c ``set_flim`` 60).  ``use_robust_scale`` is false for
qgaussian (locfit.c 325), so ``robscale = 1`` and one ``lfiter``.

Ported functions (file:line of the definition):

* fit: ``startlf`` (startlf.c 121: ``calcp`` = 3, ``des_init``, ``set_flim``, ``compparcomp``, ``makecfn``
  -> ``cfn = (0, 1)``, the ``ord`` check, ``hasd = 1``); ``compparcomp`` (pcomp.c 55; ``noparcomp`` 12 is
  false, so the global quadratic at the weighted mean ``xbar`` is fitted with unit kernel weights);
  ``atree_guessnv`` (ev_atree.c 16: 19 vertices at most), ``atree_start`` 126, ``atree_grow`` 83,
  ``atree_split`` 55, ``newsplit``/``findpt`` (ev_main.c 191/178); ``procv``/``procvraw`` (procv.c
  63/16) with ``subparcomp`` (pcomp.c 125); ``locfit`` (locfit.c 332) -> ``nbhd`` (lf_nbhd.c 209: ``nbhd1``
  116 for non-decreasing data, else ``rho`` 14, ``compbandwid`` 94, ``kordstat`` 50; ``weight``/
  ``weightsph``/``W`` in weight.c 92/77/13), ``lfinit`` 277 (``designmatrix``/``fitfun``, lf_fitfun.c
  233/125), ``reginit`` 220 (``famgaus`` LINIT, family.c 90), ``lfiter`` 306 -> ``max_nr`` (m_max.c 171)
  with ``likereg`` 120: the Gaussian identity likelihood returns ``NR_BREAK``, so one Newton step from
  ``(mean, 0, 0)`` is taken, solved by ``jacob_solve``/``jacob_dec`` (m_jacob.c, ``JAC_EIGD``) on the
  Jacobi eigen decomposition ``eig_dec``/``eig_solve``/``e_tol`` (m_eigen.c 28/71/17).
* predict: ``predict.locfit`` 393 -> ``preplot.locfit`` 584 (``where = "vect"``, ``fhat == 0.1278433``
  set to NA, identity ``trans``) -> ``preplot.locfit.raw`` 653 -> ``spreplot``/``recoef``
  (S_enter.c 406/365) -> ``preplot``/``prepvector``/``predptall`` (preplot.c) -> ``dointpoint``
  (ev_interp.c 227) -> ``atree_int`` (ev_atree.c 162) with ``exvval`` 113, ``exvvalpv`` 159,
  ``rectcell_interp`` 64 and ``hermite2`` 14 (cubic Hermite inside the cell, linear in the vertex value and
  derivative outside the data range), plus ``addparcomp`` (pcomp.c 185).

The arithmetic follows the C code (sequential ``innerprod``/``addouter`` sums, ``(c * v1[i]) * v2[j]``,
no fused multiply-adds: the oracle build uses ``-march=nocona``).  The vertex kernels (neighbourhood,
local fit) are built from one source as plain Python or with ``numba.njit`` (:func:`build`); the tree and
the interpolation are plain Python.  R ``error``/``warning`` calls on this path are raised as
:class:`LocfitError`/issued as :class:`UserWarning` with locfit's message.

Not modelled: ``comp_vari``/``ressumm`` (variances, degrees of freedom; they do not change the fitted
values).  In ``spreplot`` the tree descent uses the fitting box only when every vertex bandwidth of a cell
is 0; R takes it from the process-wide static ``lfit`` of the most recent ``locfit`` fit, here it is the
box of the same fit (identical when no other locfit fit runs between DESeq2's fit and prediction).

Licence: locfit is GPL (>= 2), Copyright (c) 1996-2001 Lucent Technologies (Catherine Loader); see
``licenses/locfit/NOTICE.md``.
"""
import math
import warnings

import numpy as np

__all__ = ['LocfitError', 'build', 'locfit_fit', 'locfit_predict', 'local_dispersion_fit']

NOSLN = 0.1278433          # local.h
LF_OK = 0
LF_NOPT = 6
ALPHA = 0.7                # nn(sp)
CUT = 0.8                  # rbox()$cut
MK = 100                   # maxk
STCPAR = 7
STYLE = (1, 0)             # lfd.sty[0] = pmatch("none", ...) = 1; sty[1] keeps lfdata_init's 0 (read by atree_grow)


class LocfitError(RuntimeError):
    """An R ``error()`` raised by locfit on this path."""


def _identity(fn):
    return fn


def build(jit):
    """Return the vertex kernels compiled with ``jit`` (identity or ``numba.njit``)."""

    @jit
    def cdiv(a, b):
        # C double division (a / 0 gives +-inf or nan instead of raising)
        if b == 0.0:
            if a != a or a == 0.0:
                return math.nan
            return math.copysign(math.inf, a) * math.copysign(1.0, b)
        return a / b

    @jit
    def csqrt(a):
        if a < 0.0:
            return math.nan
        return math.sqrt(a)

    @jit
    def tricube(di, h):
        # weightsph (weight.c 77) with hasdi; W(u, WTCUB) (weight.c 13)
        if h == 0:
            return 1.0 if di == 0.0 else 0.0
        u = math.fabs(di / h)
        if u > 1:
            return 0.0
        u = 1 - u * u * u
        return u * u * u

    @jit
    def kordstat(x, k, n, ind):
        # lf_nbhd.c 50
        if k < 1:
            return 0.0
        i0 = 0
        i1 = n - 1
        while True:
            piv = x[ind[(i0 + i1) // 2]]
            l = i0
            r = i1
            while l <= r:
                while (l <= i1) and (x[ind[l]] <= piv):
                    l += 1
                while (r >= i0) and (x[ind[r]] > piv):
                    r -= 1
                if l <= r:
                    t = ind[l]
                    ind[l] = ind[r]
                    ind[r] = t
            if r < k - 1:
                i0 = l
            else:
                i = i0
                while i <= r:
                    if x[ind[i]] == piv:
                        t = ind[i]
                        ind[i] = ind[r]
                        ind[r] = t
                        r -= 1
                    else:
                        i += 1
                if r < k - 1:
                    return piv
                i1 = r

    @jit
    def nbhd(xd, n, ordered, x, k, ind, w, di):
        # nbhd (lf_nbhd.c 209) for nn = k >= 0, fixh = 0, sca = 1; fills ind[:m], w[:m]; returns (m, h)
        sc = 1.0
        m = 0
        if (k <= n) and ordered:
            # nbhd1 (lf_nbhd.c 116)
            if x <= xd[0]:
                z = 0
            elif x >= xd[n - 1]:
                z = n - 1
            else:
                l = 0
                r = n - 1
                while r - l > 1:
                    z = (r + l) // 2
                    if xd[z] > x:
                        r = z
                    else:
                        l = z
                if (x - xd[l]) > (xd[r] - x):
                    z = r
                else:
                    z = l
            if k > 0:
                l = z
                r = z
                if l == 0:
                    r = k - 1
                if r == n - 1:
                    l = n - k
                while r - l < k - 1:
                    if (x - xd[l - 1]) < (xd[r + 1] - x):
                        l -= 1
                    else:
                        r += 1
                    if l == 0:
                        r = k - 1
                    if r == n - 1:
                        l = n - k
                h = x - xd[l]
                if h < xd[r] - x:
                    h = xd[r] - x
            else:
                h = 0.0
            h /= sc
            if h < 0.0:
                h = 0.0
            if xd[z] > x:
                z -= 1
            i = z
            while i >= 0:
                di[i] = (x - xd[i]) / sc
                w[m] = tricube(di[i], h)
                if w[m] > 0:
                    ind[m] = i
                    m += 1
                else:
                    i = 0
                i -= 1
            i = z + 1
            while i < n:
                di[i] = (xd[i] - x) / sc
                w[m] = tricube(di[i], h)
                if w[m] > 0:
                    ind[m] = i
                    m += 1
                else:
                    i = n
                i += 1
            return m, h
        for i in range(n):
            di[i] = math.fabs((xd[i] - x) / sc)           # rho, d = 1
            ind[i] = i
        # compbandwid (lf_nbhd.c 94), fixh = 0
        if k == 0:
            nnh = 0.0
        elif k < n:
            nnh = kordstat(di, k, n, ind)
        else:
            nnh = 0.0
            for i in range(n):
                nnh = nnh if nnh > di[i] else di[i]
            nnh = nnh * math.exp(math.log(1.0 * k / n) / 1)
        h = 0.0 if 0.0 > nnh else nnh
        for i in range(n):
            w[m] = tricube(di[i], h)
            if w[m] > 0:
                ind[m] = i
                m += 1
        return m, h

    @jit
    def local_fit(xd, y, pw, ind, w, m, xev, cf):
        # locfit (locfit.c 332) with the neighbourhood in ind[:m], w[:m]: lfinit (designmatrix, reginit),
        # lfiter -> max_nr with likereg (Gaussian identity: one Newton step).  cf (des->cf) is updated in
        # place and left unchanged when reginit returns LF_NOPT.
        X = np.empty((m, 3))
        for i in range(m):
            dx = xd[ind[i]] - xev                         # fitfun, nd = 0
            X[i, 0] = 1.0
            X[i, 1] = 1.0 * dx / 1
            X[i, 2] = X[i, 1] * dx / 2
        s0 = 0.0
        s1 = 0.0
        sb = 0.0
        for i in range(m):
            ii = ind[i]
            s1 += w[i] * (pw[ii] * y[ii])                 # famgaus LINIT: res[ZDLL] = w * y
            s0 += w[i] * pw[ii]
            sb += w[i] * pw[ii] * 0.0                     # base = 0
        if s0 == 0:
            return LF_NOPT
        cf[0] = (s1 - sb) / s0
        cf[1] = 0.0
        cf[2] = 0.0
        # likereg at the initial coefficients
        Z = np.zeros(9)
        f1 = np.zeros(3)
        lk = 0.0
        for i in range(m):
            ii = ind[i]
            th = 0.0 + (((0.0 + cf[0] * X[i, 0]) + cf[1] * X[i, 1]) + cf[2] * X[i, 2])
            wt = pw[ii]
            zz = y[ii] - th
            zlik = -wt * zz * zz / 2
            zdll = wt * zz
            zddll = wt
            ww = w[i]
            lk += ww * zlik
            for j in range(3):
                f1[j] += X[i, j] * ww * zdll
            c = ww * zddll
            for a in range(3):
                for b in range(3):
                    Z[a * 3 + b] += c * X[i, a] * X[i, b]
        # jacob_solve -> jacob_dec(JAC_EIGD) (m_jacob.c)
        dg = np.empty(3)
        for i in range(3):
            dg[i] = 0.0 if Z[i * 4] <= 0 else 1 / math.sqrt(Z[i * 4])
        for i in range(3):
            for j in range(3):
                Z[i * 3 + j] *= dg[i] * dg[j]
        # eig_dec (m_eigen.c 28)
        P = np.zeros(9)
        for i in range(3):
            P[i * 4] = 1.0
        for it in range(20):
            ms = 0
            for i in range(3):
                for j in range(i + 1, 3):
                    if Z[i * 3 + j] * Z[i * 3 + j] > 1.0e-15 * math.fabs(Z[i * 3 + i] * Z[j * 3 + j]):
                        c = (Z[j * 3 + j] - Z[i * 3 + i]) / 2
                        s = -Z[i * 3 + j]
                        r = math.sqrt(c * c + s * s)
                        c = cdiv(c, r)
                        s = csqrt((1 - c) / 2) * (2 * (1 if s > 0 else 0) - 1)
                        c = csqrt((1 + c) / 2)
                        for k in range(3):
                            u = Z[i * 3 + k]
                            v = Z[j * 3 + k]
                            Z[i * 3 + k] = u * c + v * s
                            Z[j * 3 + k] = v * c - u * s
                        for k in range(3):
                            u = Z[k * 3 + i]
                            v = Z[k * 3 + j]
                            Z[k * 3 + i] = u * c + v * s
                            Z[k * 3 + j] = v * c - u * s
                        Z[i * 3 + j] = 0.0
                        Z[j * 3 + i] = 0.0
                        for k in range(3):
                            u = P[k * 3 + i]
                            v = P[k * 3 + j]
                            P[k * 3 + i] = u * c + v * s
                            P[k * 3 + j] = v * c - u * s
                        ms = 1
            if ms == 0:
                break
        # jacob_solve JAC_EIGD: v *= dg; eig_solve (m_eigen.c 71); v *= dg
        for i in range(3):
            f1[i] *= dg[i]
        mx = Z[0]                                         # e_tol (m_eigen.c 17)
        for i in range(1, 3):
            if Z[i * 4] > mx:
                mx = Z[i * 4]
        tol = 1.0e-8 * mx
        rank = 0
        wk = np.zeros(3)
        for i in range(3):
            wk[i] = 0.0
            for j in range(3):
                wk[i] += P[j * 3 + i] * f1[j]
        for i in range(3):
            if Z[i * 4] > tol:
                wk[i] = cdiv(wk[i], Z[i * 4])
                rank += 1
        for i in range(3):
            f1[i] = 0.0
            for j in range(3):
                f1[i] += P[i * 3 + j] * wk[j]
        for i in range(3):
            f1[i] *= dg[i]
        if rank == 0:
            f1[0] = cdiv(-lk, f1[0])
        for j in range(3):
            cf[j] = cf[j] + 1.0 * f1[j]
        return LF_OK                                      # the second likereg returns NR_BREAK

    return {'locfit_nbhd': nbhd, 'locfit_local_fit': local_fit}


_PY_KERNELS = None


def _python_kernels():
    global _PY_KERNELS
    if _PY_KERNELS is None:
        _PY_KERNELS = build(_identity)
    return _PY_KERNELS


def _div(a, b):
    if b == 0.0:
        if a != a or a == 0.0:
            return math.nan
        return math.copysign(math.inf, a) * math.copysign(1.0, b)
    return a / b


def _innerprod3(c, f0, f1, f2):
    s = 0.0
    s += c[0] * f0
    s += c[1] * f1
    s += c[2] * f2
    return s


def _guessnv():
    # atree_guessnv (ev_atree.c 16), d = 1, alp = 0.7, cut = 0.8, mk = 100: 19 vertices
    vc = 2
    a0 = 1 if ALPHA > 1 else 1 / ALPHA
    cu = 1.0
    cu *= 1.0 if 1.0 < CUT else CUT
    nvm = int((5 * a0 / cu + 1) * vc)
    ifl = MK / 100.0
    return int(ifl * nvm)


def locfit_fit(x, y, w, K=None):
    """``locfit(y ~ x, weights = w)`` with the defaults listed in the module docstring.

    Returns a dict of plain lists/floats: the tree vertices ``xev`` with the fitted value ``coef`` and
    derivative ``deriv`` (parametric component removed, as stored by locfit), bandwidth ``h``,
    ``pseudo_vertex`` flag (locfit ``s``) and parents ``lo``/``hi``; the parametric component
    (``xbar``, ``parametric_coef``) and the fitting ``box``.
    """
    K = K if K is not None and 'locfit_nbhd' in K else _python_kernels()
    x = np.ascontiguousarray(x, dtype=float)
    y = np.ascontiguousarray(y, dtype=float)
    w = np.ascontiguousarray(w, dtype=float)
    n = x.shape[0]
    if n < 1:
        raise LocfitError('fewer than one row in the data')
    ind = np.zeros(n, dtype=np.int64)
    wt = np.zeros(n)
    di = np.zeros(n)
    cf = np.zeros(3)
    # compparcomp (pcomp.c 55)
    xbar = 0.0
    sw = 0.0
    for i in range(n):
        v = float(w[i])
        sw += v
        xbar += float(x[i]) * v
        ind[i] = i
        wt[i] = 1.0
    xbar = _div(xbar, sw)
    if K['locfit_local_fit'](x, y, w, ind, wt, n, xbar, cf) == LF_NOPT:
        raise LocfitError('compparcomp: no points in dataset?')
    pc = (float(cf[0]), float(cf[1]), float(cf[2]))
    # set_flim (startlf.c 60)
    mx = mn = float(x[0])
    for j in range(1, n):
        v = float(x[j])
        mx = mx if mx > v else v
        mn = mn if mn < v else v
    fl = (mn, mx)
    i = 1
    while i < n and x[i] >= x[i - 1]:
        i += 1
    ordered = i == n
    k = int(n * ALPHA + 1e-12)
    nvm = _guessnv()
    xev, c0, c1, hh, ss, lo, hi = [], [], [], [], [], [], []

    def procv(v):
        # procv -> procvraw (procv.c 63/16); subparcomp (pcomp.c 125)
        m, h = K['locfit_nbhd'](x, n, ordered, xev[v], k, ind, wt, di)
        st = K['locfit_local_fit'](x, y, w, ind, wt, m, xev[v], cf)
        hh[v] = float(h)
        a = float(cf[0])
        b = float(cf[1])
        dx = xev[v] - xbar
        a -= _innerprod3(pc, 1.0, 1.0 * dx / 1, (1.0 * dx / 1) * dx / 2)
        b -= _innerprod3(pc, 0.0, 1.0, 1.0 * dx / (2 - 1))
        c0[v] = a
        c1[v] = b
        if st == LF_NOPT:
            warnings.warn('procv: no points with non-zero weight', UserWarning, stacklevel=4)

    def add_vertex(pt):
        xev.append(pt)
        c0.append(0.0)
        c1.append(0.0)
        hh.append(0.0)
        ss.append(0)
        lo.append(0)
        hi.append(0)

    def findpt(i0, i1):
        if i0 > i1:
            i0, i1 = i1, i0
        for t in range(i1 + 1, len(xev)):
            if lo[t] == i0 and hi[t] == i1:
                return t
        return -1

    def split(ce0, ce1, ll, ur):
        # atree_split (ev_atree.c 55); returns (split?, le)
        hmin = 0.0
        for v in (ce0, ce1):
            h = hh[v]
            if (h > 0) and ((hmin == 0) | (h < hmin)):
                hmin = h
        le = (ur - ll) / 1.0
        if STYLE[0] == STCPAR or hmin == 0:
            score = _div(2 * (ur - ll), fl[1] - fl[0])
        else:
            score = le / hmin
        return CUT < score, le

    def newsplit(i0, i1, pv):
        # newsplit (ev_main.c 191)
        t = findpt(i0, i1)
        if t >= 0:
            return t
        if i0 > i1:
            i0, i1 = i1, i0
        nv = len(xev)
        if nv == nvm:
            raise LocfitError('newsplit: out of vertex space')
        add_vertex((xev[i0] + xev[i1]) / 2)
        lo[nv] = i0
        hi[nv] = i1
        if pv:
            hh[nv] = (hh[i0] + hh[i1]) / 2
            ss[nv] = 1
        else:
            procv(nv)
            ss[nv] = 0
        return nv

    def grow(ce0, ce1, ll, ur):
        # atree_grow (ev_atree.c 83), d = 1
        do, le = split(ce0, ce1, ll, ur)
        if not do:
            return
        i0, i1 = ce1, ce0
        hm = hh[i0] if hh[i0] < hh[i1] else hh[i1]
        pv = (STYLE[1] != STCPAR) and (le < (CUT * hm))
        nv = newsplit(i0, i1, pv)
        z = ur
        grow(ce0, nv, ll, (z + ll) / 2)
        z = ll
        grow(nv, ce1, (z + ur) / 2, ur)

    # atree_start (ev_atree.c 126)
    add_vertex(fl[0])
    add_vertex(fl[1])
    for v in (0, 1):
        procv(v)
        ss[v] = 0
    grow(0, 1, fl[0], fl[1])
    return {'n': n, 'xev': xev, 'coef': c0, 'deriv': c1, 'h': hh, 'pseudo_vertex': ss, 'lo': lo, 'hi': hi,
            'xbar': xbar, 'parametric_coef': list(pc), 'box': list(fl)}


def _predict1(fit, x):
    """``dointpoint(ETREE, PCOEF)`` (ev_interp.c 227) at one point."""
    xev, c0, c1, hh, ss, lo, hi = (fit[key] for key in ('xev', 'coef', 'deriv', 'h', 'pseudo_vertex', 'lo', 'hi'))
    fl = fit['box']
    nv_total = len(xev)

    def findpt(i0, i1):
        if i0 > i1:
            i0, i1 = i1, i0
        for t in range(i1 + 1, nv_total):
            if lo[t] == i0 and hi[t] == i1:
                return t
        return -1

    # atree_int (ev_atree.c 162)
    vv0 = [c0[0], c1[0]]
    vv1 = [c0[1], c1[1]]
    ce0, ce1 = 0, 1
    while True:
        ll = xev[ce0]
        ur = xev[ce1]
        hmin = 0.0
        for v in (ce0, ce1):
            h = hh[v]
            if (h > 0) and ((hmin == 0) | (h < hmin)):
                hmin = h
        if STYLE[0] == STCPAR or hmin == 0:
            score = _div(2 * (ur - ll), fl[1] - fl[0])
        else:
            score = ((ur - ll) / 1.0) / hmin
        if not (CUT < score):
            break
        h = ur - ll
        low = (2 * (x - ll)) < h
        nv = findpt(ce0, ce1)
        if nv == -1:
            raise LocfitError('Descend tree problem')
        if ss[nv]:
            # exvvalpv (ev_interp.c 159), nc = 2
            f0 = (vv0[0] + vv1[0]) / 2 + h * (vv0[1] - vv1[1]) / 8
            f1 = _div(1.5 * (vv1[0] - vv0[0]), h) - (vv0[1] + vv1[1]) / 4
            new = [f0, f1]
        else:
            new = [c0[nv], c1[nv]]
        if low:
            ce1 = nv
            vv1 = new
        else:
            ce0 = nv
            vv0 = new
    ll = xev[ce0]
    ur = xev[ce1]
    # rectcell_interp (ev_interp.c 64), nc = d + 1 = 2, with hermite2 (ev_interp.c 14)
    if vv0[0] == NOSLN or vv1[0] == NOSLN:
        f = NOSLN
    else:
        xx = x - ll
        zz = ur - ll
        if zz == 0:
            p0, p1, p2, p3 = 1.0, 0.0, 0.0, 0.0
        else:
            t = xx / zz
            if t < 0:
                p0, p1, p2, p3 = 1.0, 0.0, t, 0.0
            elif t > 1:
                p0, p1, p2, p3 = 0.0, 1.0, 0.0, t - 1
            else:
                p1 = t * t * (3 - 2 * t)
                p0 = 1 - p1
                p2 = t * (1 - t) * (1 - t)
                p3 = t * t * (t - 1)
        p2 *= ur - ll
        p3 *= ur - ll
        f = p0 * vv0[0] + p1 * vv1[0] + p2 * vv0[1] + p3 * vv1[1]
    # addparcomp (pcomp.c 185)
    dx = x - fit['xbar']
    f += _innerprod3(fit['parametric_coef'], 1.0, 1.0 * dx / 1, (1.0 * dx / 1) * dx / 2)
    return f


def locfit_predict(fit, x):
    """``predict(fit, newdata)`` (``predict.locfit``, identity ``trans``); ``NA`` (from ``fhat ==
    0.1278433``) is returned as ``nan``."""
    x = np.asarray(x, dtype=float)
    out = np.array([_predict1(fit, float(t)) for t in x.ravel()]).reshape(x.shape)
    out[out == NOSLN] = np.nan
    return out


def local_dispersion_fit(means, disps, min_disp, K=None, log=None):
    """DESeq2 1.54.0 ``localDispersionFit`` (R/core.R 2214): returns the locfit fit, or ``None`` when all
    ``disps < minDisp * 10`` (DESeq2 then returns ``rep(minDisp, length(disps))``)."""
    log = log or (lambda v: np.array([math.log(t) for t in np.asarray(v, dtype=float).ravel()]))
    means = np.asarray(means, dtype=float)
    disps = np.asarray(disps, dtype=float)
    if np.all(disps < min_disp * 10):
        return None
    keep = disps >= min_disp * 10
    return locfit_fit(log(means)[keep], log(disps)[keep], means[keep], K)
