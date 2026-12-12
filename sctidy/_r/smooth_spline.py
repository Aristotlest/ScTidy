"""R ``stats::smooth.spline(x, y, df = )`` port (private).

Bit-level port of the code path that ``qvalue::pi0est(pi0.method =
"smoother")`` reaches in R 4.6.2: the R layer of ``smooth.spline`` (unweighted,
unique sorted ``x``, ``df`` given, no CV), ``rbart``/``sbart`` (Brent /
golden-section search over ``spar`` with criterion ``3 + (df - dofoff)^2``),
``sgram``, ``stxwx``, ``sslvrg``, ``sinerp``, ``bsplvd``/``bsplvb``,
``bvalue``, ``interv`` and LINPACK ``dpbfa``/``dpbsl``, plus
``predict.smooth.spline`` at the fitted ``x``.

Sources: R 4.6.2 ``src/library/stats/src/{sbart.c,sslvrg.f,sgram.f,stxwx.f,
sinerp.f,bsplvd.f,bvalue.f,bvalus.f,qsbart.f}``, ``src/appl/{dpbfa.f,dpbsl.f,
interv.c}`` and ``stats::smooth.spline`` / ``predict.smooth.spline.fit``.

All arithmetic is scalar IEEE double in the same evaluation order as the
compiled R code (gfortran/gcc ``-O2 -march=nocona``: no FMA, no
reassociation), so the Brent path and every intermediate match R. The only
external kernels are the BLAS ``ddot``/``daxpy`` calls inside ``dpbfa`` /
``dpbsl``; see ``_BLAS_FMA``.

Fortran arrays are kept 1-based (index 0 unused) to keep the translation
line-by-line checkable against the sources.

Other ``smooth.spline`` inputs (weights, duplicated or unsorted ``x``,
``nx >= 50`` knot subsampling, ``spar``/``lambda`` given, CV/GCV, invalid
``df``) raise :class:`SmoothSplineUnsupported` instead of being half-supported.
"""
from __future__ import annotations

import math
from bisect import bisect_right
from fractions import Fraction

import numpy as np

from sctidy._r.stats import r_quantile7, r_sum

__all__ = ['SmoothSplineError', 'SmoothSplineUnsupported', 'smooth_spline_df', 'predict_fitted']

# The oracle R (conda-forge R 4.6.2 + OpenBLAS 0.3.34 DYNAMIC_ARCH on an
# AVX-512/FMA CPU) evaluates the short ddot/daxpy loops of dpbfa/dpbsl with
# fused multiply-add; with this emulated, every fixture value is bit-identical.
# An R linked to reference BLAS (no FMA) differs from it by up to ~2.5e-15
# (pi0, q) and up to ~1e-9 on some smooth.spline fits (Brent path).
_BLAS_FMA = True

_BIG_F = 1e100
# squared inverse of the golden ratio, (3 - sqrt(5)) / 2, as in sbart.c
_C_GOLD = 0.381966011250105151795413165634


class SmoothSplineError(ValueError):
    """An R ``stop()`` raised inside ``smooth.spline`` on the supported path."""


class SmoothSplineUnsupported(NotImplementedError):
    """Input outside the ported ``smooth.spline`` code path."""


# --------------------------------------------------------------------------
# small numeric kernels

def _fma(a, b, c):
    """Correctly rounded a*b + c (exact rational arithmetic)."""
    return float(Fraction(a) * Fraction(b) + Fraction(c))


def _ddot(n, x, ix, y, iy):
    """BLAS ddot(n, x(ix), 1, y(iy), 1) on 1-based lists (sequential tail loop)."""
    dot = 0.0
    if _BLAS_FMA:
        for r in range(n):
            dot = _fma(y[iy + r], x[ix + r], dot)
    else:
        for r in range(n):
            dot = dot + x[ix + r] * y[iy + r]
    return dot


def _daxpy(n, a, x, ix, y, iy):
    """BLAS daxpy(n, a, x(ix), 1, y(iy), 1) on 1-based lists."""
    if n <= 0 or a == 0.0:
        return
    if _BLAS_FMA:
        for r in range(n):
            y[iy + r] = _fma(a, x[ix + r], y[iy + r])
    else:
        for r in range(n):
            y[iy + r] = y[iy + r] + a * x[ix + r]


def _r_pow(x, y):
    """R ``R_pow`` (arithmetic.c, non-Windows build: libm ``pow``)."""
    if y == 2.0:
        return x * x
    if x == 1.0 or y == 0.0:
        return 1.0
    if x == 0.0:
        return 0.0 if y > 0.0 else (math.inf if y < 0 else y)
    if -11.0 <= x <= 11.0:
        if y == 4.0:
            return x * x * x * x
        if y == 3.0:
            return x * x * x
    if math.isfinite(x) and math.isfinite(y):
        return math.pow(x, y)
    raise SmoothSplineUnsupported('R_pow with non-finite arguments')


def _fsign(x, y):
    return abs(x) if y >= 0 else -abs(x)


def _interv(xt, n, x):
    """appl/interv.c findInterval(xt[1..n], x, rightmost_closed=0, all_inside=0).

    Returns (left, mflag): left = max{i : xt[i] <= x}.
    """
    left = bisect_right(xt, x, 1, n + 1) - 1
    if left == 0:
        return 0, -1
    if left == n:
        return n, 1
    return left, 0


# --------------------------------------------------------------------------
# B-splines (bsplvd.f, bvalue.f)

class _BsplvbState:
    __slots__ = ('j', 'deltal', 'deltar')

    def __init__(self):
        self.j = 1
        self.deltal = [0.0] * 21
        self.deltar = [0.0] * 21


def _bsplvb(t, jhigh, index, x, left, biatx, st):
    if index != 2:
        st.j = 1
        biatx[1] = 1.0
        if st.j >= jhigh:
            return
    deltal = st.deltal
    deltar = st.deltar
    while True:
        j = st.j
        jp1 = j + 1
        deltar[j] = t[left + j] - x
        deltal[j] = x - t[left + 1 - j]
        saved = 0.0
        for i in range(1, j + 1):
            term = biatx[i] / (deltar[i] + deltal[jp1 - i])
            biatx[i] = saved + deltar[i] * term
            saved = deltal[jp1 - i] * term
        biatx[jp1] = saved
        st.j = jp1
        if st.j >= jhigh:
            return


def _bsplvd(t, k, x, left, nderiv):
    """Returns columns D[1..mhigh], each a 1-based list of length k."""
    mhigh = max(min(nderiv, k), 1)
    kp1 = k + 1
    st = _BsplvbState()
    D = [None] + [[0.0] * (k + 1) for _ in range(mhigh)]
    _bsplvb(t, kp1 - mhigh, 1, x, left, D[1], st)
    if mhigh == 1:
        return D
    ideriv = mhigh
    for m in range(2, mhigh + 1):
        jp1mid = 1
        for j in range(ideriv, k + 1):
            D[ideriv][j] = D[1][jp1mid]
            jp1mid += 1
        ideriv -= 1
        _bsplvb(t, kp1 - ideriv, 2, x, left, D[1], st)
    a = [[0.0] * (k + 1) for _ in range(k + 1)]  # a[row][col]
    jlow = 1
    for i in range(1, k + 1):
        for j in range(jlow, k + 1):
            a[j][i] = 0.0
        jlow = i
        a[i][i] = 1.0
    for m in range(2, mhigh + 1):
        kp1mm = kp1 - m
        fkp1mm = float(kp1mm)
        il = left
        i = k
        for _ in range(kp1mm):
            factor = fkp1mm / (t[il + kp1mm] - t[il])
            for j in range(1, i + 1):
                a[i][j] = (a[i][j] - a[i - 1][j]) * factor
            il -= 1
            i -= 1
        Dm = D[m]
        for i in range(1, k + 1):
            s = 0.0
            jlow = max(i, m)
            for j in range(jlow, k + 1):
                s = a[j][i] * Dm[j] + s
            Dm[i] = s
    return D


def _bvalue(t, bcoef, n, k, x):
    """bvalue.f with jderiv = 0 (bcoef 1-based)."""
    if x != t[n + 1] or t[n + 1] != t[n + k]:
        i, mflag = _interv(t, n + k, x)
        if mflag != 0:
            raise SmoothSplineUnsupported('bvalue() mflag != 0')
    else:
        i = n
    km1 = k - 1
    aj = [0.0] * (k + 1)
    dm = [0.0] * (k + 1)
    dp = [0.0] * (k + 1)
    jcmin = 1
    imk = i - k
    if imk >= 0:
        for j in range(1, km1 + 1):
            dm[j] = x - t[i + 1 - j]
    else:
        jcmin = 1 - imk
        for j in range(1, i + 1):
            dm[j] = x - t[i + 1 - j]
        for j in range(i, km1 + 1):
            aj[k - j] = 0.0
            dm[j] = dm[i]
    jcmax = k
    nmi = n - i
    if nmi >= 0:
        for j in range(1, km1 + 1):
            dp[j] = t[i + j] - x
    else:
        jcmax = k + nmi
        for j in range(1, jcmax + 1):
            dp[j] = t[i + j] - x
        for j in range(jcmax, km1 + 1):
            aj[j + 1] = 0.0
            dp[j] = dp[jcmax]
    for jc in range(jcmin, jcmax + 1):
        aj[jc] = bcoef[imk + jc]
    for j in range(1, km1 + 1):
        kmj = k - j
        ilo = kmj
        for jj in range(1, kmj + 1):
            aj[jj] = (aj[jj + 1] * dm[ilo] + aj[jj] * dp[jj]) / (dm[ilo] + dp[jj])
            ilo -= 1
    return aj[1]


# --------------------------------------------------------------------------
# sgram.f, stxwx.f

def _sgram(tb, nb):
    sg0 = [0.0] * (nb + 1)
    sg1 = [0.0] * (nb + 1)
    sg2 = [0.0] * (nb + 1)
    sg3 = [0.0] * (nb + 1)
    sgs = (sg0, sg1, sg2, sg3)
    yw1 = [0.0] * 5
    yw2 = [0.0] * 5
    for i in range(1, nb + 1):
        ileft, _ = _interv(tb, nb + 1, tb[i])
        D = _bsplvd(tb, 4, tb[i], ileft, 3)
        for ii in range(1, 5):
            yw1[ii] = D[3][ii]
        D = _bsplvd(tb, 4, tb[i + 1], ileft, 3)
        for ii in range(1, 5):
            yw2[ii] = D[3][ii] - yw1[ii]
        wpt = tb[i + 1] - tb[i]
        if ileft >= 4:
            nterm, off = 4, ileft - 4
        elif ileft == 3:
            nterm, off = 3, 0
        elif ileft == 2:
            nterm, off = 2, 0
        elif ileft == 1:
            nterm, off = 1, 0
        else:
            continue
        for ii in range(1, nterm + 1):
            for d in range(4):
                jj = ii + d
                if jj > nterm:
                    break
                sg = sgs[d]
                sg[off + ii] = sg[off + ii] + wpt * (
                    yw1[ii] * yw1[jj]
                    + (yw2[ii] * yw1[jj] + yw2[jj] * yw1[ii]) * 0.5
                    + yw2[ii] * yw2[jj] * 0.3330)
    return sg0, sg1, sg2, sg3


def _stxwx(x, z, w, k, xknot, n):
    y = [0.0] * (n + 1)
    hs0 = [0.0] * (n + 1)
    hs1 = [0.0] * (n + 1)
    hs2 = [0.0] * (n + 1)
    hs3 = [0.0] * (n + 1)
    eps = 0.1e-9
    for i in range(1, k + 1):
        ileft, mflag = _interv(xknot, n + 1, x[i])
        if mflag == 1:
            if x[i] <= xknot[ileft] + eps:
                ileft -= 1
            else:
                return y, hs0, hs1, hs2, hs3
        v = _bsplvd(xknot, 4, x[i], ileft, 1)[1]
        w2 = w[i] * w[i]
        j = ileft - 4 + 1
        y[j] = y[j] + w2 * z[i] * v[1]
        hs0[j] = hs0[j] + w2 * (v[1] * v[1])
        hs1[j] = hs1[j] + w2 * v[1] * v[2]
        hs2[j] = hs2[j] + w2 * v[1] * v[3]
        hs3[j] = hs3[j] + w2 * v[1] * v[4]
        j = ileft - 4 + 2
        y[j] = y[j] + w2 * z[i] * v[2]
        hs0[j] = hs0[j] + w2 * (v[2] * v[2])
        hs1[j] = hs1[j] + w2 * v[2] * v[3]
        hs2[j] = hs2[j] + w2 * v[2] * v[4]
        j = ileft - 4 + 3
        y[j] = y[j] + w2 * z[i] * v[3]
        hs0[j] = hs0[j] + w2 * (v[3] * v[3])
        hs1[j] = hs1[j] + w2 * v[3] * v[4]
        j = ileft - 4 + 4
        y[j] = y[j] + w2 * z[i] * v[4]
        hs0[j] = hs0[j] + w2 * (v[4] * v[4])
    return y, hs0, hs1, hs2, hs3


# --------------------------------------------------------------------------
# LINPACK dpbfa / dpbsl (m = 3, lda = 4); abd[row][col], both 1-based

def _dpbfa(abd, n, m):
    for j in range(1, n + 1):
        s = 0.0
        ik = m + 1
        jk = max(j - m, 1)
        mu = max(m + 2 - j, 1)
        if m >= mu:
            for k in range(mu, m + 1):
                # column vectors abd(ik.., jk) and abd(mu.., j)
                col_jk = [abd[r][jk] for r in range(m + 2)]
                col_j = [abd[r][j] for r in range(m + 2)]
                t = abd[k][j] - _ddot(k - mu, col_jk, ik, col_j, mu)
                t = t / abd[m + 1][jk]
                abd[k][j] = t
                s = s + t * t
                ik -= 1
                jk += 1
        s = abd[m + 1][j] - s
        if s <= 0.0:
            return j
        abd[m + 1][j] = math.sqrt(s)
    return 0


def _dpbsl(abd, n, m, b):
    for k in range(1, n + 1):
        lm = min(k - 1, m)
        la = m + 1 - lm
        lb = k - lm
        colk = [abd[r][k] for r in range(m + 2)]
        t = _ddot(lm, colk, la, b, lb)
        b[k] = (b[k] - t) / abd[m + 1][k]
    for kb in range(1, n + 1):
        k = n + 1 - kb
        lm = min(k - 1, m)
        la = m + 1 - lm
        lb = k - lm
        b[k] = b[k] / abd[m + 1][k]
        t = -b[k]
        colk = [abd[r][k] for r in range(m + 2)]
        _daxpy(lm, t, colk, la, b, lb)


# --------------------------------------------------------------------------
# sinerp.f (flag = 0), sslvrg.f

def _sinerp(abd, nk):
    p1ip = [[0.0] * (nk + 1) for _ in range(5)]
    wjm3 = [0.0, 0.0, 0.0, 0.0]
    wjm2 = [0.0, 0.0, 0.0]
    wjm1 = [0.0, 0.0]
    c1 = c2 = c3 = 0.0
    for i in range(1, nk + 1):
        j = nk - i + 1
        c0 = 1.0 / abd[4][j]
        if j <= nk - 3:
            c1 = abd[1][j + 3] * c0
            c2 = abd[2][j + 2] * c0
            c3 = abd[3][j + 1] * c0
        elif j == nk - 2:
            c1 = 0.0
            c2 = abd[2][j + 2] * c0
            c3 = abd[3][j + 1] * c0
        elif j == nk - 1:
            c1 = 0.0
            c2 = 0.0
            c3 = abd[3][j + 1] * c0
        elif j == nk:
            c1 = 0.0
            c2 = 0.0
            c3 = 0.0
        p1ip[1][j] = 0.0 - (c1 * wjm3[1] + c2 * wjm3[2] + c3 * wjm3[3])
        p1ip[2][j] = 0.0 - (c1 * wjm3[2] + c2 * wjm2[1] + c3 * wjm2[2])
        p1ip[3][j] = 0.0 - (c1 * wjm3[3] + c2 * wjm2[2] + c3 * wjm1[1])
        p1ip[4][j] = (c0 * c0 + (c1 * c1) * wjm3[1] + 2.0 * c1 * c2 * wjm3[2]
                      + 2.0 * c1 * c3 * wjm3[3] + (c2 * c2) * wjm2[1]
                      + 2.0 * c2 * c3 * wjm2[2] + (c3 * c3) * wjm1[1])
        wjm3[1] = wjm2[1]
        wjm3[2] = wjm2[2]
        wjm3[3] = p1ip[2][j]
        wjm2[1] = wjm1[1]
        wjm2[2] = p1ip[3][j]
        wjm1[1] = p1ip[4][j]
    return p1ip


def _sslvrg(dofoff, x, w, n, knot, nk, lam, xwy, hs, sg):
    """icrit = 3 path. Returns (coef, sz, lev, crit, info)."""
    hs0, hs1, hs2, hs3 = hs
    sg0, sg1, sg2, sg3 = sg
    eps = 1e-11
    coef = [0.0] * (nk + 1)
    abd = [[0.0] * (nk + 1) for _ in range(5)]
    for i in range(1, nk + 1):
        coef[i] = xwy[i]
        abd[4][i] = hs0[i] + lam * sg0[i]
    for i in range(1, nk):
        abd[3][i + 1] = hs1[i] + lam * sg1[i]
    for i in range(1, nk - 1):
        abd[2][i + 2] = hs2[i] + lam * sg2[i]
    for i in range(1, nk - 2):
        abd[1][i + 3] = hs3[i] + lam * sg3[i]
    info = _dpbfa(abd, nk, 3)
    sz = [0.0] * (n + 1)
    lev = [0.0] * (n + 1)
    if info != 0:
        return coef, sz, lev, None, info
    _dpbsl(abd, nk, 3, coef)
    for i in range(1, n + 1):
        sz[i] = _bvalue(knot, coef, nk, 4, x[i])
    p1ip = _sinerp(abd, nk)
    for i in range(1, n + 1):
        xv = x[i]
        ileft, mflag = _interv(knot, nk + 1, xv)
        if mflag == -1:
            ileft = 4
            xv = knot[4] + eps
        elif mflag == 1:
            ileft = nk
            xv = knot[nk + 1] - eps
        j = ileft - 3
        v = _bsplvd(knot, 4, xv, ileft, 1)[1]
        b0, b1, b2, b3 = v[1], v[2], v[3], v[4]
        lev[i] = (p1ip[4][j] * (b0 * b0) + 2.0 * p1ip[3][j] * b0 * b1
                  + 2.0 * p1ip[2][j] * b0 * b2 + 2.0 * p1ip[1][j] * b0 * b3
                  + p1ip[4][j + 1] * (b1 * b1) + 2.0 * p1ip[3][j + 1] * b1 * b2
                  + 2.0 * p1ip[2][j + 1] * b1 * b3 + p1ip[4][j + 2] * (b2 * b2)
                  + 2.0 * p1ip[3][j + 2] * b2 * b3 + p1ip[4][j + 3] * (b3 * b3)
                  ) * (w[i] * w[i])
    df = 0.0
    for i in range(1, n + 1):
        df = df + lev[i]
    d = dofoff - df
    crit = 3.0 + d * d
    return coef, sz, lev, crit, info


# --------------------------------------------------------------------------
# sbart.c (ispar = 0, icrit = 3, isetup = 0)

def _sbart(dofoff, xs, ys, ws, n, knot, nk, lspar, uspar, tol, eps, maxit):
    for i in range(1, n + 1):
        if ws[i] > 0.0:
            ws[i] = math.sqrt(ws[i])
    sg = _sgram(knot, nk)
    xwy, hs0, hs1, hs2, hs3 = _stxwx(xs, ys, ws, n, knot, nk)
    hs = (hs0, hs1, hs2, hs3)
    t1 = 0.0
    t2 = 0.0
    for i in range(3, nk - 2):  # C: i = 2 .. nk-4 (0-based)
        t1 += hs0[i]
        t2 += sg[0][i]
    ratio = t1 / t2

    state = {}

    def sspline(sp):
        lam = ratio * _r_pow(16.0, sp * 6.0 - 2.0)
        coef, sz, lev, crit, info = _sslvrg(dofoff, xs, ws, n, knot, nk, lam, xwy, hs, sg)
        state.update(lspar=lam, coef=coef, sz=sz, lev=lev, info=info)
        if crit is not None:
            state['crit'] = crit
        return state.get('crit', 0.0)

    ax = lspar
    bx = uspar
    it = 0
    a = ax
    b = bx
    v = a + _C_GOLD * (b - a)
    w = v
    x = v
    e = 0.0
    d = 0.0
    fx = sspline(x)
    fv = fx
    fw = fx
    while state['info'] == 0:
        xm = (a + b) * 0.5
        tol1 = eps * abs(x) + tol / 3.0
        tol2 = tol1 * 2.0
        it += 1
        if abs(x - xm) <= tol2 - (b - a) * 0.5 or it > maxit:
            break
        golden = (abs(e) <= tol1 or fx >= _BIG_F or fv >= _BIG_F or fw >= _BIG_F)
        if not golden:
            r = (x - w) * (fx - fv)
            q = (x - v) * (fx - fw)
            p = (x - v) * q - (x - w) * r
            q = (q - r) * 2.0
            if q > 0.0:
                p = -p
            q = abs(q)
            r = e
            e = d
            if abs(p) >= abs(0.5 * q * r) or q == 0.0:
                golden = True
            elif p <= q * (a - x) or p >= q * (b - x):
                golden = True
            else:
                d = p / q
                u = x + d
                if u - a < tol2 or b - u < tol2:
                    d = _fsign(tol1, xm - x)
        if golden:
            if x >= xm:
                e = a - x
            else:
                e = b - x
            d = _C_GOLD * e
        u = x + (d if abs(d) >= tol1 else _fsign(tol1, d))
        fu = sspline(u)
        if not math.isfinite(fu):
            fu = 2.0 * _BIG_F
        if fu <= fx:
            if u >= x:
                a = x
            else:
                b = x
            v = w
            fv = fw
            w = x
            fw = fx
            x = u
            fx = fu
        else:
            if u < x:
                a = u
            else:
                b = u
            if fu <= fw or w == x:
                v = w
                fv = fw
                w = u
                fw = fu
            elif fu <= fv or v == x or v == w:
                v = u
                fv = fu
    return dict(spar=x, crit=fx, iter=it, ratio=ratio, lspar=state['lspar'],
                coef=state['coef'], sz=state['sz'], lev=state['lev'], ier=state['info'])


# --------------------------------------------------------------------------
# R layer

def smooth_spline_df(x, y, df):
    """R ``smooth.spline(x, y, df = df)`` for unweighted, unique, sorted ``x``.

    Returns a dict with R's components ``x``, ``y`` (fitted ``ty``), ``df``,
    ``lambda``, ``spar``, ``crit``, ``iter``, ``ratio``, ``lev`` and the
    ``fit`` (``knot``, ``nk``, ``min``, ``range``, ``coef``) used by
    :func:`predict_fitted`.
    """
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    if x.size != y.size:
        raise SmoothSplineUnsupported("'x' and 'y' lengths differ")
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
        raise SmoothSplineError('missing or infinite values in inputs are not allowed')
    n = x.size
    tol = 1e-6 * float(np.diff(r_quantile7(x, np.array([0.25, 0.75])))[0])
    if not math.isfinite(tol) or tol <= 0:
        raise SmoothSplineError("'tol' must be strictly positive and finite")
    if n > 1 and not np.all(np.diff(x) > 0):
        raise SmoothSplineUnsupported('only strictly increasing x is supported')
    # R: xx <- round((x - mean(x))/tol); unique iff strictly increasing xx.
    xx = np.round((x - float(np.mean(x))) / tol)
    if n > 1 and (not np.all(np.diff(xx) > 0) or np.min(np.diff(x)) < 10 * tol):
        raise SmoothSplineUnsupported('x values within tol of each other (R would merge them)')
    nx = n
    if nx <= 3:
        raise SmoothSplineError("need at least four unique 'x' values")
    if nx >= 50:
        raise SmoothSplineUnsupported('nx >= 50 (knot subsampling) is not ported')
    df = float(df)
    if not (df > 1 and df <= nx):
        raise SmoothSplineUnsupported('invalid df (R would warn and fall back to GCV)')
    ux = x
    r_ux = ux[nx - 1] - ux[0]
    xbar = (ux - ux[0]) / r_ux
    nknots = nx  # .nknots.smspl(nx) for nx < 50
    knot = [float(xbar[0])] * 3 + [float(v) for v in xbar] + [float(xbar[nx - 1])] * 3
    nk = nknots + 2
    knot1 = [0.0] + knot
    xs = [0.0] + [float(v) for v in xbar]
    ys = [0.0] + [float(v) for v in y]  # ybar = (w*y)/wbar with w = wbar = 1
    ws = [0.0] + [1.0] * nx
    fit = _sbart(df, xs, ys, ws, nx, knot1, nk,
                 lspar=-1.5, uspar=1.5, tol=1e-4, eps=2e-8, maxit=500)
    if fit['ier'] > 0:
        if fit['spar'] < 0.5:
            raise SmoothSplineError('smoothing parameter value too small')
        raise SmoothSplineUnsupported('smoothing parameter value too large (R warns, df = 1)')
    lev = np.array(fit['lev'][1:], dtype=np.float64)
    return {
        'x': ux.copy(),
        'y': np.array(fit['sz'][1:], dtype=np.float64),
        'lev': lev,
        'df': r_sum(lev),
        'crit': fit['crit'],
        'spar': fit['spar'],
        'ratio': fit['ratio'],
        'lambda': fit['lspar'],
        'iter': fit['iter'],
        'fit': {'knot': knot, 'nk': nk, 'min': float(ux[0]), 'range': float(r_ux),
                'coef': list(fit['coef'][1:])},
    }


def predict_fitted(spline, x=None):
    """``predict(smooth.spline, x)$y`` for ``x`` inside the fitted range."""
    f = spline['fit']
    xv = spline['x'] if x is None else np.asarray(x, dtype=np.float64).ravel()
    xs = (xv - f['min']) / f['range']
    if np.any(xs < 0) or np.any(xs > 1):
        raise SmoothSplineUnsupported('extrapolation is not ported')
    knot1 = [0.0] + list(f['knot'])
    coef1 = [0.0] + list(f['coef'])
    return np.array([_bvalue(knot1, coef1, f['nk'], 4, float(v)) for v in xs], dtype=np.float64)
