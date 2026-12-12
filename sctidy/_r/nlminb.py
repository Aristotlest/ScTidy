"""R ``stats::nlminb`` with simple bounds (private).

Literal port of the R 4.6.2 driver (``src/library/stats/R/nlminb.R`` and
``port.c``: ``port_ivset``/``Rf_divset``, ``port_nlminb``, ``nlminb_iterate``)
and of the PORT library routines it reaches (``portsrc.f``, D. M. Gay, netlib
PORT, as distributed with R) for the two bounded paths:

* ``DRMNHB`` -- bounded minimisation with gradient and Hessian, and
* ``DRMNGB`` -- bounded minimisation with gradient only (BFGS secant update),

together with their callees (``DA7SST``, ``DG7QSB``, ``DG7QTS``, ``DS7BQN``,
``DD7DGB``, ``DD7DOG``, ``DL7*``, ``DS7IPR``, ``DS7LVM``, ``DQ7RSH``,
``DH2RFA``/``DH2RFG``, ``DW7ZBF``, ``DL7UPD``, ``DRLDST``, ``DPARCK``,
``DV7DFL``, ``DR7MDC`` and the C helpers of ``port.c``).  Floating point
operations are kept in source order (no fused multiply-add, ``x**2`` as
``x*x``, gfortran ``MAX``/``MIN`` NaN semantics), so results reproduce R
bit for bit.  ``DD7TPR`` (BLAS ``ddot``) and ``DV2NRM`` (BLAS ``dnrm2``) are
exact only for one parameter, which is why :func:`nlminb` accepts exactly one
parameter; that is all glmGamPoi's ``conventional_overdispersion_mle`` needs.
The unbounded paths and the derivative-free path are not ported.

Licence: R and its PORT sources are distributed under GPL (>= 2); see
``licenses/r-stats-port/NOTICE.md``.
"""
import math
import warnings

__all__ = ['nlminb']

_MACHEP = 2.220446049250313e-16      # D1MACH(4) = DBL_EPSILON
_TINY = 2.2250738585072014e-308      # D1MACH(1) = DBL_MIN
_BIG = 1.7976931348623157e+308       # D1MACH(2) = DBL_MAX


def _dr7mdc(k):
    if k == 1:
        return _TINY
    if k == 2:
        return math.sqrt(256.0 * _TINY) / 16.0
    if k == 3:
        return _MACHEP
    if k == 4:
        return math.sqrt(_MACHEP)
    if k == 5:
        return math.sqrt(_BIG / 256.0) * 16.0
    return _BIG


def _fmax(*args):
    """gfortran MAX: ``r = a1; if (ai > r .or. isnan(r)) r = ai``."""
    r = args[0]
    for a in args[1:]:
        if a > r or r != r:
            r = a
    return r


def _fmin(*args):
    r = args[0]
    for a in args[1:]:
        if a < r or r != r:
            r = a
    return r


# ---------------------------------------------------------------- C helpers
# Arrays are Python lists used 1-based; an array argument is a pair
# ``(buf, off)`` with Fortran element ``A(i) = buf[off + i]``.

def _dd7tpr(p, x, xo, y, yo):
    # BLAS ddot, unit strides: sequential accumulation from 0.
    t = 0.0
    for i in range(1, p + 1):
        t += x[xo + i] * y[yo + i]
    return t


def _dv2nrm(n, x, xo):
    # BLAS dnrm2; exact (|x|) for n == 1, which is all the driver allows.
    if n < 1:
        return 0.0
    if n == 1:
        return abs(x[xo + 1])
    raise NotImplementedError('dnrm2 for n > 1 is not reproduced')


def _dv2axy(n, w, wo, a, x, xo, y, yo):
    for i in range(1, n + 1):
        w[wo + i] = a * x[xo + i] + y[yo + i]


def _dv7cpy(n, dest, do, src, so):
    if n:
        tmp = src[so + 1:so + n + 1]
        dest[do + 1:do + n + 1] = tmp


def _dv7ipr(n, ip, io, x, xo):
    xcp = [x[xo + ip[io + i]] for i in range(1, n + 1)]
    x[xo + 1:xo + n + 1] = xcp


def _dv7scp(n, dest, do, c):
    for i in range(1, n + 1):
        dest[do + i] = c


def _i7pnvr(n, x, xo, y, yo):
    for i in range(1, n + 1):
        x[xo + y[yo + i]] = i


# ------------------------------------------------------------ PORT routines

def _dv7vmp(n, x, xo, y, yo, z, zo, k):
    if k >= 0:
        for i in range(1, n + 1):
            x[xo + i] = y[yo + i] * z[zo + i]
    else:
        for i in range(1, n + 1):
            x[xo + i] = y[yo + i] / z[zo + i]


def _drldst(p, d, do, x, xo, x0, x0o):
    emax = 0.0
    xmax = 0.0
    for i in range(1, p + 1):
        t = abs(d[do + i] * (x[xo + i] - x0[x0o + i]))
        if emax < t:
            emax = t
        t = d[do + i] * (abs(x[xo + i]) + abs(x0[x0o + i]))
        if xmax < t:
            xmax = t
    r = 0.0
    if xmax > 0.0:
        r = emax / xmax
    return r


def _dv7dfl(alg, v, vo):
    machep = _dr7mdc(3)
    if machep > 1.0e-10:
        v[vo + 31] = machep * machep
    else:
        v[vo + 31] = 1.0e-20
    v[vo + 22] = 0.5
    sqteps = _dr7mdc(4)
    v[vo + 41] = 0.6
    v[vo + 39] = 1.0e-6
    mepcrt = math.pow(machep, 1.0 / 3.0)
    v[vo + 40] = 1.0
    v[vo + 19] = 0.1
    v[vo + 23] = 2.0
    v[vo + 35] = 1.0
    v[vo + 36] = 1.0
    v[vo + 20] = -0.1
    v[vo + 21] = 0.1
    v[vo + 24] = 0.1
    v[vo + 25] = 4.0
    v[vo + 32] = _fmax(1.0e-10, mepcrt * mepcrt)
    v[vo + 37] = v[vo + 32]
    v[vo + 26] = 0.1
    v[vo + 27] = 1.0e-4
    v[vo + 28] = 0.75
    v[vo + 29] = 0.5
    v[vo + 30] = 0.75
    v[vo + 33] = sqteps
    v[vo + 34] = 1.0e+2 * machep
    if alg == 1:
        v[vo + 47] = _fmax(1.0e-6, 1.0e+2 * machep)
        v[vo + 38] = 0.0
        v[vo + 44] = sqteps
        v[vo + 42] = mepcrt
        v[vo + 43] = sqteps
        v[vo + 45] = 1.5
        v[vo + 46] = _dr7mdc(5)
        v[vo + 49] = 1.0e-3
        v[vo + 50] = 1.0e-4
    else:
        v[vo + 43] = 0.8
        v[vo + 38] = -1.0
        v[vo + 42] = 1.0e+3 * machep


def _divset(alg, iv, liv, lv, v):
    """``Rf_divset`` (port.c)."""
    miniv = (0, 82, 59, 103, 103)
    minv = (0, 98, 71, 101, 85)
    if 21 <= liv:
        iv[21] = 0
    if 51 <= liv:
        iv[51] = alg
    if alg < 1 or alg > 4:
        raise ValueError('Rf_divset: alg = %d must be 1, 2, 3, or 4' % alg)
    miv = miniv[alg]
    if liv < miv:
        iv[1] = 15
        return
    mv = minv[alg]
    if lv < mv:
        iv[1] = 16
        return
    alg1 = (alg - 1) % 2 + 1
    _dv7dfl(alg1, v, 0)
    iv[1] = 12
    if alg > 2:
        raise ValueError('port algorithms 3 or higher are not supported')
    iv[3] = 0
    iv[44] = miv
    iv[45] = mv
    iv[42] = mv + 1
    iv[17] = 200
    iv[18] = 150
    iv[19] = 0
    iv[20] = 1
    iv[58] = miv + 1
    iv[22] = 0
    iv[23] = 0
    iv[4] = 0
    iv[24] = 1
    if alg1 >= 2:
        iv[16] = 0
        iv[25] = 1
        iv[52] = 0
        iv[53] = 0
        iv[50] = 25
        iv[49] = 61 if alg > 2 else 47
        v[31] = 0.0
    else:
        raise NotImplementedError('regression defaults (nls) are not ported')


_VM = [None] * 35
_VX = [None] * 35
for _i, _a in ((1, 1.0e-3), (2, -0.99), (3, 1.0e-3), (4, 1.0e-2), (5, 1.2),
               (6, 1.0e-2), (7, 1.2), (8, 0.0), (9, 0.0), (10, 1.0e-3),
               (11, -1.0), (13, 0.0), (15, 0.0), (16, 0.0), (19, 0.0),
               (20, -10.0), (21, 0.0), (22, 0.0), (23, 0.0), (27, 1.01),
               (28, 1.0e+10), (30, 0.0), (31, 0.0), (32, 0.0), (34, 0.0)):
    _VM[_i] = _a
for _i, _a in ((1, 0.9), (2, -1.0e-3), (3, 1.0e+1), (4, 0.8), (5, 1.0e+2),
               (6, 0.8), (7, 1.0e+2), (8, 0.5), (9, 0.5), (10, 1.0),
               (11, 1.0), (14, 0.1), (15, 1.0), (16, 1.0), (19, 1.0),
               (23, 1.0), (24, 1.0), (25, 1.0), (26, 1.0), (27, 1.0e+10),
               (29, 1.0), (31, 1.0), (32, 1.0), (33, 1.0), (34, 1.0)):
    _VX[_i] = _a
for _i in (12, 14, 24, 25, 26, 29, 33):
    _VM[_i] = _MACHEP
for _i in (12, 13, 17, 18, 20, 21, 22, 30):
    _VX[_i] = _BIG
_VM[17] = _TINY
_VM[18] = _TINY
_VX[28] = _dr7mdc(5)
del _i, _a


def _dparck(alg, d, iv, liv, lv, n, v):
    """``DPARCK`` without printing (R sets ``IV(PRUNIT) = 0``)."""
    miniv = (0, 82, 59, 103, 103)
    jlim = (0, 0, 24, 0, 24)
    ndflt = (0, 32, 25, 32, 25)
    ijmp = 33
    if 51 <= liv and alg != iv[51]:
        iv[1] = 67
        return
    if alg < 1 or alg > 4:
        iv[1] = 67
        return
    miv1 = miniv[alg]
    if iv[1] == 15:
        if 44 <= liv:
            iv[44] = miv1
        if 45 <= liv:
            iv[45] = 0
        return
    alg1 = (alg - 1) % 2 + 1
    if iv[1] == 0:
        _divset(alg, iv, liv, lv, v)
    iv1 = iv[1]
    if iv1 == 13 or iv1 == 12:
        if 58 <= liv:
            miv1 = max(miv1, iv[58] - 1)
        miv2 = miv1 + max(iv[3], 0)
        if 44 <= liv:
            iv[44] = miv2
        if liv < miv1:
            iv[1] = 15
            return
        iv[3] = 0
        iv[45] = max(iv[4], 0) + iv[42] - 1
        iv[4] = 0
        if liv < miv2:
            iv[1] = 15
            return
        if lv < iv[45]:
            iv[1] = 16
            return
    if 12 <= iv1 <= 14:
        if n < 1:
            iv[1] = 81
            return
        if iv1 != 14:
            iv[46] = iv[58]
            iv[47] = iv[42]
        if iv1 == 13:
            return
        k = iv[49] - 19
        _dv7dfl(alg1, v, k)
        iv[54] = 2 - alg1
        iv[38] = n
    else:
        if n != iv[38]:
            iv[1] = 17
            return
        if not (1 <= iv1 <= 11):
            iv[1] = 80
            return
    if iv1 == 14:
        iv1 = 12
    m = 0
    i = 1
    j = jlim[alg1]
    k = 19
    ndfalt = ndflt[alg1]
    for _ in range(ndfalt):
        vk = v[k]
        if not (vk >= _VM[i] and vk <= _VX[i]):
            m = k
        k += 1
        i += 1
        if i == j:
            i = ijmp
    if iv[50] != ndfalt:
        iv[1] = 51
        return
    if not ((iv[16] > 0 or v[38] > 0.0) and iv1 == 12):
        for i in range(1, n + 1):
            if not (d[i] > 0.0):
                m = 18
    if m != 0:
        iv[1] = m
        return
    # PU == 0: no printing, return.


# --- linear algebra on packed lower triangles (row-wise) ---

def _dl7srt(n1, n, l, lo, a, ao):
    i0 = n1 * (n1 - 1) // 2
    for i in range(n1, n + 1):
        td = 0.0
        if i != 1:
            j0 = 0
            for j in range(1, i):
                t = 0.0
                if j != 1:
                    for k in range(1, j):
                        t = t + l[lo + i0 + k] * l[lo + j0 + k]
                ij = i0 + j
                j0 = j0 + j
                t = (a[ao + ij] - t) / l[lo + j0]
                l[lo + ij] = t
                td = td + t * t
        i0 = i0 + i
        t = a[ao + i0] - td
        if t <= 0.0:
            l[lo + i0] = t
            return i
        l[lo + i0] = math.sqrt(t)
    return 0


def _dl7svn(p, l, lo, x, xo, y, yo):
    ix = 2
    pm1 = p - 1
    ii = 0
    j0 = p * pm1 // 2
    jj = j0 + p
    if l[lo + jj] == 0.0:
        return 0.0
    ix = (3432 * ix) % 9973
    b = 0.5 * (1.0 + float(ix) / 9973.0)
    xplus = b / l[lo + jj]
    x[xo + p] = xplus
    if p > 1:
        for i in range(1, pm1 + 1):
            ii = ii + i
            if l[lo + ii] == 0.0:
                return 0.0
            ji = j0 + i
            x[xo + i] = xplus * l[lo + ji]
        for jjj in range(1, pm1 + 1):
            j = p - jjj
            ix = (3432 * ix) % 9973
            b = 0.5 * (1.0 + float(ix) / 9973.0)
            xplus = (b - x[xo + j])
            xminus = (-b - x[xo + j])
            splus = abs(xplus)
            sminus = abs(xminus)
            jm1 = j - 1
            j0 = j * jm1 // 2
            jj = j0 + j
            xplus = xplus / l[lo + jj]
            xminus = xminus / l[lo + jj]
            if jm1 != 0:
                for i in range(1, jm1 + 1):
                    ji = j0 + i
                    splus = splus + abs(x[xo + i] + l[lo + ji] * xplus)
                    sminus = sminus + abs(x[xo + i] + l[lo + ji] * xminus)
            if sminus > splus:
                xplus = xminus
            x[xo + j] = xplus
            if jm1 > 0:
                _dv2axy(jm1, x, xo, xplus, l, lo + j0, x, xo)
    t = 1.0 / _dv2nrm(p, x, xo)
    for i in range(1, p + 1):
        x[xo + i] = t * x[xo + i]
    for j in range(1, p + 1):
        jm1 = j - 1
        j0 = j * jm1 // 2
        jj = j0 + j
        t = 0.0
        if jm1 > 0:
            t = _dd7tpr(jm1, l, lo + j0, y, yo)
        y[yo + j] = (x[xo + j] - t) / l[lo + jj]
    return 1.0 / _dv2nrm(p, y, yo)


def _dl7itv(n, x, xo, l, lo, y, yo):
    for i in range(1, n + 1):
        x[xo + i] = y[yo + i]
    np1 = n + 1
    i0 = n * (n + 1) // 2
    for ii in range(1, n + 1):
        i = np1 - ii
        xi = x[xo + i] / l[lo + i0]
        x[xo + i] = xi
        if i <= 1:
            return
        i0 = i0 - i
        if xi == 0.0:
            continue
        for j in range(1, i):
            ij = i0 + j
            x[xo + j] = x[xo + j] - xi * l[lo + ij]


def _dl7ivm(n, x, xo, l, lo, y, yo):
    k0 = None
    for k in range(1, n + 1):
        if y[yo + k] != 0.0:
            k0 = k
            break
        x[xo + k] = 0.0
    if k0 is None:
        return
    k = k0
    j = k * (k + 1) // 2
    x[xo + k] = y[yo + k] / l[lo + j]
    if k >= n:
        return
    k = k + 1
    for i in range(k, n + 1):
        t = _dd7tpr(i - 1, l, lo + j, x, xo)
        j = j + i
        x[xo + i] = (y[yo + i] - t) / l[lo + j]


def _dl7tvm(n, x, xo, l, lo, y, yo):
    i0 = 0
    for i in range(1, n + 1):
        yi = y[yo + i]
        x[xo + i] = 0.0
        for j in range(1, i + 1):
            ij = i0 + j
            x[xo + j] = x[xo + j] + yi * l[lo + ij]
        i0 = i0 + i


def _dl7vml(n, x, xo, l, lo, y, yo):
    np1 = n + 1
    i0 = n * (n + 1) // 2
    for ii in range(1, n + 1):
        i = np1 - ii
        i0 = i0 - i
        t = 0.0
        for j in range(1, i + 1):
            ij = i0 + j
            t = t + l[lo + ij] * y[yo + j]
        x[xo + i] = t


def _ds7ipr(p, ip, io, h, ho):
    for i in range(1, p + 1):
        j = ip[io + i]
        if j == i:
            continue
        ip[io + i] = abs(j)
        if j < 0:
            continue
        k = i
        while True:
            j1 = j
            k1 = k
            if j > k:
                j1 = k
                k1 = j
            kmj = k1 - j1
            l = j1 - 1
            jm = j1 * l // 2
            km = k1 * (k1 - 1) // 2
            if l > 0:
                for _ in range(l):
                    jm = jm + 1
                    t = h[ho + jm]
                    km = km + 1
                    h[ho + jm] = h[ho + km]
                    h[ho + km] = t
            km = km + 1
            kk = km + kmj
            jm = jm + 1
            t = h[ho + jm]
            h[ho + jm] = h[ho + kk]
            h[ho + kk] = t
            j1 = l
            l = kmj - 1
            if l > 0:
                for m in range(1, l + 1):
                    jm = jm + j1 + m
                    t = h[ho + jm]
                    km = km + 1
                    h[ho + jm] = h[ho + km]
                    h[ho + km] = t
            if k1 < p:
                l = p - k1
                k1 = k1 - 1
                km = kk
                for m in range(1, l + 1):
                    km = km + k1 + m
                    jm = km - kmj
                    t = h[ho + jm]
                    h[ho + jm] = h[ho + km]
                    h[ho + km] = t
            k = j
            j = ip[io + k]
            ip[io + k] = -j
            if not (j > i):
                break


def _ds7lvm(p, y, yo, s, so, x, xo):
    j = 1
    for i in range(1, p + 1):
        y[yo + i] = _dd7tpr(i, s, so + j - 1, x, xo)
        j = j + i
    if p <= 1:
        return
    j = 1
    for i in range(2, p + 1):
        xi = x[xo + i]
        j = j + 1
        for k in range(1, i):
            y[yo + k] = y[yo + k] + s[so + j] * xi
            j = j + 1


def _dh2rfa(n, a, ao, b, bo, x, y, z):
    for i in range(1, n + 1):
        t = a[ao + i] * x + b[bo + i] * y
        a[ao + i] = a[ao + i] + t
        b[bo + i] = b[bo + i] + t * z


def _dh2rfg(a, b):
    """Returns (DH2RFG, x, y, z)."""
    if b == 0.0:
        return a, 0.0, 0.0, 0.0
    t = abs(a) + abs(b)
    a1 = a / t
    b1 = b / t
    c = math.sqrt(a1 * a1 + b1 * b1)
    if a1 > 0.0:
        c = -c
    a1 = a1 - c
    z = b1 / a1
    x = a1 / c
    y = b1 / c
    return t * c, x, y, z


def _dq7rsh(k, p, havqtr, qtr, qo, r, ro, w, wo):
    if k >= p:
        return
    km1 = k - 1
    k1 = k * km1 // 2
    _dv7cpy(k, w, wo, r, ro + k1)
    wj = w[wo + k]
    pm1 = p - 1
    j1 = k1 + km1
    for j in range(k, pm1 + 1):
        jm1 = j - 1
        jp1 = j + 1
        if jm1 > 0:
            _dv7cpy(jm1, r, ro + k1, r, ro + j1 + 1)
        j1 = j1 + jp1
        k1 = k1 + j
        a = r[ro + j1]
        b = r[ro + j1 + 1]
        if b == 0.0:
            r[ro + k1] = a
            x = 0.0
            z = 0.0
        else:
            r[ro + k1], x, y, z = _dh2rfg(a, b)
            if j != pm1:
                i1 = j1
                for i in range(jp1, pm1 + 1):
                    i1 = i1 + i
                    _dh2rfa(1, r, ro + i1 - 1, r, ro + i1, x, y, z)
            if havqtr:
                _dh2rfa(1, qtr, qo + j - 1, qtr, qo + jp1 - 1, x, y, z)
        t = x * wj
        w[wo + j] = wj + t
        wj = t * z
    w[wo + p] = wj
    _dv7cpy(p, r, ro + k1, w, wo)


def _i7shft(n, k, x, xo):
    if k < 0:
        k1 = -k
        if k1 >= n:
            return
        t = x[xo + n]
        nm1 = n - k1
        for ii in range(1, nm1 + 1):
            i = n - ii
            x[xo + i + 1] = x[xo + i]
        x[xo + k1] = t
        return
    if k >= n:
        return
    t = x[xo + k]
    for i in range(k, n):
        x[xo + i] = x[xo + i + 1]
    x[xo + n] = t


def _dv7shf(n, k, x, xo):
    if k >= n:
        return
    t = x[xo + k]
    for i in range(k, n):
        x[xo + i] = x[xo + i + 1]
    x[xo + n] = t


# --- V subscripts ---
_DGNORM, _DSTNRM, _DST0, _GTSTEP, _STPPAR, _NREDUC, _PREDUC, _RADIUS = \
    1, 2, 3, 4, 5, 6, 7, 8
_RAD0, _F, _FDIF, _FLSTGD, _F0, _GTSLST, _PLSTGD, _RADFAC = \
    9, 10, 11, 12, 13, 14, 15, 16
_RELDX, _DSTSAV, _EPSLON, _PHMNFC, _PHMXFC, _DECFAC, _INCFAC = \
    17, 18, 19, 20, 21, 22, 23
_RDFCMN, _RDFCMX, _TUNER1, _TUNER2, _TUNER3, _TUNER4, _TUNER5 = \
    24, 25, 26, 27, 28, 29, 30
_AFCTOL, _RFCTOL, _XCTOL, _XFTOL, _LMAX0, _LMAXS, _SCTOL = \
    31, 32, 33, 34, 35, 36, 37
_DINIT, _DTINIT, _D0INIT, _BIAS, _GTHG, _GRDFAC, _NWTFAC = \
    38, 39, 40, 43, 44, 45, 46
# --- IV subscripts ---
_TOOBIG, _IVNEED, _VNEED, _MODEL, _NFCALL, _NFGCAL, _RADINC, _RESTOR = \
    2, 3, 4, 5, 6, 7, 8, 9
_STAGE, _STGLIM, _SWITCH, _XIRC, _DTYPE, _MXFCAL, _MXITER = \
    10, 11, 12, 13, 16, 17, 18
_INITH, _IRC, _NGCALL, _NITER, _MLSTGD, _KAGQT, _NWTSTP, _MODE = \
    25, 29, 30, 31, 32, 33, 34, 35
_DG, _STEP, _N0, _STLSTG, _LMAT, _X0, _NEXTIV, _NEXTV, _NC = \
    37, 40, 41, 41, 42, 43, 46, 47, 48
_CNVCOD, _PERM, _DTOL, _W = 55, 58, 59, 34


def _da7sst(iv, liv, lv, v):
    """``DA7SST``: assess candidate step."""
    nfc = iv[_NFCALL]
    iv[_SWITCH] = 0
    iv[_RESTOR] = 0
    rfac1 = 1.0
    goodx = True
    i = iv[_IRC]
    lab = None
    if 1 <= i <= 12:
        lab = {1: 20, 2: 30, 3: 10, 4: 10, 5: 40, 6: 280, 7: 220, 8: 220,
               9: 220, 10: 220, 11: 220, 12: 170}[i]
    else:
        iv[_IRC] = 13
        return
    while True:
        if lab == 10:
            iv[_STAGE] = 1
            iv[_RADINC] = 0
            v[_FLSTGD] = v[_F0]
            if iv[_TOOBIG] == 0:
                lab = 110
                continue
            iv[_STAGE] = -1
            iv[_XIRC] = i
            lab = 60
            continue
        if lab == 20:
            if iv[_MODEL] != iv[_MLSTGD]:
                lab = 30
                continue
            iv[_STAGE] = iv[_STGLIM]
            iv[_RADINC] = -1
            lab = 110
            continue
        if lab == 30:
            iv[_STAGE] = iv[_STAGE] + 1
            lab = 40
        if lab == 40:
            if iv[_STAGE] > 0:
                lab = 50
                continue
            if iv[_TOOBIG] != 0:
                lab = 60
                continue
            iv[_STAGE] = -iv[_STAGE]
            i = iv[_XIRC]
            sel = {1: 20, 2: 30, 3: 110, 4: 110, 5: 70}.get(i)
            lab = sel if sel is not None else 50
            continue
        if lab == 50:
            if iv[_TOOBIG] == 0:
                lab = 70
                continue
            iv[_TOOBIG] = 0
            if iv[_RADINC] > 0:
                lab = 80
                continue
            iv[_STAGE] = -iv[_STAGE]
            iv[_XIRC] = iv[_IRC]
            lab = 60
        if lab == 60:
            iv[_TOOBIG] = 0
            v[_RADFAC] = v[_DECFAC]
            iv[_RADINC] = iv[_RADINC] - 1
            iv[_IRC] = 5
            iv[_RESTOR] = 1
            v[_F] = v[_FLSTGD]
            return
        if lab == 70:
            if v[_F] < v[_FLSTGD]:
                lab = 110
                continue
            if iv[_MODEL] != iv[_MLSTGD]:
                iv[_MODEL] = iv[_MLSTGD]
                iv[_SWITCH] = 1
            lab = 80
        if lab == 80:
            if v[_FLSTGD] >= v[_F0]:
                lab = 110
                continue
            if iv[_STAGE] < iv[_STGLIM]:
                goodx = False
            elif nfc < iv[_NFGCAL] + iv[_STGLIM] + 2:
                goodx = False
            elif iv[_SWITCH] != 0:
                goodx = False
            iv[_RESTOR] = 3
            v[_F] = v[_FLSTGD]
            v[_PREDUC] = v[_PLSTGD]
            v[_GTSTEP] = v[_GTSLST]
            if iv[_SWITCH] == 0:
                rfac1 = v[_DSTNRM] / v[_DSTSAV]
            v[_DSTNRM] = v[_DSTSAV]
            if goodx:
                v[_FDIF] = v[_F0] - v[_F]
                iv[_IRC] = 4
                v[_RADFAC] = rfac1
                return
            nfc = iv[_NFGCAL]
            lab = 110
        if lab == 110:
            v[_FDIF] = v[_F0] - v[_F]
            if v[_FDIF] > v[_TUNER2] * v[_PREDUC] or iv[_RADINC] > 0:
                lab = 140
                continue
            if v[_F] < v[_F0]:
                iv[_NFGCAL] = nfc
            else:
                iv[_MLSTGD] = iv[_MODEL]
                v[_FLSTGD] = v[_F]
                v[_F] = v[_F0]
                iv[_RESTOR] = 1
            iv[_IRC] = 1
            if iv[_STAGE] >= iv[_STGLIM]:
                iv[_IRC] = 5
                iv[_RADINC] = iv[_RADINC] - 1
            lab = 160
            continue
        if lab == 140:
            iv[_NFGCAL] = nfc
            rfac1 = 1.0
            v[_DSTSAV] = v[_DSTNRM]
            if v[_FDIF] > v[_PREDUC] * v[_TUNER1]:
                lab = 190
                continue
            if iv[_STAGE] >= iv[_STGLIM]:
                iv[_IRC] = 4
            else:
                iv[_IRC] = 2
            lab = 160
        if lab == 160:
            iv[_XIRC] = iv[_IRC]
            emax = v[_GTSTEP] + v[_FDIF]
            v[_RADFAC] = 0.5 * rfac1
            if emax < v[_GTSTEP]:
                v[_RADFAC] = rfac1 * _fmax(v[_RDFCMN],
                                           0.5 * v[_GTSTEP] / emax)
            lab = 170
        if lab == 170:
            if v[_RELDX] <= v[_XFTOL]:
                iv[_IRC] = 12
                lab = 240
                continue
            iv[_IRC] = iv[_XIRC]
            if v[_F] < v[_F0]:
                lab = 200
                continue
            lab = 230
            continue
        if lab == 190:
            if (v[_FDIF] < (-v[_TUNER3] * v[_GTSTEP]) or iv[_RADINC] < 0
                    or iv[_RESTOR] == 1 or iv[_RESTOR] == 3):
                lab = 210
                continue
            v[_RADFAC] = v[_RDFCMX]
            gts = v[_GTSTEP]
            if v[_FDIF] < (0.5 / v[_RADFAC] - 1.0) * gts:
                v[_RADFAC] = _fmax(v[_INCFAC], 0.5 * gts / (gts + v[_FDIF]))
            iv[_IRC] = 4
            if v[_STPPAR] == 0.0:
                lab = 230
                continue
            if v[_DST0] >= 0.0 and (v[_DST0] < 2.0 * v[_DSTNRM]
                                    or v[_NREDUC] < 1.2 * v[_FDIF]):
                lab = 230
                continue
            iv[_IRC] = 5
            iv[_RADINC] = iv[_RADINC] + 1
            lab = 200
        if lab == 200:
            v[_FLSTGD] = v[_F]
            iv[_MLSTGD] = iv[_MODEL]
            if iv[_RESTOR] == 0:
                iv[_RESTOR] = 2
            v[_DSTSAV] = v[_DSTNRM]
            iv[_NFGCAL] = nfc
            v[_PLSTGD] = v[_PREDUC]
            v[_GTSLST] = v[_GTSTEP]
            lab = 230
            continue
        if lab == 210:
            v[_RADFAC] = 1.0
            iv[_IRC] = 3
            lab = 230
            continue
        if lab == 220:
            iv[_IRC] = iv[_XIRC]
            if not (v[_DSTSAV] >= 0.0):
                iv[_IRC] = 12
            lab = 240
            continue
        if lab == 230:
            iv[_XIRC] = iv[_IRC]
            lab = 240
        if lab == 240:
            if iv[_RESTOR] == 1 and v[_FLSTGD] < v[_F0]:
                iv[_RESTOR] = 3
            if abs(v[_F]) < v[_AFCTOL]:
                iv[_IRC] = 10
            if 0.5 * v[_FDIF] > v[_PREDUC]:
                return
            emax = v[_RFCTOL] * abs(v[_F0])
            emaxs = v[_SCTOL] * abs(v[_F0])
            if v[_PREDUC] <= emaxs and (v[_DSTNRM] > v[_LMAXS]
                                        or v[_STPPAR] == 0.0):
                iv[_IRC] = 11
            if not (v[_DST0] < 0.0):
                i = 0
                if ((v[_NREDUC] > 0.0 and v[_NREDUC] <= emax)
                        or (v[_NREDUC] == 0.0 and v[_PREDUC] == 0.0)):
                    i = 2
                if (v[_STPPAR] == 0.0 and v[_RELDX] <= v[_XCTOL]
                        and goodx):
                    i = i + 1
                if i > 0:
                    iv[_IRC] = i + 6
            # 250
            if iv[_IRC] > 5 and iv[_IRC] != 12:
                return
            if v[_STPPAR] == 0.0:
                return
            if v[_DSTNRM] > v[_LMAXS]:
                if 0.5 * v[_DSTNRM] <= v[_LMAXS]:
                    return
                xmax = v[_LMAXS] / v[_DSTNRM]
                if xmax * (2.0 - xmax) * v[_PREDUC] >= emaxs:
                    return
            else:
                if v[_PREDUC] >= emaxs:
                    return
                if v[_DST0] > 0.0:
                    if 0.5 * v[_DST0] <= v[_LMAXS]:
                        return
            # 270
            if v[_NREDUC] < 0.0:
                lab = 290
                continue
            v[_GTSLST] = v[_GTSTEP]
            v[_DSTSAV] = v[_DSTNRM]
            if iv[_IRC] == 12:
                v[_DSTSAV] = -v[_DSTSAV]
            v[_PLSTGD] = v[_PREDUC]
            i = iv[_RESTOR]
            iv[_RESTOR] = 2
            if i == 3:
                iv[_RESTOR] = 0
            iv[_IRC] = 6
            return
        if lab == 280:
            v[_GTSTEP] = v[_GTSLST]
            v[_DSTNRM] = abs(v[_DSTSAV])
            iv[_IRC] = iv[_XIRC]
            if v[_DSTSAV] <= 0.0:
                iv[_IRC] = 12
            v[_NREDUC] = -v[_PREDUC]
            v[_PREDUC] = v[_PLSTGD]
            iv[_RESTOR] = 3
            lab = 290
        if lab == 290:
            if -v[_NREDUC] <= v[_SCTOL] * abs(v[_F0]):
                iv[_IRC] = 11
            return
        raise RuntimeError('DA7SST: bad label %r' % lab)


def _dg7qts(d, do, dig, dgo, dihdi, dho, ka, l, lo, p, step, so, v, w, wo):
    """``DG7QTS``: More-Hebden trust-region step.  Returns KA."""
    big = _BIG
    dggdmx = p + 1
    emax_ = dggdmx + 1
    emin_ = emax_ + 1
    lk0 = emin_ + 1
    phipin = lk0 + 1
    uk0 = phipin + 1
    dstsav = uk0 + 1
    diag0 = dstsav
    diag = diag0 + 1
    q0 = diag0 + p
    q = q0 + 1
    xx = q + p
    rad = v[_RADIUS]
    radsq = rad * rad
    phimax = v[_PHMXFC] * rad
    phimin = v[_PHMNFC] * rad
    psifac = big
    t1 = 2.0 * v[_EPSLON] / (3.0 * (4.0 * (v[_PHMNFC] + 1.0) *
                                    (2.0 + 1.0) + 2.0 + 2.0) * rad)
    if t1 < big * _fmin(rad, 1.0):
        psifac = t1 / rad
    oldphi = 0.0
    eps = v[_EPSLON]
    irc = 0
    restrt = False
    kalim = ka + 50
    # Locals that Fortran may read uninitialised on rare paths.
    phi = 0.0
    gtsta = 0.0
    dst = 0.0
    lk = 0.0
    uk = 0.0
    alphak = 0.0
    kamin = 0
    delta = 0.0
    twopsi = 0.0
    if ka >= 0:
        lab = 290
    else:
        k = 0
        uk = -1.0
        ka = 0
        kalim = 50
        v[_DGNORM] = _dv2nrm(p, dig, dgo)
        v[_NREDUC] = 0.0
        v[_DST0] = 0.0
        kamin = 3
        if v[_DGNORM] == 0.0:
            kamin = 0
        j = 0
        for i in range(1, p + 1):
            j = j + i
            k1 = diag0 + i
            w[wo + k1] = dihdi[dho + j]
        t1 = 0.0
        j = p * (p + 1) // 2
        for i in range(1, j + 1):
            t = abs(dihdi[dho + i])
            if t1 < t:
                t1 = t
        w[wo + dggdmx] = t1
        lab = 30
    while True:
        if lab == 30:
            irc = _dl7srt(1, p, l, lo, dihdi, dho)
            if irc == 0:
                lab = 50
                continue
            j = irc * (irc + 1) // 2
            t = l[lo + j]
            l[lo + j] = 1.0
            for i in range(1, irc + 1):
                w[wo + i] = 0.0
            w[wo + irc] = 1.0
            _dl7itv(irc, w, wo, l, lo, w, wo)
            t1 = _dv2nrm(irc, w, wo)
            lk = -t / t1 / t1
            v[_DST0] = -lk
            lab = 210 if restrt else 70
            continue
        if lab == 50:
            lk = 0.0
            t = _dl7svn(p, l, lo, w, wo + q - 1, w, wo + q - 1)
            if not (t >= 1.0):
                if v[_DGNORM] >= t * t * big:
                    lab = 70
                    continue
            # 60
            _dl7ivm(p, w, wo + q - 1, l, lo, dig, dgo)
            gtsta = _dd7tpr(p, w, wo + q - 1, w, wo + q - 1)
            v[_NREDUC] = 0.5 * gtsta
            _dl7itv(p, w, wo + q - 1, l, lo, w, wo + q - 1)
            dst = _dv2nrm(p, w, wo + q - 1)
            v[_DST0] = dst
            phi = dst - rad
            if phi <= phimax:
                lab = 260
                continue
            if restrt:
                lab = 210
                continue
            lab = 70
        if lab == 70:
            k = 0
            for i in range(1, p + 1):
                wi = 0.0
                if i != 1:
                    for j in range(1, i):
                        k = k + 1
                        t = abs(dihdi[dho + k])
                        wi = wi + t
                        w[wo + j] = w[wo + j] + t
                w[wo + i] = wi
                k = k + 1
            k = 1
            t1 = w[wo + diag] - w[wo + 1]
            if p > 1:
                for i in range(2, p + 1):
                    j = diag0 + i
                    t = w[wo + j] - w[wo + i]
                    if t >= t1:
                        continue
                    t1 = t
                    k = i
            sk = w[wo + k]
            j = diag0 + k
            akk = w[wo + j]
            k1 = k * (k - 1) // 2 + 1
            inc = 1
            t = 0.0
            for i in range(1, p + 1):
                if i != k:
                    aki = abs(dihdi[dho + k1])
                    si = w[wo + i]
                    j = diag0 + i
                    t1 = 0.5 * (akk - w[wo + j] + si - aki)
                    t1 = t1 + math.sqrt(t1 * t1 + sk * aki)
                    if t < t1:
                        t = t1
                    if i < k:
                        k1 = k1 + inc
                        continue
                inc = i
                k1 = k1 + inc
            w[wo + emin_] = akk - t
            uk = v[_DGNORM] / rad - w[wo + emin_]
            if v[_DGNORM] == 0.0:
                uk = uk + 1.0e-3 + 1.0e-3 * uk
            if uk <= 0.0:
                uk = 1.0e-3
            k = 1
            t1 = w[wo + diag] + w[wo + 1]
            if p > 1:
                for i in range(2, p + 1):
                    j = diag0 + i
                    t = w[wo + j] + w[wo + i]
                    if t <= t1:
                        continue
                    t1 = t
                    k = i
            sk = w[wo + k]
            j = diag0 + k
            akk = w[wo + j]
            k1 = k * (k - 1) // 2 + 1
            inc = 1
            t = 0.0
            for i in range(1, p + 1):
                if i != k:
                    aki = abs(dihdi[dho + k1])
                    si = w[wo + i]
                    j = diag0 + i
                    t1 = 0.5 * (w[wo + j] + si - aki - akk)
                    t1 = t1 + math.sqrt(t1 * t1 + sk * aki)
                    if t < t1:
                        t = t1
                    if i < k:
                        k1 = k1 + inc
                        continue
                inc = i
                k1 = k1 + inc
            w[wo + emax_] = akk + t
            lk = _fmax(lk, v[_DGNORM] / rad - w[wo + emax_])
            alphak = abs(v[_STPPAR]) * v[_RAD0] / rad
            alphak = _fmin(uk, _fmax(alphak, lk))
            if irc != 0:
                lab = 210
                continue
            _dl7ivm(p, w, wo, l, lo, w, wo + q - 1)
            t = _dv2nrm(p, w, wo)
            w[wo + phipin] = rad / t / t
            lk = _fmax(lk, phi * w[wo + phipin])
            lab = 210
        if lab == 210:
            ka = ka + 1
            if -v[_DST0] >= alphak or alphak < lk or alphak >= uk:
                alphak = uk * _fmax(1.0e-3, math.sqrt(lk / uk))
            if alphak <= 0.0:
                alphak = 0.5 * uk
            if alphak <= 0.0:
                alphak = uk
            k = 0
            for i in range(1, p + 1):
                k = k + i
                j = diag0 + i
                dihdi[dho + k] = w[wo + j] + alphak
            irc = _dl7srt(1, p, l, lo, dihdi, dho)
            if irc != 0:
                j = (irc * (irc + 1)) // 2
                t = l[lo + j]
                l[lo + j] = 1.0
                for i in range(1, irc + 1):
                    w[wo + i] = 0.0
                w[wo + irc] = 1.0
                _dl7itv(irc, w, wo, l, lo, w, wo)
                t1 = _dv2nrm(irc, w, wo)
                lk = alphak - t / t1 / t1
                v[_DST0] = -lk
                if uk < lk:
                    uk = lk
                if alphak < lk:
                    lab = 210
                    continue
                t = 1.0e-3 * alphak
                if t <= 0.0:
                    t = 1.0e-3
                lk = alphak + t
                if uk <= lk:
                    uk = lk + t
                lab = 210
                continue
            # 240
            _dl7ivm(p, w, wo + q - 1, l, lo, dig, dgo)
            gtsta = _dd7tpr(p, w, wo + q - 1, w, wo + q - 1)
            _dl7itv(p, w, wo + q - 1, l, lo, w, wo + q - 1)
            dst = _dv2nrm(p, w, wo + q - 1)
            phi = dst - rad
            if phi <= phimax and phi >= phimin:
                lab = 270
                continue
            if phi == oldphi:
                lab = 270
                continue
            oldphi = phi
            if phi < 0.0:
                lab = 330
                continue
            lab = 250
        if lab == 250:
            if ka >= kalim:
                lab = 270
                continue
            if phi < 0.0:
                uk = _fmin(uk, alphak)
            if kamin == 0:
                lab = 210
                continue
            _dl7ivm(p, w, wo, l, lo, w, wo + q - 1)
            t1 = _dv2nrm(p, w, wo)
            alphak = alphak + (phi / t1) * (dst / t1) * (dst / rad)
            lk = _fmax(lk, alphak)
            alphak = lk
            lab = 210
            continue
        if lab == 260:
            alphak = 0.0
            lab = 270
        if lab == 270:
            for i in range(1, p + 1):
                j = q0 + i
                step[so + i] = -w[wo + j] / d[do + i]
            v[_GTSTEP] = -gtsta
            v[_PREDUC] = 0.5 * (abs(alphak) * dst * dst + gtsta)
            lab = 410
            continue
        if lab == 290:
            if v[_DST0] <= 0.0 or v[_DST0] - rad > phimax:
                lab = 310
                continue
            restrt = True
            ka = ka + 1
            k = 0
            for i in range(1, p + 1):
                k = k + i
                j = diag0 + i
                dihdi[dho + k] = w[wo + j]
            uk = -1.0
            lab = 30
            continue
        if lab == 310:
            kamin = ka + 3
            if v[_DGNORM] == 0.0:
                kamin = 0
            if ka == 0:
                lab = 50
                continue
            dst = w[wo + dstsav]
            alphak = abs(v[_STPPAR])
            phi = dst - rad
            t = v[_DGNORM] / rad
            uk = t - w[wo + emin_]
            if v[_DGNORM] == 0.0:
                uk = uk + 1.0e-3 + 1.0e-3 * uk
            if uk <= 0.0:
                uk = 1.0e-3
            if rad > v[_RAD0]:
                # 320
                if alphak > 0.0:
                    uk = _fmin(uk, w[wo + uk0])
                lk = _fmax(0.0, -v[_DST0], t - w[wo + emax_])
                if v[_DST0] > 0.0:
                    lk = _fmax(lk, (v[_DST0] - rad) * w[wo + phipin])
                lab = 250
                continue
            lk = 0.0
            if alphak > 0.0:
                lk = w[wo + lk0]
            lk = _fmax(lk, t - w[wo + emax_])
            if v[_DST0] > 0.0:
                lk = _fmax(lk, (v[_DST0] - rad) * w[wo + phipin])
            lab = 250
            continue
        if lab == 330:
            delta = alphak + _fmin(0.0, v[_DST0])
            twopsi = alphak * dst * dst + gtsta
            if not (ka >= kamin) and not (psifac >= big):
                if delta >= psifac * twopsi:
                    lab = 370
                    continue
            # 340
            t = _dl7svn(p, l, lo, w, wo + xx - 1, w, wo)
            for i in range(1, p + 1):
                w[wo + i] = t * w[wo + i]
            _dl7itv(p, w, wo, l, lo, w, wo)
            t2 = 1.0 / _dv2nrm(p, w, wo)
            for i in range(1, p + 1):
                w[wo + i] = t2 * w[wo + i]
            t = t2 * t
            sw = _dd7tpr(p, w, wo + q - 1, w, wo)
            t1 = (rad + dst) * (rad - dst)
            root = math.sqrt(sw * sw + t1)
            if sw < 0.0:
                root = -root
            si = t1 / (sw + root)
            if (t2 * si) * (t2 * si) <= eps * (dst * dst + alphak * radsq):
                # 380
                alphak = -alphak
                v[_PREDUC] = 0.5 * twopsi
                t1 = 0.0
                t = si * (alphak * sw - 0.5 * si *
                          (alphak + t * _dd7tpr(p, w, wo + xx - 1, w, wo)))
                if not (t < eps * twopsi / 6.0):
                    v[_PREDUC] = v[_PREDUC] + t
                    dst = rad
                    t1 = -si
                for i in range(1, p + 1):
                    j = q0 + i
                    w[wo + j] = t1 * w[wo + i] - w[wo + j]
                    step[so + i] = w[wo + j] / d[do + i]
                v[_GTSTEP] = _dd7tpr(p, dig, dgo, w, wo + q - 1)
                lab = 410
                continue
            if v[_DST0] <= 0.0:
                v[_DST0] = _fmin(v[_DST0], t2 * t2 - alphak)
            lk = _fmax(lk, -v[_DST0])
            lab = 370
        if lab == 370:
            dgxfac = 50.0 * _dr7mdc(3)
            if delta > dgxfac * w[wo + dggdmx]:
                lab = 250
                continue
            lab = 270
            continue
        if lab == 410:
            v[_DSTNRM] = dst
            v[_STPPAR] = alphak
            w[wo + lk0] = lk
            w[wo + uk0] = uk
            v[_RAD0] = rad
            w[wo + dstsav] = dst
            j = 0
            for i in range(1, p + 1):
                j = j + i
                k = diag0 + i
                dihdi[dho + j] = w[wo + k]
            return ka
        raise RuntimeError('DG7QTS: bad label %r' % lab)


def _ds7bqn(bl, bu, d, dst, dsto, ipiv, ipo, ipiv1, ip1o, ipiv2, ip2o, kb,
            l, lo, p, p1, step, so, td, tdo, tg, tgo, v, w, wo, x, xo,
            x0, x0o):
    """``DS7BQN``.  Returns (KB, NS, P1)."""
    meps2 = 2.0 * _dr7mdc(3)
    dstmax = 1.0001 * (1.0 + v[_PHMXFC]) * v[_RADIUS]
    dstmin = (1.0 + v[_PHMNFC]) * v[_RADIUS]
    dst1 = 0.0
    p0 = p1
    ns = 0
    for i in range(1, p + 1):
        ipiv1[ip1o + i] = i
        ipiv2[ip2o + i] = i
    for i in range(1, p1 + 1):
        w[wo + i] = -step[so + i] * td[tdo + i]
    alpha = abs(v[_STPPAR])
    v[_PREDUC] = 0.0
    gts = -v[_GTSTEP]
    if kb < 0:
        _dv7scp(p, dst, dsto, 0.0)
    kb = 1
    while True:
        # 30
        t = 1.0
        k = 0
        for i in range(1, p1 + 1):
            j = ipiv[ipo + i]
            dx = w[wo + i] / d[j]
            xi = x[xo + j] - dx
            if xi < bl[j]:
                ti = (x[xo + j] - bl[j]) / dx
                k = -i
            elif xi <= bu[j]:
                continue
            else:
                ti = (x[xo + j] - bu[j]) / dx
                k = i
            if t <= ti:
                continue
            t = ti
        if p > p1:
            _dv7cpy(p - p1, step, so + p1, dst, dsto + p1)
        _dv2axy(p1, step, so, -t, w, wo, dst, dsto)
        dst0 = dst1
        dst1 = _dv2nrm(p, step, so)
        if not (dst1 <= dstmax):
            if p1 < p0:
                if dst0 < dstmin:
                    kb = 0
                break
            k = 0
        # 80
        v[_DSTNRM] = dst1
        _dv7cpy(p1, dst, dsto, step, so)
        t1 = 1.0 - t
        for i in range(1, p1 + 1):
            tg[tgo + i] = t1 * tg[tgo + i]
        if alpha > 0.0:
            _dv2axy(p1, tg, tgo, t * alpha, w, wo, tg, tgo)
        v[_PREDUC] = v[_PREDUC] + t * ((1.0 - 0.5 * t) * gts +
                                       0.5 * alpha * t *
                                       _dd7tpr(p1, w, wo, w, wo))
        if k == 0:
            break
        p1m1 = p1 - 1
        j = abs(k)
        if j != p1:
            ns = ns + 1
            ipiv2[ip2o + p1] = j
            _dq7rsh(j, p1, False, tg, tgo, l, lo, w, wo)
            _i7shft(p1, j, ipiv, ipo)
            _i7shft(p1, j, ipiv1, ip1o)
            _dv7shf(p1, j, tg, tgo)
            _dv7shf(p1, j, dst, dsto)
        if k < 0:
            ipiv[ipo + p1] = -ipiv[ipo + p1]
        p1 = p1m1
        if p1 <= 0:
            break
        _dl7ivm(p1, w, wo, l, lo, tg, tgo)
        gts = _dd7tpr(p1, w, wo, w, wo)
        _dl7itv(p1, w, wo, l, lo, w, wo)
    # 110
    for i in range(1, p + 1):
        j = abs(ipiv[ipo + i])
        step[so + j] = dst[dsto + i] / d[j]
    if p1 < p0:
        k = p1 + 1
        for i in range(k, p0 + 1):
            j = ipiv[ipo + i]
            t = meps2
            if not (j > 0):
                t = -t
                j = -j
                ipiv[ipo + i] = j
            t = t * _fmax(abs(x[xo + j]), abs(x0[x0o + j]))
            step[so + j] = step[so + j] + t
    _dv2axy(p, x, xo, 1.0, step, so, x0, x0o)
    if ns > 0:
        _dv7ipr(p0, ipiv1, ip1o, td, tdo)
    return kb, ns, p1


def _dg7qsb(bl, bu, d, dihdi, g, ipiv, ipo, ipiv1, ip1o, ipiv2, ip2o, ka,
            l, lo, lv, p, p0, pc, step, so, td, tdo, tg, tgo, v, w, wo,
            x, xo, x0, x0o):
    """``DG7QSB``.  Returns (KA, P0)."""
    p1 = pc
    nred = 0.0
    ds0 = 0.0
    if ka >= 0:
        nred = v[_NREDUC]
        ds0 = v[_DST0]
    else:
        p0 = 0
        ka = -1
    kinit = -1
    if p0 == p1:
        kinit = ka
    _dv7cpy(p, x, xo, x0, x0o)
    pred = 0.0
    rad = v[_RADIUS]
    kb = -1
    v[_DSTNRM] = 0.0
    if p1 > 0:
        _dv7cpy(p, td, tdo, d, 0)
        _dv7ipr(p, ipiv, ipo, td, tdo)
        _dv7vmp(p, tg, tgo, g, 0, d, 0, -1)
        _dv7ipr(p, ipiv, ipo, tg, tgo)
        while True:
            k = kinit
            kinit = -1
            v[_RADIUS] = rad - v[_DSTNRM]
            k = _dg7qts(td, tdo, tg, tgo, dihdi, 0, k, l, lo, p1, step, so,
                        v, w, wo)
            p0 = p1
            if ka < 0:
                nred = v[_NREDUC]
                ds0 = v[_DST0]
            ka = k
            v[_RADIUS] = rad
            p10 = p1
            kb, ns, p1 = _ds7bqn(bl, bu, d, step, so + p, ipiv, ipo, ipiv1,
                                 ip1o, ipiv2, ip2o, kb, l, lo, p, p1, step,
                                 so, td, tdo, tg, tgo, v, w, wo, x, xo,
                                 x0, x0o)
            if ns > 0:
                _ds7ipr(p10, ipiv1, ip1o, dihdi, 0)
            pred = pred + v[_PREDUC]
            if ns != 0:
                p0 = 0
            if kb > 0:
                break
    else:
        nred = 0.0
        ds0 = 0.0
        _dv7scp(p, step, so, 0.0)
    v[_DST0] = ds0
    v[_NREDUC] = nred
    v[_PREDUC] = pred
    v[_GTSTEP] = _dd7tpr(p, g, 0, step, so)
    return ka, p0


def _drmnhb(bl, bu, d, fx, g, h, iv, lh, liv, lv, n, v, x):
    """``DRMNHB``: one reverse-communication step."""
    i = iv[1]
    if i == 1:
        lab = 50
    elif i == 2:
        lab = 60
    else:
        if iv[1] == 0:
            _divset(2, iv, liv, lv, v)
        if 12 <= iv[1] <= 13:
            iv[_VNEED] = iv[_VNEED] + n * (n + 27) // 2 + 7
            iv[_IVNEED] = iv[_IVNEED] + 3 * n
        _dparck(2, d, iv, liv, lv, n, v)
        i = iv[1] - 2
        if i > 12:
            return
        nn1o2 = n * (n + 1) // 2
        lab = None
        if lh >= nn1o2:
            if 1 <= i <= 6:
                lab = 250
            elif i in (7, 9):
                lab = 190
            elif i == 8:
                lab = 150
            elif i in (10, 11):
                lab = 20
            elif i == 12:
                lab = 30
        if lab is None:
            iv[1] = 81
            return
    rstrst = 3
    while True:
        if lab == 20:
            iv[_DTOL] = iv[_LMAT] + nn1o2
            iv[_X0] = iv[_DTOL] + 2 * n
            iv[_STEP] = iv[_X0] + 2 * n
            iv[_DG] = iv[_STEP] + 3 * n
            iv[_W] = iv[_DG] + 2 * n
            iv[_NEXTV] = iv[_W] + 4 * n + 7
            iv[_NEXTIV] = iv[_PERM] + 3 * n
            if iv[1] == 13:
                iv[1] = 14
                return
            lab = 30
        if lab == 30:
            iv[_NITER] = 0
            iv[_NFCALL] = 1
            iv[_NGCALL] = 1
            iv[_NFGCAL] = 1
            iv[_MODE] = -1
            iv[_MODEL] = 1
            iv[_STGLIM] = 1
            iv[_TOOBIG] = 0
            iv[_CNVCOD] = 0
            iv[_RADINC] = 0
            iv[_NC] = n
            v[_RAD0] = 0.0
            v[_STPPAR] = 0.0
            if v[_DINIT] >= 0.0:
                _dv7scp(n, d, 0, v[_DINIT])
            k = iv[_DTOL]
            if v[_DTINIT] > 0.0:
                _dv7scp(n, v, k - 1, v[_DTINIT])
            k = k + n
            if v[_D0INIT] > 0.0:
                _dv7scp(n, v, k - 1, v[_D0INIT])
            ipi = iv[_PERM]
            for i in range(1, n + 1):
                iv[ipi] = i
                ipi = ipi + 1
                if bl[i] > bu[i]:
                    iv[1] = 82
                    return
            iv[1] = 1
            lab = 450
            continue
        if lab == 50:
            v[_F] = fx
            if iv[_MODE] >= 0:
                lab = 250
                continue
            v[_F0] = fx
            iv[1] = 2
            if iv[_TOOBIG] == 0:
                return
            iv[1] = 63
            return
        if lab == 60:
            if iv[_TOOBIG] != 0:
                iv[1] = 65
                return
            # 70
            dg1 = iv[_DG]
            if iv[_DTYPE] > 0:
                raise NotImplementedError('DD7DUP (dtype > 0) is not ported')
            # 90
            dg1 = iv[_DG]
            _dv7vmp(n, v, dg1 - 1, g, 0, d, 0, -1)
            k = 1
            for i in range(1, n + 1):
                t = 1.0 / d[i]
                for j in range(1, i + 1):
                    h[k] = t * h[k] / d[j]
                    k = k + 1
            ipi = iv[_PERM]
            ipn = ipi + n
            ipiv2 = ipn - 1
            _i7pnvr(n, iv, ipn - 1, iv, ipi - 1)
            k = iv[_NC]
            for i in range(1, n + 1):
                free = True
                if bl[i] >= bu[i]:
                    free = False
                else:
                    xi = x[i]
                    gi = g[i]
                    if xi <= bl[i] and gi > 0.0:
                        free = False
                    elif xi >= bu[i] and gi < 0.0:
                        free = False
                if free:
                    iv[ipi] = i
                    ipi = ipi + 1
                    j = ipiv2 + i
                    if iv[j] > k:
                        iv[_CNVCOD] = 0
                else:
                    ipn = ipn - 1
                    iv[ipn] = i
            iv[_NC] = ipn - iv[_PERM]
            ipi = iv[_PERM]
            _ds7ipr(n, iv, ipi - 1, h, 0)
            _dv7ipr(n, iv, ipi - 1, v, dg1 - 1)
            v[_DGNORM] = 0.0
            if iv[_NC] > 0:
                v[_DGNORM] = _dv2nrm(iv[_NC], v, dg1 - 1)
            if iv[_CNVCOD] != 0:
                lab = 430
                continue
            if iv[_MODE] == 0:
                lab = 380
                continue
            v[_RADIUS] = v[_LMAX0] / (1.0 + v[_PHMXFC])
            iv[_MODE] = 0
            lab = 150
            continue
        if lab == 150:
            k = iv[_NITER]
            if not (k < iv[_MXITER]):
                iv[1] = 10
                return
            lab = 160
        if lab == 160:
            iv[_NITER] = k + 1
            x01 = iv[_X0]
            v[_F0] = v[_F]
            iv[_IRC] = 4
            iv[_KAGQT] = -1
            _dv7cpy(n, v, x01 - 1, x, 0)
            if k != 0:
                step1 = iv[_STEP]
                k = step1
                for i in range(1, n + 1):
                    v[k] = d[i] * v[k]
                    k = k + 1
                t = v[_RADFAC] * _dv2nrm(n, v, step1 - 1)
                if v[_RADFAC] < 1.0 or t > v[_RADIUS]:
                    v[_RADIUS] = t
            lab = 200
        if lab == 190:
            if not (v[_F] >= v[_F0]):
                v[_RADFAC] = 1.0
                k = iv[_NITER]
                lab = 160
                continue
            lab = 200
        if lab == 200:
            if not (iv[_NFCALL] < iv[_MXFCAL]):
                iv[1] = 9
                if v[_F] >= v[_F0]:
                    return
                iv[_CNVCOD] = iv[1]
                lab = 370
                continue
            lab = 220
        if lab == 220:
            step1 = iv[_STEP]
            l = iv[_LMAT]
            w1 = iv[_W]
            ipi = iv[_PERM]
            ipn = ipi + n
            ipiv2 = ipn + n
            tg1 = iv[_DG]
            td1 = tg1 + n
            x01 = iv[_X0]
            x11 = x01 + n
            iv[_KAGQT], iv[_N0] = _dg7qsb(
                bl, bu, d, h, g, iv, ipi - 1, iv, ipn - 1, iv, ipiv2 - 1,
                iv[_KAGQT], v, l - 1, lv, n, iv[_N0], iv[_NC], v, step1 - 1,
                v, td1 - 1, v, tg1 - 1, v, v, w1 - 1, v, x11 - 1, v, x01 - 1)
            if iv[_IRC] == 6:
                if iv[_RESTOR] != 2:
                    lab = 250
                    continue
                rstrst = 2
                lab = 260
                continue
            # 230
            iv[_TOOBIG] = 0
            if v[_DSTNRM] <= 0.0:
                lab = 250
                continue
            if (iv[_IRC] == 5 and not (v[_RADFAC] <= 1.0)
                    and not (v[_PREDUC] > 1.2 * v[_FDIF])):
                if iv[_RESTOR] != 2:
                    lab = 250
                    continue
                rstrst = 0
                lab = 260
                continue
            # 240
            _dv2axy(n, x, 0, 1.0, v, step1 - 1, v, x01 - 1)
            iv[_NFCALL] = iv[_NFCALL] + 1
            iv[1] = 1
            lab = 450
            continue
        if lab == 250:
            rstrst = 3
            lab = 260
        if lab == 260:
            x01 = iv[_X0]
            v[_RELDX] = _drldst(n, d, 0, x, 0, v, x01 - 1)
            _da7sst(iv, liv, lv, v)
            step1 = iv[_STEP]
            lstgst = step1 + 2 * n
            i = iv[_RESTOR] + 1
            if i == 1:
                pass
            elif i == 3:
                _dv7cpy(n, v, lstgst - 1, x, 0)
            elif i == 4:
                _dv7cpy(n, x, 0, v, lstgst - 1)
                _dv2axy(n, v, step1 - 1, -1.0, v, x01 - 1, x, 0)
                v[_RELDX] = _drldst(n, d, 0, x, 0, v, x01 - 1)
                iv[_RESTOR] = rstrst
            else:   # case 2, or no CASE matched (falls through to 270)
                _dv7cpy(n, x, 0, v, x01 - 1)
            # 300
            k = iv[_IRC]
            if k in (1, 5):
                v[_RADIUS] = v[_RADFAC] * v[_DSTNRM]
                lab = 200   # GO TO 180 (STOPX is always false)
                continue
            if k == 6:
                v[_RADIUS] = v[_LMAXS]
                lab = 220
                continue
            if 7 <= k <= 12:
                iv[_CNVCOD] = k - 4
                if v[_F] >= v[_F0]:
                    lab = 430
                    continue
                if iv[_XIRC] == 14:
                    lab = 430
                    continue
                iv[_XIRC] = 14
                lab = 340
                continue
            if 2 <= k <= 4:
                lab = 340
                continue
            if k == 13:
                iv[1] = 64
                return
            if k == 14:
                lab = 380
                continue
            # no match: fall through to 310
            v[_RADIUS] = v[_RADFAC] * v[_DSTNRM]
            lab = 200
            continue
        if lab == 340:
            if iv[_IRC] == 3:
                temp1 = lstgst
                k = temp1
                step0 = step1 - 1
                ipi = iv[_PERM]
                for i in range(1, n + 1):
                    j = iv[ipi]
                    ipi = ipi + 1
                    step1 = step0 + j
                    v[k] = d[j] * v[step1]
                    k = k + 1
                _ds7lvm(n, v, x01 - 1, h, 0, v, temp1 - 1)
                temp0 = temp1 - 1
                ipi = iv[_PERM]
                for i in range(1, n + 1):
                    j = iv[ipi]
                    ipi = ipi + 1
                    temp1 = temp0 + j
                    v[temp1] = d[j] * v[x01] + g[j]
                    x01 = x01 + 1
            lab = 370
        if lab == 370:
            iv[_NGCALL] = iv[_NGCALL] + 1
            iv[_TOOBIG] = 0
            iv[1] = 2
            lab = 450
            continue
        if lab == 380:
            iv[1] = 2
            if iv[_IRC] != 3:
                lab = 150
                continue
            step1 = iv[_STEP]
            temp1 = step1 + 2 * n
            k = temp1
            for i in range(1, n + 1):
                v[k] = (v[k] - g[i]) / d[i]
                k = k + 1
            if _dv2nrm(n, v, temp1 - 1) <= v[_DGNORM] * v[_TUNER4]:
                v[_RADFAC] = v[_INCFAC]
            elif not (_dd7tpr(n, g, 0, v, step1 - 1)
                      >= v[_GTSTEP] * v[_TUNER5]):
                v[_RADFAC] = v[_INCFAC]
            lab = 150
            continue
        if lab == 430:
            iv[1] = iv[_CNVCOD]
            iv[_CNVCOD] = 0
            return
        if lab == 450:
            for i in range(1, n + 1):
                if x[i] < bl[i]:
                    x[i] = bl[i]
                if x[i] > bu[i]:
                    x[i] = bu[i]
            return
        raise RuntimeError('DRMNHB: bad label %r' % lab)


def _dd7dog(dig, dgo, lv, n, nwtstp, nwo, step, so, v):
    nwtnrm = v[_DST0]
    rlambd = 1.0
    if nwtnrm > 0.0:
        rlambd = v[_RADIUS] / nwtnrm
    gnorm = v[_DGNORM]
    ghinvg = 2.0 * v[_NREDUC]
    v[_GRDFAC] = 0.0
    v[_NWTFAC] = 0.0
    if not (rlambd < 1.0):
        v[_STPPAR] = 0.0
        v[_DSTNRM] = nwtnrm
        v[_GTSTEP] = -ghinvg
        v[_PREDUC] = v[_NREDUC]
        v[_NWTFAC] = -1.0
        for i in range(1, n + 1):
            step[so + i] = -nwtstp[nwo + i]
        return
    v[_DSTNRM] = v[_RADIUS]
    cfact = (gnorm / v[_GTHG])
    cfact = cfact * cfact
    cnorm = gnorm * cfact
    relax = 1.0 - v[_BIAS] * (1.0 - gnorm * cnorm / ghinvg)
    if not (rlambd < relax):
        v[_STPPAR] = 1.0 - (rlambd - relax) / (1.0 - relax)
        t = -rlambd
        v[_GTSTEP] = t * ghinvg
        v[_PREDUC] = rlambd * (1.0 - 0.5 * rlambd) * ghinvg
        v[_NWTFAC] = t
        for i in range(1, n + 1):
            step[so + i] = t * nwtstp[nwo + i]
        return
    if not (cnorm < v[_RADIUS]):
        t = -v[_RADIUS] / gnorm
        v[_GRDFAC] = t
        v[_STPPAR] = 1.0 + cnorm / v[_RADIUS]
        v[_GTSTEP] = -v[_RADIUS] * gnorm
        q = (v[_GTHG] / gnorm)
        v[_PREDUC] = v[_RADIUS] * (gnorm - 0.5 * v[_RADIUS] * (q * q))
        for i in range(1, n + 1):
            step[so + i] = t * dig[dgo + i]
        return
    ctrnwt = cfact * relax * ghinvg / gnorm
    cf2 = cfact * cfact
    t1 = ctrnwt - gnorm * cf2
    t2 = v[_RADIUS] * (v[_RADIUS] / gnorm) - gnorm * cf2
    t = relax * nwtnrm
    femnsq = (t / gnorm) * t - ctrnwt - t1
    t = t2 / (t1 + math.sqrt(t1 * t1 + femnsq * t2))
    t1 = (t - 1.0) * cfact
    v[_GRDFAC] = t1
    t2 = -t * relax
    v[_NWTFAC] = t2
    v[_STPPAR] = 2.0 - t
    v[_GTSTEP] = t1 * (gnorm * gnorm) + t2 * ghinvg
    q = v[_GTHG] * t1
    v[_PREDUC] = (-t1 * gnorm * ((t2 + 1.0) * gnorm)
                  - t2 * (1.0 + 0.5 * t2) * ghinvg
                  - 0.5 * (q * q))
    for i in range(1, n + 1):
        step[so + i] = t1 * dig[dgo + i] + t2 * nwtstp[nwo + i]


def _dd7dgb(bl, bu, d, dig, dgo, dst, dsto, g, ipiv, ipo, ka, l, lo, lv,
            p, pc, nwtst, nwo, step, so, td, tdo, tg, tgo, v, w, wo,
            x0, x0o):
    """``DD7DGB``: bounded double-dogleg step.  Returns KA."""
    meps2 = 2.0 * _dr7mdc(3)
    gnorm0 = v[_DGNORM]
    v[_DSTNRM] = 0.0
    # When KA < 0 and PC <= 0 (every variable pinned at a bound) the Fortran
    # stores NRED without initialising it; in R's compiled code NRED is a
    # stack slot.  Empirically (see the nlminb oracle) R behaves as if it
    # still held the previous reduction, i.e. V(NREDUC) on entry, which only
    # affects the convergence message (3 versus 5).
    dnwtst = 0.0
    nred = v[_NREDUC]
    if ka >= 0:
        dnwtst = v[_DST0]
        nred = v[_NREDUC]
    pred = 0.0
    v[_STPPAR] = 0.0
    rad = v[_RADIUS]
    if not (pc > 0):
        dnwtst = 0.0
        _dv7scp(p, step, so, 0.0)
    else:
        p1 = pc
        _dv7cpy(p, td, tdo, d, 0)
        _dv7ipr(p, ipiv, ipo, td, tdo)
        _dv7scp(pc, dst, dsto, 0.0)
        _dv7cpy(p, tg, tgo, g, 0)
        _dv7ipr(p, ipiv, ipo, tg, tgo)
        while True:
            # 30
            _dl7ivm(p1, nwtst, nwo, l, lo, tg, tgo)
            ghinvg = _dd7tpr(p1, nwtst, nwo, nwtst, nwo)
            v[_NREDUC] = 0.5 * ghinvg
            _dl7itv(p1, nwtst, nwo, l, lo, nwtst, nwo)
            _dv7vmp(p1, step, so, nwtst, nwo, td, tdo, 1)
            v[_DST0] = _dv2nrm(pc, step, so)
            if ka < 0:
                ka = 0
                dnwtst = v[_DST0]
                nred = v[_NREDUC]
            # 40
            v[_RADIUS] = rad - v[_DSTNRM]
            if v[_RADIUS] <= 0.0:
                break
            _dv7vmp(p1, dig, dgo, tg, tgo, td, tdo, -1)
            gnorm = _dv2nrm(p1, dig, dgo)
            if gnorm <= 0.0:
                break
            v[_DGNORM] = gnorm
            _dv7vmp(p1, dig, dgo, dig, dgo, td, tdo, -1)
            _dl7tvm(p1, w, wo, l, lo, dig, dgo)
            v[_GTHG] = _dv2nrm(p1, w, wo)
            ka = ka + 1
            _dd7dog(dig, dgo, lv, p1, nwtst, nwo, step, so, v)
            t = 1.0
            k = 0
            for i in range(1, p1 + 1):
                j = ipiv[ipo + i]
                x0i = x0[x0o + j] + dst[dsto + i] / td[tdo + i]
                xi = x0i + step[so + i]
                if xi < bl[j]:
                    ti = (bl[j] - x0i) / step[so + i]
                    j = -i
                elif xi <= bu[j]:
                    continue
                else:
                    ti = (bu[j] - x0i) / step[so + i]
                    j = i
                if t <= ti:
                    continue
                k = j
                t = ti
            _dv7vmp(p1, step, so, step, so, td, tdo, 1)
            _dv2axy(p1, dst, dsto, t, step, so, dst, dsto)
            v[_DSTNRM] = _dv2nrm(pc, dst, dsto)
            t1 = t * v[_GRDFAC]
            t2 = t * v[_NWTFAC]
            q = v[_GTHG] * t1
            pred = (pred - t1 * gnorm * ((t2 + 1.0) * gnorm)
                    - t2 * (1.0 + 0.5 * t2) * ghinvg
                    - 0.5 * (q * q))
            if k == 0:
                break
            _dl7vml(p1, w, wo, l, lo, w, wo)
            t2 = 1.0 - t2
            for i in range(1, p1 + 1):
                tg[tgo + i] = t2 * tg[tgo + i] - t1 * w[wo + i]
            p1m1 = p1 - 1
            j = abs(k)
            if j != p1:
                _dq7rsh(j, p1, False, tg, tgo, l, lo, w, wo)
                _i7shft(p1, j, ipiv, ipo)
                _dv7shf(p1, j, tg, tgo)
                _dv7shf(p1, j, td, tdo)
                _dv7shf(p1, j, dst, dsto)
            if k < 0:
                ipiv[ipo + p1] = -ipiv[ipo + p1]
            p1 = p1m1
            if not (p1 > 0):
                break
        # 100
        _dv7scp(p, step, so, 0.0)
        for i in range(1, pc + 1):
            j = abs(ipiv[ipo + i])
            step[so + j] = dst[dsto + i] / td[tdo + i]
        if p1 < pc:
            _dv2axy(p, td, tdo, 1.0, step, so, x0, x0o)
            k = p1 + 1
            for i in range(k, pc + 1):
                j = ipiv[ipo + i]
                t = meps2
                if not (j > 0):
                    t = -t
                    j = -j
                    ipiv[ipo + i] = j
                t = t * _fmax(abs(td[tdo + j]), abs(x0[x0o + j]))
                step[so + j] = step[so + j] + t
    # 140
    v[_DGNORM] = gnorm0
    v[_NREDUC] = nred
    v[_PREDUC] = pred
    v[_RADIUS] = rad
    v[_DST0] = dnwtst
    v[_GTSTEP] = _dd7tpr(p, step, so, g, 0)
    return ka


def _dw7zbf(l, lo, n, s, so, w, wo, y, yo, z, zo):
    _dl7tvm(n, w, wo, l, lo, s, so)
    shs = _dd7tpr(n, w, wo, w, wo)
    ys = _dd7tpr(n, y, yo, s, so)
    if not (ys >= 0.1 * shs):
        theta = (1.0 - 0.1) * shs / (shs - ys)
        epsrt = math.sqrt(0.1)
        cy = theta / (shs * epsrt)
        cs = (1.0 + (theta - 1.0) / epsrt) / shs
    else:
        cy = 1.0 / (math.sqrt(ys) * math.sqrt(shs))
        cs = 1.0 / shs
    _dl7ivm(n, z, zo, l, lo, y, yo)
    for i in range(1, n + 1):
        z[zo + i] = cy * z[zo + i] - cs * w[wo + i]


def _dl7upd(beta, bo, gamma, go, l, lo, lam, lmo, lplus, lpo, n, w, wo,
            z, zo):
    nu = 1.0
    eta = 0.0
    if n > 1:
        nm1 = n - 1
        s = 0.0
        for i in range(1, nm1 + 1):
            j = n - i
            s = s + w[wo + j + 1] * w[wo + j + 1]
            lam[lmo + j] = s
        for j in range(1, nm1 + 1):
            wj = w[wo + j]
            a = nu * z[zo + j] - eta * wj
            theta = 1.0 + a * wj
            s = a * lam[lmo + j]
            lj = math.sqrt(theta * theta + a * s)
            if theta > 0.0:
                lj = -lj
            lam[lmo + j] = lj
            b = theta * wj + s
            gamma[go + j] = b * nu / lj
            beta[bo + j] = (a - b * eta) / lj
            nu = -nu / lj
            eta = -(eta + (a * a) / (theta - lj)) / lj
    lam[lmo + n] = 1.0 + (nu * z[zo + n] - eta * w[wo + n]) * w[wo + n]
    np1 = n + 1
    jj = n * (n + 1) // 2
    for k in range(1, n + 1):
        j = np1 - k
        lj = lam[lmo + j]
        ljj = l[lo + jj]
        lplus[lpo + jj] = lj * ljj
        wj = w[wo + j]
        w[wo + j] = ljj * wj
        zj = z[zo + j]
        z[zo + j] = ljj * zj
        if k != 1:
            bj = beta[bo + j]
            gj = gamma[go + j]
            ij = jj + j
            jp1 = j + 1
            for i in range(jp1, n + 1):
                lij = l[lo + ij]
                lplus[lpo + ij] = lj * lij + bj * w[wo + i] + gj * z[zo + i]
                w[wo + i] = w[wo + i] + lij * wj
                z[zo + i] = z[zo + i] + lij * zj
                ij = ij + i
        jj = jj - j


def _drmngb(bl, bu, d, fx, g, iv, liv, lv, n, v, x):
    """``DRMNGB``: one reverse-communication step (no Hessian)."""
    i = iv[1]
    if i == 1:
        lab = 70
    elif i == 2:
        lab = 80
    else:
        if iv[1] == 0:
            _divset(2, iv, liv, lv, v)
        if 12 <= iv[1] <= 13:
            iv[_VNEED] = iv[_VNEED] + n * (n + 19) // 2
            iv[_IVNEED] = iv[_IVNEED] + n
        _dparck(2, d, iv, liv, lv, n, v)
        i = iv[1] - 2
        if i > 12:
            return
        if 1 <= i <= 6:
            lab = 250
        elif i in (7, 9):
            lab = 190
        elif i == 8:
            lab = 150
        elif i in (10, 11):
            lab = 20
        elif i == 12:
            lab = 30
        else:
            lab = 20     # no CASE matched: fall through to label 20
    rstrst = 3
    while True:
        if lab == 20:
            l = iv[_LMAT]
            iv[_X0] = l + n * (n + 1) // 2
            iv[_STEP] = iv[_X0] + 2 * n
            iv[_STLSTG] = iv[_STEP] + 2 * n
            iv[_NWTSTP] = iv[_STLSTG] + n
            iv[_DG] = iv[_NWTSTP] + 2 * n
            iv[_NEXTV] = iv[_DG] + 2 * n
            iv[_NEXTIV] = iv[_PERM] + n
            if iv[1] == 13:
                iv[1] = 14
                return
            lab = 30
        if lab == 30:
            iv[_NITER] = 0
            iv[_NFCALL] = 1
            iv[_NGCALL] = 1
            iv[_NFGCAL] = 1
            iv[_MODE] = -1
            iv[_MODEL] = 1
            iv[_STGLIM] = 1
            iv[_TOOBIG] = 0
            iv[_CNVCOD] = 0
            iv[_RADINC] = 0
            iv[_NC] = n
            v[_RAD0] = 0.0
            ipi = iv[_PERM]
            for i in range(1, n + 1):
                iv[ipi] = i
                ipi = ipi + 1
                if bl[i] > bu[i]:
                    iv[1] = 82
                    return
            if v[_DINIT] >= 0.0:
                _dv7scp(n, d, 0, v[_DINIT])
            if iv[_INITH] == 1:
                l = iv[_LMAT]
                _dv7scp(n * (n + 1) // 2, v, l - 1, 0.0)
                k = l - 1
                for i in range(1, n + 1):
                    k = k + i
                    t = d[i]
                    if t <= 0.0:
                        t = 1.0
                    v[k] = t
            iv[1] = 1
            lab = 440
            continue
        if lab == 70:
            v[_F] = fx
            if iv[_MODE] >= 0:
                lab = 250
                continue
            v[_F0] = fx
            iv[1] = 2
            if iv[_TOOBIG] == 0:
                return
            iv[1] = 63
            return
        if lab == 80:
            if iv[_TOOBIG] != 0:
                iv[1] = 65
                return
            ipi = iv[_PERM]
            ipn = ipi + n
            n1 = n
            np1 = n + 1
            l = iv[_LMAT]
            w1 = iv[_NWTSTP] + n
            k = n - iv[_NC]
            for i in range(1, n + 1):
                ipn = ipn - 1
                j = iv[ipn]
                free = True
                if bl[j] >= bu[j]:
                    free = False
                else:
                    xi = x[j]
                    gi = g[j]
                    if xi <= bl[j] and gi > 0.0:
                        free = False
                    elif xi >= bu[j] and gi < 0.0:
                        free = False
                if free:
                    if i <= k:
                        iv[_CNVCOD] = 0
                    continue
                i1 = np1 - i
                if i1 < n1:
                    _i7shft(n1, i1, iv, ipi - 1)
                    _dq7rsh(i1, n1, False, g, 0, v, l - 1, v, w1 - 1)
                n1 = n1 - 1
            iv[_NC] = n1
            v[_DGNORM] = 0.0
            if n1 > 0:
                dg1 = iv[_DG]
                _dv7vmp(n, v, dg1 - 1, g, 0, d, 0, -1)
                _dv7ipr(n, iv, ipi - 1, v, dg1 - 1)
                v[_DGNORM] = _dv2nrm(n1, v, dg1 - 1)
            if iv[_CNVCOD] != 0:
                lab = 420
                continue
            if iv[_MODE] == 0:
                lab = 370
                continue
            v[_RADIUS] = v[_LMAX0]
            iv[_MODE] = 0
            lab = 150
        if lab == 150:
            k = iv[_NITER]
            if not (k < iv[_MXITER]):
                iv[1] = 10
                return
            lab = 160
        if lab == 160:
            iv[_NITER] = k + 1
            if k != 0:
                t = v[_RADFAC] * v[_DSTNRM]
                if v[_RADFAC] < 1.0 or t > v[_RADIUS]:
                    v[_RADIUS] = t
            x01 = iv[_X0]
            v[_F0] = v[_F]
            iv[_IRC] = 4
            iv[_KAGQT] = -1
            _dv7cpy(n, v, x01 - 1, x, 0)
            lab = 200
        if lab == 190:
            if not (v[_F] >= v[_F0]):
                v[_RADFAC] = 1.0
                k = iv[_NITER]
                lab = 160
                continue
            lab = 200
        if lab == 200:
            if not (iv[_NFCALL] < iv[_MXFCAL]):
                iv[1] = 9
                if v[_F] >= v[_F0]:
                    return
                iv[_CNVCOD] = iv[1]
                lab = 360
                continue
            lab = 220
        if lab == 220:
            step1 = iv[_STEP]
            dg1 = iv[_DG]
            nwtst1 = iv[_NWTSTP]
            w1 = nwtst1 + n
            dstep1 = step1 + n
            ipi = iv[_PERM]
            l = iv[_LMAT]
            tg1 = dg1 + n
            x01 = iv[_X0]
            td1 = x01 + n
            iv[_KAGQT] = _dd7dgb(
                bl, bu, d, v, dg1 - 1, v, dstep1 - 1, g, iv, ipi - 1,
                iv[_KAGQT], v, l - 1, lv, n, iv[_NC], v, nwtst1 - 1, v,
                step1 - 1, v, td1 - 1, v, tg1 - 1, v, v, w1 - 1, v, x01 - 1)
            if iv[_IRC] == 6:
                if iv[_RESTOR] != 2:
                    lab = 250
                    continue
                rstrst = 2
                lab = 260
                continue
            iv[_TOOBIG] = 0
            if v[_DSTNRM] <= 0.0:
                lab = 250
                continue
            if (iv[_IRC] == 5 and not (v[_RADFAC] <= 1.0)
                    and not (v[_PREDUC] > 1.2 * v[_FDIF])):
                if iv[_RESTOR] != 2:
                    lab = 250
                    continue
                rstrst = 0
                lab = 260
                continue
            _dv2axy(n, x, 0, 1.0, v, step1 - 1, v, x01 - 1)
            iv[_NFCALL] = iv[_NFCALL] + 1
            iv[1] = 1
            lab = 440
            continue
        if lab == 250:
            rstrst = 3
            lab = 260
        if lab == 260:
            x01 = iv[_X0]
            v[_RELDX] = _drldst(n, d, 0, x, 0, v, x01 - 1)
            _da7sst(iv, liv, lv, v)
            step1 = iv[_STEP]
            lstgst = iv[_STLSTG]
            i = iv[_RESTOR] + 1
            if i == 1:
                pass
            elif i == 3:
                _dv7cpy(n, v, lstgst - 1, x, 0)
            elif i == 4:
                _dv7cpy(n, x, 0, v, lstgst - 1)
                _dv2axy(n, v, step1 - 1, -1.0, v, x01 - 1, x, 0)
                v[_RELDX] = _drldst(n, d, 0, x, 0, v, x01 - 1)
                iv[_RESTOR] = rstrst
            else:   # case 2, or no CASE matched (falls through to 270)
                _dv7cpy(n, x, 0, v, x01 - 1)
            k = iv[_IRC]
            if k in (1, 5):
                v[_RADIUS] = v[_RADFAC] * v[_DSTNRM]
                lab = 200
                continue
            if 2 <= k <= 4:
                lab = 340
                continue
            if k == 6:
                v[_RADIUS] = v[_LMAXS]
                lab = 220
                continue
            if 7 <= k <= 12:
                iv[_CNVCOD] = k - 4
                if v[_F] >= v[_F0]:
                    lab = 420
                    continue
                if iv[_XIRC] == 14:
                    lab = 420
                    continue
                iv[_XIRC] = 14
                lab = 340
                continue
            if k == 13:
                iv[1] = 64
                return
            if k == 14:
                lab = 370
                continue
            v[_RADIUS] = v[_RADFAC] * v[_DSTNRM]
            lab = 200
            continue
        if lab == 340:
            x01 = iv[_X0]
            step1 = iv[_STEP]
            _dv2axy(n, v, step1 - 1, -1.0, v, x01 - 1, x, 0)
            if iv[_IRC] == 3:
                ipi = iv[_PERM]
                _dv7cpy(n, v, x01 - 1, v, step1 - 1)
                _dv7ipr(n, iv, ipi - 1, v, x01 - 1)
                l = iv[_LMAT]
                temp1 = iv[_STLSTG]
                _dl7tvm(n, v, temp1 - 1, v, l - 1, v, x01 - 1)
                _dl7vml(n, v, x01 - 1, v, l - 1, v, temp1 - 1)
                temp1 = iv[_STLSTG]
                temp0 = temp1 - 1
                for i in range(1, n + 1):
                    j = iv[ipi]
                    ipi = ipi + 1
                    k = temp0 + j
                    v[k] = v[x01]
                    x01 = x01 + 1
            lab = 360
        if lab == 360:
            g01 = iv[_NWTSTP] + n
            _dv7cpy(n, v, g01 - 1, g, 0)
            iv[_NGCALL] = iv[_NGCALL] + 1
            iv[_TOOBIG] = 0
            iv[1] = 2
            return
        if lab == 370:
            g01 = iv[_NWTSTP] + n
            _dv2axy(n, v, g01 - 1, -1.0, v, g01 - 1, g, 0)
            step1 = iv[_STEP]
            temp1 = iv[_STLSTG]
            if iv[_IRC] == 3:
                _dv2axy(n, v, temp1 - 1, -1.0, v, g01 - 1, v, temp1 - 1)
                _dv7vmp(n, v, temp1 - 1, v, temp1 - 1, d, 0, -1)
                if _dv2nrm(n, v, temp1 - 1) <= v[_DGNORM] * v[_TUNER4]:
                    v[_RADFAC] = v[_INCFAC]
                elif not (_dd7tpr(n, g, 0, v, step1 - 1)
                          >= v[_GTSTEP] * v[_TUNER5]):
                    v[_RADFAC] = v[_INCFAC]
            # 390
            w1 = iv[_NWTSTP]
            z = iv[_X0]
            l = iv[_LMAT]
            ipi = iv[_PERM]
            _dv7ipr(n, iv, ipi - 1, v, step1 - 1)
            _dv7ipr(n, iv, ipi - 1, v, g01 - 1)
            _dw7zbf(v, l - 1, n, v, step1 - 1, v, w1 - 1, v, g01 - 1,
                    v, z - 1)
            _dl7upd(v, temp1 - 1, v, step1 - 1, v, l - 1, v, g01 - 1, v,
                    l - 1, n, v, w1 - 1, v, z - 1)
            iv[1] = 2
            lab = 150
            continue
        if lab == 420:
            iv[1] = iv[_CNVCOD]
            iv[_CNVCOD] = 0
            return
        if lab == 440:
            for i in range(1, n + 1):
                if x[i] < bl[i]:
                    x[i] = bl[i]
                if x[i] > bu[i]:
                    x[i] = bu[i]
            return
        raise RuntimeError('DRMNGB: bad label %r' % lab)


# ------------------------------------------------------------- R front end

_PORT_MSG = {
    3: 'X-convergence (3)',
    4: 'relative convergence (4)',
    5: 'both X-convergence and relative convergence (5)',
    6: 'absolute function convergence (6)',
    7: 'singular convergence (7)',
    8: 'false convergence (8)',
    9: 'function evaluation limit reached without convergence (9)',
    10: 'iteration limit reached without convergence (10)',
    14: 'storage only has been allocated (14)',
    15: 'LIV too small (15)',
    16: 'LV too small (16)',
    63: 'fn cannot be computed at initial par (63)',
    65: 'gr cannot be computed at initial par (65)',
    300: 'initial par violates constraints',
}

_PORT_CPOS = (('eval.max', 17), ('iter.max', 18), ('trace', 19),
              ('maxiter', 18), ('abs.tol', 31), ('rel.tol', 32),
              ('x.tol', 33), ('xf.tol', 34), ('step.min', 35),
              ('step.max', 36), ('sing.tol', 37), ('scale.init', 38),
              ('diff.g', 42))


def _r_g(x):
    """C ``%g``."""
    return '%g' % x


def _port_message(iv1, v):
    if 19 <= iv1 <= 43:
        names = [nm for nm, pos in _PORT_CPOS if pos == iv1]
        if names:
            msgs = ["'control' component '%s' = %s, is out of range"
                    % (nm, _r_g(v[iv1])) for nm in names]
            return msgs[0] if len(msgs) == 1 else tuple(msgs)
        return ('V[IV[1]] = V[%d] = %s is out of range (see PORT docu.)'
                % (iv1, _r_g(v[iv1])))
    msg = _PORT_MSG.get(iv1)
    if msg is None:
        msg = 'See PORT documentation.  Code (%d)' % iv1
    return msg


def nlminb(start, objective, gradient, hessian=None, lower=-math.inf,
           upper=math.inf, control=None, scale=1.0):
    """R ``nlminb`` for one bounded parameter with an analytic gradient.

    ``objective(x)``, ``gradient(x)`` and ``hessian(x)`` receive the scalar
    parameter and return floats (``hessian`` returns the single entry).
    Returns a dict with R's fields ``par``, ``objective``, ``convergence``,
    ``iterations``, ``evaluations`` (function, gradient) and ``message``.
    """
    par = float(start)
    n = 1
    lower = float(lower)
    upper = float(upper)
    if gradient is None:
        raise NotImplementedError('the derivative-free PORT path is not ported')
    if lower == -math.inf and upper == math.inf:
        raise NotImplementedError('the unbounded PORT paths are not ported')
    liv = 78 + 3 * n
    lv = 130 + (n * (n + 27)) // 2
    iv = [0] * (liv + 1)
    v = [0.0] * (lv + 1)
    _divset(2, iv, liv, lv, v)
    if control:
        for nm, val in control.items():
            pos = dict(_PORT_CPOS).get(nm)
            if pos is None:
                raise ValueError('unrecognized control element %r' % nm)
            if nm == 'trace':
                raise NotImplementedError('trace output is not ported')
            if pos <= 19:
                iv[pos] = int(val)
            else:
                v[pos] = float(val)
    bl = [None, lower]
    bu = [None, upper]
    d = [None, float(scale)]
    x = [None, par]
    g = [None, 0.0]
    h = [None, 0.0] if hessian is not None else None
    fx = math.inf
    while True:
        if h is not None:
            _drmnhb(bl, bu, d, fx, g, h, iv, 1, liv, lv, n, v, x)
        else:
            _drmngb(bl, bu, d, fx, g, iv, liv, lv, n, v, x)
        if iv[1] == 2:
            gv = float(gradient(x[1]))
            if gv != gv:
                raise FloatingPointError('NA/NaN gradient evaluation')
            g[1] = gv
            if h is not None:
                hv = float(hessian(x[1]))
                if hv != hv:
                    raise FloatingPointError('NA/NaN Hessian evaluation')
                h[1] = hv
        else:
            fx = float(objective(x[1]))
            if fx != fx:
                warnings.warn('NA/NaN function evaluation', RuntimeWarning)
                fx = math.inf
        if iv[1] >= 3:
            break
    iv1 = iv[1]
    return {
        'par': x[1],
        'objective': v[_F],
        'convergence': 0 if 3 <= iv1 <= 6 else 1,
        'iterations': iv[_NITER],
        'evaluations': (iv[_NFCALL], iv[_NGCALL]),
        'message': _port_message(iv1, v),
    }
