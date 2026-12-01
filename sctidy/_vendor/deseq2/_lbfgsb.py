"""R 4.6.2 ``optim(method = "L-BFGS-B")`` (private).

Literal translation of R's ``src/appl/lbfgsb.c`` (R's C version of L-BFGS-B 2.3: ``setulb``, ``mainlb``,
``active``, ``bmv``, ``cauchy``, ``cmprlb``, ``errclb``, ``formk``, ``formt``, ``freev``, ``hpsolb``,
``lnsrlb``, ``matupd``, ``projgr``, ``subsm``, ``dcsrch``, ``dcstep``), of the ``lbfgsb()`` driver in
``src/appl/optim.c`` and of the L-BFGS-B branch of ``optim()`` in ``src/library/stats/src/optim.c``
(``fminfn`` / ``fmingr`` with the bounded finite-difference gradient).  The LINPACK routines ``dpofa``
(with R's 2002 positive-definiteness tolerance) and ``dtrsl`` from ``src/appl`` are ported literally.  The
BLAS level-1 routines they call resolve, in the R 4.6.2 oracle build, to OpenBLAS 0.3.34 (SkylakeX kernels);
``ddot`` and ``daxpy`` reproduce the floating-point operation order of those kernels as measured on the oracle
machine (see :mod:`sctidy._vendor.deseq2._blas`); ``dscal`` and ``dcopy`` are exact elementwise loops.

The C pointer arithmetic is kept: every ``double *`` argument is an offset into one flat memory list and
every routine indexes it exactly as the C code does after its ``--x`` / ``x -= x_offset`` adjustments, so
the floating-point operations run in source order.  Printing (``iprint``/``trace``) is not ported.

Licence: R and ``lbfgsb.c`` are distributed under GPL (>= 2); see ``NOTICE`` in this package.
"""
import math

from . import _blas

__all__ = ['optim_lbfgsb']

_DBL_EPSILON = 2.220446049250313e-16


# ---------------------------------------------------------------------------
# BLAS level 1 (OpenBLAS operation order) and LINPACK (source order)
# ---------------------------------------------------------------------------
def _ddot(n, M, ox, oy):
    return _blas.ddot_list(n, M, ox, oy)


def _daxpy(n, da, M, ox, oy):
    if n <= 0 or da == 0.0:
        return
    fma = _blas.fma
    for i in range(n):
        M[oy + i] = fma(da, M[ox + i], M[oy + i])


def _dscal(n, da, M, ox):
    for i in range(n):
        M[ox + i] = da * M[ox + i]


def _dcopy(n, M, ox, oy):
    for i in range(n):
        M[oy + i] = M[ox + i]


def _dpofa(M, oa, lda, n):
    """LINPACK dpofa (R's version with ``eps = 1e-14``); returns info."""
    eps = 1e-14
    # a(k, j) = M[oa + (k - 1) + (j - 1) * lda]
    for j in range(1, n + 1):
        info = j
        s = 0.0
        cj = oa + (j - 1) * lda
        for k in range(1, j):
            ck = oa + (k - 1) * lda
            t = M[cj + k - 1] - _ddot(k - 1, M, ck, cj)
            t = t / M[ck + k - 1]
            M[cj + k - 1] = t
            s = s + t * t
        s = M[cj + j - 1] - s
        if s <= eps * abs(M[cj + j - 1]):
            return info
        M[cj + j - 1] = math.sqrt(s)
    return 0


def _dtrsl(M, ot, ldt, n, ob, job):
    """LINPACK dtrsl; returns info."""
    for info in range(1, n + 1):
        if M[ot + (info - 1) + (info - 1) * ldt] == 0.0:
            return info

    def t(i, j):
        return M[ot + (i - 1) + (j - 1) * ldt]

    kase = 1
    if job % 10 != 0:
        kase = 2
    if (job % 100) // 10 != 0:
        kase = kase + 2
    b = ob - 1                                     # b(i) = M[b + i]
    if kase == 1:                                  # job = 00: T lower, T x = b
        M[b + 1] = M[b + 1] / t(1, 1)
        for j in range(2, n + 1):
            temp = -M[b + j - 1]
            _daxpy(n - j + 1, temp, M, ot + (j - 1) + (j - 2) * ldt, b + j)
            M[b + j] = M[b + j] / t(j, j)
    elif kase == 2:                                # job = 01: T upper, T x = b
        M[b + n] = M[b + n] / t(n, n)
        for jj in range(2, n + 1):
            j = n - jj + 1
            temp = -M[b + j + 1]
            _daxpy(j, temp, M, ot + j * ldt, b + 1)
            M[b + j] = M[b + j] / t(j, j)
    elif kase == 3:                                # job = 10: T lower, trans(T) x = b
        M[b + n] = M[b + n] / t(n, n)
        for jj in range(2, n + 1):
            j = n - jj + 1
            M[b + j] = M[b + j] - _ddot(jj - 1, M, ot + j + (j - 1) * ldt, b + j + 1)
            M[b + j] = M[b + j] / t(j, j)
    else:                                          # job = 11: T upper, trans(T) x = b
        M[b + 1] = M[b + 1] / t(1, 1)
        for j in range(2, n + 1):
            M[b + j] = M[b + j] - _ddot(j - 1, M, ot + (j - 1) * ldt, b + 1)
            M[b + j] = M[b + j] / t(j, j)
    return 0


def _cmax(a, b):
    """C macro ``max(a, b) (a < b)?(b):(a)``."""
    return b if a < b else a


def _cmin(a, b):
    """C macro ``min(a, b) (a > b)?(b):(a)``."""
    return b if a > b else a


class _State:
    """The ``static`` variables of ``mainlb``, ``setulb`` and ``dcsrch``."""


# ---------------------------------------------------------------------------
# lbfgsb.c
# ---------------------------------------------------------------------------
def _active(n, M, IM, ol, ou, onbd, ox, oiwhere, S):
    iwhere = oiwhere - 1
    x = ox - 1
    nbd = onbd - 1
    u = ou - 1
    l = ol - 1
    S.prjctd = False
    S.cnstnd = False
    S.boxed = True
    for i in range(1, n + 1):
        if IM[nbd + i] > 0:
            if IM[nbd + i] <= 2 and M[x + i] <= M[l + i]:
                if M[x + i] < M[l + i]:
                    S.prjctd = True
                    M[x + i] = M[l + i]
            elif IM[nbd + i] >= 2 and M[x + i] >= M[u + i]:
                if M[x + i] > M[u + i]:
                    S.prjctd = True
                    M[x + i] = M[u + i]
    for i in range(1, n + 1):
        if IM[nbd + i] != 2:
            S.boxed = False
        if IM[nbd + i] == 0:
            IM[iwhere + i] = -1
        else:
            S.cnstnd = True
            if IM[nbd + i] == 2 and M[u + i] - M[l + i] <= 0.:
                IM[iwhere + i] = 3
            else:
                IM[iwhere + i] = 0


def _bmv(m, M, osy, owt, col, ov, op):
    """Returns info."""
    wt_dim1 = m
    wt = owt - (1 + wt_dim1)
    sy_dim1 = m
    sy = osy - (1 + sy_dim1)
    p = op - 1
    v = ov - 1
    if col == 0:
        return 0
    Col = col
    M[p + col + 1] = M[v + col + 1]
    for i in range(2, Col + 1):
        i2 = col + i
        s = 0.
        for k in range(1, i):
            s += M[sy + i + k * sy_dim1] * M[v + k] / M[sy + k + k * sy_dim1]
        M[p + i2] = M[v + i2] + s
    info = _dtrsl(M, wt + 1 + wt_dim1, m, col, p + col + 1, 11)
    if info != 0:
        return info
    for i in range(1, Col + 1):
        M[p + i] = M[v + i] / math.sqrt(M[sy + i + i * sy_dim1])
    info = _dtrsl(M, wt + 1 + wt_dim1, m, col, p + col + 1, 1)
    if info != 0:
        return info
    for i in range(1, Col + 1):
        M[p + i] = -M[p + i] / math.sqrt(M[sy + i + i * sy_dim1])
    for i in range(1, Col + 1):
        s = 0.
        for k in range(i + 1, Col + 1):
            s += M[sy + k + i * sy_dim1] * M[p + col + k] / M[sy + i + i * sy_dim1]
        M[p + i] += s
    return 0


def _cauchy(n, M, IM, ox, ol, ou, onbd, og, oiorder, oiwhere, ot, od, oxcp, m, owy, ows, osy, owt,
            theta, col, head, op, oc, owbp, ov, S, epsmch):
    """Returns (nint, info)."""
    xcp = oxcp - 1
    d = od - 1
    t = ot - 1
    iwhere = oiwhere - 1
    iorder = oiorder - 1
    g = og - 1
    nbd = onbd - 1
    u = ou - 1
    l = ol - 1
    x = ox - 1
    v = ov - 1
    wbp = owbp - 1
    c = oc - 1
    p = op - 1
    wt_dim1 = m
    wt = owt - (1 + wt_dim1)
    sy_dim1 = m
    sy = osy - (1 + sy_dim1)
    ws_dim1 = n
    ws = ows - (1 + ws_dim1)
    wy_dim1 = n
    wy = owy - (1 + wy_dim1)
    tl = 0.0
    tu = 0.0
    nint = 0
    if S.sbgnrm <= 0.:
        _dcopy(n, M, x + 1, xcp + 1)
        return nint, 0
    bnded = True
    nfree = n + 1
    nbreak = 0
    ibkmin = 0
    bkmin = 0.
    col2 = col << 1
    f1 = 0.
    for i in range(1, col2 + 1):
        M[p + i] = 0.
    for i in range(1, n + 1):
        neggi = -M[g + i]
        if IM[iwhere + i] != 3 and IM[iwhere + i] != -1:
            if IM[nbd + i] <= 2:
                tl = M[x + i] - M[l + i]
            if IM[nbd + i] >= 2:
                tu = M[u + i] - M[x + i]
            xlower = IM[nbd + i] <= 2 and tl <= 0.
            xupper = IM[nbd + i] >= 2 and tu <= 0.
            IM[iwhere + i] = 0
            if xlower:
                if neggi <= 0.:
                    IM[iwhere + i] = 1
            elif xupper:
                if neggi >= 0.:
                    IM[iwhere + i] = 2
            else:
                if abs(neggi) <= 0.:
                    IM[iwhere + i] = -3
        pointr = head
        if IM[iwhere + i] != 0 and IM[iwhere + i] != -1:
            M[d + i] = 0.
        else:
            M[d + i] = neggi
            f1 -= neggi * neggi
            for j in range(1, col + 1):
                M[p + j] += M[wy + i + pointr * wy_dim1] * neggi
                M[p + col + j] += M[ws + i + pointr * ws_dim1] * neggi
                pointr = pointr % m + 1
            if IM[nbd + i] <= 2 and IM[nbd + i] != 0 and neggi < 0.:
                nbreak += 1
                IM[iorder + nbreak] = i
                M[t + nbreak] = tl / (-neggi)
                if nbreak == 1 or M[t + nbreak] < bkmin:
                    bkmin = M[t + nbreak]
                    ibkmin = nbreak
            elif IM[nbd + i] >= 2 and neggi > 0.:
                nbreak += 1
                IM[iorder + nbreak] = i
                M[t + nbreak] = tu / neggi
                if nbreak == 1 or M[t + nbreak] < bkmin:
                    bkmin = M[t + nbreak]
                    ibkmin = nbreak
            else:
                nfree -= 1
                IM[iorder + nfree] = i
                if abs(neggi) > 0.:
                    bnded = False
    if theta != 1.:
        _dscal(col, theta, M, p + col + 1)
    _dcopy(n, M, x + 1, xcp + 1)
    if nbreak == 0 and nfree == n + 1:
        return nint, 0
    for j in range(1, col2 + 1):
        M[c + j] = 0.
    f2 = -theta * f1
    f2_org = f2
    if col > 0:
        info = _bmv(m, M, sy + 1 + sy_dim1, wt + 1 + wt_dim1, col, p + 1, v + 1)
        if info != 0:
            return nint, info
        f2 -= _ddot(col2, M, v + 1, p + 1)
    dtm = -f1 / f2
    tsum = 0.
    nint = 1
    goto999 = False
    if nbreak != 0:
        nleft = nbreak
        it = 1
        tj = 0.
        while True:                                # L777
            tj0 = tj
            if it == 1:
                tj = bkmin
                ibp = IM[iorder + ibkmin]
            else:
                if it == 2:
                    if ibkmin != nbreak:
                        M[t + ibkmin] = M[t + nbreak]
                        IM[iorder + ibkmin] = IM[iorder + nbreak]
                _hpsolb(nleft, M, IM, t + 1, iorder + 1, it - 2)
                tj = M[t + nleft]
                ibp = IM[iorder + nleft]
            dt = tj - tj0
            if dtm < dt:
                break                              # goto L888
            tsum += dt
            nleft -= 1
            it += 1
            dibp = M[d + ibp]
            M[d + ibp] = 0.
            if dibp > 0.:
                zibp = M[u + ibp] - M[x + ibp]
                M[xcp + ibp] = M[u + ibp]
                IM[iwhere + ibp] = 2
            else:
                zibp = M[l + ibp] - M[x + ibp]
                M[xcp + ibp] = M[l + ibp]
                IM[iwhere + ibp] = 1
            if nleft == 0 and nbreak == n:
                dtm = dt
                goto999 = True
                break
            nint += 1
            dibp2 = dibp * dibp
            f1 += dt * f2 + dibp2 - theta * dibp * zibp
            f2 -= theta * dibp2
            if col > 0:
                _daxpy(col2, dt, M, p + 1, c + 1)
                pointr = head
                for j in range(1, col + 1):
                    M[wbp + j] = M[wy + ibp + pointr * wy_dim1]
                    M[wbp + col + j] = theta * M[ws + ibp + pointr * ws_dim1]
                    pointr = pointr % m + 1
                info = _bmv(m, M, sy + 1 + sy_dim1, wt + 1 + wt_dim1, col, wbp + 1, v + 1)
                if info != 0:
                    return nint, info
                wmc = _ddot(col2, M, c + 1, v + 1)
                wmp = _ddot(col2, M, p + 1, v + 1)
                wmw = _ddot(col2, M, wbp + 1, v + 1)
                _daxpy(col2, -dibp, M, wbp + 1, p + 1)
                f1 += dibp * wmc
                f2 += (2. * dibp * wmp - dibp2 * wmw)
            d1 = epsmch * f2_org
            if f2 < d1:
                f2 = d1
            if nleft > 0:
                dtm = -f1 / f2
                continue                           # goto L777
            elif bnded:
                f1 = 0.
                f2 = 0.
                dtm = 0.
            else:
                dtm = -f1 / f2
            break
    if not goto999:                                # L888
        if dtm <= 0.:
            dtm = 0.
        tsum += dtm
        _daxpy(n, tsum, M, d + 1, xcp + 1)
    # L999
    if col > 0:
        _daxpy(col2, dtm, M, p + 1, c + 1)
    return nint, 0


def _cmprlb(n, m, M, IM, ox, og, ows, owy, osy, owt, oz, or_, owa, oindx, theta, col, head, nfree,
            cnstnd):
    """Returns info."""
    indx = oindx - 1
    r = or_ - 1
    z = oz - 1
    g = og - 1
    x = ox - 1
    wa = owa - 1
    wt_dim1 = m
    wt = owt - (1 + wt_dim1)
    sy_dim1 = m
    sy = osy - (1 + sy_dim1)
    wy_dim1 = n
    wy = owy - (1 + wy_dim1)
    ws_dim1 = n
    ws = ows - (1 + ws_dim1)
    Col = col
    if not cnstnd and Col > 0:
        for i in range(1, n + 1):
            M[r + i] = -M[g + i]
    else:
        n_f = nfree
        for i in range(1, n_f + 1):
            k = IM[indx + i]
            M[r + i] = -theta * (M[z + k] - M[x + k]) - M[g + k]
        info = _bmv(m, M, sy + 1 + sy_dim1, wt + 1 + wt_dim1, col, wa + (m << 1) + 1, wa + 1)
        if info != 0:
            return -8
        pointr = head
        for j in range(1, Col + 1):
            a1 = M[wa + j]
            a2 = theta * M[wa + Col + j]
            for i in range(1, n_f + 1):
                k = IM[indx + i]
                M[r + i] += M[wy + k + pointr * wy_dim1] * a1 + M[ws + k + pointr * ws_dim1] * a2
            pointr = pointr % m + 1
    return 0


def _errclb(n, m, factr, M, IM, ol, ou, onbd, task):
    """Returns (task, info, k)."""
    nbd = onbd - 1
    u = ou - 1
    l = ol - 1
    info = 0
    k = 0
    if n <= 0:
        task = 'ERROR: N .LE. 0'
    if m <= 0:
        task = 'ERROR: M .LE. 0'
    if factr < 0.:
        task = 'ERROR: FACTR .LT. 0'
    for i in range(1, n + 1):
        if IM[nbd + i] < 0 or IM[nbd + i] > 3:
            task = 'ERROR: INVALID NBD'
            info = -6
            k = i
        if IM[nbd + i] == 2:
            if M[l + i] > M[u + i]:
                task = 'ERROR: NO FEASIBLE SOLUTION'
                info = -7
                k = i
    return task, info, k


def _formk(n, nsub, M, IM, oind, nenter, ileave, oindx2, iupdat, updatd, own, own1, m, ows, owy, osy,
           theta, col, head):
    """Returns info."""
    indx2 = oindx2 - 1
    ind = oind - 1
    sy_dim1 = m
    sy = osy - (1 + sy_dim1)
    wy_dim1 = n
    wy = owy - (1 + wy_dim1)
    ws_dim1 = n
    ws = ows - (1 + ws_dim1)
    wn1_dim1 = 2 * m
    wn1 = own1 - (1 + wn1_dim1)
    wn_dim1 = 2 * m
    wn = own - (1 + wn_dim1)
    if updatd:
        if iupdat > m:
            for jy in range(1, m):
                js = m + jy
                i2 = m - jy
                _dcopy(i2, M, wn1 + jy + 1 + (jy + 1) * wn1_dim1, wn1 + jy + jy * wn1_dim1)
                _dcopy(i2, M, wn1 + js + 1 + (js + 1) * wn1_dim1, wn1 + js + js * wn1_dim1)
                i2 = m - 1
                _dcopy(i2, M, wn1 + m + 2 + (jy + 1) * wn1_dim1, wn1 + m + 1 + jy * wn1_dim1)
        pbegin = 1
        pend = nsub
        dbegin = nsub + 1
        dend = n
        iy = col
        is_ = m + col
        ipntr = head + col - 1
        if ipntr > m:
            ipntr -= m
        jpntr = head
        for jy in range(1, col + 1):
            js = m + jy
            temp1 = 0.
            temp2 = 0.
            temp3 = 0.
            for k in range(pbegin, pend + 1):
                k1 = IM[ind + k]
                temp1 += M[wy + k1 + ipntr * wy_dim1] * M[wy + k1 + jpntr * wy_dim1]
            for k in range(dbegin, dend + 1):
                k1 = IM[ind + k]
                temp2 += M[ws + k1 + ipntr * ws_dim1] * M[ws + k1 + jpntr * ws_dim1]
                temp3 += M[ws + k1 + ipntr * ws_dim1] * M[wy + k1 + jpntr * wy_dim1]
            M[wn1 + iy + jy * wn1_dim1] = temp1
            M[wn1 + is_ + js * wn1_dim1] = temp2
            M[wn1 + is_ + jy * wn1_dim1] = temp3
            jpntr = jpntr % m + 1
        jy = col
        jpntr = head + col - 1
        if jpntr > m:
            jpntr -= m
        ipntr = head
        for i in range(1, col + 1):
            is_ = m + i
            temp3 = 0.
            for k in range(pbegin, pend + 1):
                k1 = IM[ind + k]
                temp3 += M[ws + k1 + ipntr * ws_dim1] * M[wy + k1 + jpntr * wy_dim1]
            ipntr = ipntr % m + 1
            M[wn1 + is_ + jy * wn1_dim1] = temp3
        upcl = col - 1
    else:
        upcl = col
    ipntr = head
    for iy in range(1, upcl + 1):
        is_ = m + iy
        jpntr = head
        for jy in range(1, iy + 1):
            js = m + jy
            temp1 = 0.
            temp2 = 0.
            temp3 = 0.
            temp4 = 0.
            for k in range(1, nenter + 1):
                k1 = IM[indx2 + k]
                temp1 += M[wy + k1 + ipntr * wy_dim1] * M[wy + k1 + jpntr * wy_dim1]
                temp2 += M[ws + k1 + ipntr * ws_dim1] * M[ws + k1 + jpntr * ws_dim1]
            for k in range(ileave, n + 1):
                k1 = IM[indx2 + k]
                temp3 += M[wy + k1 + ipntr * wy_dim1] * M[wy + k1 + jpntr * wy_dim1]
                temp4 += M[ws + k1 + ipntr * ws_dim1] * M[ws + k1 + jpntr * ws_dim1]
            M[wn1 + iy + jy * wn1_dim1] = M[wn1 + iy + jy * wn1_dim1] + temp1 - temp3
            M[wn1 + is_ + js * wn1_dim1] = M[wn1 + is_ + js * wn1_dim1] - temp2 + temp4
            jpntr = jpntr % m + 1
        ipntr = ipntr % m + 1
    ipntr = head
    for is_ in range(m + 1, m + upcl + 1):
        jpntr = head
        for jy in range(1, upcl + 1):
            temp1 = 0.
            temp3 = 0.
            for k in range(1, nenter + 1):
                k1 = IM[indx2 + k]
                temp1 += M[ws + k1 + ipntr * ws_dim1] * M[wy + k1 + jpntr * wy_dim1]
            for k in range(ileave, n + 1):
                k1 = IM[indx2 + k]
                temp3 += M[ws + k1 + ipntr * ws_dim1] * M[wy + k1 + jpntr * wy_dim1]
            if is_ <= jy + m:
                M[wn1 + is_ + jy * wn1_dim1] += temp1 - temp3
            else:
                M[wn1 + is_ + jy * wn1_dim1] += -temp1 + temp3
            jpntr = jpntr % m + 1
        ipntr = ipntr % m + 1
    m2 = m << 1
    for iy in range(1, col + 1):
        is_ = col + iy
        is1 = m + iy
        for jy in range(1, iy + 1):
            js = col + jy
            js1 = m + jy
            M[wn + jy + iy * wn_dim1] = M[wn1 + iy + jy * wn1_dim1] / theta
            M[wn + js + is_ * wn_dim1] = M[wn1 + is1 + js1 * wn1_dim1] * theta
        for jy in range(1, iy):
            M[wn + jy + is_ * wn_dim1] = -M[wn1 + is1 + jy * wn1_dim1]
        for jy in range(iy, col + 1):
            M[wn + jy + is_ * wn_dim1] = M[wn1 + is1 + jy * wn1_dim1]
        M[wn + iy + iy * wn_dim1] += M[sy + iy + iy * sy_dim1]
    info = _dpofa(M, wn + 1 + wn_dim1, m2, col)
    if info != 0:
        return -1
    col2 = col << 1
    for js in range(col + 1, col2 + 1):
        _dtrsl(M, wn + 1 + wn_dim1, m2, col, wn + js * wn_dim1 + 1, 11)
    for is_ in range(col + 1, col2 + 1):
        for js in range(is_, col2 + 1):
            M[wn + is_ + js * wn_dim1] += _ddot(col, M, wn + is_ * wn_dim1 + 1, wn + js * wn_dim1 + 1)
    info = _dpofa(M, wn + col + 1 + (col + 1) * wn_dim1, m2, col)
    if info != 0:
        return -2
    return 0


def _formt(m, M, owt, osy, oss, col, theta):
    """Returns info."""
    ss_dim1 = m
    ss = oss - (1 + ss_dim1)
    sy_dim1 = m
    sy = osy - (1 + sy_dim1)
    wt_dim1 = m
    wt = owt - (1 + wt_dim1)
    for j in range(1, col + 1):
        M[wt + j * wt_dim1 + 1] = theta * M[ss + j * ss_dim1 + 1]
    for i in range(2, col + 1):
        for j in range(i, col + 1):
            k1 = j if i > j else i - 1             # C macro: min(i,j) - 1
            ddum = 0.
            for k in range(1, k1 + 1):
                ddum += M[sy + i + k * sy_dim1] * M[sy + j + k * sy_dim1] / M[sy + k + k * sy_dim1]
            M[wt + i + j * wt_dim1] = ddum + theta * M[ss + i + j * ss_dim1]
    info = _dpofa(M, wt + 1 + wt_dim1, m, col)
    if info != 0:
        return -3
    return 0


def _freev(n, IM, oindx, oindx2, oiwhere, S):
    """Updates S.nfree, S.nenter, S.ileave; returns wrk."""
    iwhere = oiwhere - 1
    indx2 = oindx2 - 1
    indx = oindx - 1
    S.nenter = 0
    S.ileave = n + 1
    if S.iter > 0 and S.cnstnd:
        for i in range(1, S.nfree + 1):
            k = IM[indx + i]
            if IM[iwhere + k] > 0:
                S.ileave -= 1
                IM[indx2 + S.ileave] = k
        for i in range(S.nfree + 1, n + 1):
            k = IM[indx + i]
            if IM[iwhere + k] <= 0:
                S.nenter += 1
                IM[indx2 + S.nenter] = k
    wrk = S.ileave < n + 1 or S.nenter > 0 or S.updatd
    S.nfree = 0
    iact = n + 1
    for i in range(1, n + 1):
        if IM[iwhere + i] <= 0:
            S.nfree += 1
            IM[indx + S.nfree] = i
        else:
            iact -= 1
            IM[indx + iact] = i
    return wrk


def _hpsolb(n, M, IM, ot, oiorder, iheap):
    iorder = oiorder - 1
    t = ot - 1
    if iheap == 0:
        for k in range(2, n + 1):
            ddum = M[t + k]
            indxin = IM[iorder + k]
            i = k
            while i > 1:                           # h_loop
                j = i // 2
                if ddum < M[t + j]:
                    M[t + i] = M[t + j]
                    IM[iorder + i] = IM[iorder + j]
                    i = j
                else:
                    break
            M[t + i] = ddum
            IM[iorder + i] = indxin
    if n > 1:
        i = 1
        out = M[t + 1]
        indxou = IM[iorder + 1]
        ddum = M[t + n]
        indxin = IM[iorder + n]
        while True:                                # Loop
            j = i + i
            if j <= n - 1:
                if M[t + j + 1] < M[t + j]:
                    j += 1
                if M[t + j] < ddum:
                    M[t + i] = M[t + j]
                    IM[iorder + i] = IM[iorder + j]
                    i = j
                    continue
            break
        M[t + i] = ddum
        IM[iorder + i] = indxin
        M[t + n] = out
        IM[iorder + n] = indxou


def _lnsrlb(n, M, IM, ol, ou, onbd, ox, og, od, or_, ot, oz, S):
    """Line search driver; updates S (task, info, stp, ...)."""
    stpmin = 0.
    ftol = .001
    gtol = .9
    xtol = .1
    z = oz - 1
    t = ot - 1
    r = or_ - 1
    d = od - 1
    g = og - 1
    x = ox - 1
    nbd = onbd - 1
    u = ou - 1
    l = ol - 1
    if not S.task.startswith('FG_LN'):
        S.dtd = _ddot(n, M, d + 1, d + 1)
        S.dnorm = math.sqrt(S.dtd)
        S.stpmx = 1e10
        if S.cnstnd:
            if S.iter == 0:
                S.stpmx = 1.
            else:
                for i in range(1, n + 1):
                    a1 = M[d + i]
                    if IM[nbd + i] != 0:
                        if a1 < 0. and IM[nbd + i] <= 2:
                            a2 = M[l + i] - M[x + i]
                            if a2 >= 0.:
                                S.stpmx = 0.
                            elif a1 * S.stpmx < a2:
                                S.stpmx = a2 / a1
                        elif a1 > 0. and IM[nbd + i] >= 2:
                            a2 = M[u + i] - M[x + i]
                            if a2 <= 0.:
                                S.stpmx = 0.
                            elif a1 * S.stpmx > a2:
                                S.stpmx = a2 / a1
        if S.iter == 0 and not S.boxed:
            d1 = 1. / S.dnorm
            S.stp = _cmin(d1, S.stpmx)
        else:
            S.stp = 1.
        _dcopy(n, M, x + 1, t + 1)
        _dcopy(n, M, g + 1, r + 1)
        S.fold = S.f
        S.ifun = 0
        S.iback = 0
        S.csave = 'START'
    # L556
    S.gd = _ddot(n, M, g + 1, d + 1)
    if S.ifun == 0:
        S.gdold = S.gd
        if S.gd >= 0.:
            S.info = -4
            return
    _dcsrch(S, S.f, S.gd, ftol, gtol, xtol, stpmin, S.stpmx)
    S.xstep = S.stp * S.dnorm
    if not S.csave.startswith('CONV') and not S.csave.startswith('WARN'):
        S.task = 'FG_LNSRCH'
        S.ifun += 1
        S.nfgv += 1
        S.iback = S.ifun - 1
        if S.stp == 1.:
            _dcopy(n, M, z + 1, x + 1)
        else:
            for i in range(1, n + 1):
                M[x + i] = S.stp * M[d + i] + M[t + i]
    else:
        S.task = 'NEW_X'


def _matupd(n, m, M, ows, owy, osy, oss, od, or_, S, rr, dr):
    r = or_ - 1
    d = od - 1
    ss_dim1 = m
    ss = oss - (1 + ss_dim1)
    sy_dim1 = m
    sy = osy - (1 + sy_dim1)
    wy_dim1 = n
    wy = owy - (1 + wy_dim1)
    ws_dim1 = n
    ws = ows - (1 + ws_dim1)
    if S.iupdat <= m:
        S.col = S.iupdat
        S.itail = (S.head + S.iupdat - 2) % m + 1
    else:
        S.itail = S.itail % m + 1
        S.head = S.head % m + 1
    _dcopy(n, M, d + 1, ws + S.itail * ws_dim1 + 1)
    _dcopy(n, M, r + 1, wy + S.itail * wy_dim1 + 1)
    S.theta = rr / dr
    col = S.col
    if S.iupdat > m:
        for j in range(1, col):
            _dcopy(j, M, ss + (j + 1) * ss_dim1 + 2, ss + j * ss_dim1 + 1)
            _dcopy(col - j, M, sy + j + 1 + (j + 1) * sy_dim1, sy + j + j * sy_dim1)
    pointr = S.head
    for j in range(1, col):
        M[sy + col + j * sy_dim1] = _ddot(n, M, d + 1, wy + pointr * wy_dim1 + 1)
        M[ss + j + col * ss_dim1] = _ddot(n, M, ws + pointr * ws_dim1 + 1, d + 1)
        pointr = pointr % m + 1
    if S.stp == 1.:
        M[ss + col + col * ss_dim1] = S.dtd
    else:
        M[ss + col + col * ss_dim1] = S.stp * S.stp * S.dtd
    M[sy + col + col * sy_dim1] = dr


def _projgr(n, M, IM, ol, ou, onbd, ox, og):
    sbgnrm = 0.
    for i in range(n):
        gi = M[og + i]
        if IM[onbd + i] != 0:
            if gi < 0.:
                if IM[onbd + i] >= 2:
                    d1 = M[ox + i] - M[ou + i]
                    if gi < d1:
                        gi = d1
            else:
                if IM[onbd + i] <= 2:
                    d1 = M[ox + i] - M[ol + i]
                    if gi > d1:
                        gi = d1
        d1 = abs(gi)
        if sbgnrm < d1:
            sbgnrm = d1
    return sbgnrm


def _subsm(n, m, nsub, M, IM, oind, ol, ou, onbd, ox, od, ows, owy, theta, col, head, owv, own, S):
    """Returns info (sets S.iword)."""
    d = od - 1
    u = ou - 1
    l = ol - 1
    x = ox - 1
    ind = oind - 1
    nbd = onbd - 1
    wv = owv - 1
    wn_dim1 = 2 * m
    wn = own - (1 + wn_dim1)
    ws = ows - (1 + n)
    wy = owy - (1 + n)
    ibd = 0
    ns = nsub
    if ns <= 0:
        return 0
    pointr = head
    for i in range(1, col + 1):
        temp1 = 0.
        temp2 = 0.
        for j in range(1, ns + 1):
            k = IM[ind + j]
            temp1 += M[wy + k + pointr * n] * M[d + j]
            temp2 += M[ws + k + pointr * n] * M[d + j]
        M[wv + i] = temp1
        M[wv + col + i] = theta * temp2
        pointr = pointr % m + 1
    m2 = m << 1
    col2 = col << 1
    info = _dtrsl(M, wn + 1 + wn_dim1, m2, col2, wv + 1, 11)
    if info != 0:
        return info
    for i in range(1, col + 1):
        M[wv + i] = -M[wv + i]
    info = _dtrsl(M, wn + 1 + wn_dim1, m2, col2, wv + 1, 1)
    if info != 0:
        return info
    pointr = head
    for jy in range(1, col + 1):
        js = col + jy
        for i in range(1, ns + 1):
            k = IM[ind + i]
            M[d + i] += (M[wy + k + pointr * n] * M[wv + jy] / theta + M[ws + k + pointr * n] * M[wv + js])
        pointr = pointr % m + 1
    for i in range(1, ns + 1):
        M[d + i] /= theta
    alpha = 1.
    temp1 = alpha
    for i in range(1, ns + 1):
        k = IM[ind + i]
        dk = M[d + i]
        if IM[nbd + k] != 0:
            if dk < 0. and IM[nbd + k] <= 2:
                temp2 = M[l + k] - M[x + k]
                if temp2 >= 0.:
                    temp1 = 0.
                elif dk * alpha < temp2:
                    temp1 = temp2 / dk
            elif dk > 0. and IM[nbd + k] >= 2:
                temp2 = M[u + k] - M[x + k]
                if temp2 <= 0.:
                    temp1 = 0.
                elif dk * alpha > temp2:
                    temp1 = temp2 / dk
            if temp1 < alpha:
                alpha = temp1
                ibd = i
    if alpha < 1.:
        dk = M[d + ibd]
        k = IM[ind + ibd]
        if dk > 0.:
            M[x + k] = M[u + k]
            M[d + ibd] = 0.
        elif dk < 0.:
            M[x + k] = M[l + k]
            M[d + ibd] = 0.
    for i in range(1, ns + 1):
        M[x + IM[ind + i]] += alpha * M[d + i]
    S.iword = 1 if alpha < 1. else 0
    return 0


def _dcsrch(S, f, g, ftol, gtol, xtol, stpmin, stpmax):
    """dcsrch with its ``static`` state in S (S.stp in/out, S.csave = task)."""
    task = S.csave
    stp = S.stp
    if task.startswith('START'):
        if stp < stpmin:
            task = 'ERROR: STP .LT. STPMIN'
        if stp > stpmax:
            task = 'ERROR: STP .GT. STPMAX'
        if g >= 0.:
            task = 'ERROR: INITIAL G .GE. ZERO'
        if ftol < 0.:
            task = 'ERROR: FTOL .LT. ZERO'
        if gtol < 0.:
            task = 'ERROR: GTOL .LT. ZERO'
        if xtol < 0.:
            task = 'ERROR: XTOL .LT. ZERO'
        if stpmin < 0.:
            task = 'ERROR: STPMIN .LT. ZERO'
        if stpmax < stpmin:
            task = 'ERROR: STPMAX .LT. STPMIN'
        if task.startswith('ERROR'):
            S.csave = task
            return
        S.brackt = False
        S.stage = 1
        S.finit = f
        S.ginit = g
        S.gtest = ftol * S.ginit
        S.width = stpmax - stpmin
        S.width1 = S.width / .5
        S.stx = 0.
        S.fx = S.finit
        S.gx = S.ginit
        S.sty = 0.
        S.fy = S.finit
        S.gy = S.ginit
        S.stmin = 0.
        S.stmax = stp + stp * 4.
        S.csave = 'FG'
        return
    ftest = S.finit + stp * S.gtest
    if S.stage == 1 and f <= ftest and g >= 0.:
        S.stage = 2
    if S.brackt and (stp <= S.stmin or stp >= S.stmax):
        task = 'WARNING: ROUNDING ERRORS PREVENT PROGRESS'
    if S.brackt and S.stmax - S.stmin <= xtol * S.stmax:
        task = 'WARNING: XTOL TEST SATISFIED'
    if stp == stpmax and f <= ftest and g <= S.gtest:
        task = 'WARNING: STP = STPMAX'
    if stp == stpmin and (f > ftest or g >= S.gtest):
        task = 'WARNING: STP = STPMIN'
    if f <= ftest and abs(g) <= gtol * (-S.ginit):
        task = 'CONVERGENCE'
    if task.startswith('WARN') or task.startswith('CONV'):
        S.csave = task
        return
    if S.stage == 1 and f <= S.fx and f > ftest:
        fm = f - stp * S.gtest
        fxm = S.fx - S.stx * S.gtest
        fym = S.fy - S.sty * S.gtest
        gm = g - S.gtest
        gxm = S.gx - S.gtest
        gym = S.gy - S.gtest
        (S.stx, fxm, gxm, S.sty, fym, gym, stp, S.brackt) = _dcstep(
            S.stx, fxm, gxm, S.sty, fym, gym, stp, fm, gm, S.brackt, S.stmin, S.stmax)
        S.fx = fxm + S.stx * S.gtest
        S.fy = fym + S.sty * S.gtest
        S.gx = gxm + S.gtest
        S.gy = gym + S.gtest
    else:
        (S.stx, S.fx, S.gx, S.sty, S.fy, S.gy, stp, S.brackt) = _dcstep(
            S.stx, S.fx, S.gx, S.sty, S.fy, S.gy, stp, f, g, S.brackt, S.stmin, S.stmax)
    if S.brackt:
        if abs(S.sty - S.stx) >= S.width1 * .66:
            stp = S.stx + (S.sty - S.stx) * .5
        S.width1 = S.width
        S.width = abs(S.sty - S.stx)
    if S.brackt:
        S.stmin = _cmin(S.stx, S.sty)
        S.stmax = _cmax(S.stx, S.sty)
    else:
        S.stmin = stp + (stp - S.stx) * 1.1
        S.stmax = stp + (stp - S.stx) * 4.
    if stp < stpmin:
        stp = stpmin
    if stp > stpmax:
        stp = stpmax
    if (S.brackt and (stp <= S.stmin or stp >= S.stmax)) or (S.brackt and (S.stmax - S.stmin <= xtol * S.stmax)):
        stp = S.stx
    S.stp = stp
    S.csave = 'FG'


def _dcstep(stx, fx, dx, sty, fy, dy, stp, fp, dp, brackt, stpmin, stpmax):
    """Returns (stx, fx, dx, sty, fy, dy, stp, brackt)."""
    sgnd = dp * (dx / abs(dx))
    if fp > fx:
        theta = (fx - fp) * 3. / (stp - stx) + dx + dp
        s = _cmax(_cmax(abs(theta), abs(dx)), abs(dp))
        d1 = theta / s
        gamm = s * math.sqrt(d1 * d1 - dx / s * (dp / s))
        if stp < stx:
            gamm = -gamm
        p = gamm - dx + theta
        q = gamm - dx + gamm + dp
        r = p / q
        stpc = stx + r * (stp - stx)
        stpq = stx + dx / ((fx - fp) / (stp - stx) + dx) / 2. * (stp - stx)
        if abs(stpc - stx) < abs(stpq - stx):
            stpf = stpc
        else:
            stpf = stpc + (stpq - stpc) / 2.
        brackt = True
    elif sgnd < 0.:
        theta = (fx - fp) * 3. / (stp - stx) + dx + dp
        s = _cmax(_cmax(abs(theta), abs(dx)), abs(dp))
        d1 = theta / s
        gamm = s * math.sqrt(d1 * d1 - dx / s * (dp / s))
        if stp > stx:
            gamm = -gamm
        p = gamm - dp + theta
        q = gamm - dp + gamm + dx
        r = p / q
        stpc = stp + r * (stx - stp)
        stpq = stp + dp / (dp - dx) * (stx - stp)
        if abs(stpc - stp) > abs(stpq - stp):
            stpf = stpc
        else:
            stpf = stpq
        brackt = True
    elif abs(dp) < abs(dx):
        theta = (fx - fp) * 3. / (stp - stx) + dx + dp
        s = _cmax(_cmax(abs(theta), abs(dx)), abs(dp))
        d1 = theta / s
        d1 = d1 * d1 - dx / s * (dp / s)
        gamm = 0. if d1 < 0 else s * math.sqrt(d1)
        if stp > stx:
            gamm = -gamm
        p = gamm - dp + theta
        q = gamm + (dx - dp) + gamm
        r = p / q
        if r < 0. and gamm != 0.:
            stpc = stp + r * (stx - stp)
        elif stp > stx:
            stpc = stpmax
        else:
            stpc = stpmin
        stpq = stp + dp / (dp - dx) * (stx - stp)
        if brackt:
            if abs(stpc - stp) < abs(stpq - stp):
                stpf = stpc
            else:
                stpf = stpq
            d1 = stp + (sty - stp) * .66
            if stp > stx:
                stpf = _cmin(d1, stpf)
            else:
                stpf = _cmax(d1, stpf)
        else:
            if abs(stpc - stp) > abs(stpq - stp):
                stpf = stpc
            else:
                stpf = stpq
            stpf = _cmin(stpmax, stpf)
            stpf = _cmax(stpmin, stpf)
    else:
        if brackt:
            theta = (fp - fy) * 3. / (sty - stp) + dy + dp
            s = _cmax(_cmax(abs(theta), abs(dy)), abs(dp))
            d1 = theta / s
            gamm = s * math.sqrt(d1 * d1 - dy / s * (dp / s))
            if stp > sty:
                gamm = -gamm
            p = gamm - dp + theta
            q = gamm - dp + gamm + dy
            r = p / q
            stpc = stp + r * (sty - stp)
            stpf = stpc
        elif stp > stx:
            stpf = stpmax
        else:
            stpf = stpmin
    if fp > fx:
        sty = stp
        fy = fp
        dy = dp
    else:
        if sgnd < 0.:
            sty = stx
            fy = fx
            dy = dx
        stx = stp
        fx = fp
        dx = dp
    stp = stpf
    return stx, fx, dx, sty, fy, dy, stp, brackt


def _reset_memory(S):
    S.info = 0
    S.col = 0
    S.head = 1
    S.theta = 1.
    S.iupdat = 0
    S.updatd = False


def _mainlb(n, m, M, IM, ox, ol, ou, onbd, og, factr, pgtol, ows, owy, osy, oss, owt, own, osnd, oz,
            or_, od, ot, owa, oindx, oiwhere, oindx2, S):
    """One reverse-communication call of mainlb (task in S.task)."""
    indx2 = oindx2 - 1
    iwhere = oiwhere - 1
    indx = oindx - 1
    t = ot - 1
    d = od - 1
    r = or_ - 1
    z = oz - 1
    g = og - 1
    nbd = onbd - 1
    u = ou - 1
    l = ol - 1
    x = ox - 1
    wa = owa - 1
    task = S.task
    if task.startswith('START'):
        S.epsmch = _DBL_EPSILON
        S.fold = 0.
        S.dnorm = 0.
        S.gd = 0.
        S.sbgnrm = 0.
        S.stp = 0.
        S.xstep = 0.
        S.stpmx = 0.
        S.gdold = 0.
        S.dtd = 0.
        S.col = 0
        S.head = 1
        S.theta = 1.
        S.iupdat = 0
        S.updatd = False
        S.iback = 0
        S.itail = 0
        S.ifun = 0
        S.iword = 0
        S.nact = 0
        S.ileave = 0
        S.nenter = 0
        S.iter = 0
        S.nfgv = 0
        S.nint = 0
        S.nintol = 0
        S.nskip = 0
        S.nfree = n
        S.tol = factr * S.epsmch
        S.info = 0
        task, S.info, _k = _errclb(n, m, factr, M, IM, l + 1, u + 1, nbd + 1, task)
        S.task = task
        if task.startswith('ERROR'):
            return
        _active(n, M, IM, l + 1, u + 1, nbd + 1, x + 1, iwhere + 1, S)
        S.task = 'FG_START'
        return
    if task.startswith('FG_LN'):
        label = 666
    elif task.startswith('NEW_X'):
        label = 777
    elif task.startswith('FG_ST'):
        label = 111
    else:                                          # STOP (not used by R's driver)
        return
    wrk = False
    while True:
        if label == 111:
            S.nfgv = 1
            S.sbgnrm = _projgr(n, M, IM, l + 1, u + 1, nbd + 1, x + 1, g + 1)
            if S.sbgnrm <= pgtol:
                S.task = 'CONVERGENCE: NORM OF PROJECTED GRADIENT <= PGTOL'
                return
            label = 222
        elif label == 222:
            S.iword = -1
            if not S.cnstnd and S.col > 0:
                _dcopy(n, M, x + 1, z + 1)
                wrk = S.updatd
                S.nint = 0
                label = 333
                continue
            S.nint, S.info = _cauchy(n, M, IM, x + 1, l + 1, u + 1, nbd + 1, g + 1, indx2 + 1, iwhere + 1,
                                     t + 1, d + 1, z + 1, m, owy, ows, osy, owt, S.theta, S.col, S.head,
                                     wa + 1, wa + (m << 1) + 1, wa + (m << 2) + 1, wa + m * 6 + 1, S,
                                     S.epsmch)
            if S.info != 0:
                _reset_memory(S)
                label = 222
                continue
            S.nintol += S.nint
            wrk = _freev(n, IM, indx + 1, indx2 + 1, iwhere + 1, S)
            S.nact = n - S.nfree
            label = 333
        elif label == 333:
            if S.nfree == 0 or S.col == 0:
                label = 555
                continue
            if wrk:
                S.info = _formk(n, S.nfree, M, IM, indx + 1, S.nenter, S.ileave, indx2 + 1, S.iupdat,
                                S.updatd, own, osnd, m, ows, owy, osy, S.theta, S.col, S.head)
            if S.info != 0:
                _reset_memory(S)
                label = 222
                continue
            S.info = _cmprlb(n, m, M, IM, x + 1, g + 1, ows, owy, osy, owt, z + 1, r + 1, wa + 1, indx + 1,
                             S.theta, S.col, S.head, S.nfree, S.cnstnd)
            if S.info == 0:
                S.info = _subsm(n, m, S.nfree, M, IM, indx + 1, l + 1, u + 1, nbd + 1, z + 1, r + 1, ows, owy,
                                S.theta, S.col, S.head, wa + 1, own, S)
            # L444
            if S.info != 0:
                _reset_memory(S)
                label = 222
                continue
            label = 555
        elif label == 555:
            for i in range(1, n + 1):
                M[d + i] = M[z + i] - M[x + i]
            label = 666
        elif label == 666:
            _lnsrlb(n, M, IM, l + 1, u + 1, nbd + 1, x + 1, g + 1, d + 1, r + 1, t + 1, z + 1, S)
            if S.info != 0 or S.iback >= 20:
                _dcopy(n, M, t + 1, x + 1)
                _dcopy(n, M, r + 1, g + 1)
                S.f = S.fold
                if S.col == 0:
                    if S.info == 0:
                        S.info = -9
                        S.nfgv -= 1
                        S.ifun -= 1
                        S.iback -= 1
                    S.task = 'ERROR: ABNORMAL_TERMINATION_IN_LNSRCH'
                    S.iter += 1
                    return
                if S.info == 0:
                    S.nfgv -= 1
                _reset_memory(S)
                S.task = 'RESTART_FROM_LNSRCH'
                label = 222
                continue
            elif S.task.startswith('FG_LN'):
                return
            S.iter += 1
            S.sbgnrm = _projgr(n, M, IM, l + 1, u + 1, nbd + 1, x + 1, g + 1)
            return
        elif label == 777:
            if S.sbgnrm <= pgtol:
                S.task = 'CONVERGENCE: NORM OF PROJECTED GRADIENT <= PGTOL'
                return
            ddum = _cmax(_cmax(abs(S.fold), abs(S.f)), 1.)
            if S.fold - S.f <= S.tol * ddum:
                S.task = 'CONVERGENCE: REL_REDUCTION_OF_F <= FACTR*EPSMCH'
                if S.iback >= 10:
                    S.info = -5
                return
            for i in range(1, n + 1):
                M[r + i] = M[g + i] - M[r + i]
            rr = _ddot(n, M, r + 1, r + 1)
            if S.stp == 1.:
                dr = S.gd - S.gdold
                ddum = -S.gdold
            else:
                dr = (S.gd - S.gdold) * S.stp
                _dscal(n, S.stp, M, d + 1)
                ddum = -S.gdold * S.stp
            if dr <= S.epsmch * ddum:
                S.nskip += 1
                S.updatd = False
                label = 222
                continue
            S.updatd = True
            S.iupdat += 1
            _matupd(n, m, M, ows, owy, osy, oss, d + 1, r + 1, S, rr, dr)
            S.info = _formt(m, M, owt, osy, oss, S.col, S.theta)
            if S.info != 0:
                _reset_memory(S)
            label = 222


def _lbfgsb(n, m, x0, lower, upper, nbd, fminfn, fmingr, factr, pgtol, maxit):
    """R ``lbfgsb()`` (src/appl/optim.c) with ``setulb``; returns (x, Fmin, fail, fncount, msg)."""
    if n == 0:
        return list(x0), fminfn(list(upper)), 0, 1, 'NOTHING TO DO'
    # memory layout: x | l | u | g | wa  (wa zeroed, as S_alloc does)
    nwa = 2 * m * n + 4 * n + 11 * m * m + 8 * m
    ox, ol, ou, og, owa0 = 0, n, 2 * n, 3 * n, 4 * n
    M = [float(v) for v in x0] + [float(v) for v in lower] + [float(v) for v in upper] + [0.0] * n + [0.0] * nwa
    IM = [int(v) for v in nbd] + [0] * (3 * n)
    onbd, oiwa = 0, n
    # setulb partition of wa (1-based C offsets lws ... lwa)
    lws = 1
    lwy = lws + m * n
    lsy = lwy + m * n
    lss = lsy + m * m
    lwt = lss + m * m
    lwn = lwt + m * m
    lsnd = lwn + (m * m << 2)
    lz = lsnd + (m * m << 2)
    lr = lz + n
    ld = lr + n
    lt = ld + n
    lwa = lt + n
    w = owa0 - 1                                   # wa[k] (1-based) = M[w + k]
    S = _State()
    S.task = 'START'
    S.f = 0.0
    fail = 0
    it = 0
    while True:
        _mainlb(n, m, M, IM, ox, ol, ou, onbd, og, factr, pgtol, w + lws, w + lwy, w + lsy, w + lss,
                w + lwt, w + lwn, w + lsnd, w + lz, w + lr, w + ld, w + lt, w + lwa, oiwa, oiwa + n,
                oiwa + 2 * n, S)
        task = S.task
        if task.startswith('FG'):
            xs = M[ox:ox + n]
            S.f = fminfn(xs)
            if not math.isfinite(S.f):
                raise FloatingPointError("L-BFGS-B needs finite values of 'fn'")
            gr = fmingr(xs)
            for i in range(n):
                M[og + i] = gr[i]
        elif task.startswith('NEW_X'):
            it += 1
            if it > maxit:
                fail = 1
                break
        elif task.startswith('WARN'):
            fail = 51
            break
        elif task.startswith('CONV'):
            break
        elif task.startswith('ERROR'):
            fail = 52
            break
        else:
            fail = 52
            break
    return M[ox:ox + n], S.f, fail, S.nfgv, task


def optim_lbfgsb(par, fn, lower, upper, ndeps=1e-3, maxit=100, lmm=5, factr=1e7, pgtol=0.0):
    """R ``optim(par, fn, method = "L-BFGS-B", lower, upper)`` with ``gr = NULL`` and default ``control``.

    ``fn`` takes a list of floats and returns a float.  ``fnscale = 1`` and ``parscale = 1`` (R divides
    and multiplies by them; both are exact).  Returns ``dict(par, value, counts, convergence, message)``.
    """
    npar = len(par)
    lo = [float(lower)] * npar if not hasattr(lower, '__len__') else [float(v) for v in lower]
    up = [float(upper)] * npar if not hasattr(upper, '__len__') else [float(v) for v in upper]
    nbd = []
    for i in range(npar):
        if not math.isfinite(lo[i]):
            nbd.append(0 if not math.isfinite(up[i]) else 3)
        else:
            nbd.append(1 if not math.isfinite(up[i]) else 2)
    eps_all = [float(ndeps)] * npar if not hasattr(ndeps, '__len__') else [float(v) for v in ndeps]

    def fminfn(p):
        for v in p:
            if not math.isfinite(v):
                raise FloatingPointError('non-finite value supplied by optim')
        return float(fn(list(p)))

    def fmingr(p):
        # stats/src/optim.c fmingr, numerical derivatives with usebounds = 1
        x = list(p)
        df = [0.0] * npar
        for i in range(npar):
            epsused = eps = eps_all[i]
            tmp = p[i] + eps
            if tmp > up[i]:
                tmp = up[i]
                epsused = tmp - p[i]
            x[i] = tmp
            val1 = float(fn(list(x)))
            tmp = p[i] - eps
            if tmp < lo[i]:
                tmp = lo[i]
                eps = p[i] - tmp
            x[i] = tmp
            val2 = float(fn(list(x)))
            df[i] = (val1 - val2) / (epsused + eps)
            if not math.isfinite(df[i]):
                raise FloatingPointError('non-finite finite-difference value [%d]' % (i + 1))
            x[i] = p[i]
        return df

    xs, fmin, fail, nfgv, msg = _lbfgsb(npar, lmm, [float(v) for v in par], lo, up, nbd, fminfn, fmingr,
                                        factr, pgtol, maxit)
    return dict(par=xs, value=fmin, counts=(nfgv, nfgv), convergence=fail, message=msg)
