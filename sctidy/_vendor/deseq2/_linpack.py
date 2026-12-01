"""LINPACK ``dqrdc2``/``dqrsl`` as R 4.6.2 runs them in the DESeq2 oracle build (private).

R's ``qr()`` (``LAPACK = FALSE``), ``qr.Q``/``qr.qy`` (``dqrqy`` -> ``dqrsl`` job 10000) and ``qr.R`` are
used by DESeq2's ``linearModelMu`` and by the initial coefficients of ``fitNbinomGLMs``.  Literal ports of
``src/appl/dqrdc2.f`` and the ``qy`` branch of ``src/appl/dqrsl.f``; the level-1 BLAS calls follow the
operation order of the OpenBLAS 0.3.34 kernels the oracle R links (``ddot``/``daxpy`` from
:mod:`._blas`; ``dnrm2`` is the x87 kernel, called through :func:`._blas.dnrm2`; ``dscal`` is an
elementwise product).

Licence: R is GPL (>= 2); see ``NOTICE``.
"""
import math

import numpy as np

from ._blas import ddot_seq, dnrm2 as _dnrm2, fma

__all__ = ['dqrdc2', 'qr_qy', 'qr_q', 'qr_r']


def _daxpy(a, x, y):
    for i in range(len(y)):
        y[i] = fma(a, x[i], y[i])


def dqrdc2(x, tol=1e-7):
    """``qr(x)``: returns ``(qr, rank, qraux, pivot)`` (``pivot`` 1-based) as LINPACK ``dqrdc2``."""
    x = np.array(x, dtype=float, copy=True)
    n, p = x.shape
    qraux = np.zeros(p)
    work = np.zeros((p, 2))
    jpvt = list(range(1, p + 1))
    if n > 0:
        for j in range(p):
            qraux[j] = _dnrm2(x[:, j])
            work[j, 0] = qraux[j]
            work[j, 1] = qraux[j]
            if work[j, 1] == 0.0:
                work[j, 1] = 1.0
    lup = min(n, p)
    k = p + 1
    for l in range(1, lup + 1):
        L = l - 1
        while not (l >= k or qraux[L] >= work[L, 1] * tol):
            col = x[:, L].copy()
            x[:, L:p - 1] = x[:, L + 1:p]
            x[:, p - 1] = col
            i, t, tt, ttt = jpvt[L], qraux[L], work[L, 0], work[L, 1]
            jpvt[L:p - 1] = jpvt[L + 1:p]
            qraux[L:p - 1] = qraux[L + 1:p].copy()
            work[L:p - 1, :] = work[L + 1:p, :].copy()
            jpvt[p - 1], qraux[p - 1], work[p - 1, 0], work[p - 1, 1] = i, t, tt, ttt
            k -= 1
        if l != n:
            nrmxl = _dnrm2(x[L:, L])
            if nrmxl != 0.0:
                if x[L, L] != 0.0:
                    nrmxl = math.copysign(abs(nrmxl), x[L, L])
                sc = 1.0 / nrmxl
                for i in range(L, n):
                    x[i, L] = sc * x[i, L]
                x[L, L] = 1.0 + x[L, L]
                for j in range(l + 1, p + 1):
                    J = j - 1
                    t = -ddot_seq(list(x[L:, L]), list(x[L:, J])) / x[L, L]
                    colj = list(x[L:, J])
                    _daxpy(t, list(x[L:, L]), colj)
                    x[L:, J] = colj
                    if qraux[J] != 0.0:
                        r = abs(x[L, J]) / qraux[J]
                        tt = 1.0 - r * r
                        tt = max(tt, 0.0)
                        t = tt
                        if abs(t) >= 1e-6:
                            qraux[J] = qraux[J] * math.sqrt(t)
                        else:
                            qraux[J] = _dnrm2(x[l:, J])
                            work[J, 0] = qraux[J]
                qraux[L] = x[L, L]
                x[L, L] = -nrmxl
    k = min(k - 1, n)
    return x, k, qraux, np.array(jpvt)


def qr_qy(qr, qraux, k, y):
    """``qr.qy(qr, y)`` (``dqrsl`` job 10000 per column of ``y``)."""
    qr = np.array(qr, dtype=float, copy=True)
    n = qr.shape[0]
    y = np.array(y, dtype=float, copy=True)
    if y.ndim == 1:
        y = y[:, None]
    ju = min(k, n - 1)
    for c in range(y.shape[1]):
        qy = list(y[:, c])
        if ju == 0:
            y[:, c] = qy
            continue
        for jj in range(1, ju + 1):
            j = ju - jj + 1
            J = j - 1
            if qraux[J] == 0.0:
                continue
            temp = qr[J, J]
            qr[J, J] = qraux[J]
            xj = list(qr[J:, J])
            t = -ddot_seq(xj, qy[J:]) / qr[J, J]
            seg = qy[J:]
            _daxpy(t, xj, seg)
            qy[J:] = seg
            qr[J, J] = temp
        y[:, c] = qy
    return y


def qr_q(qr, qraux, k):
    """``qr.Q(qr)`` (``qr.qy`` of ``diag(1, n, min(n, p))``)."""
    n, p = qr.shape
    return qr_qy(qr, qraux, k, np.eye(n, min(n, p)))


def qr_r(qr):
    """``qr.R(qr)``."""
    n, p = qr.shape
    return np.triu(qr[:min(n, p), :])
