"""Per-gene kernels of the DESeq2 1.54.0 port (private): ``src/DESeq2.cpp`` and the BLAS calls around it.

Literal ports of ``log_posterior``, ``dlog_posterior``, ``fitDisp``, ``fitDispGrid`` and ``fitBeta``
(DESeq2.cpp 31-109, 164-279, 283-466, 469-511) with the operation order of the compiled code on the oracle
build (``-march=nocona``: no contraction into fused multiply-adds; Rcpp sugar ``sum`` is a sequential
double sum):

* Rcpp sugar ``lgamma``/``digamma`` call R ``lgammafn``/``digamma`` (nmath, ported in
  :mod:`sctidy._kernels.glmgampoi_overdisp`).  In the inlined weight vectors ``pow(v, -1)`` is folded to ``1.0 / v``;
  the out-of-line Rcpp sugar sums and ``pow(v, -2)`` call the C library ``pow`` (checked in the disassembly of
  the installed ``DESeq2.so``); ``R_pow_di`` is R's repeated squaring.
* Armadillo 15.8 ``x.t() * (x.each_col() % w)`` (``x`` not square, ``p >= 2``) calls BLAS
  ``dgemm('T', 'N')``; OpenBLAS 0.3.34 (SkylakeX kernels) forms each entry as a fused multiply-add chain
  over the samples starting at 0 (measured; exact model for <= 31 samples).  ``det``/``inv`` of 2 x 2 and
  3 x 3 matrices use Armadillo's closed forms (``op_det::apply_tiny_*``, ``op_inv_gen_full::apply_tiny_*``)
  when the determinant lies in ``(eps, 1/eps)``.  Otherwise a diagonal matrix is inverted elementwise and
  LAPACK ``dgetrf``/``dgetri`` (``det``: ``dgetrf``) run unblocked for n <= 9 (``getf2``/``getri`` below, as
  LAPACK 3.12 with the OpenBLAS level-1/2 kernels); larger matrices fall back to ``numpy.linalg.inv``
  (blocked OpenBLAS ``getrf``, not modelled).  ``trace(A * B)`` follows ``fn_trace.hpp`` (two interleaved
  accumulators).  Products of two square matrices of size <= 4 use ``gemm_emul_tinysq`` (plain
  left-to-right sums); larger ones BLAS ``dgemm`` (fused multiply-add chains).
* ``x * beta`` is BLAS ``dgemv('N')``: for 2 columns rows in complete blocks of four give
  ``fma(x0, b0, x1 * b1)``; for 3 columns ``fma(x0, b0, x1 * b1) + x2 * b2`` in complete blocks; for four
  or more columns (and at least four rows) :func:`gemv_n_acc` with ``y = 0``; otherwise (and for the
  remaining rows) a fused multiply-add chain from 0 (measured on the OpenBLAS 0.3.34 SkylakeX ``dgemv_n``
  kernels: bitwise for m <= 60, p <= 12).  ``dgemv('T')`` (``gemv_t``) follows
  the OpenBLAS ``dgemv_t_4.c`` driver exactly: 4-column blocks with the 4 x 4 fused kernel (four lanes,
  ``(l0 + l2) + (l1 + l3)``, then ``y + k``), a 2-column remainder with the SSE2 4 x 2 kernel and a 1-column
  remainder with the 4 x 1 kernel (then ``fma(k, 1, y)``), and the 1-3 trailing rows in scalar code;
  Armadillo ``c.t() * beta`` is ``op_dot::direct_dot_generic`` (even/odd accumulators).
* ``qr_econ`` is Armadillo's ``qr_econ``: LAPACK 3.12 ``dgeqr2`` + ``dorg2r`` (unblocked for these sizes)
  with ``dlarfg`` (``dnrm2`` is the OpenBLAS kernel itself, called through SciPy's ``cython_blas``, which
  gives the same bits as R's library on the oracle machine; ``dlapy2``), and ``dlarf1f`` (``gemv_t`` above,
  then ``dger`` as ``fma(-tau * w[j], v[i], c[i, j])``).  ``solve(beta, r, gamma)`` with an upper-triangular
  ``r`` is LAPACK ``dtrtrs``: column-oriented back substitution ``b[k] /= r[k, k]; b[i] = fma(-b[k], r[i, k],
  b[i])`` (measured on OpenBLAS 0.3.34).
* numba rewrites ``math.pow(v, -1.0)`` into a division; where the C++ calls the C library ``pow`` the numba
  build passes a ctypes ``pow`` (``c_pow``) instead.

The kernels are built from one source either as plain Python or with ``numba.njit`` (see :func:`build`).
Licences: DESeq2 is LGPL (>= 3).
"""
import math

import numpy as np

_EPS = 2.220446049250313e-16


def build(jit, fma, lgammafn, digamma, dnbinom_mu_log, c_pow, c_dnrm2):
    """Return a dict of kernels compiled with ``jit`` (identity or ``numba.njit``); ``c_dnrm2`` is the
    ctypes BLAS ``dnrm2`` (:data:`._blas.C_DNRM2`)."""
    eps = _EPS
    inv_eps = 1.0 / _EPS

    @jit
    def r_pow_di(x, n):
        xn = 1.0
        if x != x:
            return x
        if n != 0:
            if not (abs(x) <= 1.7976931348623157e308):
                return c_pow(x, float(n))
            neg = n < 0
            if neg:
                n = -n
            while True:
                if n & 1:
                    xn *= x
                n >>= 1
                if n:
                    x *= x
                else:
                    break
            if neg:
                xn = 1. / xn
        return xn

    @jit
    def f01(a, x, lo, hi, r, has_r):
        n = hi - lo
        if n == 0:
            return r
        if n == 1:
            if has_r:
                return fma(a[lo], x[lo], r)
            return a[lo] * x[lo]
        t = fma(a[lo], x[lo], a[lo + 1] * x[lo + 1])
        for i in range(lo + 2, hi):
            t = fma(a[i], x[i], t)
        if has_r:
            return r + t
        return t

    @jit
    def _gemv_t_col(a, j, x, nb, kind):
        # dgemv_t kernels of OpenBLAS 0.3.34 (kernel/x86_64/dgemv_t_4.c, SkylakeX build) for column j over
        # the first nb rows (a multiple of 4): kind 4 = dgemv_kernel_4x4 (AVX2 FMA, lane i % 4, reduced
        # (l0 + l2) + (l1 + l3)); kind 2 = dgemv_kernel_4x2 (SSE2 multiply then add, lane i % 2, l0 + l1);
        # kind 1 = dgemv_kernel_4x1 (SSE2, rows 4g, 4g+1 and 4g+2, 4g+3 in two 2-lane accumulators u and
        # v, reduced (u0 + v0) + (u1 + v1)).
        if kind == 4:
            l0 = 0.0
            l1 = 0.0
            l2 = 0.0
            l3 = 0.0
            for i in range(0, nb, 4):
                l0 = fma(a[i, j], x[i], l0)
                l1 = fma(a[i + 1, j], x[i + 1], l1)
                l2 = fma(a[i + 2, j], x[i + 2], l2)
                l3 = fma(a[i + 3, j], x[i + 3], l3)
            return (l0 + l2) + (l1 + l3)
        if kind == 2:
            l0 = 0.0
            l1 = 0.0
            for i in range(0, nb, 2):
                l0 = l0 + a[i, j] * x[i]
                l1 = l1 + a[i + 1, j] * x[i + 1]
            return l0 + l1
        u0 = 0.0
        u1 = 0.0
        v0 = 0.0
        v1 = 0.0
        for i in range(0, nb, 4):
            u0 = u0 + a[i, j] * x[i]
            u1 = u1 + a[i + 1, j] * x[i + 1]
            v0 = v0 + a[i + 2, j] * x[i + 2]
            v1 = v1 + a[i + 3, j] * x[i + 3]
        return (u0 + v0) + (u1 + v1)

    @jit
    def gemv_t(a, x):
        """BLAS ``dgemv('T', m, n, 1, a, lda, x, 1, 0, y, 1)``: ``y = t(a) x`` (OpenBLAS 0.3.34
        ``dgemv_t`` driver, SkylakeX build; bitwise against the oracle library for m <= 40, n <= 9).

        Rows ``m - m % 4`` go through the kernels: columns in blocks of four through the 4x4 kernel, then
        a pair through the 4x2 kernel, then one column through the 4x1 kernel; each kernel result is added
        to the zeroed ``y``.  The last ``m % 4`` rows are added per column as compiled from the C source
        (GCC contraction): ``y + fma(a0, x0, a1 * x1)`` for two rows, ``y + fma(a2, x2, fma(a0, x0,
        a1 * x1))`` for three and ``fma(a0, x0, y)`` for one."""
        m, n = a.shape
        y = np.zeros(n)
        m3 = m & 3
        nb = m - m3
        if nb > 0:
            n4 = n & -4
            for j in range(n4):
                y[j] = y[j] + _gemv_t_col(a, j, x, nb, 4)
            j = n4
            if (n & 2) != 0:
                y[j] = fma(_gemv_t_col(a, j, x, nb, 2), 1.0, y[j])
                y[j + 1] = fma(_gemv_t_col(a, j + 1, x, nb, 2), 1.0, y[j + 1])
                j += 2
            if (n & 1) != 0:
                y[j] = fma(_gemv_t_col(a, j, x, nb, 1), 1.0, y[j])
        if m3 > 0:
            t = nb
            for j in range(n):
                if m3 == 3:
                    y[j] = y[j] + fma(a[t + 2, j], x[t + 2], fma(a[t, j], x[t], a[t + 1, j] * x[t + 1]))
                elif m3 == 2:
                    y[j] = y[j] + fma(a[t, j], x[t], a[t + 1, j] * x[t + 1])
                else:
                    y[j] = fma(a[t, j], x[t], y[j])
        return y

    @jit
    def dot_t(a, x):
        """One column of BLAS ``dgemv('T')`` (:func:`gemv_t` with a single column)."""
        return gemv_t(a.reshape((a.shape[0], 1)), x)[0]

    @jit
    def nrm2(x):
        xc = np.ascontiguousarray(x)
        nn = np.empty(1, np.int32)
        nn[0] = xc.shape[0]
        inc = np.ones(1, np.int32)
        return c_dnrm2(nn.ctypes.data, xc.ctypes.data, inc.ctypes.data)

    @jit
    def dlapy2(x, y):
        # LAPACK 3.12 dlapy2 (finite arguments)
        xa = abs(x)
        ya = abs(y)
        w = max(xa, ya)
        z = min(xa, ya)
        if z == 0.0 or w > 1.7976931348623157e308:
            return w
        q = z / w
        return w * math.sqrt(1.0 + q * q)

    @jit
    def dlarfg(a, i, c):
        """LAPACK ``dlarfg(m - i, a[i, c], a[i + 1:, c], 1, tau)`` in place; returns ``tau``."""
        m = a.shape[0]
        if m - i <= 1:
            return 0.0
        alpha = a[i, c]
        xnorm = nrm2(a[i + 1:, c])
        if xnorm == 0.0:
            return 0.0
        beta = -math.copysign(dlapy2(alpha, xnorm), alpha)
        safmin = 2.2250738585072014e-308 / 1.1102230246251565e-16
        knt = 0
        if abs(beta) < safmin:
            rsafmn = 1.0 / safmin
            while True:
                knt += 1
                for r in range(i + 1, m):
                    a[r, c] = a[r, c] * rsafmn
                beta = beta * rsafmn
                alpha = alpha * rsafmn
                if not (abs(beta) < safmin and knt < 20):
                    break
            xnorm = nrm2(a[i + 1:, c])
            beta = -math.copysign(dlapy2(alpha, xnorm), alpha)
        tau = (beta - alpha) / beta
        sc = 1.0 / (alpha - beta)
        for r in range(i + 1, m):
            a[r, c] = a[r, c] * sc
        for _ in range(knt):
            beta = beta * safmin
        a[i, c] = beta
        return tau

    @jit
    def dlarf1f_left(a, i, tau):
        """LAPACK 3.12 ``dlarf1f('Left', m - i, n - i - 1, a[i:, i], 1, tau, a[i:, i + 1:], lda, work)``
        (``v[0] = 1`` implicit)."""
        m, n = a.shape
        if tau == 0.0:
            return
        lastv = m - i
        while lastv > 1 and a[i + lastv - 1, i] == 0.0:
            lastv -= 1
        lastc = n - i - 1                           # iladlc
        while lastc > 0:
            nz = False
            for r in range(i, i + lastv):
                if a[r, i + lastc] != 0.0:
                    nz = True
                    break
            if nz:
                break
            lastc -= 1
        if lastc == 0:
            return
        c0 = i + 1
        if lastv == 1:
            for j in range(lastc):
                a[i, c0 + j] = a[i, c0 + j] * (1.0 - tau)
            return
        w = gemv_t(a[i + 1:i + lastv, c0:c0 + lastc], a[i + 1:i + lastv, i])
        for j in range(lastc):                      # daxpy(lastc, 1, C(1, :), ldc, w, 1)
            w[j] = fma(1.0, a[i, c0 + j], w[j])
        for j in range(lastc):                      # daxpy(lastc, -tau, w, 1, C(1, :), ldc)
            a[i, c0 + j] = fma(-tau, w[j], a[i, c0 + j])
        for j in range(lastc):                      # dger: column-wise daxpy with -tau * w[j]
            y0 = -tau * w[j]
            for r in range(1, lastv):
                a[i + r, c0 + j] = fma(y0, a[i + r, i], a[i + r, c0 + j])

    @jit
    def qr_econ(b):
        """Armadillo ``qr_econ(q, r, b)`` for ``m > n``: LAPACK ``dgeqrf`` (unblocked ``dgeqr2`` for
        ``n < 32``) then ``dorgqr`` (``dorg2r``), LAPACK 3.12 with ``dlarf1f``, BLAS as in the oracle's
        OpenBLAS 0.3.34 (bitwise against it on 1,272 random and ridge-augmented matrices, m <= 39,
        n <= 6)."""
        a = b.copy()
        m, n = a.shape
        k = min(m, n)
        tau = np.zeros(k)
        for i in range(k):
            tau[i] = dlarfg(a, i, i)
            if i < n - 1:
                dlarf1f_left(a, i, tau[i])
        r = np.zeros((n, n))
        for i in range(n):
            for j in range(i, n):
                r[i, j] = a[i, j]
        for i in range(k - 1, -1, -1):
            if i < n - 1:
                dlarf1f_left(a, i, tau[i])
            if i < m - 1:
                for rr in range(i + 1, m):
                    a[rr, i] = a[rr, i] * (-tau[i])
            a[i, i] = 1.0 - tau[i]
            for rr in range(i):
                a[rr, i] = 0.0
        return a, r

    @jit
    def arma_dot(a, b):
        """Armadillo ``op_dot::direct_dot_generic`` (<= 32 elements): even/odd accumulators."""
        n = a.shape[0]
        if n > 32:
            return dot_t(a, b)
        v1 = 0.0
        v2 = 0.0
        i = 0
        j = 1
        while j < n:
            v1 += a[i] * b[i]
            v2 += a[j] * b[j]
            i += 2
            j += 2
        if i < n:
            v1 += a[i] * b[i]
        return v1 + v2

    @jit
    def xtwx(x, w):
        """Armadillo ``x.t() * (x.each_col() % w)``."""
        m, p = x.shape
        b = np.empty((p, p))
        if p == 1:                                   # gemv('T', m, 1)
            xw = np.empty(m)
            for i in range(m):
                xw[i] = x[i, 0] * w[i]
            b[0, 0] = dot_t(xw, x[:, 0])
            return b
        if m == p and p <= 4:                        # gemm_emul_tinysq (x square)
            for k in range(p):
                for j in range(p):
                    acc = x[0, j] * (x[0, k] * w[0])
                    for i in range(1, m):
                        acc = acc + x[i, j] * (x[i, k] * w[i])
                    b[j, k] = acc
            return b
        for k in range(p):
            for j in range(p):
                s = 0.0
                for i in range(m):
                    s = fma(x[i, j], x[i, k] * w[i], s)
                b[j, k] = s
        return b

    @jit
    def gemm_sq(a, b):
        """Armadillo product of two p x p matrices (tiny square or BLAS dgemm('N', 'N'))."""
        p = a.shape[0]
        out = np.empty((p, p))
        if p <= 4:
            for k in range(p):
                for r in range(p):
                    acc = a[r, 0] * b[0, k]
                    for c in range(1, p):
                        acc = acc + a[r, c] * b[c, k]
                    out[r, k] = acc
            return out
        for k in range(p):
            for r in range(p):
                s = 0.0
                for c in range(p):
                    s = fma(a[r, c], b[c, k], s)
                out[r, k] = s
        return out

    @jit
    def gemv_n_acc(a, x, y, alpha):
        """BLAS ``dgemv('N')`` ``y += alpha * a x`` for ``alpha = +-1`` with ``lda`` > the row count of the
        tail rows (OpenBLAS 0.3.34 SkylakeX ``dgemv_n``, measured exact): rows in complete blocks of four add
        each 4-column kernel ``fma(a3, x3, fma(a2, x2, fma(a0, x0, a1 * x1)))``, then a 2-column kernel
        ``fma(a0, x0, a1 * x1)`` and a single product to ``y`` one after the other; the remaining rows form a
        fused multiply-add chain from 0 and add it with ``fma(alpha, t, y)``."""
        m, n = a.shape
        out = y.copy()
        m4 = m - (m % 4)
        for i in range(m):
            if i < m4:
                v = out[i]
                j = 0
                while n - j >= 4:
                    t = fma(a[i, j + 3], x[j + 3], fma(a[i, j + 2], x[j + 2], fma(a[i, j], x[j], a[i, j + 1] * x[j + 1])))
                    v = v + alpha * t
                    j += 4
                if n - j >= 2:
                    v = v + alpha * fma(a[i, j], x[j], a[i, j + 1] * x[j + 1])
                    j += 2
                if n - j == 1:
                    v = v + alpha * (a[i, j] * x[j])
                out[i] = v
            else:
                t = 0.0
                for j in range(n):
                    t = fma(a[i, j], x[j], t)
                out[i] = fma(alpha, t, out[i])
        return out

    @jit
    def dot_strided(x, y):
        """BLAS ``ddot`` with a non-unit stride (OpenBLAS 0.3.34, measured exact)."""
        n = x.shape[0]
        if n < 4:
            s = 0.0
            for i in range(n):
                s = fma(x[i], y[i], s)
            return s
        t1 = 0.0
        t2 = 0.0
        i = 0
        n1 = n - (n % 4)
        while i < n1:
            t1 = t1 + fma(x[i], y[i], x[i + 2] * y[i + 2])
            t2 = t2 + fma(x[i + 1], y[i + 1], x[i + 3] * y[i + 3])
            i += 4
        while i < n:
            t1 = fma(x[i], y[i], t1)
            i += 1
        return t1 + t2

    @jit
    def getf2(b):
        """LAPACK ``dgetrf`` as OpenBLAS 0.3.34 runs it for n <= 9 (``getf2``: left-looking, measured exact)."""
        a = b.copy()
        n = a.shape[0]
        ipiv = np.zeros(n, dtype=np.int64)
        info = 0
        for j in range(n):
            for i in range(j):
                jp = ipiv[i]
                if jp != i:
                    t = a[i, j]
                    a[i, j] = a[jp, j]
                    a[jp, j] = t
            for i in range(1, j):
                a[i, j] = a[i, j] - dot_strided(a[i, :i].copy(), a[:i, j].copy())
            if j > 0:
                a[j:, j] = gemv_n_acc(a[j:, :j].copy(), a[:j, j].copy(), a[j:, j].copy(), -1.0)
            jp = j
            big = abs(a[j, j])
            for i in range(j + 1, n):
                if abs(a[i, j]) > big:
                    big = abs(a[i, j])
                    jp = i
            ipiv[j] = jp
            t = a[jp, j]
            if t != 0.0:
                t = 1.0 / t
                if jp != j:
                    for k in range(j + 1):
                        u = a[j, k]
                        a[j, k] = a[jp, k]
                        a[jp, k] = u
                for i in range(j + 1, n):
                    a[i, j] = t * a[i, j]
            elif info == 0:
                info = j + 1
        return a, ipiv, info

    @jit
    def getri(lu, ipiv):
        """LAPACK ``dgetri`` (unblocked) with OpenBLAS ``dtrtri`` (``trti2``/``trmv``) and ``dgemv``."""
        a = lu.copy()
        n = a.shape[0]
        for j in range(n):
            ajj = 1.0 / a[j, j]
            a[j, j] = ajj
            for i in range(j):
                if i > 0:
                    bi = a[i, j]
                    for k in range(i):
                        a[k, j] = fma(bi, a[k, i], a[k, j])
                a[i, j] = a[i, j] * a[i, i]
            for k in range(j):
                a[k, j] = a[k, j] * (-ajj)
        work = np.zeros(n)
        for j in range(n - 1, -1, -1):
            for i in range(j + 1, n):
                work[i] = a[i, j]
                a[i, j] = 0.0
            if j < n - 1:
                a[:, j] = gemv_n_acc(a[:, j + 1:].copy(), work[j + 1:].copy(), a[:, j].copy(), -1.0)
        for j in range(n - 2, -1, -1):
            jp = ipiv[j]
            if jp != j:
                for i in range(n):
                    t = a[i, j]
                    a[i, j] = a[i, jp]
                    a[i, jp] = t
        return a

    @jit
    def is_diag(b):
        n = b.shape[0]
        for j in range(n):
            for i in range(n):
                if i != j and b[i, j] != 0.0:
                    return False
        return True

    @jit
    def det_lapack(b):
        """Armadillo ``det`` beyond the closed forms: diagonal product, else LAPACK ``dgetrf``."""
        n = b.shape[0]
        if is_diag(b):
            val = 1.0
            for i in range(n):
                val *= b[i, i]
            return val
        if n <= 9:
            a, ipiv, info = getf2(b)
            val = a[0, 0]
            for i in range(1, n):
                val *= a[i, i]
            neg = False
            for i in range(n):
                if ipiv[i] != i:
                    neg = not neg
            return -val if neg else val
        return np.linalg.det(b)            # blocked OpenBLAS getrf (n > 9): not modelled

    @jit
    def arma_det(b):
        n = b.shape[0]
        if n == 1:
            return b[0, 0]
        if n <= 3:
            if n == 2:
                v = b[0, 0] * b[1, 1] - b[0, 1] * b[1, 0]
            else:
                v1 = b[0, 0] * (b[2, 2] * b[1, 1] - b[2, 1] * b[1, 2])
                v2 = b[1, 0] * (b[2, 2] * b[0, 1] - b[2, 1] * b[0, 2])
                v3 = b[2, 0] * (b[1, 2] * b[0, 1] - b[1, 1] * b[0, 2])
                v = v1 - v2 + v3
            if abs(v) > eps and abs(v) < inv_eps:
                return v
        return det_lapack(b)

    @jit
    def arma_inv(b):
        n = b.shape[0]
        out = np.empty((n, n))
        if n == 1:
            out[0, 0] = 1.0 / b[0, 0]
            return out
        if n == 2:
            a_, b_, c_, d_ = b[0, 0], b[0, 1], b[1, 0], b[1, 1]
            det = a_ * d_ - b_ * c_
            ad = abs(det)
            if not (ad < eps or ad > inv_eps or det != det):
                out[0, 0] = d_ / det
                out[0, 1] = -b_ / det
                out[1, 0] = -c_ / det
                out[1, 1] = a_ / det
                return out
        elif n == 3:
            det = arma_det_tiny3(b)
            ad = abs(det)
            if not (ad < eps or ad > inv_eps or det != det):
                X = b
                out[0, 0] = (X[2, 2] * X[1, 1] - X[2, 1] * X[1, 2]) / det
                out[1, 0] = -(X[2, 2] * X[1, 0] - X[2, 0] * X[1, 2]) / det
                out[2, 0] = (X[2, 1] * X[1, 0] - X[2, 0] * X[1, 1]) / det
                out[0, 1] = -(X[2, 2] * X[0, 1] - X[2, 1] * X[0, 2]) / det
                out[1, 1] = (X[2, 2] * X[0, 0] - X[2, 0] * X[0, 2]) / det
                out[2, 1] = -(X[2, 1] * X[0, 0] - X[2, 0] * X[0, 1]) / det
                out[0, 2] = (X[1, 2] * X[0, 1] - X[1, 1] * X[0, 2]) / det
                out[1, 2] = -(X[1, 2] * X[0, 0] - X[1, 0] * X[0, 2]) / det
                out[2, 2] = (X[1, 1] * X[0, 0] - X[1, 0] * X[0, 1]) / det
                check = X[0, 0] * out[0, 0] + X[0, 1] * out[1, 0] + X[0, 2] * out[2, 0]
                if abs(1.0 - check) < 1e-10:
                    return out
        if is_diag(b):
            for i in range(n):
                for j in range(n):
                    out[i, j] = 0.0
                out[i, i] = 1.0 / b[i, i]
            return out
        if n <= 9:
            a, ipiv, info = getf2(b)
            return getri(a, ipiv)
        return np.linalg.inv(b)            # blocked OpenBLAS getrf (n > 9): not modelled

    @jit
    def arma_det_tiny3(b):
        v1 = b[0, 0] * (b[2, 2] * b[1, 1] - b[2, 1] * b[1, 2])
        v2 = b[1, 0] * (b[2, 2] * b[0, 1] - b[2, 1] * b[0, 2])
        v3 = b[2, 0] * (b[1, 2] * b[0, 1] - b[1, 1] * b[0, 2])
        return v1 - v2 + v3

    @jit
    def trace_ab(a, b):
        """Armadillo ``trace(A * B)`` for non-transposed A, B (fn_trace.hpp)."""
        ar, ac = a.shape
        n = min(ar, b.shape[1])
        acc1 = 0.0
        acc2 = 0.0
        for k in range(n):
            j = 1
            while j < ac:
                i = j - 1
                acc1 += a[k, i] * b[i, k]
                acc2 += a[k, j] * b[j, k]
                j += 2
            i = j - 1
            if i < ac:
                acc1 += a[k, i] * b[i, k]
        return acc1 + acc2

    @jit
    def dgemv_n(x, beta):
        """BLAS ``dgemv('N')`` of an m x p matrix and a p-vector (see module docstring)."""
        m, p = x.shape
        if p >= 4 and m >= 4:
            return gemv_n_acc(x, beta, np.zeros(m), 1.0)
        out = np.empty(m)
        full = m - (m % 4) if m >= 4 else 0
        for i in range(m):
            if p == 2 and i < full:
                out[i] = fma(x[i, 0], beta[0], x[i, 1] * beta[1])
            elif p == 3 and i < full:
                out[i] = fma(x[i, 0], beta[0], x[i, 1] * beta[1]) + x[i, 2] * beta[2]
            else:
                s = 0.0
                for k in range(p):
                    s = fma(x[i, k], beta[k], s)
                out[i] = s
        return out

    @jit
    def log_posterior(log_alpha, y, mu, x, prior_mean, prior_sigmasq, use_prior, use_cr):
        alpha = math.exp(log_alpha)
        if use_cr:
            m = mu.shape[0]
            w = np.empty(m)
            for i in range(m):
                w[i] = 1.0 / (1.0 / mu[i] + alpha)
            cr_term = -0.5 * math.log(arma_det(xtwx(x, w)))
        else:
            cr_term = 0.0
        a1 = r_pow_di(alpha, -1)
        ll = 0.0
        for i in range(y.shape[0]):
            ll += ((lgammafn(y[i] + a1) - lgammafn(a1)) - y[i] * math.log(mu[i] + a1)) \
                - a1 * math.log(1.0 + mu[i] * alpha)
        if use_prior:
            prior = -0.5 * r_pow_di(log_alpha - prior_mean, 2) / prior_sigmasq
        else:
            prior = 0.0
        return ll + prior + cr_term

    @jit
    def dlog_posterior(log_alpha, y, mu, x, prior_mean, prior_sigmasq, use_prior, use_cr):
        alpha = math.exp(log_alpha)
        if use_cr:
            m = mu.shape[0]
            w = np.empty(m)
            dw = np.empty(m)
            for i in range(m):
                t = 1.0 / mu[i] + alpha
                w[i] = 1.0 / t
                dw[i] = -1.0 * c_pow(t, -2.0)
            b = xtwx(x, w)
            db = xtwx(x, dw)
            ddetb = arma_det(b) * trace_ab(arma_inv(b), db)
            cr_term = -0.5 * ddetb / arma_det(b)
        else:
            cr_term = 0.0
        a1 = r_pow_di(alpha, -1)
        a2 = r_pow_di(alpha, -2)
        dg = digamma(a1)
        s = 0.0
        for i in range(y.shape[0]):
            ma = mu[i] * alpha
            s += (((math.log(1.0 + ma) + dg) - ma * c_pow(1.0 + ma, -1.0)) - digamma(y[i] + a1)) \
                + y[i] * c_pow(mu[i] + a1, -1.0)
        ll = a2 * s
        if use_prior:
            prior = -1.0 * (log_alpha - prior_mean) / prior_sigmasq
        else:
            prior = 0.0
        return (ll + cr_term) * alpha + prior

    @jit
    def fit_disp(Y, x, MU, log_alpha0, prior_mean, prior_sigmasq, min_log_alpha, kappa_0, tol, maxit,
                 use_prior, use_cr):
        """DESeq2.cpp ``fitDisp`` (Armijo line search on log alpha)."""
        n = Y.shape[0]
        epsilon = 1.0e-4
        log_alpha = log_alpha0.copy()
        it = np.zeros(n, dtype=np.int64)
        it_acc = np.zeros(n, dtype=np.int64)
        initial_lp = np.empty(n)
        last_lp = np.empty(n)
        for i in range(n):
            y = Y[i]
            mu = MU[i]
            pm = prior_mean[i]
            a = log_alpha[i]
            lp = log_posterior(a, y, mu, x, pm, prior_sigmasq, use_prior, use_cr)
            dlp = dlog_posterior(a, y, mu, x, pm, prior_sigmasq, use_prior, use_cr)
            kappa = kappa_0
            initial_lp[i] = lp
            for t in range(maxit):
                it[i] += 1
                a_propose = a + kappa * dlp
                if a_propose < -30.0:
                    kappa = (-30.0 - a) / dlp
                if a_propose > 10.0:
                    kappa = (10.0 - a) / dlp
                theta_kappa = -1.0 * log_posterior(a + kappa * dlp, y, mu, x, pm, prior_sigmasq, use_prior,
                                                   use_cr)
                theta_hat_kappa = -1.0 * lp - kappa * epsilon * r_pow_di(dlp, 2)
                if theta_kappa <= theta_hat_kappa:
                    it_acc[i] += 1
                    a = a + kappa * dlp
                    lpnew = log_posterior(a, y, mu, x, pm, prior_sigmasq, use_prior, use_cr)
                    change = lpnew - lp
                    if change < tol:
                        lp = lpnew
                        break
                    if a < min_log_alpha:
                        break
                    lp = lpnew
                    dlp = dlog_posterior(a, y, mu, x, pm, prior_sigmasq, use_prior, use_cr)
                    kappa = min(kappa * 1.1, kappa_0)
                    if it_acc[i] % 5 == 0:
                        kappa = kappa / 2.0
                else:
                    kappa = kappa / 2.0
            last_lp[i] = lp
            log_alpha[i] = a
        return log_alpha, it, initial_lp, last_lp

    @jit
    def fit_disp_grid(Y, x, MU, grid, prior_mean, prior_sigmasq, use_prior, use_cr):
        """DESeq2.cpp ``fitDispGrid`` (coarse grid, then a fine linspace around the best point)."""
        n = Y.shape[0]
        g = grid.shape[0]
        delta = grid[1] - grid[0]
        out = np.empty(n)
        lpv = np.empty(g)
        fine = np.empty(g)
        for i in range(n):
            y = Y[i]
            mu = MU[i]
            pm = prior_mean[i]
            for t in range(g):
                lpv[t] = log_posterior(grid[t], y, mu, x, pm, prior_sigmasq, use_prior, use_cr)
            best = 0
            mv = -math.inf
            for t in range(g):
                if lpv[t] > mv:
                    mv = lpv[t]
                    best = t
            a_hat = grid[best]
            start = a_hat - delta
            end = a_hat + delta
            step = (end - start) / float(g - 1)
            for t in range(g - 1):
                fine[t] = start + t * step
            fine[g - 1] = end
            for t in range(g):
                lpv[t] = log_posterior(fine[t], y, mu, x, pm, prior_sigmasq, use_prior, use_cr)
            best = 0
            mv = -math.inf
            for t in range(g):
                if lpv[t] > mv:
                    mv = lpv[t]
                    best = t
            out[i] = fine[best]
        return out

    @jit
    def solve_triu(r, g):
        p = r.shape[0]
        b = g.copy()
        for k in range(p - 1, -1, -1):              # LAPACK dtrtrs (OpenBLAS 0.3.34 order, measured)
            b[k] = b[k] / r[k, k]
            for i in range(k):
                b[i] = fma(-b[k], r[i, k], b[i])
        return b

    @jit
    def fit_beta(Y, x, NF, alpha_hat, contrast, beta_mat, lam, tol, maxit, use_qr, minmu):
        """DESeq2.cpp ``fitBeta`` (IRLS with the QR step; ``maxit = 0`` only re-derives the variances)."""
        n, m = Y.shape
        p = x.shape[1]
        large = 30.0
        beta_out = beta_mat.copy()
        beta_var = np.zeros((n, p))
        hat = np.zeros((n, m))
        cnum = np.zeros(n)
        cden = np.zeros(n)
        iters = np.zeros(n, dtype=np.int64)
        dev_out = np.zeros(n)
        sqrt_ridge = np.zeros((p, p))
        for j in range(p):
            sqrt_ridge[j, j] = math.sqrt(lam[j])
        big = np.zeros((m + p, p))
        bigz = np.zeros(m + p)
        for i in range(n):
            y = Y[i]
            nf = NF[i]
            beta = beta_mat[i].copy()
            eta = dgemv_n(x, beta)
            mu = np.empty(m)
            for j in range(m):
                v = nf[j] * math.exp(eta[j])
                mu[j] = v if v > minmu else minmu
            dev = 0.0
            dev_old = 0.0
            for t in range(maxit):
                iters[i] += 1
                w = np.empty(m)
                for j in range(m):
                    w[j] = mu[j] / (1.0 + alpha_hat[i] * mu[j])
                for j in range(m):
                    sw = math.sqrt(w[j])
                    for k in range(p):
                        big[j, k] = x[j, k] * sw
                for j in range(p):
                    for k in range(p):
                        big[m + j, k] = sqrt_ridge[j, k]
                q, r = qr_econ(big)
                for j in range(m):
                    z = math.log(mu[j] / nf[j]) + (y[j] - mu[j]) / mu[j]
                    bigz[j] = z * math.sqrt(w[j])
                for j in range(m, m + p):
                    bigz[j] = 0.0
                gamma = gemv_t(q, bigz)
                beta = solve_triu(r, gamma)
                blow = False
                for k in range(p):
                    if abs(beta[k]) > large:
                        blow = True
                if blow:
                    iters[i] = maxit
                    break
                eta = dgemv_n(x, beta)
                for j in range(m):
                    v = nf[j] * math.exp(eta[j])
                    mu[j] = v if v > minmu else minmu
                dev = 0.0
                size = 1.0 / alpha_hat[i]
                for j in range(m):
                    dev = dev + -2.0 * dnbinom_mu_log(y[j], size, mu[j])
                conv = abs(dev - dev_old) / (abs(dev) + 0.1)
                if conv != conv:
                    iters[i] = maxit
                    break
                if t > 0 and conv < tol:
                    break
                dev_old = dev
            dev_out[i] = dev
            for k in range(p):
                beta_out[i, k] = beta[k]
            w = np.empty(m)
            for j in range(m):
                w[j] = mu[j] / (1.0 + alpha_hat[i] * mu[j])
            xw = np.empty((m, p))
            for j in range(m):
                sw = math.sqrt(w[j])
                for k in range(p):
                    xw[j, k] = x[j, k] * sw
            xtx = xtwx(x, w)
            xtxr = xtx.copy()
            for j in range(p):
                for k in range(p):
                    xtxr[j, k] = xtx[j, k] + (lam[j] if j == k else 0.0)
            inv = arma_inv(xtxr)
            for jp in range(m):
                h = 0.0
                for i1 in range(p):
                    for i2 in range(p):
                        h += xw[jp, i1] * (xw[jp, i2] * inv[i2, i1])
                hat[i, jp] = h
            sigma = gemm_sq(gemm_sq(inv, xtx), inv)
            cnum[i] = arma_dot(contrast, beta)
            row = np.empty(p)
            for k in range(p):
                if p <= 4:                            # gemv_emul_tinysq<true>
                    acc = sigma[0, k] * contrast[0]
                    for j in range(1, p):
                        acc = acc + sigma[j, k] * contrast[j]
                    row[k] = acc
                else:
                    row[k] = dot_t(sigma[:, k].copy(), contrast)
            if p == 1:
                cden[i] = math.sqrt(contrast[0] * row[0])
            else:
                cden[i] = math.sqrt(dot_t(contrast, row))
            for k in range(p):
                beta_var[i, k] = sigma[k, k]
        return beta_out, beta_var, iters, hat, cnum, cden, dev_out

    return dict(gemv_t=gemv_t, qr_econ=qr_econ, nrm2=nrm2, gemv_n_acc=gemv_n_acc, dot_strided=dot_strided, getf2=getf2, getri=getri,
                r_pow_di=r_pow_di, dot_t=dot_t, arma_dot=arma_dot, xtwx=xtwx, gemm_sq=gemm_sq, arma_det=arma_det, arma_inv=arma_inv,
                trace_ab=trace_ab, dgemv_n=dgemv_n, log_posterior=log_posterior,
                dlog_posterior=dlog_posterior, fit_disp=fit_disp, fit_disp_grid=fit_disp_grid,
                solve_triu=solve_triu, fit_beta=fit_beta)
