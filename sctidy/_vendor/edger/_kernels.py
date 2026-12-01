"""Numba ports of the per-gene C kernels of edgeR 5.0.0 used by glmQLFit/glmQLFTest.

Each function follows the C source named in its docstring (edgeR 5.0.0
``src/``), keeping the loop order of every sum so that results agree with the
C code to rounding. Dense row-major arrays replace edgeR's compressed
matrices: counts, offsets, dispersions and weights are (genes, libraries); the
design is (libraries, coefficients).
"""
import math

import numpy as np
from numba import njit

from ._ql_weights import compute_weight_negbin

_LOG_LOW_VALUE = math.log(1e-10)


# ---------------------------------------------------------------------------
# compute_nbdev.c
@njit(cache=False)
def unit_nb_deviance(y, mu, phi):
    """compute_unit_nb_deviance."""
    y += 1e-8
    mu += 1e-8
    if phi < 1e-4:
        resid = y - mu
        out = 2 * (y * math.log(y / mu) - resid
                   - 0.5 * resid * resid * phi * (1 + phi * (2.0 / 3.0 * resid - y)))
    else:
        product = mu * phi
        if product > 1e6:
            out = 2 * ((y - mu) / mu - math.log(y / mu)) * mu / (1 + product)
        else:
            invphi = 1 / phi
            out = 2 * (y * math.log(y / mu) + (y + invphi) * math.log((mu + invphi) / (y + invphi)))
    # fmax2(out, 0): NaN propagates
    if out != out:
        return out
    return out if out > 0.0 else 0.0


@njit(cache=False)
def nb_deviance_sum(y, mu, disp, w):
    """nb_deviance_sum / one row of compute_nbdev_sum."""
    s = 0.0
    for i in range(y.shape[0]):
        s += w[i] * unit_nb_deviance(y[i], mu[i], disp[i])
    return s


@njit(cache=False)
def nb_deviance_rows(y, mu, disp, w):
    out = np.empty(y.shape[0])
    for g in range(y.shape[0]):
        s = 0.0
        for i in range(y.shape[1]):
            s += unit_nb_deviance(y[g, i], mu[g, i], disp[g, i]) * w[g, i]
        out[g] = s
    return out


# ---------------------------------------------------------------------------
# glm.c: one-group and one-way fits
@njit(cache=False)
def glm_one_group_vec(y, offset, disp, w, maxit, tol):
    """glm_one_group_vec with an NA start. Returns (beta, converged).

    When the Newton iteration does not converge the C code leaves beta
    unassigned; the last iterate is returned here instead.
    """
    nlib = y.shape[0]
    allzero = True
    cur_beta = 0.0
    totweight = 0.0
    for lib in range(nlib):
        cur_val = y[lib]
        if cur_val > 1e-10:
            cur_beta += cur_val / math.exp(offset[lib]) * w[lib]
            allzero = False
        totweight += w[lib]
    cur_beta = math.log(cur_beta / totweight)
    if allzero:
        return -1e8, True
    for _ in range(maxit):
        dl = 0.0
        info = 0.0
        for lib in range(nlib):
            mu = math.exp(cur_beta + offset[lib])
            denominator = 1 + mu * disp[lib]
            dl += (y[lib] - mu) / denominator * w[lib]
            info += mu / denominator * w[lib]
        step = dl / info
        cur_beta += step
        if abs(step) < tol:
            return cur_beta, True
    return cur_beta, False


@njit(cache=False)
def fit_one_way_rows(y, offset, disp, w, group, ngroups, maxit, tol):
    """fit_one_way_mat + get_one_way_fit + compute_nbdev_sum (fit_glm_oneway steps 1-5).

    Returns group coefficients (genes, groups), mu, deviance and failure flags.
    """
    ntag, nlib = y.shape
    beta = np.empty((ntag, ngroups))
    mu = np.empty((ntag, nlib))
    dev = np.empty(ntag)
    failed = np.zeros(ntag, dtype=np.int64)
    for g in range(ngroups):
        idx = np.where(group == g)[0]
        for tag in range(ntag):
            b, conv = glm_one_group_vec(y[tag, idx], offset[tag, idx], disp[tag, idx],
                                        w[tag, idx], maxit, tol)
            beta[tag, g] = b
            if not conv:
                failed[tag] = 1
    for tag in range(ntag):
        for lib in range(nlib):
            mu[tag, lib] = math.exp(offset[tag, lib] + beta[tag, group[lib]])
        s = 0.0
        for lib in range(nlib):
            s += unit_nb_deviance(y[tag, lib], mu[tag, lib], disp[tag, lib]) * w[tag, lib]
        dev[tag] = s
    return beta, mu, dev, failed


# ---------------------------------------------------------------------------
# glm.c: Levenberg-damped Fisher scoring
@njit(cache=False)
def _autofill(beta, offset, design, mu):
    """fit_leven_autofill: mu = exp(offset + X beta) (dgemv accumulates column-wise)."""
    nlib, ncoef = design.shape
    for lib in range(nlib):
        mu[lib] = offset[lib]
    for c in range(ncoef):
        b = beta[c]
        for lib in range(nlib):
            mu[lib] += design[lib, c] * b
    for lib in range(nlib):
        mu[lib] = math.exp(mu[lib])


@njit(cache=False)
def compute_xtwx(design, wt, out):
    """compute_xtwx (utils): upper triangle out[c2, c1] for c2 <= c1 (column-major U)."""
    nlib, nvar = design.shape
    for c1 in range(nvar):
        for c2 in range(c1 + 1):
            s = 0.0
            for lib in range(nlib):
                s += design[lib, c1] * design[lib, c2] * wt[lib]
            out[c2, c1] = s


@njit(cache=False)
def _cholesky_upper(a, n):
    """dpotrf('U') in place on the upper triangle; returns info (0 on success)."""
    for j in range(n):
        s = a[j, j]
        for k in range(j):
            s -= a[k, j] * a[k, j]
        if s <= 0.0 or s != s:
            a[j, j] = s
            return j + 1
        ajj = math.sqrt(s)
        a[j, j] = ajj
        rcp = 1.0 / ajj
        for i in range(j + 1, n):
            t = a[j, i]
            for k in range(j):
                t -= a[k, j] * a[k, i]
            a[j, i] = t * rcp
    return 0


@njit(cache=False)
def _cholesky_solve_upper(a, n, b):
    """dpotrs('U'): solve U'U x = b in place."""
    for i in range(n):
        t = b[i]
        for k in range(i):
            t -= a[k, i] * b[k]
        b[i] = t / a[i, i]
    for i in range(n - 1, -1, -1):
        t = b[i]
        for k in range(i + 1, n):
            t -= a[i, k] * b[k]
        b[i] = t / a[i, i]


@njit(cache=False)
def fit_leven_vec(y, offset, disp, w, design, beta, maxit, tol):
    """fit_leven_vec. ``beta`` (start) is updated in place.

    Returns (mu, deviance, iterations, failed).
    """
    nlib, ncoef = design.shape
    mu = np.empty(nlib)
    ymax = 0.0
    for lib in range(nlib):
        if y[lib] > ymax:
            ymax = y[lib]
    if ymax < 1e-10:
        for c in range(ncoef):
            beta[c] = np.nan
        for lib in range(nlib):
            mu[lib] = 0.0
        return mu, 0.0, 0, 0
    _autofill(beta, offset, design, mu)
    dev = nb_deviance_sum(y, mu, disp, w)
    zwpt = np.empty(nlib)
    drvt = np.empty(nlib)
    dl = np.empty(ncoef)
    db = np.empty(ncoef)
    xtwx = np.zeros((ncoef, ncoef))
    xtwc = np.zeros((ncoef, ncoef))
    nbt = np.empty(ncoef)
    nmu = np.empty(nlib)
    max_info = -1.0
    lam = 0.0
    it = 0
    failed = 0
    while True:
        it += 1
        if it > maxit:
            break
        for lib in range(nlib):
            cur_mu = mu[lib]
            denom = 1 + cur_mu * disp[lib]
            zwpt[lib] = cur_mu / denom * w[lib]
            drvt[lib] = (y[lib] - cur_mu) / denom * w[lib]
        compute_xtwx(design, zwpt, xtwx)
        for c in range(ncoef):
            s = 0.0
            for lib in range(nlib):
                s += drvt[lib] * design[lib, c]
            dl[c] = s
            if xtwx[c, c] > max_info:
                max_info = xtwx[c, c]
        if it == 1:
            lam = max_info * 1e-6
            if lam < 1e-13:
                lam = 1e-13
        lev = 0
        low_dev = False
        while True:
            lev += 1
            while True:
                for c1 in range(ncoef):
                    for c2 in range(c1 + 1):
                        xtwc[c2, c1] = xtwx[c2, c1]
                    xtwc[c1, c1] += lam
                info = _cholesky_upper(xtwc, ncoef)
                if info != 0:
                    lam *= 10
                    if lam <= 0:
                        lam = 1e-100
                else:
                    break
            for c in range(ncoef):
                db[c] = dl[c]
            _cholesky_solve_upper(xtwc, ncoef, db)
            for c in range(ncoef):
                nbt[c] = beta[c] + db[c]
            _autofill(nbt, offset, design, nmu)
            ndev = nb_deviance_sum(y, nmu, disp, w)
            if ndev / ymax < 1e-13:
                low_dev = True
            if ndev <= dev or low_dev:
                for c in range(ncoef):
                    beta[c] = nbt[c]
                for lib in range(nlib):
                    mu[lib] = nmu[lib]
                dev = ndev
                break
            lam *= 2
            if lam <= 0:
                lam = 1e-100
            if lam / max_info > 1 / 1e-13:
                failed = 1
                break
        divergence = 0.0
        for c in range(ncoef):
            divergence += dl[c] * db[c]
        if failed or low_dev or divergence < tol:
            break
        if lev == 1:
            lam /= 10
    return mu, dev, it, failed


@njit(cache=False)
def fit_leven_rows(y, offset, disp, w, design, beta, maxit, tol):
    """fit_leven over genes; ``beta`` (genes, coefficients) holds the start and is overwritten."""
    ntag, nlib = y.shape
    mu = np.empty((ntag, nlib))
    dev = np.empty(ntag)
    iters = np.empty(ntag, dtype=np.int64)
    failed = np.empty(ntag, dtype=np.int64)
    for tag in range(ntag):
        b = beta[tag].copy()
        m, d, i, f = fit_leven_vec(y[tag], offset[tag], disp[tag], w[tag], design, b, maxit, tol)
        beta[tag] = b
        mu[tag] = m
        dev[tag] = d
        iters[tag] = i
        failed[tag] = f
    return mu, dev, iters, failed


@njit(cache=False)
def leven_null_constants(y, offset, disp, w):
    """get_leven_start (use_null): log(sum_exprs/sum_weight) per gene."""
    ntag, nlib = y.shape
    out = np.empty(ntag)
    for tag in range(ntag):
        sum_weight = 0.0
        sum_exprs = 0.0
        for lib in range(nlib):
            cur_n = math.exp(offset[tag, lib])
            curweight = w[tag, lib] * cur_n / (1 + disp[tag, lib] * cur_n)
            sum_exprs += y[tag, lib] * curweight / cur_n
            sum_weight += curweight
        out[tag] = math.log(sum_exprs / sum_weight)
    return out


# ---------------------------------------------------------------------------
# compute_apl.c with LAPACK dsytf2 (Bunch-Kaufman, UPLO='U')
@njit(cache=False)
def _idamax(vals):
    best = 0
    bmax = -1.0
    for i in range(vals.shape[0]):
        v = abs(vals[i])
        if v > bmax:
            bmax = v
            best = i
    return best


@njit(cache=False)
def dsytf2_upper(a, n):
    """LAPACK DSYTF2 with UPLO='U' (unblocked Bunch-Kaufman, used by DSYTRF for n <= 64).

    Overwrites the upper triangle of ``a`` with the block diagonal D and the
    multipliers. Returns info (0 or the first zero pivot, 1-based).
    """
    alpha = (1.0 + math.sqrt(17.0)) / 8.0
    info = 0
    k = n - 1  # 0-based K
    while k >= 0:
        kstep = 1
        absakk = abs(a[k, k])
        imax = 0
        colmax = 0.0
        if k > 0:
            imax = _idamax(a[:k, k])
            colmax = abs(a[imax, k])
        if max(absakk, colmax) == 0.0 or absakk != absakk:
            if info == 0:
                info = k + 1
            kp = k
        else:
            if absakk >= alpha * colmax:
                kp = k
            else:
                # row imax, columns imax+1..k
                jmax = imax + 1 + _idamax(a[imax, imax + 1:k + 1])
                rowmax = abs(a[imax, jmax])
                if imax > 0:
                    jmax = _idamax(a[:imax, imax])
                    rowmax = max(rowmax, abs(a[jmax, imax]))
                if absakk >= alpha * colmax * (colmax / rowmax):
                    kp = k
                elif abs(a[imax, imax]) >= alpha * rowmax:
                    kp = imax
                else:
                    kp = imax
                    kstep = 2
            kk = k - kstep + 1
            if kp != kk:
                for i in range(kp):
                    t = a[i, kk]
                    a[i, kk] = a[i, kp]
                    a[i, kp] = t
                for j in range(kp + 1, kk):
                    t = a[j, kk]
                    a[j, kk] = a[kp, j]
                    a[kp, j] = t
                t = a[kk, kk]
                a[kk, kk] = a[kp, kp]
                a[kp, kp] = t
                if kstep == 2:
                    t = a[k - 1, k]
                    a[k - 1, k] = a[kp, k]
                    a[kp, k] = t
            if kstep == 1:
                r1 = 1.0 / a[k, k]
                # DSYR upper: A(1:k-1,1:k-1) -= r1 * x x'
                for j in range(k):
                    if a[j, k] != 0.0:
                        temp = -r1 * a[j, k]
                        for i in range(j + 1):
                            a[i, j] += a[i, k] * temp
                for i in range(k):
                    a[i, k] *= r1
            else:
                if k > 1:
                    d12 = a[k - 1, k]
                    d22 = a[k - 1, k - 1] / d12
                    d11 = a[k, k] / d12
                    t = 1.0 / (d11 * d22 - 1.0)
                    d12 = t / d12
                    for j in range(k - 2, -1, -1):
                        wkm1 = d12 * (d11 * a[j, k - 1] - a[j, k])
                        wk = d12 * (d22 * a[j, k] - a[j, k - 1])
                        for i in range(j, -1, -1):
                            a[i, j] = a[i, j] - a[i, k] * wk - a[i, k - 1] * wkm1
                        a[j, k] = wk
                        a[j, k - 1] = wkm1
        k -= kstep
    return info


@njit(cache=False)
def adj_profile_ll_rows(y, mu, disp, w, design, do_adjust):
    """compute_adj_profile_ll. Returns the per-gene adjusted profile log-likelihood
    and an LDL failure flag (DSYTRF info < 0 cannot occur here)."""
    ntag, nlib = y.shape
    nvar = design.shape[1]
    out = np.empty(ntag)
    zwpt = np.empty(nlib)
    xtwx = np.zeros((nvar, nvar))
    for tag in range(ntag):
        total = 0.0
        for lib in range(nlib):
            if mu[tag, lib] == 0:
                if do_adjust:
                    zwpt[lib] = 0.0
                continue
            curw = w[tag, lib]
            curu = mu[tag, lib] * curw
            cury = y[tag, lib] * curw
            curd = disp[tag, lib] / curw
            if curd > 0:
                r = 1 / curd
                logmur = math.log(curu + r)
                loglik = (cury * math.log(curu) - cury * logmur + r * math.log(r) - r * logmur
                          + math.lgamma(cury + r) - math.lgamma(cury + 1) - math.lgamma(r))
            else:
                loglik = cury * math.log(curu) - curu - math.lgamma(cury + 1)
            total += loglik
            if do_adjust:
                zwpt[lib] = curu / (1 + curd * curu)
        if do_adjust:
            adj = 0.0
            if nvar == 1:
                for lib in range(nlib):
                    adj += zwpt[lib]
                adj = math.log(abs(adj)) / 2
            else:
                compute_xtwx(design, zwpt, xtwx)
                dsytf2_upper(xtwx, nvar)
                for i in range(nvar):
                    cur_val = xtwx[i, i]
                    if cur_val < 1e-10:
                        adj = adj + _LOG_LOW_VALUE
                    else:
                        adj = adj + math.log(cur_val) * 0.5
            total -= adj
        out[tag] = total
    return out


# ---------------------------------------------------------------------------
# LINPACK dqrdc2 / dqrsl (R src/appl), as called by edgeR qr_hat (ql_glm.c)
@njit(cache=False)
def _dnrm2(x):
    """Scaled two-norm as in reference BLAS DNRM2."""
    scale = 0.0
    ssq = 1.0
    for i in range(x.shape[0]):
        if x[i] != 0.0:
            absxi = abs(x[i])
            if scale < absxi:
                ssq = 1.0 + ssq * (scale / absxi) * (scale / absxi)
                scale = absxi
            else:
                ssq += (absxi / scale) * (absxi / scale)
    return scale * math.sqrt(ssq)


@njit(cache=False)
def dqrdc2(x, tol):
    """LINPACK dqrdc2 (R's limited-pivoting Householder QR). ``x`` (n, p) is
    overwritten. Returns (rank k, qraux, jpvt (0-based))."""
    n, p = x.shape
    qraux = np.empty(p)
    work1 = np.empty(p)
    work2 = np.empty(p)
    jpvt = np.arange(p)
    for j in range(p):
        qraux[j] = _dnrm2(x[:, j])
        work1[j] = qraux[j]
        work2[j] = qraux[j]
        if work2[j] == 0.0:
            work2[j] = 1.0
    lup = min(n, p)
    k = p + 1  # 1-based as in Fortran
    for l in range(lup):  # 0-based l; Fortran l+1
        while not (l + 1 >= k or qraux[l] >= work2[l] * tol):
            for i in range(n):
                t = x[i, l]
                for j in range(l + 1, p):
                    x[i, j - 1] = x[i, j]
                x[i, p - 1] = t
            i0 = jpvt[l]
            t = qraux[l]
            tt = work1[l]
            ttt = work2[l]
            for j in range(l + 1, p):
                jpvt[j - 1] = jpvt[j]
                qraux[j - 1] = qraux[j]
                work1[j - 1] = work1[j]
                work2[j - 1] = work2[j]
            jpvt[p - 1] = i0
            qraux[p - 1] = t
            work1[p - 1] = tt
            work2[p - 1] = ttt
            k -= 1
        if l + 1 == n:
            break
        nrmxl = _dnrm2(x[l:, l])
        if nrmxl == 0.0:
            continue
        if x[l, l] != 0.0:
            nrmxl = abs(nrmxl) if x[l, l] >= 0 else -abs(nrmxl)
        inv = 1.0 / nrmxl
        for i in range(l, n):
            x[i, l] *= inv
        x[l, l] = 1.0 + x[l, l]
        for j in range(l + 1, p):
            dot = 0.0
            for i in range(l, n):
                dot += x[i, l] * x[i, j]
            t = -dot / x[l, l]
            for i in range(l, n):
                x[i, j] += t * x[i, l]
            if qraux[j] == 0.0:
                continue
            ratio = abs(x[l, j]) / qraux[j]
            tt = 1.0 - ratio * ratio
            tt = max(tt, 0.0)
            t = tt
            if abs(t) < 1e-6:
                qraux[j] = _dnrm2(x[l + 1:, j])
                work1[j] = qraux[j]
            else:
                qraux[j] = qraux[j] * math.sqrt(t)
        qraux[l] = x[l, l]
        x[l, l] = -nrmxl
    k = min(k - 1, n)
    return k, qraux, jpvt


@njit(cache=False)
def qr_hat(x, tol=1e-7):
    """qr_hat (ql_glm.c): diagonal of the hat matrix from dqrdc2 + dqrqy.

    ``x`` (n, p) is overwritten."""
    n = x.shape[0]
    k, qraux, _ = dqrdc2(x, tol)
    hat = np.zeros(n)
    if k == 0:
        return hat
    ju = min(k, n - 1)
    for col in range(k):
        qy = np.zeros(n)
        qy[col] = 1.0
        # dqrsl job 10000: Q y, applying reflectors j = ju..1
        for j in range(ju - 1, -1, -1):
            if qraux[j] == 0.0:
                continue
            temp = x[j, j]
            x[j, j] = qraux[j]
            dot = 0.0
            for i in range(j, n):
                dot += x[i, j] * qy[i]
            t = -dot / x[j, j]
            for i in range(j, n):
                qy[i] += t * x[i, j]
            x[j, j] = temp
        for i in range(n):
            hat[i] += qy[i] * qy[i]
    return hat


# ---------------------------------------------------------------------------
# ql_glm.c: QL adjustment (negative binomial family)
@njit(cache=False)
def adjust_vec_rows(y, mu, design, disp, prior, w):
    """compute_adjust_vec (ql_adjust_vec, QL_NB). Returns (df, deviance, s2)."""
    ntag, nlib = y.shape
    ncoef = design.shape[1]
    df = np.empty(ntag)
    dev = np.empty(ntag)
    s2 = np.empty(ntag)
    x = np.empty((nlib, ncoef))
    for tag in range(ntag):
        for lib in range(nlib):
            u = mu[tag, lib]
            z = math.sqrt(u * w[tag, lib] / (1 + (u * disp[tag, lib] / prior)))
            for c in range(ncoef):
                x[lib, c] = design[lib, c] * z
        hat = qr_hat(x, 1e-7)
        dv = 0.0
        dfv = 0.0
        for lib in range(nlib):
            wt = w[tag, lib]
            a, kk = compute_weight_negbin(mu[tag, lib], disp[tag, lib], prior / wt)
            udp = unit_nb_deviance(y[tag, lib], mu[tag, lib], disp[tag, lib] * wt / prior)
            hdp = 1.0 - hat[lib]
            if hdp < 1e-4:
                udp = 0.0
                hdp = 0.0
            dv += (udp * a) * wt
            dfv += hdp * kk * 1.0
        dev[tag] = dv
        df[tag] = dfv
        s2[tag] = 0.0 if dfv < 1e-4 else dv / dfv
    return df, dev, s2


# ---------------------------------------------------------------------------
# utils.c: brent_fmin (R's Brent_fmin)
def brent_fmin(ax, bx, f, tol):
    """brent_fmin: minimise ``f`` on [ax, bx] (golden section + parabolic steps)."""
    c = (3. - math.sqrt(5.)) * .5
    eps = math.sqrt(np.finfo(float).eps)
    a = ax
    b = bx
    v = a + c * (b - a)
    w = v
    x = v
    d = 0.
    e = 0.
    fx = f(x)
    fv = fx
    fw = fx
    tol3 = tol / 3.
    while True:
        xm = (a + b) * .5
        tol1 = eps * abs(x) + tol3
        t2 = tol1 * 2.
        if abs(x - xm) <= t2 - (b - a) * .5:
            break
        p = 0.
        q = 0.
        r = 0.
        if abs(e) > tol1:
            r = (x - w) * (fx - fv)
            q = (x - v) * (fx - fw)
            p = (x - v) * q - (x - w) * r
            q = (q - r) * 2.
            if q > 0.:
                p = -p
            else:
                q = -q
            r = e
            e = d
        if abs(p) >= abs(q * .5 * r) or p <= q * (a - x) or p >= q * (b - x):
            e = b - x if x < xm else a - x
            d = c * e
        else:
            d = p / q
            u = x + d
            if u - a < t2 or b - u < t2:
                d = tol1
                if x >= xm:
                    d = -d
        if abs(d) >= tol1:
            u = x + d
        elif d > 0.:
            u = x + tol1
        else:
            u = x - tol1
        fu = f(u)
        if fu <= fx:
            if u < x:
                b = x
            else:
                a = x
            v = w
            w = x
            x = u
            fv = fw
            fw = fx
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
    return x


# ---------------------------------------------------------------------------
# glm.c: one-group / one-way fits from starting coefficients (fit_glm_oneway
# with coef_start, as used by adjustedProfileLik(start=) in estimateDisp and
# by glmFit(start=) in the Poisson bound of glmQLFTest)
@njit(cache=False)
def glm_one_group_vec_start(y, offset, disp, w, maxit, tol, cur_beta):
    """glm_one_group_vec with a non-NA start ``cur_beta``. Returns (beta, converged).

    As with an NA start, the C code leaves beta unassigned when the Newton
    iteration does not converge; the last iterate is returned here instead.
    """
    nlib = y.shape[0]
    allzero = True
    for lib in range(nlib):
        if y[lib] > 1e-10:
            allzero = False
            break
    if allzero:
        return -1e8, True
    for _ in range(maxit):
        dl = 0.0
        info = 0.0
        for lib in range(nlib):
            mu = math.exp(cur_beta + offset[lib])
            denominator = 1 + mu * disp[lib]
            dl += (y[lib] - mu) / denominator * w[lib]
            info += mu / denominator * w[lib]
        step = dl / info
        cur_beta += step
        if abs(step) < tol:
            return cur_beta, True
    return cur_beta, False


@njit(cache=False)
def group_start(coef_start, designunique):
    """fit_glm_oneway step 2: coef_start %*% t(designunique), summed over coefficients in order."""
    ntag, ncoef = coef_start.shape
    ngroups = designunique.shape[0]
    out = np.empty((ntag, ngroups))
    for tag in range(ntag):
        for g in range(ngroups):
            val = 0.0
            for c in range(ncoef):
                val += coef_start[tag, c] * designunique[g, c]
            out[tag, g] = val
    return out


@njit(cache=False)
def fit_one_way_rows_start(y, offset, disp, w, group, ngroups, maxit, tol, start):
    """fit_one_way_rows with group starting values ``start`` (genes, groups)."""
    ntag, nlib = y.shape
    beta = np.empty((ntag, ngroups))
    mu = np.empty((ntag, nlib))
    dev = np.empty(ntag)
    failed = np.zeros(ntag, dtype=np.int64)
    for g in range(ngroups):
        idx = np.where(group == g)[0]
        for tag in range(ntag):
            b, conv = glm_one_group_vec_start(y[tag, idx], offset[tag, idx], disp[tag, idx],
                                              w[tag, idx], maxit, tol, start[tag, g])
            beta[tag, g] = b
            if not conv:
                failed[tag] = 1
    for tag in range(ntag):
        for lib in range(nlib):
            mu[tag, lib] = math.exp(offset[tag, lib] + beta[tag, group[lib]])
        s = 0.0
        for lib in range(nlib):
            s += unit_nb_deviance(y[tag, lib], mu[tag, lib], disp[tag, lib]) * w[tag, lib]
        dev[tag] = s
    return beta, mu, dev, failed


# ---------------------------------------------------------------------------
# glm.c: check_poi_bound
@njit(cache=False)
def check_poi_bound(mu, disp, s2):
    """check_poi_bound: True for genes with s2 * (1 + disp * mu) < 1 in any library."""
    ntag, nlib = mu.shape
    out = np.zeros(ntag, dtype=np.bool_)
    for tag in range(ntag):
        for lib in range(nlib):
            if s2[tag, lib] * (1 + disp[tag, lib] * mu[tag, lib]) < 1:
                out[tag] = True
                break
    return out
