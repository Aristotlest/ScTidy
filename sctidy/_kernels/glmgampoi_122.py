"""glmGamPoi numerics needed by Seurat 6 ``TrajDETest`` (private).

Ported from the glmGamPoi 1.22.0 source and validated against glmGamPoi
1.26.0 (R 4.6.2); the Cox-Reid log-likelihood defect described below is
still present in 1.26.0.

Native Python port of the code path ``glm_gp(data, design = <matrix>,
size_factors = FALSE, on_disk = FALSE)`` followed by
``test_de(fit, contrast = <one coefficient>)``:

* ``handle_ridge_penalty_parameter``: the default ``ridge_penalty = 0`` becomes
  the minimal penalty ``1e-10 / n`` on every coefficient, so the ridge Fisher
  scoring step (``fisher_scoring_qr_ridge_step``) and the ridge line search
  (``decrease_deviance_plus_ridge``) are always used outside the group path;
* ``get_groups_for_model_matrix``: designs with at most ``ncol`` distinct rows
  are fitted group-wise (``fitBeta_one_group`` Newton);
* ``estimate_dispersions_roughly`` (moments), ``estimate_betas_roughly``;
* ``overdispersion_mle`` (Cox-Reid adjusted, correction factor 0.99): R
  maximises ``conventional_loglikelihood_fast`` with ``nlminb`` using
  ``conventional_score_function_fast`` as gradient.  In glmGamPoi 1.22.0 (and 1.26.0) the
  log-likelihood's Cox-Reid term sums ``log(diag(U))`` of a *pivoted* LU and
  floors non-positive pivots at 1e-50, so it is wrong whenever the LU pivots
  (e.g. intercept plus a covariate with values > 1); the score (trace of
  ``inv_sympd``) is correct.  nlminb therefore stops at points that are
  neither the optimum of the stated objective nor the score root.  For designs
  with more than one column this port does not copy that defect: it returns
  the root of glmGamPoi's own score equation (see :func:`_overdispersion_one`).
  One-column designs (no LU pivoting possible) delegate to the exact
  ``nlminb`` port in :mod:`sctidy._kernels.glmgampoi_overdisp`.  The R oracle verifies the
  defect and compares against R with ``log|det|`` restored, where the
  remaining differences are bounded by nlminb's stopping tolerance;
* ``overdispersion_shrinkage`` with ``loc_median_fit`` (matrixStats
  ``weightedMedian`` semantics) and ``variance_prior`` (R ``optim``
  Nelder-Mead ported exactly from R 4.5.3 ``nmmin``; ``df(log = TRUE)`` ported
  from nmath; ``splines::ns`` basis with LINPACK ``dqrdc2``/``dqrsl``);
* ``test_de`` contrast rotation (``qr.Q(qr(contrast), complete = TRUE)[, -1]``
  with LINPACK Householder signs), reduced fit, quasi-likelihood F test, BH.

Only the options Seurat uses are supported.  Sums that drive accept/reject
decisions use sequential accumulation like the C++ loops.
"""
import math

import numpy as np
from scipy import special, stats
from scipy.interpolate import BSpline
from scipy.optimize import brentq

_EPS = np.finfo(float).eps
_LN_2PI = 1.837877066409345483560659472811
_LN_SQRT_2PI = 0.918938533204672741780329736406
_CR = 0.99


def _seqsum(values):
    """Left-to-right double accumulation (C ``for`` loop order)."""
    values = np.asarray(values, dtype=float).ravel()
    return float(np.cumsum(values)[-1]) if values.size else 0.0


# ---------------------------------------------------------------------------
# R nmath: stirlerr, bd0, dbinom_raw, df(log = TRUE)
# ---------------------------------------------------------------------------
_S = [0.083333333333333333333, 0.00277777777777777777778, 0.00079365079365079365079365,
      0.000595238095238095238095238, 0.0008417508417508417508417508,
      0.0019175269175269175269175262, 0.0064102564102564102564102561,
      0.029550653594771241830065352, 0.17964437236883057316493850,
      1.3924322169059011164274315, 13.402864044168391994478957,
      156.84828462600201730636509, 2193.1033333333333333333333,
      36108.771253724989357173269, 691472.26885131306710839498,
      15238221.539407416192283370, 382900751.39141414141414141]
_SFERR_HALVES = [0.0, 0.1534264097200273452913848, 0.0810614667953272582196702,
                 0.0548141210519176538961390, 0.0413406959554092940938221,
                 0.03316287351993628748511048, 0.02767792568499833914878929,
                 0.02374616365629749597132920, 0.02079067210376509311152277,
                 0.01848845053267318523077934, 0.01664469118982119216319487,
                 0.01513497322191737887351255, 0.01387612882307074799874573,
                 0.01281046524292022692424986, 0.01189670994589177009505572,
                 0.01110455975820691732662991, 0.010411265261972096497478567,
                 0.009799416126158803298389475, 0.009255462182712732917728637,
                 0.008768700134139385462952823, 0.008330563433362871256469318,
                 0.007934114564314020547248100, 0.007573675487951840794972024,
                 0.007244554301320383179543912, 0.006942840107209529865664152,
                 0.006665247032707682442354394, 0.006408994188004207068439631,
                 0.006171712263039457647532867, 0.005951370112758847735624416,
                 0.005746216513010115682023589, 0.005554733551962801371038690]


def _series(n, k):
    """(S0-(S1-(...(S_{k-2} - S_{k-1}/nn)/nn...)/nn)/n with k terms."""
    nn = n * n
    acc = _S[k - 1]
    for j in range(k - 2, -1, -1):
        acc = _S[j] - acc / nn
    return acc / n


def _stirlerr(n):
    n = float(n)
    if n <= 23.5:
        nn = n + n
        if n <= 15. and nn == int(nn):
            return _SFERR_HALVES[int(nn)]
        if n <= 5.25:
            if n >= 1.:
                l_n = math.log(n)
                return math.lgamma(n) + n * (1 - l_n) + math.ldexp(l_n - _LN_2PI, -1)
            # lgamma1p(n) for 0 < n < 1 (absolute accuracy ~1e-16 suffices here)
            return float(special.gammaln(1.0 + n)) - (n + 0.5) * math.log(n) + n - _LN_SQRT_2PI
        if n > 12.8:
            return _series(n, 7)
        if n > 12.3:
            return _series(n, 8)
        if n > 8.9:
            return _series(n, 9)
        if n > 7.3:
            return _series(n, 11)
        if n > 6.6:
            return _series(n, 13)
        if n > 6.1:
            return _series(n, 15)
        return _series(n, 17)
    if n > 15.7e6:
        return _S[0] / n
    if n > 6180:
        return _series(n, 2)
    if n > 205:
        return _series(n, 3)
    if n > 86:
        return _series(n, 4)
    if n > 27:
        return _series(n, 5)
    return _series(n, 6)


def _bd0(x, np_):
    """R nmath bd0 (R 4.5.3), vectorised over ``np_`` (x scalar)."""
    np_ = np.asarray(np_, dtype=float)
    out = np.empty_like(np_)
    near = np.abs(x - np_) < 0.1 * (x + np_)
    far = ~near
    if far.any():
        v = np_[far]
        with np.errstate(divide='ignore', over='ignore'):
            ratio = x / v
            lg = np.where(np.isfinite(ratio), np.log(ratio), math.log(x) - np.log(v))
        out[far] = np.where(x > v, x * (lg - 1.) + v, x * lg + v - x)
    if near.any():
        npv = np_[near]
        d = x - npv
        v = d / (x + npv)
        s = np.ldexp(d, -1) * v
        ej = x * v
        v = v * v
        active = np.abs(np.ldexp(s, 1)) >= np.finfo(float).tiny
        for j in range(1, 1000):
            if not active.any():
                break
            ej = np.where(active, ej * v, ej)
            s_new = np.where(active, s + ej / ((j << 1) + 1), s)
            active = active & (s_new != s)
            s = s_new
        out[near] = np.ldexp(s, 1)
    return out


def r_df_log(x, m, n):
    """``stats::df(x, df1 = m, df2 = n, log = TRUE)`` for x > 0 vector, finite m, n > 0."""
    x = np.asarray(x, dtype=float)
    if not (m > 0 and n > 0):
        return np.full_like(x, np.nan)
    if not math.isfinite(n):
        return stats.gamma.logpdf(x, a=m / 2, scale=2. / m)
    f = 1. / (n + x * m)
    q = n * f
    p = x * m * f
    if m >= 2:
        f = m * q / 2
        dens = _dbinom_raw_log((m - 2) / 2, (m + n - 2) / 2, p, q)
    else:
        f = m * m * q / (2 * p * (m + n))
        dens = _dbinom_raw_log(m / 2, (m + n) / 2, p, q)
    return np.log(f) + dens


def _dbinom_raw_log(x, n, p, q):
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)
    out = np.empty_like(p)
    zero_p = p == 0
    zero_q = (q == 0) & ~zero_p
    out[zero_p] = 0.0 if x == 0 else -np.inf
    out[zero_q] = 0.0 if x == n else -np.inf
    rest = ~(zero_p | zero_q)
    if not rest.any():
        return out
    pr, qr_ = p[rest], q[rest]
    if x == 0:
        if n == 0:
            out[rest] = 0.0
        else:
            out[rest] = np.where(pr > qr_, n * np.log(qr_), n * np.log1p(-pr))
        return out
    if x == n:
        out[rest] = np.where(pr > qr_, n * np.log1p(-qr_), n * np.log(pr))
        return out
    if x < 0 or x > n:
        out[rest] = -np.inf
        return out
    lc = _stirlerr(n) - _stirlerr(x) - _stirlerr(n - x) - _bd0(x, n * pr) - _bd0(n - x, n * qr_)
    lf = _LN_2PI + math.log(x) + math.log1p(-x / n)
    out[rest] = lc - 0.5 * lf
    return out


# ---------------------------------------------------------------------------
# R optim(method = "Nelder-Mead") = nmmin (R 4.5.3 src/appl/optim.c)
# ---------------------------------------------------------------------------
def nmmin(fn, start, maxit=500, abstol=-np.inf, reltol=math.sqrt(_EPS),
          alpha=1.0, beta=0.5, gamma=2.0):
    """Exact port of R's Nelder-Mead; returns (par, value, fail, fncount)."""
    big = 1.0e+35
    bvec = [float(v) for v in start]
    n = len(bvec)
    if maxit <= 0:
        return np.array(bvec), fn(np.array(bvec)), 0, 0
    f = fn(np.array(bvec))
    if not math.isfinite(f):
        raise ValueError('function cannot be evaluated at initial parameters')
    fail = 0
    funcount = 1
    convtol = reltol * (abs(f) + reltol)
    n1 = n + 1
    C = n + 2
    P = [[0.0] * (n + 2) for _ in range(n + 1)]
    P[n1 - 1][0] = f
    for i in range(n):
        P[i][0] = bvec[i]
    L = 1
    size = 0.0
    step = 0.0
    for i in range(n):
        if 0.1 * abs(bvec[i]) > step:
            step = 0.1 * abs(bvec[i])
    if step == 0.0:
        step = 0.1
    for j in range(2, n1 + 1):
        for i in range(n):
            P[i][j - 1] = bvec[i]
        trystep = step
        while P[j - 2][j - 1] == bvec[j - 2]:
            P[j - 2][j - 1] = bvec[j - 2] + trystep
            trystep *= 10
        size += trystep
    oldsize = size
    calcvert = True

    def evaluate(vec):
        value = fn(np.array(vec))
        return value if math.isfinite(value) else big

    while True:
        if calcvert:
            for j in range(n1):
                if j + 1 != L:
                    for i in range(n):
                        bvec[i] = P[i][j]
                    f = evaluate(bvec)
                    funcount += 1
                    P[n1 - 1][j] = f
            calcvert = False
        VL = P[n1 - 1][L - 1]
        VH = VL
        H = L
        for j in range(1, n1 + 1):
            if j != L:
                f = P[n1 - 1][j - 1]
                if f < VL:
                    L = j
                    VL = f
                if f > VH:
                    H = j
                    VH = f
        if VH <= VL + convtol or VL <= abstol:
            break
        for i in range(n):
            temp = -P[i][H - 1]
            for j in range(n1):
                temp += P[i][j]
            P[i][C - 1] = temp / n
        for i in range(n):
            bvec[i] = (1.0 + alpha) * P[i][C - 1] - alpha * P[i][H - 1]
        f = evaluate(bvec)
        funcount += 1
        VR = f
        if VR < VL:
            P[n1 - 1][C - 1] = f
            for i in range(n):
                f = gamma * bvec[i] + (1 - gamma) * P[i][C - 1]
                P[i][C - 1] = bvec[i]
                bvec[i] = f
            f = evaluate(bvec)
            funcount += 1
            if f < VR:
                for i in range(n):
                    P[i][H - 1] = bvec[i]
                P[n1 - 1][H - 1] = f
            else:
                for i in range(n):
                    P[i][H - 1] = P[i][C - 1]
                P[n1 - 1][H - 1] = VR
        else:
            if VR < VH:
                for i in range(n):
                    P[i][H - 1] = bvec[i]
                P[n1 - 1][H - 1] = VR
            for i in range(n):
                bvec[i] = (1 - beta) * P[i][H - 1] + beta * P[i][C - 1]
            f = evaluate(bvec)
            funcount += 1
            if f < P[n1 - 1][H - 1]:
                for i in range(n):
                    P[i][H - 1] = bvec[i]
                P[n1 - 1][H - 1] = f
            elif VR >= VH:
                calcvert = True
                size = 0.0
                for j in range(n1):
                    if j + 1 != L:
                        for i in range(n):
                            P[i][j] = beta * (P[i][j] - P[i][L - 1]) + P[i][L - 1]
                            size += abs(P[i][j] - P[i][L - 1])
                if size < oldsize:
                    oldsize = size
                else:
                    fail = 10
                    break
        if not funcount <= maxit:
            break
    value = P[n1 - 1][L - 1]
    par = np.array([P[i][L - 1] for i in range(n)])
    if funcount > maxit:
        fail = 1
    return par, value, fail, funcount


# ---------------------------------------------------------------------------
# LINPACK dqrdc2 (no pivoting needed here) / dqrsl qty and complete Q
# ---------------------------------------------------------------------------
def linpack_qr(a):
    """Householder QR with R's dqrdc2 signs; returns (qr, qraux).  Columns with
    near-zero norm (the only case dqrdc2 pivots) are rejected by callers."""
    x = np.array(a, dtype=float, copy=True)
    n, p = x.shape
    qraux = np.sqrt((x * x).sum(axis=0))
    for l in range(min(n, p)):
        if l == n - 1:
            continue
        nrmxl = math.sqrt(_seqsum(x[l:, l] ** 2))
        if nrmxl == 0.0:
            continue
        if x[l, l] != 0.0:
            nrmxl = math.copysign(nrmxl, x[l, l])
        x[l:, l] *= 1.0 / nrmxl
        x[l, l] = 1.0 + x[l, l]
        for j in range(l + 1, p):
            t = -_seqsum(x[l:, l] * x[l:, j]) / x[l, l]
            x[l:, j] += t * x[l:, l]
        qraux[l] = x[l, l]
        x[l, l] = -nrmxl
    return x, qraux


def linpack_qty(qr, qraux, y, k=None):
    qr = np.array(qr, dtype=float, copy=True)
    y = np.array(y, dtype=float, copy=True)
    n = qr.shape[0]
    k = qr.shape[1] if k is None else k
    one = y.ndim == 1
    if one:
        y = y[:, None]
    ju = min(k, n - 1)
    for j in range(ju):
        if qraux[j] == 0.0:
            continue
        temp = qr[j, j]
        qr[j, j] = qraux[j]
        for c in range(y.shape[1]):
            t = -_seqsum(qr[j:, j] * y[j:, c]) / qr[j, j]
            y[j:, c] += t * qr[j:, j]
        qr[j, j] = temp
    return y[:, 0] if one else y


def linpack_qy(qr, qraux, y, k=None):
    qr = np.array(qr, dtype=float, copy=True)
    y = np.array(y, dtype=float, copy=True)
    n = qr.shape[0]
    k = qr.shape[1] if k is None else k
    ju = min(k, n - 1)
    for j in range(ju - 1, -1, -1):
        if qraux[j] == 0.0:
            continue
        temp = qr[j, j]
        qr[j, j] = qraux[j]
        for c in range(y.shape[1]):
            t = -_seqsum(qr[j:, j] * y[j:, c]) / qr[j, j]
            y[j:, c] += t * qr[j:, j]
        qr[j, j] = temp
    return y


def contrast_rotation(contrast):
    """``qr.Q(qr(cntrst), complete = TRUE)[, -1, drop = FALSE]``."""
    c = np.asarray(contrast, dtype=float).reshape(-1, 1)
    qr, qraux = linpack_qr(c)
    q = linpack_qy(qr, qraux, np.eye(len(c)), k=1)
    return q[:, 1:]


# ---------------------------------------------------------------------------
# splines::ns(x, df = 4, knots, intercept = TRUE) (Boundary.knots = range(x))
# ---------------------------------------------------------------------------
def ns_basis(x, knots):
    x = np.asarray(x, dtype=float)
    lo, hi = float(np.min(x)), float(np.max(x))
    aknots = np.sort(np.r_[[lo] * 4, np.asarray(knots, dtype=float), [hi] * 4])
    nb = len(aknots) - 4
    basis = np.empty((len(x), nb))
    const = np.empty((2, nb))
    for j in range(nb):
        coef = np.zeros(nb)
        coef[j] = 1.0
        spl = BSpline(aknots, coef, 3, extrapolate=True)
        basis[:, j] = spl(x)
        const[:, j] = spl.derivative(2)(np.array([lo, hi]))
    qr, qraux = linpack_qr(const.T)
    rotated = linpack_qty(qr, qraux, basis.T, k=2).T
    return rotated[:, 2:]


def lm_fit_coef(design, y):
    """``lm.fit(design, y)$coefficients`` for a full-rank design."""
    coef, *_ = np.linalg.lstsq(design, y, rcond=None)
    return coef


# ---------------------------------------------------------------------------
# matrixStats::weightedMedian and glmGamPoi::loc_median_fit
# ---------------------------------------------------------------------------
def weighted_median(x, w, interpolate):
    x = np.asarray(x, dtype=float)
    w = np.asarray(w, dtype=float)
    keep = w > 0
    x, w = x[keep], w[keep]
    nx = len(x)
    if nx == 0:
        return np.nan
    if nx == 1:
        return float(x[0])
    wtotal = _seqsum(w)
    order = np.argsort(x, kind='stable')
    xs = x[order]
    ws = w[order] / wtotal
    half = nx + 1
    wcum = np.empty(nx)
    acc = 0.0
    for ii in range(nx):
        tmp = ws[ii]
        acc += tmp
        if interpolate:
            wcum[ii] = acc - tmp / 2
            if wcum[ii] >= 0.5:
                half = ii
                break
        else:
            wcum[ii] = acc
            if acc > 0.5:
                half = ii
                break
    if half == 0 or half == nx:
        return float(xs[min(half, nx - 1)])
    if half == nx + 1:
        return float(xs[nx - 1])
    if interpolate:
        dx = xs[half] - xs[half - 1]
        Dy = wcum[half] - wcum[half - 1]
        dy = 0.5 - wcum[half]
        return float((dy / Dy) * dx + xs[half])
    wlow = wcum[half - 1]
    whigh = 1 - wlow
    if whigh > 0.5:
        return float(xs[half])
    return float(wlow * xs[half - 1] + whigh * xs[half])


def _r_seq(a, b, n):
    """``seq(a, b, length.out = n)`` (seq.default arithmetic)."""
    if n == 1:
        return np.array([a], dtype=float)
    by = (b - a) / (n - 1)
    out = a + np.arange(n) * by
    out[-1] = b
    return out


def loc_median_fit(x, y, npoints):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    npoints = min(len(x), max(1, npoints))
    if len(x) == 0:
        return np.zeros(0)
    order = np.argsort(x, kind='stable')
    oy = y[order]
    half = int(math.floor(npoints / 2))
    start = half + 1
    end = len(x) - half
    weights = stats.norm.pdf(_r_seq(-3., 3., half * 2 + 1))
    if end < start:
        wm = weighted_median(oy, stats.norm.pdf(_r_seq(-3., 3., len(x))), interpolate=True)
        return np.full(len(x), wm)
    res = np.full(len(x), np.nan)
    for idx in range(start, end + 1):                      # 1-based like R
        sel = oy[idx - half - 1: idx + half]
        res[idx - 1] = weighted_median(sel, weights, interpolate=False)
    res[:max(1, start - 1)] = res[start - 1]
    res[min(len(x), end + 1) - 1:] = res[end - 1]
    rank = np.empty(len(x), dtype=int)
    rank[order] = np.arange(len(x))
    return res[rank]


# ---------------------------------------------------------------------------
# glmGamPoi::variance_prior / overdispersion_shrinkage
# ---------------------------------------------------------------------------
def variance_prior(s2, df, covariate, abundance_trend):
    s2 = np.asarray(s2, dtype=float)
    ok = ~np.isnan(s2)
    if not ok.any():
        return dict(variance0=np.full(len(s2), np.nan), df0=np.nan, var_post=s2, converged=True)
    s2_sub = s2[ok]
    if np.all(s2_sub == 1):
        return dict(variance0=np.ones(len(s2)), df0=np.inf, var_post=s2, converged=True)
    if df <= 0:
        raise ValueError('All df must be positive')
    if np.any(s2_sub <= 0):
        raise ValueError('All s2 must be positive')

    def objective(par):
        vals = r_df_log(s2_sub / math.exp(par[0]), df, math.exp(par[1])) - par[0]
        vals = vals[~np.isnan(vals)]
        return -math.fsum(vals)
    par, _, fail, _ = nmmin(objective, [0.0, 0.0])
    variance0 = np.full(len(s2_sub), math.exp(par[0]))
    df0 = math.exp(par[1])
    trend_used = False
    cov = np.asarray(covariate, dtype=float)
    if abundance_trend and len(s2_sub) >= 10 and np.sum(cov > 1e-8) >= 10:
        cov_sub = cov[ok]
        with np.errstate(divide='ignore'):
            log_cov = np.log(cov_sub)
        not_zero = cov_sub > 1e-8
        lo, hi = float(np.min(log_cov[not_zero])), float(np.max(log_cov[not_zero]))
        knots = lo + np.array([1 / 3, 2 / 3]) * (hi - lo)
        design = ns_basis(log_cov[not_zero], knots)
        init = lm_fit_coef(design, np.log(s2_sub[not_zero]))
        target = s2_sub[not_zero]

        def objective_trend(par):
            v0 = np.exp(design @ par[:4])
            vals = r_df_log(target / v0, df, math.exp(par[4])) - np.log(v0)
            vals = vals[~np.isnan(vals)]
            return -math.fsum(vals)
        par, _, fail, _ = nmmin(objective_trend, list(init) + [0.0], maxit=5000)
        variance0[not_zero] = np.exp(design @ par[:4])
        df0 = math.exp(par[4])
        trend_used = True
    var_post = np.full(len(s2), np.nan)
    var_post[ok] = (df0 * variance0 + df * s2_sub) / (df0 + df)
    v0_full = np.full(len(s2), np.nan)
    v0_full[ok] = variance0
    return dict(variance0=v0_full, df0=df0, var_post=var_post, converged=fail == 0,
                trend=trend_used)


def overdispersion_shrinkage(disp_est, gene_means, df, ql_disp_trend, npoints):
    disp_est = np.asarray(disp_est, dtype=float)
    gene_means = np.asarray(gene_means, dtype=float)
    est = ~(np.isnan(disp_est) | np.isnan(gene_means))
    trend = np.full(len(disp_est), np.nan)
    trend[est] = loc_median_fit(gene_means[est], disp_est[est], npoints)
    ql_disp = (1 + gene_means * disp_est) / (1 + gene_means * trend)
    prior = variance_prior(ql_disp, df, gene_means, ql_disp_trend)
    return dict(dispersion_trend=trend, ql_disp_estimate=ql_disp,
                ql_disp_trend=prior['variance0'], ql_disp_shrunken=prior['var_post'],
                ql_df0=prior['df0'], prior_converged=prior['converged'])


# ---------------------------------------------------------------------------
# Cox-Reid adjusted overdispersion MLE (overdispersion.cpp score function)
# ---------------------------------------------------------------------------
def _cr_score(y, mu, log_theta, X, sum_y, sum_prod_y, max_y):
    theta = math.exp(log_theta)
    theta_neg1 = 1.0 / theta
    w = 1.0 / (1.0 / mu + theta)
    dw = -1 * w * w
    b = X.T @ (X * w[:, None])
    db = X.T @ (X * dw[:, None])
    b_inv = np.linalg.inv(b + np.eye(b.shape[0]) * 1e-6)
    cr_term = -0.5 * np.trace(b_inv @ db) * _CR
    corr = sum_prod_y / (2 * theta_neg1) if theta_neg1 > 1e5 else 0.0
    if max_y * 1e6 < theta_neg1:
        digamma_term = sum_y - corr
    else:
        digamma_term = _seqsum(special.digamma(y + theta_neg1))
        digamma_term -= len(y) * float(special.digamma(theta_neg1))
        digamma_term *= theta_neg1
        digamma_term = min(digamma_term, sum_y - corr)
    mu_theta = mu * theta
    with np.errstate(divide='ignore', invalid='ignore'):
        inv = 1 / (1 + mu_theta)
        suggest = np.log(1 + mu_theta) - mu / (mu + theta_neg1)
        mid = np.maximum(np.minimum(suggest, mu_theta * mu_theta * inv), mu_theta * mu_theta * (inv - 0.5))
        part = np.where(mu_theta < 1e-10, mu_theta * mu_theta * (1 / (1 + mu_theta) - 0.5),
                        np.where(mu_theta < 1e-4, mid, suggest))
    ll_part = _seqsum(part + y / (mu + theta_neg1)) * theta_neg1
    return ll_part - digamma_term + cr_term * theta


def _overdispersion_one(y, mu, X):
    """Root of the glmGamPoi score in log(theta); 0 when R returns 0."""
    if np.all(y == 0):
        return 0.0
    mu = np.where(mu == 0, 1e-6, mu)
    sum_y = _seqsum(y)
    sum_prod_y = _seqsum((y - 1) * y)
    max_y = float(np.max(y))

    def score(lt):
        return _cr_score(y, mu, lt, X, sum_y, sum_prod_y, max_y)
    lo_bound, hi_bound = math.log(1e-16), math.log(1e16)
    if score(math.log(1e-8)) < 0:
        return 0.0
    m = float(np.mean(y))
    start = (float(np.var(y, ddof=1)) - m) / m ** 2 if len(y) > 1 else np.nan
    if not np.isfinite(start) or start <= 0:
        start = 0.5
    s0 = min(max(math.log(start), lo_bound), hi_bound)
    grid = np.arange(math.log(1e-8), hi_bound + 0.5, 0.5)
    grid[-1] = min(grid[-1], hi_bound)
    vals = np.array([score(g) for g in grid])
    roots = []
    for a, b, fa, fb in zip(grid[:-1], grid[1:], vals[:-1], vals[1:]):
        if fa > 0 and fb <= 0:
            roots.append((a, b))
    if not roots:
        return math.exp(hi_bound) if vals[-1] > 0 else math.exp(lo_bound)
    a, b = min(roots, key=lambda ab: min(abs(ab[0] - s0), abs(ab[1] - s0)))
    if score(b) == 0:
        return math.exp(b)
    root = brentq(score, a, b, xtol=1e-15, rtol=4 * _EPS, maxiter=500)
    return math.exp(root)


def overdispersion_mle(Y, Mu, X):
    """Per-gene Cox-Reid overdispersion MLE.

    One-column designs (``X.shape[1] == 1``): the Cox-Reid matrix is 1 x 1, so
    the pivoted-LU defect cannot occur and R's objective is correct; delegate
    to the exact glmGamPoi 1.26.0 / R 4.6.2 ``nlminb`` port
    (:mod:`sctidy._kernels.glmgampoi_overdisp`).  Designs with more columns (TrajDE)
    keep the documented score-root decision (:func:`_overdispersion_one`).
    """
    X = np.asarray(X, dtype=float)
    if X.ndim == 2 and X.shape[1] == 1:
        from sctidy._kernels.glmgampoi_overdisp import overdispersion_mle_intercept
        return overdispersion_mle_intercept(Y, Mu, True, 200, model_matrix=X)['estimate']
    return np.array([_overdispersion_one(Y[g], Mu[g], X) for g in range(Y.shape[0])])


# ---------------------------------------------------------------------------
# Beta estimation
# ---------------------------------------------------------------------------
def _gp_deviance(y, mu, theta):
    with np.errstate(divide='ignore', invalid='ignore'):
        if theta < 1e-6:
            dev = np.where(y == 0, 2.0 * mu, np.maximum(2.0 * (y * np.log(y / mu) - (y - mu)), 0.0))
        else:
            s1 = y * np.log((mu + y * mu * theta) / (y + y * mu * theta))
            s2 = 1.0 / theta * np.log((1 + mu * theta) / (1 + y * theta))
            dev = np.where(y == 0, 2.0 / theta * np.log(1 + mu * theta),
                           np.maximum(-2.0 * (s1 - s2), 0.0))
    return dev


def gp_deviance_sum(y, mu, theta):
    return _seqsum(_gp_deviance(y, mu, theta))


def _calc_mu(X, beta, exp_off):
    return np.clip(np.exp(X @ beta) * exp_off, 1e-50, 1e50)


def lte_n_equal_rows(X, n, tol=1e-10):
    refs = []
    for row in X:
        if not any(np.sum(np.abs(row - r)) < tol for r in refs):
            refs.append(row)
            if len(refs) > n:
                return False
    return True


def get_row_groups(X, tol=1e-10):
    refs, groups = [], np.empty(X.shape[0], dtype=int)
    for i, row in enumerate(X):
        for k, r in enumerate(refs):
            if np.sum(np.abs(row - r)) < tol:
                groups[i] = k
                break
        else:
            groups[i] = len(refs)
            refs.append(row)
    return groups


def estimate_betas_roughly(Y, X, ridge):
    """Ridge-augmented LS of log(Y + 1) (offset 0); solution is QR-invariant."""
    aug = np.vstack([X, ridge])
    z = np.log(Y + 1.0).T
    z = np.vstack([z, np.zeros((ridge.shape[0], Y.shape[0]))])
    q, r = np.linalg.qr(aug)
    return np.linalg.solve(r, q.T @ z).T


def fisher_scoring(Y, X, thetas, beta_init, ridge, tol=1e-8, max_rel_mu_change=1e5, max_iter=1000):
    n, p = X.shape
    exp_off = np.ones(n)
    target = np.zeros(ridge.shape[1])
    ridge_sq = ridge.T @ ridge
    helper = math.sqrt(n) * ridge
    ext_X = np.vstack([X, helper])
    extra = ridge.shape[0]
    betas = np.array(beta_init, dtype=float, copy=True)
    iters = np.zeros(Y.shape[0], dtype=int)
    devs = np.full(Y.shape[0], np.nan)
    for g in range(Y.shape[0]):
        y = Y[g]
        theta = thetas[g]
        b = betas[g].copy()
        if np.isnan(b).any() or np.isnan(theta):
            betas[g] = np.nan
            continue
        mu = _calc_mu(X, b, exp_off)

        def penalty(bv):
            d = bv - target
            return n * float(d @ ridge_sq @ d)
        dev_old = gp_deviance_sum(y, mu, theta) + penalty(b)
        for _ in range(max_iter):
            iters[g] += 1
            w_sqrt = np.sqrt(mu / (1.0 + theta * mu))
            ext_w = np.r_[w_sqrt, np.ones(extra)]
            resid = np.r_[(y - mu) / mu, -helper @ (b - target)]
            q, r = np.linalg.qr(ext_X * ext_w[:, None])
            step = np.linalg.solve(np.triu(r), (q * ext_w[:, None]).T @ resid)
            # decrease_deviance_plus_ridge
            speed = 1.0
            line_iter = 0
            b = b + step
            mu_old = mu
            while True:
                mu = _calc_mu(X, b, exp_off)
                dev = gp_deviance_sum(y, mu, theta) + penalty(b)
                conv = abs(dev - dev_old) / (abs(dev) + 0.1)
                rel = np.max(mu / mu_old)
                if (dev < dev_old and rel < max_rel_mu_change) or conv < tol:
                    break
                if line_iter >= 100:
                    dev = np.nan
                    break
                speed /= 2.0
                b = b - step * speed
                line_iter += 1
            conv = abs(dev - dev_old) / (abs(dev) + 0.1)
            dev_old = dev
            if np.isnan(conv):
                b = np.full(p, np.nan)
                iters[g] = max_iter
                break
            if conv < tol:
                break
        betas[g] = b
        devs[g] = dev_old
    return betas, iters, devs


def fit_one_group(Y, thetas, beta_start, tol=1e-8, max_iter=100):
    out = np.empty(Y.shape[0])
    devs = np.empty(Y.shape[0])
    for g in range(Y.shape[0]):
        y, theta, beta = Y[g], thetas[g], beta_start[g]
        if np.isnan(beta) or np.isnan(theta):
            out[g] = devs[g] = np.nan
            continue
        it = 0
        while it < max_iter:
            if np.all(y == 0):
                beta = -np.inf
                break
            mu = np.exp(beta + np.zeros_like(y))
            denom = 1.0 + mu * theta
            dl = _seqsum((y - mu) / denom)
            ddl = _seqsum(mu * (1.0 + y * theta) / denom / denom)
            step = dl / ddl
            beta += step
            if abs(step) < tol or np.isnan(beta):
                break
            it += 1
        if it == max_iter or np.isnan(beta):
            raise ValueError('group-wise beta Newton did not converge (glmGamPoi falls back to '
                             'optimize(); not ported)')
        out[g] = beta
        devs[g] = gp_deviance_sum(y, np.exp(beta + np.zeros_like(y)), theta)
    return out, devs


def fit_groupwise(Y, X, thetas, groups, beta_mat_init=None):
    uniq = list(dict.fromkeys(groups.tolist()))
    first = np.array([int(np.flatnonzero(groups == gr)[0]) for gr in uniq])
    if beta_mat_init is None:
        with np.errstate(divide='ignore'):          # all-zero groups: log(0) = -Inf as in R
            init = np.column_stack([np.log(Y[:, groups == gr].mean(axis=1)) for gr in uniq])
    else:
        init = beta_mat_init @ X[first].T
    cols, devs = [], np.zeros(Y.shape[0])
    for k, gr in enumerate(uniq):
        beta, dev = fit_one_group(Y[:, groups == gr], thetas, init[:, k])
        cols.append(beta)
        devs = devs + dev
    beta_groups = np.maximum(np.column_stack(cols), -1e8)
    Beta = np.linalg.solve(X[first], beta_groups.T).T
    return Beta, devs


def _ridge_minimal(ridge, n):
    minimal = 1e-10 / n
    ridge = np.array(ridge, dtype=float, copy=True)
    d = min(ridge.shape)
    for i in range(d):
        if abs(ridge[i, i]) < minimal:
            ridge[i, i] = minimal
    return ridge


def _fit_betas(Y, X, thetas, ridge, beta_init=None):
    groups = get_row_groups(X) if lte_n_equal_rows(X, X.shape[1]) else None
    if groups is not None and np.any(ridge > 1e-10):
        groups = None
    if groups is not None:
        return fit_groupwise(Y, X, thetas, groups, beta_init)
    if beta_init is None:
        beta_init = estimate_betas_roughly(Y, X, ridge)
    betas, iters, devs = fisher_scoring(Y, X, thetas, beta_init, ridge)
    if np.any(iters == 1000):
        raise ValueError('Fisher scoring did not converge for some genes (glmGamPoi falls back to '
                         'BFGS optim; not ported)')
    return betas, devs


def glm_gp(Y, X):
    """glm_gp(Y, design = X, size_factors = FALSE) with default dispersion handling."""
    Y = np.asarray(Y, dtype=float)
    X = np.asarray(X, dtype=float)
    n, p = X.shape
    if p >= n:
        raise ValueError('The model_matrix has more columns than there are samples')
    if np.linalg.matrix_rank(X) < p:
        raise ValueError("The model matrix seems degenerate ('matrix_rank(model_matrix) < ncol(model_matrix)')")
    minimal = 1e-10 / n
    ridge = np.diag(np.full(p, minimal))
    # moments dispersion estimate (xim = 1 for zero offset)
    with np.errstate(divide='ignore', invalid='ignore'):
        bm = Y.mean(axis=1)
        bv = Y.var(axis=1, ddof=1)
        disp_init = (bv - bm) / bm ** 2
    disp_init = np.where(np.isnan(disp_init) | (disp_init < 0), 0.0, disp_init)
    Beta, _ = _fit_betas(Y, X, disp_init, ridge)
    # R calculate_mu(): exp(Beta %*% t(X) + offset), no clamping (unlike C++).
    with np.errstate(over='ignore'):
        Mu = np.exp(Beta @ X.T)
    disp_est = overdispersion_mle(Y, Mu, X)
    G = Y.shape[0]
    shrink = overdispersion_shrinkage(disp_est, Mu.mean(axis=1), n - p,
                                      ql_disp_trend=G >= 100, npoints=max(0.1 * G, 100))
    disp_latest = shrink['dispersion_trend']
    Beta, devs = _fit_betas(Y, X, disp_latest, ridge, beta_init=Beta)
    with np.errstate(over='ignore'):
        Mu = np.exp(Beta @ X.T)
    return dict(Beta=Beta, overdispersions=disp_est, shrinkage=shrink, deviances=devs, Mu=Mu,
                ridge=ridge, model_matrix=X)


def test_de_contrast(fit, Y, coef_index, max_lfc=10):
    X = fit['model_matrix']
    n, p = X.shape
    cntrst = np.zeros(p)
    cntrst[coef_index] = 1.0
    rot = contrast_rotation(cntrst)
    reduced = X @ rot
    reduced_ridge = _ridge_minimal(fit['ridge'] @ rot, n)
    lfc = fit['Beta'] @ cntrst / math.log(2)
    lfc = np.clip(lfc, -max_lfc, max_lfc)
    disp_trend = fit['shrinkage']['dispersion_trend']
    _, dev_alt = _fit_betas(np.asarray(Y, dtype=float), reduced, disp_trend, reduced_ridge)
    lr = dev_alt - fit['deviances']
    df_test = p - reduced.shape[1]
    shrink = fit['shrinkage']
    df_fit = shrink['ql_df0'] + (n - p)
    f_stat = lr / df_test / shrink['ql_disp_shrunken']
    if np.isinf(df_fit):
        pval = stats.chi2.sf(f_stat * df_test, df_test)
    else:
        pval = stats.f.sf(f_stat, df_test, df_fit)
    pval = np.where(np.isnan(f_stat), np.nan, pval)
    adj = p_adjust_bh(pval)
    return dict(pval=pval, adj_pval=adj, f_statistic=f_stat, df1=float(df_test), df2=df_fit, lfc=lfc)


def p_adjust_bh(p):
    p = np.asarray(p, dtype=float)
    out = np.full(len(p), np.nan)
    ok = ~np.isnan(p)
    pv = p[ok]
    m = len(pv)
    if m == 0:
        return out
    i = np.arange(m, 0, -1)
    o = np.argsort(-pv, kind='stable')
    ro = np.empty(m, dtype=int)
    ro[o] = np.arange(m)
    adj = np.minimum(1.0, np.minimum.accumulate(m / i * pv[o]))[ro]
    out[ok] = adj
    return out
