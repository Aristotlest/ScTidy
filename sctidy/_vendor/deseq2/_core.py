"""Native port of the DESeq2 1.54.0 Wald pipeline used by the pseudobulk DESeq2 route (private).

``deseq2_wald`` reproduces

    DESeq(dds, test = "Wald", fitType = "parametric", sfType = "poscounts", betaPrior = FALSE,
          minReplicatesForReplace = 7, useT = FALSE, minmu = 0.5, quiet = TRUE)
    results(dds, contrast = <numeric>, alpha, cooksCutoff = <default>, independentFiltering = TRUE,
            pAdjustMethod = "BH")

for an explicit full-rank model matrix (R/core.R ``DESeq``, ``estimateDispersionsGeneEst``,
``estimateDispersionsFit``, ``estimateDispersionsMAP``, ``nbinomWaldTest``, ``refitWithoutOutliers``,
``replaceOutliers``, ``calculateCooksDistance``, ``robustMethodOfMomentsDisp``; R/fitNbinomGLMs.R
``fitNbinomGLMs``, ``fitNbinomGLMsOptim``; R/results.R ``results``, ``cleanContrast``, ``getContrast``,
``contrastAllZeroNumeric``, ``pvalueAdjustment``, ``filtered_p``; see ``SOURCE_MANIFEST.json``).

Reused scTidy ports: ``poscounts`` size factors (:mod:`sctidy._kernels.deseq2_size_factors`), ``varLogDispEsts``,
the prior variance and the Gamma deviance/validity helpers (:mod:`sctidy._kernels.deseq2_dispersion`),
R ``sum``/``mean``/
``quantile``/``p.adjust`` (:mod:`sctidy._r.stats`), matrixStats ``rowVars`` and base ``rowMeans``
(:mod:`sctidy._kernels.glmgampoi_overdisp`) and R ``lowess`` (:mod:`sctidy._vendor.limma.utils`).  The C++
kernels are in :mod:`._kernels`, R's ``optim(method = "L-BFGS-B")`` in :mod:`._lbfgsb`, the nmath
densities in :mod:`._nmath`.

When the parametric trend fails, DESeq2 switches to ``fitType = "local"`` (``localDispersionFit``, R/core.R
2214): the locfit 1.5-9.12 fit and its prediction are ported in :mod:`._locfit`; a ``UserWarning`` carries
DESeq2's note and the result records ``type = 'local'``.  ``fitType`` is not selectable (the route requests
``"parametric"``).  Observation weights, ``betaPrior = TRUE``, LRT and ``useT`` are out of scope.

Operation order: the R-side BLAS/LAPACK/LINPACK calls follow the oracle build (R 4.6.2 with OpenBLAS 0.3.34,
SkylakeX kernels; Armadillo 15.8 in DESeq2.cpp): LINPACK ``dqrdc2``/``dqrsl`` for ``qr``/``qr.Q``/``qr.qy``
(:mod:`._linpack`), R ``matprod`` as ``dgemm``/``dgemv`` with the measured kernel order (:func:`matprod`), and
the kernel models listed in :mod:`._kernels`.  ``parametricDispersionFit`` (R/core.R) is ported here with R
``glm.fit`` (stats/R/glm.R, Gamma(identity)) on ``Cdqrls`` (LINPACK ``dqrls``: ``dqrdc2`` plus ``dqrsl`` job
1110) and the R build's ``ddot`` order (the SciPy BLAS ``ddot`` used by the former PyDESeq2-route trend
helper differed from it beyond 31 elements and moved trend coefficients by one ulp).  Rounding-level differences from R remain where an operation
order is not modelled (``inv`` of more than nine coefficients,
``solve`` through NumPy's ``dgesv``), and in ``qf`` (Cook's cutoff, via SciPy's incomplete-beta inverse).

Licences: DESeq2 is LGPL (>= 3); the R parts (stats ``optim``/L-BFGS-B, nmath) are GPL (>= 2).
"""
import math
import warnings

import numpy as np

from sctidy._r.stats import r_mean, r_sum, r_quantile7, p_adjust

__all__ = ['deseq2_wald', 'VERSION', 'BACKEND', 'DISPERSION_RULE']

VERSION = '1.54.0'
BACKEND = 'native DESeq2 1.54.0 port (sctidy._vendor.deseq2)'
DISPERSION_RULE = (
    'DESeq2 1.54.0 estimateDispersionsFit(fitType="parametric") on dispGeneEst > 100*minDisp '
    '(Gamma-identity glm IRLS from c(0.1, 1)); when it fails, DESeq2\'s automatic fitType="local" '
    'substitution: localDispersionFit, locfit 1.5-9.12 (logDisps ~ logMeans, weights = means, default '
    'nn 0.7 tricube degree-2 local likelihood on an adaptive tree, cut 0.8) and exp(predict()); prior variance as '
    'estimateDispersionsPriorVar (mad^2 - trigamma((m-p)/2), >= 0.25; KL simulation when m-p <= 3); '
    'MAP dispersions as estimateDispersionsMAP (outlierSD = 2)'
)
MIN_DISP = 1e-8
KAPPA_0 = 1.0
DISP_TOL = 1e-6
MAXIT = 100
BETA_TOL = 1e-8
LARGE = 30.0
_LOG2 = math.log(2.0)
_LOG2E = math.log2(math.exp(1.0))

_KERNELS = {}


def _identity(fn):
    return fn


def _default_backend():
    from sctidy._kernels import glmgampoi_overdisp as G
    return G._default_backend()


def kernels(backend=None):
    """Build (once) and return the kernel dict for ``'numba'`` or ``'python'``."""
    name = backend or _default_backend()
    k = _KERNELS.get(name)
    if k is not None:
        return k
    from sctidy._kernels import glmgampoi_overdisp as G
    from sctidy._vendor.deseq2 import _kernels, _nmath
    from sctidy._vendor.deseq2._blas import C_DNRM2, c_pow, fma
    g = G._backend(name)
    if name == 'numba':
        from numba import njit
        jit = njit(cache=False)
        nm = _nmath.build(jit, G._C_LGAMMA, g['r_lgammafn'])
    else:
        jit = _identity
        nm = _nmath.build(jit, G._python_lgamma(), g['r_lgammafn'])
    k = _kernels.build(jit, fma, g['r_lgammafn'], g['digamma'], nm['dnbinom_mu_log'],
                       c_pow if name == 'numba' else math.pow, C_DNRM2)
    k.update(nm)
    from sctidy._vendor.deseq2 import _locfit
    k.update(_locfit.build(jit))

    @jit
    def gemm_chain(a, b, plain):
        # a %*% b as BLAS dgemm('N', 'N') in OpenBLAS 0.3.34 (SkylakeX), measured against the oracle R's
        # library: every entry is a fused multiply-add chain from 0 over the inner dimension, except that
        # the small-matrix kernel (M * N * K <= 1e6) with K >= 16 computes the last M % 8 rows, when that is
        # 1 to 4, as dot products with 8 fma lanes (lane i % 8) reduced as ((0+1)+(2+3))+((4+5)+(6+7)) for
        # columns in blocks of 4 and, when M % 8 is 1 to 3, as ((0+4)+(2+6))+((1+5)+(3+7)) for the last N % 4
        # columns.
        # R's simple_matprod (an operand with NaN/Inf) is a plain double sum.
        n, kk = a.shape
        m = b.shape[1]
        out = np.empty((n, m))
        tail = n % 8
        first_dot = n
        if (not plain) and kk >= 16 and 1 <= tail <= 4 and float(n) * float(m) * float(kk) <= 1e6:
            first_dot = n - tail
        first_b = m - m % 4 if tail < 4 else m
        acc = np.zeros(8)
        for i in range(n):
            for j in range(m):
                if i >= first_dot:
                    for c in range(8):
                        acc[c] = 0.0
                    for c in range(kk):
                        acc[c % 8] = fma(a[i, c], b[c, j], acc[c % 8])
                    if j < first_b:
                        out[i, j] = ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]))
                    else:
                        out[i, j] = ((acc[0] + acc[4]) + (acc[2] + acc[6])) + ((acc[1] + acc[5]) + (acc[3] + acc[7]))
                    continue
                s = 0.0
                for c in range(kk):
                    if plain:
                        s = s + a[i, c] * b[c, j]
                    else:
                        s = fma(a[i, c], b[c, j], s)
                out[i, j] = s
        return out

    nrm2 = k['nrm2']

    @jit
    def ddot_r(x, y):
        # OpenBLAS 0.3.34 ddot (SkylakeX, unit stride): see sctidy._vendor.deseq2._blas (ddot_seq)
        n = x.shape[0]
        n1 = n & -16
        n32 = n1 & -32
        s = 0.0
        if n1 > 0:
            acc = np.zeros((4, 8))
            a = np.zeros((4, 4))
            for b in range(0, n32, 32):
                for q in range(4):
                    for lane in range(8):
                        i = b + 8 * q + lane
                        acc[q, lane] = fma(x[i], y[i], acc[q, lane])
            if n32 > 0:
                for q in range(4):
                    for j in range(4):
                        a[q, j] = acc[q, j] + acc[q, j + 4]
            for b in range(n32, n1, 16):
                for q in range(4):
                    for j in range(4):
                        i = b + 4 * q + j
                        a[q, j] = fma(x[i], y[i], a[q, j])
            t0 = ((a[0, 0] + a[1, 0]) + a[2, 0]) + a[3, 0]
            t1 = ((a[0, 1] + a[1, 1]) + a[2, 1]) + a[3, 1]
            t2 = ((a[0, 2] + a[1, 2]) + a[2, 2]) + a[3, 2]
            t3 = ((a[0, 3] + a[1, 3]) + a[2, 3]) + a[3, 3]
            s = (t0 + t2) + (t1 + t3)
        n4 = n1 + ((n - n1) & -4)
        for i in range(n1, n4):
            s = s + y[i] * x[i]
        for i in range(n4, n):
            s = fma(y[i], x[i], s)
        return s

    @jit
    def dqrls(xin, y, tol):
        # R Cdqrls coefficients for one response (src/appl/dqrls.f): LINPACK dqrdc2 (src/appl/dqrdc2.f) and
        # dqrsl job 1110 (src/appl/dqrsl.f: Q'y, then b by back substitution; b past the rank is 0), with
        # ddot/daxpy/dnrm2/dscal in the oracle operation order.  Returns (b, rank, pivot 0-based).
        x = xin.copy()
        n, p = x.shape
        qraux = np.zeros(p)
        work0 = np.zeros(p)
        work1 = np.zeros(p)
        jpvt = np.arange(p)
        for j in range(p):
            qraux[j] = nrm2(x[:, j].copy())
            work0[j] = qraux[j]
            work1[j] = qraux[j] if qraux[j] != 0.0 else 1.0
        lup = min(n, p)
        k = p + 1
        for l in range(1, lup + 1):
            L = l - 1
            while not (l >= k or qraux[L] >= work1[L] * tol):
                col = x[:, L].copy()
                i0, t0, w0, w1 = jpvt[L], qraux[L], work0[L], work1[L]
                for j in range(L, p - 1):
                    x[:, j] = x[:, j + 1]
                    jpvt[j] = jpvt[j + 1]
                    qraux[j] = qraux[j + 1]
                    work0[j] = work0[j + 1]
                    work1[j] = work1[j + 1]
                x[:, p - 1] = col
                jpvt[p - 1], qraux[p - 1], work0[p - 1], work1[p - 1] = i0, t0, w0, w1
                k -= 1
            if l == n:
                continue
            nrmxl = nrm2(x[L:, L].copy())
            if nrmxl == 0.0:
                continue
            if x[L, L] != 0.0:
                nrmxl = math.copysign(abs(nrmxl), x[L, L])
            sc = 1.0 / nrmxl
            for i in range(L, n):
                x[i, L] = sc * x[i, L]
            x[L, L] = 1.0 + x[L, L]
            for J in range(l, p):
                t = -ddot_r(x[L:, L].copy(), x[L:, J].copy()) / x[L, L]
                for i in range(L, n):
                    x[i, J] = fma(t, x[i, L], x[i, J])
                if qraux[J] != 0.0:
                    r = abs(x[L, J]) / qraux[J]
                    tt = max(1.0 - r * r, 0.0)
                    if abs(tt) >= 1e-6:
                        qraux[J] = qraux[J] * math.sqrt(tt)
                    else:
                        qraux[J] = nrm2(x[l:, J].copy())
                        work0[J] = qraux[J]
            qraux[L] = x[L, L]
            x[L, L] = -nrmxl
        k = min(k - 1, n)
        qty = y.copy()
        b = np.zeros(p)
        ju = min(k, n - 1)
        if ju == 0:
            if k > 0 and x[0, 0] != 0.0:
                b[0] = y[0] / x[0, 0]
            return b, k, jpvt
        for j in range(ju):
            if qraux[j] != 0.0:
                temp = x[j, j]
                x[j, j] = qraux[j]
                t = -ddot_r(x[j:, j].copy(), qty[j:].copy()) / x[j, j]
                for i in range(j, n):
                    qty[i] = fma(t, x[i, j], qty[i])
                x[j, j] = temp
        for j in range(k):
            b[j] = qty[j]
        for jj in range(k):
            j = k - 1 - jj
            if x[j, j] == 0.0:
                break
            b[j] = b[j] / x[j, j]
            t = -b[j]
            for i in range(j):
                b[i] = fma(t, x[i, j], b[i])
        return b, k, jpvt

    k['gemm_chain'] = gemm_chain
    k['ddot_r'] = ddot_r
    k['dqrls'] = dqrls
    k['backend'] = name
    _KERNELS[name] = k
    return k


# ---------------------------------------------------------------------------
# R arithmetic helpers
# ---------------------------------------------------------------------------
def _row_sums(a):
    """base ``rowSums`` of a double matrix (long-double accumulation)."""
    a = np.asarray(a, dtype=float)
    return np.cumsum(a.astype(np.longdouble), axis=1)[:, -1].astype(float)


def _row_means(a):
    from sctidy._kernels.glmgampoi_overdisp import _r_rowmeans
    return _r_rowmeans(a)


def _row_vars(a):
    from sctidy._kernels.glmgampoi_overdisp import _ms_var
    return np.array([_ms_var(np.asarray(r, dtype=float)) for r in a])


def _vlog(v):
    v = np.asarray(v, dtype=float)
    return np.array([math.log(t) if t > 0 else (-math.inf if t == 0 else math.nan) for t in v.ravel()]
                    ).reshape(v.shape)


def _exp1(t):
    try:
        return math.exp(t)
    except OverflowError:
        return math.inf


def _vexp(v):
    """Elementwise C library ``exp`` (R's ``exp``); overflow gives ``inf``."""
    v = np.asarray(v, dtype=float)
    return np.array([_exp1(t) for t in v.ravel()]).reshape(v.shape)


def _psort(x, lo, hi, k):
    """R ``rPsort2`` (sort.c): partial quicksort so that ``x[k]`` is in place."""
    L, R = lo, hi
    while L < R:
        v = x[k]
        i, j = L, R
        while i <= j:
            while x[i] < v:
                i += 1
            while v < x[j]:
                j -= 1
            if i <= j:
                x[i], x[j] = x[j], x[i]
                i += 1
                j -= 1
        if j < k:
            L = i
        if k < i:
            R = j


def _psort0(x, lo, hi, ind):
    """R ``Psort0`` (sort.c) for 1-based sorted partial indices ``ind``."""
    if len(ind) < 1 or hi - lo < 1:
        return
    if len(ind) <= 1:
        _psort(x, lo, hi, ind[0] - 1)
        return
    mid = (lo + hi) // 2
    this = 0
    for i, v in enumerate(ind):
        if v - 1 <= mid:
            this = i
    z = ind[this] - 1
    _psort(x, lo, hi, z)
    _psort0(x, lo, z - 1, ind[:this])
    _psort0(x, z + 1, hi, ind[this + 1:])


def _trim_mean(values, trim):
    """R ``mean(x, trim = trim)`` (mean.default, finite x)."""
    x = [float(v) for v in values]
    n = len(x)
    if trim > 0 and n:
        if trim >= 0.5:
            s = sorted(x)
            h = (n + 1) // 2
            return s[h - 1] if n % 2 else r_mean(s[h - 1:h + 1])
        lo = int(math.floor(n * trim)) + 1
        hi = n + 1 - lo
        _psort0(x, 0, n - 1, sorted(set([lo, hi])))
        x = x[lo - 1:hi]
    return r_mean(x)


def _r_num(v):
    """``as.character`` of a double as used by ``paste0`` (15 significant digits)."""
    if v == int(v) and abs(v) < 1e15:
        return str(int(v))
    return '%.15g' % v


def _row_keys(x, sep):
    return [sep.join(_r_num(float(v)) for v in row) for row in x]


def n_or_more_in_cell(x, n):
    """DESeq2 ``nOrMoreInCell``: samples whose design row occurs at least ``n`` times."""
    keys = _row_keys(x, '_')
    counts = {}
    for k in keys:
        counts[k] = counts.get(k, 0) + 1
    return np.array([counts[k] >= n for k in keys])


def qf(p, df1, df2):
    """R ``qf(p, df1, df2)`` (lower tail) through its beta-quantile identity."""
    from scipy import special
    x = float(special.betaincinv(df2 / 2.0, df1 / 2.0, 1.0 - p))
    return (1.0 / x - 1.0) * (df2 / df1)


# ---------------------------------------------------------------------------
# Least-squares pieces (LINPACK/LAPACK in R; rounding-level here)
# ---------------------------------------------------------------------------
def matprod(K, a, b):
    """R ``a %*% b`` for double matrices (``matprod`` in src/main/array.c, default mode): ``dgemv`` when one
    operand is a vector, else ``dgemm`` (:func:`kernels` ``gemm_chain``); with NaN/Inf a plain sum."""
    a = np.ascontiguousarray(a, dtype=float)
    b = np.ascontiguousarray(b, dtype=float)
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        return K['gemm_chain'](a, b, True)
    if b.shape[1] == 1:                                   # dgemv('N')
        return K['dgemv_n'](a, np.ascontiguousarray(b[:, 0]))[:, None]
    if a.shape[0] == 1:                                   # dgemv('T') of t(b)
        return K['gemv_t'](b, np.ascontiguousarray(a[0]))[None, :]
    return K['gemm_chain'](a, b, False)


def _solve(a, b=None):
    """R ``solve(a, b)`` (LAPACK ``dgesv``; NumPy's OpenBLAS ``dgesv`` matches R's bitwise on the oracle
    machine for the small systems used here)."""
    a = np.asarray(a, dtype=float)
    return np.linalg.solve(a, np.eye(a.shape[0]) if b is None else np.asarray(b, dtype=float))


def _qr(x):
    from ._linpack import dqrdc2, qr_q, qr_r
    qr, rank, qraux, _ = dqrdc2(x, 1e-7)
    return qr_q(qr, qraux, rank), qr_r(qr), rank


def _linear_model_mu(K, y, x):
    """DESeq2 ``linearModelMu``: ``(y %*% Q) %*% t(x %*% solve(R))`` (genes x samples ``y``)."""
    q, r, _ = _qr(x)
    rinv = _solve(r)
    return matprod(K, matprod(K, y, q), matprod(K, x, rinv).T)


def _initial_beta(K, norm_counts, x):
    """``t(solve(R, t(Q) %*% t(log(normalized + .1))))`` of fitNbinomGLMs."""
    q, r, _ = _qr(x)
    ylog = _vlog(norm_counts + 0.1).T
    return _solve(r, matprod(K, q.T, ylog)).T


def _eta(K, x, beta):
    """``t(modelMatrix %*% t(beta))`` (genes x samples)."""
    return matprod(K, x, np.asarray(beta, dtype=float).T).T


# ---------------------------------------------------------------------------
# fitNbinomGLMs / fitNbinomGLMsOptim
# ---------------------------------------------------------------------------
def _optim_row(K, x, y, nf, alpha, lam, beta_start, minmu):
    from sctidy._vendor.deseq2._lbfgsb import optim_lbfgsb
    m, p = x.shape
    size = 1.0 / alpha
    sd = np.array([math.sqrt(1.0 / v) for v in lam])
    dnb = K['dnbinom_mu_log']
    dnorm = K['dnorm_log']
    xc = np.ascontiguousarray(x, dtype=float)

    def mu_of(par):
        eta = K['dgemv_n'](xc, np.asarray(par, dtype=float))
        return np.array([nf[j] * math.pow(2.0, eta[j]) for j in range(m)])

    def objective(par):
        mu_row = mu_of(par)
        ll = r_sum([dnb(float(y[j]), size, float(mu_row[j])) for j in range(m)])
        lp = r_sum([dnorm(float(par[i]), 0.0, float(sd[i])) for i in range(p)])
        v = -1.0 * (ll + lp)
        return v if math.isfinite(v) else 1e300

    o = optim_lbfgsb(list(map(float, beta_start)), objective, [-LARGE] * p, [LARGE] * p)
    par = np.array(o['par'], dtype=float)
    mu_raw = mu_of(par)
    mu_row = np.where(mu_raw < minmu, minmu, mu_raw)
    lam_nat = lam / (_LOG2 * _LOG2)
    w = np.array([math.pow(math.pow(v, -1.0) + alpha, -1.0) for v in mu_row])
    W = np.diag(w)
    xtwx = matprod(K, matprod(K, x.T, W), x)
    inv = _solve(xtwx + (np.diag(lam_nat) if p > 1 else lam_nat.reshape(1, 1)))
    sigma = matprod(K, matprod(K, inv, xtwx), inv)
    se = _LOG2E * np.sqrt(np.maximum(np.diag(sigma), 0.0))
    ll = r_sum([dnb(float(y[j]), size, float(mu_row[j])) for j in range(m)])
    return dict(par=par, mu=mu_raw, se=se, conv=o['convergence'] == 0, loglike=ll,
                counts=o['counts'], message=o['message'])


def fit_nbinom_glms(K, Y, x, nf, alpha_hat, minmu=0.5):
    """DESeq2 ``fitNbinomGLMs`` (default lambda 1e-6, useOptim, useQR) on genes x samples ``Y``."""
    n, m = Y.shape
    p = x.shape[1]
    lam = np.full(p, 1e-6)
    if p == 1 and np.all(x == 1):
        norm = Y / nf
        bm = _row_means(norm)
        beta = np.array([math.log2(v) for v in bm])[:, None]
        mu = nf * np.array([math.pow(2.0, v) for v in beta[:, 0]])[:, None]
        w = np.array([[math.pow(math.pow(v, -1.0) + a, -1.0) for v in row] for row, a in zip(mu, alpha_hat)])
        xtwx = _row_sums(w)
        sigma = np.array([math.pow(v, -1.0) for v in xtwx])
        se = (_LOG2E * np.sqrt(sigma))[:, None]
        hat = w * sigma[:, None]
        return dict(beta=beta, se=se, mu=mu, hat=hat, iter=np.ones(n, dtype=int), conv=np.ones(n, bool),
                    optim_rows=np.array([], dtype=int), beta_nat=None, optim=[])
    beta0 = _initial_beta(K, Y / nf, x)
    lam_nat = lam / (_LOG2 * _LOG2)
    con = np.zeros(p)
    con[0] = 1.0
    xc = np.ascontiguousarray(x, dtype=float)
    b, v, it, hat, _, _, _ = K['fit_beta'](np.ascontiguousarray(Y, dtype=float), xc, np.ascontiguousarray(nf),
                                           np.ascontiguousarray(alpha_hat, dtype=float), con,
                                           np.ascontiguousarray(beta0), lam_nat, BETA_TOL, MAXIT, True, minmu)
    mu = nf * _vexp(_eta(K, x, b))
    row_stable = ~np.isnan(b).any(axis=1)
    row_var_pos = ~(v <= 0).any(axis=1)
    conv = it < MAXIT
    beta = _LOG2E * b
    se = _LOG2E * np.sqrt(np.maximum(v, 0.0))
    rows = np.flatnonzero(~conv | ~row_stable | ~row_var_pos)
    optim = []
    for row in rows:
        if row_stable[row] and np.all(np.abs(beta[row]) < LARGE):
            start = beta[row]
        else:
            start = _LOG2E * beta0[row]
        res = _optim_row(K, x, Y[row], nf[row], alpha_hat[row], lam, start, minmu)
        if res['conv']:
            conv[row] = True
        beta[row] = res['par']
        mu[row] = res['mu']
        se[row] = res['se']
        optim.append({'row': int(row), 'convergence': bool(res['conv']), 'counts': res['counts']})
    if np.isnan(se).any():
        raise RuntimeError('DESeq2 fitNbinomGLMs: NA standard errors')
    return dict(beta=beta, se=se, mu=mu, hat=hat, iter=it, conv=conv, optim_rows=rows, optim=optim)


# ---------------------------------------------------------------------------
# Dispersions
# ---------------------------------------------------------------------------
def _grid_fit(K, Y, x, MU, prior_mean, prior_var, use_prior):
    m = Y.shape[1]
    grid_min = math.log(1e-8)
    grid_max = math.log(max(10, m))
    from sctidy._kernels.deseq2_dispersion import _r_seq
    grid = _r_seq(grid_min, grid_max, 20)
    la = K['fit_disp_grid'](np.ascontiguousarray(Y, dtype=float), np.ascontiguousarray(x, dtype=float),
                            np.ascontiguousarray(MU, dtype=float), grid,
                            np.ascontiguousarray(prior_mean, dtype=float), float(prior_var), use_prior, True)
    return _vexp(la)


def gene_est(K, Y, x, sf, base_mean, base_var, minmu=0.5):
    """``estimateDispersionsGeneEst`` on the non-zero genes (genes x samples ``Y``)."""
    n, m = Y.shape
    p = x.shape[1]
    nf = np.tile(sf, (n, 1))
    norm = Y / sf[None, :]
    lin = _linear_model_mu(K, norm, x)
    lin = np.maximum(1.0, lin)
    rough = _row_sums(((norm - lin) * (norm - lin) - lin) / (lin * lin)) / (m - p)
    rough = np.maximum(rough, 0.0)
    xim = r_mean(1.0 / sf)
    moments = (base_var - xim * base_mean) / (base_mean * base_mean)
    alpha_hat = np.minimum(rough, moments)
    max_disp = max(10, m)
    alpha_init = np.minimum(np.maximum(MIN_DISP, alpha_hat), max_disp)
    groups = len(set(_row_keys(x, '__')))
    linear_mu = groups == p
    optim = []
    if not linear_mu:
        fit = fit_nbinom_glms(K, Y, x, nf, alpha_init, minmu)
        fit_mu = fit['mu']
        optim = fit['optim']
    else:
        fit_mu = _linear_model_mu(K, norm, x) * nf
    fit_mu = np.where(fit_mu < minmu, minmu, fit_mu)
    la0 = _vlog(alpha_init)
    la, it, ilp, llp = K['fit_disp'](np.ascontiguousarray(Y, dtype=float), np.ascontiguousarray(x, dtype=float),
                                    np.ascontiguousarray(fit_mu), la0, la0.copy(), 1.0, math.log(MIN_DISP / 10),
                                    KAPPA_0, DISP_TOL, MAXIT, False, True)
    dge = np.minimum(_vexp(la), max_disp)
    no_increase = llp < ilp + np.abs(ilp) / 1e6
    dge[no_increase] = alpha_init[no_increase]
    conv = (it < MAXIT) & ~(it == 1)
    refit = ~conv & (dge > MIN_DISP * 10)
    if refit.any():
        dge[refit] = _grid_fit(K, Y[refit], x, fit_mu[refit], np.zeros(int(refit.sum())), 1.0, False)
    dge = np.minimum(np.maximum(dge, MIN_DISP), max_disp)
    return dict(disp_gene_est=dge, disp_gene_iter=it, mu=fit_mu, alpha_init=alpha_init,
                no_increase=no_increase, grid=refit, linear_mu=linear_mu, optim=optim)


class _ParametricFitError(RuntimeError):
    pass


def _glm_gamma_identity(K, x2, y, start, epsilon=1e-8, maxit=25):
    """R 4.6.2 ``glm.fit(cbind(1, x2), y, family = Gamma("identity"), start = start)`` (stats/R/glm.R).

    The IRLS, deviance test and step-halving of R ``glm.fit`` with ``eta = drop(x %*% start)`` as
    R ``matprod`` and ``Cdqrls`` in the oracle operation order (:func:`kernels` ``dqrls``).  Returns
    ``(coefficients, converged)``; raises :class:`_ParametricFitError` where R stops."""
    from sctidy._kernels.deseq2_dispersion import _gamma_dev, _valid_mu
    x2 = np.asarray(x2, dtype=float)
    y = np.asarray(y, dtype=float)
    if (y <= 0).any():
        raise _ParametricFitError("non-positive values not allowed for the 'Gamma' family")
    if y.size == 0:
        raise _ParametricFitError('empty model')
    X = np.ascontiguousarray(np.column_stack([np.ones_like(x2), x2]))

    def eta_of(coef):
        return matprod(K, X, np.asarray(coef, dtype=float)[:, None])[:, 0]

    start = np.asarray(start, dtype=float).copy()
    coefold = start.copy()
    eta = eta_of(start)
    mu = eta
    if not _valid_mu(mu):
        raise _ParametricFitError('cannot find valid starting values: please specify some')
    devold = _gamma_dev(y, mu)
    conv = False
    tol = min(1e-07, epsilon / 1000)
    coef = start.copy()
    rank = 2
    pivot = np.arange(2)
    for _ in range(maxit):
        varmu = mu * mu
        if np.isnan(varmu).any():
            raise _ParametricFitError('NAs in V(mu)')
        if (varmu == 0).any():
            raise _ParametricFitError('0s in V(mu)')
        z = eta + (y - mu)
        w = np.sqrt(1.0 / varmu)
        b, rank, pivot = K['dqrls'](np.ascontiguousarray(X * w[:, None]), np.ascontiguousarray(z * w), tol)
        rank = int(rank)
        pivot = np.asarray(pivot)
        if not np.all(np.isfinite(b)):
            conv = False
            break
        start[pivot] = b
        eta = eta_of(start)
        mu = eta
        dev = _gamma_dev(y, mu) if _valid_mu(mu) else float('nan')
        if not math.isfinite(dev):
            # "step size truncated due to divergence", then the out-of-bounds loop
            ii = 1
            while not math.isfinite(dev):
                if ii > maxit:
                    raise _ParametricFitError('inner loop 1; cannot correct step size')
                ii += 1
                start = (start + coefold) / 2
                eta = eta_of(start)
                mu = eta
                with np.errstate(all='ignore'):
                    dev = r_sum(-2.0 * (np.log(y / mu) - (y - mu) / mu)) if np.all(mu != 0) else float('nan')
                if math.isfinite(dev) and _valid_mu(mu):
                    dev = _gamma_dev(y, mu)
        if not _valid_mu(mu):
            ii = 1
            while not _valid_mu(mu):
                if ii > maxit:
                    raise _ParametricFitError('inner loop 2; cannot correct step size')
                ii += 1
                start = (start + coefold) / 2
                eta = eta_of(start)
                mu = eta
            dev = _gamma_dev(y, mu)
        if abs(dev - devold) / (0.1 + abs(dev)) < epsilon:
            conv = True
            coef = start.copy()
            break
        devold = dev
        coef = start.copy()
        coefold = start.copy()
    if rank < 2:
        coef = coef.copy()
        coef[pivot[rank:]] = np.nan
    return coef, conv


def _parametric_dispersion_fit(K, means, disps):
    """DESeq2 1.54.0 ``parametricDispersionFit`` (R/core.R): returns ``(asymptDisp, extraPois)``."""
    from sctidy._kernels.deseq2_dispersion import _libm
    means = np.asarray(means, dtype=float)
    disps = np.asarray(disps, dtype=float)
    inv = 1.0 / means
    coefs = np.array([0.1, 1.0])
    it = 0
    while True:
        residuals = disps / (coefs[0] + coefs[1] / means)
        good = (residuals > 1e-4) & (residuals < 15)
        fit, converged = _glm_gamma_identity(K, inv[good], disps[good], coefs)
        oldcoefs = coefs
        coefs = fit
        if not np.all(coefs > 0):                       # NA coefficients also fail in R
            raise _ParametricFitError('parametric dispersion fit failed')
        ratio = _libm(coefs / oldcoefs, math.log)
        if r_sum(ratio * ratio) < 1e-6 and converged:
            break
        it += 1
        if it > 10:
            raise _ParametricFitError('dispersion fit did not converge')
    return float(coefs[0]), float(coefs[1])


def _fit_trend_r(K, base_mean, dge):
    """``estimateDispersionsFit(fitType = "parametric")`` on non-zero genes (``useForFit <- dispGeneEst >
    100 * minDisp``, :func:`_parametric_dispersion_fit`); on a parametric failure DESeq2's
    ``fitType = "local"`` (``localDispersionFit``, :mod:`._locfit`)."""
    from sctidy._vendor.deseq2 import _locfit
    use = dge > 100 * MIN_DISP
    if not use.any():
        raise ValueError('all gene-wise dispersion estimates are within 2 orders of magnitude '
                         'from the minimum value, and so the standard curve fitting techniques will not work.')
    try:
        a0, a1 = _parametric_dispersion_fit(K, base_mean[use], dge[use])
    except _ParametricFitError as exc:
        fit = _locfit.local_dispersion_fit(base_mean[use], dge[use], MIN_DISP, K, log=_vlog)
        if fit is None:     # unreachable after useForFit; DESeq2's dispersionFunction<- would fail here
            raise ValueError('localDispersionFit: all dispersion estimates are below 10 * minDisp')
        return {'type': 'local', 'locfit': fit, 'parametric_error': str(exc)}
    return {'type': 'parametric', 'coefficients': (a0, a1)}


def local_trend(fit, base_mean):
    """DESeq2's local ``dispersionFunction``: ``exp(predict(fit, data.frame(logMeans = log(means))))``."""
    from sctidy._vendor.deseq2 import _locfit
    return _vexp(_locfit.locfit_predict(fit, _vlog(base_mean)))


def fit_trend(K, base_mean, dge):
    """``estimateDispersionsFit(fitType = "parametric")``; the local (locfit) trend when it fails."""
    trend = _fit_trend_r(K, np.asarray(base_mean, dtype=float), np.asarray(dge, dtype=float))
    if trend['type'] == 'parametric':
        a0, a1 = trend['coefficients']
        disp_fit = a0 + a1 / base_mean
        info = {'type': 'parametric', 'coefficients': {'asymptDisp': a0, 'extraPois': a1}}
    else:
        warnings.warn("DESeq2 note: fitType='parametric', but the dispersion trend was not well captured by "
                      'the function: y = a/x + b (' + trend['parametric_error'] + '), and a local regression '
                      'fit (locfit, fitType="local") was automatically substituted.', UserWarning, stacklevel=3)
        disp_fit = local_trend(trend['locfit'], base_mean)
        info = {'type': 'local', 'requested': 'parametric', 'deseq2_type': 'local',
                'parametric_error': trend['parametric_error'], 'locfit': trend['locfit']}
    return disp_fit, info


def disp_map(K, Y, x, mu, dge, disp_fit, var_log, prior_var):
    """``estimateDispersionsMAP`` (outlierSD = 2) with a given prior variance."""
    m = Y.shape[1]
    max_disp = max(10, m)
    init = np.where(dge > 0.1 * disp_fit, dge, disp_fit)
    log_fit = _vlog(disp_fit)
    la, it, _, _ = K['fit_disp'](np.ascontiguousarray(Y, dtype=float), np.ascontiguousarray(x, dtype=float),
                                 np.ascontiguousarray(mu), _vlog(init), log_fit, float(prior_var),
                                 math.log(MIN_DISP / 10), KAPPA_0, DISP_TOL, MAXIT, True, True)
    dmap = _vexp(la)
    conv = it < MAXIT
    if (~conv).any():
        dmap[~conv] = _grid_fit(K, Y[~conv], x, mu[~conv], log_fit[~conv], prior_var, True)
    dmap = np.minimum(np.maximum(dmap, MIN_DISP), max_disp)
    with np.errstate(invalid='ignore'):
        outlier = _vlog(dge) > log_fit + 2 * math.sqrt(var_log)     # NA (no varLogDispEsts) -> FALSE
    final = np.where(outlier, dge, dmap)
    return dict(dispersion=final, disp_map=dmap, disp_iter=it, disp_outlier=outlier, grid=~conv)


# ---------------------------------------------------------------------------
# Cook's distances
# ---------------------------------------------------------------------------
def _trim_ratio(n):
    return (1 / 3, 1 / 4, 1 / 8)[0 if n <= 3.5 else (1 if n <= 23.5 else 2)]


def _scale_c(n):
    return (2.04, 1.86, 1.51)[0 if n <= 3.5 else (1 if n <= 23.5 else 2)]


def robust_mom_disp(norm, x):
    """``robustMethodOfMomentsDisp`` (normalized counts, genes x samples)."""
    three = n_or_more_in_cell(x, 3)
    if three.any():
        keys = _row_keys(x, '')
        levels = list(dict.fromkeys(keys))
        cells = np.array([levels.index(k) for k in keys])
        big = [lv for lv in range(len(levels)) if np.sum(cells == lv) >= 3]
        var_est = []
        for lv in big:
            cols = np.flatnonzero(cells == lv)
            nlv = len(cols)
            tr = _trim_ratio(nlv)
            sub = norm[:, cols]
            means = np.array([_trim_mean(r, tr) for r in sub])
            sq = (sub - means[:, None]) ** 2
            var_est.append(_scale_c(nlv) * np.array([_trim_mean(r, tr) for r in sq]))
        v = np.max(np.column_stack(var_est), axis=1)
    else:
        means = np.array([_trim_mean(r, 1 / 8) for r in norm])
        sq = (norm - means[:, None]) ** 2
        v = 1.51 * np.array([_trim_mean(r, 1 / 8) for r in sq])
    mrow = _row_means(norm)
    alpha = (v - mrow) / (mrow * mrow)
    return np.maximum(alpha, 0.04)


def cooks_distance(Y, sf, x, mu, hat):
    p = x.shape[1]
    disp = robust_mom_disp(Y / sf[None, :], x)
    V = mu + disp[:, None] * (mu * mu)
    pr = (Y - mu) * (Y - mu) / V
    return pr / p * hat / ((1 - hat) * (1 - hat))


def max_cooks(cooks, x):
    m, p = x.shape
    use = n_or_more_in_cell(x, 3)
    if m > p and use.any():
        return np.max(cooks[:, use], axis=1)
    return np.full(cooks.shape[0], np.nan)


# ---------------------------------------------------------------------------
# One pass of estimateDispersions + nbinomWaldTest on the non-zero genes
# ---------------------------------------------------------------------------
def _dispersions_and_wald(K, Y, x, sf, minmu, trend=None):
    bm = _row_means(Y / sf[None, :])
    bv = _row_vars(Y / sf[None, :])
    ge = gene_est(K, Y, x, sf, bm, bv, minmu)
    dge = ge['disp_gene_est']
    m, p = x.shape
    info = {}
    if trend is None:
        disp_fit, trend_info = fit_trend(K, bm, dge)
        from sctidy._kernels.deseq2_dispersion import var_log_disp_ests, prior_variance
        var_log = var_log_disp_ests(dge, disp_fit, MIN_DISP)
        prior_var, rule = prior_variance(dge, disp_fit, var_log, m, p, MIN_DISP)
        trend = dict(info=trend_info, var_log=var_log, prior_var=prior_var, rule=rule)
    else:
        if trend['info']['type'] == 'parametric':
            c = trend['info']['coefficients']
            disp_fit = c['asymptDisp'] + c['extraPois'] / bm
        else:
            disp_fit = local_trend(trend['info']['locfit'], bm)
    dmap = disp_map(K, Y, x, ge['mu'], dge, disp_fit, trend['var_log'], trend['prior_var'])
    fit = fit_nbinom_glms(K, Y, x, np.tile(sf, (Y.shape[0], 1)), dmap['dispersion'], minmu)
    info.update(base_mean=bm, base_var=bv, disp_gene_est=dge, disp_gene_iter=ge['disp_gene_iter'],
                disp_fit=disp_fit, gene_grid=ge['grid'], no_increase=ge['no_increase'], **dmap)
    info['fit'] = fit
    info['gene_est_optim'] = ge['optim']
    return info, trend


def _get_contrast(K, Y, x, sf, dispersion, beta_l2, contrast, minmu):
    """``getContrast`` (fitBeta with maxit = 0 on log(2) * log2 coefficients)."""
    n = beta_l2.shape[0]
    p = x.shape[1]
    nf = np.tile(sf, (n, 1))
    beta_mat = _LOG2 * beta_l2
    lam = np.full(p, 1.0 / ((_LOG2 * _LOG2) * 1e6))
    _, _, _, _, cn, cd, _ = K['fit_beta'](np.ascontiguousarray(Y, dtype=float), np.ascontiguousarray(x, dtype=float), np.ascontiguousarray(nf),
                                          np.ascontiguousarray(dispersion, dtype=float),
                                          np.asarray(contrast, dtype=float), np.ascontiguousarray(beta_mat), lam,
                                          1e-8, 0, False, minmu)
    est = _LOG2E * cn
    se = _LOG2E * cd
    stat = est / se
    pu = K['pnorm_upper']
    pval = np.array([2 * pu(abs(s)) if not math.isnan(s) else math.nan for s in stat])
    return est, se, stat, pval


def _pvalue_adjustment(base_mean, pvalue, alpha):
    """``pvalueAdjustment(independentFiltering = TRUE, pAdjustMethod = "BH")``."""
    from sctidy._kernels.deseq2_dispersion import _r_seq
    from sctidy._vendor.limma.utils import _r_clowess
    filt = np.asarray(base_mean, dtype=float)
    n = filt.size
    lower = float(np.longdouble(np.sum(filt == 0)) / np.longdouble(n))
    upper = 0.95 if lower < 0.95 else 1.0
    theta = _r_seq(lower, upper, 50) if lower != upper else np.full(50, lower)
    cutoffs = r_quantile7(filt, theta)
    padj_mat = np.full((n, theta.size), np.nan)
    for i, c in enumerate(cutoffs):
        use = filt >= c
        if use.any():
            padj_mat[use, i] = p_adjust(pvalue[use], 'BH')
    num_rej = np.array([np.sum(padj_mat[:, i] < alpha) for i in range(theta.size)], dtype=float)
    delta = 0.01 * (np.max(theta) - np.min(theta))
    with np.errstate(invalid='ignore', divide='ignore'):
        # clowess with a zero robustness scale divides 0 by 0 where R's C code compares first; the
        # weights it then assigns are the same (residuals <= 0.001 * cmad get weight 1)
        lo_y = _r_clowess(theta.copy(), num_rej.copy(), 1 / 5, 3, delta)
    if np.max(num_rej) <= 10:
        j = 0
    else:
        if np.all(num_rej == 0):
            residual = np.array([0.0])
        else:
            residual = num_rej[num_rej > 0] - lo_y[num_rej > 0]
        max_fit = float(np.max(lo_y))
        rmse = math.sqrt(r_mean(residual * residual))
        thresh = max_fit - rmse
        if np.any(num_rej > thresh):
            j = int(np.flatnonzero(num_rej > thresh)[0])
        elif np.any(num_rej > .9 * max_fit):
            j = int(np.flatnonzero(num_rej > .9 * max_fit)[0])
        elif np.any(num_rej > .8 * max_fit):
            j = int(np.flatnonzero(num_rej > .8 * max_fit)[0])
        else:
            j = 0
    meta = {'filterThreshold': float(cutoffs[j]), 'filterTheta': float(theta[j]),
            'filterNumRej': {'theta': theta.tolist(), 'numRej': num_rej.tolist()}, 'alpha': float(alpha)}
    return padj_mat[:, j].copy(), meta


# ---------------------------------------------------------------------------
# DESeq + results
# ---------------------------------------------------------------------------
def deseq2_wald(counts, design, contrast, alpha=0.1, *, size_factors=None, cooks_two_group_heuristic=False,
                min_replicates_for_replace=7, minmu=0.5, backend=None):
    """DESeq2 1.54.0 ``DESeq`` (Wald, parametric, poscounts, no beta prior) + numeric-contrast ``results``.

    ``counts`` is samples x genes (non-negative integers), ``design`` the samples x coefficients model
    matrix (full rank, more samples than coefficients), ``contrast`` a numeric vector over the design
    columns.  ``cooks_two_group_heuristic`` applies the ``results`` rule DESeq2 uses when the design
    formula has a single two-level factor (``design(dds)`` a formula with one variable): Cook outliers
    with three or more samples above the outlier count are kept.

    Returns a dict with ``results`` (baseMean, log2FoldChange, lfcSE, stat, pvalue, padj; one entry per
    gene), ``genes`` (per-gene intermediates), ``size_factors``, ``trend``, ``prior``, ``filter`` and
    ``optim`` (rows fitted by L-BFGS-B per stage).
    """
    K = kernels(backend)
    C = np.asarray(counts)
    if C.ndim != 2:
        raise ValueError('counts must be a samples x genes matrix')
    if not np.all(np.isfinite(C)) or np.any(C < 0) or np.any(C != np.round(C)):
        raise ValueError('counts must be non-negative integers')
    x = np.asarray(design, dtype=float)
    m, p = x.shape
    if C.shape[0] != m:
        raise ValueError('design rows must match count samples')
    if np.linalg.matrix_rank(x) < p:
        raise ValueError('the model matrix is not full rank')
    if m == p:
        raise ValueError('the number of samples and the number of model coefficients are equal')
    contrast = np.asarray(contrast, dtype=float)
    if contrast.shape != (p,):
        raise ValueError('contrast must have one value per design column')
    Yall = np.ascontiguousarray(C.T, dtype=float)              # genes x samples (R orientation)
    G = Yall.shape[0]
    if np.all(Yall == Yall[:, :1]):
        raise ValueError('all genes have equal values for all samples')
    if size_factors is None:
        from sctidy._kernels.deseq2_size_factors import deseq2_poscounts_size_factors
        sf, _ = deseq2_poscounts_size_factors(C)
    else:
        sf = np.asarray(size_factors, dtype=float)
    all_zero = _row_sums(Yall) == 0
    nz = np.flatnonzero(~all_zero)
    Y = Yall[nz]
    info, trend = _dispersions_and_wald(K, Y, x, sf, minmu)
    fit = info['fit']
    cooks = cooks_distance(Y, sf, x, fit['mu'], fit['hat'])
    mc = max_cooks(cooks, x)
    n = Y.shape[0]
    beta = fit['beta'].copy()
    disp = info['dispersion'].copy()
    out = {k: info[k].copy() for k in ('base_mean', 'base_var', 'disp_gene_est', 'disp_gene_iter', 'disp_fit',
                                        'disp_map', 'disp_iter', 'disp_outlier')}
    out['se'] = fit['se'].copy()
    out['beta_conv'] = fit['conv'].copy()
    out['beta_iter'] = fit['iter'].copy()
    optim = {'gene_est': [o['row'] for o in info['gene_est_optim']], 'wald': [o['row'] for o in fit['optim']],
             'refit_gene_est': [], 'refit_wald': []}
    Ycur = Y
    replace = np.zeros(n, bool)
    replaceable = np.zeros(m, bool)
    now_all_zero = np.zeros(n, bool)
    cutoff_replace = None
    refit_rows = np.array([], dtype=int)
    if np.any(n_or_more_in_cell(x, min_replicates_for_replace)):
        cutoff_replace = qf(.99, p, m - p)
        with np.errstate(invalid='ignore'):
            over = cooks > cutoff_replace
        replace = over.any(axis=1)
        norm = Y / sf[None, :]
        tbm = np.array([_trim_mean(r, .2) for r in norm])
        rep_counts = np.trunc(tbm[:, None] * sf[None, :])
        replaceable = n_or_more_in_cell(x, min_replicates_for_replace)
        new = Y.copy()
        new[over] = rep_counts[over]
        Yrep = Y.copy()
        Yrep[:, replaceable] = new[:, replaceable]
        Ycur = Yrep
        nrefit = int(replace.sum())
        if nrefit > 0:
            out['base_mean'] = _row_means(Yrep / sf[None, :])
            out['base_var'] = _row_vars(Yrep / sf[None, :])
            now_all_zero = replace & (_row_sums(Yrep) == 0)
            if nrefit > int(now_all_zero.sum()):
                refit_rows = np.flatnonzero(replace & ~now_all_zero)
                sub, _ = _dispersions_and_wald(K, Yrep[refit_rows], x, sf, minmu, trend=trend)
                for k in ('disp_gene_est', 'disp_gene_iter', 'disp_fit', 'disp_map', 'disp_iter', 'disp_outlier'):
                    out[k][refit_rows] = sub[k]
                disp[refit_rows] = sub['dispersion']
                beta[refit_rows] = sub['fit']['beta']
                out['se'][refit_rows] = sub['fit']['se']
                out['beta_conv'][refit_rows] = sub['fit']['conv']
                out['beta_iter'][refit_rows] = sub['fit']['iter']
                optim['refit_gene_est'] = [int(refit_rows[o['row']]) for o in sub['gene_est_optim']]
                optim['refit_wald'] = [int(refit_rows[o['row']]) for o in sub['fit']['optim']]
                out['se'][now_all_zero] = np.nan                     # 'results' columns -> NA
                beta[now_all_zero] = np.nan
                out['beta_conv'] = out['beta_conv'].astype(float)
                out['beta_conv'][now_all_zero] = np.nan
                out['beta_iter'] = out['beta_iter'].astype(float)
                out['beta_iter'][now_all_zero] = np.nan
                if replaceable.all():
                    mc = np.full(n, np.nan)
                else:
                    rc = cooks.copy()
                    rc[:, replaceable] = 0
                    mc = max_cooks(rc, x)
    # results(): numeric contrast -> getContrast on the genes that are not all zero (after replacement)
    keep = ~now_all_zero
    est = np.full(n, np.nan)
    se = np.full(n, np.nan)
    stat = np.full(n, np.nan)
    pval = np.full(n, np.nan)
    if keep.any():
        e, s, t, pv = _get_contrast(K, Ycur[keep], x, sf, disp[keep], beta[keep], contrast, minmu)
        est[keep], se[keep], stat[keep], pval[keep] = e, s, t, pv
    if not (np.all(contrast >= 0) or np.all(contrast <= 0)):
        which = np.where(x @ np.where(contrast == 0, 0.0, 1.0) == 0, 0.0, 1.0)
        zt = _row_sums(Y * which[None, :]) == 0
        zt &= keep
        est[zt] = 0.0
        stat[zt] = 0.0
        pval[zt] = 1.0
    cook_cutoff = qf(.99, p, m - p)
    with np.errstate(invalid='ignore'):
        outlier = mc > cook_cutoff
    if cooks_two_group_heuristic and outlier.any():
        for i in np.flatnonzero(outlier):
            row = cooks[i]
            j = int(np.nanargmax(row))
            if np.sum(Y[i] > Y[i, j]) >= 3:
                outlier[i] = False
    pval[outlier] = np.nan
    now_zero = replace & (out['base_mean'] == 0)
    if replace.any():
        est[now_zero] = 0.0
        se[now_zero] = 0.0
        stat[now_zero] = 0.0
        pval[now_zero] = 1.0
    # full gene vectors (all-zero genes NA, baseMean 0)
    def full(v, fill=np.nan):
        a = np.full(G, fill, dtype=float)
        a[nz] = v
        return a
    base_mean = full(out['base_mean'], 0.0)
    res = {'baseMean': base_mean, 'log2FoldChange': full(est), 'lfcSE': full(se), 'stat': full(stat),
           'pvalue': full(pval)}
    padj, filt = _pvalue_adjustment(base_mean, res['pvalue'], alpha)
    res['padj'] = padj
    genes = {k: full(v.astype(float)) for k, v in out.items() if k not in ('se',)}
    genes['base_var'] = full(out['base_var'], 0.0)              # getBaseMeansAndVariances: 0 for all-zero rows
    genes['beta'] = np.full((G, p), np.nan)
    genes['beta'][nz] = beta
    genes['beta_se'] = np.full((G, p), np.nan)
    genes['beta_se'][nz] = out['se']
    genes['dispersion'] = full(disp)
    genes['max_cooks'] = full(mc)
    genes['replace'] = np.zeros(G, bool)
    genes['replace'][nz] = replace
    genes['all_zero'] = all_zero.copy()
    genes['all_zero'][nz[now_all_zero]] = True
    genes['cooks_outlier'] = np.zeros(G, bool)
    genes['cooks_outlier'][nz] = outlier
    cooks_full = np.full((G, m), np.nan)
    cooks_full[nz] = cooks
    genes['cooks'] = cooks_full
    to_full = lambda rows: sorted(int(nz[r]) for r in rows)  # noqa: E731
    optim_full = {k: to_full(v) for k, v in optim.items()}
    return {'results': res, 'genes': genes, 'size_factors': np.asarray(sf, dtype=float),
            'trend': trend['info'], 'prior': {'variance': float(trend['prior_var']), 'rule': trend['rule'],
                                               'var_log_disp_ests': float(trend['var_log'])},
            'filter': filt, 'cooks_cutoff': float(cook_cutoff), 'replaceable': replaceable,
            'refit_genes': [int(nz[r]) for r in refit_rows], 'optim': optim_full}
