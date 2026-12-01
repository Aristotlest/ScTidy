"""DESeq2 1.54.0 dispersion helpers reused by the native DESeq2 route (private).

Used by :mod:`sctidy._vendor.deseq2` (``_core``): ``varLogDispEsts`` and the
prior variance, the Gamma deviance/validity helpers of R ``glm.fit`` and R
``seq``.  The parametric trend itself (``parametricDispersionFit`` with R
``glm.fit`` on ``Cdqrls``) and its local (locfit) substitution are ported in
:mod:`sctidy._vendor.deseq2`.

``dispersionFunction<-`` / ``estimateDispersionsPriorVar``
    ``varLogDispEsts = mad(log(dispGeneEst) - log(dispFit))^2`` over
    ``dispGeneEst >= 100 * minDisp`` (R ``mad``: ``1.4826 * median|x -
    median(x)|``; PyDESeq2, ScTidy's former backend, divides by
    ``qnorm(0.75)``).  Residual degrees of freedom ``m - p > 3``:
    ``max(varLogDispEsts - trigamma((m - p) / 2), 0.25)``; ``m == p``:
    ``varLogDispEsts``; ``0 < m - p <= 3``: the DESeq2 simulation
    (``set.seed(2)``; 200 variances on ``seq(0, 8, length = 200)``; 10000
    draws ``log(rchisq(df)) + rnorm(0, sqrt(v)) - log(df)``; KL divergence of
    ``hist(breaks = -20:20 / 2)`` densities; ``loess(span = 0.2)``; argmin on
    a 1000-point grid; ``pmax(., 0.25)``).  PyDESeq2 always uses the MAD
    formula and only warns when ``m - p <= 3``.

Random numbers follow R 4.x defaults (Mersenne-Twister, Inversion):
:class:`sctidy._r_random._RUnif` uniforms, R nmath ``norm_rand``
(``BIG = 134217728`` two-uniform inversion through ``qnorm5``), ``exp_rand``
and ``rgamma`` (``rchisq(df) = rgamma(df / 2, 2)``).  The loess step uses
scikit-misc (the same Cleveland ``dloess`` code as R ``stats::loess``).

Licences: DESeq2 is LGPL (>= 3); R (stats, nmath) is GPL (>= 2).
"""
import math

import numpy as np

from sctidy._r_random import _RUnif
from sctidy._r_stats import r_mean, r_sum

__all__ = []

MIN_DISP = 1e-8


# ---------------------------------------------------------------------------
# C library scalar functions (glibc, through Python ``math``), applied as R does.
# ---------------------------------------------------------------------------
def _libm(values, fn):
    values = np.asarray(values, dtype=float)
    uniq, inverse = np.unique(values, return_inverse=True)
    mapped = np.fromiter((fn(float(v)) for v in uniq), dtype=float, count=len(uniq))
    return mapped[inverse].reshape(values.shape)


def _r_median(values):
    s = np.sort(np.asarray(values, dtype=float))
    n = s.size
    if not n:
        return float('nan')
    half = (n + 1) // 2
    if n % 2:
        return float(s[half - 1])
    return r_mean(s[half - 1:half + 1])


def r_mad(values):
    """R ``mad(x, na.rm = TRUE)`` (constant 1.4826)."""
    x = np.asarray(values, dtype=float)
    x = x[~np.isnan(x)]
    center = _r_median(x)
    return 1.4826 * _r_median(np.abs(x - center))


# ---------------------------------------------------------------------------
# R glm.fit(family = Gamma(link = "identity")) helpers and varLogDispEsts
# ---------------------------------------------------------------------------
def _gamma_dev(y, mu):
    """``sum(Gamma()$dev.resids(y, mu, 1))`` (y > 0)."""
    return r_sum(-2.0 * (_libm(y / mu, math.log) - (y - mu) / mu))


def _valid_mu(mu):
    return bool(np.all(np.isfinite(mu)) and np.all(mu > 0))


def var_log_disp_ests(disp_gene_est, disp_fit, min_disp=MIN_DISP):
    """``varLogDispEsts`` set by DESeq2 ``dispersionFunction<-`` (``nan`` if none qualify)."""
    dg = np.asarray(disp_gene_est, dtype=float)
    df = np.asarray(disp_fit, dtype=float)
    above = dg >= min_disp * 100
    if not above.any():
        return float('nan')
    res = _libm(dg[above], math.log) - _libm(df[above], math.log)
    m = r_mad(res)
    return m * m


# ---------------------------------------------------------------------------
# R nmath random variates (Mersenne-Twister uniforms from a buffer)
# ---------------------------------------------------------------------------
_EXP_Q = (0.6931471805599453, 0.9333736875190459, 0.9888777961838675,
          0.9984959252914960040, 0.9998292811061389, 0.9999833164100727,
          0.9999985508193706, 0.9999998906925558, 0.9999999924734159,
          0.9999999995283275, 0.9999999999728814, 0.9999999999985598,
          0.9999999999999289, 0.9999999999999968, 0.9999999999999999,
          1.0000000000000000)


def _build_rng(jit):
    """R nmath variates (``jit`` = identity or numba.njit; same operations either way)."""
    q_exp = np.array(_EXP_Q)

    @jit
    def unif(buf, st):
        i = st[0]
        if i >= buf.shape[0]:
            st[1] = 1
            return 0.5
        st[0] = i + 1
        return buf[i]

    @jit
    def qnorm_std(p):
        if p <= 0.0:
            return -math.inf
        if p >= 1.0:
            return math.inf
        q = p - 0.5
        if abs(q) <= 0.425:
            r = 0.180625 - q * q
            return (q * (((((((r * 2509.0809287301226727 + 33430.575583588128105) * r
                              + 67265.770927008700853) * r + 45921.953931549871457) * r
                            + 13731.693765509461125) * r + 1971.5909503065514427) * r
                          + 133.14166789178437745) * r + 3.387132872796366608)
                    / (((((((r * 5226.495278852854561 + 28729.085735721942674) * r
                            + 39307.89580009271061) * r + 21213.794301586595867) * r
                          + 5394.1960214247511077) * r + 687.1870074920579083) * r
                        + 42.313330701600911252) * r + 1.0))
        if q > 0:
            lp = math.log(0.5 - p + 0.5)
        else:
            lp = math.log(p)
        r = math.sqrt(-lp)
        if r <= 5.0:
            r += -1.6
            val = ((((((((r * 7.7454501427834140764e-4 + 0.0227238449892691845833) * r
                         + 0.24178072517745061177) * r + 1.27045825245236838258) * r
                       + 3.64784832476320460504) * r + 5.7694972214606914055) * r
                     + 4.6303378461565452959) * r + 1.42343711074968357734)
                   / (((((((r * 1.05075007164441684324e-9 + 5.475938084995344946e-4) * r
                           + 0.0151986665636164571966) * r + 0.14810397642748007459) * r
                         + 0.68976733498510000455) * r + 1.6763848301838038494) * r
                       + 2.05319162663775882187) * r + 1.0))
        elif r >= 816:
            val = r * 1.41421356237309504880
        else:
            r += -5.0
            val = ((((((((r * 2.01033439929228813265e-7 + 2.71155556874348757815e-5) * r
                         + 0.0012426609473880784386) * r + 0.026532189526576123093) * r
                       + 0.29656057182850489123) * r + 1.7848265399172913358) * r
                     + 5.4637849111641143699) * r + 6.6579046435011037772)
                   / (((((((r * 2.04426310338993978564e-15 + 1.4215117583164458887e-7) * r
                           + 1.8463183175100546818e-5) * r + 7.868691311456132591e-4) * r
                         + 0.0148753612908506148525) * r + 0.13692988092273580531) * r
                       + 0.59983220655588793769) * r + 1.0))
        if q < 0.0:
            val = -val
        return val

    @jit
    def norm_rand(buf, st):
        big = 134217728.0
        u = unif(buf, st)
        u = float(int(big * u)) + unif(buf, st)
        return qnorm_std(u / big)

    @jit
    def exp_rand(buf, st):
        a = 0.0
        u = unif(buf, st)
        while u <= 0.0 or u >= 1.0:
            u = unif(buf, st)
            if st[1]:
                return 0.0
        while True:
            u += u
            if u > 1.0:
                break
            a += q_exp[0]
        u -= 1.0
        if u <= q_exp[0]:
            return a + u
        i = 0
        ustar = unif(buf, st)
        umin = ustar
        while True:
            ustar = unif(buf, st)
            if umin > ustar:
                umin = ustar
            i += 1
            if not (u > q_exp[i]):
                break
            if st[1]:
                return 0.0
        return a + umin * q_exp[0]

    @jit
    def rgamma(a, scale, buf, st, gs):
        # gs: persistent state [aa, aaa, s, s2, d, q0, b, si, c] (static in rgamma.c)
        sqrt32 = 5.656854
        exp_m1 = 0.36787944117144233
        q1, q2, q3, q4, q5, q6, q7 = (0.04166669, 0.02083148, 0.00801191, 0.00144121,
                                      -7.388e-5, 2.4511e-4, 2.424e-4)
        a1, a2, a3, a4, a5, a6, a7 = (0.3333333, -0.250003, 0.2000062, -0.1662921,
                                      0.1423657, -0.1367177, 0.1233795)
        if a < 1.0:
            e = 1.0 + exp_m1 * a
            while True:
                p = e * unif(buf, st)
                if st[1]:
                    return 0.0
                if p >= 1.0:
                    x = -math.log((e - p) / a)
                    if exp_rand(buf, st) >= (1.0 - a) * math.log(x):
                        break
                else:
                    x = math.exp(math.log(p) / a)
                    if exp_rand(buf, st) >= x:
                        break
            return scale * x
        if a != gs[0]:
            gs[0] = a
            gs[3] = a - 0.5
            gs[2] = math.sqrt(gs[3])
            gs[4] = sqrt32 - gs[2] * 12.0
        s = gs[2]
        s2 = gs[3]
        d = gs[4]
        t = norm_rand(buf, st)
        x = s + 0.5 * t
        ret_val = x * x
        if t >= 0.0:
            return scale * ret_val
        u = unif(buf, st)
        if d * u <= t * t * t:
            return scale * ret_val
        if a != gs[1]:
            gs[1] = a
            r = 1.0 / a
            gs[5] = ((((((q7 * r + q6) * r + q5) * r + q4) * r + q3) * r + q2) * r + q1) * r
            if a <= 3.686:
                gs[6] = 0.463 + s + 0.178 * s2
                gs[7] = 1.235
                gs[8] = 0.195 / s - 0.079 + 0.16 * s
            elif a <= 13.022:
                gs[6] = 1.654 + 0.0076 * s2
                gs[7] = 1.68 / s + 0.275
                gs[8] = 0.062 / s + 0.024
            else:
                gs[6] = 1.77
                gs[7] = 0.75
                gs[8] = 0.1515 / s
        q0 = gs[5]
        b = gs[6]
        si = gs[7]
        c = gs[8]
        if x > 0.0:
            v = t / (s + s)
            if abs(v) <= 0.25:
                q = q0 + 0.5 * t * t * ((((((a7 * v + a6) * v + a5) * v + a4) * v
                                          + a3) * v + a2) * v + a1) * v
            else:
                q = q0 - s * t + 0.25 * t * t + (s2 + s2) * math.log(1.0 + v)
            if math.log(1.0 - u) <= q:
                return scale * ret_val
        while True:
            e = exp_rand(buf, st)
            u = unif(buf, st)
            if st[1]:
                return 0.0
            u = u + u - 1.0
            if u < 0.0:
                t = b - si * e
            else:
                t = b + si * e
            if t >= -0.71874483771719:
                v = t / (s + s)
                if abs(v) <= 0.25:
                    q = q0 + 0.5 * t * t * ((((((a7 * v + a6) * v + a5) * v + a4) * v
                                              + a3) * v + a2) * v + a1) * v
                else:
                    q = q0 - s * t + 0.25 * t * t + (s2 + s2) * math.log(1.0 + v)
                if q > 0.0:
                    w = math.expm1(q)
                    if c * abs(u) <= w * math.exp(e - 0.5 * t * t):
                        break
        x = s + 0.5 * t
        return scale * x * x

    @jit
    def draw_block(buf, st, gs, n, df, sd, chisq, norm):
        """``rchisq(n, df)`` then ``rnorm(n, 0, sd)`` into the two arrays."""
        for i in range(n):
            chisq[i] = rgamma(df / 2.0, 2.0, buf, st, gs)
            if st[1]:
                return
        if sd == 0.0:
            for i in range(n):
                norm[i] = 0.0
            return
        for i in range(n):
            norm[i] = 0.0 + sd * norm_rand(buf, st)
            if st[1]:
                return

    @jit
    def norm_block(buf, st, n, out):
        for i in range(n):
            out[i] = norm_rand(buf, st)
            if st[1]:
                return

    @jit
    def exp_block(buf, st, n, out):
        for i in range(n):
            out[i] = exp_rand(buf, st)
            if st[1]:
                return

    @jit
    def gamma_block(buf, st, gs, n, a, scale, out):
        for i in range(n):
            out[i] = rgamma(a, scale, buf, st, gs)
            if st[1]:
                return

    return dict(unif=unif, qnorm_std=qnorm_std, norm_rand=norm_rand, exp_rand=exp_rand,
                rgamma=rgamma, draw_block=draw_block, norm_block=norm_block,
                exp_block=exp_block, gamma_block=gamma_block)


_RNG = {}


def _identity(fn):
    return fn


def _rng_kernels(backend=None):
    """``'numba'`` (default when importable) or ``'python'``."""
    if backend is None:
        try:
            import numba  # noqa: F401
            backend = 'numba'
        except ImportError:
            backend = 'python'
    k = _RNG.get(backend)
    if k is None:
        if backend == 'numba':
            from numba import njit
            k = _build_rng(njit(cache=False))
        else:
            k = _build_rng(_identity)
        _RNG[backend] = k
    return k


class _RStream:
    """R uniform stream after ``set.seed(seed)`` feeding the nmath kernels."""

    def __init__(self, seed, backend=None, chunk=1 << 20):
        self._unif = _RUnif(seed)
        self._k = _rng_kernels(backend)
        self._chunk = chunk
        self._buf = np.empty(0)
        self._pos = 0
        self._gs = np.zeros(9)                          # rgamma.c static state (aa = aaa = 0)

    def _ensure(self, need):
        avail = self._buf.size - self._pos
        if avail < need:
            extra = self._unif.many(max(need - avail, self._chunk))
            self._buf = np.concatenate([self._buf[self._pos:], extra])
            self._pos = 0

    def call(self, name, guess, *args, gamma_state=False):
        k = self._k[name]
        need = guess
        while True:
            self._ensure(need)
            st = np.array([self._pos, 0], dtype=np.int64)
            if gamma_state:
                gs = self._gs.copy()
                k(self._buf, st, gs, *args)
            else:
                k(self._buf, st, *args)
            if not st[1]:
                self._pos = int(st[0])
                if gamma_state:
                    self._gs = gs
                return
            need = 2 * (self._buf.size - self._pos) + 1

    def rnorm(self, n):
        out = np.empty(n)
        self.call('norm_block', 2 * n + 16, n, out)
        return out

    def rexp(self, n):
        out = np.empty(n)
        self.call('exp_block', 2 * n + 16, n, out)
        return out

    def rgamma(self, n, a, scale=1.0):
        out = np.empty(n)
        self.call('gamma_block', 4 * n + 16, n, float(a), float(scale), out, gamma_state=True)
        return out

    def chisq_norm(self, n, df, sd):
        """``rchisq(n, df)`` followed by ``rnorm(n, 0, sd)``."""
        chisq = np.empty(n)
        norm = np.empty(n)
        self.call('draw_block', 5 * n + 16, n, float(df), float(sd), chisq, norm, gamma_state=True)
        return chisq, norm


# ---------------------------------------------------------------------------
# estimateDispersionsPriorVar
# ---------------------------------------------------------------------------
_BREAKS = np.arange(-20, 21, dtype=float) / 2          # -20:20/2


def _r_seq(frm, to, n):
    """R ``seq(from, to, length.out = n)`` for ``n > 2`` and ``from != to``."""
    by = (to - frm) / (n - 1)
    return np.concatenate([[frm], frm + np.arange(1, n - 1, dtype=float) * by, [to]])


def _hist_density(x):
    """``hist(x, breaks = -20:20/2, plot = FALSE)$density`` (x finite, inside the breaks)."""
    brks = _BREAKS
    h = np.diff(brks)
    diddle = 1e-7 * _r_median(h)
    fuzzy = brks + np.concatenate([[-diddle], np.full(brks.size - 1, diddle)])
    idx = np.searchsorted(fuzzy, x, side='left') - 1   # C_BinCount, right = TRUE
    idx[idx < 0] = 0
    counts = np.bincount(idx, minlength=brks.size - 1)[:brks.size - 1]
    return counts / (x.size * h)


def _trigamma(x):
    from sctidy._glmgampoi_overdisp import _backend
    return float(_backend('python')['trigamma'](float(x)))


def _loess_argmin(grid, kl, fine):
    """``loess(kl ~ grid, span = 0.2)`` predicted on ``fine``; returns ``(fitted, argmin)``."""
    from skmisc.loess import loess
    lo = loess(grid, kl, span=0.2, degree=2, family='gaussian', surface='interpolate',
               statistics='approximate', normalize=True)
    lo.fit()
    fitted = np.asarray(lo.predict(fine, stderror=False).values, dtype=float)
    return fitted, int(np.nanargmin(fitted))


def kl_prior_variance(obs_residuals, df, backend=None, details=False):
    """DESeq2 ``estimateDispersionsPriorVar`` simulation branch (``0 < m - p <= 3``)."""
    brks = _BREAKS
    obs = np.asarray(obs_residuals, dtype=float)
    obs = obs[(obs > brks[0]) & (obs < brks[-1])]
    grid = _r_seq(0.0, 8.0, 200)
    obs_dens = _hist_density(obs)
    stream = _RStream(2, backend)
    log_df = math.log(df)
    kl = np.empty(grid.size)
    for j, v in enumerate(grid):
        chisq, norm = stream.chisq_norm(10000, df, math.sqrt(v))
        rand = (_libm(chisq, math.log) + norm) - log_df
        rand = rand[(rand > brks[0]) & (rand < brks[-1])]
        rand_dens = _hist_density(rand)
        z = np.concatenate([obs_dens, rand_dens])
        small = z[z > 0].min()
        kl[j] = r_sum(obs_dens * (_libm(obs_dens + small, math.log) - _libm(rand_dens + small, math.log)))
    fine = _r_seq(0.0, 8.0, 1000)
    fitted, i = _loess_argmin(grid, kl, fine)
    prior = max(float(fine[i]), 0.25)
    if details:
        return prior, {'kl': kl, 'fitted': fitted, 'argmin': i, 'grid': grid, 'fine': fine}
    return prior


def prior_variance(disp_gene_est, disp_fit, var_log_disp, m, p, min_disp=MIN_DISP, backend=None):
    """DESeq2 1.54.0 ``estimateDispersionsPriorVar`` on the non-zero genes.

    Returns ``(dispPriorVar, rule)`` with ``rule`` one of ``'mad'``,
    ``'simulation'`` or ``'no_residual_df'``.
    """
    dg = np.asarray(disp_gene_est, dtype=float)
    df_ = np.asarray(disp_fit, dtype=float)
    above = dg >= min_disp * 100
    if not above.any():
        raise ValueError('no data found which is greater than minDisp')
    resid_df = int(m) - int(p)
    if resid_df <= 3 and m > p:
        res = _libm(dg[above], math.log) - _libm(df_[above], math.log)
        return kl_prior_variance(res, resid_df, backend=backend), 'simulation'
    if m > p:
        return max(var_log_disp - _trigamma(resid_df / 2), 0.25), 'mad'
    return var_log_disp, 'no_residual_df'
