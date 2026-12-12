"""glmGamPoi 1.26.0 overdispersion MLE for an intercept-only design (private).

Literal port of ``glmGamPoi:::conventional_overdispersion_mle`` (R code of
glmGamPoi 1.26.0, R 4.6.2) for ``model_matrix = matrix(1, n, 1)``, the call
made by ``glmGamPoi::overdispersion_mle(y, mean)`` from
``sctransform:::fit_overdisp_mle`` and by ``glm_gp`` for an intercept design:

1. ``make_table_if_small(y, length(y) / 2)`` -- C++ ``std::unordered_map``
   tally whose iteration order is reproduced from libstdc++ (identity hash,
   ``reserve()`` bucket count from ``_Prime_rehash_policy``, insertion at the
   bucket begin); an empty table when the number of distinct counts exceeds
   the limit;
2. all-zero counts -> 0; zero means -> 1e-6; a negative score at
   ``theta = 1e-8`` -> 0 ("Even for very small theta, no maximum identified");
3. moment start ``(var(y) - mean(y)) / mean(y)^2`` (R's long-double
   ``mean``/``var``), 0.5 when NA or non-positive;
4. ``nlminb`` (:mod:`sctidy._r.nlminb`, literal R 4.6.2 PORT port) on
   ``log(theta)`` in ``[log(1e-16), log(1e16)]``, ``iter.max = max_iter``,
   with Hessian; on non-convergence again without Hessian, then without
   Hessian and without the Cox-Reid adjustment.

The three objective functions are ``conventional_loglikelihood_fast``,
``conventional_score_function_fast`` and
``conventional_deriv_score_function_fast`` from ``src/overdispersion.cpp``
(originally from DESeq2.cpp), with the C++ summation order.  Special
functions are those the compiled code calls: R nmath ``digamma``/``trigamma``
(``dpsifn``) and ``lgammafn`` (ported from R 4.6.2 nmath), and the C library
``lgamma`` (glibc, loaded through :mod:`ctypes`) where the C++ calls
``lgamma(double)``.  ``log``/``exp``/``pow`` are the C library functions
(Python ``math`` and numba both call them).  The Cox-Reid sums
``t(X) %*% (X * w)`` go through BLAS ``dgemv`` exactly as Armadillo does
(here: SciPy's OpenBLAS), so their rounding follows the BLAS kernel, as in R.

The sctransform v2 raw fit (``glm_gp(~ 1, offset = log(10^log10_umi),
size_factors = FALSE)`` per 500-gene bin) is ported as
:func:`glm_gp_offset_first_fit` / :func:`glm_gp_offset_refit`: moment
dispersion with matrixStats 1.5.0 ``rowMeans2``/``rowVars``/``colMeans2``
(``refine = TRUE``) arithmetic, ``log(rowMeans2(Y / exp(offset)))`` start, the
C++ ``fitBeta_one_group`` Newton (tol 1e-8, at most 100 steps; its
``optimize()`` fallback is not ported and raises), ``pmax(Beta, -1e8)``,
``Mu = exp(Beta + offset)`` with the C library ``exp``, the
:func:`loc_median_fit` trend (R ``dnorm`` weights) and a second Newton fit at
the trend.

The kernels run under numba when available and as plain Python otherwise;
both evaluate the same operations in the same order (bitwise identical,
checked by the tests).

Licences: glmGamPoi is MIT (overdispersion.cpp contains code from DESeq2,
LGPL (>= 3)); R nmath and PORT are GPL (>= 2).  See
``licenses/glmgampoi/NOTICE.md`` and ``licenses/r-stats-port/NOTICE.md``.
"""
import ctypes
import ctypes.util
import math

import numpy as np

from sctidy._r.nlminb import nlminb

__all__ = ['conventional_overdispersion_mle', 'overdispersion_mle_intercept',
           'make_table_if_small', 'glm_gp_offset_first_fit', 'glm_gp_offset_refit',
           'loc_median_fit', 'r_log_offset']

_CR = 0.99                      # cr_correction_factor
_LOG_1E_50 = math.log(1e-50)
_LOWER = math.log(1e-16)
_UPPER = math.log(1e16)
_FAR_LEFT = math.log(1e-08)

MSG_ALL_ZERO = 'All counts y are 0.'
MSG_FAR_LEFT = 'Even for very small theta, no maximum identified'


# ---------------------------------------------------------------------------
# C library lgamma (glibc), as called by overdispersion.cpp on doubles
# ---------------------------------------------------------------------------
def _load_c_lgamma():
    for name in ('libm.so.6', ctypes.util.find_library('m')):
        if not name:
            continue
        try:
            fn = ctypes.CDLL(name).lgamma
        except (OSError, AttributeError):
            continue
        fn.restype = ctypes.c_double
        fn.argtypes = [ctypes.c_double]
        return fn, name
    return None, None


_C_LGAMMA, _LIBM_NAME = _load_c_lgamma()


def _load_c_fma():
    for name in ('libm.so.6', ctypes.util.find_library('m')):
        if not name:
            continue
        try:
            fn = ctypes.CDLL(name).fma
        except (OSError, AttributeError):
            continue
        fn.restype = ctypes.c_double
        fn.argtypes = [ctypes.c_double]*3
        return fn
    return None


_C_FMA = _load_c_fma()


def _libm_fma(a, b, c):
    """Correctly rounded ``a*b + c`` (C99 ``fma``); R's BLAS dgemm forms
    ``tcrossprod`` entries as fused multiply-adds on the oracle machine."""
    if _C_FMA is None:
        raise RuntimeError('C library fma is unavailable; the exact SCT fixed-Mu port needs it')
    return _C_FMA(a, b, c)


# ---------------------------------------------------------------------------
# libstdc++ std::unordered_map<long, size_t> iteration order
# ---------------------------------------------------------------------------
# _Prime_rehash_policy::_M_next_bkt tables, read from libstdc++.so.6.0.36
# (conda-forge GCC 16.2.0; the r46 oracle environment that links glmGamPoi).
_FAST_BKT = (2, 2, 2, 3, 5, 5, 7, 7, 11, 11, 11, 11, 13, 13)
_PRIME_LIST = (
    2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97,
    103, 109, 113, 127, 137, 139, 149, 157, 167, 179, 193, 199, 211, 227, 241, 257, 277, 293, 313,
    337, 359, 383, 409, 439, 467, 503, 541, 577, 619, 661, 709, 761, 823, 887, 953, 1031, 1109,
    1193, 1289, 1381, 1493, 1613, 1741, 1879, 2029, 2179, 2357, 2549, 2753, 2971, 3209, 3469, 3739,
    4027, 4349, 4703, 5087, 5503, 5953, 6427, 6949, 7517, 8123, 8783, 9497, 10273, 11113, 12011,
    12983, 14033, 15173, 16411, 17749, 19183, 20753, 22447, 24281, 26267, 28411, 30727, 33223,
    35933, 38873, 42043, 45481, 49201, 53201, 57557, 62233, 67307, 72817, 78779, 85229, 92203,
    99733, 107897, 116731, 126271, 136607, 147793, 159871, 172933, 187091, 202409, 218971, 236897,
    256279, 277261, 299951, 324503, 351061, 379787, 410857, 444487, 480881, 520241, 562841, 608903,
    658753, 712697, 771049, 834181, 902483, 976369, 1056323, 1142821, 1236397, 1337629, 1447153,
    1565659, 1693859, 1832561, 1982627, 2144977, 2320627, 2510653, 2716249, 2938679, 3179303,
    3439651, 3721303, 4026031, 4355707, 4712381, 5098259, 5515729, 5967347, 6456007, 6984629,
    7556579, 8175383, 8844859, 9569143, 10352717, 11200489, 12117689, 13109983, 14183539, 15345007,
    16601593, 17961079, 19431899, 21023161, 22744717, 24607243, 26622317, 28802401, 31160981,
    33712729, 36473443, 39460231, 42691603, 46187573, 49969847, 54061849, 58488943, 63278561,
    68460391, 74066549, 80131819, 86693767, 93793069, 101473717, 109783337, 118773397, 128499677,
    139022417, 150406843, 162723577, 176048909, 190465427, 206062531, 222936881, 241193053,
    260944219, 282312799, 305431229, 330442829, 357502601, 386778277, 418451333, 452718089,
    489790921, 529899637, 573292817, 620239453, 671030513, 725980837, 785430967, 849749479,
    919334987, 994618837, 1076067617, 1164186217, 1259520799, 1362662261, 1474249943, 1594975441,
    1725587117, 1866894511, 2019773507, 2185171673, 2364114217, 2557710269, 2767159799, 2993761039,
    3238918481, 3504151727, 3791104843, 4101556399, 4294967291, 6442450933, 8589934583,
    12884901857, 17179869143, 25769803693, 34359738337, 51539607367, 68719476731, 103079215087,
    137438953447, 206158430123, 274877906899, 412316860387, 549755813881, 824633720731,
    1099511627689, 1649267441579, 2199023255531, 3298534883309, 4398046511093, 6597069766607,
    8796093022151, 13194139533241, 17592186044399, 26388279066581, 35184372088777, 52776558133177,
    70368744177643, 105553116266399, 140737488355213, 211106232532861, 281474976710597,
    562949953421231, 1125899906842597, 2251799813685119, 4503599627370449, 9007199254740881,
    18014398509481951, 36028797018963913, 72057594037927931, 144115188075855859,
    288230376151711717, 576460752303423433, 1152921504606846883, 2305843009213693951,
    4611686018427387847, 9223372036854775783, 18446744073709551557, 18446744073709551557,
)


def _next_bkt(n):
    """``_Prime_rehash_policy::_M_next_bkt(n)`` (bucket count only)."""
    if n < len(_FAST_BKT):
        return 1 if n == 0 else _FAST_BKT[n]
    lo, hi = 6, len(_PRIME_LIST) - 2          # lower_bound(list + 6, last_prime, n)
    while lo < hi:
        mid = (lo + hi) // 2
        if _PRIME_LIST[mid] < n:
            lo = mid + 1
        else:
            hi = mid
    return _PRIME_LIST[lo]


def make_table_if_small(x, stop_if_larger):
    """``glmGamPoi:::make_table_if_small``: (keys, counts) in C++ map order.

    Keys are ``(long) x`` (truncation).  Returns two empty arrays as soon as
    the number of distinct keys exceeds ``stop_if_larger``.  ``reserve()``
    makes the bucket count at least ``stop_if_larger``, so no rehash happens
    before that early return and the order is that of insertion at the bucket
    begin (new bucket -> front of the list).
    """
    x = np.asarray(x, dtype=float).ravel()
    stop = int(stop_if_larger)
    empty = (np.zeros(0), np.zeros(0))
    if x.size == 0:
        return empty
    if stop < 0:                               # int -> size_t comparison
        stop = 2**64 + stop
    # reserve(stop) -> rehash(_M_bkt_for_elements(stop) = ceil(stop / 1.0)) ->
    # _M_next_bkt(max(_M_bkt_for_elements(0 + 1), .)); stop == 0 returns early anyway
    nbkt = _next_bkt(max(1, stop))
    with np.errstate(invalid='ignore'):
        keys_all = np.trunc(x)
    # (long) cast of the non-negative integral values validated by the caller
    keys_all = keys_all.astype(np.int64)
    counts = {}
    buckets = {}         # bucket -> list of keys, newest first
    bucket_order = []    # buckets, most recently started first (reversed at the end)
    for k in keys_all.tolist():
        c = counts.get(k)
        if c is None:
            counts[k] = 1
            b = k % nbkt
            lst = buckets.get(b)
            if lst is None:
                buckets[b] = [k]
                bucket_order.append(b)
            else:
                lst.insert(0, k)
            if len(counts) > stop:
                return empty
        else:
            counts[k] = c + 1
    order = [k for b in reversed(bucket_order) for k in buckets[b]]
    # transform() through std::pair<int, size_t>: the long key narrows to int
    keys = np.array([float((k + 2**31) % 2**32 - 2**31) for k in order])
    values = np.array([float(counts[k]) for k in order])
    return keys, values


# ---------------------------------------------------------------------------
# R nmath (R 4.6.2): dpsifn (digamma/trigamma), lgammafn, gammafn, lgammacor
# ---------------------------------------------------------------------------
_BVALUES = np.array([
    1.00000000000000000e+00, -5.00000000000000000e-01, 1.66666666666666667e-01,
    -3.33333333333333333e-02, 2.38095238095238095e-02, -3.33333333333333333e-02,
    7.57575757575757576e-02, -2.53113553113553114e-01, 1.16666666666666667e+00,
    -7.09215686274509804e+00, 5.49711779448621554e+01, -5.29124242424242424e+02,
    6.19212318840579710e+03, -8.65802531135531136e+04, 1.42551716666666667e+06,
    -2.72982310678160920e+07, 6.01580873900642368e+08, -1.51163157670921569e+10,
    4.29614643061166667e+11, -1.37116552050883328e+13, 4.88332318973593167e+14,
    -1.92965793419400681e+16])
_GAMCS = np.array([
    +.8571195590989331421920062399942e-2, +.4415381324841006757191315771652e-2,
    +.5685043681599363378632664588789e-1, -.4219835396418560501012500186624e-2,
    +.1326808181212460220584006796352e-2, -.1893024529798880432523947023886e-3,
    +.3606925327441245256578082217225e-4, -.6056761904460864218485548290365e-5,
    +.1055829546302283344731823509093e-5, -.1811967365542384048291855891166e-6,
    +.3117724964715322277790254593169e-7, -.5354219639019687140874081024347e-8,
    +.9193275519859588946887786825940e-9, -.1577941280288339761767423273953e-9,
    +.2707980622934954543266540433089e-10, -.4646818653825730144081661058933e-11,
    +.7973350192007419656460767175359e-12, -.1368078209830916025799499172309e-12,
    +.2347319486563800657233471771688e-13, -.4027432614949066932766570534699e-14,
    +.6910051747372100912138336975257e-15, -.1185584500221992907052387126192e-15])
_ALGMCS = np.array([
    +.1666389480451863247205729650822e+0, -.1384948176067563840732986059135e-4,
    +.9810825646924729426157171547487e-8, -.1809129475572494194263306266719e-10,
    +.6221098041892605227126015543416e-13])
_DBL_EPSILON = 2.220446049250313e-16
_M_LOG10_2 = 0.301029995663981195213738894724
_M_LN_SQRT_2PI = 0.918938533204672741780329736406


def _build(jit, c_lgamma):
    """Build the special functions and kernels (``jit`` = identity or numba.njit)."""
    bvalues = _BVALUES
    gamcs = _GAMCS
    algmcs = _ALGMCS
    eps = _DBL_EPSILON
    log10_2 = _M_LOG10_2
    ln_sqrt_2pi = _M_LN_SQRT_2PI
    cr = _CR
    log_1e_50 = _LOG_1E_50

    @jit
    def fmax2(x, y):
        if x != x or y != y:
            return x + y
        return y if x < y else x

    @jit
    def fmin2(x, y):
        if x != x or y != y:
            return x + y
        return x if x < y else y

    @jit
    def r_pow_di(x, n):
        xn = 1.0
        if x != x:
            return x
        if n != 0:
            if not (abs(x) <= 1.7976931348623157e308):
                return math.pow(x, float(n))
            is_neg = n < 0
            if is_neg:
                n = -n
            while True:
                if n & 1:
                    xn *= x
                n >>= 1
                if n:
                    x *= x
                else:
                    break
            if is_neg:
                xn = 1. / xn
        return xn

    @jit
    def dpsifn1(x, n):
        """dpsifn(x, n, kode = 1, m = 1) for x > 0; NaN when ierr != 0."""
        xln = math.log(x)
        lrg = 1 / (2. * eps)
        if n == 0 and x * xln > lrg:
            return -xln
        elif n >= 1 and x > n * lrg:
            return math.exp(-n * xln) / n
        nx = 1021                              # imin2(-i1mach(15), i1mach(16))
        r1m5 = log10_2
        r1m4 = eps * 0.5
        wdtol = fmax2(r1m4, 0.5e-18)
        elim = 2.302 * (nx * r1m5 - 3.0)
        rln = fmin2(r1m5 * 53, 18.06)
        fln = fmax2(rln, 3.0) - 3.0
        yint = 3.50 + 0.40 * fln
        slope = 0.21 + fln * (0.0006038 * fln + 0.008677)
        mm = 1
        nn = 0
        fn = 0
        xdmy = 0.0
        xdmln = 0.0
        xinc = 0.0
        t = 0.0
        series = False
        while True:
            nn = n + mm - 1
            fn = nn
            t = (fn + 1) * xln
            goto_l10 = False
            if abs(t) > elim:
                if t <= 0.0:
                    return math.nan
            else:
                if x < wdtol:
                    return r_pow_di(x, -n - 1)
                xm = yint + slope * fn
                mx = int(xm) + 1
                xmin = float(mx)
                broke = False
                if n != 0:
                    xm = -2.302 * rln - fmin2(0.0, xln)
                    arg = fmin2(0., xm / n)
                    eps_ = math.exp(arg)
                    xm = -arg if abs(arg) < 1.0e-3 else 1. - eps_
                    fln = x * xm / eps_
                    xm = xmin - x
                    if xm > 7.0 and fln < 15.0:
                        broke = True
                if broke:
                    series = True
                    break
                xdmy = x
                xdmln = xln
                xinc = 0.0
                if x < xmin:
                    nx = int(x)
                    xinc = xmin - nx
                    xdmy = x + xinc
                    xdmln = math.log(xdmy)
                t = fn * xdmln
                t1 = xdmln + xdmln
                t2 = t + xdmln
                tk = fmax2(abs(t), fmax2(abs(t1), abs(t2)))
                if tk <= elim:
                    goto_l10 = True
            if goto_l10:
                break
            mm -= 1
            if mm == 0:
                return 0.0
        if series:
            nn = int(fln) + 1
            np_ = n + 1
            t1 = (n + 1) * xln
            t = math.exp(-t1)
            s = t
            den = x
            for i in range(1, nn + 1):
                den += 1.
                s += math.pow(den, float(-np_))      # trm[i]
            return s
        # L10
        tss = math.exp(-t)
        tt = 0.5 / xdmy
        t1 = tt
        tst = wdtol * tt
        if nn != 0:
            t1 = tt + 1.0 / fn
        rxsq = 1.0 / (xdmy * xdmy)
        ta = 0.5 * rxsq
        t = (fn + 1) * ta
        s = t * bvalues[2]
        if abs(s) >= tst:
            tk = 2.0
            for k in range(4, 23):
                t = t * ((tk + fn + 1) / (tk + 1.0)) * ((tk + fn) / (tk + 2.0)) * rxsq
                trm_k = t * bvalues[k - 1]
                if abs(trm_k) < tst:
                    break
                s += trm_k
                tk += 2.
        s = (s + t1) * tss
        l20 = False
        if xinc != 0.0:
            nx = int(xinc)
            np_ = nn + 1
            if nx > 100:
                return math.nan
            if nn == 0:
                l20 = True
            else:
                xm = xinc - 1.0
                fx = x + xm
                for i in range(1, nx + 1):
                    s += math.pow(fx, float(-np_))   # trmr[i]
                    xm -= 1.
                    fx = x + xm
        if not l20:
            if fn != 0:
                return s                      # ans[mm-1] = s; m = 1: no lower derivatives
        else:
            for i in range(1, nx + 1):
                s += 1. / (x + (nx - i))
        # L30
        return s - xdmln

    @jit
    def digamma(x):
        if x != x:
            return x
        if x <= 0.:
            return math.nan                   # not reached: arguments are positive
        return -dpsifn1(x, 0)

    @jit
    def trigamma(x):
        if x != x:
            return x
        if x <= 0.:
            return math.nan
        return dpsifn1(x, 1)

    @jit
    def chebyshev_eval(x, a, n):
        if n < 1 or n > 1000:
            return math.nan
        if x < -1.1 or x > 1.1:
            return math.nan
        twox = x * 2
        b2 = 0.0
        b1 = 0.0
        b0 = 0.0
        for i in range(1, n + 1):
            b2 = b1
            b1 = b0
            b0 = twox * b1 - b2 + a[n - i]
        return (b0 - b2) * 0.5

    @jit
    def lgammacor(x):
        if x < 10:
            return math.nan
        elif x < 94906265.62425156:
            tmp = 10 / x
            return chebyshev_eval(tmp * tmp * 2 - 1, algmcs, 5) / x
        return 1 / (x * 12)

    @jit
    def gammafn_pos_small(x):
        """gammafn(x) for 0 < x <= 10 (the only range lgammafn uses here)."""
        n = int(x)
        y = x - n
        n -= 1
        value = chebyshev_eval(y * 2 - 1, gamcs, 22) + .9375
        if n == 0:
            return value
        if n < 0:
            if y < 2.2474362225598545e-308:
                return math.inf
            n = -n
            for i in range(n):
                value /= (x + i)
            return value
        for i in range(1, n + 1):
            value *= (y + i)
        return value

    @jit
    def r_lgammafn(x):
        """R nmath lgammafn(x) for x > 0."""
        if x != x:
            return x
        if x <= 0 and x == math.trunc(x):
            return math.inf
        y = abs(x)
        if y < 1e-306:
            return -math.log(y)
        if y <= 10:
            return math.log(abs(gammafn_pos_small(x)))
        if y > 2.5327372760800758e+305:
            return math.inf
        if x > 1e17:
            return x * (math.log(x) - 1.)
        elif x > 4934720.:
            return ln_sqrt_2pi + (x - 0.5) * math.log(x) - x
        return ln_sqrt_2pi + (x - 0.5) * math.log(x) - x + lgammacor(x)

    @jit
    def ll_kernel(y, mu, theta, keys, freqs, use_table):
        """lgamma_term + ll_part of conventional_loglikelihood_fast."""
        theta_neg1 = r_pow_di(theta, -1)
        lgamma_term = 0.0
        if use_table:
            for it in range(len(freqs)):
                lgamma_term += freqs[it] * c_lgamma(keys[it] + theta_neg1)
        else:
            for i in range(len(y)):
                lgamma_term += r_lgammafn(y[i] + theta_neg1)
        n = float(len(y))
        lgamma_term -= n * c_lgamma(theta_neg1)
        ll_part = 0.0
        for i in range(len(y)):
            ll_part += (-y[i] - theta_neg1) * math.log(mu[i] + theta_neg1)
        ll_part -= n * theta_neg1 * math.log(theta)
        return lgamma_term + ll_part

    @jit
    def score_kernel(y, mu, theta, keys, freqs, use_table, cr_term):
        """conventional_score_function_fast given its Cox-Reid term."""
        theta_neg1 = 1.0 / theta
        n = float(len(y))
        digamma_term = 0.0
        max_y = 0.0
        sum_y = 0.0
        sum_prod_y = 0.0
        if use_table:
            for it in range(len(freqs)):
                f = freqs[it]
                u = keys[it]
                digamma_term += f * digamma(u + theta_neg1)
                sum_y += f * u
                sum_prod_y += f * (u - 1) * u
                max_y = u if max_y < u else max_y
        else:
            for i in range(len(y)):
                u = y[i]
                digamma_term += digamma(u + theta_neg1)
                sum_y += u
                sum_prod_y += (u - 1) * u
                max_y = u if max_y < u else max_y
        corr = sum_prod_y / (2 * theta_neg1) if theta_neg1 > 1e5 else 0.0
        if max_y * 1e6 < theta_neg1:
            digamma_term = sum_y - corr
        else:
            digamma_term -= n * digamma(theta_neg1)
            digamma_term *= theta_neg1
            b = sum_y - corr
            digamma_term = b if b < digamma_term else digamma_term
        ll_part = 0.0
        for i in range(len(y)):
            mu_theta = mu[i] * theta
            if mu_theta < 1e-10:
                ll_part += mu_theta * mu_theta * (1 / (1 + mu_theta) - 0.5)
            elif mu_theta < 1e-4:
                inv = 1 / (1 + mu_theta)
                upper_bound = mu_theta * mu_theta * inv
                lower_bound = mu_theta * mu_theta * (inv - 0.5)
                suggest = (math.log(1 + mu_theta) - mu[i] / (mu[i] + theta_neg1))
                m1 = upper_bound if upper_bound < suggest else suggest
                ll_part += lower_bound if m1 < lower_bound else m1
            else:
                ll_part += math.log(1 + mu_theta) - mu[i] / (mu[i] + theta_neg1)
            ll_part += y[i] / (mu[i] + theta_neg1)
        ll_part *= theta_neg1
        return ll_part - digamma_term + cr_term * theta

    @jit
    def deriv_kernel(y, mu, theta, keys, freqs, use_table, cr_term, cr_term2):
        """conventional_deriv_score_function_fast given its Cox-Reid terms."""
        theta_neg1 = r_pow_di(theta, -1)
        theta_neg2 = r_pow_di(theta, -2)
        n = float(len(y))
        digamma_term = 0.0
        trigamma_term = 0.0
        if use_table:
            for it in range(len(freqs)):
                digamma_term += freqs[it] * digamma(keys[it] + theta_neg1)
                trigamma_term += freqs[it] * trigamma(keys[it] + theta_neg1)
            trigamma_term *= theta_neg2
            digamma_term -= n * digamma(theta_neg1)
            trigamma_term -= theta_neg2 * n * trigamma(theta_neg1)
        else:
            for i in range(len(y)):
                digamma_term += digamma(y[i] + theta_neg1)
            digamma_term -= n * digamma(theta_neg1)
            s = 0.0
            for i in range(len(y)):
                s += trigamma(y[i] + theta_neg1)
            trigamma_term = theta_neg2 * s
            trigamma_term -= theta_neg2 * n * trigamma(theta_neg1)
        ll_part_1 = 0.0
        ll_part_2 = 0.0
        for i in range(len(y)):
            ll_part_1 += math.log(1 + mu[i] * theta) + (y[i] - mu[i]) / (mu[i] + theta_neg1)
            ll_part_2 += (mu[i] * mu[i] * theta + y[i]) / (1 + mu[i] * theta) / (1 + mu[i] * theta)
        ll_part = -2 * theta_neg1 * (ll_part_1 - digamma_term) + (ll_part_2 + trigamma_term)
        return (ll_part + cr_term * r_pow_di(theta, 2) + (ll_part_1 - digamma_term) * theta_neg1
                + cr_term2 * theta)

    @jit
    def cr_terms(b, db, d2b, kind):
        """Cox-Reid terms of the three functions for a 1 x 1 ``b`` (Armadillo
        ``lu``/``inv_sympd``/``trace`` reduce to these scalar operations)."""
        if kind == 0:
            ld = 0.0                               # sum(log(diagvec(L))), L = 1
            ld += log_1e_50 if b < 1e-50 else math.log(b)
            return -0.5 * ld * cr, 0.0
        b_inv = 1.0 / (b + 1.0 * 1e-6)
        if kind == 1:
            return -0.5 * (b_inv * db) * cr, 0.0
        d_i_db = b_inv * db
        ddetb = d_i_db
        d2detb = ((r_pow_di(ddetb, 2) - d_i_db * d_i_db + b_inv * d2b))
        return (0.5 * r_pow_di(ddetb, 2) - 0.5 * d2detb) * cr, -0.5 * ddetb * cr

    return dict(digamma=digamma, trigamma=trigamma, r_lgammafn=r_lgammafn,
                ll_kernel=ll_kernel, score_kernel=score_kernel,
                deriv_kernel=deriv_kernel, cr_terms=cr_terms)


def _identity(f):
    return f


def _python_lgamma():
    if _C_LGAMMA is not None:
        return _C_LGAMMA
    return math.lgamma           # non-glibc platforms: CPython lgamma (not bitwise R)


_BACKENDS = {}


def _backend(name):
    k = _BACKENDS.get(name)
    if k is None:
        if name == 'numba':
            from numba import njit
            if _C_LGAMMA is None:
                raise RuntimeError('numba backend needs the C library lgamma')
            k = _build(njit(cache=False), _C_LGAMMA)
        else:
            k = _build(_identity, _python_lgamma())
        _BACKENDS[name] = k
    return k


def _default_backend():
    try:
        import numba  # noqa: F401
    except ImportError:
        return 'python'
    return 'numba' if _C_LGAMMA is not None else 'python'


_ACTIVE = [None]


def _kernels():
    if _ACTIVE[0] is None:
        _ACTIVE[0] = _default_backend()
    return _backend(_ACTIVE[0])


def _set_backend(name):
    """Test hook: ``'numba'`` or ``'python'`` (``None`` restores the default)."""
    if name not in (None, 'numba', 'python'):
        raise ValueError(name)
    _ACTIVE[0] = name


# ---------------------------------------------------------------------------
# Cox-Reid sums: Armadillo t(X) %*% (X % w) -> BLAS dgemv('T') for X = 1
# ---------------------------------------------------------------------------
def _blas_dgemv():
    from scipy.linalg import blas
    return blas.dgemv


_DGEMV = [None]


def _xtwx(v, x):
    """``model_matrix.t() * (model_matrix.each_col() % v)`` for an n x 1 ``model_matrix`` x.

    Armadillo (RcppArmadillo 15.8) forms ``B = x % v`` and calls ``gemv<true>`` ->
    BLAS ``dgemv('T', n, 1, 1.0, B, n, x, 1, 0.0, y, 1)`` (``gemv_emul_tinysq``,
    i.e. ``B[0] * x[0]``, when n == 1).
    """
    b = x * v
    if b.shape[0] == 1:
        return float(b[0] * x[0])
    if _DGEMV[0] is None:
        _DGEMV[0] = _blas_dgemv()
    return float(_DGEMV[0](1.0, b.reshape(-1, 1), x, trans=1)[0])


class _Gene:
    """Per-gene state for the three objective functions (one-column design ``x``)."""

    def __init__(self, y, mu, keys, freqs, backend=None, x=None):
        self.k = _kernels() if backend is None else _backend(backend)
        self.y = y
        self.mu = mu
        self.inv_mu = 1.0 / mu
        self.x = np.ones(len(y)) if x is None else np.ascontiguousarray(x, dtype=float)
        self.keys = keys
        self.freqs = freqs
        self.use_table = bool(len(keys) > 0 and len(keys) == len(freqs))
        if self.k is _BACKENDS.get('python'):
            # plain-Python loops are faster on lists; values are unchanged
            self.yk, self.muk = y.tolist(), mu.tolist()
            self.keysk, self.freqsk = keys.tolist(), freqs.tolist()
        else:
            self.yk, self.muk, self.keysk, self.freqsk = y, mu, keys, freqs

    def _w(self, theta):
        return 1.0 / (self.inv_mu + theta)

    def loglik(self, log_theta, do_cr_adj):
        theta = math.exp(log_theta)
        cr_term = 0.0
        if do_cr_adj:
            b = _xtwx(self._w(theta), self.x)
            cr_term = self.k['cr_terms'](b, 0.0, 0.0, 0)[0]
        return self.k['ll_kernel'](self.yk, self.muk, theta, self.keysk, self.freqsk,
                                   self.use_table) + cr_term

    def score(self, log_theta, do_cr_adj):
        theta = math.exp(log_theta)
        cr_term = 0.0
        if do_cr_adj:
            w = self._w(theta)
            dw = -1 * w * w
            cr_term = self.k['cr_terms'](_xtwx(w, self.x), _xtwx(dw, self.x), 0.0, 1)[0]
        return self.k['score_kernel'](self.yk, self.muk, theta, self.keysk, self.freqsk,
                                      self.use_table, cr_term)

    def deriv(self, log_theta, do_cr_adj):
        theta = math.exp(log_theta)
        cr_term = cr_term2 = 0.0
        if do_cr_adj:
            w = self._w(theta)
            dw = -1 * w * w
            d2w = -2 * dw * w
            cr_term, cr_term2 = self.k['cr_terms'](_xtwx(w, self.x), _xtwx(dw, self.x),
                                                   _xtwx(d2w, self.x), 2)
        return self.k['deriv_kernel'](self.yk, self.muk, theta, self.keysk, self.freqsk,
                                      self.use_table, cr_term, cr_term2)


# ---------------------------------------------------------------------------
# R mean() and var() of a double vector (long double accumulation)
# ---------------------------------------------------------------------------
def _r_mean(x):
    """``mean.default`` -> C ``real_mean`` (long double, one refinement pass)."""
    n = x.shape[0]
    xl = x.astype(np.longdouble)
    s = np.cumsum(xl)[-1]
    if not math.isfinite(float(s)):
        raise NotImplementedError('non-finite sum in mean()')
    s = s / np.longdouble(n)
    if math.isfinite(float(s)):
        t = np.cumsum(xl - s)[-1]
        s = s + t / np.longdouble(n)
    return float(s)


def _r_var(x):
    """``var(x)`` -> C ``cov_na_1`` (MEAN macro stored as double, long double sums)."""
    n = x.shape[0]
    if n <= 1:
        return math.nan
    xl = x.astype(np.longdouble)
    s = np.cumsum(xl)[-1]
    tmp = s / np.longdouble(n)
    if math.isfinite(float(tmp)):
        s2 = np.cumsum(xl - tmp)[-1]
        tmp = tmp + s2 / np.longdouble(n)
    xm = np.longdouble(float(tmp))
    d = xl - xm
    ss = np.cumsum(d * d)[-1]
    return float(ss / np.longdouble(n - 1))


# ---------------------------------------------------------------------------
# conventional_overdispersion_mle
# ---------------------------------------------------------------------------
def conventional_overdispersion_mle(y, mean_vector, do_cox_reid_adjustment=True, max_iter=200,
                                    model_matrix=None, backend=None):
    """``glmGamPoi:::overdispersion_mle_impl`` + ``conventional_overdispersion_mle``
    for a one-column ``model_matrix`` (default ``matrix(1, length(y), 1)``, the
    intercept design; ``subsample = FALSE``).

    Returns ``dict(estimate, iterations, message)`` as R does, plus diagnostics:
    ``stage`` ('all_zero', 'far_left', 'nlminb_hessian', 'nlminb_gradient',
    'nlminb_gradient_no_cr'), ``convergence`` of the last ``nlminb`` call (None
    without ``nlminb``), ``objective`` (``nlminb`` objective, i.e. the negative
    log-likelihood at the estimate) and ``evaluations``.
    """
    y = np.array(y, dtype=float).ravel()
    mu = np.array(mean_vector, dtype=float).ravel()
    if mu.size == 1:
        mu = np.repeat(mu, y.size)
    if y.size != mu.size:
        raise ValueError('y and mean must have the same length')
    if (np.isnan(y).any() or np.any(y < 0) or np.isnan(mu).any() or np.any(mu < 0)
            or not np.isfinite(y).all() or not np.isfinite(mu).all()):
        raise ValueError('y and mean must be finite and non-negative')
    x = None
    if model_matrix is not None:
        x = np.asarray(model_matrix, dtype=float)
        if x.ndim == 2:
            if x.shape[1] != 1:
                raise ValueError('only one-column model matrices are supported')
            x = x[:, 0]
        if x.shape != y.shape:
            raise ValueError('model_matrix must have one row per count')
    out = dict(estimate=math.nan, iterations=math.nan, message='', stage=None,
               convergence=None, objective=math.nan, evaluations=None)
    # R: make_table_if_small(y, stop_if_larger = length(y)/2); as<int> truncates
    keys, freqs = make_table_if_small(y, int(y.size / 2))
    if np.all(y == 0):
        return dict(out, estimate=0.0, iterations=0, message=MSG_ALL_ZERO, stage='all_zero')
    mu[mu == 0] = 1e-06
    gene = _Gene(y, mu, keys, freqs, backend, x)
    if gene.score(_FAR_LEFT, do_cox_reid_adjustment) < 0:
        return dict(out, estimate=0.0, iterations=0, message=MSG_FAR_LEFT, stage='far_left')
    m = _r_mean(y)
    start_value = (_r_var(y) - m) / (m * m)
    if math.isnan(start_value) or start_value <= 0:
        start_value = 0.5
    start = math.log(start_value)
    control = {'iter.max': max_iter}
    cr = do_cox_reid_adjustment

    res = nlminb(start, lambda lt: -gene.loglik(lt, cr), lambda lt: -gene.score(lt, cr),
                 hessian=lambda lt: -gene.deriv(lt, cr), lower=_LOWER, upper=_UPPER,
                 control=control)
    stage = 'nlminb_hessian'
    if res['convergence'] != 0:
        res = nlminb(start, lambda lt: -gene.loglik(lt, cr), lambda lt: -gene.score(lt, cr),
                     lower=_LOWER, upper=_UPPER, control=control)
        stage = 'nlminb_gradient'
        if res['convergence'] != 0:
            res = nlminb(start, lambda lt: -gene.loglik(lt, False),
                         lambda lt: -gene.score(lt, False),
                         lower=_LOWER, upper=_UPPER, control=control)
            stage = 'nlminb_gradient_no_cr'
    return dict(out, estimate=math.exp(res['par']), iterations=res['iterations'],
                message=res['message'], stage=stage, convergence=res['convergence'],
                objective=res['objective'], evaluations=res['evaluations'])


def overdispersion_mle_intercept(Y, Mu, do_cox_reid_adjustment=True, max_iter=200,
                                 model_matrix=None):
    """Row-wise :func:`conventional_overdispersion_mle` (genes x cells), as
    ``estimate_overdispersions_fast`` loops over genes.  Returns a dict of
    arrays ``estimate``, ``iterations`` and a list ``message``."""
    Y = np.asarray(Y, dtype=float)
    Mu = np.asarray(Mu, dtype=float)
    est = np.empty(Y.shape[0])
    it = np.empty(Y.shape[0])
    msg = []
    for g in range(Y.shape[0]):
        r = conventional_overdispersion_mle(Y[g], Mu[g], do_cox_reid_adjustment, max_iter,
                                            model_matrix)
        est[g] = r['estimate']
        it[g] = r['iterations']
        msg.append(r['message'])
    return dict(estimate=est, iterations=it, message=msg)


# ---------------------------------------------------------------------------
# glm_gp(Y, design = ~ 1, offset = log_umi, size_factors = FALSE) for one gene
# bin, as called by sctransform 0.4.3 fit_glmGamPoi_offset (vst v2).  The
# intercept design is a single group, so glm_gp_impl uses
# estimate_dispersions_roughly -> estimate_betas_roughly_group_wise ->
# estimate_betas_group_wise (C++ fitBeta_one_group Newton) -> Mu ->
# overdispersion_mle -> overdispersion_shrinkage(...)$dispersion_trend ->
# a second fitBeta_one_group from the first Beta.
# ---------------------------------------------------------------------------
def r_log_offset(log10_umi):
    """sctransform ``log(10^log10_umi)``: C library ``pow`` and ``log`` per cell."""
    return np.array([math.log(1.0 if v == 0.0 else math.pow(10.0, v)) for v in np.asarray(log10_umi, dtype=float)])


def _ms_mean(v):
    """matrixStats 1.5.0 ``rowMeans2``/``colMeans2`` (``refine = TRUE``) on doubles.

    Matched bitwise to the R build used for validation: double accumulation in
    column order, then one refinement pass ``avg + sum(x - avg) / n``.
    """
    n = v.shape[0]
    avg = float(np.cumsum(v)[-1]) / n
    if math.isfinite(avg):
        avg = avg + float(np.cumsum(v - avg)[-1]) / n
    return avg


def _ms_var(v):
    """matrixStats 1.5.0 ``rowVars`` (``refine = TRUE``): refined mean, then the
    double sum of squared deviations over ``n - 1``."""
    n = v.shape[0]
    if n <= 1:
        return math.nan
    d = v - _ms_mean(v)
    return float(np.cumsum(d * d)[-1]) / (n - 1)


def _r_rowmeans(m):
    """base ``rowMeans`` of a dense double matrix (long-double accumulation over
    columns, division in long double)."""
    m = np.asarray(m, dtype=float)
    return (np.cumsum(m.astype(np.longdouble), axis=1)[:, -1] / np.longdouble(m.shape[1])).astype(float)


def _r_dnorm(x):
    """R nmath ``dnorm4(x, 0, 1, FALSE)`` for |x| < 5."""
    x = abs(x)
    if not x < 5:
        raise NotImplementedError('dnorm port covers |x| < 5 only')
    return 0.398942280401432677939946059934 * math.exp(-0.5 * x * x)


def loc_median_fit(x, y, npoints):
    """glmGamPoi 1.26.0 ``loc_median_fit(x, y, npoints = npoints)`` with defaults
    ``weighted = TRUE``, ``ignore_zeros = FALSE``, ``sample_fraction = 1``.

    Same as ``sctidy._kernels.glmgampoi_122.loc_median_fit`` except that the kernel
    weights use R's ``dnorm`` arithmetic (SciPy's normal pdf differs in the last
    bit for some abscissae).
    """
    from sctidy._kernels.glmgampoi_122 import _r_seq, weighted_median
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    npoints = min(len(x), max(1, npoints))
    if len(x) == 0:
        return np.zeros(0)
    order = np.argsort(x, kind='stable')      # R order(): stable radix sort
    oy = y[order]
    half = int(math.floor(npoints / 2))
    start = half + 1
    end = len(x) - half
    if end < start:
        w = np.array([_r_dnorm(t) for t in _r_seq(-3., 3., len(x))])
        return np.full(len(x), weighted_median(oy, w, interpolate=True))
    weights = np.array([_r_dnorm(t) for t in _r_seq(-3., 3., half * 2 + 1)])
    res = np.full(len(x), np.nan)
    for idx in range(start, end + 1):
        res[idx - 1] = weighted_median(oy[idx - half - 1: idx + half], weights, interpolate=False)
    res[:max(1, start - 1)] = res[start - 1]
    res[min(len(x), end + 1) - 1:] = res[end - 1]
    rank = np.empty(len(x), dtype=int)
    rank[order] = np.arange(len(x))
    return res[rank]


def _newton_one_group_python(Y, off, thetas, init, tol, max_iter):
    G = Y.shape[0]
    beta_out = np.empty(G)
    iters = np.zeros(G, dtype=np.int64)
    offl = off.tolist()
    for g in range(G):
        y = Y[g]
        beta = float(init[g])
        theta = float(thetas[g])
        if math.isnan(beta) or math.isnan(theta):
            beta_out[g] = math.nan
            continue
        all_zero = not np.any(y != 0)
        it = 0
        while it < max_iter:
            if all_zero:
                beta = -math.inf
                break
            mu = np.array([math.exp(beta + o) for o in offl])
            denom = 1.0 + mu * theta
            dl = float(np.cumsum((y - mu) / denom)[-1])
            ddl = float(np.cumsum(mu * (1.0 + y * theta) / denom / denom)[-1])
            step = dl / ddl
            beta += step
            if abs(step) < tol:
                break
            elif math.isnan(beta):
                break
            it += 1
        beta_out[g] = beta
        iters[g] = it
    return beta_out, iters


def _newton_one_group_numba_src(Y, off, thetas, init, tol, max_iter):
    G, n = Y.shape
    beta_out = np.empty(G)
    iters = np.zeros(G, dtype=np.int64)
    for g in range(G):
        beta = init[g]
        theta = thetas[g]
        if math.isnan(beta) or math.isnan(theta):
            beta_out[g] = math.nan
            continue
        it = 0
        while it < max_iter:
            dl = 0.0
            ddl = 0.0
            all_zero = True
            for i in range(n):
                c = Y[g, i]
                all_zero = all_zero and c == 0
                mu = math.exp(beta + off[i])
                denom = 1.0 + mu * theta
                dl += (c - mu) / denom
                ddl += mu * (1.0 + c * theta) / denom / denom
            if all_zero:
                beta = -math.inf
                break
            step = dl / ddl
            beta += step
            if abs(step) < tol:
                break
            elif math.isnan(beta):
                break
            it += 1
        beta_out[g] = beta
        iters[g] = it
    return beta_out, iters


_NEWTON = {}


def _newton_one_group(Y, off, thetas, init, tol=1e-8, max_iter=100, backend=None):
    """C++ ``fitBeta_one_group`` (glmGamPoi 1.26.0, beta_estimation.cpp) for one
    group, same operation order; returns beta and iteration counts.  R falls
    back to ``optimize()`` when Newton does not converge; that fallback is not
    ported and is reported as an error."""
    name = (_ACTIVE[0] or _default_backend()) if backend is None else backend
    if name == 'numba':
        f = _NEWTON.get('numba')
        if f is None:
            from numba import njit
            f = _NEWTON['numba'] = njit(cache=False)(_newton_one_group_numba_src)
    else:
        f = _newton_one_group_python
    Y = np.ascontiguousarray(Y, dtype=float)
    beta, iters = f(Y, np.ascontiguousarray(off, dtype=float), np.ascontiguousarray(thetas, dtype=float),
                    np.ascontiguousarray(init, dtype=float), float(tol), int(max_iter))
    bad = (iters == max_iter) | np.isnan(beta)
    if np.any(bad):
        raise ValueError('glmGamPoi fitBeta_one_group Newton did not converge for '
                         f'{int(bad.sum())} gene(s); R falls back to optimize(), which is not ported')
    return beta, iters


def _mu_rows(beta, off):
    """``calculate_mu``: ``exp(Beta %*% t(X) + offset_matrix)`` for X = 1."""
    offl = off.tolist()
    return np.array([[math.exp(b + o) for o in offl] for b in beta.tolist()]).reshape(len(beta), len(off))


def glm_gp_offset_first_fit(Y, off, backend=None):
    """First beta fit of ``glm_gp(Y, ~ 1, offset = off, size_factors = FALSE)``.

    Y: dense genes x cells counts of ONE sctransform gene bin; off: natural log
    offsets (sctransform passes ``log(10^log10_umi)``, see :func:`r_log_offset`).
    Returns ``disp_init``, ``beta_init``, ``beta``, ``iterations``, ``mu`` and
    ``gene_means`` (``rowMeans2(Mu)``).
    """
    Y = np.ascontiguousarray(Y, dtype=float)
    off = np.ascontiguousarray(off, dtype=float)
    G, n = Y.shape
    e = np.array([math.exp(o) for o in off.tolist()])
    # estimate_dispersions_by_moment: colMeans2(exp(offset_matrix)) over G identical rows
    col_means = np.cumsum(np.broadcast_to(e, (G, n)), axis=0)[-1] / G
    col_means = col_means + np.cumsum(np.broadcast_to(e, (G, n)) - col_means, axis=0)[-1] / G
    xim = 1 / _r_mean(col_means)
    disp = np.empty(G)
    init = np.empty(G)
    for g in range(G):
        y = Y[g]
        bm = _ms_mean(y)
        val = (_ms_var(y) - xim * bm) / (bm * bm)
        disp[g] = 0.0 if (math.isnan(val) or val < 0) else val
        # estimate_betas_roughly_group_wise: log(rowMeans2(Y / exp(offset_matrix)))
        m = _ms_mean(y / e)
        init[g] = math.log(m) if m > 0 else (-math.inf if m == 0 else math.nan)
    beta, iters = _newton_one_group(Y, off, disp, init, backend=backend)
    beta = np.maximum(beta, -1e8)               # pmax(Beta, -1e8); solve(1, t(Beta)) is exact
    mu = _mu_rows(beta, off)
    return dict(disp_init=disp, beta_init=init, beta=beta, iterations=iters, mu=mu,
                gene_means=np.array([_ms_mean(r) for r in mu]))


def glm_gp_offset_refit(Y, off, thetas, beta_start, backend=None):
    """Second ``estimate_betas_group_wise`` call (``beta_mat_init = Beta``) at the
    dispersion trend; returns ``beta``, ``iterations`` and ``row_means`` (base
    ``rowMeans(fit$Mu)`` as used by sctransform's ``pmin(theta, rowMeans(Mu)/1e-4)``)."""
    Y = np.ascontiguousarray(Y, dtype=float)
    off = np.ascontiguousarray(off, dtype=float)
    beta, iters = _newton_one_group(Y, off, thetas, beta_start, backend=backend)
    beta = np.maximum(beta, -1e8)
    return dict(beta=beta, iterations=iters, row_means=_r_rowmeans(_mu_rows(beta, off)))
