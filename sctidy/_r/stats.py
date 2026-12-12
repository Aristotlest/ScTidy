"""R base/stats numerical semantics shared across scTidy (private).

One canonical copy of small R numerics that several modules reproduce:
``p.adjust`` (stats), ``quantile(type = 7)`` (stats), and ``sum``/``mean``
for doubles (base summary.c, 80-bit long-double accumulator on x86-64).
Each follows the R arithmetic order so results match R to the last bit where
the platform long double matches R's ``LDOUBLE``. Validated through the R
oracle tests of the modules that use them (fgsea, expression violin, cell
cycle, AUCell thresholds, QC report, dot plot, Louvain, gene-score
correlation, NicheNet, ambient RNA, cell calling, Monocle).
"""
import math

import numpy as np

P_ADJUST_METHODS = ('holm', 'hochberg', 'hommel', 'bonferroni', 'BH', 'BY', 'fdr', 'none')


def r_sum(values):
    """R ``sum`` for doubles: sequential long-double accumulation, returned as double."""
    x = np.asarray(values, dtype=np.longdouble).ravel()
    return float(np.add.accumulate(x)[-1]) if x.size else 0.0


def r_mean(values):
    """R ``mean.default`` for doubles (summary.c).

    Sequential long-double sum / n, then, if that is finite, one long-double
    residual-correction pass. Empty input gives NaN, as in R.
    """
    x = np.asarray(values, dtype=np.longdouble).ravel()
    n = np.longdouble(x.size)
    if not x.size:
        return float('nan')
    s = np.add.accumulate(x)[-1] / n
    if np.isfinite(float(s)):
        s = s + np.add.accumulate(x - s)[-1] / n
    return float(s)


def r_quantile7(values, probs):
    """R ``quantile(x, probs, type = 7)`` with R's interpolation arithmetic.

    ``probs`` is a 1-D array (vectorised); ``values`` must be non-empty and
    NaN-free (callers handle R's ``na.rm``/empty cases explicitly).
    """
    x = np.sort(np.asarray(values, dtype=np.float64), kind='stable')
    n = x.size
    index = 1.0 + max(n - 1, 0) * probs
    lo = np.floor(index).astype(np.int64)
    hi = np.ceil(index).astype(np.int64)
    qs = x[lo - 1].copy()
    upper = x[hi - 1]
    interp = (index > lo) & (upper != qs)
    h = (index - lo)[interp]
    qs[interp] = (1.0 - h) * qs[interp] + h * upper[interp]
    return qs


def p_adjust(p, method='BH', n=None):
    """R ``stats::p.adjust(p, method, n)``.

    NaN is kept; the default ``n`` is the number of non-NaN values (R evaluates
    ``n = length(p)`` after NA removal). ``n`` smaller than that is an error,
    and ``n <= 1`` returns ``p`` unchanged, as in R.
    """
    if method not in P_ADJUST_METHODS:
        raise ValueError(f'method must be one of {", ".join(P_ADJUST_METHODS)}')
    p = np.asarray(p, dtype=np.float64)
    out = p.copy()
    keep = ~np.isnan(p)
    q = p[keep]
    lp = q.size
    n = lp if n is None else n
    if n < lp:
        raise ValueError('n must be at least the number of non-missing p-values')
    if n <= 1:
        return out
    if method == 'fdr':
        method = 'BH'
    if n == 2 and method == 'hommel':
        method = 'hochberg'
    if method == 'bonferroni':
        res = np.minimum(1.0, n * q)
    elif method == 'holm':
        o = np.argsort(q, kind='stable')
        i = np.arange(1, lp + 1)
        res = np.empty(lp)
        res[o] = np.minimum(1.0, np.maximum.accumulate((n - i + 1) * q[o]))
    elif method in ('hochberg', 'BH', 'BY'):
        o = np.argsort(-q, kind='stable')                 # order(p, decreasing = TRUE)
        i = np.arange(lp, 0, -1)                          # lp:1
        if method == 'hochberg':
            vals = (n + 1 - i) * q[o]
        elif method == 'BH':
            vals = n / i * q[o]
        else:
            s = r_sum(1.0 / np.arange(1, n + 1))
            vals = s * n / i * q[o]
        res = np.empty(lp)
        res[o] = np.minimum(1.0, np.minimum.accumulate(vals))
    elif method == 'hommel':
        ps = np.concatenate([q, np.ones(n - lp)]) if n > lp else q
        i = np.arange(1, n + 1)
        o = np.argsort(ps, kind='stable')
        ps = ps[o]
        qq = np.full(n, np.min(n * ps / i))
        pa = qq.copy()
        for m in range(n - 1, 1, -1):
            i1 = np.arange(0, n - m + 1)
            i2 = np.arange(n - m + 1, n)
            q1 = np.min(m * ps[i2] / np.arange(2, m + 1))
            qq[i1] = np.minimum(m * ps[i1], q1)
            qq[i2] = qq[n - m]
            pa = np.maximum(pa, qq)
        full = np.empty(n)
        full[o] = np.maximum(pa, ps)
        res = full[:lp]
    else:  # none
        res = q
    out[keep] = res
    return out


def p_adjust_bh(p, n=None):
    """R ``p.adjust(p, "BH", n)``; see :func:`p_adjust`."""
    return p_adjust(p, 'BH', n)


# --- R 4.6 stats::wilcox.test, two-sample, two-sided, mu = 0 -------------------------------

def _r_choose(n, k):
    """R nmath ``choose(n, k)`` for nonnegative integers (k_small_max = 30 product path)."""
    if k < 30:
        if n - k < k:
            k = n - k
        if k < 0:
            return 0.0
        if k == 0:
            return 1.0
        r = float(n)
        for j in range(2, k + 1):
            r *= (n - j + 1) / j
        return float(np.rint(r))
    if n - k < 30:
        return _r_choose(n, n - k)
    # R uses R_forceint(exp(lfastchoose(n, k))) here; the exact integer differs by < 1e-13 relative.
    import math
    return float(math.comb(n, k))


def _wilcox_counts(m, n):
    """Exact counts c(k) = #{x-rank subsets with U = k}, k = 0..m*n, returned as doubles (R's w[])."""
    # Gaussian binomial coefficient prod_{i=1..m} (1 - q^(n+i)) / (1 - q^i), exact integer arithmetic.
    poly = [1]
    for i in range(1, m + 1):
        grown = poly + [0] * (n + i)
        for k in range(len(poly)):
            grown[k + n + i] -= poly[k]
        quotient = [0] * (len(grown) - i)
        rem = grown[:]
        for k in range(len(quotient)):
            quotient[k] = rem[k]
            rem[k + i] += rem[k]
        poly = quotient
    return np.asarray([float(c) for c in poly[:m * n + 1]])


def _r_pwilcox(q, m, n, lower_tail=True):
    """R nmath ``pwilcox`` (no ties)."""
    q = np.floor(q + 1e-7)
    if q < 0:
        return 0.0 if lower_tail else 1.0
    if q >= m * n:
        return 1.0 if lower_tail else 0.0
    w = _wilcox_counts(m, n)
    c = _r_choose(m + n, n)
    p = 0.0
    if q <= m * n / 2:
        upper = int(q) + 1
    else:
        upper = int(m * n - q)
        lower_tail = not lower_tail
    for i in range(upper):
        p += w[i] / c
    return p if lower_tail else 0.5 - p + 0.5


def _r_dpermdist2(scores, m):
    """R stats C ``dpermdist2`` (Streitberg-Roehmel shift algorithm), row-vectorised.

    ``scores`` are sorted integer scores; returns the density over sums 1..sum_b.
    """
    scores = np.asarray(scores, dtype=np.int64)
    sum_a = int(m)
    sum_b = int(scores[len(scores) - sum_a:].sum())
    H = np.zeros((sum_a + 1, sum_b + 1))
    H[0, 0] = 1.0
    s_a = s_b = 0
    for score in scores.tolist():
        s_a += 1
        s_b += score
        min_b = min(sum_b, s_b)
        if min_b < score:
            continue
        for i in range(min(sum_a, s_a), 0, -1):
            # C loop j = min_b..score reads row i-1 only, so the row update is order-free.
            H[i, score:min_b + 1] += H[i - 1, 0:min_b + 1 - score]
    d = H[sum_a, 1:].copy()
    if not np.all(np.isfinite(d)):
        raise ValueError('overflow error; cannot compute exact distribution')
    msum = float(np.add.accumulate(d)[-1]) if d.size else 0.0
    if not np.isfinite(msum) or msum == 0.0:
        raise ValueError('overflow error; cannot compute exact distribution')
    return d / msum


def _r_pwilcox_ties(q, m, n, z, lower_tail=True):
    """R 4.6 stats:::.pwilcox with a rank vector ``z`` (conditional exact distribution)."""
    integer = bool(np.all(z == np.floor(z)))
    s = np.arange(0, m * n + 1, dtype=float) if integer else np.arange(0, 2 * m * n + 1) / 2
    f = 1 if integer else 2
    dens = _r_dpermdist2(np.sort((f * z).astype(np.int64)), m)
    x = f * (s + m * (m + 1) / 2)
    xi = x.astype(np.int64)
    ok = (x == xi) & (xi >= 1) & (xi <= dens.size)
    d = np.zeros(s.size)
    d[ok] = dens[xi[ok] - 1]
    y = r_sum(d[s < q + 1e-8])
    if lower_tail:
        return min(y, 1.0)
    if abs(y - 1) < 2.0 ** -6:
        return r_sum(d[s >= q + 1e-8])
    return 1 - y


def r_wilcox_test_p(x, y, *, exact=None, correct=True):
    """Two-sided p-value of R 4.6 ``stats::wilcox.test(x, y)`` (two-sample, mu = 0).

    ``exact=None`` follows R 4.6: the exact test is used whenever both samples
    have fewer than 50 observations, **with or without ties** (R >= 4.5 uses the
    conditional permutation distribution under ties; earlier R fell back to the
    normal approximation). The asymptotic branch reproduces R 4.6 arithmetic,
    including ``2 * min(p, 1 - p)`` for the two-sided p-value and the
    tie-corrected variance; ``correct=True`` is the continuity correction only
    (R applies the Edgeworth expansion only for numeric ``correct > 0``).
    Callers must remove non-finite values. Constant input follows R 4.6: the
    exact branch gives 1 (a point-mass permutation distribution), the
    asymptotic branch gives NaN.
    """
    from scipy.special import ndtr
    from scipy.stats import rankdata

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    nx, ny = len(x), len(y)
    if nx < 1 or ny < 1:
        raise ValueError('not enough observations')
    r = rankdata(np.concatenate([x, y]))
    ties = np.unique(r).size != r.size
    stat = r_sum(r[:nx]) - nx * (nx + 1) / 2
    if exact is None:
        exact = nx < 50 and ny < 50
    if exact:
        if ties:
            lower = _r_pwilcox_ties(stat, nx, ny, r)
            upper = _r_pwilcox_ties(stat - 0.25, nx, ny, r, lower_tail=False)
        else:
            lower = _r_pwilcox(stat, nx, ny)
            upper = _r_pwilcox(stat - 0.25, nx, ny, lower_tail=False)
        return float(min(2 * lower, 2 * upper, 1.0))
    _, nties = np.unique(r, return_counts=True)
    nties = nties.astype(float)
    sigma = np.sqrt((nx * ny / 12) * ((nx + ny + 1) - r_sum(nties ** 3 - nties) / ((nx + ny) * (nx + ny - 1))))
    z = stat - nx * ny / 2
    if correct:
        z = z - np.sign(z) * 0.5
    if sigma == 0:  # all values tied: R gives z = 0/0 = NaN
        return float('nan')
    p = float(ndtr(z / sigma))
    return float(2 * min(p, 1 - p))


# R sd / signif / seq.int / dnorm / bw.nrd0 / BinDist / approx (formerly in
# sc_aucell_thresholds; moved unchanged so plotting modules can share them).
_LD = np.longdouble


def _sd(x):
    """R ``sd`` (cov.c two-pass in long double); NaN for fewer than two values."""
    x = np.asarray(x, dtype=_LD)
    n = x.size
    if n < 2:
        return math.nan
    m = np.sum(x) / n
    m = m + np.sum(x - m) / n
    return math.sqrt(float(np.sum((x - m) * (x - m)) / (n - 1)))

def _signif(x, digits):
    """R ``signif`` (fprec) for finite x."""
    if x == 0 or not math.isfinite(x):
        return x
    sgn = -1.0 if x < 0 else 1.0
    x = abs(x)
    l10 = math.log10(x)
    e10 = int(digits - 1 - math.floor(l10))
    if e10 > 0:
        p10 = 10.0 ** e10
        return sgn * (np.rint(x * p10) / p10)
    p10 = 10.0 ** (-e10)
    return sgn * (np.rint(x / p10) * p10)

def _seq_len_out(start, stop, n):
    """R ``seq.int(from, to, length.out = n)``: ``from + i * by`` with the last value ``to``."""
    out = start + np.arange(n) * ((stop - start) / (n - 1)) if n > 1 else np.array([start])
    out[-1] = stop
    return out

def _dnorm(x, sd):
    """R ``dnorm(x, 0, sd)`` (dnorm4 with the large-x split), vectorized."""
    z = np.abs(x / sd)
    out = np.zeros_like(z)
    small = z < 5
    out[small] = 0.398942280401432677939946059934 * np.exp(-0.5 * z[small] * z[small]) / sd
    big = (~small) & (z <= math.sqrt(-2 * math.log(2) * (-1021 + 1 - 53)))
    zb = z[big]
    x1 = np.ldexp(np.rint(np.ldexp(zb, 16)), -16)
    x2 = zb - x1
    out[big] = 0.398942280401432677939946059934 / sd * (
        np.exp(-0.5 * x1 * x1) * np.exp((-0.5 * x2 - x1) * x2))
    return out

def _bw_nrd0(x):
    hi = _sd(x)
    q = r_quantile7(np.asarray(x, dtype=float), np.array([0.25, 0.75]))
    lo = min(hi, (q[1] - q[0]) / 1.34)
    if not lo:
        lo = hi or abs(float(x[0])) or 1.0
    return 0.9 * lo * len(x) ** (-0.2)

def _bin_dist(x, lo, hi, n):
    """R C_BinDist with equal weights 1/nx (length 2n output)."""
    y = np.zeros(2 * n)
    w = 1.0 / x.size
    delta = (hi - lo) / (n - 1)
    pos = (x - lo) / delta
    ix = np.floor(pos).astype(np.int64)
    fx = pos - ix
    inner = (ix >= 0) & (ix <= n - 2)
    np.add.at(y, ix[inner], w * (1 - fx[inner]))
    np.add.at(y, ix[inner] + 1, w * fx[inner])
    left = ix == -1
    np.add.at(y, np.zeros(left.sum(), dtype=np.int64), w * fx[left])
    right = ix == n - 1
    np.add.at(y, ix[right], w * (1 - fx[right]))
    return y

def _approx(xp, fp, x):
    """R ``approx`` linear interpolation (approx1 formula), xp strictly increasing."""
    i = np.clip(np.searchsorted(xp, x, side='right') - 1, 0, xp.size - 2)
    j = i + 1
    out = fp[i] + (fp[j] - fp[i]) * ((x - xp[i]) / (xp[j] - xp[i]))
    out = np.where(x == xp[j], fp[j], out)
    out = np.where(x == xp[i], fp[i], out)
    return out
