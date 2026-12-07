"""AUCell ``AUCell_exploreThresholds`` port: per-regulon AUC activity thresholds.

Port of AUCell 1.28 ``.auc_assignmnetThreshold_v6`` with its R dependencies:
``ks.test`` (two-sample, ``alternative='less'``, exact for ``n_x * n_y < 10000``),
``hist(breaks=100)`` bin counts, ``density(adjust=dens_adjust, cut=0)`` (linear
binning + FFT, R 4.4 coordinates), mixtools 2.0 ``normalmixEM`` (k = 2 and 3,
ECM updates, random starts and restarts) and ``qnorm``. All random numbers come
from an R Mersenne-Twister/Inversion stream started with ``set.seed(seed)`` and
consumed in the same order as R (regulons in column order), so the result equals
``set.seed(seed); AUCell_exploreThresholds(t(auc), plotHist=FALSE)``.

Thresholds are descriptive cut-offs on a cell-level score distribution; they
are not tests of regulon activity.
"""
from decimal import Decimal, getcontext
import math
import numbers
import warnings

import numpy as np
import pandas as pd
from scipy.special import ndtri

from sctidy.sc_cell_cycle import _RRandom
from sctidy._r_stats import r_mean, r_quantile7
from sctidy._threads import SKIP_PACKAGE_FRAMES, single_threaded
from sctidy._boundary import sctidy_io

__all__ = ['explore_aucell_thresholds']

_LD = np.longdouble


class _RError(Exception):
    """An R-level error inside a tryCatch (mixtools fit returns NULL)."""


# --------------------------------------------------------------------------
# R RNG extras on top of sc_cell_cycle._RRandom
# --------------------------------------------------------------------------
def _exp_q():
    getcontext().prec = 50
    ln2 = Decimal(2).ln()
    q, term, total = [], Decimal(1), Decimal(0)
    for k in range(1, 17):
        term = term * ln2 / k
        total += term
        q.append(float(total) if k < 16 else 1.0)
    return q


_EXP_Q = _exp_q()


def _exp_rand(rng):
    """R ``exp_rand`` (Ahrens & Dieter 1972, algorithm SA)."""
    q = _EXP_Q
    a = 0.0
    u = rng.unif_rand()
    while u <= 0.0 or u >= 1.0:
        u = rng.unif_rand()
    while True:
        u += u
        if u > 1.0:
            break
        a += q[0]
    u -= 1.0
    if u <= q[0]:
        return a + u
    i = 0
    ustar = rng.unif_rand()
    umin = ustar
    while True:
        ustar = rng.unif_rand()
        if umin > ustar:
            umin = ustar
        i += 1
        if not u > q[i]:
            break
    return a + umin * q[0]


def _rexp(rng, rate):
    """R ``rexp(length(rate), rate)``: ``(1/rate) * exp_rand()`` per element."""
    out = []
    for r in rate:
        scale = 1.0 / r
        if not math.isfinite(scale) or scale <= 0.0:
            out.append(0.0 if scale == 0.0 else math.nan)
        else:
            out.append(scale * _exp_rand(rng))
    return np.array(out)


def _rnorm(rng, mean, sd):
    out = []
    for m, s in zip(mean, sd):
        if math.isnan(m) or not math.isfinite(s) or s < 0:
            out.append(math.nan)
        elif s == 0 or not math.isfinite(m):
            out.append(m)
        else:
            out.append(m + s * rng.norm_rand())
    return np.array(out)


def _runif(rng, n, a=0.0, b=1.0):
    if not (math.isfinite(a) and math.isfinite(b)) or b < a:
        return np.full(n, math.nan)
    if a == b:
        return np.full(n, a)
    return np.array([a + (b - a) * rng.unif_rand() for _ in range(n)])


# --------------------------------------------------------------------------
# R numerics
# --------------------------------------------------------------------------
def _sum(x):
    return float(np.sum(np.asarray(x, dtype=_LD)))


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


def _fmt(x):
    """R ``as.character`` for a double in ``paste`` (15 significant digits)."""
    return f'{float(x):.15g}'


def _seq_len_out(start, stop, n):
    """R ``seq.int(from, to, length.out = n)``: ``from + i * by`` with the last value ``to``."""
    out = start + np.arange(n) * ((stop - start) / (n - 1)) if n > 1 else np.array([start])
    out[-1] = stop
    return out


def _qnorm(p, mean, sd):
    if math.isnan(sd) or math.isnan(mean):
        return math.nan
    if sd == 0:
        return mean
    return mean + sd * float(ndtri(p))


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


def _density(x, adjust, n=512):
    """R ``density(x, adjust=adjust, cut=0)``: returns (x grid, y)."""
    bw = adjust * _bw_nrd0(x)
    if not math.isfinite(bw):
        raise ValueError("non-finite 'bw'")
    if bw <= 0:
        raise ValueError("'bw' is not positive.")
    start, stop = float(np.min(x)), float(np.max(x))
    lo, up = start - 4 * bw, stop + 4 * bw
    y = _bin_dist(x, lo, up, n)
    kords = _seq_len_out(0.0, (2 * n - 1) / (n - 1) * (up - lo), 2 * n)
    kords[n + 1:] = -kords[1:n][::-1]
    kords = _dnorm(kords, bw)
    conv = np.fft.ifft(np.fft.fft(y) * np.conj(np.fft.fft(kords)))
    dens = np.maximum(0.0, conv.real[:n])
    xords = _seq_len_out(lo, up, n)
    grid = _seq_len_out(start, stop, n)
    return grid, _approx(xords, dens, grid)


def _hist_low_counts(v):
    """Counts of ``hist(v, breaks=100)`` bins 1:5 and 1:10 and total, for range [0, 1]."""
    breaks = np.arange(101) * 0.01            # pretty(c(0, 1), 100): unit * (0:100)
    diddle = 1e-7 * float(np.median(np.diff(breaks)))
    return (int(np.sum(v <= breaks[5] + diddle)), int(np.sum(v <= breaks[10] + diddle)), v.size)


# --------------------------------------------------------------------------
# ks.test(x, y, alternative = "less")
# --------------------------------------------------------------------------
def _psmirnov_exact_upper(stat, nx, ny, check):
    """P(D^- >= stat) under random labelling; ``check[k]`` marks positions k=1..N."""
    target = round(stat * nx * ny)
    if target <= 0:
        return 1.0
    total = math.comb(nx + ny, nx)
    alive = {0: 1}          # x-count -> paths that have not reached the threshold
    for k in range(1, nx + ny + 1):
        nxt = {}
        for i, c in alive.items():
            j = k - 1 - i
            for ii, jj in ((i + 1, j), (i, j + 1)):
                if ii > nx or jj > ny:
                    continue
                if check[k - 1] and jj * nx - ii * ny >= target:
                    continue
                nxt[ii] = nxt.get(ii, 0) + c
        alive = nxt
    return 1.0 - sum(alive.values()) / total


def _ks_less_pvalue(x, y):
    nx, ny = x.size, y.size
    exact = nx * ny < 10000
    w = np.concatenate([x, y])
    order = np.argsort(w, kind='stable')
    steps = np.where(order < nx, 1.0 / nx, -1.0 / ny)
    z = np.cumsum(steps.astype(_LD)).astype(np.float64)
    sw = w[order]
    distinct = np.diff(sw) != 0
    ties = np.unique(w).size < w.size
    if ties:
        z = z[np.r_[np.flatnonzero(distinct), w.size - 1]]
    stat = -float(np.min(z))
    if math.isnan(stat):
        return math.nan
    if stat <= 0:
        return 1.0
    if stat > 1:
        return 0.0
    if exact:
        check = np.r_[distinct, True] if (ties and distinct.any()) else np.ones(w.size, bool)
        p = _psmirnov_exact_upper(stat, nx, ny, check)
    else:
        n = nx * ny / (nx + ny)
        p = 1 - (-math.expm1(-2 * n * stat * stat))
    return min(1.0, max(0.0, p))


# --------------------------------------------------------------------------
# mixtools::normalmixEM(x, k, fast = FALSE) with default constraints (ECM on)
# --------------------------------------------------------------------------
def _normpost(x, mu, sigma, lam):
    n, k = x.size, mu.size
    ratio = lam / sigma
    with np.errstate(divide='ignore', invalid='ignore'):
        log_ratio = np.log(ratio)
        res2 = (x[:, None] - mu[None, :]) ** 2
        std = res2 / (2.0 * sigma * sigma)
    minj = np.zeros(n, dtype=np.int64)
    smin = std[:, 0].copy()
    for j in range(1, k):
        better = std[:, j] < smin
        minj[better] = j
        smin[better] = std[better, j]
    work = np.empty((n, k))
    rowsum = np.ones(n)
    rmin = ratio[minj]
    with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
        for j in range(k):
            wj = (ratio[j] / rmin) * np.exp(smin - std[:, j])
            wj[minj == j] = 1.0
            work[:, j] = wj
            rowsum = np.where(minj == j, rowsum, rowsum + wj)
        post = work / rowsum[:, None]
        terms = np.log(rowsum) - smin + log_ratio[minj]
    loglik = float(np.cumsum(np.r_[-float(n) * 0.91893853320467274178, terms])[-1])
    return post, res2, loglik


def _col_means(post):
    return (np.sum(post.astype(_LD), axis=0) / post.shape[0]).astype(np.float64)


def _mix_init(x, k, rng, lam=None, mu=None, s=None):
    n = x.size
    xs = np.sort(x)
    bins = [xs[max(1, math.floor((j - 1) * n / k)) - 1:math.ceil(j * n / k)] for j in range(1, k + 1)]
    if s is None:
        s_hyp = np.array([_sd(b) for b in bins])
        if np.isnan(s_hyp).any():
            raise _RError('missing value where TRUE/FALSE needed')
        zero = s_hyp == 0
        if zero.any():
            s_hyp[zero] = _runif(rng, int(zero.sum()), 0.0, _sd(x))
        with np.errstate(divide='ignore'):
            s = 1.0 / _rexp(rng, s_hyp)
    if mu is None:
        mu = _rnorm(rng, [r_mean(b) for b in bins], s)
    if lam is None:
        while True:
            lam = _runif(rng, k)
            lam = lam / _sum(lam)
            if not lam.min() < 0.05:
                break
    else:
        lam = lam / _sum(lam)
    return lam, np.asarray(mu, float).copy(), np.asarray(s, float).copy()


def _normalmix_em(x, k, rng, epsilon=1e-8, maxit=1000, maxrestarts=20):
    n = x.size
    lam, mu, s = _mix_init(x, k, rng)
    restarts = 0
    while True:
        # in-loop normalmix.init: draws again only after a restart (lambda/mu/sigma NULL)
        lam, mu, s = _mix_init(x, k, rng, lam, mu, s)
        sigma = s.copy()
        diff, it = epsilon + 1, 0
        post, res, obsll = _normpost(x, mu, sigma, lam)
        restart = False
        while True:
            if it >= maxit:
                break
            if math.isnan(diff):
                raise _RError('missing value where TRUE/FALSE needed')
            if not diff > epsilon:
                break
            lam = _col_means(post)
            for j in range(k):
                mu[j] = _sum(post[:, j] * x) / (n * lam[j])
            post, res, _ = _normpost(x, mu, sigma, lam)
            lam = _col_means(post)
            for j in range(k):
                var = _sum(post[:, j] * res[:, j]) / (n * lam[j])
                sigma[j] = math.sqrt(var) if var >= 0 else math.nan
            small = sigma[~np.isnan(sigma)] < 1e-8
            if small.any():
                restart = True
                restarts += 1
                lam = mu = s = None
                if restarts > maxrestarts:
                    raise _RError('Too many tries!')
                break
            if np.isnan(sigma).any():
                raise _RError('missing value where TRUE/FALSE needed')
            post, res, newll = _normpost(x, mu, sigma, lam)
            diff = newll - obsll
            obsll = newll
            it += 1
        if not restart:
            return dict(lam=lam, mu=mu, sigma=sigma, loglik=obsll, n_iter=it, restarts=restarts)


def _fit(x, k, rng):
    try:
        return _normalmix_em(x, k, rng)
    except (_RError, FloatingPointError, ZeroDivisionError, ValueError):
        return None


# --------------------------------------------------------------------------
# .auc_assignmnetThreshold_v6
# --------------------------------------------------------------------------
def _which_max(values):
    """R ``which.max`` over a dict (first maximum, NaN ignored) -> key or None."""
    best, key = None, None
    for name, value in values.items():
        if not math.isnan(value) and (best is None or value > best):
            best, key = value, name
    return key


def _assign_threshold(name, auc, rng, threshold_p_value, smallest_pop_percent, dens_adjust):
    n_cells = auc.size
    skip_global, skip_red, skip_small = True, False, False
    comment = ''
    thrs = {}
    not_pop = 1 - smallest_pop_percent
    high = _signif(np.sum(auc > 0.2) / n_cells, 2)
    if high < 0.05:
        comment += f'Few cells have high AUC values ({_fmt(high)}% cells with AUC> 0.20). '
    n_zero = int(np.sum(auc == 0))
    if n_zero > n_cells * not_pop:
        skip_global = False
        comment += (f'{_fmt(round(n_zero / n_cells * 100))}% (more than {_fmt(not_pop)}%) '
                    'of AUC are zero. ')
    mean_auc, sd_auc = r_mean(auc), _sd(auc)
    sample = _rnorm(rng, [mean_auc] * max(100, n_cells), [sd_auc] * max(100, n_cells))
    if not _ks_less_pvalue(auc, sample) < 0.01:
        comment += 'The AUC might follow a normal distribution (random gene-set?). '
        skip_global = False
        thrs['outlierOfGlobal'] = _qnorm(1 - threshold_p_value / n_cells, mean_auc, sd_auc)
    low5, low10, total = _hist_low_counts(np.r_[0.0, auc / np.max(auc)])
    if low5 / total >= not_pop * 0.75:
        skip_global, skip_red, skip_small = False, True, True
    if low10 / total >= not_pop * 0.5:
        skip_small, skip_global = True, False
        thrs['tenPercentOfMax'] = float(np.max(auc)) * 0.1
    dens_x, dens_y = _density(auc, dens_adjust)
    infl = np.diff(np.sign(np.diff(dens_y)))
    maxima = np.flatnonzero(infl == -2)
    minima = np.flatnonzero(infl == 2)
    global_max = maxima[np.argmax(dens_y[maxima])] if maxima.size else None
    if global_max is None:
        minima = np.array([], dtype=np.int64)
    else:
        before = minima[minima < global_max]
        small_min = before[-1:] if (not skip_small and before.size) else before[:0]
        minima = np.r_[small_min, minima[minima > global_max]].astype(np.int64)
    dens_thr = None
    if minima.size:
        dens_thr = float(dens_x[minima.min()])
        if maxima.size:
            nxt = maxima[dens_x[maxima] > dens_thr]
            if not nxt.size or dens_y[nxt].max() / dens_y.max() < 0.05:
                dens_thr = None
    auc_sorted = np.sort(auc)
    k2 = _fit(auc_sorted, 2, rng)
    k3 = _fit(auc_sorted, 3, rng)
    if k2 is None and k3 is None and n_zero < n_cells * not_pop * 0.5:
        skip_global = False
    if k2 is not None:
        lo, hi = int(np.argmin(k2['mu'])), int(np.argmax(k2['mu']))
        h1 = 0.4 / k2['sigma'][lo] * k2['lam'][lo]
        h2 = 0.4 / k2['sigma'][hi] * k2['lam'][hi]
        taller = h1 < h2
        incl_first = mean_auc < k2['mu'][lo] + 1.5 * k2['sigma'][lo]
        incl_global = (k2['mu'][lo] > mean_auc - sd_auc) and (k2['mu'][hi] < mean_auc + sd_auc)
        if taller or (incl_first and incl_global):
            skip_global = False
            if incl_first and incl_global:
                comment += 'The global distribution overlaps the partial distributions. '
            if taller and not incl_global:
                comment += 'The right distribution is taller. '
    thrs['Global_k1'] = _qnorm(1 - (threshold_p_value / n_cells + smallest_pop_percent), mean_auc, sd_auc)
    if k2 is not None:
        lo = int(np.argmin(k2['mu']))
        thrs['L_k2'] = _qnorm(1 - threshold_p_value / n_cells, k2['mu'][lo], k2['sigma'][lo])
    if k3 is not None:
        hi = int(np.argmax(k3['mu']))
        value = _qnorm(threshold_p_value, k3['mu'][hi], k3['sigma'][hi])
        if math.isnan(value):
            raise ValueError(f'{name}: R_k3 threshold is NaN (AUCell errors here)')
        if value > 0:
            thrs['R_k3'] = value
    if dens_thr is not None:
        thrs['minimumDens'] = dens_thr
    pool = dict(thrs)
    if skip_global:
        pool.pop('Global_k1', None)
    if skip_red:
        pool = {key: v for key, v in thrs.items() if key != 'L_k2'}
    chosen = _which_max(pool)
    if chosen == 'minimumDens':
        tall = maxima[dens_y[maxima] > 1]
        if tall.size > 2:
            fcs = dens_y[tall[1:]] / dens_y[minima[:tall.size - 1]]
            if (fcs > 1.5).any():
                warnings.warn(f"{name}:\tCheck the AUC histogram. 'minimumDens' was selected as "
                              'the best threshold, but there might be several distributions in '
                              'the AUC.', UserWarning, skip_file_prefixes=SKIP_PACKAGE_FRAMES)
    if 'minimumDens' in thrs:
        chosen = 'minimumDens'
    if chosen is None:
        chosen = _which_max(thrs)
    if chosen is None:
        selected, method = 1.0, None
    else:
        selected, method = thrs[chosen], chosen
    candidates = [(key, v, int(np.sum(auc > v)) if not math.isnan(v) else pd.NA)
                  for key, v in thrs.items()]
    return selected, method, comment, candidates


@sctidy_io
@single_threaded
def explore_aucell_thresholds(auc, *, random_seed=1, threshold_p_value=0.01, smallest_pop_percent=0.25,
                              dens_adjust=2.0):
    """AUCell ``AUCell_exploreThresholds`` on a cells x regulons AUC table.

    Parameters
    ----------
    auc : pandas.DataFrame
        Cells x regulons AUC DataFrame (e.g. from
        ``sc_regulon_inference.run_pyscenic_aucell``); finite, nonnegative,
        unique string labels, at least 2 cells.
    random_seed : int
        R ``set.seed(random_seed)`` applied immediately before the call (AUCell itself
        uses the global R stream: ``ks.test`` reference sample and mixtools
        random starts).
    threshold_p_value, smallest_pop_percent, dens_adjust : float
        AUCell ``thrP`` (0.01), ``smallestPopPercent`` (0.25), ``densAdjust`` (2).

    Returns
    -------
    dict
        ``selected``: DataFrame indexed by regulon (input order) with
        ``threshold`` (AUCell ``aucThr$selected``; NaN for all-zero regulons,
        which AUCell skips with a warning), ``method`` (candidate name) and
        ``comment``. ``candidates``: long DataFrame ``regulon, method,
        threshold, n_cells`` (AUCell ``aucThr$thresholds``; ``n_cells`` counts
        AUC > threshold). Apply with ``binarize_pyscenic_activity(auc,
        result['selected']['threshold'], missing_threshold='na')``.

    Examples
    --------
    >>> from sctidy.sc_aucell_thresholds import explore_aucell_thresholds
    >>> threshold_res = explore_aucell_thresholds(auc_matrix, random_seed=1)
    >>> thresholds = threshold_res['selected']['threshold']
    """
    if not isinstance(auc, pd.DataFrame):
        raise TypeError('auc must be a cells x regulons DataFrame')
    for axis, labels in (('cell', auc.index), ('regulon', auc.columns)):
        if not all(isinstance(v, str) and v for v in labels) or labels.has_duplicates:
            raise ValueError(f'{axis} labels must be unique nonempty strings')
    if auc.shape[0] < 2 or auc.shape[1] < 1:
        raise ValueError('auc needs at least 2 cells and 1 regulon')
    values = auc.to_numpy()
    if values.dtype.kind not in 'iuf':
        raise ValueError('auc must be numeric')
    values = values.astype(np.float64)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError('auc must be finite and nonnegative')
    if isinstance(random_seed, (bool, np.bool_)) or not isinstance(random_seed, numbers.Integral):
        raise ValueError('random_seed must be an integer (R set.seed semantics)')
    for name, value, low, high in (('threshold_p_value', threshold_p_value, 0, 1),
                                   ('smallest_pop_percent', smallest_pop_percent, 0, 1),
                                   ('dens_adjust', dens_adjust, 0, math.inf)):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real) \
                or not low < value < high:
            raise ValueError(f'{name} must be a real number in ({low}, {high})')
    rng = _RRandom(int(random_seed))
    zero = [r for r, col in zip(auc.columns, values.T) if _sum(col) == 0]
    if zero:
        warnings.warn('Skipping genesets with all AUC 0: ' + ', '.join(zero), UserWarning,
                      skip_file_prefixes=SKIP_PACKAGE_FRAMES)
    rows, cands = [], []
    for regulon, col in zip(auc.columns, values.T):
        if regulon in zero:
            rows.append((regulon, math.nan, pd.NA, 'skipped: all AUC 0'))
            continue
        selected, method, comment, candidates = _assign_threshold(
            regulon, col, rng, float(threshold_p_value), float(smallest_pop_percent), float(dens_adjust))
        rows.append((regulon, float(selected), method if method else pd.NA, comment))
        cands.extend((regulon, m, v, c) for m, v, c in candidates)
    selected = pd.DataFrame(rows, columns=['regulon', 'threshold', 'method', 'comment']) \
        .set_index('regulon')
    selected['method'] = selected['method'].astype('string')
    selected.index.name = None
    candidates = pd.DataFrame(cands, columns=['regulon', 'method', 'threshold', 'n_cells'])
    candidates['n_cells'] = candidates['n_cells'].astype('Int64')
    attrs = dict(seed=int(random_seed), threshold_p_value=float(threshold_p_value), smallest_pop_percent=float(smallest_pop_percent),
                 dens_adjust=float(dens_adjust), source='AUCell_exploreThresholds port')
    selected.attrs.update(attrs)
    candidates.attrs.update(attrs)
    return {'selected': selected, 'candidates': candidates}
