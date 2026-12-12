"""qvalue / enrichit q-value estimation, ported from R (package-internal helpers).

* :func:`r_seq` -- R ``seq.default(from, to, by)`` (double path).
* :func:`pi0est` -- ``qvalue::pi0est`` (qvalue 2.46), smoother and bootstrap.
* :func:`qvalue` -- ``qvalue::qvalue(p, lambda, pi0.method)`` with the default
  ``lfdr.out = TRUE``; ``lfdr`` values are not computed, only its failure for
  fewer than two p-values (``density()`` bandwidth) is reproduced.
* :func:`calculate_qvalue` -- enrichit 0.2.7 ``calculate_qvalue``: smoother,
  then bootstrap at ``lambda = 0.05``, ``seq(0, .9, .05)``, ``seq(0, .95, .05)``.

R ``warning()`` and ``message()`` are both emitted as :class:`UserWarning`.
``smooth.spline`` is the bit-level port in :mod:`sctidy._r.smooth_spline`.
"""
from __future__ import annotations

import math
import warnings

import numpy as np

from sctidy._r.stats import r_quantile7
from sctidy._r.smooth_spline import SmoothSplineError, predict_fitted, smooth_spline_df

__all__ = ['QvalueError', 'r_seq', 'pi0est', 'qvalue', 'calculate_qvalue']

_DBL_EPS = 2.220446049250313e-16

INVALID_P_WARNING = ('Invalid p-values detected (NA, non-finite, <0, or >1). '
                     'qvalue will be computed on valid p-values only.')
FAILED_MESSAGE = ('qvalue::qvalue() could not estimate q-values; the qvalue column is NA '
                  'and p.adjust is unaffected. Reason: ')

_PI0_LE0 = ('ERROR: The estimated pi0 <= 0. Check that you have valid p-values '
            'or use a different range of lambda.')
_QUANTILE_NA = "missing values and NaN's not allowed if 'na.rm' is FALSE"
_DENSITY_N = 'need at least 2 points to select a bandwidth automatically'


class QvalueError(ValueError):
    """An R ``stop()`` raised inside ``qvalue::pi0est`` / ``qvalue::qvalue``."""


def r_seq(from_, to, by):
    """R ``seq(from, to, by)`` for double arguments (``seq.default``).

    ``from + (0:n) * by`` with ``n = as.integer((to - from)/by + 1e-10)``, then
    ``pmin(., to)`` (``pmax`` for negative ``by``), as R computes it.
    """
    from_, to, by = float(from_), float(to), float(by)
    if not (math.isfinite(from_) and math.isfinite(to)):
        raise ValueError("'from' and 'to' must be finite numbers")
    delta = to - from_
    if delta == 0 and to == 0:
        return np.array([to])
    n = delta / by
    if not math.isfinite(n):
        if by == 0 and delta == 0:
            return np.array([from_])
        raise ValueError("invalid '(to - from)/by'")
    if n < 0:
        raise ValueError("wrong sign in 'by' argument")
    if n > 2147483647:
        raise ValueError("'by' argument is much too small")
    if abs(delta) / max(abs(to), abs(from_)) < 100 * _DBL_EPS:
        return np.array([from_])
    n = int(n + 1e-10)
    x = from_ + np.arange(n + 1, dtype=np.float64) * by
    return np.minimum(x, to) if by > 0 else np.maximum(x, to)


def _default_lambda():
    return r_seq(0.05, 0.95, 0.05)


def pi0est(p, lambda_=None, pi0_method='smoother', smooth_df=3):
    """``qvalue::pi0est(p, lambda, pi0.method, smooth.df)`` (``smooth.log.pi0 = FALSE``).

    Returns a dict with ``pi0``, ``pi0_lambda``, ``lambda_``, ``pi0_smooth``
    (``None`` for bootstrap / single lambda) and ``spline`` (the
    ``smooth.spline`` fit for the smoother, else ``None``). R errors raise
    :class:`QvalueError` (or :class:`~sctidy._r.smooth_spline.SmoothSplineError`,
    a ``ValueError`` too).
    """
    p = np.asarray(p, dtype=np.float64).ravel()
    p = p[~np.isnan(p)]
    if pi0_method not in ('smoother', 'bootstrap'):
        raise QvalueError("'arg' should be one of \"smoother\", \"bootstrap\"")
    m = p.size
    lam = np.sort(np.asarray(_default_lambda() if lambda_ is None else lambda_,
                             dtype=np.float64).ravel())
    ll = lam.size
    if m == 0:
        # R continues with min(p) = Inf and fails later on NA/NaN pi0
        raise QvalueError('no non-missing p-values')
    if p.min() < 0 or p.max() > 1:
        raise QvalueError('ERROR: p-values not in valid range [0, 1].')
    if 1 < ll < 4:
        raise QvalueError(f'ERROR: length(lambda)={ll}. If length of lambda greater than 1, '
                          'you need at least 4 values.')
    if ll == 0 or lam.min() < 0 or lam.max() >= 1:
        raise QvalueError('ERROR: Lambda must be within [0, 1).')
    pi0_smooth = None
    spline = None
    if ll == 1:
        # mean(logical): long-double count / n
        cnt = int(np.count_nonzero(p >= lam[0]))
        frac = float(np.longdouble(cnt) / np.longdouble(m))
        pi0 = frac / (1.0 - lam[0])
        pi0_lambda = np.array([pi0])
        pi0 = min(pi0, 1.0)
    else:
        # tabulate(findInterval(p, lambda)) has length max(1, max bin): shorter than
        # ll when max(p) < max(lambda), so [ll:1] indexes NA and cumsum is NA.
        bins = np.searchsorted(lam, p, side='right')
        nbins = max(1, int(bins.max()))
        if nbins < ll:
            pi0_lambda = np.full(ll, np.nan)
            if pi0_method == 'smoother':
                raise SmoothSplineError('missing or infinite values in inputs are not allowed')
            raise QvalueError(_QUANTILE_NA)
        tab = np.bincount(bins, minlength=nbins + 1)[1:nbins + 1]
        ind = np.arange(ll, 0, -1)
        cs = np.cumsum(tab[ind - 1])
        pi0_rev = cs.astype(np.float64) / (float(m) * (1.0 - lam[ind - 1]))
        pi0_lambda = pi0_rev[::-1].copy()
        if pi0_method == 'smoother':
            spline = smooth_spline_df(lam, pi0_lambda, smooth_df)
            pi0_smooth = predict_fitted(spline, lam)
            pi0 = _r_min1(pi0_smooth[ll - 1])
        else:
            minpi0 = float(r_quantile7(pi0_lambda, np.array([0.1]))[0])
            W = np.array([np.count_nonzero(p >= l) for l in lam], dtype=np.float64)
            fm = float(m)
            one_l = 1.0 - lam
            mse = (W / ((fm * fm) * (one_l * one_l))) * (1.0 - W / fm) \
                + (pi0_lambda - minpi0) * (pi0_lambda - minpi0)
            pi0 = _r_min1(float(np.min(pi0_lambda[mse == np.min(mse)])))
    if not pi0 > 0:
        if math.isnan(pi0):
            raise QvalueError('missing value where TRUE/FALSE needed')
        raise QvalueError(_PI0_LE0)
    return {'pi0': float(pi0), 'pi0_lambda': pi0_lambda, 'lambda_': lam,
            'pi0_smooth': pi0_smooth, 'spline': spline}


def _r_min1(v):
    """R ``min(v, 1)`` for a scalar (NaN propagates)."""
    return v if (math.isnan(v) or v < 1.0) else 1.0


def _qvalues_from_pi0(p, pi0):
    """``pi0 * pmin(1, cummin(p[o] * m / i))[ro]`` with ``o = order(p, decreasing = TRUE)``."""
    m = p.size
    o = np.argsort(-p, kind='stable')
    i = np.arange(m, 0, -1, dtype=np.float64)
    q = np.minimum(1.0, np.minimum.accumulate((p[o] * float(m)) / i))
    out = np.empty(m)
    out[o] = q
    return pi0 * out


def qvalue(p, lambda_=None, pi0_method='smoother'):
    """``qvalue::qvalue(p, lambda = lambda_, pi0.method = pi0_method)``.

    NA (NaN) entries are kept as NaN. Returns a dict with ``pi0``, ``qvalues``,
    ``pi0_lambda``, ``lambda_``, ``pi0_smooth`` and ``spline``.
    """
    p_in = np.asarray(p, dtype=np.float64).ravel()
    keep = ~np.isnan(p_in)
    pv = p_in[keep]
    if pv.size and (pv.min() < 0 or pv.max() > 1):
        raise QvalueError('p-values not in valid range [0, 1].')
    est = pi0est(pv, lambda_=lambda_, pi0_method=pi0_method)
    q = _qvalues_from_pi0(pv, est['pi0'])
    if pv.size < 2:
        # lfdr(): density(qnorm(p)) needs >= 2 points for bw.nrd0
        raise QvalueError(_DENSITY_N)
    out = p_in.copy()
    out[keep] = q
    est = dict(est)
    est['qvalues'] = out
    return est


_CASCADE = (
    ('smoother', None, 'smoother'),
    ('bootstrap_0.05', (0.05,), 'bootstrap'),
    ('bootstrap_seq0_0.9', ('seq', 0.0, 0.9, 0.05), 'bootstrap'),
    ('bootstrap_seq0_0.95', ('seq', 0.0, 0.95, 0.05), 'bootstrap'),
)


def _calculate_qvalue_details(pvals):
    """enrichit ``calculate_qvalue`` with the cascade step and pi0 estimate."""
    pv = np.asarray(pvals, dtype=np.float64).ravel()
    out = np.full(pv.size, np.nan)
    res = {'qvalues': out, 'step': None, 'pi0': None, 'estimate': None}
    if pv.size == 0:
        res['step'] = 'empty'
        return res
    ok = np.isfinite(pv) & (pv >= 0) & (pv <= 1)
    if not ok.all():
        warnings.warn(INVALID_P_WARNING, UserWarning, stacklevel=3)
    p = pv[ok]
    if p.size == 0:
        res['step'] = 'no_valid'
        return res
    if np.all(p == 1):
        out[ok] = 1.0
        res['step'] = 'all_one'
        return res
    if np.all(p == 0):
        out[ok] = 0.0
        res['step'] = 'all_zero'
        return res
    last_err = None
    for step, lam_spec, method in _CASCADE:
        if lam_spec is None:
            lam = None
        elif lam_spec[0] == 'seq':
            lam = r_seq(*lam_spec[1:])
        else:
            lam = np.array(lam_spec, dtype=np.float64)
        try:
            est = qvalue(p, lambda_=lam, pi0_method=method)
        except ValueError as err:  # QvalueError / SmoothSplineError (R stop())
            last_err = err
            continue
        out[ok] = est['qvalues']
        res.update(step=step, pi0=est['pi0'], estimate=est)
        return res
    reason = str(last_err) if last_err is not None else (
        'the p-value distribution does not allow it (all p-values are close together)')
    warnings.warn(FAILED_MESSAGE + reason, UserWarning, stacklevel=3)
    res['step'] = 'failed'
    return res


def calculate_qvalue(p):
    """enrichit 0.2.7 ``calculate_qvalue(pvals)``: q-values as a float64 array.

    Invalid entries (NaN, non-finite, outside [0, 1]) get NaN with a warning;
    when every qvalue step fails all entries are NaN and a warning (R
    ``message()``) gives the reason.
    """
    return _calculate_qvalue_details(p)['qvalues']
