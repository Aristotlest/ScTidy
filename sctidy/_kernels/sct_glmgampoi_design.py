"""Independent general-design Gamma--Poisson stages, ported from glmGamPoi 1.18.0
and validated against glmGamPoi 1.26.0.

No R, IO, stochastic fitting, count clipping, ridge or fallback estimator.
The 0.99 Cox--Reid adjustment is applied to the FULL design information.
"""
from decimal import Decimal, localcontext
from fractions import Fraction
import math

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import brentq, linprog

from sctidy._kernels.sct_glmgampoi_shrinkage import _loc_median_fit, _fit_variance_prior


# Exact Decimal negative-binomial identities for very large integer counts (used by
# _nb_terms). Moved here unchanged from the former SCT Decimal dispersion experiment
# (sctidy._sct_glmgampoi_solver, deleted 2026-11-29); numbers are unchanged. This
# general-design full-X Cox-Reid path is not glmGamPoi's intercept-only nlminb call,
# so it does not use sctidy._kernels.glmgampoi_overdisp.
# Exact Bernoulli numbers, computed from their defining recurrence.
def _bernoulli():
    b = [Fraction(1)]
    for n in range(1, 49):
        b.append(-sum(Fraction(math.comb(n + 1, k)) * b[k]
                      for k in range(n)) / (n + 1))
    return tuple(b[2::2])


_B = _bernoulli()
_CR = Decimal('0.495')
_FLOOR = Decimal('1e-50')


def _gamma_psi(x):
    """Log-gamma up to a common constant, and its analytic derivative."""
    shift_log = Decimal(0)
    shift_psi = Decimal(0)
    while x < 64:
        shift_log += x.ln()
        shift_psi += 1 / x
        x += 1
    lg = (x - Decimal('.5')) * x.ln() - x
    ps = x.ln() - 1 / (2 * x)
    for k, b in enumerate(_B, 1):
        v = Decimal(b.numerator) / Decimal(b.denominator)
        lg += v / (2 * k * (2 * k - 1) * x ** (2 * k - 1))
        ps -= v / (2 * k * x ** (2 * k))
    return lg - shift_log, ps - shift_psi


def _inputs(y, mu):
    y, mu = np.asarray(y), np.asarray(mu)
    if (y.ndim != 1 or mu.shape != y.shape or not y.size
            or y.dtype.kind not in 'iuf' or mu.dtype.kind not in 'iuf'
            or not np.isfinite(y).all() or not np.isfinite(mu).all()
            or np.any(y < 0) or np.any(y != np.floor(y)) or np.any(mu < 0)):
        raise ValueError('Require matched nonempty finite nonnegative integer counts and fixed means')
    # String conversion preserves integer input without first casting to float.
    return tuple(Decimal(str(v)) for v in y), tuple(Decimal(str(v)) for v in mu)


def _evaluate(y, mu, alpha):
    """Return high-precision objective and exact d/dalpha (internal Decimal)."""
    info0 = sum(mu)
    if alpha == 0:
        objective = -sum(mu) - _CR * max(info0, _FLOOR).ln()
        derivative = sum(((v-m)**2-v)/2 for v, m in zip(y, mu))
        if info0 > _FLOOR:
            derivative += _CR * sum(m*m for m in mu) / info0
        return objective, derivative
    r = 1 / alpha
    gr, pr = _gamma_psi(r) if any(v > 64 for v in y) else (None, None)
    objective = Decimal(0)
    score = Decimal(0)
    info = Decimal(0)
    info2 = Decimal(0)
    for v, m in zip(y, mu):
        if v <= 64:
            terms = [alpha * k for k in range(int(v))]
            objective += sum((1+t).ln() for t in terms)
            score += sum(t/(1+t) for t in terms)
        else:
            gv, pv = _gamma_psi(r + v)
            objective += gv - gr + v * alpha.ln()
            score += v - r * (pv - pr)
        t = alpha * m
        log = (1+t).ln()
        objective -= v * log + r * log
        score += r * (log - t/(1+t)) - v*t/(1+t)
        w = m / (1+t)
        info += w
        info2 += w*w
    objective -= _CR * max(info, _FLOOR).ln()
    if info > _FLOOR:
        score += _CR * alpha * info2 / info
    return objective, score / alpha


def _precision(y, mu):
    return 90 + max(abs(v.adjusted()) for v in (*y, *mu))


def _design(x, n):
    x = np.asarray(x)
    if x.ndim != 2 or x.shape[0] != n or not x.shape[1] or x.dtype.kind not in 'iuf' or not np.isfinite(x).all():
        raise ValueError('design must be a finite numeric cells x coefficients matrix')
    x = x.astype(float, copy=True)
    s = np.linalg.svd(x, compute_uv=False)
    if s[-1] <= s[0]*max(x.shape)*np.finfo(float).eps:
        raise ValueError('design is rank deficient')
    if s[0]/s[-1] > 1e10:
        raise ValueError('design is numerically near-collinear (condition > 1e10)')
    if n <= x.shape[1]:
        raise ValueError('insufficient residual df: require cells > rank(design)')
    q, r = np.linalg.qr(x, mode='reduced')
    return x, q, r


def _nb_terms(y, mu, alpha):
    """Stable omitted-constant NB likelihood and exact alpha score.

    Integer product identities avoid gamma cancellation at the Poisson limit.
    Very large integer counts use the accepted Decimal identity implementation.
    """
    if np.max(y) > 10000:
        yy, mm = _inputs(y, mu)
        with localcontext() as ctx:
            ctx.prec = _precision(yy, mm) + 30
            a = Decimal(str(alpha))
            f, d = _evaluate(yy, mm, a)
            w = sum(m/(1+a*m) for m in mm)
            # Remove ONLY the intercept adjustment, before adding full-X CR.
            return float(f + Decimal('.495')*max(w, Decimal('1e-50')).ln()), float(d-Decimal('.495')*sum((m/(1+a*m))**2 for m in mm)/w)
    if alpha == 0:
        return -float(np.sum(mu)), float(np.sum(((y-mu)**2-y)/2))
    vals, freq = np.unique(y, return_counts=True)
    logprod = 0.; prodscore = 0.
    for v, f in zip(vals, freq):
        k = np.arange(int(v), dtype=float)
        logprod += f*np.log1p(alpha*k).sum()
        prodscore += f*np.sum(k/(1+alpha*k))
    t = alpha*mu
    h = np.log1p(t)-t/(1+t)
    small = t < 1e-3
    ts = t[small]
    # Series starts at second order; divide first to avoid underflow.
    hs = np.zeros(len(ts))
    for k in range(2, 12):
        hs += (-1)**k*(k-1)/k*ts**(k-2)
    h_over_a2 = h/alpha**2
    h_over_a2[small] = mu[small]**2*hs
    ll = logprod-float(np.sum(y*np.log1p(t)+np.log1p(t)/alpha))
    score = prodscore+float(np.sum(h_over_a2-y*mu/(1+t)))
    return ll, score


def _cr_objective_score(y, mu, design, alpha, *, do_cox_reid_adjustment=True):
    """Fixed-Mu objective and exact derivative; original-X logdet convention."""
    y, mu, x = np.asarray(y), np.asarray(mu), np.asarray(design)
    if (y.ndim != 1 or mu.shape != y.shape or x.ndim != 2 or x.shape[0] != len(y)
            or not np.isfinite(y).all() or np.any(y < 0) or np.any(y != np.floor(y))
            or not np.isfinite(mu).all() or np.any(mu <= 0)
            or not np.isscalar(alpha) or not np.isfinite(alpha) or alpha < 0):
        raise ValueError('Require valid counts, strictly positive fixed Mu, design and alpha')
    f, d = _nb_terms(y, mu, float(alpha))
    ld = 0.
    if do_cox_reid_adjustment:
        q, r = np.linalg.qr(x, mode='reduced')
        w = mu/(1+alpha*mu)
        info = q.T @ (w[:, None]*q)
        chol = np.linalg.cholesky(info)
        ld = 2*(np.log(np.diag(chol)).sum()+np.log(np.abs(np.diag(r))).sum())
        f -= .495*ld
        d += .495*np.trace(np.linalg.solve(info, q.T @ (w[:, None]**2*q)))
    return dict(objective=float(f), score_alpha=float(d), score_log_alpha=float(alpha*d), logdet=float(ld))


def _fit_dispersion(y, mu, x, cr, max_iter, *, poisson_objective_ties=False):
    base = dict(alpha=np.nan, converged=False, status='dispersion_failure', iterations=0,
                search_domain=(0., 1e-16, 1e16))
    def ev(a):
        return _cr_objective_score(y, mu, x, a, do_cox_reid_adjustment=cr)
    try:
        zero = ev(0.)
        candidates = [(0., zero, 'poisson_boundary')]
        grid = np.linspace(np.log(1e-16), np.log(1e16), 257)
        values = [ev(float(np.exp(z))) for z in grid]
        iterations = 0
        for l, h, vl, vh in zip(grid[:-1], grid[1:], values[:-1], values[1:]):
            if vl['score_log_alpha'] > 0 and vh['score_log_alpha'] <= 0:
                root, fit = brentq(lambda z: ev(float(np.exp(z)))['score_log_alpha'], l, h,
                                   xtol=1e-11, maxiter=max_iter, full_output=True)
                iterations += fit.iterations
                a = float(np.exp(root)); candidates.append((a, ev(a), 'converged'))
        candidates.extend([(float(np.exp(grid[k])), values[k], label)
                           for k, label in [(0, 'lower_search_boundary'), (-1, 'upper_search_boundary')]])
        a, val, status = max(candidates, key=lambda v: v[1]['objective'])
        if poisson_objective_ties and status == 'lower_search_boundary' and zero['score_alpha'] <= 0:
            # Batch-only opt-in: an alpha=1e-16 logdet roundoff must not beat
            # the exact Poisson endpoint when objectives agree to float error.
            tolerance = 64*np.finfo(float).eps*max(1., abs(zero['objective']))
            if val['objective']-zero['objective'] <= tolerance:
                a, val, status = 0., zero, 'poisson_boundary'
        if not np.isfinite(list(val.values())).all():
            return dict(base, status='numerical_range_failure')
        if status == 'converged' and abs(val['score_log_alpha']) > 1e-7*len(y):
            status = 'score_not_converged'
        return dict(base, **val, alpha=a, status=status, converged=status == 'converged', iterations=iterations)
    except (RuntimeError, ArithmeticError, ValueError, np.linalg.LinAlgError):
        return dict(base, status='numerical_or_iteration_failure')


def _mean_state(beta, y, x, off, alpha):
    """NB log likelihood (beta-dependent), score and observed negative Hessian."""
    eta = x @ beta + off
    with np.errstate(over='ignore', under='ignore', invalid='ignore'):
        mu = np.exp(eta)
    if not np.isfinite(mu).all() or np.any(mu <= 0):
        raise FloatingPointError('unrepresentable means')
    den = 1+alpha*mu
    ll = np.sum(y*eta-mu) if alpha == 0 else np.sum(y*eta-(y+1/alpha)*np.log1p(alpha*mu))
    score = x.T @ ((y-mu)/den)
    hessian = x.T @ ((mu*(1+alpha*y)/den**2)[:, None]*x)
    if not np.isfinite(ll) or not np.isfinite(score).all() or not np.isfinite(hessian).all():
        raise FloatingPointError('unrepresentable likelihood/information')
    return float(ll), score, hessian, mu


def _separated(y, q):
    """Detect a recession direction: zero on positive cells, negative on zeros.

    Positive means have no finite optimum along this direction. Bound the
    direction coordinates only to make the feasibility certificate finite;
    this is not a coefficient penalty or change to the fitted distribution.
    """
    zeros = y == 0
    if not zeros.any():
        return False
    fit = linprog(q[zeros].sum(axis=0), A_ub=q[zeros], b_ub=np.zeros(zeros.sum()),
                  A_eq=q[~zeros], b_eq=np.zeros((~zeros).sum()),
                  bounds=[(-1., 1.)]*q.shape[1], method='highs')
    # The zero direction is always feasible and the box keeps the LP bounded,
    # so only status 0 (optimal) is a valid certificate; anything else fails.
    if fit.status != 0:
        raise ArithmeticError(f'separation feasibility check failed: HiGHS status {fit.status} ({fit.message})')
    return fit.fun < -1e-9


def _fit_mean(y, q, off, alpha, max_iter, start=None):
    """Fixed-alpha Fisher scoring with likelihood line search, no CR mean term."""
    base = dict(beta=np.full(q.shape[1], np.nan), mu=np.full(len(y), np.nan),
                converged=False, status='mean_failure', iterations=0, score_norm=np.nan)
    if start is None:
        # Positive starting predictions only; no pseudocount enters the fit.
        start = np.linalg.lstsq(q, np.log(np.mean(y))-off, rcond=None)[0]
    b = start.copy()
    try:
        for it in range(max_iter+1):
            ll, score, _, mu = _mean_state(b, y, q, off, alpha)
            norm = float(np.max(np.abs(score)))
            if norm <= 1e-9*max(1., np.sum(y)):
                # Vanishing information may be a separated boundary, not an MLE.
                info = q.T @ ((mu/(1+alpha*mu))[:, None]*q)
                if np.linalg.cond(info) > 1e12 or np.max(np.abs(q @ b)) > 100:
                    return dict(base, status='separation_or_information_boundary', iterations=it)
                return dict(base, beta=b, mu=mu, converged=True, status='converged', iterations=it, score_norm=norm)
            if it == max_iter:
                return dict(base, status='iteration_limit', iterations=it, score_norm=norm)
            info = q.T @ ((mu/(1+alpha*mu))[:, None]*q)
            step = np.linalg.solve(info, score)
            accepted = False
            for k in range(60):
                proposal = b+step*2.**(-k)
                try:
                    new = _mean_state(proposal, y, q, off, alpha)[0]
                    if new >= ll-1e-12*max(1., abs(ll)):
                        b = proposal; accepted = True; break
                except FloatingPointError:
                    pass
            if not accepted:
                return dict(base, status='line_search_failure', iterations=it)
    except (FloatingPointError, np.linalg.LinAlgError, OverflowError):
        return dict(base, status='numerical_range_failure')


def _ids(values, size, name):
    if values is None:
        return pd.RangeIndex(size, name=name)
    ix = pd.Index(values, copy=True)
    if len(ix) != size or not ix.is_unique or ix.hasnans:
        raise ValueError(f'{name} must have matching length and unique nonmissing IDs')
    return ix


def _fit_glmgampoi(counts, design, *, offset=0., size_factors=False, overdispersion=True,
                  overdispersion_shrinkage=True, do_cox_reid_adjustment=True,
                  gene_ids=None, cell_ids=None, mean_max_iter=200, dispersion_max_iter=200,
                  poisson_objective_ties=False):
    if not isinstance(overdispersion_shrinkage, (bool, np.bool_)) or not isinstance(do_cox_reid_adjustment, (bool, np.bool_)):
        raise ValueError('shrinkage and Cox-Reid flags must be boolean')
    for value in (mean_max_iter, dispersion_max_iter):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 1:
            raise ValueError('iteration budgets must be positive integers')
    if isinstance(counts, pd.DataFrame):
        if gene_ids is not None or cell_ids is not None:
            raise ValueError('DataFrame counts supply their own gene/cell IDs')
        gene_ids, cell_ids = counts.index, counts.columns
        counts = counts.to_numpy(copy=True)
    c = counts if sparse.issparse(counts) else np.asarray(counts)
    if len(c.shape) != 2 or min(c.shape) < 1 or c.dtype.kind not in 'iuf':
        raise ValueError('counts must be nonempty numeric genes x cells')
    v = c.data if sparse.issparse(c) else c
    if not np.isfinite(v).all() or np.any(v < 0) or np.any(v != np.floor(v)):
        raise ValueError('counts must be finite nonnegative integers')
    if sparse.issparse(c):
        coo = c.tocoo(copy=True)
        if len(np.unique(np.column_stack((coo.row, coo.col)), axis=0)) != len(coo.data):
            raise ValueError('sparse counts require unique coordinates')
        c = c.tocsr(copy=True)
    g, n = c.shape
    if cell_ids is None and isinstance(design, pd.DataFrame):
        cell_ids = design.index
    genes, cells = _ids(gene_ids, g, 'gene'), _ids(cell_ids, n, 'cell')
    if isinstance(design, pd.DataFrame):
        if cell_ids is not None and not design.index.equals(cells):
            raise ValueError('design cell IDs/order must exactly match counts; no implicit alignment')
        cols = _ids(design.columns, design.shape[1], 'coefficient')
    else:
        cols = None
    x, q, r = _design(design, n)
    if cols is None:
        cols = pd.RangeIndex(x.shape[1], name='coefficient')
    off = np.asarray(offset)
    if off.dtype.kind not in 'iuf' or off.shape not in ((), (n,), (g, n)) or not np.isfinite(off).all():
        raise ValueError('offset must be a finite scalar, cell vector or genes x cells matrix')
    off = np.broadcast_to(off, (g, n)).astype(float, copy=True)
    if size_factors is False:
        sf = np.ones(n)
    elif isinstance(size_factors, str) and size_factors == 'normed_sum':
        sf = np.asarray(c.sum(axis=0)).ravel().astype(float)
        if np.any(sf <= 0) or not np.isfinite(sf).all():
            raise ValueError('normed_sum requires positive finite library sizes')
        sf = np.exp(np.log(sf)-np.mean(np.log(sf)))
    else:
        s = np.asarray(size_factors)
        if s.dtype.kind not in 'iuf' or s.shape not in ((), (n,)) or not np.isfinite(s).all() or np.any(s <= 0):
            raise ValueError('size_factors must be False, positive numeric scalar/vector or normed_sum')
        sf = np.broadcast_to(s, (n,)).astype(float, copy=True)
    off += np.log(sf)
    estimate = isinstance(overdispersion, (bool, np.bool_)) and bool(overdispersion)
    if isinstance(overdispersion, (bool, np.bool_)):
        a0 = np.zeros(g)
    else:
        a = np.asarray(overdispersion)
        if a.dtype.kind not in 'iuf' or a.shape not in ((), (g,)) or not np.isfinite(a).all() or np.any(a < 0):
            raise ValueError('overdispersion must be boolean or finite nonnegative scalar/gene vector')
        a0 = np.broadcast_to(a, (g,)).astype(float, copy=True)
    initial_mu = np.full((g, n), np.nan); mu = initial_mu.copy()
    beta = np.full((g, x.shape[1]), np.nan); beta0 = beta.copy()
    raw = np.full(g, np.nan); diagnostics = []
    with np.errstate(over='ignore', under='ignore', invalid='ignore'):
        exposure = np.exp(off)
    exposure_ok = np.isfinite(exposure).all() and np.all(exposure > 0)
    xim = 1/np.mean(exposure) if exposure_ok else np.nan
    for j in range(g):
        y = c[j:j+1].toarray().ravel() if sparse.issparse(c) else c[j].astype(float)
        d = dict(status='not_attempted', usable=False, initial_mean=None, dispersion=None, final_mean=None)
        diagnostics.append(d)
        if not np.any(y):
            initial_mu[j] = mu[j] = 0.; raw[j] = a0[j] = 0.
            d['status'] = 'all_zero_unidentifiable'
            continue
        if not exposure_ok:
            d['status'] = 'offset_numerical_range_failure'; continue
        try:
            if _separated(y, q):
                d['status'] = 'separated_mean_boundary'; continue
        except ArithmeticError:
            d['status'] = 'separation_check_failure'; continue
        if estimate:
            with np.errstate(over='ignore', invalid='ignore'):
                moment = (np.var(y, ddof=1)-xim*np.mean(y))/np.mean(y)**2
            if not np.isfinite(moment):
                d['status'] = 'initial_moment_range_failure'; continue
            a0[j] = max(0., moment)
        first = _fit_mean(y, q, off[j], a0[j], mean_max_iter)
        d['initial_mean'] = {k:v for k,v in first.items() if k not in ('beta','mu')}
        if not first['converged']:
            d['status'] = 'initial_mean_failure'; continue
        beta0[j] = np.linalg.solve(r, first['beta']); initial_mu[j] = first['mu']
        disp = (_fit_dispersion(y, first['mu'], x, do_cox_reid_adjustment, dispersion_max_iter,
                                poisson_objective_ties=poisson_objective_ties)
                if estimate else dict(alpha=a0[j], status='supplied', converged=True))
        d['dispersion'] = disp
        if disp['status'] not in ('converged','poisson_boundary','supplied'):
            d['status'] = disp['status']; continue
        raw[j] = disp['alpha']; d['status'] = 'raw_fitted'
    active = np.array([d['status'] == 'raw_fitted' for d in diagnostics])
    latest = raw.copy(); shrink = None
    if overdispersion_shrinkage and active.any():
        means = initial_mu.mean(axis=1)
        trend = np.full(g, np.nan)
        npoints = (min(int(active.sum()), max(100, int(.1*g))) if estimate
                   else max(1, int(np.rint(.1*active.sum()))))
        try:
            if estimate:
                trend[active] = _loc_median_fit(means[active], raw[active], npoints=npoints)
            else:
                # glm_gp_impl passes disp_trend=TRUE without an npoints override
                # for supplied dispersion: loc_median_fit's own fraction default.
                trend[active] = _loc_median_fit(means[active], raw[active])
            ql = np.full(g, np.nan)
            with np.errstate(divide='ignore', over='ignore', under='ignore', invalid='ignore'):
                lm = np.log(means[active])
                ql[active] = np.exp(np.logaddexp(0, lm+np.log(raw[active]))
                                    - np.logaddexp(0, lm+np.log(trend[active])))
            if not np.isfinite(ql[active]).all() or np.any(ql[active] <= 0):
                raise ValueError('QL ratio numerical range failure')
            prior = _fit_variance_prior(ql, n-x.shape[1], covariate=means,
                                        abundance_trend=bool(estimate and g >= 100))
            shrink = dict(dispersion_trend=trend, ql_disp_estimate=ql,
                          ql_disp_trend=prior['variance0'], ql_disp_shrunken=prior['var_post'],
                          ql_df0=prior['df0'], prior=prior, support=active.copy(), npoints=npoints)
            latest = trend
        except ValueError as exc:
            shrink = dict(status='shrinkage_failure', reason=str(exc), support=active.copy())
            latest[:] = np.nan
    for j in np.flatnonzero(active):
        d = diagnostics[j]
        if not np.isfinite(latest[j]):
            d['status'] = 'shrinkage_failure'; continue
        y = c[j:j+1].toarray().ravel() if sparse.issparse(c) else c[j].astype(float)
        last = _fit_mean(y, q, off[j], latest[j], mean_max_iter, start=r @ beta0[j])
        d['final_mean'] = {k:v for k,v in last.items() if k not in ('beta','mu')}
        if last['converged']:
            beta[j] = np.linalg.solve(r, last['beta']); mu[j] = last['mu']
            d.update(status=d['dispersion']['status'], usable=True)
        else:
            d['status'] = 'final_mean_failure'
    theta = np.full(g, np.nan)
    np.divide(1., raw, out=theta, where=raw > 0); theta[raw == 0] = np.inf
    return dict(beta=beta, alpha=raw, theta=theta, mu=mu, initial_beta=beta0,
                initial_alpha=a0, initial_mu=initial_mu, alpha_for_mean=latest,
                shrinkage=shrink, diagnostics=diagnostics, gene_ids=genes, cell_ids=cells,
                coefficient_names=cols, offset=off, size_factors=sf, residual_df=n-x.shape[1],
                rank=x.shape[1], usable=np.array([d['usable'] for d in diagnostics]),
                sequence='moment/supplied alpha -> mean -> fixed-initial-Mu raw alpha -> optional NB trend/QL -> mean refit',
                target_version='glmGamPoi 1.26.0',
                numerical_policy='exact full-design CR; no upstream ridged-score/status parity; exchangeable abundance ties')


# Predictor and per-batch design matrices of the SCT routes (formerly spatial_sct; moved
# unchanged so the shared glmGamPoi pipeline does not import the spatial module).
def _predictor_matrix(obs, names, *, binary=False):
    """Expand explicitly declared factors with deterministic treatment contrasts."""
    import pandas as pd
    columns, values, factors = [], [], {}
    for name in names:
        if name not in obs:
            raise ValueError(f'predictor {name!r} is absent from obs')
        s = obs[name]
        if isinstance(s.dtype, pd.CategoricalDtype):
            levels = list(s.cat.categories)
            if (s.isna().any() or len(levels) < 2
                    or any(not isinstance(x, str) or not x.strip() for x in levels)):
                raise ValueError(f'categorical predictor {name!r} requires >=2 nonempty string levels without missing values')
            if any(not (s == level).any() for level in levels):
                raise ValueError(f'categorical predictor {name!r} has unused levels')
            expanded = [name + level for level in levels[1:]]
            values.extend((s == level).to_numpy(dtype=float) for level in levels[1:])
            columns.extend(expanded)
            factors[name] = dict(levels=levels, reference=levels[0],
                                 columns=expanded, coding='contr_treatment',
                                 ordered=bool(s.cat.ordered))
        else:
            if s.dtype.kind not in ('iufb' if binary else 'iuf') or not np.isfinite(s.to_numpy(dtype=float)).all():
                raise ValueError(f'predictor {name!r} must be finite numeric or explicit categorical')
            values.append(s.to_numpy(dtype=float)); columns.append(name)
    if len(set(columns)) != len(columns) or set(columns) & {'intercept', 'log10_depth', 'log_umi', 'theta', 'poisson', 'outlier'}:
        raise ValueError('expanded predictor columns collide with coefficient names')
    return (np.column_stack(values) if values else np.empty((len(obs), 0)), columns, factors)


def _batch_design(obs, latent_var, batch_column, *, _check_rank=True):
    """Private source design: ~(latent_var):batch + batch + 0.

    Factors use explicit treatment contrasts, including ordered factors. Batch
    levels are never dropped or sorted. Call on each library (and sampled
    subset) with its original categorical schema before attempting a fit.
    """
    import pandas as pd

    if not isinstance(batch_column, str) or batch_column not in obs:
        raise ValueError('batch_column must name an explicit categorical obs column')
    if not isinstance(latent_var, (list, tuple)) or not latent_var or any(
            not isinstance(k, str) for k in latent_var) or len(set(latent_var)) != len(latent_var):
        raise ValueError('latent_var must be a nonempty list of unique column names')
    if batch_column in latent_var:
        raise ValueError('batch_column cannot also be a latent variable')
    s = obs[batch_column]
    if not isinstance(s.dtype, pd.CategoricalDtype):
        raise ValueError('batch_column requires explicit categorical levels in this partition')
    levels = list(s.cat.categories)
    if (s.isna().any() or len(levels) < 2 or any(
            not isinstance(k, str) or not k.strip() for k in levels)):
        raise ValueError('batch_column requires >=2 nonempty string levels without missing values')
    if any(not (s == k).any() for k in levels):
        raise ValueError('batch_column has unused or sampled-missing levels; no level dropped')
    indicators = [(s == k).to_numpy(dtype=float) for k in levels]
    names = [batch_column + k for k in levels]
    values = list(indicators)
    owners = list(levels)
    factors = {}
    for term in latent_var:
        # Expand one term at a time: R orders factor contrasts within each batch.
        if term == 'log_umi':
            if term not in obs or obs[term].dtype.kind not in 'iuf' or not np.isfinite(obs[term]).all():
                raise ValueError('log_umi must contain finite full-source log10 depth')
            v, cols, f = obs[[term]].to_numpy(dtype=float), [term], {}
        else:
            v, cols, f = _predictor_matrix(obs, [term], binary=True)
        factors.update(f)
        for level, indicator in zip(levels, indicators):
            for j, col in enumerate(cols):
                names.append(col + ':' + batch_column + level)
                values.append(v[:, j] * indicator)
                owners.append(level)
    if len(set(names)) != len(names):
        raise ValueError('batch coefficient names collide')
    x = np.column_stack(values)
    # Correction substitutes medians before model.matrix; its target is allowed
    # to be rank deficient (it is evaluated, never fitted).
    if _check_rank:
        _design(x, len(obs))
    return dict(matrix=x, coefficient_names=names, coefficient_batches=owners,
                batch_column=batch_column, levels=levels, factors=factors,
                formula='~ (' + ' + '.join(latent_var) + ') : ' + batch_column
                        + ' + ' + batch_column + ' + 0')
