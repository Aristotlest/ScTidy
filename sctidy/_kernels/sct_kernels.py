"""Native SCT numerical kernels; see licenses/sctransform/NOTICE.md.

Ports of R stats bandwidths, MASS theta.ml/glm.nb alternation, and SCT
regularization. No R runtime and no glmGamPoi estimator are used.
"""
import math
import warnings
import numpy as np
from scipy.special import digamma, polygamma, gammaln


def _zeroin(f, a, b, tol):
    fa, fb = f(a), f(b)
    c, fc = a, fa
    for _ in range(1001):
        prev = b-a
        if abs(fc) < abs(fb):
            a, b, c = b, c, b
            fa, fb, fc = fb, fc, fb
        act = 2*np.finfo(float).eps*abs(b)+tol/2
        step = (c-b)/2
        if abs(step) <= act or fb == 0:
            return b
        if abs(prev) >= act and abs(fa) > abs(fb):
            cb = c-b
            if a == c:
                t = fb/fa
                p, q = cb*t, 1-t
            else:
                q, t1, t2 = fa/fc, fb/fc, fb/fa
                p = t2*(cb*q*(q-t1)-(b-a)*(t1-1))
                q = (q-1)*(t1-1)*(t2-1)
            if p > 0:
                q = -q
            else:
                p = -p
            if p < .75*cb*q-abs(act*q)/2 and p < abs(prev*q/2):
                step = p/q
        if abs(step) < act:
            step = act if step > 0 else -act
        a, fa = b, fb
        b += step
        fb = f(b)
        if (fb > 0 and fc > 0) or (fb < 0 and fc < 0):
            c, fc = a, fa
    raise ValueError('R zeroin iteration limit')


def _bw_sj(x):
    x = np.asarray(x, dtype=float)
    n = len(x)
    scale = min(np.std(x, ddof=1), np.subtract(*np.percentile(x, [75, 25])) / 1.349)
    if n < 2 or not np.isfinite(scale) or scale <= 0:
        raise ValueError('SJ bandwidth requires a nondegenerate expression distribution')
    d = np.ptp(x) * 1.01 / 1000
    bins = np.trunc(x / d).astype(np.int64)
    hist = np.bincount(bins - bins.min(), minlength=1000).astype(float)
    cnt = np.correlate(hist, hist, mode='full')[len(hist)-1:len(hist)+999]
    cnt[0] = (cnt[0] - n) / 2
    def phi(h, degree):
        z = (np.arange(len(cnt)) * d / h) ** 2
        keep = z < 1000
        z = z[keep]
        poly = z*z-6*z+3 if degree == 4 else z**3-15*z*z+45*z-15
        diag = 3 if degree == 4 else -15
        return (2*np.sum(np.exp(-z/2)*poly*cnt[keep])+n*diag) / (n*(n-1)*h**(degree+1)*np.sqrt(2*np.pi))
    a, b = 1.24*scale*n**(-1/7), 1.23*scale*n**(-1/9)
    td = -phi(b, 6)
    if td <= 0 or phi(a, 4) <= 0:
        raise ValueError('SJ pilot bandwidth is undefined')
    alpha = 1.357*(phi(a, 4)/td)**(1/7)
    c1 = 1/(2*np.sqrt(np.pi)*n)
    def f(h):
        p = phi(alpha*h**(5/7), 4)
        return (c1/p)**0.2-h if p > 0 else np.nan
    upper = 1.144*scale*n**(-0.2)
    lower = upper*0.1
    tol = lower*0.1
    for i in range(1, 101):
        if f(lower)*f(upper) <= 0:
            return _zeroin(f, lower, upper, tol)
        if i % 2:
            upper *= 1.2
        else:
            lower /= 1.2
    raise ValueError('SJ bandwidth root was not bracketed')


def _smooth(x, y, points, bandwidth):
    # R ksmooth normal kernel: quartiles at +/- bandwidth/4.
    sd = bandwidth * 0.3706506
    z = (np.asarray(points)[:, None]-x[None, :])/sd
    w = np.exp(-0.5*z*z)
    w[np.abs(z) > 4] = 0
    if np.any(w.sum(axis=1) == 0):
        raise ValueError('No observations in smoothing window')
    return (w @ y) / w.sum(axis=1)


def _outliers(y, x):
    width = np.ptp(x)*_bw_sj(x)/2
    scores = []
    eps = np.finfo(float).eps
    for shift in (0, -width/2):
        breaks = np.arange(x.min()-eps*10+shift, x.max()+width, width)
        groups = np.searchsorted(breaks, x, side='left')
        s = np.zeros(len(x))
        for group in np.unique(groups):
            mask = groups == group
            v = y[mask]
            m = np.median(v)
            s[mask] = (v-m)/(1.4826*np.median(np.abs(v-m))+eps)
        scores.append(np.abs(s))
    return np.minimum(*scores) > 10


def _theta_ml(y, mu, diagnostics=None):
    t = len(y)/np.sum((y/mu-1)**2)
    delta = 1.
    it = 0
    with np.errstate(all='ignore'):
        while True:
            it += 1
            if it >= 25 or abs(delta) <= np.finfo(float).eps**0.25:
                break
            t = abs(t)
            score = math.fsum(digamma(t+y)-digamma(t)+np.log(t)+1-np.log(t+mu)-(y+t)/(mu+t))
            info = math.fsum(-polygamma(1,t+y)+polygamma(1,t)-1/t+2/(mu+t)-(y+t)/(mu+t)**2)
            delta = score/info
            t += delta
    if diagnostics is not None:
        diagnostics.update(updates=it-1, iteration_limit=it == 25)
    return max(t, 0), it == 25


def _nb_offset(y, depth):
    # MASS glm.nb alternates fixed-theta GLM and theta.ml on the previous mu.
    mu = depth * (y.sum()/depth.sum())
    th, limited = _theta_ml(y, mu)
    def loglik(t, m):
        return np.sum(gammaln(t+y)-gammaln(t)-gammaln(y+1)+t*np.log(t)+y*np.log(m)-(t+y)*np.log(t+m))
    if not np.isfinite(th) or th <= 0:
        return np.inf, np.log(y.sum()/depth.sum()), True
    lm = loglik(th, mu)
    d1 = np.sqrt(2*max(1,len(y)-1))
    lm0, delta = lm+2*d1, 1.
    intercept = np.log(y.sum()/depth.sum())
    for iteration in range(25):
        if abs(lm0-lm)/d1+abs(delta) <= 1e-8:
            break
        # Intercept-only log-link IRLS at fixed depth offset.
        beta = np.log(mu/depth).mean()
        for _ in range(25):
            m = depth*np.exp(beta)
            w = m/(1+m/th)
            step = np.sum((y-m)/(1+m/th))/w.sum()
            beta += step
            if abs(step) < 1e-10:
                break
        new_mu = depth*np.exp(beta)
        new_th, warn = _theta_ml(y, mu)
        limited |= warn
        if not np.isfinite(new_th) or new_th <= 0:
            return np.inf, np.log(y.sum()/depth.sum()), True
        delta = th-new_th
        th, mu, intercept = new_th, new_mu, beta
        lm0, lm = lm, loglik(th, mu)
    else:
        limited = True
    return th, intercept, limited


def _glm_nb_log(y, design, theta=np.inf, eta=None, diagnostics=None):
    """R glm.fit log-link IRLS, unit weights, full-rank two-column design."""
    eta = np.log(y + .1) if eta is None else eta.copy()
    eps = np.finfo(float).eps

    def fitted(e):
        with np.errstate(over='ignore'):
            return np.maximum(np.exp(e), eps)

    def deviance(m):
        term = y * np.log(np.maximum(1, y) / m)
        if np.isinf(theta):
            return 2 * np.sum(term - (y - m))
        return 2 * np.sum(term - (y + theta) * np.log((y + theta)/(m + theta)))

    mu = fitted(eta)
    old = deviance(mu)
    previous = None
    for iteration in range(25):
        w = np.sqrt(mu / (1 + mu/theta))
        z = eta + (y-mu)/mu
        beta, _, rank, _ = np.linalg.lstsq(design*w[:, None], z*w, rcond=1e-11)
        if rank != design.shape[1] or not np.isfinite(beta).all():
            raise ValueError('NB IRLS rank-deficient/non-finite fit')
        new_eta = design @ beta
        new_mu = fitted(new_eta)
        dev = deviance(new_mu)
        for _ in range(25):
            if np.isfinite(dev) and np.isfinite(new_mu).all():
                break
            if previous is None:
                raise ValueError('NB IRLS cannot find valid starting coefficients')
            beta = (beta + previous)/2
            new_eta = design @ beta
            new_mu = fitted(new_eta)
            dev = deviance(new_mu)
        else:
            raise ValueError('NB IRLS step halving failed')
        if abs(dev-old)/(.1+abs(dev)) < 1e-8:
            if diagnostics is not None:
                diagnostics.update(iterations=iteration+1, iteration_limit=False)
            return beta, new_mu, False
        previous, eta, mu, old = beta, new_eta, new_mu, dev
    if diagnostics is not None:
        diagnostics.update(iterations=25, iteration_limit=True)
    return beta, mu, True


def _nb(y, depth, diagnostics=None):
    """Port MASS 7.3-65 glm.nb alternation, not joint likelihood fitting.

    Failure is explicit: unlike SCT fit_nb's error-catching Poisson fallback,
    numerical errors are not silently replaced by another estimator.
    """
    design = np.column_stack([np.ones(len(y)), np.log10(depth)])
    if np.linalg.matrix_rank(design) != 2:
        raise ValueError('NB log-depth design is rank-deficient')
    glm_diag, theta_diag = {}, {}
    beta, mu, limited = _glm_nb_log(y, design, diagnostics=glm_diag)
    th, warn = _theta_ml(y, mu, diagnostics=theta_diag)
    limited |= warn
    glm_iterations = glm_diag['iterations']
    theta_updates = theta_diag['updates']
    glm_limit, theta_limit = glm_diag['iteration_limit'], warn
    alternations = 0
    alternating_limit = False

    def loglik(t, m):
        return np.sum(gammaln(t+y)-gammaln(t)-gammaln(y+1)
                      +t*np.log(t)+y*np.log(m)-(t+y)*np.log(t+m))

    if not np.isfinite(th) or th <= 0:
        raise ValueError('MASS NB initial theta is non-finite or nonpositive')
    lm = loglik(th, mu)
    d1 = np.sqrt(2*max(1, len(y)-2))
    lm0, delta = lm+2*d1, 1.
    for alternation in range(25):
        if abs(lm0-lm)/d1+abs(delta) <= 1e-8:
            break
        alternations = alternation + 1
        glm_diag, theta_diag = {}, {}
        beta, new_mu, flag = _glm_nb_log(y, design, th, np.log(mu), diagnostics=glm_diag)
        new_th, warn = _theta_ml(y, mu, diagnostics=theta_diag)
        glm_iterations = max(glm_iterations, glm_diag['iterations'])
        theta_updates = max(theta_updates, theta_diag['updates'])
        glm_limit |= glm_diag['iteration_limit']
        theta_limit |= warn
        limited |= flag or warn
        if not np.isfinite(new_th) or new_th <= 0:
            raise ValueError('MASS NB alternating theta is non-finite or nonpositive')
        delta = th-new_th
        th, mu = new_th, new_mu
        lm0, lm = lm, loglik(th, mu)
    else:
        limited = True
        alternating_limit = True
    if diagnostics is not None:
        diagnostics.update(alternations=alternations, max_irls_iterations=glm_iterations,
                           max_theta_updates=theta_updates, irls_limit=glm_limit,
                           theta_limit=theta_limit, alternating_limit=alternating_limit,
                           iteration_limit=limited)
    return th, beta[0], beta[1], limited


def _fit_library(counts, min_cells, method='nb_offset'):
    n, p = counts.shape
    depth = np.asarray(counts.sum(axis=1)).ravel()
    detected = np.asarray((counts > 0).sum(axis=0)).ravel()
    eligible = detected >= min_cells
    indices = np.flatnonzero(eligible)
    if len(indices) < 5:
        raise ValueError('Too few eligible genes for SCT regularization')
    c = counts[:, indices].astype(float)
    mean = np.asarray(c.mean(axis=0)).ravel()
    var = (np.asarray(c.power(2).sum(axis=0)).ravel()-n*mean**2)/(n-1)
    logs = c.copy().astype(float)
    logs.data = np.log1p(logs.data)
    gmean = np.expm1(np.asarray(logs.mean(axis=0)).ravel())
    x = np.log10(gmean)
    poisson = (var <= mean) | (mean < .001)
    step = np.flatnonzero(var > mean)
    if method not in ('nb_offset', 'nb'):
        raise ValueError('Unsupported SCT method')
    if method == 'nb' and np.ptp(np.log10(depth)) == 0:
        raise ValueError('NB log-depth design is rank-deficient')
    raw = np.full((len(indices), 3 if method == 'nb' else 2), np.nan)
    limited = 0
    # Gene-axis diagnostics are separate from the regularized output parameters.
    gene_diag = None
    if method == 'nb':
        gene_diag = dict(detected_cells=detected.copy(), eligible=eligible.copy(),
                         raw_parameters=np.full((p, 3), np.nan),
                         fit_status=np.full(p, 'ineligible', dtype='<U24'))
        gene_diag['fit_status'][indices] = 'poisson_replacement'
        for key in ('alternations', 'max_irls_iterations', 'max_theta_updates',
                    'irls_limit', 'theta_limit', 'alternating_limit', 'iteration_limit'):
            gene_diag[key] = np.full(p, -1, dtype=np.int64)
    for j in step:
        y = c[:, j].toarray().ravel()
        if method == 'nb':
            fit_diag = {}
            th, intercept, slope, warn = _nb(y, depth, diagnostics=fit_diag)
            if not (np.isfinite([th, intercept, slope]).all() and th > 0):
                raise ValueError('NB raw parameters are invalid')
            gene_diag['raw_parameters'][indices[j]] = (th, intercept, slope)
            gene_diag['fit_status'][indices[j]] = 'iteration_limit' if warn else 'converged'
            for key, value in fit_diag.items():
                gene_diag[key][indices[j]] = int(value)
        else:
            th, intercept, warn = _nb_offset(y, depth)
        limited += int(warn)
        if mean[j]**2/(var[j]-mean[j])/th < .001:
            th = np.inf
        raw[j] = (max(th, 1e-7), intercept, slope) if method == 'nb' else (max(th, 1e-7), intercept)
    if limited:
        warnings.warn(f'MASS-compatible dispersion iteration/fallback flags for {limited} genes', RuntimeWarning)
    if len(step) < 5:
        raise ValueError('Too few overdispersed genes for SJ regularization')
    disp = np.log10(1+gmean[step]/raw[step, 0])
    out = _outliers(disp, x[step]) | _outliers(raw[step, 1], x[step]) | ~np.isfinite(raw[step,0])
    if method == 'nb':
        out |= _outliers(raw[step, 2], x[step])
    fit = step[~out & ~poisson[step]]
    if len(fit) < 5:
        raise ValueError('Too few non-outlier genes for SCT regularization')
    bandwidth = _bw_sj(x[fit])*3
    points = np.clip(x, x[fit].min(), x[fit].max())
    smooth_disp = _smooth(x[fit], np.log10(1+gmean[fit]/raw[fit,0]), points, bandwidth)
    intercept = _smooth(x[fit], raw[fit,1], points, bandwidth)
    slope = np.full(len(indices), np.log(10))
    if method == 'nb':
        slope = _smooth(x[fit], raw[fit,2], points, bandwidth)
        slope[poisson] = np.log(10)
    theta = gmean/np.expm1(smooth_disp*np.log(10))
    theta[poisson] = np.inf
    # reg_model_pars computes the Poisson intercept from filtered umi, while
    # cell_attr/log_umi was computed before filtering in vst.
    filtered_mean_depth = float(np.asarray(c.sum(axis=1)).mean())
    intercept[poisson] = np.log(mean[poisson]/filtered_mean_depth)
    if method == 'nb':
        valid = ((theta > 0) & (np.isfinite(theta) | np.isposinf(theta))
                 & np.isfinite(intercept) & np.isfinite(slope))
        if not valid.all():
            raise ValueError('NB regularized parameters are invalid')
        gene_diag['parameter_valid'] = np.zeros(p, dtype=bool)
        gene_diag['parameter_valid'][indices] = valid
        gene_diag['regularization_support'] = np.zeros(p, dtype=bool)
        gene_diag['regularization_support'][indices[fit]] = True
    # Corrected UMI in vst uses un-clipped, variance-floored Pearson residuals.
    residual = np.zeros((n,p), dtype=float)
    corrected = np.zeros((n,p), dtype=float)
    floor = (np.median(c.data[c.data > 0])/5)**2
    target = np.exp(np.median(np.log(depth)))
    for k, j in enumerate(indices):
        mu = (np.exp(intercept[k]+slope[k]*np.log10(depth)) if method == 'nb'
              else depth*np.exp(intercept[k]))
        variance = mu+mu**2/theta[k]
        r = (c[:,k].toarray().ravel()-mu)/np.sqrt(np.maximum(variance,floor))
        residual[:,j] = r
        mu0 = (np.exp(intercept[k]+slope[k]*np.log10(target)) if method == 'nb'
               else target*np.exp(intercept[k]))
        corrected[:,j] = np.maximum(0,np.rint(mu0+r*np.sqrt(mu0+mu0**2/theta[k])))
        if method == 'nb' and not (np.isfinite(mu).all() and (mu > 0).all()
                                    and np.isfinite(r).all()
                                    and np.isfinite(corrected[:, j]).all()):
            raise ValueError('NB fitted means/residuals/corrected UMI are invalid')
    pars = np.full((p, 5), np.nan)
    pars[indices, :3] = np.column_stack([theta,intercept,slope])
    pars[indices, 3] = poisson
    pars[indices[step], 4] = out
    diagnostics = dict(bandwidth=bandwidth, min_variance=floor, target_depth=target,
                       iteration_flags=limited)
    if method == 'nb':
        diagnostics['gene'] = gene_diag
    return residual, corrected, pars, diagnostics
