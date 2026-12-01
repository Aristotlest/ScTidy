"""TEST-ONLY fixed-Mu numerical contract, not shipped or used by SCT.

Source: glmGamPoi 1.18.0 src/overdispersion.cpp:11-17,70-196 (LGPL>=3).
The exact release archive and hashes are retained in the SCT 1b task directory.
This focused transcription retains the upstream 0.99 correction, LU pivot
floor (scalar here), score ridge and small-alpha approximations. It is not an
optimizer, mean fitter, shrinker, public method, or SCTransform v2 estimator.
"""
import math

import numpy as np
from scipy.special import digamma, gammaln


def _fixed_mu_objective_score(y, mu, alpha):
    """Return compiled-style objective and log(alpha) score in one dict.

    X is exactly a column of ones; mu=exp(beta+offset) is fixed by the caller,
    not refitted as alpha varies. Var(Y)=mu+alpha*mu**2. Upstream C++ calls
    alpha `theta`; SCT/MASS size theta=1/alpha only for finite positive alpha.
    Objective omits sum(y*log(mu)-log(y!)), NOT merely log(y!). The score uses
    a 1e-6 ridge absent from the objective: it is intentionally not its exact
    derivative. No mathematical Poisson limit is substituted for the compiled
    objective at alpha=0, which is undefined by cancellation (inf-inf).

    Reject alpha<=0, infinity, NaN and unrepresentable reciprocals. Zero means
    (including all zero) are permitted: scalar information is floored at 1e-50
    for the objective; score information is ridged. Zero/constant counts do
    not trigger a fitting/Poisson shortcut. Inputs are never modified.
    """
    y = np.asarray(y, dtype=float)
    mu = np.asarray(mu, dtype=float)
    if (y.ndim != 1 or not y.size or mu.shape != y.shape
            or not np.isfinite(y).all() or not np.isfinite(mu).all()
            or np.any(y < 0) or np.any(y != np.floor(y)) or np.any(mu < 0)):
        raise ValueError('Require matched nonempty count and nonnegative fixed-Mu vectors')
    if np.ndim(alpha) != 0 or isinstance(alpha, (bool, np.bool_)):
        raise ValueError('alpha must be a finite positive scalar')
    alpha = float(alpha)
    if not math.isfinite(alpha) or alpha <= 0:
        raise ValueError('alpha must be finite and positive; compiled boundary undefined')
    # R's wrapper takes log(alpha); preserve its exp(log(alpha)) round trip,
    # including which side of the strict size>1e5 approximation branch is used.
    alpha = math.exp(math.log(alpha))
    size = 1 / alpha
    if not math.isfinite(size) or size == 0:
        raise ValueError('reciprocal alpha is not representable')
    with np.errstate(divide='ignore'):
        weights = 1 / (1 / mu + alpha)
    information = float(np.sum(weights))
    cr = -.495 * math.log(max(information, 1e-50))
    # Retain the compiled evaluation order and its near-Poisson cancellation.
    gamma = float(np.sum(gammaln(y + size))) - len(y) * float(gammaln(size))
    part = sum((-v - size) * math.log(m + size) for v, m in zip(y, mu))
    part -= len(y) * size * math.log(alpha)
    objective = gamma + part + cr

    correction = float(np.sum((y - 1) * y)) / (2 * size) if size > 1e5 else 0.
    ceiling = float(np.sum(y)) - correction
    if float(np.max(y)) * 1e6 < size:
        psi = ceiling
    else:
        psi = (float(np.sum(digamma(y + size))) - len(y) * float(digamma(size))) * size
        psi = min(psi, ceiling)
    likelihood_score = 0.
    for v, m in zip(y, mu):
        t = m * alpha
        if t < 1e-10:
            increment = t*t * (1/(1+t) - .5)
        elif t < 1e-4:
            inv = 1/(1+t)
            suggestion = math.log(1+t) - m/(m+size)
            increment = max(min(suggestion, t*t*inv), t*t*(inv-.5))
        else:
            increment = math.log(1+t) - m/(m+size)
        likelihood_score += increment + v/(m+size)
    score = likelihood_score * size - psi
    score += .495 * float(np.sum(weights*weights)) / (information + 1e-6) * alpha
    if not math.isfinite(objective) or not math.isfinite(score):
        raise FloatingPointError('compiled-style evaluation is nonfinite')
    return dict(objective=objective, score_log_alpha=score)
