"""DESeq2 1.54.0 ``poscounts`` size factors for the native DESeq2 route (private).

Used by :mod:`sctidy._vendor.deseq2` (``estimateSizeFactorsForMatrix``); ``RULE`` is
recorded in the pseudobulk DE result attributes.

R DESeq2 1.54.0 ``estimateSizeFactors(dds, type = "poscounts")``:

    geoMeanNZ <- function(x) if (all(x == 0)) 0 else exp(sum(log(x[x > 0])) / length(x))
    geoMeans  <- apply(counts(dds), 1, geoMeanNZ)
    # estimateSizeFactorsForMatrix(counts, geoMeans = geoMeans):
    loggeomeans <- log(geoMeans)
    sf <- apply(counts, 2, function(cnts)
        exp(median((log(cnts) - loggeomeans)[is.finite(loggeomeans) & cnts > 0])))
    sf <- sf / exp(mean(log(sf)))          # geoMeans were supplied

Every gene that is not all zero is used. PyDESeq2 0.5.4 (scTidy's former
backend) ``fit_size_factors(fit_type='poscounts')`` additionally drops genes
whose log nonzero geometric mean is <= 0 (``filtered_genes = ... & (logmeans >
0)``), which gives different size factors whenever such genes exist.

The arithmetic follows R: ``sum``/``mean`` with R's long-double accumulation
(:mod:`sctidy._r.stats`), ``log``/``exp`` through glibc (Python ``math``, as R),
``median`` as R ``median.default``.
"""
import math

import numpy as np

from sctidy._r.stats import r_mean, r_sum

RULE = 'DESeq2 1.54.0 estimateSizeFactors(type="poscounts")'


def _libm(values, fn):
    """Apply a glibc scalar function (via ``math``) per unique value, as R does."""
    values = np.asarray(values, dtype=float)
    uniq, inverse = np.unique(values, return_inverse=True)
    mapped = np.fromiter((fn(float(v)) for v in uniq), dtype=float, count=len(uniq))
    return mapped[inverse].reshape(values.shape)


def _r_median(values):
    """R ``median.default`` on finite doubles (even n: R ``mean`` of the two middle values)."""
    s = np.sort(np.asarray(values, dtype=float))
    n = s.size
    half = (n + 1) // 2
    if n % 2:
        return float(s[half - 1])
    return r_mean(s[half - 1:half + 1])


def deseq2_poscounts_size_factors(counts):
    """DESeq2 1.54.0 ``poscounts`` size factors of a samples x genes count matrix.

    Returns ``(size_factors, log_geo_means)``: the per-sample size factors
    (geometric mean 1) and the per-gene ``log(geoMeans)`` (``-inf`` for all-zero
    genes; only finite entries are used).
    """
    x = np.asarray(counts, dtype=float)
    if x.ndim != 2 or not x.size:
        raise ValueError('counts must be a nonempty samples x genes matrix')
    if not np.isfinite(x).all() or (x < 0).any():
        raise ValueError('counts must be finite and nonnegative')
    n_samples, n_genes = x.shape
    positive = x > 0
    logs = np.zeros_like(x)
    logs[positive] = _libm(x[positive], math.log)
    # sum(log(x[x > 0])) per gene, accumulated sequentially in sample order.
    sums = np.array([r_sum(logs[positive[:, j], j]) for j in range(n_genes)], dtype=float)
    any_positive = positive.any(axis=0)
    geo = np.zeros(n_genes)
    geo[any_positive] = _libm(sums[any_positive] / n_samples, math.exp)
    log_geo = np.full(n_genes, -np.inf)
    usable = geo > 0
    log_geo[usable] = _libm(geo[usable], math.log)
    finite = np.isfinite(log_geo)
    if not finite.any():
        raise ValueError('every gene contains at least one zero, cannot compute log geometric means')
    sf = np.empty(n_samples)
    for i in range(n_samples):
        keep = finite & positive[i]
        if not keep.any():
            raise ValueError('a sample has no positive count in any usable gene')
        sf[i] = math.exp(_r_median(logs[i, keep] - log_geo[keep]))
    sf = sf / math.exp(r_mean(_libm(sf, math.log)))
    return sf, log_geo
