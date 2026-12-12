"""sctransform 0.4.3 selection rules (unchanged from 0.4.2), with local NumPy PCG64 streams.

R density.default (512 points, Gaussian, bw.nrd, old.coords=False) is
ported for selection probabilities. Random streams are not R-bitwise streams.
"""
import hashlib
import math

import numpy as np
from scipy import sparse


def _budget(value, name):
    if value is not None and (isinstance(value, (bool, np.bool_)) or
            not isinstance(value, (int, np.integer)) or value < 1):
        raise ValueError(f'{name} must be a positive integer or None (all)')
    return value


def _library_rng(seed, label):
    # Stable across library encounter order; pooled and separately fitted libraries
    # intentionally use their explicit label, not Python's randomized hash.
    digest = hashlib.sha256(label.encode('utf-8')).digest()
    words = np.frombuffer(digest, dtype='<u4').tolist()
    return np.random.default_rng(np.random.SeedSequence([int(seed), *words]))


def _density_probabilities(x):
    """Normalized inverse R density/approx weights; equal-abundance fails in R."""
    x = np.asarray(x, dtype=float)
    if len(x) < 2 or not np.isfinite(x).all():
        raise ValueError('gene density requires at least two finite log-gmeans')
    bandwidth = 1.06 * min(np.std(x, ddof=1), np.subtract(*np.percentile(x, [75, 25]))/1.34) * len(x)**(-.2)
    if not bandwidth > 0:
        raise ValueError('gene density bw.nrd is not positive (tied abundances)')
    start, stop = x.min()-3*bandwidth, x.max()+3*bandwidth
    lo, up = start-4*bandwidth, stop+4*bandwidth
    n = 512
    position = (x-lo)/(up-lo)*(n-1)
    left = np.floor(position).astype(int)
    fraction = position-left
    mass = np.zeros(2*n)
    np.add.at(mass, left, (1-fraction)/len(x))
    np.add.at(mass, left+1, fraction/len(x))
    distance = np.arange(2*n)*(up-lo)/(n-1)
    distance[n+1:] = -distance[n-1:0:-1]
    kernel = np.exp(-.5*(distance/bandwidth)**2)/(np.sqrt(2*np.pi)*bandwidth)
    convolution = np.maximum(0, np.fft.ifft(np.fft.fft(mass)*np.conj(np.fft.fft(kernel))).real[:n])
    grid = np.linspace(start, stop, n)
    density = np.interp(grid, np.linspace(lo, up, n), convolution)
    weights = 1/(np.interp(x, grid, density)+np.finfo(float).eps)
    return weights/weights.sum()


def _abundance_options(gmean_eps, use_geometric_mean, use_geometric_mean_offset=False):
    """Validate bounded source options before any scientific fitting."""
    for name, value in [('use_geometric_mean', use_geometric_mean),
                        ('use_geometric_mean_offset', use_geometric_mean_offset)]:
        if not isinstance(value, (bool, np.bool_)):
            raise ValueError(f'{name} must be boolean')
    try:
        valid_eps = (not isinstance(gmean_eps, (bool, np.bool_)) and
                     isinstance(gmean_eps, (int, float, np.integer, np.floating)) and
                     np.isfinite(float(gmean_eps)) and float(gmean_eps) > 0)
    except (OverflowError, ValueError, TypeError):
        valid_eps = False
    if not valid_eps:
        raise ValueError('gmean_eps must be a finite positive real number representable in float64')
    if use_geometric_mean_offset:
        raise ValueError('use_geometric_mean_offset=True requires source fix_intercept/fix_slope controls, not supported by these entries')


def _gene_abundance(counts, gmean_eps=1, use_geometric_mean=True):
    """Full-cell sparse gene abundance, not cell exposure or fitted mean."""
    _abundance_options(gmean_eps, use_geometric_mean)
    gmean_eps = float(gmean_eps)
    if not use_geometric_mean:
        return np.asarray(counts.mean(axis=0)).ravel()
    logs = counts.astype(float, copy=True)
    with np.errstate(over='ignore', invalid='ignore', under='ignore'):
        if gmean_eps == 1:
            # Keep the accepted default arithmetic bit-for-bit unchanged.
            logs.data = np.log1p(logs.data)
            value = np.expm1(np.asarray(logs.mean(axis=0)).ravel())
        else:
            # Preserve tiny ratios at large eps; use log space only on overflow.
            ratio = logs.data/gmean_eps
            transformed = np.log1p(ratio)
            overflow = ~np.isfinite(transformed)
            transformed[overflow] = (np.logaddexp(np.log(logs.data[overflow]),
                                                 np.log(gmean_eps))-np.log(gmean_eps))
            logs.data = transformed
            average = np.asarray(logs.mean(axis=0)).ravel()
            value = gmean_eps*np.expm1(average)
            overflow = ~np.isfinite(value)
            value[overflow] = np.exp(np.log(gmean_eps)+average[overflow])-gmean_eps
    detected = np.asarray((counts > 0).sum(axis=0)).ravel() > 0
    if not np.isfinite(value).all() or np.any(value[detected] <= 0):
        raise ValueError('gmean_eps produces nonfinite or underflowed gene abundance')
    return value


def _select(counts, min_cells, n_cells, n_genes, rng, *,
            do_regularize=True, exclude_poisson=True,
            gmean_eps=1, use_geometric_mean=True):
    """Return local positional IDs in upstream draw order; no matrix duplicates."""
    _budget(n_cells, 'n_cells'); _budget(n_genes, 'n_genes')
    counts = counts.astype(float, copy=True)
    n, p = counts.shape
    cells = (rng.choice(n, size=n_cells, replace=False) if n_cells is not None and n_cells < n
             else np.arange(n))
    detected = np.asarray((counts > 0).sum(axis=0)).ravel()
    eligible = detected >= min_cells
    mean = np.asarray(counts.mean(axis=0)).ravel()
    variance = (np.asarray(counts.power(2).sum(axis=0)).ravel()-n*mean**2)/(n-1)
    sampled_detection = np.asarray((counts[cells] > 0).sum(axis=0)).ravel()
    candidate_mask = eligible & (sampled_detection >= min_cells)
    if do_regularize and exclude_poisson:
        candidate_mask &= variance > mean
    candidates = np.flatnonzero(candidate_mask)
    requested_genes = n_genes
    if not do_regularize:
        n_genes = None
    gmean = _gene_abundance(counts, gmean_eps, use_geometric_mean)
    genes = candidates
    probability = np.empty(0)
    if n_genes is not None and n_genes < len(candidates):
        probability = _density_probabilities(np.log10(gmean[candidates]))
        genes = rng.choice(candidates, size=n_genes, replace=False, p=probability)
    required = 5 if do_regularize else 1
    if len(cells) < 3 or len(genes) < required:
        raise ValueError(f'Too few overdispersed genes or cells / eligible support: sampled SCT needs >=3 cells and >={required} fitting genes; got {len(cells)} cells, {len(genes)} genes; increase explicit budgets or change min_cells')
    return dict(cells=cells, genes=genes, candidates=candidates,
                candidate_probabilities=probability, sampled_detection=sampled_detection,
                gene_abundance=gmean, gmean_eps=float(gmean_eps),
                use_geometric_mean=bool(use_geometric_mean),
                actual_cells=len(cells), actual_genes=len(genes),
                requested_cells='all' if n_cells is None else int(n_cells),
                requested_genes='all' if requested_genes is None else int(requested_genes),
                effective_genes='all' if n_genes is None else int(n_genes),
                do_regularize=bool(do_regularize), exclude_poisson=bool(exclude_poisson),
                cell_strategy='uniform without replacement; draw order',
                gene_strategy='inverse Gaussian density bw.nrd, 512 grid; weighted without replacement; draw order',
                rng='NumPy PCG64; SHA256 UTF-8 library label + seed SeedSequence; not R-bitwise',
                order=('full-source depth; full detection; uniform cells; sampled detection; '
                       + ('full-data variance>mean; ' if do_regularize and exclude_poisson else '')
                       + ('inverse-density genes' if do_regularize else 'all candidates; n_genes forced all')))


# ---------------------------------------------------------------------------
# R-stream selection for the Seurat SCTransform facade (sc_sctransform).
# The helpers below follow R 4.6 / sctransform 0.4.3 arithmetic: seq.int with
# length.out, quantile type 7, var (long double two-pass mean, long double
# accumulation), bw.nrd (powl), BinDist, dnorm, approx. They are verified
# bit-for-bit against R in tests/pp/test_sc_sctransform_r_oracle.py; only the FFT
# (R Singleton fft vs NumPy pocketfft) is not bitwise, so the inverse-density
# weights agree to ~1e-13 relative and gene draws carry a perturbation
# certificate (sctidy._r.random._sample_prob_certified).
# ---------------------------------------------------------------------------
_M_1_SQRT_2PI = 0.398942280401432677939946059934


def _r_seq_length_out(start, stop, n):
    """R ``seq.int(from, to, length.out = n)``: ``from + i*by``, last element exactly ``to``."""
    out = np.empty(n)
    if n > 0:
        out[0] = start
    if n > 1:
        by = (stop-start)/float(n-1)
        out[1:n-1] = start+np.arange(1, n-1, dtype=float)*by
        out[n-1] = stop
    return out


def _r_quantile7(x, probs):
    s = np.sort(np.asarray(x, dtype=float))
    n = len(s)
    out = []
    for p in probs:
        index = 1+max(n-1, 0)*p
        lo, hi = math.floor(index), math.ceil(index)
        q = s[lo-1]
        if index > lo and s[hi-1] != q:
            h = index-lo
            q = (1-h)*q+h*s[hi-1]
        out.append(float(q))
    return out


def _r_var(x):
    """R ``var(x)`` (cov.c: long double two-pass mean and long double accumulation)."""
    ld = np.longdouble
    n = len(x)
    total = ld(0)
    for v in x:
        total += ld(v)
    tmp = total/ld(n)
    if np.isfinite(tmp):
        total = ld(0)
        for v in x:
            total += ld(v)-tmp
        tmp = tmp+total/ld(n)
    mean = float(tmp)
    acc = ld(0)
    for v in x:
        d = float(v)-mean
        acc += ld(d*d)
    return float(acc/ld(n-1))


def _r_bw_nrd(x):
    q = _r_quantile7(x, (.25, .75))
    h = (q[1]-q[0])/1.34
    power = float(np.power(np.longdouble(len(x)), np.longdouble(-0.2)))   # R_pow uses powl on x86-64
    return 1.06*min(math.sqrt(_r_var(x)), h)*power


def _r_bindist(x, weight, lo, up, n):
    y = np.zeros(2*n)
    xdelta = (up-lo)/(n-1)
    for v in x:
        xpos = (v-lo)/xdelta
        ix = math.floor(xpos)
        fx = xpos-ix
        if 0 <= ix <= n-2:
            y[ix] += weight*(1-fx)
            y[ix+1] += weight*fx
        elif ix == -1:
            y[0] += weight*fx
        elif ix == n-1:
            y[ix] += weight*(1-fx)
    return y


def _r_dnorm(x, sigma):
    out = np.empty(len(x))
    cutoff = math.sqrt(-2*math.log(2)*(-1021+1-53))
    for k, v in enumerate(x):
        z = abs(v/sigma)
        if z < 5:
            out[k] = _M_1_SQRT_2PI*math.exp(-0.5*z*z)/sigma
        elif z > cutoff:
            out[k] = 0.
        else:
            x1 = math.ldexp(float(np.rint(math.ldexp(z, 16))), -16)
            x2 = z-x1
            out[k] = _M_1_SQRT_2PI/sigma*(math.exp(-0.5*x1*x1)*math.exp((-0.5*x2-x1)*x2))
    return out


def _r_approx(xp, fp, v):
    """R ``approx(xp, fp, xout = v)$y`` (linear, rule 1) for sorted unique ``xp``."""
    out = np.empty(len(v))
    n = len(xp)
    for k, t in enumerate(v):
        i, j = 0, n-1
        if t < xp[i] or t > xp[j]:
            out[k] = np.nan
            continue
        while i < j-1:
            ij = (i+j)//2
            if t < xp[ij]:
                j = ij
            else:
                i = ij
        if t == xp[j]:
            out[k] = fp[j]
        elif t == xp[i]:
            out[k] = fp[i]
        else:
            out[k] = fp[i]+(fp[j]-fp[i])*((t-xp[i])/(xp[j]-xp[i]))
    return out


def _r_density_weights(x):
    """sctransform ``1/(approx(density(x, bw='nrd'))$y + eps)`` (unnormalised, as R passes them)."""
    x = np.asarray(x, dtype=float)
    nx = len(x)
    if nx < 2 or not np.isfinite(x).all():
        raise ValueError('gene density requires at least two finite log-gmeans')
    bw = _r_bw_nrd(x)
    if not (np.isfinite(bw) and bw > 0):
        raise ValueError("gene density bw.nrd is not positive (R stops: 'bw' is not positive)")
    n = 512
    start, stop = float(x.min())-3*bw, float(x.max())+3*bw
    lo, up = start-4*bw, stop+4*bw
    y = _r_bindist(x, 1/nx, lo, up, n)
    kords = _r_seq_length_out(0., (2*n-1)/(n-1)*(up-lo), 2*n)
    kords[n+1:] = -kords[n-1:0:-1]
    kernel = _r_dnorm(kords, bw)
    # R: Re(fft(fft(y) * Conj(fft(k)), inverse = TRUE)) / length(y); numpy ifft already divides.
    convolution = np.maximum(0, np.fft.ifft(np.fft.fft(y)*np.conj(np.fft.fft(kernel))).real[:n])
    grid = _r_seq_length_out(start, stop, n)
    density = _r_approx(_r_seq_length_out(lo, up, n), convolution, grid)
    return 1/(_r_approx(grid, density, x)+np.finfo(float).eps), dict(bw=float(bw), grid=grid, density=density)


def _r_unique_map(values, fn):
    """Apply a libm scalar function through Python's math module (glibc, as R) per unique value."""
    uniq, inverse = np.unique(values, return_inverse=True)
    mapped = np.fromiter((fn(float(v)) for v in uniq), dtype=float, count=len(uniq))
    return mapped[inverse].reshape(np.shape(values))


def _r_row_stats(counts, eps=1.0):
    """sctransform row_gmean / row_var / rowMeans for a cells x genes CSR (R genes x cells dgCMatrix).

    Per-gene sums run sequentially in cell (storage) order as in the C++ loops.
    Returns (gmean, amean, variance, detected) for every column.
    """
    c = sparse.csr_matrix(counts, dtype=float)
    c.sum_duplicates()
    n, p = c.shape
    genes = c.indices
    logs = _r_unique_map(c.data+eps, math.log)
    total = np.zeros(p)
    np.add.at(total, genes, logs)
    zeros = n-np.bincount(genes, minlength=p)
    log_eps = math.log(eps)
    gmean = _r_unique_map((total+log_eps*zeros)/n, math.exp)-eps
    sums = np.zeros(p)
    np.add.at(sums, genes, c.data)
    amean = sums/n
    sq = np.zeros(p)
    dev = c.data-amean[genes]
    # C++ pow(d, 2): the oracle build (unoptimised) calls glibc pow, which can differ
    # from d*d by one ulp; reproduce it through math.pow (glibc).
    square = lambda v: math.pow(v, 2.0)
    np.add.at(sq, genes, _r_unique_map(dev, square))
    variance = (sq+_r_unique_map(amean, square)*zeros)/(n-1)
    detected = np.bincount(genes[c.data > 0], minlength=p)
    return gmean, amean, variance, detected


def _select_r(counts, min_cells, n_cells, n_genes, seed, *, tau=1e-10):
    """sctransform 0.4.3 v2 step-1 cell/gene selection on R's ``set.seed(seed)`` stream.

    ``counts`` is cells x genes. ``n_cells``/``n_genes`` are the effective vst
    arguments (Seurat passes ``n_cells = min(ncells, ncol)``; v2 ``n_genes`` 2000).
    Returns the dict consumed by ``_fit_library`` (positions in draw order) plus
    R-stream diagnostics and the gene-draw certificate.
    """
    from sctidy._r.random import _RUnif, _sample_int, _sample_prob_certified
    _budget(n_cells, 'n_cells'); _budget(n_genes, 'n_genes')
    c = sparse.csr_matrix(counts, dtype=float)
    c.sum_duplicates()
    c.eliminate_zeros()
    n, p = c.shape
    unif = _RUnif(seed)
    sampled_cells = n_cells is not None and n_cells < n
    cells = _sample_int(unif, n, int(n_cells)) if sampled_cells else np.arange(n)
    gmean, amean, variance, detected = _r_row_stats(c)
    eligible = detected >= min_cells
    sampled_detection = np.asarray((c[cells] > 0).sum(axis=0)).ravel()
    step1 = eligible & (sampled_detection >= min_cells)
    overdispersion = variance-amean
    ambiguous = int(np.sum(step1 & (np.abs(overdispersion) <= 1e-9*np.maximum(amean, 1.))))
    candidates = np.flatnonzero(step1 & (overdispersion > 0))
    # R filters genes to detected >= min_cells before log10(row_gmean); others stay -Inf here.
    log_gmean = np.full(p, -np.inf)
    log_gmean[eligible] = _r_unique_map(gmean[eligible], math.log10)
    weights = np.empty(0)
    certificate = dict(certified=True, tau=float(tau), delta=0., min_margin=float('inf'),
                       near_tie_draws=0, draws=0, candidates=int(len(candidates)))
    genes = candidates
    gene_sampling = n_genes is not None and n_genes < len(candidates)
    if gene_sampling:
        weights, _ = _r_density_weights(log_gmean[candidates])
        drawn, certificate = _sample_prob_certified(unif, weights, int(n_genes), tau)
        genes = candidates[drawn]
    # Diagnostic only: row_var and rowMeans are R-bitwise (tested), so the Poisson
    # exclusion sign matches R even for genes with variance ~= mean.
    certificate['overdispersion_ambiguous'] = ambiguous
    if len(cells) < 3 or len(genes) < 5:
        raise ValueError(f'Too few overdispersed genes or cells: SCT v2 needs >=3 cells and >=5 fitting genes; got {len(cells)} cells, {len(genes)} genes')
    return dict(cells=np.asarray(cells, dtype=np.int64), genes=np.asarray(genes, dtype=np.int64),
                candidates=candidates, candidate_weights=weights, sampled_detection=sampled_detection,
                cell_sampling=bool(sampled_cells), gene_sampling=bool(gene_sampling),
                gene_mean=gmean, arithmetic_mean=amean, variance=variance, detected=detected,
                eligible=eligible, certificate=certificate,
                rng='R set.seed(seed) Mersenne-Twister / Inversion / Rejection; sample() order')
