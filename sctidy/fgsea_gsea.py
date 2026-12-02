"""fgsea-compatible preranked GSEA (fgseaMultilevel) and clusterProfiler ``GSEA`` output.

``fgsea_multilevel`` ports ``fgsea::fgseaMultilevel`` (fgsea 1.40): the R-level
flow (``preparePathwaysAndStats``/``prepareStats``, which scales the gene weights
to integers summing to about 2^30, ``calcGseaStat``, ``fgseaSimpleImpl`` with
1000 simple permutations, error-based routing to the adaptive multilevel
splitting, BH adjustment) and the C++ kernels in ``_fgsea_core``. R's random
stream after ``set.seed(random_seed)`` drives ``sample.int``; the C++ parts use
``boost::mt19937`` seeded from it, so results equal R's for the same seed.

``run_fgsea_gsea`` ports ``clusterProfiler::GSEA`` (clusterProfiler 4.22), whose
engine is ``enrichit::gsea_gson`` (enrichit 0.2.7, method "multilevel"): the
enrichit multilevel kernel (``_fgsea_core.enrichit_gsea_multilevel_cpp``,
``std::mt19937`` with libstdc++ distributions), ``p.adjust``, ``qvalue::qvalue``
(``sctidy._qvalue``), NA handling, cutoffs, ordering and leading-edge strings.
It does not share random streams with ``fgsea_multilevel``.

The GSEApy-based ``preranked_gsea.run_preranked_gsea`` is a different
permutation method and is left unchanged.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
import math
import numbers
import warnings

import numpy as np
import pandas as pd
from scipy.special import betaincinv, polygamma

from sctidy import _fgsea_core as _core
from sctidy._r_stats import P_ADJUST_METHODS, p_adjust, r_sum
from sctidy._qvalue import calculate_qvalue
from sctidy.sc_cell_cycle import _RRandom
from sctidy._threads import SKIP_PACKAGE_FRAMES, single_threaded

__all__ = ['fgsea_multilevel', 'run_fgsea_gsea']

_FGSEA_COLUMNS = ['pathway', 'p_value', 'fdr', 'log2err', 'ES', 'NES', 'size', 'leadingEdge']
# Public boundary: fgsea / clusterProfiler structural and effect columns -> ScTidy snake_case
# names. The port keeps vendor names internally; R oracle tests map back before comparing.
# fgsea leadingEdge is a gene list; clusterProfiler leading_edge is the 'tags=..%' text.
FGSEA_PUBLIC_COLUMNS = {'pathway': 'term_id', 'ES': 'es', 'NES': 'nes', 'size': 'gene_set_size',
                        'leadingEdge': 'leading_edge_genes'}
GSEA_PUBLIC_COLUMNS = {'ID': 'term_id', 'Description': 'term_description', 'setSize': 'gene_set_size',
                       'enrichmentScore': 'enrichment_score', 'NES': 'nes'}
_SCORE_TYPES = {'std': 0, 'pos': 1, 'neg': 2}
_ADJUST = P_ADJUST_METHODS


# ------------------------------------------------------------------ R arithmetic
def _r_pow(x, y):
    """R ``x ^ y`` for doubles (C pow; y == 2 -> x * x; x == 1 or y == 0 -> 1)."""
    if y == 2.0:
        return x * x
    if x == 1.0 or y == 0.0:
        return 1.0
    return math.pow(x, y)


def _r_powv(values, y):
    return np.array([_r_pow(float(v), y) for v in values], dtype=np.float64)


def _ld_cumsum(values):
    """R ``cumsum`` (long-double accumulator, stored as double)."""
    return np.cumsum(np.asarray(values, dtype=np.longdouble)).astype(np.float64)


def _trigamma(x):
    return float(polygamma(1, float(x)))


def _qbeta(p, a, b):
    if a == 0:
        return 0.0
    if b == 0:
        return 1.0
    return float(betaincinv(float(a), float(b), float(p)))


def _prepare_stats(sorted_values, gsea_param):
    """fgsea 1.40 ``prepareStats`` scaling of decreasingly sorted stats (float64 integers)."""
    ranked = _r_powv(np.abs(sorted_values), gsea_param)
    total = r_sum(ranked)                           # R sum(): long-double accumulator
    scale = 2.0 ** 30 / total if total != 0 else math.inf
    if scale >= 1:
        scale = math.floor(scale) if math.isfinite(scale) else scale
    with np.errstate(invalid='ignore'):
        ranked = np.rint(ranked * scale)            # R round(): IEEE ties-to-even
    if not np.isfinite(ranked).all():
        raise ValueError('abs(stats) ** gsea_param sums to zero; fgsea 1.40 cannot scale '
                         'these stats to integer weights')
    return ranked


def _multilevel_error(pval, sample_size):
    return math.sqrt(math.floor(-math.log2(pval) + 1)
                     * (_trigamma((sample_size + 1) // 2) - _trigamma(sample_size + 1))) / math.log(2)


def _r_unif_index(rng, n):
    return rng._unif_index(n)


class _RLecuyer(_RRandom):
    """R ``L'Ecuyer-CMRG`` stream after ``set.seed(seed)`` (RNG.c RNG_Init / unif_rand)."""

    _M1, _M2 = 4294967087, 4294944443

    def __init__(self, seed):                    # pylint: disable=super-init-not-called
        s = int(seed) & 0xFFFFFFFF
        for _ in range(50):
            s = (69069 * s + 1) & 0xFFFFFFFF
        state = []
        for _ in range(6):
            s = (69069 * s + 1) & 0xFFFFFFFF
            while s >= self._M2:
                s = (69069 * s + 1) & 0xFFFFFFFF
            state.append(s)
        self._s = state

    @staticmethod
    def _cmod(p, m):                             # C99 truncating division remainder fix-up
        k = -((-p) // m) if p < 0 else p // m
        p -= k * m
        return p + m if p < 0 else p

    def unif_rand(self):
        s, m1, m2 = self._s, self._M1, self._M2
        p1 = self._cmod(1403580 * s[1] - 810728 * s[0], m1)
        s[0], s[1], s[2] = s[1], s[2], p1
        p2 = self._cmod(527612 * s[5] - 1370589 * s[3], m2)
        s[3], s[4], s[5] = s[4], s[5], p2
        value = ((p1 - p2) if p1 > p2 else (p1 - p2 + m1)) * 2.328306549295727688e-10
        if value <= 0.0:
            return 0.5 * 2.328306437080797e-10
        if 1.0 - value <= 0.0:
            return 1.0 - 0.5 * 2.328306437080797e-10
        return value


def _r_sample_int(rng, n, k):
    """R ``sample.int(n, k)`` (1-based), including the hash branch for n > 1e7."""
    if n > 1e7 and k <= n / 2:
        seen, out = set(), []
        while len(out) < k:
            v = _r_unif_index(rng, n) + 1
            if v not in seen:
                seen.add(v)
                out.append(v)
        return np.asarray(out, dtype=np.int64)
    return np.asarray(rng.sample_int(n, k), dtype=np.int64) + 1


# ------------------------------------------------------------------ validation
def _int(value, name, low=1):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Integral) or value < low:
        raise ValueError(f'{name} must be an integer >= {low}')
    return int(value)


def _real(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real) \
            or not math.isfinite(value):
        raise ValueError(f'{name} must be a finite real number')
    return float(value)


def _stats(stats, name='stats'):
    if not isinstance(stats, pd.Series):
        raise TypeError(f'{name} must be a pandas Series indexed by gene ID')
    ids = list(stats.index)
    if any(not isinstance(g, str) for g in ids):
        raise TypeError(f'{name} index must contain strings')
    if any(g == '' for g in ids):
        raise ValueError(f'Empty strings are not allowed in {name} names')
    if len(set(ids)) != len(ids):
        raise ValueError(f'Duplicate values in {name} names not allowed')
    for value in stats.to_numpy():
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
            raise TypeError(f'{name} values must be real numbers')
    values = stats.to_numpy(dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError('Not all stats values are finite numbers')
    if len(values) < 2:
        raise ValueError(f'{name} must contain at least two genes')
    return np.asarray(ids, dtype=object), values


def _gene_sets(gene_sets):
    if not isinstance(gene_sets, Mapping) or not gene_sets:
        raise TypeError('gene_sets must be a nonempty mapping of term -> gene IDs')
    out = {}
    for term, genes in gene_sets.items():
        if not isinstance(term, str) or not term:
            raise ValueError('gene set names must be nonempty strings')
        if isinstance(genes, (str, bytes)) or not isinstance(genes, Iterable):
            raise TypeError(f'gene set {term!r} must be an iterable of gene IDs')
        members = []
        for gene in genes:
            if gene is None or (isinstance(gene, float) and math.isnan(gene)):
                continue           # na.omit / NA rows dropped by clusterProfiler
            if not isinstance(gene, str):
                raise TypeError(f'gene set {term!r} contains a non-string gene ID')
            members.append(gene)
        out[term] = members
    return out


# ------------------------------------------------------------------ fgsea R level
def _calc_gsea_stat(stats, selected, score_type, leading_edge=False):
    """fgsea ``calcGseaStat`` (R code; gseaParam = 1 on already transformed stats)."""
    s = np.sort(np.asarray(selected, dtype=np.int64))
    m = s.size
    n = stats.size
    r_adj = stats[s - 1]
    nr = r_sum(r_adj)
    seq = np.arange(1, m + 1)
    if nr == 0:
        cum = seq / m
    else:
        cum = _ld_cumsum(r_adj) / nr
    tops = cum - (s - seq) / (n - m)
    bottoms = tops - 1 / m if nr == 0 else tops - r_adj / nr
    max_p = float(np.max(tops))
    min_p = float(np.min(bottoms))
    if score_type == 'std':
        stat = 0.0 if max_p == -min_p else (max_p if max_p > -min_p else min_p)
    elif score_type == 'pos':
        stat = max_p
    else:
        stat = min_p
    if not leading_edge:
        return stat
    if score_type == 'pos' or (score_type == 'std' and max_p > -min_p):
        le = s[:int(np.argmax(tops)) + 1]
    elif score_type == 'neg' or (score_type == 'std' and max_p < -min_p):
        le = s[int(np.argmin(bottoms)):][::-1]
    else:
        le = s[:0]
    return stat, le


def _simple_counts_r(stats, scores, k, n_perm, seed, score_type):
    """fgseaSimpleImpl branch for a single pathway: R sample.int + calcGseaStat.

    It runs inside ``bplapply(SerialParam())``, whose worker RNG is L'Ecuyer-CMRG;
    the caller's Mersenne-Twister stream is restored afterwards (BiocParallel 1.40).
    """
    rng = _RLecuyer(seed)
    n = stats.size
    le_es = ge_es = le_zero = ge_zero = 0.0
    le_sum = ge_sum = 0.0
    score = scores[0]
    for _ in range(n_perm):
        sel = _r_sample_int(rng, n, k)
        v = _calc_gsea_stat(stats, sel, score_type)
        le_es += v <= score
        ge_es += v >= score
        le_zero += v <= 0
        ge_zero += v >= 0
        le_sum += min(v, 0.0)
        ge_sum += max(v, 0.0)
    return np.array([[le_es], [ge_es], [le_zero], [ge_zero], [le_sum], [ge_sum]])


@single_threaded
def fgsea_multilevel(stats, gene_sets, *, sample_size=101, min_gene_set_size=1, max_gene_set_size=None,
                     eps=1e-50, score_type='std', gsea_param=1.0, n_perm_simple=1000,
                     random_seed=1):
    """``fgsea::fgseaMultilevel`` (fgsea 1.40) after ``set.seed(random_seed)``.

    Parameters
    ----------
    stats : pandas.Series
        Gene-level statistics indexed by unique gene IDs (any order; sorted
        decreasingly with stable ties as R ``sort``).
    gene_sets : mapping of str -> iterable of str
        Pathways; IDs absent from ``stats`` are ignored, duplicates collapsed.
    sample_size, min_gene_set_size, max_gene_set_size, eps, score_type, gsea_param, n_perm_simple
        fgsea ``sampleSize`` (101), ``minSize`` (1), ``maxSize``
        (``len(stats) - 1``), ``eps`` (1e-50; 0 = exact small p-values),
        ``scoreType``, ``gseaParam`` (1), ``nPermSimple`` (1000).
    random_seed : int
        R ``set.seed`` value preceding the call.

    Returns
    -------
    pandas.DataFrame with fgsea columns term_id (fgsea pathway), p_value (fgsea pval), fdr (fgsea
    padj, BH), log2err, es (ES), nes (NES), gene_set_size (size), leading_edge_genes (fgsea leadingEdge; list
    of gene IDs), ordered by pathway name.

    Raises
    ------
    ValueError
        If ``abs(stats) ** gsea_param`` sums to zero (fgsea 1.40 cannot scale
        such stats and stops with an error).

    Examples
    --------
    >>> from sctidy.fgsea_gsea import fgsea_multilevel
    >>> fgsea_res = fgsea_multilevel(ranks, gene_sets, min_gene_set_size=15, max_gene_set_size=500)
    """
    ids, values = _stats(stats)
    sets = _gene_sets(gene_sets)
    if score_type not in _SCORE_TYPES:
        raise ValueError("score_type must be 'std', 'pos' or 'neg'")
    sample_size = _int(sample_size, 'sample_size')
    min_gene_set_size = _int(min_gene_set_size, 'min_gene_set_size', 0)
    max_gene_set_size = len(values) - 1 if max_gene_set_size is None else _int(max_gene_set_size, 'max_gene_set_size', 0)
    eps = _real(eps, 'eps')
    gsea_param = _real(gsea_param, 'gsea_param')
    n_perm_simple = _int(n_perm_simple, 'n_perm_simple')
    if isinstance(random_seed, (bool, np.bool_)) or not isinstance(random_seed, numbers.Integral):
        raise ValueError('random_seed must be an integer (R set.seed)')

    # preparePathwaysAndStats
    nonzero = values[values != 0]
    ties = nonzero.size - np.unique(nonzero).size
    if ties:
        warnings.warn(f'There are ties in the preranked stats ({round(ties * 100 / values.size, 2)}% '
                      'of the list). The order of those tied genes will be arbitrary, which may '
                      'produce unexpected results.', UserWarning, skip_file_prefixes=SKIP_PACKAGE_FRAMES)
    if (values > 0).all() and score_type == 'std':
        warnings.warn('All values in the stats vector are greater than zero and scoreType is '
                      '"std", maybe you should switch to scoreType = "pos".', UserWarning,
                      skip_file_prefixes=SKIP_PACKAGE_FRAMES)
    order = np.argsort(-values, kind='stable')
    genes = ids[order]
    ranked = _prepare_stats(values[order], gsea_param)
    ranked_int = ranked.astype(np.int64)            # INTSXP handed to fgseaMultilevelCpp
    position = {g: i + 1 for i, g in enumerate(genes)}
    lo, hi = max(min_gene_set_size, 1), min(max_gene_set_size, genes.size - 1)
    names, filtered = [], []
    for term, members in sets.items():
        idx = list(dict.fromkeys(position[g] for g in members if g in position))
        if lo <= len(idx) <= hi:
            names.append(term)
            filtered.append(np.asarray(idx, dtype=np.int64))
    m = len(filtered)
    if m == 0:
        return pd.DataFrame({c: pd.Series(dtype=float) for c in _FGSEA_COLUMNS}) \
            .astype({'pathway': object, 'size': np.int64, 'leadingEdge': object}) \
            .rename(columns=FGSEA_PUBLIC_COLUMNS)
    if sample_size < 3:
        warnings.warn('sampleSize is too small, so sampleSize = 3 is set.', UserWarning,
                      skip_file_prefixes=SKIP_PACKAGE_FRAMES)
        sample_size = 3
    eps = max(0.0, min(1.0, eps))
    if sample_size % 2 == 0:
        sample_size += 1
    sizes = np.array([f.size for f in filtered], dtype=np.int64)

    es, edges = [], []
    for f in filtered:
        stat, le = _calc_gsea_stat(ranked, f, score_type, leading_edge=True)
        es.append(stat)
        edges.append([str(g) for g in genes[le - 1]])
    es = np.asarray(es, dtype=np.float64)

    rng = _RRandom(int(random_seed))
    seeds = _r_unif_index(rng, 10 ** 9) + 1
    st = _SCORE_TYPES[score_type]
    if m == 1:
        counts = _simple_counts_r(ranked, es, int(sizes.max()), n_perm_simple, seeds,
                                       score_type)
    else:
        counts = _core.gsea_stat_cumulative_batch(ranked, es, sizes, n_perm_simple, seeds, st)
    le_es, ge_es, le_zero, ge_zero, le_sum, ge_sum = counts
    with np.errstate(divide='ignore', invalid='ignore'):
        le_mean = le_sum / le_zero
        ge_mean = ge_sum / ge_zero
    nes = np.full(m, np.nan)
    if score_type == 'std':
        sel = ((es > 0) & (ge_mean != 0) & ~np.isnan(ge_mean)) | \
              ((es <= 0) & (le_mean != 0) & ~np.isnan(le_mean))
        nes[sel] = es[sel] / np.where(es[sel] > 0, ge_mean[sel], np.abs(le_mean[sel]))
    elif score_type == 'pos':
        sel = (es >= 0) & (ge_mean != 0) & ~np.isnan(ge_mean)
        nes[sel] = es[sel] / ge_mean[sel]
    else:
        sel = (es <= 0) & (le_mean != 0) & ~np.isnan(le_mean)
        nes[sel] = es[sel] / np.abs(le_mean[sel])
    pval = np.full(m, np.nan)
    ok = ~np.isnan(nes)
    pval[ok] = np.minimum((1 + le_es[ok]) / (1 + le_zero[ok]), (1 + ge_es[ok]) / (1 + ge_zero[ok]))
    padj = p_adjust(pval, 'BH')
    if score_type == 'std':
        n_more = np.where(es > 0, ge_es, le_es)
        mode = np.where(es >= 0, ge_zero, le_zero)
    elif score_type == 'pos':
        n_more, mode = ge_es, ge_zero
    else:
        n_more, mode = le_es, le_zero
    low_mode = mode < 10
    pval[low_mode] = np.nan
    padj[low_mode] = np.nan
    nes[low_mode] = np.nan
    if low_mode.any():
        warnings.warn(f'There were {int(low_mode.sum())} pathways for which P-values were not '
                      'calculated properly due to unbalanced (positive and negative) gene-level '
                      'statistic values. For such pathways p_value, fdr, nes, log2err are set to NA. '
                      f'You can try to increase the value of the argument nPermSimple (for example '
                      f'set it nPermSimple = {n_perm_simple * 10})', UserWarning, skip_file_prefixes=SKIP_PACKAGE_FRAMES)
    log2err = np.full(m, np.nan)
    simple = ~np.isnan(pval)
    simple_err = np.full(m, np.nan)
    mult_err = np.full(m, np.nan)
    for i in np.flatnonzero(simple):
        nme = n_more[i]
        left = _qbeta(0.025, nme, n_perm_simple - nme + 1)
        right = _qbeta(1 - 0.025, nme + 1, n_perm_simple - nme)
        with np.errstate(divide='ignore'):
            left = np.log2(left)
            right = np.log2(right)
        crude = math.log2((nme + 1) / (n_perm_simple + 1))
        simple_err[i] = 0.5 * max(crude - left, right - crude)
        mult_err[i] = _multilevel_error((nme + 1) / (n_perm_simple + 1), sample_size)

    def simple_log2err(i):
        return 1 / math.log(2) * math.sqrt(_trigamma(n_more[i] + 1) - _trigamma(n_perm_simple + 1))

    to_multi = simple & (mult_err < simple_err)
    if not to_multi.any():
        for i in np.flatnonzero(simple):
            log2err[i] = simple_log2err(i)
    else:
        for i in np.flatnonzero(simple & ~to_multi):
            log2err[i] = simple_log2err(i)
        denom = (mode + 1) / (n_perm_simple + 1)
        groups = list(dict.fromkeys(int(sizes[i]) for i in np.flatnonzero(to_multi)))
        rng.sample_int(len(groups), len(groups))         # sample(1:length(list))
        seed = _r_unif_index(rng, 10 ** 9) + 1
        sign = score_type in ('pos', 'neg')
        not_half = False
        for size in groups:
            rows = np.flatnonzero(to_multi & (sizes == size))
            # The C++ log2err is returned but ignored by the R wrapper, as here.
            cpp_p, half, _ = _core.fgsea_multilevel_cpp(es[rows], ranked_int, size, sample_size,
                                                        seed, eps * float(np.min(denom[rows])), sign)
            for r, p_value, flag in zip(rows, cpp_p, half):
                pval[r] = min(1.0, p_value / denom[r])
                log2err[r] = _multilevel_error(pval[r], sample_size) if flag else np.nan
                not_half |= not flag
        if not_half:
            warnings.warn('For some of the pathways the P-values were likely overestimated. '
                          'For such pathways log2err is set to NA.', UserWarning, skip_file_prefixes=SKIP_PACKAGE_FRAMES)
        below = pval < eps
        pval[below] = eps
        log2err[below] = np.nan
        padj = p_adjust(pval, 'BH')
        if ((pval == eps) & np.isnan(log2err)).any():
            warnings.warn(f'For some pathways, in reality P-values are less than {eps:g}. You can '
                          'set the `eps` argument to zero for better estimation.', UserWarning,
                          skip_file_prefixes=SKIP_PACKAGE_FRAMES)
    padj[np.isnan(pval)] = np.nan
    frame = pd.DataFrame({'pathway': names, 'p_value': pval, 'fdr': padj, 'log2err': log2err,
                          'ES': es, 'NES': nes, 'size': sizes, 'leadingEdge': edges})
    order = sorted(range(m), key=lambda i: names[i])
    frame = frame.iloc[order].reset_index(drop=True)
    frame.attrs['sctidy'] = dict(method='fgseaMultilevel', fgsea_version='1.40',
                                 random_seed=int(random_seed), eps=eps, sample_size=sample_size,
                                 n_perm_simple=n_perm_simple, score_type=score_type,
                                 gsea_param=gsea_param)
    return frame.rename(columns=FGSEA_PUBLIC_COLUMNS)


# ------------------------------------------------------------------ DOSE layer
# ------------------------------------------------- clusterProfiler 4.22 GSEA (enrichit)
_GSEA_COLUMNS = ['ID', 'Description', 'setSize', 'enrichmentScore', 'NES', 'p_value', 'adjusted_p_value',
                 'q_value', 'rank', 'leading_edge', 'core_enrichment', 'log2err']
_EMPTY_EDGE = (0, 'tags=0%, list=0%, signal=0%', '')


def _r_all_equal_one(x):
    """``isTRUE(all.equal(x, 1.0))`` for a double (relative tolerance 1.5e-8)."""
    diff = abs(x - 1.0)
    scale = abs(x)
    return (diff / scale if scale > 1.5e-8 else diff) < 1.5e-8


def _enrichit_leading_edge(genes, values, members, exponent, score_type):
    """enrichit 0.2.7 ``gsea_leading_edge_details`` -> (rank, leading_edge, core_enrichment)."""
    n = values.size
    in_set = np.isin(genes, np.asarray(list(members), dtype=object))
    n_hit = int(in_set.sum())
    if n_hit == 0 or n == 0:
        return _EMPTY_EDGE
    weights = np.abs(values)
    if not _r_all_equal_one(exponent):
        weights = _r_powv(weights, exponent)
    n_r = r_sum(weights[in_set])
    n_miss = n - n_hit
    if n_r == 0:
        return _EMPTY_EDGE
    hit_inc = weights * in_set / n_r
    miss_inc = np.zeros(n) if n_miss == 0 else (~in_set) / n_miss
    running = _ld_cumsum(hit_inc) - _ld_cumsum(miss_inc)
    if not np.isfinite(running).all():
        return _EMPTY_EDGE
    if score_type == 'pos':
        peak = int(np.argmax(running))
    elif score_type == 'neg':
        peak = int(np.argmin(running))
    else:
        mx, mn = float(running.max()), float(running.min())
        peak = int(np.argmax(running)) if abs(mx) >= abs(mn) else int(np.argmin(running))
    es = float(running[peak])
    peak += 1
    if es >= 0:
        rank, ledge, list_frac = peak, slice(0, peak), peak / n
    else:
        rank, ledge, list_frac = n - peak + 1, slice(peak - 1, n), (n - peak + 1) / n
    core = genes[ledge][in_set[ledge]]
    tags = core.size / n_hit
    signal = tags * (1 - list_frac) * (n / max(n_miss, 1))
    text = (f'tags={round(tags * 100)}%, list={round(list_frac * 100)}%, '
            f'signal={round(signal * 100)}%')
    return rank, text, '/'.join(str(g) for g in core)


def _r_round2_text(x):
    """``as.character(round(x, 2))`` for the ties warning."""
    return f'{round(x, 2):.15g}'


def _empty_gsea_table(attrs):
    frame = pd.DataFrame({c: pd.Series(dtype=object if c in ('ID', 'Description', 'leading_edge',
                                                              'core_enrichment') else
                                       ('int64' if c in ('setSize', 'rank') else 'float64'))
                          for c in _GSEA_COLUMNS})
    frame = frame.rename(columns=GSEA_PUBLIC_COLUMNS)
    frame.attrs['sctidy'] = attrs
    return frame


@single_threaded
def run_fgsea_gsea(ranking, *, gene_sets, term_names=None, exponent=1.0, min_gene_set_size=10,
                   max_gene_set_size=500, eps=1e-10, p_value_cutoff=0.05, p_adjust_method='BH',
                   random_seed=1, enrichit_seed=False, sample_size=101, n_perm_simple=1000,
                   score_type='std', report_na=False):
    """clusterProfiler 4.22 ``GSEA()`` (enrichit 0.2.7 ``gsea_gson``, multilevel method).

    Parameters
    ----------
    ranking : pandas.Series
        Gene-level statistics indexed by unique gene IDs. An unsorted series is
        sorted decreasingly with a warning, as enrichit does.
    gene_sets : mapping of str -> iterable of str
        ``TERM2GENE`` as term -> genes. Terms are processed in sorted order
        (``split()`` factor levels; locale collation is not reproduced).
    term_names : mapping of str -> str, optional
        ``TERM2NAME``; terms without a name use the ID as Description.
    exponent, min_gene_set_size, max_gene_set_size, eps, p_value_cutoff, p_adjust_method
        ``GSEA()`` defaults (1, 10, 500, 1e-10, 0.05, 'BH'). ``eps`` must be in
        [0, 1]; ``p_value_cutoff=None`` keeps every row.
    random_seed : int
        R ``set.seed`` value preceding the call; used only when ``enrichit_seed=False``, where
        enrichit draws the engine seed with ``sample.int(1e9, 1)``.
    enrichit_seed : bool or int
        enrichit ``enrichit_seed``: False (default, drawn from ``random_seed``), True (12345)
        or the integer passed to the C++ engine.
    sample_size, n_perm_simple, score_type
        enrichit ``sampleSize`` (101; raised to at least 3 and made odd),
        ``nPermSimple`` (1000) and ``scoreType`` ('std', 'pos', 'neg').
    report_na : bool
        Keep rows whose p-value could not be estimated (enrichit ``reportNA``).

    Returns
    -------
    pandas.DataFrame with the ``gseaResult`` columns term_id (ID), term_description
    (Description), gene_set_size (setSize), enrichment_score (enrichmentScore), nes (NES), p_value, adjusted_p_value (clusterProfiler p.adjust with
    ``p_adjust_method``), q_value (Storey), rank, leading_edge,
    core_enrichment and log2err, ordered by decreasing ``|nes|`` (by p-value when
    every nes is NA) and indexed by term_id. An empty table is returned where R
    returns NULL (no set in the size range or no row passing the cutoffs).

    Raises
    ------
    ValueError
        No gene of ``ranking`` occurs in ``gene_sets`` (R returns NULL with a
        message), all statistics are zero, or an argument is out of range.

    Examples
    --------
    >>> from sctidy.fgsea_gsea import run_fgsea_gsea
    >>> gsea_res = run_fgsea_gsea(ranks, gene_sets=gene_sets, term_names=term_names, p_value_cutoff=None)
    """
    ids, values = _stats(ranking, 'ranking')
    sets = _gene_sets(gene_sets)
    if p_adjust_method not in _ADJUST:
        raise ValueError(f'p_adjust_method must be one of {_ADJUST}')
    cutoff = None if p_value_cutoff is None else _real(p_value_cutoff, 'p_value_cutoff')
    exponent = _real(exponent, 'exponent')
    eps = _real(eps, 'eps')
    if not 0.0 <= eps <= 1.0:
        raise ValueError('`eps` must be a single number in [0, 1]')
    if score_type not in _SCORE_TYPES:
        raise ValueError("score_type must be 'std', 'pos' or 'neg'")
    n_perm_simple = _int(n_perm_simple, 'n_perm_simple')
    sample_size = _int(sample_size, 'sample_size', low=-2 ** 31 + 1)
    min_gene_set_size = _real(min_gene_set_size, 'min_gene_set_size')
    max_gene_set_size = float(max_gene_set_size) if max_gene_set_size == math.inf else _real(max_gene_set_size, 'max_gene_set_size')
    if not isinstance(report_na, (bool, np.bool_)):
        raise TypeError('report_na must be a bool')
    if isinstance(enrichit_seed, (bool, np.bool_)):
        engine_seed = None if not enrichit_seed else 12345
    elif isinstance(enrichit_seed, numbers.Integral) and -2 ** 31 < int(enrichit_seed) < 2 ** 31:
        engine_seed = int(enrichit_seed)
    else:
        raise ValueError('enrichit_seed must be True, False or a 32-bit integer')
    if term_names is not None and not isinstance(term_names, Mapping):
        raise TypeError('term_names must be a mapping of term -> name')
    names = {} if term_names is None else {k: v for k, v in term_names.items()
                                           if v is not None and v == v}
    # gsea_gson: sort, check_gene_id, split() by term
    if (np.diff(values) > 0).any():
        warnings.warn('geneList is not sorted in descending order. Sorting it now.', UserWarning,
                      skip_file_prefixes=SKIP_PACKAGE_FRAMES)
        order = np.argsort(-values, kind='stable')
        ids, values = ids[order], values[order]
    universe = set(ids)
    if not any(g in universe for genes in sets.values() for g in genes):
        raise ValueError('No gene can be mapped: ranking IDs do not match the gene sets')
    sets = {term: list(dict.fromkeys(sets[term])) for term in sorted(sets)}
    # gsea(): prepare_gsea_inputs
    if not (values != 0).any():
        raise ValueError('All gene-level statistics are zero, so the ranking has no order and no '
                         'enrichment score is defined.')
    nonzero = values[values != 0]
    ties = nonzero.size - np.unique(nonzero).size
    if ties:
        warnings.warn(f'There are ties in the preranked stats ({_r_round2_text(ties * 100 / values.size)}'
                      '% of the list). The order of those tied genes will be arbitrary, which may '
                      'produce unexpected results.', UserWarning, skip_file_prefixes=SKIP_PACKAGE_FRAMES)
    if (values > 0).all() and score_type == 'std':
        warnings.warn('All values in the stats vector are greater than zero and scoreType is "std", '
                      'maybe you should switch to scoreType = "pos".', UserWarning,
                      skip_file_prefixes=SKIP_PACKAGE_FRAMES)
    ranks = _prepare_stats(values, exponent)
    sample_size = max(sample_size, 3)
    if sample_size % 2 == 0:
        sample_size += 1
    if engine_seed is None:
        engine_seed = int(_r_sample_int(_RRandom(random_seed), 1e9, 1)[0])
    attrs = dict(method='clusterProfiler::GSEA (enrichit 0.2.7 gsea_gson, multilevel)',
                 random_seed=random_seed, seed=engine_seed, eps=eps, exponent=exponent,
                 min_gene_set_size=min_gene_set_size, max_gene_set_size=max_gene_set_size, p_value_cutoff=cutoff,
                 p_adjust_method=p_adjust_method, sample_size=sample_size,
                 n_perm_simple=n_perm_simple, score_type=score_type, report_na=bool(report_na))
    position = {g: i for i, g in enumerate(ids)}
    filtered = {term: [g for g in genes if g in position] for term, genes in sets.items()}
    kept = {term: genes for term, genes in filtered.items() if min_gene_set_size <= len(genes) <= max_gene_set_size}
    covers_all = [term for term, genes in kept.items() if len(genes) >= ids.size]
    attrs['n_sets_covering_all'] = len(covers_all)
    for term in covers_all:
        del kept[term]
    if not kept:
        return _empty_gsea_table(attrs)
    terms = list(kept)
    es, nes, pvals, sizes, log2err = _core.enrichit_gsea_multilevel_cpp(
        ranks, [[position[g] for g in kept[t]] for t in terms], sample_size, engine_seed, eps,
        n_perm_simple, _SCORE_TYPES[score_type])
    edges = [_enrichit_leading_edge(ids, values, kept[t], exponent, score_type) for t in terms]
    frame = pd.DataFrame({
        'ID': pd.Series(terms, dtype=object),
        'setSize': sizes.astype(np.int64),
        'enrichmentScore': es, 'NES': nes, 'p_value': pvals,
        'rank': np.array([e[0] for e in edges], dtype=np.int64),
        'leading_edge': pd.Series([e[1] for e in edges], dtype=object),
        'core_enrichment': pd.Series([e[2] for e in edges], dtype=object),
        'log2err': log2err})
    if not np.isnan(nes).all():
        key = np.where(np.isnan(nes), np.inf, -np.abs(nes))
    else:
        key = np.where(np.isnan(pvals), np.inf, pvals)
    frame = frame.iloc[np.argsort(key, kind='stable')].reset_index(drop=True)
    p = frame['p_value'].to_numpy()
    n_na = int(np.isnan(p).sum())
    if n_na:
        warnings.warn(f'There were {n_na} pathways for which P-values were not calculated properly; '
                      'p_value, nes and log2err are set to NA for them. The usual cause is an '
                      'unbalanced gene-level statistic (no genes on one side of the ranking), which '
                      'makes the permutation null degenerate; a gene set covering the whole ranked '
                      'list is excluded before this point. You can try to increase n_perm_simple, or '
                      'pass report_na=True to keep these rows.', UserWarning,
                      skip_file_prefixes=SKIP_PACKAGE_FRAMES)
    if (~np.isnan(p) & (p == eps) & np.isnan(frame['log2err'].to_numpy())).any():
        warnings.warn(f'For some pathways, in reality P-values are less than {eps:.15g}. You can set '
                      'the eps argument to zero for better estimation.', UserWarning,
                      skip_file_prefixes=SKIP_PACKAGE_FRAMES)
    frame['Description'] = [str(names.get(t, t)) for t in frame['ID']]
    frame['adjusted_p_value'] = p_adjust(p, p_adjust_method)
    frame['q_value'] = calculate_qvalue(p)
    if cutoff is not None:
        if not report_na and n_na:
            warnings.warn(f'{n_na} of {len(frame)} gene set(s) have no estimable p-value and were '
                          'dropped (p_value, nes and log2err are NA for them). Pass report_na=True '
                          'to keep them, or raise n_perm_simple.', UserWarning,
                          skip_file_prefixes=SKIP_PACKAGE_FRAMES)
            frame = frame.loc[frame['p_value'].notna()]
        pv, pa = frame['p_value'].to_numpy(), frame['adjusted_p_value'].to_numpy()
        keep = (np.isnan(pv) | (pv <= cutoff)) & (np.isnan(pa) | (pa <= cutoff))
        frame = frame.loc[keep]
    if frame.empty:
        return _empty_gsea_table(attrs)
    frame = frame[_GSEA_COLUMNS].reset_index(drop=True)
    frame.index = frame['ID'].to_numpy()
    frame = frame.rename(columns=GSEA_PUBLIC_COLUMNS)
    frame.attrs['sctidy'] = attrs
    return frame
