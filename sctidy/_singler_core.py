"""Private kernels for the native SingleR 2.16.0 single-reference port.

Ported from the C++ libraries that SingleR 2.16.0 calls through assorthead 1.8.0
(MIT): ``singler_classic_markers`` (classic marker choice), ``singlepp``
(scaled ranks, L2/correlation scores, quantile, fine-tuning), ``quickstats`` /
``tatami_stats`` (medians) and ``scran_aggregate`` (cluster sums), plus the R
code of SingleR 2.16.0 (GPL-3) for ``pruneScores``. See licenses/singler/NOTICE.md.

Every arithmetic step keeps the operation order of the C++ source so that the
dense-input path is reproduced to the last bit:

* scaled ranks: tie groups get ``cur_rank + (jump - 1) / 2 - (n - 1) / 2``;
  ``sum_squares += rank * rank * jump``; values ``rank * (0.5 / sqrt(ss))``,
  or all zero when ``ss == 0`` (``scaled_ranks_dense``);
* L2: a sequential sum over marker positions of the squared difference
  (``dense_l2`` / ``scaled_ranks_dense_l2``), correlation ``clamp(1 - 2 * l2)``;
* quantile: ``precompute_quantile_details`` and ``l2_to_score``.

singlepp finds the needed order statistics with an exact k-means-seeded
nearest-neighbour search; here all reference distances are computed and the
same order statistics are taken, which gives the same values.
"""
import math

import numpy as np
from numba import njit

SINGLER_VERSION = '2.16.0'


def default_number(num_labels):
    """singler_classic_markers::default_number: round(500 * (2/3)^log2(L)).

    std::round rounds halves away from zero; the argument is positive.
    """
    if num_labels == 0:
        return 0
    x = 500.0 * math.pow(2.0 / 3.0, math.log2(float(num_labels)))
    base = math.floor(x)
    return int(base) + (1 if x - base >= 0.5 else 0)


def quickstats_median_rows(x):
    """quickstats::median per row of a dense 2-D array (tatami_stats row medians).

    Odd n: the middle order statistic. Even n: ``interpolate(upper, lower, 0.5)``,
    i.e. ``upper + (lower - upper) * 0.5`` (``upper + lower`` when upper is
    infinite), where upper/lower are the order statistics n/2 and n/2 - 1.
    Empty rows give NaN. NaN inputs are not supported (callers reject them).
    """
    x = np.asarray(x, dtype=np.float64)
    n = x.shape[1]
    if n == 0:
        return np.full(x.shape[0], np.nan)
    s = np.sort(x, axis=1)
    half = n // 2
    upper = s[:, half]
    if n % 2:
        return upper.copy()
    lower = s[:, half - 1]
    with np.errstate(invalid='ignore'):
        out = upper + (lower - upper) * 0.5
        inf = np.isinf(upper)
        out[inf] = upper[inf] + lower[inf]
    return out


def classic_markers(medians, num_keep):
    """singler_classic_markers::choose for one block.

    ``medians`` is labels x genes (genes in reference row order). For g1 > g2,
    ``delta = med[g1] - med[g2]`` goes to pair (g1, g2) and ``-delta`` to
    (g2, g1). Each pair keeps the ``num_keep`` largest strictly positive,
    non-NaN deltas (TopQueue bound 0, open; keep_ties = false), reported by
    decreasing delta with ties broken by increasing row index. Returns
    ``{(i, j): int array of row indices}`` for i != j; diagonal pairs are empty.
    """
    L, G = medians.shape
    rows = np.arange(G)
    out = {}
    for i in range(L):
        out[(i, i)] = np.empty(0, dtype=np.int64)
    if num_keep == 0:
        for i in range(L):
            for j in range(L):
                out[(i, j)] = np.empty(0, dtype=np.int64)
        return out
    with np.errstate(invalid='ignore'):
        for g1 in range(1, L):
            for g2 in range(g1):
                delta = medians[g1] - medians[g2]
                for (a, b, d) in ((g1, g2, delta), (g2, g1, -delta)):
                    keep = d > 0                        # also drops NaN
                    cand = rows[keep]
                    vals = d[keep]
                    order = np.lexsort((cand, -vals))
                    out[(a, b)] = cand[order[:num_keep]].astype(np.int64)
    return out


def label_medians(get_block, label_index, n_labels, n_genes, budget):
    """Per-label quickstats medians over reference cells, genes in chunks.

    ``get_block(cells, start, stop)`` returns a dense cells x genes float64 block.
    """
    medians = np.empty((n_labels, n_genes), dtype=np.float64)
    for lab in range(n_labels):
        cells = np.flatnonzero(label_index == lab)
        step = max(1, int(budget // max(1, 8 * len(cells))))
        for start in range(0, n_genes, step):
            stop = min(n_genes, start + step)
            block = get_block(cells, start, stop)
            medians[lab, start:stop] = quickstats_median_rows(block.T)
    return medians


@njit(cache=False)
def _scaled_ranks_into(values, out):
    """singlepp scaled_ranks_dense on one vector; returns has_nonzero."""
    n = values.shape[0]
    if n == 0:
        return False
    order = np.argsort(values, kind='mergesort')
    center = (n - 1) / 2.0
    ss = 0.0
    cur_rank = 0
    i = 0
    while i < n:
        j = i + 1
        v = values[order[i]]
        while j < n and values[order[j]] == v:
            j += 1
        jump = float(j - i)
        mean_rank = (float(cur_rank) + (jump - 1.0) / 2.0) - center
        for t in range(i, j):
            out[order[t]] = mean_rank
        ss += mean_rank * mean_rank * jump
        cur_rank += j - i
        i = j
    if ss == 0.0:
        for t in range(n):
            out[t] = 0.0
        return False
    mult = 0.5 / math.sqrt(ss)
    for t in range(n):
        out[t] = out[t] * mult
    return True


@njit(cache=False)
def scaled_ranks_rows(x):
    """Scaled ranks of every row of a dense 2-D array."""
    out = np.empty_like(x)
    for r in range(x.shape[0]):
        _scaled_ranks_into(x[r], out[r])
    return out


@njit(cache=False)
def scaled_ranks_rows_subset(x, rows, cols):
    """Scaled ranks of ``x[rows][:, cols]`` (columns in the given order)."""
    m = cols.shape[0]
    out = np.empty((rows.shape[0], m), dtype=np.float64)
    buf = np.empty(m, dtype=np.float64)
    for r in range(rows.shape[0]):
        src = x[rows[r]]
        for c in range(m):
            buf[c] = src[cols[c]]
        _scaled_ranks_into(buf, out[r])
    return out


def quantile_details(num, quantile):
    """singlepp precompute_quantile_details -> (right_index, find_left, right_prop)."""
    num_m1 = num - 1
    raw = float(num_m1) * float(1.0 - quantile)
    upper = math.ceil(raw)
    lower = math.floor(raw)
    if upper <= num_m1:
        return int(upper), bool(upper != lower), float(raw - lower)
    return int(num_m1), False, 0.0


@njit(cache=False)
def _l2_to_corr(l2):
    v = 1.0 - 2.0 * l2
    return max(-1.0, min(1.0, v))


@njit(cache=False)
def _score_from_l2(l2, right_index, find_left, right_prop):
    """singlepp l2_to_score: interpolated order statistic of correlations."""
    s = np.sort(l2)
    right = _l2_to_corr(s[right_index])
    if not find_left:
        return right
    left = _l2_to_corr(s[right_index - 1])
    return left + (right - left) * right_prop


@njit(cache=False)
def initial_scores(query, ref, label_starts, label_order, right_index, find_left, right_prop):
    """All-label scores: query x labels.

    ``query``/``ref`` hold scaled ranks over the full marker subset. Reference
    cells of label ``l`` are ``label_order[label_starts[l]:label_starts[l+1]]``.
    L2 is ``sum_d (q_d - r_d)^2`` in marker order (``dense_l2``).
    """
    nq = query.shape[0]
    m = query.shape[1]
    L = label_starts.shape[0] - 1
    out = np.empty((nq, L), dtype=np.float64)
    for q in range(nq):
        qv = query[q]
        for lab in range(L):
            a = label_starts[lab]
            b = label_starts[lab + 1]
            l2 = np.empty(b - a, dtype=np.float64)
            for t in range(a, b):
                rv = ref[label_order[t]]
                acc = 0.0
                for d in range(m):
                    delta = qv[d] - rv[d]
                    acc += delta * delta
                l2[t - a] = acc
            out[q, lab] = _score_from_l2(l2, right_index[lab], find_left[lab], right_prop[lab])
    return out


@njit(cache=False)
def _tune_label_score(qscaled, refscaled, right_index, find_left, right_prop):
    """scaled_ranks_dense_l2 over one label's cells: sum_d (r_d - q_d)^2."""
    n = refscaled.shape[0]
    m = qscaled.shape[0]
    l2 = np.empty(n, dtype=np.float64)
    for c in range(n):
        rv = refscaled[c]
        acc = 0.0
        for d in range(m):
            delta = rv[d] - qscaled[d]
            acc += delta * delta
        l2[c] = acc
    return _score_from_l2(l2, right_index, find_left, right_prop)


def fill_labels_in_use(scores, threshold):
    """singlepp fill_labels_in_use -> (best, delta, in_use)."""
    n = len(scores)
    if n <= 1:
        return 0, float('nan'), list(range(n))
    best = int(np.argmax(scores))                 # first maximum, like std::max_element
    top = scores[best]
    bound = top - threshold
    nxt = -1000.0
    in_use = []
    for i in range(n):
        v = scores[i]
        if v >= bound:
            in_use.append(i)
        if i != best and nxt < v:
            nxt = v
    return best, top - nxt, in_use


def update_labels_in_use(scores, threshold, in_use):
    """singlepp update_labels_in_use -> (best_label, delta, new_in_use)."""
    best_index = int(np.argmax(scores))
    top = scores[best_index]
    best_label = in_use[best_index]
    bound = top - threshold
    nxt = -1000.0
    kept = []
    for i in range(len(scores)):
        v = scores[i]
        if v >= bound:
            kept.append(in_use[i])
        if i != best_index and nxt < v:
            nxt = v
    return best_label, top - nxt, kept


def find_best_and_delta(scores):
    """singlepp find_best_and_delta (no fine-tuning)."""
    n = len(scores)
    if n <= 1:
        return 0, float('nan')
    best = int(np.argmax(scores))
    others = np.delete(scores, best)
    return best, scores[best] - others.max()


class FineTuner:
    """singlepp FineTuneSingle::run with a bounded cache of reference ranks.

    ``markers[(l, l2)]`` are positions in the full marker subset, in the stored
    marker order. The fine-tuning subset is the insertion-ordered union over
    ``l`` then ``l2`` in the labels in use (``SubsetRemapper``).
    """

    def __init__(self, ref_values, label_cells, markers, details, threshold, cache_bytes):
        self.ref = ref_values
        self.label_cells = label_cells
        self.markers = markers
        self.details = details
        self.threshold = threshold
        self.cache_bytes = cache_bytes
        self._subsets = {}
        self._ranks = {}
        self._used = 0

    def _subset(self, key):
        found = self._subsets.get(key)
        if found is None:
            seen, order = set(), []
            for l in key:
                for l2 in key:
                    for c in self.markers[(l, l2)]:
                        c = int(c)
                        if c not in seen:
                            seen.add(c)
                            order.append(c)
            found = np.asarray(order, dtype=np.int64)
            self._subsets[key] = found
        return found

    def _ref_ranks(self, key, label, subset):
        found = self._ranks.get((key, label))
        if found is None:
            found = scaled_ranks_rows_subset(self.ref, self.label_cells[label], subset)
            if self._used + found.nbytes > self.cache_bytes:
                self._ranks.clear()
                self._used = 0
            if found.nbytes <= self.cache_bytes:
                self._ranks[(key, label)] = found
                self._used += found.nbytes
        return found

    def run(self, query_values, scores):
        best, delta, in_use = fill_labels_in_use(scores, self.threshold)
        current = scores
        qbuf = None
        while 1 < len(in_use) < len(current):
            key = tuple(in_use)
            subset = self._subset(key)
            qsub = np.ascontiguousarray(query_values[subset])
            qbuf = np.empty(len(subset), dtype=np.float64)
            _scaled_ranks_into(qsub, qbuf)
            new = np.empty(len(in_use), dtype=np.float64)
            for i, lab in enumerate(in_use):
                r_idx, f_left, r_prop = self.details[lab]
                new[i] = _tune_label_score(qbuf, self._ref_ranks(key, lab, subset), r_idx, f_left, r_prop)
            best, delta, in_use = update_labels_in_use(new, self.threshold, in_use)
            current = new
        return best, delta


@njit(cache=False)
def aggregate_sums(x, groups, n_groups):
    """scran_aggregate sums: per group, add cells in cell order (gene-wise)."""
    out = np.zeros((n_groups, x.shape[1]), dtype=np.float64)
    for c in range(x.shape[0]):
        g = groups[c]
        for j in range(x.shape[1]):
            out[g, j] += x[c, j]
    return out


def _r_median(values):
    """R median.default for finite doubles (mean of the two middle values)."""
    from sctidy._r_stats import r_mean
    x = np.sort(np.asarray(values, dtype=np.float64))
    n = x.size
    half = (n + 1) // 2
    if n % 2 == 1:
        return float(x[half - 1])
    return r_mean(x[half - 1:half + 1])


def prune_scores(scores, best, delta_next, nmads=3.0, min_diff_med=-math.inf, min_diff_next=0.0):
    """SingleR::pruneScores (R) with R's three-valued logic; True = pruned.

    ``delta`` is the assigned score minus the quickstats row median of the
    scores (getDeltaFromMedian). Cells whose keep flag is NA are not pruned
    (R ignores NA in the logical subassignment).
    """
    n = scores.shape[0]
    assigned = scores[np.arange(n), best]
    delta = assigned - quickstats_median_rows(scores)
    keep_val = np.ones(n, dtype=bool)          # value where known
    keep_na = np.zeros(n, dtype=bool)
    with np.errstate(invalid='ignore'):
        c1_na = np.isnan(delta)
        c1 = delta >= min_diff_med
        c2_na = np.isnan(delta_next)
        c2 = delta_next >= min_diff_next
    # R `&`: FALSE dominates NA.
    for c, c_na in ((c1, c1_na), (c2, c2_na)):
        false_now = (~keep_val & ~keep_na) | (~c & ~c_na)
        na_now = ~false_now & (keep_na | c_na)
        keep_val = ~false_now & ~na_now
        keep_na = na_now
    true_idx = np.flatnonzero(keep_val & ~keep_na)
    for lab in np.unique(best[true_idx]):
        idx = true_idx[best[true_idx] == lab]
        current = delta[idx]
        med = _r_median(current)
        mad = 1.4826 * _r_median(np.abs(current - med))
        thresh = med - nmads * mad
        keep_val[idx] = keep_val[idx] & (current >= thresh)
    return ~keep_val & ~keep_na
