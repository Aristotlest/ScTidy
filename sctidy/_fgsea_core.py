"""Port of the fgsea 1.40.0 C++ kernels (src/util.cpp, fastGSEA.cpp, esCalculation.{h,cpp},
fgseaMultilevelSupplement.cpp).

Reproduces ``boost::mt19937`` (same stream as ``std::mt19937``, ``init_genrand``
seeding), fgsea's ``uid_wrapper`` and ``combination`` (unbounded rejection
sampling; explicit Fisher-Yates shuffle through ``uid_wrapper``), the
segment-tree / convex-hull cumulative GSEA statistic of
``calcGseaStatCumulativeBatch`` and the ``EsRuler`` adaptive multilevel
splitting of ``fgseaMultilevelCpp``. fgsea 1.40 runs the multilevel stage on
integer gene weights (``prepareStats`` scales them to sum ~2^30) and compares
enrichment scores exactly (``score_t``, 128-bit products), breaking ties by an
XOR hash of per-gene random values. Floating point operations keep the C++
evaluation order. Inner loops use numba.
"""
import math

import numpy as np
from scipy.special import digamma, polygamma

try:  # numba ships with scanpy; plain Python is a slow but identical fallback
    from numba import njit
except ImportError:  # pragma: no cover
    def njit(*args, **kwargs):
        if args and callable(args[0]):
            return args[0]
        return lambda f: f

_N = 624
_M = 397
_MAXV = 4294967295


# --------------------------------------------------------------------------- mt19937
@njit(cache=False)
def mt_new(seed):
    """``std::mt19937(seed)``: state[0:624], state[624] = index."""
    st = np.zeros(_N + 1, dtype=np.int64)
    st[0] = seed & 0xFFFFFFFF
    for i in range(1, _N):
        prev = st[i - 1]
        st[i] = (1812433253 * (prev ^ (prev >> 30)) + i) & 0xFFFFFFFF
    st[_N] = _N
    return st


@njit(cache=False)
def mt_next(st):
    if st[_N] >= _N:
        for kk in range(_N):
            y = (st[kk] & 0x80000000) | (st[(kk + 1) % _N] & 0x7FFFFFFF)
            v = st[(kk + _M) % _N] ^ (y >> 1)
            if y & 1:
                v ^= 0x9908B0DF
            st[kk] = v
        st[_N] = 0
    y = st[st[_N]]
    st[_N] += 1
    y ^= y >> 11
    y ^= (y << 7) & 0x9D2C5680
    y ^= (y << 15) & 0xEFC60000
    y ^= y >> 18
    return y & 0xFFFFFFFF


@njit(cache=False)
def _uid(st, start, length):
    """fgsea ``uid_wrapper`` (rejection on the 32-bit output, then modulo)."""
    complete = _MAXV - _MAXV % length
    while True:
        x = mt_next(st)
        if x < complete:
            return start + x % length


@njit(cache=False)
def _lemire(st, rng_range):
    """libstdc++ ``_S_nd<uint64>`` (GCC >= 11): uniform in [0, rng_range) for a 32-bit engine."""
    r = np.uint64(rng_range)
    prod = np.uint64(mt_next(st)) * r
    low = prod & np.uint64(0xFFFFFFFF)
    if low < r:
        threshold = np.uint64((4294967296 - rng_range) % rng_range)
        while low < threshold:
            prod = np.uint64(mt_next(st)) * r
            low = prod & np.uint64(0xFFFFFFFF)
    return np.int64(prod >> np.uint64(32))


@njit(cache=False)
def _uniform(st, a, b):
    """libstdc++ ``uniform_int_distribution{a, b}(mt19937)`` (b - a <= 2**32 - 1)."""
    urange = b - a
    if urange == _MAXV:
        return a + mt_next(st)
    return a + _lemire(st, urange + 1)


# Random integer source: KIND_FGSEA = fgsea's ``uid_wrapper`` (modulo with rejection),
# KIND_STDLIB = libstdc++ ``std::uniform_int_distribution<int>`` (enrichit 0.2.7).
KIND_FGSEA = 0
KIND_STDLIB = 1


@njit(cache=False)
def _rand(st, start, length, kind):
    """Uniform integer in [start, start + length) from the selected generator."""
    if kind == 0:
        return _uid(st, start, length)
    return _uniform(st, start, start + length - 1)


@njit(cache=False)
def _fisher_yates(v, m, st, kind=0):
    """Explicit Fisher-Yates shuffle of v[0:m] (fgsea 1.40 util.cpp / enrichit combination)."""
    for i in range(m - 1, 0, -1):
        j = _rand(st, 0, i + 1, kind)
        t = v[i]; v[i] = v[j]; v[j] = t


@njit(cache=False)
def combination(a, b, k, st, kind=0):
    """fgsea / enrichit ``combination(a, b, k, rng)``: k distinct integers in [a, b], C++ order."""
    n = b - a + 1
    used = np.zeros(n, dtype=np.bool_)
    v = np.empty(k, dtype=np.int64)
    cnt = 0
    if k < n * 1.0 / 2:
        for _ in range(k):
            while True:  # fgsea 1.40: unbounded retries
                x = _rand(st, a, n, kind)
                if not used[x - a]:
                    v[cnt] = x
                    cnt += 1
                    used[x - a] = True
                    break
    else:
        for r in range(n - k, n):
            x = _rand(st, 0, r + 1, kind)
            if not used[x]:
                v[cnt] = a + x
                used[x] = True
            else:
                v[cnt] = a + r
                used[r] = True
            cnt += 1
        _fisher_yates(v, cnt, st, kind)
    return v[:cnt]


# ------------------------------------------------------- cumulative statistic (fastGSEA)
@njit(cache=False)
def _tree_shape(n_):
    k = 1
    log_k = 0
    while k * k < n_:
        k <<= 1
        log_k += 1
    k2 = (n_ - 1) // k + 1
    return k, log_k, k2


@njit(cache=False)
def _tree_inc(t, b, k, log_k, k2, p, delta):
    mask = k - 1
    block_end = p - (p & mask) + mask + 1
    while p < block_end:
        t[p] += delta
        p += 1
    p1 = p >> log_k
    while p1 < k2:
        b[p1] += delta
        p1 += 1


@njit(cache=False)
def _tree_query(t, b, log_k, r):
    if r == 0:
        return t[0] * 0
    r -= 1
    return t[r] + b[r >> log_k]


@njit(cache=False)
def _gsea_stats1(stats, selected, order, rev):
    """fastGSEA.cpp ``gseaStats1`` with gseaParam = 1 (``selected`` 1-based, C++ order)."""
    n = stats.shape[0]
    k = selected.shape[0]
    res = np.zeros(k)
    tk, tlog, tk2 = _tree_shape(k + 1)
    xs_t = np.zeros(tk * tk, dtype=np.int64)
    xs_b = np.zeros(tk2, dtype=np.int64)
    ys_t = np.zeros(tk * tk)
    ys_b = np.zeros(tk2)
    ranks = np.empty(k, dtype=np.int64)
    for i in range(k):
        ranks[order[i]] = i
    if not rev:
        prev = -1
        for i in range(k):
            t = selected[order[i]] - 1
            _tree_inc(xs_t, xs_b, tk, tlog, tk2, i, t - prev)
            prev = t
        _tree_inc(xs_t, xs_b, tk, tlog, tk2, k, n - 1 - prev)
    else:
        prev = n
        for i in range(k):
            ranks[i] = k - 1 - ranks[i]
            t = selected[order[k - 1 - i]] - 1
            _tree_inc(xs_t, xs_b, tk, tlog, tk2, i, prev - t)
            prev = t
        _tree_inc(xs_t, xs_b, tk, tlog, tk2, k, prev)
    st_prev = np.zeros(k + 2, dtype=np.int64)
    st_next = np.zeros(k + 2, dtype=np.int64)
    k1 = int(math.sqrt(k + 1))
    k2 = (k + 1) // k1 + 1
    block_summit = np.zeros(k2, dtype=np.int64)
    block_start = np.zeros(k2, dtype=np.int64)
    block_end = np.zeros(k2, dtype=np.int64)
    i = 0
    while i <= k + 1:
        block = i // k1
        block_start[block] = i
        block_end[block] = min(i + k1 - 1, k + 1)
        j = 1
        while i + j <= block_end[block]:
            st_prev[i + j] = i + j - 1
            st_next[i + j - 1] = i + j
            j += 1
        st_prev[i] = i
        st_next[block_end[block]] = block_end[block]
        block_summit[block] = block_end[block]
        i += k1
    stat_eps = 1e-5
    for i in range(k):
        xx = abs(stats[selected[i] - 1])
        if xx > 0:
            stat_eps = min(xx, stat_eps)
    stat_eps /= 1024
    nr = 0.0
    for i in range(k):
        t = selected[i] - 1
        t_rank = ranks[i]
        adj = max(abs(stats[t]), stat_eps)
        _tree_inc(xs_t, xs_b, tk, tlog, tk2, t_rank, -1)
        _tree_inc(ys_t, ys_b, tk, tlog, tk2, t_rank, adj)
        nr += adj
        m = i + 1
        cur_block = (t_rank + 1) // k1
        b_s = block_start[cur_block]
        b_e = block_end[cur_block]
        cur_top = max(t_rank, b_s)
        for j in range(t_rank + 1, b_e + 1):
            c = j
            xc = float(_tree_query(xs_t, xs_b, tlog, c))
            yc = _tree_query(ys_t, ys_b, tlog, c)
            bb = cur_top
            xb = float(_tree_query(xs_t, xs_b, tlog, bb))
            yb = _tree_query(ys_t, ys_b, tlog, bb)
            while st_prev[cur_top] != cur_top:
                a = st_prev[cur_top]
                xa = float(_tree_query(xs_t, xs_b, tlog, a))
                ya = _tree_query(ys_t, ys_b, tlog, a)
                pr = (xb - xa) * (yc - yb) - (yb - ya) * (xc - xb)
                if yc - ya < 1e-13:
                    pr = 0.0
                if pr <= 0:
                    break
                cur_top = a
                st_next[bb] = -1
                bb = a
                xb = xa
                yb = ya
            st_prev[c] = cur_top
            st_next[cur_top] = c
            cur_top = c
            if st_next[c] != -1:
                break
        coef = float(n - m) / nr
        max_p = 0.0
        block_summit[cur_block] = max(cur_top, block_summit[cur_block])
        for block in range(k2):
            cur_summit = block_summit[block]
            cur_dist = _tree_query(ys_t, ys_b, tlog, cur_summit) * coef - \
                float(_tree_query(xs_t, xs_b, tlog, cur_summit))
            while True:
                nxt = st_prev[cur_summit]
                nd = _tree_query(ys_t, ys_b, tlog, nxt) * coef - \
                    float(_tree_query(xs_t, xs_b, tlog, nxt))
                if nd <= cur_dist:
                    break
                cur_dist = nd
                cur_summit = nxt
            block_summit[block] = cur_summit
            if max_p < cur_dist:
                max_p = cur_dist
        max_p /= float(n - m)
        res[i] = max_p
    return res


@njit(cache=False)
def gsea_stat_cumulative(stats, selected, score_type):
    """``calcGseaStatCumulative`` (selected 1-based); score_type 0 std, 1 pos, 2 neg."""
    order = np.argsort(selected, kind='mergesort')
    if score_type == 1:
        return _gsea_stats1(stats, selected, order, False)
    down = _gsea_stats1(stats, selected, order, True)
    if score_type == 2:
        return -down
    res = _gsea_stats1(stats, selected, order, False)
    for i in range(selected.shape[0]):
        if res[i] == down[i]:
            res[i] = 0.0
        elif res[i] < down[i]:
            res[i] = -down[i]
    return res


@njit(cache=False)
def gsea_stat_cumulative_batch(stats, scores, sizes, iterations, seed, score_type):
    """``calcGseaStatCumulativeBatch``: (leEs, geEs, leZero, geZero, leZeroSum, geZeroSum)."""
    n = stats.shape[0]
    k = 0
    for s in sizes:
        k = max(k, s)
    m = sizes.shape[0]
    out = np.zeros((6, m))
    st = mt_new(seed)
    for _ in range(iterations):
        sel = combination(1, n, k, st)
        rand = gsea_stat_cumulative(stats, sel, score_type)
        for j in range(m):
            v = rand[sizes[j] - 1]
            if v <= scores[j]:
                out[0, j] += 1.0
            if v >= scores[j]:
                out[1, j] += 1.0
            if v <= 0.0:
                out[2, j] += 1.0
            if v >= 0.0:
                out[3, j] += 1.0
            out[4, j] += v if v < 0.0 else 0.0
            out[5, j] += v if v > 0.0 else 0.0
    return out


# --------------------------------------------------------------- multilevel (EsRuler)
@njit(cache=False)
def _lower_bound(a, lo, hi, val):
    length = hi - lo
    first = lo
    while length > 0:
        half = length >> 1
        mid = first + half
        if a[mid] < val:
            first = mid + 1
            length = length - half - 1
        else:
            length = half
    return first


@njit(cache=False)
def _upper_bound(a, lo, hi, val):
    length = hi - lo
    first = lo
    while length > 0:
        half = length >> 1
        mid = first + half
        if val < a[mid]:
            length = half
        else:
            first = mid + 1
            length = length - half - 1
    return first


_MASK32 = np.uint64(0xFFFFFFFF)
_SHIFT32 = np.uint64(32)
_MAX_NS = 1 << 30   # score_t::getMaxNS()


@njit(cache=False)
def _mul128(u, v):
    """Unsigned 128-bit product of two nonnegative int64 values as (hi, lo) uint64."""
    u = np.uint64(u)
    v = np.uint64(v)
    u0 = u & _MASK32
    u1 = u >> _SHIFT32
    v0 = v & _MASK32
    v1 = v >> _SHIFT32
    t = u0 * v0
    w0 = t & _MASK32
    k = t >> _SHIFT32
    t = u1 * v0 + k
    w1 = t & _MASK32
    w2 = t >> _SHIFT32
    t = u0 * v1 + w1
    k = t >> _SHIFT32
    return u1 * v1 + w2 + k, (t << _SHIFT32) + w0


@njit(cache=False)
def _sign_diff(a, b, c, e):
    """Exact sign(a*b - c*e) for int64 a, c and nonnegative int64 b, e (``__int128``)."""
    sa = 0 if (a == 0 or b == 0) else (1 if a > 0 else -1)
    sc = 0 if (c == 0 or e == 0) else (1 if c > 0 else -1)
    if sa != sc:
        return 1 if sa > sc else -1
    if sa == 0:
        return 0
    h1, l1 = _mul128(abs(a), b)
    h2, l2 = _mul128(abs(c), e)
    if h1 == h2 and l1 == l2:
        return 0
    bigger = h1 > h2 or (h1 == h2 and l1 > l2)
    return sa if bigger else -sa


# A sample score is score_t{NS, coef_NS, diff = n - k, coef_const}, held as its numerator
# num = coef_NS*diff - coef_const*NS and NS. For two scores with the same diff,
# score_t::Compare has the sign of num1*NS2 - num2*NS1; against ES / NEED_ES
# (score_t{2^30, E, 1, 0}, sample on the left) it has the sign of num*2^30 - E*NS*diff.
@njit(cache=False)
def _cmp(num1, ns1, num2, ns2):
    return _sign_diff(num1, ns2, num2, ns1)


@njit(cache=False)
def _cmp_es(num, ns, d, e_int):
    return _sign_diff(num, _MAX_NS, e_int, ns * d)


@njit(cache=False)
def _es_numerators(ranks, p, d):
    """calcPositiveES and calcES (esCalculation.cpp) numerators for one sorted sample."""
    ns = 0
    for pos in p:
        ns += ranks[pos]
    res = 0
    cur = 0
    pres = 0
    pcur = 0
    last = -1
    for pos in p:
        gap = pos - last - 1
        cur -= gap * ns
        if abs(cur) > abs(res):        # res.abs() < cur.abs()
            res = cur
        cur += ranks[pos] * d
        if abs(cur) > abs(res):
            res = cur
        pcur += ranks[pos] * d - gap * ns
        if pcur > pres:                # res = max(res, cur)
            pres = pcur
        last = pos
    return pres, res, ns


@njit(cache=False)
def _gsea_less(i, j, pnum, pns, hsh, ispos):
    """std::tuple<gsea_t, int, int> ordering: (score, hash), isPositive, sampleId."""
    c = _cmp(pnum[i], pns[i], pnum[j], pns[j])
    if c != 0:
        return c < 0
    if hsh[i] != hsh[j]:
        return hsh[i] < hsh[j]
    if ispos[i] != ispos[j]:
        return ispos[i] < ispos[j]
    return i < j


# libstdc++ std::sort (introsort, _S_threshold = 16), replicated step by step. A sample
# with NS == 0 compares equal to every score under score_t::Compare, so the comparator is
# not transitive and the resulting order depends on the exact algorithm.
_S_THRESHOLD = 16


@njit(cache=False)
def _std_push_heap(v, first, hole, top, value, pnum, pns, hsh, ispos):
    parent = (hole - 1) // 2
    while hole > top and _gsea_less(v[first + parent], value, pnum, pns, hsh, ispos):
        v[first + hole] = v[first + parent]
        hole = parent
        parent = (hole - 1) // 2
    v[first + hole] = value


@njit(cache=False)
def _std_adjust_heap(v, first, hole, length, value, pnum, pns, hsh, ispos):
    top = hole
    child = hole
    while child < (length - 1) // 2:
        child = 2 * (child + 1)
        if _gsea_less(v[first + child], v[first + child - 1], pnum, pns, hsh, ispos):
            child -= 1
        v[first + hole] = v[first + child]
        hole = child
    if (length & 1) == 0 and child == (length - 2) // 2:
        child = 2 * (child + 1)
        v[first + hole] = v[first + child - 1]
        hole = child - 1
    _std_push_heap(v, first, hole, top, value, pnum, pns, hsh, ispos)


@njit(cache=False)
def _std_heap_sort(v, first, last, pnum, pns, hsh, ispos):
    """std::__partial_sort(first, last, last): make_heap then sort_heap."""
    length = last - first
    if length >= 2:
        parent = (length - 2) // 2
        while True:
            _std_adjust_heap(v, first, parent, length, v[first + parent], pnum, pns, hsh, ispos)
            if parent == 0:
                break
            parent -= 1
    while last - first > 1:
        last -= 1
        value = v[last]
        v[last] = v[first]
        _std_adjust_heap(v, first, 0, last - first, value, pnum, pns, hsh, ispos)


@njit(cache=False)
def _std_sort(v, pnum, pns, hsh, ispos):
    """In-place std::sort of sample ids ``v`` under ``_gsea_less``."""
    n = v.shape[0]
    if n < 2:
        return
    lg = 0
    while (1 << (lg + 1)) <= n:
        lg += 1
    # __introsort_loop with an explicit stack in place of the recursion on [cut, last)
    stack = np.empty((2 * lg + 2, 3), dtype=np.int64)
    sp = 0
    stack[0, 0] = 0
    stack[0, 1] = n
    stack[0, 2] = 2 * lg
    sp = 1
    while sp > 0:
        sp -= 1
        first = stack[sp, 0]
        last = stack[sp, 1]
        depth = stack[sp, 2]
        while last - first > _S_THRESHOLD:
            if depth == 0:
                _std_heap_sort(v, first, last, pnum, pns, hsh, ispos)
                break
            depth -= 1
            # __move_median_to_first(first, first + 1, mid, last - 1)
            a = first + 1
            b = first + (last - first) // 2
            c = last - 1
            if _gsea_less(v[a], v[b], pnum, pns, hsh, ispos):
                if _gsea_less(v[b], v[c], pnum, pns, hsh, ispos):
                    m = b
                elif _gsea_less(v[a], v[c], pnum, pns, hsh, ispos):
                    m = c
                else:
                    m = a
            elif _gsea_less(v[a], v[c], pnum, pns, hsh, ispos):
                m = a
            elif _gsea_less(v[b], v[c], pnum, pns, hsh, ispos):
                m = c
            else:
                m = b
            t = v[first]
            v[first] = v[m]
            v[m] = t
            # __unguarded_partition(first + 1, last, first)
            lo = first + 1
            hi = last
            pv = v[first]
            while True:
                while _gsea_less(v[lo], pv, pnum, pns, hsh, ispos):
                    lo += 1
                    if lo >= last:
                        raise ValueError('std::sort replica: unguarded partition overran')
                hi -= 1
                while _gsea_less(pv, v[hi], pnum, pns, hsh, ispos):
                    hi -= 1
                    if hi < first:
                        raise ValueError('std::sort replica: unguarded partition overran')
                if not lo < hi:
                    break
                t = v[lo]
                v[lo] = v[hi]
                v[hi] = t
                lo += 1
            cut = lo
            # recurse on [cut, last) first (pushed, processed before [first, cut))
            stack[sp, 0] = first
            stack[sp, 1] = cut
            stack[sp, 2] = depth
            sp += 1
            first = cut
        # remaining sub-ranges are left for the final insertion sort
    # __final_insertion_sort
    lim = _S_THRESHOLD if n > _S_THRESHOLD else n
    for i in range(1, lim):                       # __insertion_sort(first, first + lim)
        val = v[i]
        if _gsea_less(val, v[0], pnum, pns, hsh, ispos):
            for t in range(i, 0, -1):
                v[t] = v[t - 1]
            v[0] = val
        else:
            j = i
            while _gsea_less(val, v[j - 1], pnum, pns, hsh, ispos):
                v[j] = v[j - 1]
                j -= 1
            v[j] = val
    for i in range(lim, n):                       # __unguarded_insertion_sort
        val = v[i]
        j = i
        while _gsea_less(val, v[j - 1], pnum, pns, hsh, ispos):
            v[j] = v[j - 1]
            j -= 1
            if j == 0:
                raise ValueError('std::sort replica: unguarded insertion overran')
        v[j] = val


@njit(cache=False)
def _gsea_cmp(i, j, pnum, pns, hsh):
    """Three-way comparison of gsea_t = pair<score_t, hash>."""
    c = _cmp(pnum[i], pns[i], pnum[j], pns[j])
    if c != 0:
        return c
    if hsh[i] != hsh[j]:
        return -1 if hsh[i] < hsh[j] else 1
    return 0


@njit(cache=False)
def _resample_genesets(ranks, d, hashes, samples, lv_num, lv_ns, lv_hash, lv_pos, lv_start, n_lv, st,
                       kind):
    """EsRuler::resampleGenesets. Appends a level (returns n_lv + 1) or none (returns n_lv)."""
    n_s = samples.shape[0]
    pnum = np.empty(n_s, dtype=np.int64)
    pns = np.empty(n_s, dtype=np.int64)
    hsh = np.empty(n_s, dtype=np.int64)
    ispos = np.empty(n_s, dtype=np.int64)
    for s in range(n_s):
        pres, res, ns = _es_numerators(ranks, samples[s], d)
        pnum[s] = pres
        pns[s] = ns
        ispos[s] = 1 if res >= 0 else 0           # calcES(...).getNumerator() >= 0
        h = 0
        for g in samples[s]:
            h ^= hashes[g]
        hsh[s] = h
    order = np.arange(n_s)
    _std_sort(order, pnum, pns, hsh, ispos)
    central = order[n_s // 2]
    start = 0
    for i in range(n_s):
        if _gsea_cmp(order[i], central, pnum, pns, hsh) >= 0:
            start = i
            break
    if start == 0:
        while start < n_s and _gsea_cmp(order[start], order[0], pnum, pns, hsh) == 0:
            start += 1
    if start == n_s:                               # "Got all equal values"
        return n_lv
    for i in range(n_s):
        o = order[i]
        lv_num[n_lv, i] = pnum[o]
        lv_ns[n_lv, i] = pns[o]
        lv_hash[n_lv, i] = hsh[o]
        lv_pos[n_lv, i] = ispos[o]
    lv_start[n_lv] = start
    new = np.empty_like(samples)
    for i in range(start):
        new[i] = samples[order[_rand(st, 0, n_s - start, kind) + start]]
    for i in range(start, n_s):
        new[i] = samples[order[i]]
    samples[:, :] = new
    return n_lv + 1


@njit(cache=False)
def _check(y, x, ns, d, b_num, b_ns, strictly):
    """perturbate_until ``check``: score_t{NS, Y, n - k, X} vs the level bound score."""
    c = _cmp(y * d - x * ns, ns, b_num, b_ns)
    return c > 0 if strictly else c >= 0


@njit(cache=False)
def _perturbate(ranks, hashes, k, sample, off, csum, cle, b_num, b_ns, b_hash, st, kind):
    """EsRuler::perturbate on a sorted sample (chunks = contiguous slices ``off``)."""
    n = ranks.shape[0]
    d = n - k
    n_chunks = cle.shape[0]
    ns = 0
    cur_hash = 0
    for i in range(k):
        ns += ranks[sample[i]]
        cur_hash ^= hashes[sample[i]]
    iters = max(1, int(k * 0.1))
    moves = 0
    cand_val = -1
    has_cand = False
    cand_x = 0
    cand_y = 0
    for _ in range(iters):
        old_ind = _rand(st, 0, k, kind)
        oc = 0
        while off[oc + 1] <= old_ind:
            oc += 1
        old_in = old_ind - off[oc]
        old_val = sample[old_ind]
        new_val = _rand(st, 0, n, kind)
        nc = _upper_bound(cle, 0, n_chunks, new_val)
        new_flat = _lower_bound(sample, off[nc], off[nc + 1], new_val)
        new_in = new_flat - off[nc]
        if new_flat < off[nc + 1] and sample[new_flat] == new_val:
            if new_val == old_val:
                moves += 1
            continue
        # erase old value
        for t in range(old_ind, k - 1):
            sample[t] = sample[t + 1]
        for c in range(oc + 1, n_chunks + 1):
            off[c] -= 1
        off[n_chunks] = k                    # total size restored by the insert below
        adj = new_in - (1 if (oc == nc and old_in < new_in) else 0)
        ins = off[nc] + adj
        for t in range(k - 1, ins, -1):
            sample[t] = sample[t - 1]
        sample[ins] = new_val
        for c in range(nc + 1, n_chunks):
            off[c] += 1
        ns = ns - ranks[old_val] + ranks[new_val]
        cur_hash ^= hashes[old_val] ^ hashes[new_val]
        csum[oc] -= ranks[old_val]
        csum[nc] += ranks[new_val]
        strictly = cur_hash <= b_hash
        if has_cand:
            if old_val == cand_val:
                has_cand = False
        if has_cand:
            if old_val < cand_val:
                cand_x += 1
                cand_y -= ranks[old_val]
            if new_val < cand_val:
                cand_x -= 1
                cand_y += ranks[new_val]
        if has_cand and _check(cand_y, cand_x, ns, d, b_num, b_ns, strictly):
            moves += 1
            continue
        cur_x = 0
        cur_y = 0
        ok = False
        last = -1
        for i in range(n_chunks):
            size_i = off[i + 1] - off[i]
            if not _check(cur_y + csum[i], cur_x, ns, d, b_num, b_ns, strictly):
                cur_y += csum[i]
                cur_x += cle[i] - last - 1 - size_i
                last = cle[i] - 1
            else:
                for t in range(off[i], off[i + 1]):
                    pos = sample[t]
                    cur_y += ranks[pos]
                    cur_x += pos - last - 1
                    if _check(cur_y, cur_x, ns, d, b_num, b_ns, strictly):
                        ok = True
                        has_cand = True
                        cand_x = cur_x
                        cand_y = cur_y
                        cand_val = pos
                        break
                    last = pos
                if ok:
                    break
                cur_x += cle[i] - 1 - last
                last = cle[i] - 1
        if not ok:
            ns = ns - ranks[new_val] + ranks[old_val]
            cur_hash ^= hashes[new_val] ^ hashes[old_val]
            csum[oc] += ranks[old_val]
            csum[nc] -= ranks[new_val]
            # erase new value, reinsert old value at its former slot
            for t in range(ins, k - 1):
                sample[t] = sample[t + 1]
            for c in range(nc + 1, n_chunks):
                off[c] -= 1
            back = off[oc] + old_in
            for t in range(k - 1, back, -1):
                sample[t] = sample[t - 1]
            sample[back] = old_val
            for c in range(oc + 1, n_chunks):
                off[c] += 1
            if has_cand:
                if new_val == cand_val:
                    has_cand = False
            if has_cand:
                if old_val < cand_val:
                    cand_x -= 1
                    cand_y += ranks[old_val]
                if new_val < cand_val:
                    cand_x += 1
                    cand_y -= ranks[new_val]
        else:
            moves += 1
    return moves


@njit(cache=False)
def _grow(a, rows):
    out = np.zeros((rows, a.shape[1]), dtype=a.dtype)
    out[:a.shape[0]] = a
    return out


@njit(cache=False)
def _es_ruler_extend(ranks, sample_size, k, es, seed, eps, log_eps, step_logs, kind, moves_scale):
    n = ranks.shape[0]
    d = n - k
    n_s = sample_size
    st = mt_new(seed)
    hashes = np.empty(n, dtype=np.int64)
    for i in range(n):
        hashes[i] = mt_next(st)
    samples = np.empty((n_s, k), dtype=np.int64)
    for s in range(n_s):
        samples[s] = np.sort(combination(0, n - 1, k, st, kind))
    cap = 64
    lv_num = np.zeros((cap, n_s), dtype=np.int64)
    lv_ns = np.zeros((cap, n_s), dtype=np.int64)
    lv_hash = np.zeros((cap, n_s), dtype=np.int64)
    lv_pos = np.zeros((cap, n_s), dtype=np.int64)
    lv_start = np.zeros(cap, dtype=np.int64)
    n_lv = _resample_genesets(ranks, d, hashes, samples, lv_num, lv_ns, lv_hash, lv_pos, lv_start, 0, st,
                              kind)
    if n_lv == 0:
        # fgsea 1.40 then reads levels.back() of an empty vector (undefined behaviour).
        raise ValueError('fgsea EsRuler: all initial samples have equal (score, hash)')
    n_chunks = max(1, int(math.sqrt(k)))
    cle = np.zeros(n_chunks, dtype=np.int64)
    cle[n_chunks - 1] = n
    e_int = np.int64(_MAX_NS * es)            # int64_t(getMaxNS() * ES): truncation
    off = np.zeros((n_s, n_chunks + 1), dtype=np.int64)
    csum = np.zeros((n_s, n_chunks), dtype=np.int64)
    tmp = np.empty(n_s, dtype=np.int64)
    adj = 0.0
    while True:
        j = n_lv - 1
        b = lv_start[j] - 1
        b_num, b_ns, b_hash = lv_num[j, b], lv_ns[j, b], lv_hash[j, b]
        if _cmp_es(b_num, b_ns, d, e_int) >= 0:   # loop runs while bound.first < NEED_ES
            break
        adj += step_logs[n_s - lv_start[j] + 1]   # betaMeanLog(highScores.size() + 1, N)
        if eps != 0 and adj < log_eps:
            break
        pos = 0
        for i in range(n_chunks - 1):
            pos += (k + i) // n_chunks
            for jj in range(n_s):
                tmp[jj] = samples[jj, pos]
            cle[i] = np.sort(tmp)[n_s // 2]
        for s in range(n_s):
            for jj in range(n_chunks):
                csum[s, jj] = 0
            cnt = 0
            counts = np.zeros(n_chunks, dtype=np.int64)
            for t in range(k):
                p = samples[s, t]
                while cle[cnt] <= p:
                    cnt += 1
                counts[cnt] += 1
                csum[s, cnt] += ranks[p]
            off[s, 0] = 0
            for jj in range(n_chunks):
                off[s, jj + 1] = off[s, jj] + counts[jj]
        need = int(moves_scale * n_s * k / 2)  # movesScale * sampleSize * pathwaySize / 2
        accepted = 0
        rounds = 0
        while accepted < need:
            for s in range(n_s):
                accepted += _perturbate(ranks, hashes, k, samples[s], off[s], csum[s], cle,
                                        b_num, b_ns, b_hash, st, kind)
            rounds += 1
        for _ in range(rounds):
            for s in range(n_s):
                _perturbate(ranks, hashes, k, samples[s], off[s], csum[s], cle, b_num, b_ns, b_hash, st,
                            kind)
        if n_lv == lv_start.shape[0]:
            cap = 2 * n_lv
            lv_num = _grow(lv_num, cap)
            lv_ns = _grow(lv_ns, cap)
            lv_hash = _grow(lv_hash, cap)
            lv_pos = _grow(lv_pos, cap)
            grown = np.zeros(cap, dtype=np.int64)
            grown[:n_lv] = lv_start
            lv_start = grown
        last = n_lv
        n_lv = _resample_genesets(ranks, d, hashes, samples, lv_num, lv_ns, lv_hash, lv_pos, lv_start,
                                  n_lv, st, kind)
        if n_lv == last:
            break
    return (lv_num[:n_lv].copy(), lv_ns[:n_lv].copy(), lv_pos[:n_lv].copy(), lv_start[:n_lv].copy(),
            lv_hash[:n_lv].copy())


def _beta_mean_log(a, b):
    """fgsea ``betaMeanLog``: digamma(a) - digamma(b + 1)."""
    return float(digamma(float(a)) - digamma(float(b + 1)))


def _var_per_level(k, n):
    """fgsea ``getVarPerLevel``: trigamma(k) - trigamma(n + 1)."""
    return float(polygamma(1, float(k)) - polygamma(1, float(n + 1)))


def es_ruler_extend(ranks, sample_size, k, es, seed, eps, kind=KIND_FGSEA, moves_scale=1.0):
    """EsRuler::extend -> ruler dict (per-level sorted sample scores and split indices).

    ``kind``/``moves_scale``: fgsea 1.40 (``KIND_FGSEA``, 1.0) or enrichit 0.2.7
    (``KIND_STDLIB``, 2.0).
    """
    ranks = np.ascontiguousarray(ranks, dtype=np.int64)
    sample_size = int(sample_size)
    step_logs = np.array([np.nan] + [_beta_mean_log(h, sample_size) for h in range(1, sample_size + 2)])
    log_eps = math.log(eps) if eps > 0 else -math.inf
    num, ns, pos, start, hsh = _es_ruler_extend(ranks, sample_size, int(k), float(es), int(seed), float(eps),
                                           log_eps, step_logs, int(kind), float(moves_scale))
    return dict(num=num, ns=ns, is_positive=pos, start=start, hash=hsh, d=ranks.shape[0] - int(k),
                sample_size=sample_size)


@njit(cache=False)
def _pvalue_counts(num, ns, pos, start, d, e_int, sign):
    """Level walk of EsRuler::getPvalue: (stop level or -1, numerator)."""
    n_lv, n_s = num.shape
    for j in range(n_lv):
        b = start[j] - 1
        if _cmp_es(num[j, b], ns[j, b], d, e_int) >= 0:       # ES <= lvl.bound
            cnt = 0
            cnt_pos = 0
            for i in range(n_s):
                if i >= start[j] or _cmp_es(num[j, i], ns[j, i], d, e_int) >= 0:
                    cnt += 1
                    cnt_pos += pos[j, i]
            return j, (cnt if sign else cnt_pos)
    j = n_lv - 1
    cnt = 0
    cnt_pos = 0
    for i in range(start[j], n_s):
        if _cmp_es(num[j, i], ns[j, i], d, e_int) >= 0:
            cnt += 1
            cnt_pos += pos[j, i]
    return -1, (cnt if sign else cnt_pos)


def es_ruler_pvalue(ruler, es, sign):
    """EsRuler::getPvalue -> (p-value, True, log2err); log2err is NaN when the count is 0."""
    n_s = ruler['sample_size']
    start = ruler['start']
    e_int = int(np.int64(_MAX_NS * float(es)))
    stop, numerator = _pvalue_counts(ruler['num'], ruler['ns'], ruler['is_positive'], start, ruler['d'],
                                     e_int, bool(sign))
    passed = len(start) if stop < 0 else stop
    adj = 0.0
    var = 0.0
    for j in range(passed):
        nhigh = n_s - int(start[j]) + 1
        adj += _beta_mean_log(nhigh, n_s)
        var += _var_per_level(nhigh, n_s)
    denom = n_s if stop >= 0 else n_s - int(start[-1])
    if numerator == 0:
        adj += _beta_mean_log(1, denom)
        return max(0.0, min(1.0, math.exp(adj))), True, math.nan
    adj += _beta_mean_log(numerator, denom)
    var += _var_per_level(numerator, denom)
    return max(0.0, min(1.0, math.exp(adj))), True, math.sqrt(var) / math.log(2)


def fgsea_multilevel_cpp(enrichment_scores, ranks, pathway_size, sample_size, seed, eps, sign):
    """``fgseaMultilevelCpp`` -> (cppMPval, cppIsCpGeHalf, log2err) arrays.

    ``ranks`` must be integer gene weights (fgsea 1.40 rejects non-integer ranks).
    """
    es = np.asarray(enrichment_scores, dtype=np.float64)
    ranks = np.asarray(ranks)
    if not np.issubdtype(ranks.dtype, np.integer):
        if not (np.isfinite(ranks).all() and np.array_equal(ranks, np.round(ranks))):
            raise TypeError('fgseaMultilevelCpp expects an integer ranks vector')
    pos_ranks = np.abs(ranks.astype(np.int64))
    neg_ranks = pos_ranks[::-1].copy()
    k = int(pathway_size)
    rulers = {}
    if es.max() >= 0:
        rulers[True] = es_ruler_extend(pos_ranks, sample_size, k, abs(float(es.max())), seed, float(eps))
    if es.min() < 0:
        rulers[False] = es_ruler_extend(neg_ranks, sample_size, k, abs(float(es.min())), seed, float(eps))
    out = [es_ruler_pvalue(rulers[bool(value >= 0.0)], abs(float(value)), sign) for value in es]
    return (np.array([o[0] for o in out]), np.array([o[1] for o in out], dtype=bool),
            np.array([o[2] for o in out]))


# ------------------------------------------------- enrichit 0.2.7 gsea_multilevel_cpp
# enrichit (the GSEA engine of clusterProfiler 4.22) adapts fgsea's EsRuler with
# std::mt19937 + std::uniform_int_distribution<int> (KIND_STDLIB), movesScale = 2 and
# the raw eps, and replaces fgseaSimple by per-size-group permutations drawn from one
# generator. SCORE_STD / SCORE_POS / SCORE_NEG follow scoreType.
SCORE_STD = 0
SCORE_POS = 1
SCORE_NEG = 2


@njit(cache=False)
def _fdiv(a, b):
    """IEEE a / b (numba's Python error model raises on division by zero)."""
    if b == 0.0:
        if a == 0.0 or a != a:
            return np.nan
        return np.inf if a > 0 else -np.inf
    return a / b


@njit(cache=False)
def _signed_es(ranks, p, d):
    """enrichit ``calcSignedES`` then ``score_t::getDouble``: (esPos, esNeg).

    All scores of one sample share NS and diff, so ``score_t::Compare`` has the sign
    of NS * (num1 - num2) with num = coef_NS * diff - coef_const * NS (zero when NS = 0).
    """
    ns = 0
    for pos in p:
        ns += ranks[pos]
    cur_ns = 0
    cur_c = 0
    max_ns = 0
    max_c = 0
    max_num = 0
    min_ns = 0
    min_c = 0
    min_num = 0
    last = -1
    for pos in p:
        cur_c += pos - last - 1
        num = cur_ns * d - cur_c * ns
        if ns > 0 and num < min_num:
            min_num = num
            min_ns = cur_ns
            min_c = cur_c
        cur_ns += ranks[pos]
        num = cur_ns * d - cur_c * ns
        if ns > 0 and num > max_num:
            max_num = num
            max_ns = cur_ns
            max_c = cur_c
        last = pos
    fns = float(ns)
    fd = float(d)
    es_pos = _fdiv(1.0 * max_ns, fns) - _fdiv(1.0 * max_c, fd)
    es_neg = _fdiv(1.0 * min_ns, fns) - _fdiv(1.0 * min_c, fd)
    return es_pos, es_neg


@njit(cache=False)
def _pick_es(es_pos, es_neg, score_type):
    if score_type == 0:
        return es_pos if abs(es_pos) >= abs(es_neg) else es_neg
    if score_type == 1:
        return es_pos
    return es_neg


@njit(cache=False)
def _group_permutations(ranks, k, n_perm, st, score_type, es):
    """One size group of enrichit's simple stage (shared generator ``st``)."""
    n = ranks.shape[0]
    d = n - k
    m = es.shape[0]
    n_ge_es = np.zeros(m, dtype=np.int64)
    n_le_es = np.zeros(m, dtype=np.int64)
    n_ge_zero = 0
    n_le_zero = 0
    sum_pos = 0.0
    sum_neg = 0.0
    for _ in range(n_perm):
        sample = np.sort(combination(0, n - 1, k, st, 1))
        es_pos, es_neg = _signed_es(ranks, sample, d)
        rand_es = _pick_es(es_pos, es_neg, score_type)
        if rand_es >= 0:
            n_ge_zero += 1
            sum_pos += rand_es
        else:
            n_le_zero += 1
            sum_neg += rand_es
        for j in range(m):
            if rand_es >= es[j]:
                n_ge_es[j] += 1
            if rand_es <= es[j]:
                n_le_es[j] += 1
    return n_ge_zero, n_le_zero, sum_pos, sum_neg, n_ge_es, n_le_es


def enrichit_signed_es(ranks, sample):
    """(esPos, esNeg) of enrichit ``calcSignedES`` for sorted 0-based positions."""
    ranks = np.ascontiguousarray(ranks, dtype=np.int64)
    sample = np.ascontiguousarray(sample, dtype=np.int64)
    return _signed_es(ranks, sample, ranks.shape[0] - sample.shape[0])


def _enrichit_multilevel_error(pval, sample_size):
    """enrichit ``calcMultilevelError`` ((sampleSize + 1) / 2.0 in double)."""
    if math.isnan(pval) or pval <= 0:
        return math.nan
    term1 = math.floor(-math.log2(pval) + 1)
    term2 = float(polygamma(1, (sample_size + 1) / 2.0) - polygamma(1, sample_size + 1.0))
    return math.sqrt(term1 * term2) / math.log(2.0)


def _enrichit_simple_error(n_more, n_perm):
    """enrichit ``calcSimpleError`` (qbeta borders of the crude estimator)."""
    from scipy.special import betaincinv
    crude = math.log2((n_more + 1) / (n_perm + 1))
    left = -math.inf
    right = 0.0
    if n_more > 0:
        left = math.log2(float(betaincinv(float(n_more), float(n_perm - n_more + 1), 0.025)))
    if n_more < n_perm:
        right = math.log2(float(betaincinv(float(n_more + 1), float(n_perm - n_more), 0.975)))
    return 0.5 * max(crude - left, right - crude)


def _enrichit_simple_log2err(n_more, n_perm):
    return math.sqrt(float(polygamma(1, n_more + 1.0) - polygamma(1, n_perm + 1.0))) / math.log(2.0)


def enrichit_gsea_multilevel_cpp(ranks, gene_sets, sample_size, seed, eps, n_perm_simple=1000,
                                 score_type=SCORE_STD):
    """``enrichit:::gsea_multilevel_cpp`` (enrichit 0.2.7).

    ``ranks`` are the scaled integer gene weights in ranked order (``llround`` is
    applied as in C++); ``gene_sets`` is a sequence of 0-based gene positions per set,
    in output order. Returns arrays (enrichmentScore, NES, pvalue, setSize, log2err).
    """
    ranks = np.asarray(ranks, dtype=np.float64)
    pos_ranks = np.ascontiguousarray(np.floor(np.abs(ranks) + 0.5) * np.sign(ranks), dtype=np.int64)
    neg_ranks = pos_ranks[::-1].copy()
    if not eps >= 0.0:
        eps = 0.0
    eps = min(float(eps), 1.0)
    sample_size = int(sample_size)
    n_perm_simple = int(n_perm_simple)
    n_sets = len(gene_sets)
    es_out = np.zeros(n_sets)
    nes_out = np.full(n_sets, np.nan)
    p_out = np.full(n_sets, np.nan)
    size_out = np.zeros(n_sets, dtype=np.int64)
    err_out = np.full(n_sets, np.nan)
    groups = {}
    for i, members in enumerate(gene_sets):
        sample = np.sort(np.asarray(members, dtype=np.int64))
        if sample.size == 0:
            continue
        es_pos, es_neg = _signed_es(pos_ranks, sample, pos_ranks.shape[0] - sample.size)
        groups.setdefault(int(sample.size), []).append((i, _pick_es(es_pos, es_neg, score_type)))
    st = mt_new(int(seed) & 0xFFFFFFFF)
    for size in sorted(groups):
        members = groups[size]
        index = np.array([m[0] for m in members], dtype=np.int64)
        es = np.array([m[1] for m in members], dtype=np.float64)
        n_ge0, n_le0, sum_pos, sum_neg, n_ge, n_le = _group_permutations(
            pos_ranks, size, n_perm_simple, st, int(score_type), es)
        mean_pos = sum_pos / n_ge0 if n_ge0 > 0 else math.nan
        mean_neg = sum_neg / n_le0 if n_le0 > 0 else math.nan
        candidates = []
        for j, (idx, value) in enumerate(zip(index, es)):
            es_out[idx] = value
            size_out[idx] = size
            nes = pval = math.nan
            if score_type == SCORE_STD:
                if (value > 0 and n_ge0 > 0 and mean_pos != 0) or \
                        (value <= 0 and n_le0 > 0 and mean_neg != 0):
                    nes = value / (mean_pos if value > 0 else abs(mean_neg))
                    pval = min((1.0 + n_le[j]) / (1.0 + n_le0), (1.0 + n_ge[j]) / (1.0 + n_ge0))
                n_more = int(n_ge[j] if value > 0 else n_le[j])
                mode = float(n_ge0 if value >= 0 else n_le0)
            elif score_type == SCORE_POS:
                if value >= 0 and n_ge0 > 0 and mean_pos != 0:
                    nes = value / mean_pos
                    pval = (1.0 + n_ge[j]) / (1.0 + n_ge0)
                n_more = int(n_ge[j])
                mode = float(n_ge0)
            else:
                if value <= 0 and n_le0 > 0 and mean_neg != 0:
                    nes = value / abs(mean_neg)
                    pval = (1.0 + n_le[j]) / (1.0 + n_le0)
                n_more = int(n_le[j])
                mode = float(n_le0)
            nes_out[idx] = nes
            mode_rate = mode / n_perm_simple if n_perm_simple > 0 else 0.0
            if not math.isfinite(pval) or mode_rate < 0.01:
                pval = math.nan
                nes_out[idx] = math.nan
            else:
                simple_error = _enrichit_simple_error(n_more, n_perm_simple)
                mult_error = _enrichit_multilevel_error((n_more + 1) / (n_perm_simple + 1), sample_size)
                denom = (mode + 1) / (n_perm_simple + 1)
                if mult_error < simple_error:
                    candidates.append((idx, value, denom))
                else:
                    err_out[idx] = _enrichit_simple_log2err(n_more, n_perm_simple)
            p_out[idx] = pval
        if not candidates:
            continue
        max_es = -1.0
        min_es = 1.0
        for _, value, _ in candidates:
            max_es = max(max_es, value) if value == value else max_es
            min_es = min(min_es, value) if value == value else min_es
        rulers = {}
        if max_es >= 0:
            rulers[True] = es_ruler_extend(pos_ranks, sample_size, size, abs(max_es), seed, eps,
                                           kind=KIND_STDLIB, moves_scale=2.0)
        if min_es < 0:
            rulers[False] = es_ruler_extend(neg_ranks, sample_size, size, abs(min_es), seed, eps,
                                            kind=KIND_STDLIB, moves_scale=2.0)
        sign = score_type != SCORE_STD
        for idx, value, denom in candidates:
            cpp_p, half, _ = es_ruler_pvalue(rulers[bool(value >= 0)], abs(value), sign)
            final = cpp_p / denom
            final = final if final < 1.0 else 1.0          # std::min(1.0, x)
            p_out[idx] = final
            err_out[idx] = _enrichit_multilevel_error(final, sample_size) if half else math.nan
            if not math.isnan(final) and final < eps:
                p_out[idx] = eps
                err_out[idx] = math.nan
    return es_out, nes_out, p_out, size_out, err_out
