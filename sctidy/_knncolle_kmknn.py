"""BiocNeighbors 2.8.0 ``KmknnParam()`` search: knncolle_kmknn + CppKmeans, ported.

R's default fastMNN neighbour search (``BNPARAM = KmknnParam()``) reaches the
assorthead 1.8.0 headers (MIT; licenses/batchelor/LICENSE-knncolle_kmknn,
LICENSE-kmeans, LICENSE-aarand, LICENSE-knncolle):

* knncolle_kmknn v0.2.1 ``Kmknn.hpp``: ``KmknnBuilder`` with default
  ``KmknnOptions`` (``power = 0.5``: ``ceil(n ** 0.5)`` centres;
  ``InitializeKmeanspp`` and ``RefineHartiganWong`` with default options),
  ``KmknnPrebuilt`` (clusters reordered by centre, members sorted by
  (distance to centroid, observation)) and ``KmknnSearcher::search`` for a
  query vector (centres visited by increasing (distance, centre), triangle-
  inequality pruning, ``knncolle::NeighborQueue``);
* kmeans v4.0.7: ``compute``, ``InitializeKmeanspp`` (``std::mt19937_64``
  seeded 6523, ``aarand::standard_uniform``), ``RefineHartiganWong``
  (max_iterations 10, max_quick_transfer_iterations 50, no quit on
  quick-transfer failure), ``QuickSearch`` (vantage-point tree for the two
  closest centres; ``std::nth_element`` of libstdc++ 16.2.0, the compiler of
  the installed BiocNeighbors), ``compute_centroid(s)``, ``is_edge_case`` /
  ``process_edge_case``, ``remove_unused_centers``;
* knncolle v3.1.2: ``EuclideanDistance`` (sequential sum of squared
  differences, ``sqrt`` to normalize), ``NeighborQueue`` (max-heap of
  (raw distance, reordered position); equal distances keep the lower
  position), ``cap_k_query``.

The installed ``BiocNeighbors.so`` instantiates only ``InitializeKmeanspp`` /
``RefineHartiganWong`` for ``<int, double, int, double, SimpleMatrix>`` (no
other initialiser or refiner is linked), all double precision, built by gcc
16.2.0 with ``-O2 -march=nocona`` (no FMA, no reassociation). The arithmetic
below keeps the C++ operation order; inner loops run in numba (plain Python
gives identical results). Neighbours tied at exactly equal distance are
ordered by their position in the KMKNN index, i.e. by k-means cluster, then
distance to the centroid, then input order.
"""
import math

import numpy as np

from sctidy._mt19937_64 import MT19937_64, standard_uniform

try:  # numba ships with scanpy; plain Python is a slow but identical fallback
    from numba import njit
except ImportError:  # pragma: no cover
    def njit(*args, **kwargs):
        if args and callable(args[0]):
            return args[0]
        return lambda f: f

KMEANSPP_SEED = 6523            # kmeans::InitializeKmeansppOptions::seed
HW_MAX_ITERATIONS = 10          # kmeans::RefineHartiganWongOptions
HW_MAX_QUICK_ITERATIONS = 50
KMKNN_POWER = 0.5               # knncolle_kmknn::KmknnOptions::power
_INT_MAX = 2147483647           # std::numeric_limits<int>::max()
_DBL_MAX = np.finfo(np.float64).max
_BIG = 1e30                     # RefineHartiganWong_internal::big_number


# ------------------------------------------------------------------ libstdc++ 16.2 nth_element
# Operates on a Python list of (float, int) tuples; tuple '<' equals std::pair '<'.

def _move_median_to_first(a, result, x, y, z):
    if a[x] < a[y]:
        if a[y] < a[z]:
            a[result], a[y] = a[y], a[result]
        elif a[x] < a[z]:
            a[result], a[z] = a[z], a[result]
        else:
            a[result], a[x] = a[x], a[result]
    elif a[x] < a[z]:
        a[result], a[x] = a[x], a[result]
    elif a[y] < a[z]:
        a[result], a[z] = a[z], a[result]
    else:
        a[result], a[y] = a[y], a[result]


def _unguarded_partition(a, first, last, pivot):
    while True:
        while a[first] < a[pivot]:
            first += 1
        last -= 1
        while a[pivot] < a[last]:
            last -= 1
        if not first < last:
            return first
        a[first], a[last] = a[last], a[first]
        first += 1


def _unguarded_partition_pivot(a, first, last):
    mid = first + (last - first) // 2
    _move_median_to_first(a, first, first + 1, mid, last - 1)
    return _unguarded_partition(a, first + 1, last, first)


def _push_heap(a, first, hole, top, value):
    parent = (hole - 1) // 2 if hole > 0 else 0
    while hole > top and a[first + parent] < value:
        a[first + hole] = a[first + parent]
        hole = parent
        parent = (hole - 1) // 2 if hole > 0 else 0
    a[first + hole] = value


def _adjust_heap(a, first, hole, length, value):
    top = hole
    second = hole
    while second < (length - 1) // 2:
        second = 2 * (second + 1)
        if a[first + second] < a[first + second - 1]:
            second -= 1
        a[first + hole] = a[first + second]
        hole = second
    if (length & 1) == 0 and second == (length - 2) // 2:
        second = 2 * (second + 1)
        a[first + hole] = a[first + second - 1]
        hole = second - 1
    _push_heap(a, first, hole, top, value)


def _make_heap(a, first, last):
    length = last - first
    if length < 2:
        return
    parent = (length - 2) // 2
    while True:
        _adjust_heap(a, first, parent, length, a[first + parent])
        if parent == 0:
            return
        parent -= 1


def _heap_select(a, first, middle, last):
    _make_heap(a, first, middle)
    for i in range(middle, last):
        if a[i] < a[first]:
            value = a[i]                     # __pop_heap(first, middle, i)
            a[i] = a[first]
            _adjust_heap(a, first, 0, middle - first, value)


def _insertion_sort(a, first, last):
    if first == last:
        return
    for i in range(first + 1, last):
        if a[i] < a[first]:
            value = a[i]
            a[first + 1:i + 1] = a[first:i]
            a[first] = value
        else:
            value = a[i]
            pos, nxt = i, i - 1
            while value < a[nxt]:
                a[pos] = a[nxt]
                pos, nxt = nxt, nxt - 1
            a[pos] = value


def nth_element(a, first, nth, last):
    """``std::nth_element(a + first, a + nth, a + last)`` (libstdc++ introselect)."""
    if first == last or nth == last:
        return
    depth = 2 * ((last - first).bit_length() - 1)
    while last - first > 3:
        if depth == 0:
            _heap_select(a, first, nth + 1, last)
            a[first], a[nth] = a[nth], a[first]
            return
        depth -= 1
        cut = _unguarded_partition_pivot(a, first, last)
        if cut <= nth:
            first = cut
        else:
            last = cut
    _insertion_sort(a, first, last)


# ------------------------------------------------------------------ kmeans::internal::QuickSearch

def _sq(x, y):
    out = 0.
    for d in range(len(x)):
        delta = x[d] - y[d]
        out += delta * delta
    return out


def quick_search_tree(coords):
    """``QuickSearch(ndim, npts).reset(coords)``: vantage-point tree over the
    centre rows of ``coords``. Returns node arrays (radius, index, left, right)
    and the centre coordinates in node order."""
    npts, ndim = coords.shape
    rng = MT19937_64((1234567890 * npts + ndim) & ((1 << 64) - 1))
    rows = [coords[i].tolist() for i in range(npts)]
    items = [(0., i) for i in range(npts)]
    radius, index, left, right = [], [], [], []
    history = []
    lower, upper = 0, npts
    while True:
        node = len(radius)
        radius.append(0.)
        index.append(0)
        left.append(0)
        right.append(0)
        gap = upper - lower
        if gap == 1:
            index[node] = items[lower][1]
            if not history:
                break
            parent, lower, upper = history.pop()
            right[parent] = len(radius)
            continue
        vp = rng() % gap + lower
        items[lower], items[vp] = items[vp], items[lower]
        vantage = items[lower][1]
        index[node] = vantage
        vrow = rows[vantage]
        for i in range(lower + 1, upper):
            items[i] = (_sq(vrow, rows[items[i][1]]), items[i][1])
        if gap > 2:
            median = lower + 1 + (gap - 1) // 2
            nth_element(items, lower + 1, median, upper)
            radius[node] = math.sqrt(items[median][0])
            history.append((node, median, upper))
            left[node] = len(radius)
            lower, upper = lower + 1, median
        else:
            median = lower + 1
            radius[node] = math.sqrt(items[median][0])
            right[node] = len(radius)
            lower = median
    index = np.array(index, dtype=np.int64)
    return (np.array(radius), index, np.array(left, dtype=np.int64), np.array(right, dtype=np.int64),
            np.ascontiguousarray(coords[index]))


@njit(cache=False)
def _find2_all(data, radius, index, left, right, node_data, best, second):
    """``QuickSearch::find2`` for every observation (``find_closest_two_centers``)."""
    nobs, ndim = data.shape
    nnodes = len(radius)
    hist_flag = np.zeros(nnodes + 1, dtype=np.bool_)
    hist_off = np.zeros(nnodes + 1, dtype=np.int64)
    for obs in range(nobs):
        hlen = 0
        cur = 0
        max_dist = _DBL_MAX
        c_d, c_i = _DBL_MAX, _INT_MAX
        s_d, s_i = _DBL_MAX, _INT_MAX
        while True:
            raw = 0.
            for d in range(ndim):
                delta = node_data[cur, d] - data[obs, d]
                raw += delta * delta
            dist = math.sqrt(raw)
            if dist <= max_dist:
                idx = index[cur]
                if dist < c_d or (dist == c_d and idx < c_i):
                    s_d, s_i = c_d, c_i
                    c_d, c_i = dist, idx
                    max_dist = s_d
                else:
                    if dist < s_d or (dist == s_d and idx < s_i):
                        s_d, s_i = dist, idx
                    max_dist = dist
            moved = False
            if dist < radius[cur]:
                can_left = left[cur] != 0
                can_right = right[cur] != 0 and dist + max_dist >= radius[cur]
                if can_left:
                    if can_right:
                        hist_flag[hlen] = False
                        hist_off[hlen] = cur
                        hlen += 1
                    cur = left[cur]
                    moved = True
                elif can_right:
                    cur = right[cur]
                    moved = True
            else:
                can_right = right[cur] != 0
                can_left = left[cur] != 0 and dist - max_dist <= radius[cur]
                if can_right:
                    if can_left:
                        hist_flag[hlen] = True
                        hist_off[hlen] = cur
                        hlen += 1
                    cur = right[cur]
                    moved = True
            if moved:
                continue
            if hlen == 0:
                break
            hlen -= 1
            if not hist_flag[hlen]:
                cur = right[hist_off[hlen]]
            else:
                cur = left[hist_off[hlen]]
        best[obs] = c_i
        second[obs] = s_i


# ------------------------------------------------------------------ kmeans++ initialisation

@njit(cache=False)
def _kmeanspp_update(data, last, mindist, first_round):
    nobs, ndim = data.shape
    for obs in range(nobs):
        if mindist[obs] == 0:
            continue
        r2 = 0.
        for d in range(ndim):
            delta = data[obs, d] - data[last, d]
            r2 += delta * delta
        if first_round or r2 < mindist[obs]:
            mindist[obs] = r2


def initialize_kmeanspp(data, ncenters, seed=KMEANSPP_SEED):
    """``InitializeKmeanspp_internal::run_kmeanspp``: chosen observation indices
    (fewer than ``ncenters`` when only duplicates remain)."""
    nobs = data.shape[0]
    if not nobs:
        return []
    mindist = np.ones(nobs)
    eng = MT19937_64(seed)
    sofar = []
    for cen in range(ncenters):
        if sofar:
            _kmeanspp_update(data, sofar[-1], mindist, cen == 1)
        cumulative = np.cumsum(mindist)               # sequential, as the C++ loop
        total = cumulative[-1]
        if total == 0:
            break
        while True:
            sampled = total * standard_uniform(eng)
            chosen = int(np.searchsorted(cumulative, sampled, side='left'))   # std::lower_bound
            if chosen != nobs and mindist[chosen] != 0:
                break
        mindist[chosen] = 0
        sofar.append(chosen)
    return sofar


# ------------------------------------------------------------------ Hartigan-Wong

@njit(cache=False)
def _compute_centroids(data, ncenters, centers, clusters, sizes):
    nobs, ndim = data.shape
    for c in range(ncenters):
        for d in range(ndim):
            centers[c, d] = 0.
    for obs in range(nobs):
        c = clusters[obs]
        for d in range(ndim):
            centers[c, d] += data[obs, d]
    for c in range(ncenters):
        s = sizes[c]
        if s:
            for d in range(ndim):
                centers[c, d] /= s


@njit(cache=False)
def _sqdist_cluster(data, obs, centers, c):
    out = 0.
    for d in range(data.shape[1]):
        delta = data[obs, d] - centers[c, d]
        out += delta * delta
    return out


@njit(cache=False)
def _changed_after(h_iter, h_obs, c, it, obs):
    if h_iter[c] == it:
        return h_obs[c] > obs
    return h_iter[c] > it


@njit(cache=False)
def _changed_after_or_at(h_iter, h_obs, c, it, obs):
    if h_iter[c] == it:
        return h_obs[c] >= obs
    return h_iter[c] > it


@njit(cache=False)
def _transfer_point(data, obs, l1, l2, centers, clusters, sizes, gain, loss, best_dest):
    al1 = float(sizes[l1])
    alw = al1 - 1
    al2 = float(sizes[l2])
    alt = al2 + 1
    for d in range(data.shape[1]):
        oval = data[obs, d]
        centers[l1, d] = (centers[l1, d] * al1 - oval) / alw
        centers[l2, d] = (centers[l2, d] * al2 + oval) / alt
    sizes[l1] -= 1
    sizes[l2] += 1
    gain[l1] = alw / al1
    loss[l1] = alw / (alw - 1) if alw > 1 else _BIG
    loss[l2] = alt / al2
    gain[l2] = alt / (alt + 1)
    clusters[obs] = l2
    best_dest[obs] = l1


@njit(cache=False)
def _optimal_transfer(data, ncenters, centers, clusters, sizes, gain, loss, best_dest, wcss_loss,
                      h_iter, h_obs, steps, all_live):
    nobs = data.shape[0]
    for obs in range(nobs):
        steps[0] += 1
        l1 = clusters[obs]
        if sizes[l1] != 1:
            wl = _sqdist_cluster(data, obs, centers, l1) * loss[l1]
            wcss_loss[obs] = wl
            l2 = best_dest[obs]
            original_l2 = l2
            wg = _sqdist_cluster(data, obs, centers, l2) * gain[l2]
            if all_live or _changed_after(h_iter, h_obs, l1, -2, obs):
                for cen in range(ncenters):
                    if cen != l1 and cen != original_l2:
                        cand = _sqdist_cluster(data, obs, centers, cen) * gain[cen]
                        if cand < wg:
                            wg = cand
                            l2 = cen
            else:
                for cen in range(ncenters):
                    if cen != l1 and cen != original_l2 and _changed_after(h_iter, h_obs, cen, -2, obs):
                        cand = _sqdist_cluster(data, obs, centers, cen) * gain[cen]
                        if cand < wg:
                            wg = cand
                            l2 = cen
            if wg >= wl:
                best_dest[obs] = l2
            else:
                steps[0] = 0
                h_obs[l1] = obs
                h_iter[l1] = -1
                h_obs[l2] = obs
                h_iter[l2] = -1
                _transfer_point(data, obs, l1, l2, centers, clusters, sizes, gain, loss, best_dest)
        if steps[0] == nobs:
            return True
    return False


@njit(cache=False)
def _quick_transfer(data, centers, clusters, sizes, gain, loss, best_dest, wcss_loss, h_iter, h_obs,
                    quick_iterations):
    nobs = data.shape[0]
    had_transfer = False
    steps = 0
    for it in range(quick_iterations):
        prev_it = it - 1
        for obs in range(nobs):
            steps += 1
            l1 = clusters[obs]
            if sizes[l1] != 1:
                if _changed_after_or_at(h_iter, h_obs, l1, prev_it, obs):
                    wcss_loss[obs] = _sqdist_cluster(data, obs, centers, l1) * loss[l1]
                l2 = best_dest[obs]
                if _changed_after(h_iter, h_obs, l1, prev_it, obs) or _changed_after(h_iter, h_obs, l2, prev_it, obs):
                    wg = _sqdist_cluster(data, obs, centers, l2) * gain[l2]
                    if wg < wcss_loss[obs]:
                        had_transfer = True
                        steps = 0
                        h_iter[l1] = it
                        h_obs[l1] = obs
                        h_iter[l2] = it
                        h_obs[l2] = obs
                        _transfer_point(data, obs, l1, l2, centers, clusters, sizes, gain, loss, best_dest)
            if steps == nobs:
                return had_transfer, False
    return had_transfer, True


@njit(cache=False)
def _hartigan_wong_loop(data, ncenters, centers, clusters, best_dest, max_iterations, max_quick):
    nobs = data.shape[0]
    sizes = np.zeros(ncenters, dtype=np.int64)
    for obs in range(nobs):
        sizes[clusters[obs]] += 1
    _compute_centroids(data, ncenters, centers, clusters, sizes)
    gain = np.empty(ncenters)
    loss = np.empty(ncenters)
    for cen in range(ncenters):
        num = float(sizes[cen])
        gain[cen] = num / (num + 1)
        loss[cen] = num / (num - 1) if num > 1 else _BIG
    wcss_loss = np.zeros(nobs)
    h_iter = np.full(ncenters, -3, dtype=np.int64)
    h_obs = np.zeros(ncenters, dtype=np.int64)
    steps = np.zeros(1, dtype=np.int64)
    it = 0
    while it < max_iterations:
        finished = _optimal_transfer(data, ncenters, centers, clusters, sizes, gain, loss, best_dest,
                                     wcss_loss, h_iter, h_obs, steps, it == 0)
        if finished:
            break
        had, hit_limit = _quick_transfer(data, centers, clusters, sizes, gain, loss, best_dest, wcss_loss,
                                         h_iter, h_obs, max_quick)
        _compute_centroids(data, ncenters, centers, clusters, sizes)
        if not hit_limit and ncenters == 2:
            break
        if had:
            steps[0] = 0
        for c in range(ncenters):                       # UpdateHistory::reset(nobs)
            if h_iter[c] > -1:
                h_obs[c] = nobs
                h_iter[c] = -2
            elif h_iter[c] == -1:
                h_iter[c] = -2
            else:
                h_iter[c] = -3
        it += 1
    if it == max_iterations:
        ifault = 2
    else:
        it += 1
        ifault = 0
    return sizes, it, ifault


def refine_hartigan_wong(data, ncenters, centers, clusters):
    """``RefineHartiganWong::run`` (default options); ``centers`` (first
    ``ncenters`` rows) and ``clusters`` are updated in place. Returns
    (sizes, iterations, status)."""
    nobs = data.shape[0]
    if ncenters <= 1 or ncenters >= nobs:                # is_edge_case -> process_edge_case
        if ncenters == 1:
            clusters[:] = 0
            acc = np.zeros(data.shape[1])
            for row in data:                             # compute_centroid: sequential sum
                acc += row
            centers[0] = acc / nobs
            return np.array([nobs], dtype=np.int64), 0, 0
        if ncenters >= nobs and ncenters > 1:
            clusters[:] = np.arange(nobs)
            sizes = np.zeros(ncenters, dtype=np.int64)
            sizes[:nobs] = 1
            centers[:nobs] = data
            return sizes, 0, 0
        return np.zeros(0, dtype=np.int64), 0, 0
    radius, index, left, right, node_data = quick_search_tree(centers[:ncenters])
    best_dest = np.empty(nobs, dtype=np.int64)
    _find2_all(data, radius, index, left, right, node_data, clusters, best_dest)
    sizes, iterations, status = _hartigan_wong_loop(data, ncenters, centers, clusters, best_dest,
                                                    HW_MAX_ITERATIONS, HW_MAX_QUICK_ITERATIONS)
    return sizes, iterations, status


def kmeans_compute(data, ncenters, seed=KMEANSPP_SEED):
    """``kmeans::compute(data, InitializeKmeanspp, RefineHartiganWong, ncenters)``
    followed by ``remove_unused_centers``. Returns (centers, clusters, sizes)."""
    nobs, ndim = data.shape
    centers = np.zeros((ncenters, ndim))
    clusters = np.zeros(nobs, dtype=np.int64)
    chosen = initialize_kmeanspp(data, ncenters, seed)
    actual = len(chosen)
    if actual:
        centers[:actual] = data[chosen]                  # copy_into_array
    sizes, _, _ = refine_hartigan_wong(data, actual, centers, clusters)
    full = np.zeros(ncenters, dtype=np.int64)
    full[:len(sizes)] = sizes[:ncenters]
    used = np.flatnonzero(full > 0)
    if len(used) < ncenters:
        remap = np.zeros(ncenters, dtype=np.int64)
        remap[used] = np.arange(len(used))
        centers = centers[used]
        full = full[used]
        clusters = remap[clusters]
    return np.ascontiguousarray(centers), clusters, full


# ------------------------------------------------------------------ KMKNN index and search

def _row_raw(a, b):
    """EuclideanDistance::raw row-wise (sequential over dimensions)."""
    out = np.zeros(len(a))
    for d in range(a.shape[1]):
        delta = a[:, d] - b[:, d]
        out += delta * delta
    return out


class KmknnIndex:
    """``KmknnPrebuilt`` built from the rows of ``data`` (Euclidean)."""
    __slots__ = ('data', 'centers', 'sizes', 'offsets', 'observation_id', 'new_location',
                 'dist_to_centroid', 'clusters')

    def __init__(self, data):
        data = np.ascontiguousarray(data, dtype=np.float64)
        nobs = data.shape[0]
        ncenters = int(math.ceil(math.pow(nobs, KMKNN_POWER)))
        centers, clusters, sizes = kmeans_compute(data, ncenters)
        offsets = np.zeros(len(sizes), dtype=np.int64)
        offsets[1:] = np.cumsum(sizes)[:-1]
        dist = np.sqrt(_row_raw(data, centers[clusters]))
        order = np.lexsort((np.arange(nobs), dist, clusters))   # per cluster by (distance, observation)
        self.data = np.ascontiguousarray(data[order])
        self.centers = centers
        self.sizes = sizes
        self.offsets = offsets
        self.observation_id = order.astype(np.int64)
        self.new_location = np.empty(nobs, dtype=np.int64)
        self.new_location[order] = np.arange(nobs)
        self.dist_to_centroid = np.ascontiguousarray(dist[order])
        self.clusters = clusters

    def query(self, query, k):
        """``KmknnSearcher::search(query, k)`` for each query row (k <= n):
        neighbour indices (input order of ``data``) and raw squared distances,
        ascending by (distance, index position)."""
        query = np.ascontiguousarray(query, dtype=np.float64)
        nq = query.shape[0]
        index = np.empty((nq, k), dtype=np.int64)
        raw = np.empty((nq, k))
        _kmknn_search(self.data, self.centers, self.sizes, self.offsets, self.dist_to_centroid,
                      query, k, index, raw)
        return self.observation_id[index], raw

    def find(self, k):
        """``KmknnSearcher::search(i, k)`` (R ``findKNN``) for every indexed
        observation, ``k < n``: a (k + 1)-search from its own coordinates, then
        ``NeighborQueue::report(..., self)`` drops the observation itself or, if
        it is absent (more than k + 1 exact duplicates), the furthest result."""
        nobs = self.data.shape[0]
        index, raw = self.query(self.data[self.new_location], k + 1)
        hit = index == np.arange(nobs)[:, None]
        drop = np.where(hit.any(axis=1), hit.argmax(axis=1), k)
        keep = np.arange(k + 1)[None, :] != drop[:, None]
        return index[keep].reshape(nobs, k), raw[keep].reshape(nobs, k)


@njit(cache=False)
def _lower_bound(arr, first, last, value):
    while first < last:
        mid = first + (last - first) // 2
        if arr[mid] < value:
            first = mid + 1
        else:
            last = mid
    return first


@njit(cache=False)
def _upper_bound(arr, first, last, value):
    while first < last:
        mid = first + (last - first) // 2
        if not value < arr[mid]:
            first = mid + 1
        else:
            last = mid
    return first


@njit(cache=False)
def _heap_greater(hd, hs, i, j):
    return hd[i] > hd[j] or (hd[i] == hd[j] and hs[i] > hs[j])


@njit(cache=False)
def _heap_sift_up(hd, hs, pos):
    while pos > 0:
        parent = (pos - 1) // 2
        if _heap_greater(hd, hs, pos, parent):
            hd[pos], hd[parent] = hd[parent], hd[pos]
            hs[pos], hs[parent] = hs[parent], hs[pos]
            pos = parent
        else:
            break


@njit(cache=False)
def _heap_pop(hd, hs, size):
    """Remove the maximum of a max-heap of ``size`` entries; returns new size."""
    size -= 1
    hd[0] = hd[size]
    hs[0] = hs[size]
    pos = 0
    while True:
        lc = 2 * pos + 1
        if lc >= size:
            break
        big = lc
        rc = lc + 1
        if rc < size and _heap_greater(hd, hs, rc, lc):
            big = rc
        if _heap_greater(hd, hs, big, pos):
            hd[pos], hd[big] = hd[big], hd[pos]
            hs[pos], hs[big] = hs[big], hs[pos]
            pos = big
        else:
            break
    return size


@njit(cache=False)
def _kmknn_search(data, centers, sizes, offsets, d2c, query, k, out_index, out_raw):
    nq, ndim = query.shape
    ncenters = centers.shape[0]
    cdist = np.empty(ncenters)
    hd = np.empty(k + 1)
    hs = np.empty(k + 1, dtype=np.int64)
    for q in range(nq):
        for c in range(ncenters):
            raw = 0.
            for d in range(ndim):
                delta = query[q, d] - centers[c, d]
                raw += delta * delta
            cdist[c] = raw
        order = np.argsort(cdist, kind='mergesort')    # stable: (distance, centre) as std::sort of pairs
        size = 0
        full = False
        threshold_raw = np.inf
        for oc in range(ncenters):
            center = order[oc]
            first = offsets[center]
            last = first + sizes[center]
            if not np.isinf(threshold_raw):
                threshold = math.sqrt(threshold_raw)
                query2center = math.sqrt(cdist[center])
                max_subj2center = d2c[last - 1]
                lower_bd = query2center - threshold
                if max_subj2center < lower_bd:
                    continue
                first = _lower_bound(d2c, first, last, lower_bd)
                upper_bd = query2center + threshold
                if max_subj2center > upper_bd:
                    last = _upper_bound(d2c, first, last, upper_bd)
            for s in range(first, last):
                raw = 0.
                for d in range(ndim):
                    delta = query[q, d] - data[s, d]
                    raw += delta * delta
                if raw <= threshold_raw:
                    hd[size] = raw                       # NeighborQueue::add
                    hs[size] = s
                    _heap_sift_up(hd, hs, size)
                    size += 1
                    if full:
                        size = _heap_pop(hd, hs, size)
                    elif size == k:
                        full = True
                    if full:
                        threshold_raw = hd[0]
        # NeighborQueue::report: ascending (distance, position)
        pos = np.argsort(hs[:size], kind='mergesort')
        sd = hd[:size][pos]
        ss = hs[:size][pos]
        o2 = np.argsort(sd, kind='mergesort')
        for j in range(size):
            out_raw[q, j] = sd[o2[j]]
            out_index[q, j] = ss[o2[j]]


def query_knn(data, query, k):
    """KMKNN ``queryKNN(X = data, query, k)`` with ``k <= nrow(data)``: indices
    into ``data`` and Euclidean distances (``sqrt`` of the raw distance)."""
    index, raw = KmknnIndex(data).query(query, k)
    return index, np.sqrt(raw)
