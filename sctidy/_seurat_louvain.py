"""Port of Seurat's SNN graph and ModularityOptimizer clustering (Seurat 5.x).

Mirrors ``ComputeSNN`` (src/snn.cpp), ``RunModularityClusteringCpp``
(src/RModularityOptimizer.cpp) and the Waltman & van Eck ModularityOptimizer
translation (src/ModularityOptimizer.cpp): Java ``Random`` LCG, node visiting
order, tie rules, reduced networks and ``orderClustersByNNodes``. Floating
point accumulations keep the C++ sequential order so tie comparisons match.
Inner loops are compiled with numba (a hard dependency of scanpy).
"""
import numpy as np
from scipy import sparse

from sctidy._r_stats import r_mean

try:  # numba ships with scanpy; plain Python is a slow but identical fallback
    from numba import njit
except ImportError:  # pragma: no cover
    def njit(*args, **kwargs):
        if args and callable(args[0]):
            return args[0]
        return lambda f: f

_MULT = np.uint64(0x5DEECE66D)
_ADD = np.uint64(0xB)
_MASK48 = np.uint64((1 << 48) - 1)


def java_random_state(seed):
    """Java ``Random.setSeed``: (seed ^ 0x5DEECE66D) & (2**48 - 1); C++ uint64 cast of an int."""
    return np.array([(int(seed) % (1 << 64) ^ 0x5DEECE66D) & ((1 << 48) - 1)], dtype=np.uint64)


@njit(cache=False)
def _next31(state):
    state[0] = (state[0] * _MULT + _ADD) & _MASK48
    return np.int64(state[0] >> np.uint64(17))


@njit(cache=False)
def _next_int(state, n):
    if (n & -n) == n:
        return np.int64((np.uint64(n) * np.uint64(_next31(state))) >> np.uint64(31))
    while True:
        bits = _next31(state)
        val = bits % n
        if bits - val + (n - 1) < 2147483648:   # int32 overflow test of Java/C++
            return val


@njit(cache=False)
def _permutation(n, state):
    perm = np.arange(n, dtype=np.int64)
    for i in range(n):
        j = _next_int(state, n)
        k = perm[i]
        perm[i] = perm[j]
        perm[j] = k
    return perm


@njit(cache=False)
def _local_moving(first, nbr, ew, node_weight, cluster, resolution, state):
    """VOSClusteringTechnique::runLocalMovingAlgorithm; mutates ``cluster``."""
    n = first.shape[0] - 1
    if n == 1:
        return False, 1
    update = False
    cluster_weight = np.zeros(n)
    n_per = np.zeros(n, dtype=np.int64)
    for i in range(n):
        cluster_weight[cluster[i]] += node_weight[i]
        n_per[cluster[i]] += 1
    n_unused = 0
    unused = np.zeros(n, dtype=np.int64)
    for i in range(n):
        if n_per[i] == 0:
            unused[n_unused] = i
            n_unused += 1
    perm = _permutation(n, state)
    ew_per_cluster = np.zeros(n)
    neighboring = np.zeros(max(n - 1, 1), dtype=np.int64)
    n_stable = 0
    i = 0
    while True:
        j = perm[i]
        n_neighboring = 0
        for k in range(first[j], first[j + 1]):
            l = cluster[nbr[k]]
            if ew_per_cluster[l] == 0:
                neighboring[n_neighboring] = l
                n_neighboring += 1
            ew_per_cluster[l] += ew[k]
        cj = cluster[j]
        cluster_weight[cj] -= node_weight[j]
        n_per[cj] -= 1
        if n_per[cj] == 0:
            unused[n_unused] = cj
            n_unused += 1
        best = -1
        max_q = 0.0
        for k in range(n_neighboring):
            l = neighboring[k]
            q = ew_per_cluster[l] - node_weight[j] * cluster_weight[l] * resolution
            if q > max_q or (q == max_q and l < best):
                best = l
                max_q = q
            ew_per_cluster[l] = 0
        if max_q == 0:
            best = unused[n_unused - 1]
            n_unused -= 1
        cluster_weight[best] += node_weight[j]
        n_per[best] += 1
        if best == cluster[j]:
            n_stable += 1
        else:
            cluster[j] = best
            n_stable = 1
            update = True
        i = i + 1 if i < n - 1 else 0
        if n_stable >= n:
            break
    new = np.zeros(n, dtype=np.int64)
    n_clusters = 0
    for i in range(n):
        if n_per[i] > 0:
            new[i] = n_clusters
            n_clusters += 1
    for i in range(n):
        cluster[i] = new[cluster[i]]
    return update, n_clusters


@njit(cache=False)
def _reduced_network(first, nbr, ew, node_weight, self_links, cluster, n_clusters):
    """Network::createReducedNetwork."""
    n = first.shape[0] - 1
    m = nbr.shape[0]
    r_node_weight = np.zeros(n_clusters)
    r_first = np.zeros(n_clusters + 1, dtype=np.int64)
    r_self = self_links
    nbr1 = np.zeros(m, dtype=np.int64)
    ew1 = np.zeros(m)
    nbr2 = np.zeros(max(n_clusters - 1, 1), dtype=np.int64)
    ew2 = np.zeros(n_clusters)
    # getNodesPerCluster: ascending node order within each cluster
    counts = np.zeros(n_clusters, dtype=np.int64)
    for i in range(n):
        counts[cluster[i]] += 1
    start = np.zeros(n_clusters + 1, dtype=np.int64)
    for c in range(n_clusters):
        start[c + 1] = start[c] + counts[c]
    fill = start[:-1].copy()
    order = np.zeros(n, dtype=np.int64)
    for i in range(n):
        order[fill[cluster[i]]] = i
        fill[cluster[i]] += 1
    r_edges = 0
    for i in range(n_clusters):
        j = 0
        for t in range(start[i], start[i + 1]):
            l = order[t]
            r_node_weight[i] += node_weight[l]
            for mm in range(first[l], first[l + 1]):
                c = cluster[nbr[mm]]
                if c != i:
                    if ew2[c] == 0:
                        nbr2[j] = c
                        j += 1
                    ew2[c] += ew[mm]
                else:
                    r_self += ew[mm]
        for k in range(j):
            nbr1[r_edges + k] = nbr2[k]
            ew1[r_edges + k] = ew2[nbr2[k]]
            ew2[nbr2[k]] = 0
        r_edges += j
        r_first[i + 1] = r_edges
    return r_first, nbr1[:r_edges].copy(), ew1[:r_edges].copy(), r_node_weight, r_self


@njit(cache=False)
def _subnetwork(first, nbr, ew, node_weight, cluster, target, nodes, sub_node):
    """Network::createSubnetwork for one cluster (``nodes`` ascending)."""
    k_nodes = nodes.shape[0]
    if k_nodes == 1:
        return (np.zeros(2, dtype=np.int64), np.zeros(0, dtype=np.int64), np.zeros(0),
                np.array([node_weight[nodes[0]]]))
    for i in range(k_nodes):
        sub_node[nodes[i]] = i
    s_first = np.zeros(k_nodes + 1, dtype=np.int64)
    s_nbr = np.zeros(nbr.shape[0], dtype=np.int64)
    s_ew = np.zeros(nbr.shape[0])
    s_w = np.zeros(k_nodes)
    e = 0
    for i in range(k_nodes):
        j = nodes[i]
        s_w[i] = node_weight[j]
        for k in range(first[j], first[j + 1]):
            if cluster[nbr[k]] == target:
                s_nbr[e] = sub_node[nbr[k]]
                s_ew[e] = ew[k]
                e += 1
        s_first[i + 1] = e
    return s_first, s_nbr[:e].copy(), s_ew[:e].copy(), s_w


@njit(cache=False)
def _quality(first, nbr, ew, node_weight, self_links, cluster, n_clusters, resolution):
    """VOSClusteringTechnique::calcQualityFunction (sequential sums)."""
    n = first.shape[0] - 1
    q = 0.0
    for i in range(n):
        j = cluster[i]
        for k in range(first[i], first[i + 1]):
            if cluster[nbr[k]] == j:
                q += ew[k]
    q += self_links
    cw = np.zeros(n_clusters)
    for i in range(n):
        cw[cluster[i]] += node_weight[i]
    for i in range(n_clusters):
        q -= cw[i] * cw[i] * resolution
    total = 0.0
    for k in range(ew.shape[0]):
        total += ew[k]
    q /= 2 * (total / 2.0) + self_links
    return q


@njit(cache=False)
def _node_weights(first, ew):
    n = first.shape[0] - 1
    w = np.zeros(n)
    for i in range(n):
        s = 0.0
        for k in range(first[i], first[i + 1]):
            s += ew[k]
        w[i] = s
    return w


class _Net:
    __slots__ = ('first', 'nbr', 'ew', 'w', 'self_links')

    def __init__(self, first, nbr, ew, w, self_links):
        self.first, self.nbr, self.ew, self.w, self.self_links = first, nbr, ew, w, float(self_links)

    @property
    def n(self):
        return self.first.shape[0] - 1

    def reduced(self, cluster, n_clusters):
        return _Net(*_reduced_network(self.first, self.nbr, self.ew, self.w, self.self_links,
                                      cluster, n_clusters))


class _VOS:
    """VOSClusteringTechnique with an owned singleton (or supplied) clustering."""

    def __init__(self, net, resolution, cluster=None, n_clusters=None):
        self.net, self.resolution = net, resolution
        if cluster is None:
            cluster, n_clusters = np.arange(net.n, dtype=np.int64), net.n
        self.cluster, self.n_clusters = cluster, n_clusters

    def local_moving(self, state):
        net = self.net
        update, nc = _local_moving(net.first, net.nbr, net.ew, net.w, self.cluster,
                                   self.resolution, state)
        self.n_clusters = int(nc)
        return bool(update)

    def merge(self, other):
        self.cluster = other.cluster[self.cluster]
        self.n_clusters = other.n_clusters

    def louvain(self, state):
        if self.net.n == 1:
            return False
        update = self.local_moving(state)
        if self.n_clusters < self.net.n:
            inner = _VOS(self.net.reduced(self.cluster, self.n_clusters), self.resolution)
            if inner.louvain(state):
                update = True
                self.merge(inner)
        return update

    def louvain_refined(self, state):
        if self.net.n == 1:
            return False
        update = self.local_moving(state)
        if self.n_clusters < self.net.n:
            inner = _VOS(self.net.reduced(self.cluster, self.n_clusters), self.resolution)
            if inner.louvain_refined(state):
                update = True
                self.merge(inner)
                self.local_moving(state)
        return update

    def smart_local_moving(self, state):
        if self.net.n == 1:
            return False
        update = self.local_moving(state)
        if self.n_clusters < self.net.n:
            net = self.net
            members = [np.flatnonzero(self.cluster == c) for c in range(self.n_clusters)]
            sub_node = np.zeros(net.n, dtype=np.int64)
            old = self.cluster.copy()
            sizes = []
            total = 0
            for c, nodes in enumerate(members):
                sub = _Net(*_subnetwork(net.first, net.nbr, net.ew, net.w, old, c, nodes, sub_node), 0.0)
                vos = _VOS(sub, self.resolution)
                vos.local_moving(state)
                self.cluster[nodes] = total + vos.cluster
                total += vos.n_clusters
                sizes.append(vos.n_clusters)
            self.n_clusters = total
            init = np.repeat(np.arange(len(sizes), dtype=np.int64), sizes)
            inner = _VOS(net.reduced(self.cluster, self.n_clusters), self.resolution,
                         init, len(sizes))
            update |= inner.smart_local_moving(state)
            self.merge(inner)
        return update

    def quality(self):
        net = self.net
        return _quality(net.first, net.nbr, net.ew, net.w, net.self_links, self.cluster,
                        self.n_clusters, self.resolution)


def _order_by_size(cluster, n_clusters):
    """Clustering::orderClustersByNNodes (stable, descending size)."""
    sizes = np.bincount(cluster, minlength=n_clusters)
    order = sorted(range(n_clusters), key=lambda c: -sizes[c])   # sorted() is stable
    new = np.zeros(n_clusters, dtype=np.int64)
    for rank, c in enumerate(order):
        if sizes[c] == 0:
            break
        new[c] = rank
    return new[cluster]


def compute_snn(nn_index, prune):
    """ComputeSNN: Jaccard-like shared-neighbour weights v/(2k - v), pruned below ``prune``.

    ``nn_index`` is cells x k (0-based, self included as Seurat does).
    """
    nn_index = np.asarray(nn_index, dtype=np.int64)
    n, k = nn_index.shape
    rows = np.repeat(np.arange(n), k)
    adj = sparse.csr_matrix((np.ones(n * k), (rows, nn_index.ravel())), shape=(n, n))
    snn = (adj @ adj.T).tocsr()
    snn.data = snn.data / (k + (k - snn.data))
    snn.data[snn.data < prune] = 0.0
    snn.eliminate_zeros()
    snn.sort_indices()
    return snn


def snn_network(snn, modularity_function=1):
    """matrixToNetwork over the strict lower triangle; neighbour lists ascending."""
    snn = sparse.csr_matrix(snn, dtype=np.float64)
    n = max(snn.shape)
    coo = snn.tocoo()
    keep = coo.row != coo.col
    if not keep.any():
        raise ValueError('SNN graph contains no off-diagonal edges')
    # Seurat reads col < row entries of the (symmetric) matrix as node1 < node2.
    lower = coo.row > coo.col
    node1 = np.concatenate([coo.col[lower], coo.row[lower]])
    node2 = np.concatenate([coo.row[lower], coo.col[lower]])
    weight = np.concatenate([coo.data[lower], coo.data[lower]])
    adj = sparse.csr_matrix((weight, (node1, node2)), shape=(n, n))
    adj.sort_indices()
    first = adj.indptr.astype(np.int64)
    nbr = adj.indices.astype(np.int64)
    ew = adj.data.astype(np.float64)
    w = _node_weights(first, ew) if modularity_function == 1 else np.ones(n)
    return _Net(first, nbr, ew, w, 0.0)


def run_modularity_clustering(snn, *, resolution=0.8, algorithm=1, modularity_function=1,
                              n_start=10, n_iter=10, random_seed=0):
    """RunModularityClusteringCpp: 0-based labels ordered by decreasing cluster size."""
    if modularity_function not in (1, 2):
        raise ValueError('modularity_function must be 1 or 2')
    if algorithm not in (1, 2, 3):
        raise ValueError('algorithm must be 1 (Louvain), 2 (multilevel refinement) or 3 (SLM)')
    if modularity_function == 2 and resolution > 1.0:
        raise ValueError('modularity_function=2 requires resolution <= 1')
    net = snn_network(snn, modularity_function)
    if modularity_function == 1:
        total = 0.0
        for value in net.ew:     # std::accumulate order, then / 2
            total += value
        resolution2 = resolution / (2 * (total / 2.0) + net.self_links)
    else:
        resolution2 = resolution
    state = java_random_state(random_seed)
    best, best_q = None, -np.inf
    for _ in range(n_start):
        vos = _VOS(net, resolution2)
        j, update = 0, True
        while True:
            if algorithm == 1:
                update = vos.louvain(state)
            elif algorithm == 2:
                update = vos.louvain_refined(state)
            else:
                vos.smart_local_moving(state)
            j += 1
            q = vos.quality()
            if not (j < n_iter and update):
                break
        if q > best_q:
            best, best_q = (vos.cluster.copy(), vos.n_clusters), q
    labels = _order_by_size(*best)
    return labels, float(best_q)


def run_leiden(snn, *, resolution=0.8, n_iter=10, random_seed=0):
    """Seurat ``RunLeiden`` with the default ``leiden_method='leidenbase'``: 1-based labels.

    Seurat builds ``graph_from_adjacency_matrix(snn, weighted=TRUE)`` (directed,
    one edge per stored entry, column-major order) and calls
    ``leidenbase::leiden_find_partition`` with ``edge_weights=NULL``, so the SNN
    weights are not used. leidenbase wraps the leidenalg C++ code; leidenalg runs
    the same ``RBConfigurationVertexPartition`` optimisation. A ``random_seed``
    <= 0 becomes 1, as in Seurat. Labels match Seurat 6.0.1 on the oracle fixture.
    """
    import igraph as ig
    import leidenalg
    snn = sparse.csc_matrix(snn)
    snn.sort_indices()
    rows, cols = snn.indices, np.repeat(np.arange(snn.shape[1]), np.diff(snn.indptr))
    graph = ig.Graph(n=snn.shape[0], edges=list(zip(rows.tolist(), cols.tolist())), directed=True)
    seed = 1 if random_seed <= 0 else int(random_seed)
    partition = leidenalg.find_partition(graph, leidenalg.RBConfigurationVertexPartition,
                                         resolution_parameter=float(resolution), seed=seed,
                                         n_iterations=int(n_iter))
    return np.asarray(partition.membership, dtype=np.int64) + 1, float(partition.quality())


class _RIgraphRandom:
    """python-igraph random generator that replays R igraph's draws after ``set.seed(seed)``.

    R igraph (``rrandom.c``) declares a 30-bit generator whose ``get()`` is
    ``unif_rand() * 2^30`` and whose ``get_real()`` is ``unif_rand()``;
    python-igraph declares a 32-bit one calling ``getrandbits(32)`` and
    ``random()``. The igraph C core assembles a 32-bit draw from two 30-bit
    ``get()`` calls (``igraph_i_rng_get_random_bits``), so ``getrandbits(32)``
    returns that assembly and both bindings consume the same R stream. The
    Leiden code only draws bounded integers (shuffles) and unit reals.
    """

    def __init__(self, seed):
        from sctidy._r_random import _RUnif
        self._unif = _RUnif(seed)

    def _get30(self):
        return int(self._unif() * 0x40000000)

    def getrandbits(self, k):
        if k != 32:
            raise RuntimeError(f'R igraph stream: unexpected getrandbits({k})')
        return ((self._get30() << 2) + (self._get30() >> 28)) & 0xFFFFFFFF

    def random(self):
        return float(self._unif())

    def randint(self, a, b):
        raise RuntimeError('R igraph stream: randint is not used by Leiden')

    def gauss(self, mu, sigma):
        raise RuntimeError('R igraph stream: gauss is not used by Leiden')


def leiden_igraph_graph(snn):
    """Seurat ``BuildLeidenGraph(leiden_method='igraph')``: (igraph.Graph, edge weights).

    ``graph_from_adjacency_matrix(snn, weighted=TRUE, diag=FALSE, mode='lower')``:
    undirected, one edge per stored strict-lower-triangle entry in column-major
    order (the edge order fixes igraph's adjacency order and hence the labels).
    """
    import igraph as ig
    low = sparse.tril(sparse.csc_matrix(snn, dtype=np.float64), k=-1).tocsc()
    low.sort_indices()
    cols = np.repeat(np.arange(low.shape[1]), np.diff(low.indptr))
    graph = ig.Graph(n=low.shape[0], edges=np.column_stack([low.indices, cols]).tolist(),
                     directed=False)
    return graph, np.asarray(low.data, dtype=np.float64)


def run_leiden_igraph(graph, weights, *, resolution=0.8, n_iter=10, random_seed=0):
    """Seurat ``RunLeiden(leiden_method='igraph')``: 1-based labels ordered by size, quality.

    igraph ``cluster_leiden`` on the weighted undirected SNN graph from
    :func:`leiden_igraph_graph` (modularity objective: node weights are the
    strengths and the resolution is divided by their sum; ``beta=0.01``;
    ``n_iter`` iterations), drawing from R's stream after ``set.seed(seed)``
    (``random_seed`` <= 0 becomes 1, as in Seurat). Clusters are renumbered by
    decreasing size, ties in ``table()`` order of the character labels, as
    ``RunLeiden`` does. Labels equal Seurat 6.0.1 / igraph 2.3.4 for the same graph
    and seed. igraph's process-wide generator is restored afterwards.
    """
    import random
    import igraph as ig
    seed = 1 if random_seed <= 0 else int(random_seed)
    ig.set_random_number_generator(_RIgraphRandom(seed))
    try:
        result = graph.community_leiden(objective_function='modularity', weights=weights,
                                        resolution=float(resolution), beta=0.01,
                                        n_iterations=int(n_iter))
    finally:
        ig.set_random_number_generator(random)
    keys = np.array([str(m + 1) for m in result.membership])
    names, counts = np.unique(keys, return_counts=True)                # table(): sorted names
    order = sorted(range(len(names)), key=lambda i: -counts[i])        # order(decreasing), stable
    mapping = {names[i]: rank + 1 for rank, i in enumerate(order)}
    labels = np.array([mapping[k] for k in keys], dtype=np.int64)
    return labels, float(result.quality)


def group_singletons(ids, snn, *, group_singletons=True):
    """Seurat ``GroupSingletons``; ``ids`` are labels (strings) per cell, returned as strings."""
    from sctidy._r_random import _RRandom
    ids = np.asarray(ids, dtype=object).copy()
    snn = sparse.csr_matrix(snn)
    labels, counts = np.unique(ids.astype(str), return_counts=True)
    single = set(labels[counts == 1])
    order = list(dict.fromkeys(ids.astype(str)))
    singletons = [c for c in order if c in single]
    if not group_singletons:
        ids[np.isin(ids.astype(str), singletons)] = 'singleton'
        return ids.astype(str), len(singletons)
    names = [c for c in order if c not in single]
    for s in singletons:
        cells = np.flatnonzero(ids.astype(str) == s)
        row = snn[cells[0]].toarray().ravel()
        conn = []
        for c in names:
            members = np.flatnonzero(ids.astype(str) == c)
            values = row[members]          # NaN for empty/non-finite rows, as before the shared r_mean
            conn.append(r_mean(values) if values.size and np.isfinite(values).all() else np.nan)
        conn = np.asarray(conn)
        top = [names[i] for i in np.flatnonzero(conn == conn.max())]
        pick = _RRandom(1).sample_int(len(top), 1)[0]    # set.seed(1) precedes sample()
        ids[cells] = top[pick]
    return ids.astype(str), len(singletons)
