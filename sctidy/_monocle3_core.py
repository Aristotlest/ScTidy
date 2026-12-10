"""Modified SimplePPT core derived from Bio-Babel/Monocle3-python.

Pinned source, copyrights, license terms and modifications: licenses/monocle3.
Not the upstream package; no upstream imports or R runtime.
Internal arrays use dimensions x observations, matching the reference equations.
"""
from __future__ import annotations
import igraph as ig
import numpy as np
import pandas as pd
from scipy import sparse as sp
from scipy.spatial.distance import cdist
from scipy.stats import norm
from sklearn.cluster import KMeans
from sklearn.neighbors import NearestNeighbors


def search_nn_matrix(data, query, k, nn_control=None):
    """Exact Euclidean neighbors without squared-norm cancellation.

    KD-tree distances use coordinate differences and avoid a dense cell × cell
    distance matrix. Equal-distance neighbor order is not specified.
    """
    k = min(int(k), len(data))
    d, idx = NearestNeighbors(n_neighbors=k, algorithm="kd_tree", n_jobs=1).fit(data).kneighbors(query)
    return {"nn.idx": idx + 1, "nn.dists": d}


def pnorm_over_mat(num, var):
    with np.errstate(invalid="ignore", divide="ignore"):
        out = norm.sf(num / np.sqrt(var))
    return np.where(var == 0, np.where(num > 0, 0., 1.), out)


def _pairwise_sq_dist(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Squared pairwise distances of two (D, n) / (D, m) matrices,
    shape (A.shape[1], B.shape[1]).

    Direct coordinate differences preserve small distances after large common
    translations. scipy computes the 2-D result without an n × m × D tensor.
    """
    return cdist(A.T, B.T, metric="sqeuclidean")


def _soft_assignment(X: np.ndarray, C: np.ndarray, sigma: float):
    """Soft assignment of cells to centroids.

    Returns ``(P, obj)`` where ``P`` is a cells × centroids membership
    matrix and ``obj`` the per-cell entropy-like cost summed across cells.
    """
    dist_XC = _pairwise_sq_dist(X, C)  # N × K
    min_dist = dist_XC.min(axis=1, keepdims=True)
    shifted = dist_XC - min_dist
    Phi = np.exp(-shifted / sigma)
    rowsums = Phi.sum(axis=1, keepdims=True)
    P = Phi / rowsums
    obj = -sigma * float(np.sum(np.log(rowsums.ravel()) - min_dist.ravel() / sigma))
    return P, obj


def _generate_centers(
    X: np.ndarray, W: np.ndarray, P: np.ndarray, gamma: float
) -> np.ndarray:
    """Closed-form centroid update (SimplePPT eq. 22)."""
    colsum_W = W.sum(axis=0)
    colsum_P = P.sum(axis=0)
    Q = 2.0 * (np.diag(colsum_W) - W) + gamma * np.diag(colsum_P)
    B = gamma * X @ P  # D × K
    C = np.linalg.solve(Q.T, B.T).T  # C @ Q = B  →  C = B @ Q^-1
    return C


def _calc_principal_graph(X, C0, maxiter, eps, L1_gamma, L1_sigma):
    """SimplePPT alternation with explicit zero-length edges and aligned outputs."""
    C = np.array(C0, dtype=float, copy=True)
    objs = []
    converged = False
    for iteration in range(maxiter):
        dsq = _pairwise_sq_dist(C, C)
        k = C.shape[1]
        pairs = [(i, j) for i in range(k) for j in range(i + 1, k)]
        g = ig.Graph(n=k, edges=pairs)
        g.es['weight'] = [float(dsq[i, j]) for i, j in pairs]
        mst = g.spanning_tree(weights='weight')
        W = np.zeros((k, k))
        for i, j in mst.get_edgelist():
            W[i, j] = W[j, i] = 1.
        P, obj_P = _soft_assignment(X, C, L1_sigma)
        obj = float(np.sum(W * dsq)) + L1_gamma * obj_P
        if not np.isfinite(obj):
            raise ValueError('nonfinite SimplePPT objective; rescale coordinates')
        objs.append(obj)
        if len(objs) > 1 and abs(objs[-2] - obj) <= eps * max(abs(objs[-2]), 1e-15):
            converged = True
            break
        if iteration + 1 < maxiter:
            C = _generate_centers(X, W, P, L1_gamma)
    return dict(X=X, C=C, Y=C, W=W, P=P, R=P, stree=W.copy(),
                objs=np.asarray(objs), converged=converged, iterations=len(objs))


# ---------------------------------------------------------------------------
# Helpers — projection, k-means, nearest vertex
# ---------------------------------------------------------------------------


def _kmeans_with_init(
    points: np.ndarray, n_clusters: int, seed: int = 2016
) -> tuple[np.ndarray, np.ndarray]:
    """k-means with evenly-spaced initial centers plus tiny noise."""
    n = points.shape[0]
    idx = np.linspace(0, n - 1, num=n_clusters).astype(int)
    centers_init = points[idx].astype(float)
    rng = np.random.default_rng(seed)
    centers_init = centers_init + rng.normal(scale=1e-10, size=centers_init.shape)

    km = KMeans(
        n_clusters=n_clusters,
        init=centers_init,
        n_init=1,
        max_iter=100,
        random_state=seed,
    ).fit(points)
    return km.labels_, km.cluster_centers_


def _project_point_to_line_segment(p: np.ndarray, AB: np.ndarray) -> np.ndarray:
    """R ``project_point_to_line_segment`` — closest point on segment [A,B] to *p*."""
    A = AB[:, 0]
    B = AB[:, 1]
    v = B - A
    denom = float(np.dot(v, v))
    if denom == 0:
        return A.copy()
    t = float(np.dot(p - A, v) / denom)
    if t < 0:
        return A.copy()
    if t > 1:
        return B.copy()
    return A + t * v


def _proj_point_on_line(p: np.ndarray, AB: np.ndarray) -> np.ndarray:
    """R ``projPointOnLine`` — orthogonal projection onto infinite line through A,B."""
    A = AB[:, 0]
    B = AB[:, 1]
    ap = p - A
    ab = B - A
    denom = float(np.dot(ab, ab))
    if denom == 0:
        return A.copy()
    return A + (float(np.dot(ap, ab)) / denom) * ab


# ---------------------------------------------------------------------------
# Build the cell-augmented principal graph used by order_cells. Every cell
# is projected onto its nearest MST edge; the cell-augmented graph has both
# "Y_<i>" (centroid) and cell-name vertices, with edges
# (Y_source → cell1 → cell2 → … → cell_n) chaining cells along each edge
# in distance-from-source order, plus the original centroid edges.
# ---------------------------------------------------------------------------


def _find_nearest_point_on_mst(
    graph: ig.Graph,
    Y: np.ndarray,
    Z: np.ndarray,
    partitions_arr: np.ndarray,
    cell_names: list[str],
    vertex_names: list[str],
) -> pd.DataFrame:
    """For each cell, find the closest centroid (in Y-space) within its
    partition's principal subgraph.

    Returns a DataFrame indexed by cell name with a single column ``V1``
    holding the 1-based *global* centroid index.
    """
    name_to_idx = {n: i for i, n in enumerate(vertex_names)}
    components = graph.decompose()
    unique_parts = sorted(pd.unique(partitions_arr))
    # Fallback: if component/partition counts mismatch, treat as one.
    if len(components) != len(unique_parts):
        components = [graph]

    rows: list[tuple[str, int]] = []
    for i, comp in enumerate(components):
        comp_vnames = list(comp.vs["name"])
        sub_idx = [name_to_idx[n] for n in comp_vnames]
        Y_sub = Y[:, sub_idx]  # D × K_cur
        if len(components) == 1:
            Z_sub = Z
            cells_sub = list(cell_names)
        else:
            partition = unique_parts[i]
            mask = partitions_arr == partition
            Z_sub = Z[:, mask]
            cells_sub = [cell_names[j] for j, m in enumerate(mask) if m]
        if Z_sub.shape[1] == 0 or Y_sub.shape[1] == 0:
            continue
        dsq = _pairwise_sq_dist(Z_sub, Y_sub)  # N_sub × K_cur
        local_arg = np.argmin(dsq, axis=1)
        for cell, la in zip(cells_sub, local_arg):
            rows.append((cell, sub_idx[int(la)] + 1))  # 1-based global

    df = pd.DataFrame(rows, columns=["_cell", "V1"]).set_index("_cell")
    df = df.reindex(cell_names)
    df.index.name = None
    return df


def _project2mst(
    graph: ig.Graph,
    Y: np.ndarray,
    Z: np.ndarray,
    partitions_arr: np.ndarray,
    cell_names: list[str],
    vertex_names: list[str],
    orthogonal_proj_tip: bool = False,
) -> tuple[pd.DataFrame, np.ndarray, ig.Graph]:
    """R ``project2MST``.

    Parameters
    ----------
    graph : igraph.Graph
        The merged principal graph with vertex attribute ``name`` = "Y_<i>".
    Y : np.ndarray
        D × K centroid coordinates.
    Z : np.ndarray
        D × N original reduced-dim coordinates (cells).
    partitions_arr : np.ndarray
        Length-N array of partition labels aligned with *cell_names*.
    cell_names : list[str]
        Cell identifiers in the same order as the columns of *Z*.
    vertex_names : list[str]
        Global centroid names in the same order as the columns of *Y*.
    orthogonal_proj_tip : bool
        When True, cells whose closest centroid is a leaf are projected
        onto the infinite line rather than clamped to the segment.

    Returns
    -------
    closest_vertex : pandas.DataFrame
        Indexed by cell name, column ``V1`` with 1-based global centroid
        index.
    P : np.ndarray
        D × N matrix of cell projections onto the nearest MST edge.
    cell_proj_tree : igraph.Graph
        Undirected weighted graph whose vertices mix ``Y_<i>`` centroid
        names and raw cell names. Edges chain each cell in distance order
        along the MST edge it projected onto, plus the original centroid
        edges.
    """
    D, N = Z.shape
    K = Y.shape[1]
    name_to_idx = {n: i for i, n in enumerate(vertex_names)}

    # ---- (1) closest centroid per cell (per partition). --------------------
    closest_vertex = _find_nearest_point_on_mst(
        graph, Y, Z, partitions_arr, cell_names, vertex_names
    )
    cv_global = closest_vertex["V1"].astype(int).to_numpy()  # 1-based

    # ---- (2) project each cell onto its nearest edge. ----------------------
    tip_leaves = {
        vertex_names[i]
        for i, d in enumerate(graph.degree())
        if d == 1
    }

    # Precompute neighbor lists by vertex name.
    nbr_names: dict[str, list[str]] = {
        vertex_names[v]: [vertex_names[n] for n in graph.neighbors(v)]
        for v in range(graph.vcount())
    }

    P = np.zeros((D, N), dtype=np.float64)
    nearest_edges: list[tuple[str, str]] = [("", "")] * N

    for i in range(N):
        closest_name = vertex_names[cv_global[i] - 1]
        A = Y[:, cv_global[i] - 1]
        neighbors = nbr_names.get(closest_name, [])
        if not neighbors:
            P[:, i] = A
            nearest_edges[i] = (closest_name, closest_name)
            continue
        Z_i = Z[:, i]
        best_dist = np.inf
        best_proj: np.ndarray | None = None
        best_nbr: str | None = None
        for nb in neighbors:
            B = Y[:, name_to_idx[nb]]
            AB = np.column_stack([A, B])
            if closest_name in tip_leaves and orthogonal_proj_tip:
                tmp = _proj_point_on_line(Z_i, AB)
            else:
                tmp = _project_point_to_line_segment(Z_i, AB)
            if np.any(np.isnan(tmp)):
                tmp = B.copy()
            d = float(np.linalg.norm(Z_i - tmp))
            if d < best_dist:
                best_dist = d
                best_proj = tmp
                best_nbr = nb
        assert best_proj is not None and best_nbr is not None
        P[:, i] = best_proj
        nearest_edges[i] = (closest_name, best_nbr)

    # ---- (3) decompose into partitions and build cell-augmented edges. -----
    components = graph.decompose()
    unique_parts = sorted(pd.unique(partitions_arr))
    # If a single component spans multiple labelled partitions (e.g. when
    # learn_graph was run with use_partition=False), collapse labels to '1'.
    if len(components) == 1 and len(unique_parts) > 1:
        partitions_series = pd.Series(["1"] * N, index=cell_names)
        unique_parts = ["1"]
    else:
        partitions_series = pd.Series(partitions_arr, index=cell_names)

    all_edges: list[tuple[str, str, float]] = []

    for part_i, part in enumerate(unique_parts):
        mask = partitions_series.values == part
        if not mask.any():
            continue
        subset_cells = [cell_names[j] for j, m in enumerate(mask) if m]
        cur_p = P[:, mask]  # D × Np
        # Sort each (source, target) pair lexicographically so both
        # orderings of an edge hash to the same group label.
        sub_ne = [nearest_edges[j] for j, m in enumerate(mask) if m]
        sorted_ne = [tuple(sorted(pair)) for pair in sub_ne]
        sources = np.array([s for s, _ in sorted_ne])
        targets = np.array([t for _, t in sorted_ne])

        # distance_2_source per cell.
        src_global = np.array([name_to_idx[s] for s in sources], dtype=np.int64)
        Y_src = Y[:, src_global]
        dist_to_source = np.sqrt(np.sum((cur_p - Y_src) ** 2, axis=0))

        # Group cells by (source, target) and sort within each group by distance.
        group_labels = np.array([f"{s}_{t}" for s, t in zip(sources, targets)])
        order = np.lexsort((dist_to_source, group_labels))

        sorted_cells = [subset_cells[j] for j in order]
        sorted_groups = group_labels[order]
        sorted_sources = sources[order]
        sorted_targets = targets[order]

        # ---------------------------------------------------------------
        # Port fix: R/learn_graph.R:864-877 never emits the closing
        # `cN → Y_target` edge in project2MST (its `add_row()` guard is
        # always integer(0)). We close each group's chain explicitly.
        # ---------------------------------------------------------------
        new_src: list[str] = []
        new_tgt: list[str] = []
        prev_group = None
        prev_name = ""
        prev_target = ""
        for j in range(len(sorted_cells)):
            cur_g = sorted_groups[j]
            rowname = sorted_cells[j]
            if prev_group is not None and cur_g != prev_group:
                new_src.append(prev_name)
                new_tgt.append(str(prev_target))
            if cur_g != prev_group:
                new_src.append(str(sorted_sources[j]))
            else:
                new_src.append(prev_name)
            new_tgt.append(rowname)
            prev_name = rowname
            prev_target = sorted_targets[j]
            prev_group = cur_g
        if prev_group is not None:
            new_src.append(prev_name)
            new_tgt.append(str(prev_target))
        # ---------------------------------------------------------------
        # end port fix
        # ---------------------------------------------------------------

        # aug_P = cbind(cur_p, rge_res_Y)  [D × (Np + K)]
        aug_P = np.concatenate([cur_p, Y], axis=1)
        aug_name_idx: dict[str, int] = {}
        for k_, c in enumerate(subset_cells):
            aug_name_idx[c] = k_
        for k_, yn in enumerate(vertex_names):
            aug_name_idx[yn] = len(subset_cells) + k_

        src_ai = np.array([aug_name_idx[s] for s in new_src], dtype=np.int64)
        tgt_ai = np.array([aug_name_idx[s] for s in new_tgt], dtype=np.int64)
        diff = aug_P[:, src_ai] - aug_P[:, tgt_ai]  # D × Nedges
        # ---------------------------------------------------------------
        # Port fix: R/learn_graph.R:881-883 places `^2` outside
        # `colSums()`, so points with cancelling per-dim deltas collapse
        # to weight 0 instead of a proper Euclidean distance. Corrected.
        # ---------------------------------------------------------------
        weights = np.sqrt(np.sum(diff ** 2, axis=0))
        # ---------------------------------------------------------------
        # end port fix
        # ---------------------------------------------------------------
        positive = weights[weights > 0]
        min_pos = float(positive.min()) if positive.size else 0.0
        weights = weights + min_pos

        for s, t, w in zip(new_src, new_tgt, weights.tolist()):
            all_edges.append((s, t, float(w)))

        # Append the raw centroid edges for this partition.
        # Component indexing follows sorted-partition order when decomposition
        # aligns; otherwise reuse the full graph.
        if part_i < len(components):
            comp = components[part_i]
        else:
            comp = graph
        comp_vnames = list(comp.vs["name"])
        for e in comp.es:
            a, b = e.tuple
            an = comp_vnames[a]
            bn = comp_vnames[b]
            ai = name_to_idx[an]
            bi = name_to_idx[bn]
            w = float(np.linalg.norm(Y[:, ai] - Y[:, bi]))
            all_edges.append((an, bn, w))

    # Build the cell-augmented igraph.
    aug_vertex_set: list[str] = []
    seen: set[str] = set()
    # Stable order: first all Y_# in global order, then cells in adata order.
    for v in vertex_names:
        if v not in seen:
            aug_vertex_set.append(v)
            seen.add(v)
    for c in cell_names:
        if c not in seen:
            aug_vertex_set.append(c)
            seen.add(c)

    aug_name_to_i = {n: i for i, n in enumerate(aug_vertex_set)}
    edge_idx = [(aug_name_to_i[s], aug_name_to_i[t]) for (s, t, _) in all_edges]
    edge_w = [w for (_, _, w) in all_edges]
    cell_proj_tree = ig.Graph(
        n=len(aug_vertex_set),
        edges=edge_idx,
        directed=False,
        vertex_attrs={"name": aug_vertex_set},
        edge_attrs={"weight": edge_w},
    )

    return closest_vertex, P, cell_proj_tree


# ---------------------------------------------------------------------------
# Loop closure + pruning
# ---------------------------------------------------------------------------


def _partition_q_matrix(g: ig.Graph, membership: np.ndarray):
    """Holm-adjusted link p-value matrix used by ``connect_tips`` (R ``compute_partitions``).

    Rows/columns are the represented membership values in ascending order (R factor
    levels); returns ``(matrix, levels)``. Holm runs over all K x K entries, as R
    ``stats::p.adjust`` (default method) on the matrix. Zero-variance or NaN
    entries get p = 1 (R gives 0 there; conservative, documented deviation).
    """
    from sctidy._r_stats import p_adjust
    unique = np.unique(membership)
    k = unique.size
    row = np.arange(membership.size)
    col = np.array(
        [np.where(unique == m)[0][0] for m in membership], dtype=np.int64
    )
    M = sp.csr_matrix((np.ones(membership.size), (row, col)),
                      shape=(membership.size, k))
    A = g.get_adjacency_sparse(attribute=None)
    num_links = (M.T @ A @ M).toarray().astype(float)
    np.fill_diagonal(num_links, 0.0)
    edges_per = num_links.sum(axis=1)
    total = num_links.sum()
    if total <= 0:
        return np.ones((k, k)), unique
    theta = (edges_per / total)[:, None] @ (edges_per / total)[None, :]
    var_null = theta * (1.0 - theta) / total
    num_links_ij = num_links / total - theta
    pmat = pnorm_over_mat(num_links_ij, var_null)
    pmat = np.where(np.isnan(pmat), 1.0, pmat)
    qmat = p_adjust(pmat.ravel(), 'holm').reshape(k, k)
    return qmat, unique


def _connect_tips(
    stree: np.ndarray,
    Y: np.ndarray,
    reduced_coords: np.ndarray,
    membership: np.ndarray,
    euclidean_distance_ratio: float,
    geodesic_distance_ratio: float,
    adjusted_p_value_cutoff: float = 0.05,
    k: int = 25,
) -> np.ndarray:
    """Add tip-to-tip edges that pass geodesic + euclidean + Holm-adjusted link tests.

    ``membership`` gives each cell's 1-based principal node; only represented nodes
    enter the link matrix (R factor levels). Neighbors are exact Euclidean, with
    R's cap of ``k`` at n_cells - 2.
    """
    stree01 = (stree != 0).astype(np.float64)
    g_old = ig.Graph.Adjacency(stree01.tolist(), mode="undirected")
    degrees = np.asarray(g_old.degree())
    tip_points = np.where(degrees == 1)[0]

    if tip_points.size < 2:
        return stree

    # Build a kNN graph on the cells (R cluster_cells_make_graph caps k at n - 2).
    k_used = max(1, min(int(k), reduced_coords.shape[0] - 2))
    nn = search_nn_matrix(
        reduced_coords,
        reduced_coords,
        k=k_used + 1,
        nn_control={"method": "nn2", "metric": "euclidean"},
    )
    idx = nn["nn.idx"] - 1
    edges = []
    for i in range(idx.shape[0]):
        for j in idx[i, 1:]:
            edges.append((int(i), int(j)))
    cell_g = ig.Graph(n=reduced_coords.shape[0], edges=edges, directed=False)

    qmat, levels = _partition_q_matrix(cell_g, np.asarray(membership) - 1)
    position = {int(node): i for i, node in enumerate(levels)}

    diameter = g_old.diameter()
    # Max inter-centroid distance along the MST.
    if stree.size == 0:
        return stree
    mst_edges = g_old.get_edgelist()
    dist_YY = _pairwise_sq_dist(Y, Y)
    if mst_edges:
        edge_weights = [np.sqrt(max(dist_YY[a, b], 0)) for a, b in mst_edges]
        max_node_dist = float(max(edge_weights))
    else:
        max_node_dist = float(np.sqrt(dist_YY.max()))

    new_stree = stree.copy()
    for i in tip_points:
        for j in tip_points:
            if i >= j:
                continue
            if i not in position or j not in position:
                continue  # node without cells: absent from R's link matrix
            if qmat[position[i], position[j]] >= adjusted_p_value_cutoff:
                continue
            geodesic = g_old.distances(i, j)[0][0]
            euclidean = float(np.sqrt(dist_YY[i, j]))
            if (
                geodesic >= geodesic_distance_ratio * diameter
                and euclidean_distance_ratio * max_node_dist > euclidean
            ):
                new_stree[i, j] = 1.0
                new_stree[j, i] = 1.0
    return new_stree


def _igraph_dfs(neighbors: list[list[int]], root: int) -> tuple[list[int], list[int | None]]:
    """igraph ``dfs`` discovery order and fathers (neighbours taken in ascending ID order)."""
    father: list[int | None] = [None] * len(neighbors)
    seen = [False] * len(neighbors)
    order, stack, cursor = [root], [root], [0] * len(neighbors)
    seen[root] = True
    while stack:
        top = stack[-1]
        adjacent = neighbors[top]
        while cursor[top] < len(adjacent) and seen[adjacent[cursor[top]]]:
            cursor[top] += 1
        if cursor[top] == len(adjacent):
            stack.pop()
            continue
        nxt = adjacent[cursor[top]]
        seen[nxt] = True
        father[nxt] = top
        order.append(nxt)
        stack.append(nxt)
    return order, father


def _prune_tree(
    stree_ori: np.ndarray,
    stree_loop: np.ndarray,
    minimal_branch_len: int,
) -> np.ndarray:
    """R ``prune_tree`` (monocle3 1.4.27): drop short side branches and short loop edges.

    Line-by-line port: loop edges whose tree distance is ``< minimal_branch_len`` are
    removed and the tree paths of the others are protected; a DFS from the first leaf
    visits every child of a vertex of degree > 2, removes that vertex's edges and deletes
    the components holding its 2nd and 3rd neighbours (in DFS order) whose diameter + 1 is
    ``< minimal_branch_len``. Returns ``stree_loop`` unchanged when there are fewer than
    ``minimal_branch_len`` nodes, otherwise ``(pruned adjacency, kept node indices)``.
    """
    n = stree_ori.shape[1]
    if n < minimal_branch_len:
        return stree_loop
    ori = (np.asarray(stree_ori) != 0)
    loop = (np.asarray(stree_loop) != 0)
    g_ori = ig.Graph.Adjacency(ori.astype(int).tolist(), mode="undirected")
    neighbors = [sorted(g_ori.neighbors(v)) for v in range(n)]

    # Loop-closure edges: short ones are removed, long ones protect their tree path.
    added = [(i, j) for i, j in zip(*np.nonzero(np.triu(loop & ~ori, 1)))]
    keep_top: set[int] = set()
    short: list[tuple[int, int]] = []
    if added:
        dist = np.asarray(g_ori.distances(source=sorted({i for i, _ in added})), dtype=float)
        rows = {v: r for r, v in enumerate(sorted({i for i, _ in added}))}
        for i, j in added:
            if dist[rows[i], j] >= minimal_branch_len:
                path = g_ori.get_shortest_paths(int(i), to=int(j))[0] if np.isfinite(dist[rows[i], j]) else []
                keep_top.update(path)
            else:
                short.append((int(i), int(j)))

    # R: which(neighborhood.size(stree_ori) == 2)[1], i.e. the first leaf; else vertex 1.
    degrees = np.asarray(g_ori.degree())
    leaves = np.flatnonzero(degrees == 1)
    root = int(leaves[0]) if leaves.size else 0
    order, father = _igraph_dfs(neighbors, root)
    position = {v: k for k, v in enumerate(order)}

    def deletable(parent):
        # Components of the 2nd and 3rd neighbours (DFS order) once parent's edges are cut.
        ranked = sorted(neighbors[parent], key=position.__getitem__)
        cut = g_ori.copy()
        cut.delete_edges([(parent, v) for v in neighbors[parent]])
        membership = cut.components().membership
        out = []
        for v in ranked[1:3]:
            members = [u for u in range(n) if membership[u] == membership[v]]
            if cut.induced_subgraph(members).diameter() + 1 < minimal_branch_len:
                out.extend(members)
        return out

    to_delete: set[int] = set()
    checked: set[int] = set()
    for v in order:
        parent = father[v]
        if parent is None or degrees[parent] <= 2 or parent in checked:
            continue                       # each child of a parent gives the same components
        checked.add(parent)
        to_delete.update(deletable(parent))
    to_delete -= keep_top

    kept = np.array([v for v in range(n) if v not in to_delete], dtype=int)
    pruned = np.asarray(stree_loop)[np.ix_(kept, kept)].copy()
    index = {v: k for k, v in enumerate(kept)}
    for i, j in short:
        if i in index and j in index:
            pruned[index[i], index[j]] = pruned[index[j], index[i]] = 0
    return pruned, kept


