"""Explicit Monocle2 clustering, independent of trajectory/annotation workflows.

Graph semantics follow installed Monocle 2.34 and clustering.cpp (Artistic-2.0).
No R objects, densityPeak substitute, or label-wise backend parity is implied.
"""
from __future__ import annotations

import json
import os
from sctidy._utils.paths import PACKAGE_DIR
import subprocess
import sys
import random
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sctidy.trajectory.monocle2_preprocessing import _ids, _integer, _number, _flag
from sctidy.core._threads import single_threaded
from sctidy.core._boundary import sctidy_io

__all__ = ['prepare_monocle2_knn_graph', 'cluster_monocle2_cells']


def _embedding(value, metadata, cell_ids):
    if isinstance(value, dict):
        if metadata is None:
            metadata = value.get('metadata', value.get('cells'))
        value = value['embedding']
    if isinstance(value, pd.DataFrame):
        if cell_ids is not None:
            raise ValueError('DataFrame supplies its own cell IDs')
        ids = _ids(value.index, 'embedding cells')
        raw = value.to_numpy()
    else:
        ids = _ids(cell_ids, 'embedding cells')
        raw = np.asarray(value)
    if raw.ndim != 2 or raw.shape[0] != len(ids) or raw.shape[1] < 1:
        raise ValueError('embedding must be cells x dimensions')
    if raw.dtype.kind not in 'iuf' or not np.isfinite(raw).all():
        raise ValueError('embedding must contain finite real nonboolean values')
    meta = _metadata(metadata, ids)
    return pd.DataFrame(raw.astype(float, copy=True), index=ids), meta


def _metadata(metadata, ids):
    if not isinstance(metadata, pd.DataFrame) or not metadata.columns.is_unique:
        raise ValueError('metadata must be a DataFrame with unique columns')
    if set(_ids(metadata.index, 'metadata cells')) != set(ids):
        raise ValueError('metadata barcodes must match exactly')
    return metadata.loc[ids].copy(deep=True)


def _links(neighbors, weight):
    n, k = neighbors.shape
    sources = np.repeat(np.arange(n), k)
    targets = neighbors.ravel()
    weights = np.ones(n*k)
    if weight:
        sets = [set(row) for row in neighbors]
        for r, (i, j) in enumerate(zip(sources, targets)):
            u = len(sets[i] & sets[j])
            if u:
                weights[r] = u/(2*k-u)
    weights /= weights.max()
    return sources, targets, weights


@sctidy_io
@single_threaded
def prepare_monocle2_knn_graph(embedding, metadata=None, *, cell_ids=None,
                               k=50, weight=False, neighbors=None,
                               max_memory_bytes=1024**3):
    """Reusable undirected MULTIGRAPH; fixed neighbors are zero-based row IDs.

    Self is excluded by ID. Distance ties resolve by original row position,
    unlike unspecified RANN ties. Querying one row at a time bounds working
    distance memory: no all-pairs distance matrix, even for repeated points.
    Source zero-overlap weight is 1 (NOT mathematical Jaccard zero).

    Parameters
    ----------
    embedding : required
        Cells x dimensions DataFrame (index = barcodes), array with ``cell_ids``, or a dict with
        ``embedding`` (and ``metadata`` or ``cells``). Values must be finite real numbers.
    metadata : default None
        Cell metadata DataFrame with barcodes exactly matching the embedding; taken from the dict
        when ``embedding`` is a dict. Required otherwise.
    cell_ids : default None
        Barcodes for array input; not allowed with a DataFrame.
    k : default 50
        Number of neighbours per cell (integer >= 1 and <= n_cells - 2).
    weight : default False
        Boolean; if true use neighbour-overlap edge weights, otherwise all weights are 1.
    neighbors : default None
        Optional precomputed n x k integer array of zero-based neighbour row indices (unique per
        row, excluding self); skips the neighbour search.
    max_memory_bytes : default 1024 ** 3
        Positive integer byte budget for the graph memory estimate; exceeded budgets raise
        ``MemoryError``.

    Returns
    -------
    dict with ``cells`` (aligned metadata copy), ``graph`` (igraph Graph), ``edges`` (``from``,
    ``to``, ``weight``), ``embedding``, ``neighbors``, ``parameters`` and ``diagnostics``.

    Examples
    --------
    >>> from sctidy.trajectory.monocle2_clustering import prepare_monocle2_knn_graph
    >>> knn_graph = prepare_monocle2_knn_graph(embedding_df, metadata, k=20)
    """
    emb, meta = _embedding(embedding, metadata, cell_ids)
    n = len(emb)
    k = _integer(k, 'k', 1)
    weight = _flag(weight, 'weight')
    budget = _integer(max_memory_bytes, 'max_memory_bytes', 1)
    if k > n-2:
        raise ValueError('k must be <= number of cells - 2')
    estimate = 256*n*k + 64*emb.size + 128*n
    if estimate > budget:
        raise MemoryError(f'graph estimate {estimate} exceeds budget {budget}')
    if neighbors is not None:
        nn = np.asarray(neighbors)
        if nn.shape != (n, k) or nn.dtype.kind not in 'iu':
            raise ValueError('neighbors must be an integer n x k array')
        if np.any(nn < 0) or np.any(nn >= n):
            raise ValueError('neighbors out of bounds')
        if any(i in row or len(set(row)) != k for i, row in enumerate(nn)):
            raise ValueError('neighbors must be unique per row and exclude self')
        nn = nn.copy()
    else:
        x = emb.to_numpy()
        tree = cKDTree(x)
        nn = np.empty((n, k), dtype=int)
        for i in range(n):
            distances, candidates = tree.query(x[i], k=k+1, workers=1)
            radius = np.nextafter(float(np.max(distances)), np.inf)
            candidates = np.asarray(tree.query_ball_point(x[i], radius, workers=1), dtype=int)
            candidates = candidates[candidates != i]
            d = np.linalg.norm(x[candidates]-x[i], axis=1)
            if not np.isfinite(d).all():
                raise ValueError('distance overflow; rescale embedding')
            nn[i] = candidates[np.lexsort((candidates, d))[:k]]
    a, b, w = _links(nn, weight)
    import igraph as ig
    graph = ig.Graph(n=n, edges=list(zip(a.tolist(), b.tolist())), directed=False)
    graph.vs['name'] = emb.index.tolist()
    graph.es['weight'] = w.tolist()
    edges = pd.DataFrame({'from': emb.index.take(a), 'to': emb.index.take(b), 'weight': w})
    return dict(cells=meta, graph=graph, edges=edges, embedding=emb,
                neighbors=pd.DataFrame(nn, index=emb.index),
                parameters=dict(k=k, weight=weight, weight_mode='source_zero_overlap_one',
                                max_memory_bytes=budget),
                diagnostics=dict(multigraph=True, self_exclusion='by_row_ID',
                    tie_policy='distance_then_original_row; RANN ties may differ',
                    zero_distance_edges_retained=True, estimated_memory_bytes=estimate,
                    igraph_version=ig.__version__))


def _partition_worker(payload):
    # Executed ONLY in a fresh interpreter: no mutation of the caller's igraph
    # global RNG, Python random stream, or numpy random stream, including custom RNGs.
    import igraph as ig
    ig.set_random_number_generator(random.Random(payload['seed']))
    g = ig.Graph(n=payload['n'], edges=payload['edges'], directed=False)
    w = payload['weights']
    if payload['method'] == 'louvain':
        trials = [g.community_multilevel(weights=w) for _ in range(payload['iterations'])]
        part = max(trials, key=lambda p: g.modularity(p.membership, weights=w))
        quality = g.modularity(part.membership, weights=w)
        objective = 'weighted_modularity'
    else:
        part = g.community_leiden(objective_function='CPM', weights=None,
            node_weights=[1.]*g.vcount(), resolution=payload['resolution'],
            n_iterations=payload['iterations'])
        membership = np.asarray(part.membership)
        sizes = np.bincount(membership)
        internal = sum(membership[a] == membership[b] for a, b in g.get_edgelist())
        # leidenbase CPM Q counts undirected edges twice.
        quality = float(2*internal-payload['resolution']*np.sum(sizes*(sizes-1)))
        objective = 'CPMVertexPartition_unweighted_unit_node_sizes'
    return dict(membership=part.membership, objective=objective, quality=quality,
                modularity=g.modularity(part.membership, weights=None if payload['method']=='leiden' else w),
                igraph_version=ig.__version__)


@sctidy_io
@single_threaded
def cluster_monocle2_cells(embedding=None, metadata=None, *, method='leiden',
        cell_ids=None, k=50, weight=False, louvain_iter=1, resolution=.1,
        random_seed=0, explicit_cluster=False, principal_result=None, counts=None,
        ordering_genes=None, n_clusters=None, max_memory_bytes=1024**3,
        ddrtree_options=None, graph_result=None):
    """Cluster without changing celltype/State. Existing Cluster needs opt-in.

    DDRTree can reuse a named trajectory result or fit counts with gamma=100,
    ncenter=n_clusters using existing preprocessing and DDRTree (not ordering).
    Leiden ignores graph weights, as the installed source does. quality is raw
    CPM Q, separately from true unweighted modularity; backend optima may differ.

    Parameters
    ----------
    embedding : default None
        Embedding for graph methods, as in ``prepare_monocle2_knn_graph``. Must be ``None`` for
        ``'DDRTree'`` or when ``graph_result`` is given.
    metadata : default None
        Cell metadata DataFrame matching the cells; for ``'DDRTree'`` reuse defaults to
        ``principal_result['cells']``.
    method : default 'leiden'
        One of ``'leiden'``, ``'louvain'``, ``'DDRTree'``.
    cell_ids : default None
        Barcodes for array ``embedding``.
    k : default 50
        Number of neighbours for the kNN graph; ignored when ``graph_result`` is given (its stored
        ``k`` is used).
    weight : default False
        Boolean; overlap edge weights in the kNN graph (Leiden ignores graph weights); ignored when
        ``graph_result`` is given (its stored ``weight`` is used).
    louvain_iter : default 1
        Integer >= 1. Louvain: number of runs, keeping the highest weighted modularity; Leiden:
        number of iterations.
    resolution : default 0.1
        Finite real CPM resolution for Leiden.
    random_seed : default 0
        Integer >= 0 seeding the igraph RNG in the worker process; for ``'DDRTree'`` fits, the
        DDRTree seed.
    explicit_cluster : default False
        Boolean; must be true to replace an existing ``Cluster`` metadata column.
    principal_result : default None
        ``'DDRTree'`` only: a DDRTree result or a trajectory dict containing ``ddrtree``, reused
        without refitting (cannot be combined with ``counts``, ``ordering_genes``, ``n_clusters``,
        ``ddrtree_options``).
    counts : default None
        ``'DDRTree'`` only: raw counts to preprocess with ``prepare_monocle2`` and fit with DDRTree
        (2 dimensions, ``gamma=100``).
    ordering_genes : default None
        ``'DDRTree'`` fit only: ordering genes passed to ``prepare_monocle2``.
    n_clusters : default None
        ``'DDRTree'`` fit only: number of principal points (integer >= 2); ``None`` uses
        ``calculate_monocle2_n_centers``.
    max_memory_bytes : default 1024 ** 3
        Positive integer byte budget forwarded to graph construction, preprocessing and DDRTree.
    ddrtree_options : default None
        ``'DDRTree'`` fit only: dict limited to ``max_iter``, ``sigma``, ``lambda_value``, ``tol``.
    graph_result : default None
        Earlier ``prepare_monocle2_knn_graph`` result; its cached neighbours are revalidated and
        links rebuilt instead of rerunning the search.

    Returns
    -------
    dict as from ``prepare_monocle2_knn_graph`` with ``cells['Cluster']`` added and partition
    details (``objective``, ``quality``, ``modularity``) in ``diagnostics``; for ``'DDRTree'``,
    dict with ``cells``, ``graph`` (``None``), ``edges`` (empty), ``embedding``,
    ``principal_result``, ``preprocessing``, ``parameters`` and ``diagnostics``.

    Examples
    --------
    >>> from sctidy.trajectory.monocle2_clustering import cluster_monocle2_cells
    >>> clusters = cluster_monocle2_cells(embedding_df, metadata, method='leiden', k=20, resolution=0.1)
    """
    if method not in ('leiden', 'louvain', 'DDRTree'):
        raise ValueError('method must be leiden, louvain, or DDRTree')
    overwrite = _flag(explicit_cluster, 'explicit_cluster')
    random_seed = _integer(random_seed, 'random_seed', 0)
    iterations = _integer(louvain_iter, 'louvain_iter', 1)
    if not isinstance(resolution, (int, float, np.integer, np.floating)):
        raise ValueError('resolution must be a finite real number')
    resolution = _number(resolution, 'resolution')
    _flag(weight, 'weight')
    _integer(k, 'k', 1)
    _integer(max_memory_bytes, 'max_memory_bytes', 1)
    if method == 'DDRTree':
        if embedding is not None or cell_ids is not None or graph_result is not None:
            raise ValueError('DDRTree requires principal_result or counts, not graph/embedding')
        return _principal_cluster(principal_result, counts, metadata, ordering_genes,
            n_clusters, random_seed, overwrite, max_memory_bytes, ddrtree_options)
    if principal_result is not None or counts is not None or ddrtree_options is not None:
        raise ValueError('principal/counts arguments require method DDRTree')
    if graph_result is not None:
        if embedding is not None or cell_ids is not None:
            raise ValueError('graph_result supplies embedding and cell IDs')
        # Revalidate/rebuild cheap links from cached neighbors; never trust a
        # mutable external graph or rerun the neighbor search.
        result = prepare_monocle2_knn_graph(graph_result['embedding'],
            graph_result['cells'] if metadata is None else metadata,
            k=graph_result['parameters']['k'], weight=graph_result['parameters']['weight'],
            neighbors=np.asarray(graph_result['neighbors']), max_memory_bytes=max_memory_bytes)
    else:
        result = prepare_monocle2_knn_graph(embedding, metadata, cell_ids=cell_ids,
            k=k, weight=weight, max_memory_bytes=max_memory_bytes)
    if 'Cluster' in result['cells'] and not overwrite:
        raise ValueError('Cluster already exists; set explicit_cluster=True to replace')
    g = result['graph']
    payload = dict(n=g.vcount(), edges=g.get_edgelist(), weights=g.es['weight'],
                   method=method, iterations=iterations, seed=random_seed, resolution=resolution)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='1',
               OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    env['PYTHONPATH'] = os.path.dirname(PACKAGE_DIR) + os.pathsep + env.get('PYTHONPATH', '')
    code = 'import json,sys; from sctidy.trajectory.monocle2_clustering import _partition_worker; print(json.dumps(_partition_worker(json.load(sys.stdin))))'
    completed = subprocess.run([sys.executable, '-B', '-c', code], input=json.dumps(payload),
        text=True, capture_output=True, check=True, env=env, timeout=300)
    partition = json.loads(completed.stdout)
    result['cells']['Cluster'] = pd.Categorical(np.asarray(partition.pop('membership'))+1)
    result['parameters'].update(method=method, seed=random_seed, louvain_iter=iterations,
        resolution=resolution, explicitCluster=overwrite,
        edge_weights_used=method == 'louvain', node_sizes='unit')
    result['diagnostics'].update(partition, rng_isolation='fresh_interpreter',
        equivalence='source objective and graph semantics; not identical random partitions')
    return result


def _principal_cluster(principal, counts, metadata, genes, centers, seed, overwrite, budget, options):
    from scipy.spatial.distance import cdist
    from sctidy.trajectory.ddrtree import ddrtree
    from sctidy.trajectory.monocle2_preprocessing import prepare_monocle2, calculate_monocle2_n_centers
    prepared = None
    if principal is not None:
        if counts is not None or options is not None or genes is not None or centers is not None:
            raise ValueError('reuse principal_result without fit overrides; actual parameters are retained')
        fit = principal.get('ddrtree', principal)
        if metadata is None:
            metadata = principal.get('cells')
    else:
        if counts is None:
            raise ValueError('DDRTree requires principal_result or counts')
        prepared = prepare_monocle2(counts, metadata, ordering_genes=genes,
                                    max_memory_bytes=budget)
        expr = prepared['expression']
        centers = calculate_monocle2_n_centers(expr.shape[1]) if centers is None else _integer(centers, 'n_clusters', 2)
        opts = {} if options is None else dict(options)
        allowed = {'max_iter', 'sigma', 'lambda_value', 'tol'}
        if set(opts)-allowed:
            raise ValueError('ddrtree_options allows only max_iter, sigma, lambda_value, tol')
        fit = ddrtree(expr.to_numpy(), dimensions=2, n_centers=centers, gamma=100.,
                       random_seed=seed, max_memory_bytes=budget, **opts)
        fit['cell_ids'] = list(prepared['cell_ids'])
    ids = _ids(fit.get('cell_ids'), 'principal cells')
    meta = _metadata(metadata, ids)
    if 'Cluster' in meta and not overwrite:
        raise ValueError('Cluster already exists; set explicit_cluster=True to replace')
    z, y = np.asarray(fit['Z']), np.asarray(fit['Y'])
    # Native DDRTree matrices are dimensions x cells/vertices.
    if z.ndim != 2 or y.ndim != 2 or z.shape[1] != len(ids) or z.shape[0] != y.shape[0] or y.shape[1] < 1:
        raise ValueError('invalid principal coordinates')
    if z.dtype.kind not in 'iuf' or y.dtype.kind not in 'iuf' or not np.isfinite(z).all() or not np.isfinite(y).all():
        raise ValueError('principal coordinates must be finite real')
    if 16*y.shape[1]+z.nbytes+y.nbytes > budget:
        raise MemoryError('principal distance working memory exceeds budget')
    nearest = np.array([int(np.argmin(cdist(row[None, :], y.T))) for row in z.T])
    meta['Cluster'] = pd.Categorical(nearest+1)
    return dict(cells=meta, graph=None, edges=pd.DataFrame(columns=['from','to','weight']),
        embedding=pd.DataFrame(z.T.copy(), index=ids), principal_result=fit,
        preprocessing=prepared, parameters=dict(method='DDRTree', reused=principal is not None,
            actual_ddrtree_parameters=dict(fit.get('parameters', {})), explicitCluster=overwrite),
        diagnostics=dict(objective='nearest_principal_vertex', tie_policy='first_principal_index',
            nearest_vertex=nearest.tolist(), gamma_requested=None if principal is not None else 100.,
            ncenter_actual=y.shape[1], state_not_used=True))
