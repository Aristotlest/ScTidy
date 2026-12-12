"""Monocle3 kNN multigraph, CPM Leiden/Louvain and statistical partitions.

Modified Bio-Babel source; R-centered partition link correction documented in
licenses/monocle3. No leidenalg, upstream package, R runtime or dense cell square.
"""
from __future__ import annotations
import json
import os
from sctidy._utils.paths import PACKAGE_DIR
import subprocess
import sys
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import norm
from scipy.spatial import cKDTree
from sctidy.trajectory.monocle2_preprocessing import _integer, _flag
from sctidy.trajectory.monocle2_clustering import _links
from sctidy.trajectory.monocle3_preprocessing import _prepare, _collision, _target, _embedding
from sctidy.core._api_utils import accepts_sctidy_object
from sctidy.core._api_utils import resolve_reduction
from sctidy.core._threads import single_threaded
from sctidy.core._boundary import sctidy_io
from sctidy._utils.typing import Data

__all__ = ['cluster_monocle3_cells', 'compute_monocle3_partitions']


@sctidy_io
@single_threaded
def compute_monocle3_partitions(graph, membership, *, adjusted_p_value_cutoff=0.05):
    """R compute_partitions: unweighted multigraph links, normal SF, full Holm.

    Centered link magnitude is (observed/total - theta)/total, NOT observed/total.
    Only observed off-diagonal cluster pairs are stored. Missing pairs and
    diagonals cannot pass q<0.5: their upper-tail p >=0.5. Full K*K hypotheses
    still count in Holm, including diagonals, both triangles and absent edges;
    entries of a cluster without inter-cluster links have p = 0, as in R, and rank first.
    Storage O(cells + graph edges + observed cluster pairs), not K*K.

    Parameters
    ----------
    graph : required
        igraph ``Graph`` over cells (one vertex per cell).
    membership : required
        One nonmissing cluster label per vertex.
    adjusted_p_value_cutoff : default 0.05
        Threshold on the Holm-adjusted link p-value (R ``p.adjust`` default, monocle3
        ``qval_thresh``); must be in [0, 0.5).

    Returns
    -------
    dict with ``partitions`` (1-based partition per vertex), ``cluster_levels``, ``links``
    (DataFrame: source, target, observed, p_value, adjusted_p_value (Holm), centered_weight,
    significant), ``total_intercluster_links``, ``holm_hypotheses``, ``adjusted_p_value_cutoff``.

    Examples
    --------
    >>> from sctidy.trajectory.monocle3_clustering import compute_monocle3_partitions
    >>> partitions = compute_monocle3_partitions(cell_graph, cluster_labels)
    """
    if not np.isscalar(adjusted_p_value_cutoff) or not np.isfinite(adjusted_p_value_cutoff) or not 0 <= adjusted_p_value_cutoff < .5:
        raise ValueError('adjusted_p_value_cutoff must be in [0, 0.5)')
    labels = np.asarray(membership)
    if labels.ndim != 1 or len(labels) != graph.vcount() or pd.isna(labels).any():
        raise ValueError('membership must contain one nonmissing label per vertex')
    codes, levels = pd.factorize(labels, sort=True)
    n, k = len(codes), len(levels)
    if not n:
        raise ValueError('graph cannot be empty')
    m = sparse.csr_matrix((np.ones(n), (np.arange(n), codes)), shape=(n, k))
    links = (m.T @ graph.get_adjacency_sparse() @ m).tocsr().astype(float)
    links.setdiag(0); links.eliminate_zeros()
    degrees = np.asarray(links.sum(axis=1)).ravel()
    total = float(degrees.sum())
    coo = links.tocoo(); row, col, observed = coo.row, coo.col, coo.data
    if total > 0:
        theta = (degrees[row]/total)*(degrees[col]/total)
        centered = observed/total-theta
        variance = theta*(1-theta)/total
        with np.errstate(divide='ignore', invalid='ignore'):
            p = norm.sf(centered/np.sqrt(variance))
        p = np.where(variance == 0, np.where(centered > 0, 0., 1.), p)
        p = np.nan_to_num(p, nan=0.)
        # R pnorm_over_mat gives p = 0 where the null variance is 0 and the centred value is 0:
        # every K x K entry in the row or column of a cluster without inter-cluster links.
        # They add no edge (zero weight) but come first in Holm, lowering the multiplier of
        # every other entry. All other unrepresented p-values are >= 0.5; only smaller ones pass.
        isolated = int(np.count_nonzero(degrees == 0))
        n_zero = k*k - (k-isolated)**2
        q = np.ones(len(p)); eligible = np.flatnonzero(p < .5)
        order = eligible[np.argsort(p[eligible], kind='stable')]
        q[order] = np.minimum(1., np.maximum.accumulate(p[order]*(k*k-n_zero-np.arange(len(order)))))
        magnitude = centered/total
    else:
        p = q = magnitude = np.empty(0)
    accepted = (q <= adjusted_p_value_cutoff) & (magnitude != 0)
    from scipy.sparse.csgraph import connected_components
    sig = sparse.csr_matrix((np.ones(accepted.sum()), (row[accepted], col[accepted])), shape=(k, k))
    _, comp = connected_components(sig, directed=False)
    table = pd.DataFrame(dict(source=row, target=col, observed=observed,
                              p_value=p, adjusted_p_value=q, centered_weight=magnitude,
                              significant=accepted))
    return dict(partitions=comp[codes]+1, cluster_levels=np.asarray(levels),
                links=table, total_intercluster_links=total,
                holm_hypotheses=k*k, adjusted_p_value_cutoff=adjusted_p_value_cutoff)


def _neighbors(x, k, metric):
    if metric == 'cosine':
        length = np.linalg.norm(x, axis=1)
        if np.any(length == 0):
            raise ValueError('cosine neighbors require nonzero vectors')
        x = x/length[:, None]
    elif metric != 'euclidean':
        raise ValueError('metric must be explicitly euclidean or cosine')
    tree = cKDTree(x)
    nn = np.empty((len(x), k), dtype=int)
    for i, point in enumerate(x):
        d, _ = tree.query(point, k=k+1, workers=1)
        candidates = np.asarray(tree.query_ball_point(point, np.nextafter(float(np.max(d)), np.inf), workers=1))
        candidates = candidates[candidates != i]
        distance = np.linalg.norm(x[candidates]-point, axis=1)
        nn[i] = candidates[np.lexsort((candidates, distance))[:k]]
    return nn


@single_threaded
@accepts_sctidy_object
def cluster_monocle3_cells(data: Data, *, reduction, k=20, cluster_method='leiden',
                  n_iter=2, resolution=None, partition_adjusted_p_value_cutoff=0.05, weight=False,
                  metric='euclidean', random_seed=42, cluster_column='monocle3_clusters',
                  partition_column='monocle3_partitions', result_key='monocle3_clustering',
                  max_memory_bytes=1024**3, inplace=False) -> Data:
    """Exact kNN (self excluded by ID), source Jaccard multigraph, CPM or Louvain.

    Leiden intentionally uses unweighted CPM/unit node sizes (source semantics).
    Louvain uses Jaccard only when weight=True. Existing isolated worker preserves
    caller igraph/Python RNG state; fixed random_seed also applies to multiple trials.
    resolution with Louvain is rejected, never silently changes algorithm.

    Parameters
    ----------
    data : required
        AnnData or ``sctidy_object``.
    reduction : required
        Lowercase reduction name of the embedding to cluster (e.g. ``'monocle3_umap'``).
    k : default 20
        Number of nearest neighbors; must be smaller than the number of cells.
    cluster_method : default 'leiden'
        ``'leiden'`` (unweighted CPM, unit node sizes) or ``'louvain'``.
    n_iter : default 2
        Leiden: number of iterations (``n_iterations``); Louvain: number of trials, keeping the
        highest-modularity result (integer >= 1).
    resolution : default None
        Leiden CPM resolution (positive); ``None`` uses 0.0001. Must be ``None`` for Louvain.
    partition_adjusted_p_value_cutoff : default 0.05
        Holm-adjusted p-value threshold for partition links; in [0, 0.5).
    weight : default False
        Louvain only: use Jaccard edge weights. Leiden is always unweighted.
    metric : default 'euclidean'
        Neighbor metric: ``'euclidean'`` or ``'cosine'`` (cosine requires nonzero vectors).
    random_seed : default 42
        Seed for the community-detection worker.
    cluster_column : default 'monocle3_clusters'
        ``obs`` column for cluster labels (categorical, 1-based strings).
    partition_column : default 'monocle3_partitions'
        ``obs`` column for partition labels.
    result_key : default 'monocle3_clustering'
        ``uns`` key for neighbors, edges, weights, membership, partition statistics, diagnostics
        and parameters.
    max_memory_bytes : default 1024 ** 3
        Upper bound on estimated graph storage; exceeding it raises ``MemoryError``.
    inplace : default False
        If ``True``, write into ``data`` and return it; otherwise write into a copy.

    Returns
    -------
    AnnData (or ``sctidy_object``) with ``obs[cluster_column]``, ``obs[partition_column]`` and
    ``uns[result_key]`` added.

    Examples
    --------
    >>> from sctidy.trajectory.monocle3_clustering import cluster_monocle3_cells
    >>> clustered = cluster_monocle3_cells(adata, reduction='monocle3_umap', k=20, random_seed=42)
    """
    a = _prepare(data, inplace)
    _collision(a, obs=[cluster_column, partition_column], uns=[result_key])
    k = _integer(k, 'k', 1); random_seed = _integer(random_seed, 'random_seed')
    iterations = _integer(n_iter, 'n_iter', 1); _flag(weight, 'weight')
    budget = _integer(max_memory_bytes, 'max_memory_bytes', 1)
    embedding_key = resolve_reduction(a, reduction)
    x = _embedding(a, embedding_key)
    if k >= len(x):
        raise ValueError('k must be < number of cells')
    if 512*len(x)*k + 128*x.size > budget:
        raise MemoryError('estimated graph storage exceeds max_memory_bytes')
    if cluster_method not in ('leiden', 'louvain'):
        raise ValueError('cluster_method must be leiden or louvain')
    if cluster_method == 'louvain' and resolution is not None:
        raise ValueError('Louvain does not accept CPM resolution')
    res = .0001 if resolution is None else resolution
    if not np.isscalar(res) or not np.isfinite(res) or res <= 0:
        raise ValueError('resolution must be positive and finite')
    if not np.isfinite(partition_adjusted_p_value_cutoff) or not 0 <= partition_adjusted_p_value_cutoff < .5:
        raise ValueError('partition_adjusted_p_value_cutoff must be in [0, 0.5)')
    nn = _neighbors(x, k, metric)
    source, dest, weights = _links(nn, weight)
    import igraph as ig
    graph = ig.Graph(n=len(x), edges=list(zip(source.tolist(), dest.tolist())), directed=False)
    payload = dict(n=len(x), edges=graph.get_edgelist(), weights=weights.tolist(),
                   seed=random_seed, method=cluster_method, iterations=iterations, resolution=float(res))
    program = ('import json,sys; from sctidy.trajectory.monocle2_clustering import _partition_worker; '
               'print(json.dumps(_partition_worker(json.load(sys.stdin))))')
    # Make the sctidy package importable in the worker regardless of cwd
    # (source checkout or installed), mirroring monocle2_clustering.
    env = dict(os.environ)
    env['PYTHONPATH'] = os.path.dirname(PACKAGE_DIR) + os.pathsep + env.get('PYTHONPATH', '')
    run = subprocess.run([sys.executable, '-c', program], input=json.dumps(payload),
                         text=True, capture_output=True, check=True, env=env)
    fitted = json.loads(run.stdout)
    membership = np.asarray(fitted['membership'])+1
    partitions = compute_monocle3_partitions(graph, membership, adjusted_p_value_cutoff=partition_adjusted_p_value_cutoff)
    b = _target(a, inplace)
    b.obs[cluster_column] = pd.Categorical(membership.astype(str))
    b.obs[partition_column] = pd.Categorical(partitions['partitions'].astype(str))
    b.uns[result_key] = dict(embedding_key=embedding_key, neighbors=nn,
        edges=np.column_stack([source, dest]), weights=weights,
        membership=membership, partition_statistics=partitions, diagnostics=fitted,
        parameters=dict(k=k, cluster_method=cluster_method, n_iter=iterations,
            resolution=None if cluster_method == 'louvain' else float(res),
            seed=random_seed, weight=weight, metric=metric, partition_adjusted_p_value_cutoff=partition_adjusted_p_value_cutoff,
            tie_policy='distance_then_row_ID', self_exclusion='by_row_ID',
            leiden_objective='unweighted_CPM_unit_node_sizes'))
    return b
