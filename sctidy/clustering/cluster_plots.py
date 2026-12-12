"""Read-only transitions between adjacent clustering partitions on an explicit embedding.

The plotted overlay is ``sc_clustree_plotting.prepare_clustree_overlay`` /
``plot_clustree_overlay`` (R ``plot_clustree_overlay.R`` parity).

Arrows are partition intersections, never lineage or pseudotime. No clustering,
identity selection, plotting configuration or file output is performed here.
"""
from typing import NamedTuple
import numbers
import numpy as np
import pandas as pd
from sctidy.core.single_cell import _validate
from sctidy.core._api_utils import resolve_reduction, parse_resolution
from sctidy.core._threads import single_threaded

__all__ = ['ClusterTransitions', 'summarize_cluster_transitions']


class ClusterTransitions(NamedTuple):
    """``NamedTuple`` returned by ``summarize_cluster_transitions`` (manifest entry: kind
    ``NamedTuple``, fields ``nodes: pd.DataFrame``, ``edges: pd.DataFrame``).

    - Standard ``NamedTuple`` access: ``.nodes``, ``.edges``, tuple unpacking.

    Examples
    --------
    >>> from sctidy.clustering.cluster_plots import ClusterTransitions
    >>> transitions = ClusterTransitions(nodes=nodes, edges=edges)
    """
    nodes: pd.DataFrame
    edges: pd.DataFrame


def _input(data, prefix, reduction, dims):
    from sctidy.core.tidy_object import sctidy_object
    a = data.adata if isinstance(data, sctidy_object) else data
    _validate(a)
    if a.isbacked:
        raise ValueError('backed input requires explicit to_memory()')
    if not a.n_obs:
        raise ValueError('at least one cell is required')
    for value, name in ((prefix, 'prefix'),):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f'{name} must be a nonempty string')
    if (not isinstance(dims, (tuple, list, np.ndarray)) or len(dims) != 2
            or any(isinstance(d, (bool, np.bool_)) or not isinstance(d, numbers.Integral) or d < 0 for d in dims)
            or dims[0] == dims[1]):
        raise ValueError('dims must contain exactly two distinct zero-based integers')
    use_rep = resolve_reduction(a, reduction)
    rep = a.obsm[use_rep]
    if isinstance(rep, pd.DataFrame):
        if not rep.index.equals(a.obs_names) or not rep.columns.is_unique or 'obs_id' in rep.columns:
            raise ValueError('embedding DataFrame axes must align exactly and have unique non-obs_id columns')
        rep = rep.to_numpy()
    if (not isinstance(rep, np.ndarray) or rep.ndim != 2 or rep.shape[0] != a.n_obs
            or rep.dtype.kind not in 'iuf' or max(dims) >= rep.shape[1]):
        raise ValueError('embedding must be real numeric 2D with matching cells and selected dimensions')
    xy = np.asarray(rep[:, list(dims)], dtype=float)
    if not np.isfinite(xy).all():
        raise ValueError('selected embedding dimensions must be finite')
    columns = []
    for col in a.obs.columns:
        if not col.startswith(prefix):
            continue
        # scTidy resolution token only (scanpy_leiden_res_0_8 -> 0.8); other suffixes are ignored.
        resolution = parse_resolution(col[len(prefix):])
        if resolution is None:
            continue
        if not np.isfinite(resolution):
            raise ValueError('resolution suffix must be finite')
        columns.append((resolution, col))
    columns.sort()
    if len(columns) < 2 or len({r for r, _ in columns}) != len(columns):
        raise ValueError('at least two unique numeric resolutions are required')
    return a, xy, columns


@single_threaded
def summarize_cluster_transitions(data, *, prefix='scanpy_leiden_res_', reduction='umap', dims=(0, 1)):
    """Return observed nodes and unfiltered same-cell edges between adjacent resolutions.

    Columns are ``<prefix><r>`` with the scTidy resolution token ``r``
    (``scanpy_leiden_res_0_8`` -> 0.8); they sort numerically and other prefixed
    annotations are ignored. The default prefix matches the scTidy scanpy
    Leiden route; pass e.g. ``'seurat_leiden_igraph_res_'`` for ``find_clusters(route='seurat')``
    under the ``'sctidy'`` workflow.
    Raw cluster labels retain their identity (including numeric versus string labels).
    Node IDs are local integers; source/target IDs refer to nodes.node_id.

    Parameters
    ----------
    data : required
        In-memory AnnData or ``sctidy_object`` with at least one cell.
    prefix : default 'scanpy_leiden_res_'
        Prefix of the clustering columns; e.g. ``'seurat_leiden_igraph_res_'`` for
        ``find_clusters(route='seurat')`` output under the ``'sctidy'`` workflow. Columns without a
        resolution token are ignored.
    reduction : default 'umap'
        Embedding in ``obsm`` (resolved like other scTidy reductions) used for node positions.
    dims : default (0, 1)
        Two distinct zero-based embedding dimensions; values must be finite.

    Returns
    -------
    ``ClusterTransitions`` with ``nodes`` (``node_id``, ``column``, ``resolution``, ``cluster``,
    ``label``, ``n_cells``, ``x``, ``y``) and ``edges`` (``source``, ``target``, ``n_shared``,
    ``outgoing_proportion``, ``incoming_proportion``).

    Examples
    --------
    >>> from sctidy.clustering.cluster_plots import summarize_cluster_transitions
    >>> transitions = summarize_cluster_transitions(adata, prefix='seurat_leiden_igraph_res_', reduction='umap')
    """
    a, xy, columns = _input(data, prefix, reduction, dims)
    nodes, partitions = [], []
    for resolution, column in columns:
        labels = a.obs[column]
        if labels.isna().any():
            raise ValueError(f'missing cluster assignments in {column}')
        # Typed keys avoid collisions between e.g. numeric 1 and string "1".
        keys, codes, raw = {}, [], []
        for label in labels:
            if not isinstance(label, (str, numbers.Real, np.bool_)):
                raise ValueError('cluster labels must be scalar strings or real numbers')
            if isinstance(label, numbers.Real) and not np.isfinite(label):
                raise ValueError('numeric cluster labels must be finite')
            key = (type(label), label)
            if key not in keys:
                keys[key] = len(keys)
                raw.append(label)
            codes.append(keys[key])
        codes = np.array(codes)
        ids = []
        for code, label in enumerate(raw):
            mask = codes == code
            # Scale before summation to avoid overflow for large finite coordinates.
            mean = (xy[mask] / mask.sum()).sum(axis=0)
            node_id = len(nodes)
            ids.append(node_id)
            nodes.append((node_id, column, resolution, label, str(label), int(mask.sum()), *mean))
        partitions.append(np.asarray(ids)[codes])
    node_table = pd.DataFrame(nodes, columns=['node_id', 'column', 'resolution', 'cluster',
                                              'label', 'n_cells', 'x', 'y'])
    edges = []
    for source, target in zip(partitions, partitions[1:]):
        pairs, counts = np.unique(np.column_stack((source, target)), axis=0, return_counts=True)
        for (s, t), count in zip(pairs, counts):
            edges.append((int(s), int(t), int(count), count / nodes[s][5], count / nodes[t][5]))
    edge_table = pd.DataFrame(edges, columns=['source', 'target', 'n_shared',
                                              'outgoing_proportion', 'incoming_proportion'])
    return ClusterTransitions(node_table, edge_table)
