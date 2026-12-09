"""Explicit 7.1 subcluster routes over existing native Python adapters.

Both routes return independent selected-cell objects; no parent writeback.
See docs/SUBCLUSTER_WORKFLOW.md for scientific and ownership boundaries.
"""
from collections.abc import Sequence
import numbers
import numpy as np
import pandas as pd

import anndata as ad
from sctidy import dimensionality as _dim
from sctidy import scanpy_workflow as _prep
from sctidy.sc_integration import _copy_uns, _mapping, run_harmony as _harmony
from sctidy.sc_clustering import _name
from sctidy.single_cell import subset, _writable
from sctidy._threads import single_threaded


def _detach(a):
    a.obs = _copy_uns(a.obs)
    a.var = _copy_uns(a.var)
    if a.raw is not None:
        frame = _copy_uns(a.raw.var)
        for key in frame:
            a.raw.var[key] = frame[key]
    for axis in ('obsm', 'varm'):
        for key, value in list(getattr(a, axis).items()):
            if isinstance(value, pd.DataFrame):
                getattr(a, axis)[key] = _copy_uns(value)
    a.uns = _copy_uns(a.uns)
    return a


def _label(value):
    if isinstance(value, str) and value.strip():
        return ('str', value)
    if isinstance(value, numbers.Real) and not isinstance(value, (bool, np.bool_)) and np.isfinite(value):
        return ('numeric', value)
    raise ValueError('group labels must be nonblank strings or finite non-bool numbers')


def _selection(data, groupby, groups):
    from sctidy.sc_tidy_object import sctidy_object
    wrapped = isinstance(data, sctidy_object)
    a = data.adata if wrapped else data
    _writable(a, True)
    root = _mapping(a.uns.get('sctidy', {}), 'sctidy')
    for name in ('defaults', 'reductions', 'sources', 'dimensionality', 'subcluster'):
        _mapping(root.get(name, {}), name)
    if not isinstance(groupby, str) or groupby not in a.obs:
        raise ValueError('groupby must explicitly name an existing obs column')
    if isinstance(groups, (str, bytes)) or not isinstance(groups, Sequence) or not groups:
        raise ValueError('groups must be a nonempty sequence')
    wanted = [_label(v) for v in groups]
    if len(set(wanted)) != len(wanted):
        raise ValueError('groups must be unique')
    labels = [None if pd.api.types.is_scalar(v) and pd.isna(v) else _label(v) for v in a.obs[groupby]]
    if not set(wanted).issubset(set(labels)):
        raise ValueError('requested groups must all occur in groupby')
    ids = a.obs_names[[v in wanted for v in labels]]
    return a, ids, wrapped


def _outputs(a, names):
    if len(names) != len(set(names)):
        raise ValueError('output names collide')
    root = _mapping(a.uns.get('sctidy', {}), 'sctidy')
    # Protect declared future slots too, including identities and registry sources.
    def referenced(value):
        if isinstance(value, str):
            return value in names or value in ['layer:' + n for n in names]
        if isinstance(value, dict):
            return any(k in names or referenced(v) for k, v in value.items())
        if isinstance(value, (tuple, list)):
            return any(referenced(v) for v in value)
        return False
    if referenced(root):
        raise ValueError('output name is already referenced by a registry')
    for name in names:
        for axis in ('obs', 'var', 'uns', 'obsm', 'varm', 'obsp', 'varp', 'layers'):
            if name in getattr(a, axis):
                raise ValueError(f'output name {name!r} collides with inherited {axis}')


def _resolutions(prefix, resolutions):
    _name(prefix, 'cluster_prefix')
    if isinstance(resolutions, (str, bytes)) or not isinstance(resolutions, Sequence):
        raise ValueError('resolutions must be a nonempty sequence')
    values = [_prep._positive_real(v, 'resolution') for v in resolutions]
    from sctidy._api_utils import cluster_column
    keys = [cluster_column('scanpy', 'leiden', v, prefix=prefix) for v in values]
    # Resolutions equal to 12 significant digits stay rejected (pre-2026-11-25 rule).
    if not values or len(set(keys)) != len(keys) or len({format(v, '.12g') for v in values}) != len(values):
        raise ValueError('resolutions must be nonempty with unique formatted names')
    return values, keys


def _finish(child, wrapped, *, mode, groupby, groups, parent_n_obs, seed, **config):
    _detach(child)  # backend native copies can alias pandas cells deep in uns.
    child.uns.setdefault('sctidy', {})['subcluster'] = dict(
        mode=mode, groupby=groupby, groups=list(groups), parent_n_obs=parent_n_obs,
        child_n_obs=child.n_obs, cell_ids=child.obs_names.to_numpy(copy=True),
        random_state=seed, parent_modified=False, **config)
    if wrapped:
        from sctidy.sc_tidy_object import sctidy_object
        return sctidy_object(child)
    return child


@single_threaded
def find_subclusters(data, *, groupby, groups, neighbors_key, resolutions,
                     cluster_prefix='subcluster', random_seed=42):
    """Leiden on an exact induced existing graph; no graph/UMAP recomputation.

    Groups form one joint target population. A positive induced graph is required;
    isolated vertices are passed to igraph unchanged. Parent remains untouched.
    Label columns are ``{cluster_prefix}_scanpy_leiden_res_{r}`` (default
    ``subcluster_scanpy_leiden_res_0_5``).

    Parameters
    ----------
    data : required
        AnnData or sctidy_object (same type returned).
    groupby : required
        Existing obs column holding group labels.
    groups : required
        Nonempty sequence of unique labels (nonblank strings or finite numbers) that all occur in
        ``groupby``; at least two cells must be selected.
    neighbors_key : required
        Existing neighbours graph key in the parent.
    resolutions : required
        Nonempty sequence of positive resolutions with unique formatted names.
    cluster_prefix : default 'subcluster'
        Prefix of label columns ``<cluster_prefix>_scanpy_leiden_res_<r>``; names must not collide
        with existing slots.
    random_seed : default 42
        Integer seed in [0, 2**32-1].

    Returns
    -------
    Child object of the input type with one categorical label column per resolution and the
    subcluster record.

    Examples
    --------
    >>> from sctidy.sc_subcluster import find_subclusters
    >>> adata = find_subclusters(adata, groupby='celltype', groups=['T cell'], neighbors_key='neighbors', resolutions=[0.3, 0.5])
    """
    a, ids, wrapped = _selection(data, groupby, groups)
    seed = _prep._positive_int(random_seed, 'random_seed', minimum=0, maximum=2**32-1)
    values, keys = _resolutions(cluster_prefix, resolutions)
    _outputs(a, keys)
    _dim._graphs(a, neighbors_key)  # full family, including nonselected cells
    if len(ids) < 2:
        raise ValueError('direct requires at least two selected cells')
    child = _detach(subset(a, obs_ids=ids))
    _dim._graphs(child, neighbors_key)  # rejects empty induced connectivity
    child = _dim._cluster_scanpy_resolutions(child, neighbors_key=neighbors_key,
        resolutions=values, cluster_prefix=cluster_prefix, random_seed=seed, inplace=True)
    return _finish(child, wrapped, mode='direct', groupby=groupby, groups=groups,
        parent_n_obs=a.n_obs, seed=seed, neighbors_key=neighbors_key,
        cluster_keys=keys, embedding_semantics='inherited_full_context',
        graph_semantics='exact_induced_parent_graph', integration_method='not_run')


@single_threaded
def rerun_subclustering(data, *, groupby, groups, counts_source, resolutions,
                       n_top_genes, n_comps, n_neighbors, output_prefix='subcluster',
                       target_sum=10000.0, scale=False, allow_dense=False,
                       max_dense_bytes=20_000_000_000, integration_method='none', batch_column=None,
                       harmony_n_clusters=None, min_dist=0.5, spread=1.0, random_seed=42,
                       hvg_flavor='scanpy'):
    """Reprocess explicit subset counts through lognorm/HVG/PCA/[Harmony]/graph.

    Scaling is optional and never regresses metadata. Local HVG statistics use
    the output prefix, preserving inherited HVG flags and statistics. Output namespace must be entirely unused across all slots.
    Single-batch Harmony requests raise; choose integration_method='none'.
    Label columns are ``{output_prefix}_scanpy_leiden_res_{r}``; the other
    output slots keep ``{output_prefix}_<slot>`` names (``_pca``, ``_umap``, ...).

    hvg_flavor='scanpy' (default) ranks log-normalized dispersion. 'seurat'
    ranks clipped standardized variance of the selected subset's raw counts
    (loess span 0.3), the algorithm of Seurat FindVariableFeatures("vst");
    it requires scikit-misc and no fallback is attempted.

    Parameters
    ----------
    data : required
        AnnData or sctidy_object (same type returned).
    groupby : required
        Existing obs column holding group labels.
    groups : required
        Nonempty sequence of unique labels that all occur in ``groupby``; at least four cells must
        be selected.
    counts_source : required
        Integer count source (``'X'``, ``'layer:<key>'`` or ``'raw'`` with the main var axis);
        sources registered as non-counts are rejected.
    resolutions : required
        Nonempty sequence of positive resolutions with unique formatted names.
    n_top_genes : required
        Integer number of HVGs in [2, n_vars].
    n_comps : required
        Positive integer PCs, below ``min(n_selected_cells, n_top_genes)``.
    n_neighbors : required
        Integer in [2, n_selected_cells-1].
    output_prefix : default 'subcluster'
        Prefix for every output slot and label column.
    target_sum : default 10000.0
        Library-size target for ``normalize_log1p``.
    scale : default False
        Bool; scale the HVGs (``scale_data``) before PCA.
    allow_dense : default False
        Bool forwarded to ``scale_data`` (used only when ``scale=True``).
    max_dense_bytes : default 20_000_000_000
        Dense-memory limit in bytes forwarded to ``scale_data`` (used only when ``scale=True``).
    integration_method : default 'none'
        ``'none'`` or ``'harmony'`` (run ``run_harmony`` on the subset PCA).
    batch_column : default None
        Obs column with at least two batches among selected cells; required for, and only allowed
        with, ``'harmony'``.
    harmony_n_clusters : default None
        ``n_clusters`` forwarded to ``run_harmony``; only allowed with ``'harmony'``.
    min_dist : default 0.5
        UMAP ``min_dist``.
    spread : default 1.0
        UMAP ``spread``.
    random_seed : default 42
        Integer seed in [0, 2**32-1] shared by PCA, Harmony, graph, clustering and UMAP.
    hvg_flavor : default 'scanpy'
        ``'scanpy'`` (log-normalised dispersion) or ``'seurat'`` (Seurat ``vst`` on subset raw
        counts; requires scikit-misc, no fallback).

    Returns
    -------
    Child object of the input type with fresh local layers, HVG columns, PCA (and Harmony), graph,
    label columns, UMAP and the subcluster record.

    Examples
    --------
    >>> from sctidy.sc_subcluster import rerun_subclustering
    >>> adata = rerun_subclustering(adata, groupby='celltype', groups=['T cell'], counts_source='layer:counts', resolutions=[0.3, 0.5], n_top_genes=2000, n_comps=30, n_neighbors=15)
    """
    a, ids, wrapped = _selection(data, groupby, groups)
    seed = _prep._positive_int(random_seed, 'random_seed', minimum=0, maximum=2**32-1)
    _name(output_prefix, 'output_prefix')
    values, keys = _resolutions(output_prefix, resolutions)
    _prep._bool(scale, 'scale'); _prep._bool(allow_dense, 'allow_dense')
    if integration_method not in ('none', 'harmony'):
        raise ValueError("integration_method must be 'none' or 'harmony'")
    if integration_method == 'none' and (batch_column is not None or harmony_n_clusters is not None):
        raise ValueError('batch_column/harmony_n_clusters require integration_method=harmony')
    if integration_method == 'harmony':
        if not isinstance(batch_column, str) or batch_column not in a.obs:
            raise ValueError('Harmony requires explicit batch_column')
        from sctidy.sc_integration import _batch
        _batch(a.obs.loc[ids, batch_column])  # validates >=2 observed batches
    if hvg_flavor == 'seurat_v3':
        raise ValueError("hvg_flavor='seurat_v3' was renamed: use hvg_flavor='seurat' (Seurat vst); "
                         "hvg_flavor='scanpy' is the dispersion rule (formerly 'seurat', still the default)")
    if hvg_flavor not in ('scanpy', 'seurat'):
        raise ValueError("hvg_flavor must be 'scanpy' or 'seurat'; no automatic fallback")
    if len(ids) < 4:
        raise ValueError('rerun requires at least four selected cells for UMAP')
    _prep._positive_int(n_top_genes, 'n_top_genes', minimum=2, maximum=a.n_vars)
    _prep._positive_int(n_comps, 'n_comps', maximum=min(len(ids), n_top_genes)-1)
    _prep._positive_int(n_neighbors, 'n_neighbors', minimum=2, maximum=len(ids)-1)
    _prep._same_axis(a, counts_source)
    from sctidy.sample_analysis import _counts
    _counts(a, counts_source)
    # Reject declared non-count sources even if their numeric values are integers.
    source_info = a.uns.get('sctidy', {}).get('sources', {}).get(counts_source, {})
    if isinstance(source_info, dict) and source_info.get('kind', 'counts') != 'counts':
        raise ValueError('counts_source is registered as non-counts')
    log = output_prefix + '_lognorm'
    scaled = output_prefix + '_scaled'
    pca = output_prefix + '_pca'
    harmony = 'X_' + output_prefix + '_harmony'
    neighbors = output_prefix + '_neighbors'
    umap = output_prefix + '_umap'
    names = keys + [log, pca, 'X_'+pca, neighbors, neighbors+'_distances',
                    neighbors+'_connectivities', umap, 'X_'+umap]
    if hvg_flavor == 'scanpy':
        hvg_columns = ['highly_variable', 'means', 'dispersions', 'dispersions_norm']
    else:
        hvg_columns = ['highly_variable', 'means', 'variances', 'variances_norm',
                       'highly_variable_rank', 'highly_variable_nbatches']
    mask = output_prefix + '_highly_variable'
    hvg_key = output_prefix + '_hvg'
    names += [hvg_key] + [output_prefix + '_' + k for k in hvg_columns]
    if scale: names.append(scaled)
    if integration_method == 'harmony': names.append(harmony)
    _outputs(a, names)
    child = _detach(subset(a, obs_ids=ids))
    child = _prep.normalize_log1p(child, source=counts_source, target_sum=target_sum,
        layer=log, set_x=False, flavor='scanpy', inplace=True)
    # Isolate the native HVG family, then install namespaced flags/statistics.
    # This preserves inherited parent flags instead of silently deleting them.
    hvg = ad.AnnData(X=None, obs=pd.DataFrame(index=child.obs_names),
                     var=pd.DataFrame(index=child.var_names))
    if hvg_flavor == 'scanpy':
        hvg.layers[log] = child.layers[log]
        hvg_source = 'layer:' + log
    else:
        # vst-equivalent: raw counts of the selected subset only.
        sub_counts, _ = _counts(child, counts_source)
        hvg.layers['counts'] = sub_counts
        hvg_source = 'layer:counts'
    hvg = _prep.select_highly_variable(hvg, source=hvg_source, flavor=hvg_flavor,
        n_top_genes=n_top_genes, batch_column=None, inplace=True)
    for key in hvg.var:
        child.var[output_prefix + '_' + key] = hvg.var[key].copy()
    child.uns[hvg_key] = _copy_uns(hvg.uns['hvg'])
    config = _copy_uns(hvg.uns['sctidy']['scanpy_workflow']['select_highly_variable'])
    config.update(mask_var=mask, hvg_key=hvg_key, output_prefix=output_prefix)
    child.uns['sctidy']['scanpy_workflow']['select_highly_variable'] = config
    source = 'layer:' + log
    if scale:
        child = _prep.scale_data(child, source=source, layer=scaled, mask_var=mask,
            allow_dense=allow_dense, max_dense_bytes=max_dense_bytes, flavor='scanpy', inplace=True)
        source = 'layer:' + scaled
    child = _dim.run_pca(child, source=source, n_comps=n_comps,
        mask_var=mask, key_added=pca, random_seed=seed, inplace=True)
    rep = 'X_' + pca
    if integration_method == 'harmony':
        # Public APIs take the lowercase reduction name of obsm['X_<name>'].
        child = _harmony(child, batch_column=batch_column, reduction=rep[2:].lower(),
            key_added=harmony, n_clusters=harmony_n_clusters, random_seed=seed, inplace=True)
        rep = harmony
    child = _dim._build_scanpy_neighbors(child, reduction=rep[2:].lower(), n_neighbors=n_neighbors,
        key_added=neighbors, random_seed=seed, inplace=True)
    child = _dim._cluster_scanpy_resolutions(child, neighbors_key=neighbors,
        resolutions=values, cluster_prefix=output_prefix, random_seed=seed, inplace=True)
    child = _dim.run_scanpy_umap(child, neighbors_key=neighbors, key_added=umap,
        min_dist=min_dist, spread=spread, random_seed=seed, inplace=True)
    return _finish(child, wrapped, mode='rerun', groupby=groupby, groups=groups,
        parent_n_obs=a.n_obs, seed=seed, counts_source=counts_source,
        integration_method=integration_method, batch_column=batch_column,
        cluster_keys=keys, neighbors_key=neighbors, use_rep=rep,
        embedding_semantics='fresh_local_umap_other_embeddings_inherited',
        graph_semantics='fresh_local_neighbors', scaled=bool(scale))


@single_threaded
def run_subcluster_workflow(data, *, mode, groupby, groups, resolutions,
                            random_seed=42, **route_parameters):
    """Dispatch exact direct/rerun mode; route-specific parameters stay explicit.

    See find_subclusters and rerun_subclustering for route signatures. Invalid or
    irrelevant route keywords raise TypeError, rather than being silently ignored.

    Parameters
    ----------
    data : required
        AnnData or sctidy_object.
    mode : required
        ``'direct'`` (``find_subclusters``) or ``'rerun'`` (``rerun_subclustering``).
    groupby : required
        Existing obs column holding group labels.
    groups : required
        Labels selecting the target cells.
    resolutions : required
        Nonempty sequence of positive resolutions.
    random_seed : default 42
        Integer seed in [0, 2**32-1].
    **route_parameters
        Forwarded to ``find_subclusters`` (``mode='direct'``) or ``rerun_subclustering``
        (``mode='rerun'``).

    Returns
    -------
    The child object returned by the selected route.

    Examples
    --------
    >>> from sctidy.sc_subcluster import run_subcluster_workflow
    >>> adata = run_subcluster_workflow(adata, mode='direct', groupby='celltype', groups=['T cell'], resolutions=[0.3, 0.5], neighbors_key='neighbors')
    """
    if mode not in ('direct', 'rerun'):
        raise ValueError("mode must be exactly 'direct' or 'rerun'")
    engine = find_subclusters if mode == 'direct' else rerun_subclustering
    return engine(data, groupby=groupby, groups=groups, resolutions=resolutions,
                  random_seed=random_seed, **route_parameters)
