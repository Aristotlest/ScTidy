"""Explicit native AnnData PCA, neighbors, UMAP, clustering and diffusion-map adapters.

``build_neighbors`` and ``find_clusters`` are shared by the Scanpy and Seurat
routes (``route``); the Seurat implementations live in
``sc_snn_clustering``.

Scanpy is imported only at call time. Configuration records are latest values,
not dependency tracking or evidence of biological validity. P1 private helpers
supply validation and ordinary nested-metadata isolation boundaries.
"""
from collections.abc import Sequence
import contextlib
from copy import deepcopy
import functools
import importlib.util
import inspect
import numbers
import warnings

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

from sctidy.single_cell import _writable, _columns, _copy_metadata
from sctidy.scanpy_workflow import _source
from sctidy._checks import _bool_flag as _bool, _positive_int, _positive_real, _require_backend
from sctidy._adata_utils import _same_axis, _target, _warn_downstream, _selected_csr_columns, _selected_csr_dense
from sctidy._api_utils import accepts_sctidy_object, single_cell_only, cluster_column
from sctidy._api_utils import record_cluster_columns, cluster_collision_error, graph_reduction
from sctidy._api_utils import neighbors_graph_type
from sctidy._api_utils import resolve_reduction
from sctidy._threads import SKIP_PACKAGE_FRAMES, single_threaded
from sctidy import _workflow
from sctidy._typing import Data

_OPERATIONS = {'run_pca': 'pca', 'build_neighbors': 'neighbors',
               'run_umap': 'umap', 'cluster_leiden': 'leiden',
               'cluster_louvain': 'louvain', 'run_diffusion_map': 'diffmap'}
#: cluster_method -> (operation, flavor, implementation) of the scTidy scanpy route.
#: 'leiden'/'louvain' are the igraph defaults of scTidy; the '_leidenalg' and
#: '_vtraag' methods are the default flavors of scanpy ``tl.leiden``/``tl.louvain``.
CLUSTER_METHODS = {
    'leiden': ('cluster_leiden', 'igraph', 'igraph community_leiden'),
    'leiden_leidenalg': ('cluster_leiden', 'leidenalg', 'leidenalg RBConfigurationVertexPartition'),
    'louvain': ('cluster_louvain', 'igraph', 'igraph community_multilevel'),
    'louvain_vtraag': ('cluster_louvain', 'vtraag', 'louvain (vtraag) RBConfigurationVertexPartition'),
}
#: (operation, flavor) -> cluster_method.
_FLAVOR_METHODS = {(op, flavor): name for name, (op, flavor, _) in CLUSTER_METHODS.items()}
#: leidenalg and louvain take a C int seed.
_C_SEED_MAX = 2**31 - 1
_RESERVED = {'pca', 'neighbors', 'umap', 'log1p', 'hvg', 'sctidy'}


def _start(adata, operation, key, seed, overwrite, copy):
    _bool(overwrite, 'overwrite')
    _bool(copy, 'copy')
    _writable(adata, copy)
    seed = _positive_int(seed, 'random_seed', minimum=0, maximum=2**32 - 1)
    kind = _OPERATIONS[operation]
    if (not isinstance(key, str) or not key.strip() or
            any(c.isspace() for c in key) or key in _RESERVED - {kind}):
        raise ValueError(f'key_added must be nonblank without whitespace; reserved keys: {_RESERVED - {kind}}')
    root = adata.uns.get('sctidy', {})
    if not isinstance(root, dict):
        raise ValueError("uns['sctidy'] must be a dict")
    workflow = root.get('dimensionality', {})
    if not isinstance(workflow, dict):
        raise ValueError("uns['sctidy']['dimensionality'] must be a dict")
    for op in _OPERATIONS:
        old = workflow.get(op, {})
        if not isinstance(old, dict):
            raise ValueError(f'dimensionality {op} configuration must be a dict')
        if op != operation and old.get('key_added') == key:
            raise ValueError('key_added belongs to another dimensionality operation')
    if key in adata.uns:
        old = adata.uns[key]
        if not isinstance(old, dict):
            raise ValueError('existing output uns must be a dict')
        declared = old.get('sctidy_kind')
        if declared is not None and declared != kind:
            raise ValueError('key_added belongs to a different sctidy_kind')
        if declared is None and not _native_schema(old, kind):
            raise ValueError('existing uns is not a compatible native output structure')
    return seed


def _native_schema(value, kind):
    if not isinstance(value.get('params'), dict):
        return False
    if kind == 'pca':
        return 'variance' in value and 'variance_ratio' in value
    if kind == 'neighbors':
        return all(isinstance(value.get(k), str) for k in ('distances_key', 'connectivities_key'))
    if kind == 'umap':
        return all(k in value['params'] for k in ('a', 'b'))
    if kind == 'diffmap':
        return 'stdev' in value
    if kind == 'louvain':
        return all(k in value['params'] for k in ('resolution', 'random_state'))
    return all(k in value['params'] for k in ('resolution', 'random_state', 'n_iterations'))


def _conflict(adata, families, overwrite):
    if not overwrite and any(key in getattr(adata, axis) for axis, key in families):
        raise ValueError('existing output family requires overwrite=True')


def _neighbors_ownership(adata, key, dk, ck):
    """Occupied canonical slots require exclusive explicit target references."""
    old = adata.uns.get(key, {})
    for field, name in (('distances_key', dk), ('connectivities_key', ck)):
        if name not in adata.obsp:
            continue
        if not _native_schema(old, 'neighbors') or old.get(field) != name:
            raise ValueError('unowned graph output cannot be overwritten')
        for owner, info in adata.uns.items():
            if owner != key and isinstance(info, dict) and any(
                    info.get(ref) == name for ref in ('distances_key', 'connectivities_key')):
                raise ValueError(f'graph output {name!r} is referenced by another owner {owner!r}')


def _numeric(value, label):
    if not (isinstance(value, np.ndarray) or sparse.issparse(value)):
        raise TypeError(f'{label} must be numpy dense or scipy sparse')
    if value.ndim != 2 or value.dtype.kind not in 'iuf':
        raise ValueError(f'{label} must be 2D real non-bool numeric')
    # Cast before canonicalization; inspect logical values without touching input.
    if sparse.issparse(value):
        result = sparse.csr_matrix(value, dtype=np.float64, copy=True)
        result.sum_duplicates()
        result.sort_indices()
        values = result.data
    else:
        result = np.array(value, dtype=np.float64, copy=True)
        values = result
    if not np.isfinite(values).all():
        raise ValueError(f'{label} must be finite')
    return result


def _check_finite_rows(value, label, rows=4096):
    """Old ``_numeric`` finiteness (cast to float64) without a whole-matrix copy."""
    for start in range(0, value.shape[0], rows):
        if not np.isfinite(np.asarray(value[start:start + rows], dtype=np.float64)).all():
            raise ValueError(f'{label} must be finite')


def _pca_prepare(value, label):
    """Validate a PCA source like ``_numeric`` (type, dtype, finiteness) without a dense copy.

    Returns ``(kind, matrix, columns, owned)`` for ``_pca_select``:
    ``'selected_csr'`` for a ``scale_data(mask_var=...)`` CSR layer,
    ``'sparse'`` (a canonical float64 CSR: the source itself, or its
    canonicalized copy as before, ``owned=True``) or ``'dense'`` (the source).
    """
    if not (isinstance(value, np.ndarray) or sparse.issparse(value)):
        raise TypeError(f'{label} must be numpy dense or scipy sparse')
    if value.ndim != 2 or value.dtype.kind not in 'iuf':
        raise ValueError(f'{label} must be 2D real non-bool numeric')
    columns = _selected_csr_columns(value)
    if columns is not None or (sparse.issparse(value) and value.format == 'csr'
                               and value.dtype == np.float64 and value.has_canonical_format):
        if not np.isfinite(value.data).all():
            hint = ('' if columns is None else
                    "; NaN rows in a scaled layer imported from Seurat are cells missing from its "
                    "scale.data (uns['sctidy']['import']['scale_data']['missing_cells']): rescale "
                    "with scale_data or subset those cells")
            raise ValueError(f'{label} must be finite{hint}')
        return ('selected_csr' if columns is not None else 'sparse'), value, columns, False
    if sparse.issparse(value):
        return 'sparse', _numeric(value, label), None, True
    _check_finite_rows(value, label)
    return 'dense', value, None, False


def _pca_select(prepared, mask, label):
    """PCA input over the selected features only, as scanpy formerly received it.

    The former code copied the whole source (``_numeric``) and let AnnData
    subset ``mask``. Here only the selected columns are copied, with the same
    values, dtype, storage and memory layout as that subset: dense sources give
    the F-ordered ``source[:, mask]``; a ``scale_data(mask_var=...)`` CSR layer
    gives its dense equivalent (scanpy's dense PCA path, exactly as the former
    dense scaled layer); other sparse sources stay sparse (scanpy's sparse
    path). Without ``mask`` the input is a copy over all features as before.
    """
    kind, value, columns, owned = prepared
    if kind == 'selected_csr':
        if mask is None:
            return _selected_csr_dense(value, columns, None, order='C')
        return _selected_csr_dense(value, columns, np.flatnonzero(mask), order='F')
    if mask is None:
        return value if owned else _numeric(value, label)
    features = np.flatnonzero(mask)
    if kind == 'sparse':
        return value[:, features]
    return np.asarray(value)[:, features].astype(np.float64, copy=False)


def _array(value, shape, label):
    if not isinstance(value, np.ndarray) or value.shape != shape:
        raise ValueError(f'invalid {label} shape')
    return _numeric(value, label)


def _graph(value, n, label, symmetric=False, positive=False):
    if not sparse.issparse(value):
        raise ValueError(f'{label} must be sparse')
    graph = _numeric(value, label)
    if graph.shape != (n, n) or (graph.data < 0).any():
        raise ValueError(f'{label} must be nonnegative with shape (n_obs, n_obs)')
    if positive and not (graph.data > 0).any():
        raise ValueError(f'{label} must contain positive connections')
    delta = graph - graph.T if symmetric else None
    if symmetric and delta.nnz and np.max(np.abs(delta.data)) > 1e-7:
        raise ValueError(f'{label} must be symmetric within 1e-7')
    return graph


def _graphs(adata, key, umap=False):
    if not isinstance(key, str) or not key.strip() or key not in adata.uns:
        raise ValueError('neighbors_key must explicitly name an existing neighbors dict')
    info = adata.uns[key]
    if not isinstance(info, dict):
        raise ValueError('neighbors metadata must be a dict')
    if info.get('sctidy_kind', 'neighbors') != 'neighbors':
        raise ValueError('neighbors_key refers to another result kind')
    graphs = {}
    for field in ('distances_key', 'connectivities_key'):
        name = info.get(field)
        if not isinstance(name, str) or not name or name not in adata.obsp:
            raise ValueError(f'neighbors metadata needs explicit existing {field}')
        graphs[name] = _graph(adata.obsp[name], adata.n_obs, field,
                              symmetric=field == 'connectivities_key', positive=field == 'connectivities_key')
    if info['distances_key'] == info['connectivities_key']:
        raise ValueError('distance and connectivity graph references must be distinct')
    if umap and (not isinstance(info.get('params'), dict) or info['params'].get('method') != 'umap'):
        raise ValueError("UMAP requires neighbors params method='umap'; graph algorithm is not guessed")
    temp = ad.AnnData(X=None, obs=pd.DataFrame(index=adata.obs_names),
                      var=pd.DataFrame(index=adata.var_names))
    for name, graph in graphs.items():
        temp.obsp[name] = graph
    temp.uns[key] = deepcopy(info)
    if umap:
        # Scanpy 1.11 asks for a representation even with random initialization.
        # With init=random, densmap=False, it is not used by umap-learn. X=None
        # avoids importing either the source matrix or a stale embedding/PCA.
        temp.uns[key]['params']['use_rep'] = 'X'
        temp.uns[key]['params']['n_pcs'] = None
    return temp


# scanpy 1.11.3 + pynndescent 0.7.0 + scipy 1.15: when scanpy builds its own
# PyNNDescentTransformer (scanpy/neighbors/__init__.py:655-660, 698-710), the
# transformer returns a scipy ``csr_array`` and scanpy then calls
# ``D.getnnz(axis=1)`` (scanpy/neighbors/_common.py:131), which scipy 1.15 sparse
# arrays lack, so every pynndescent kNN (e.g. euclidean n_obs >= 8192) fails.
# ``_scanpy_neighbors`` passes scanpy's ``transformer=`` an instance of the same
# class, built with exactly scanpy's kwds, whose output is a ``csr_matrix``.
@functools.cache
def _csr_pynndescent_class():
    from pynndescent import PyNNDescentTransformer

    def as_csr_matrix(graph):
        return graph if isinstance(graph, sparse.csr_matrix) else sparse.csr_matrix(graph)

    class _CsrMatrixPyNNDescentTransformer(PyNNDescentTransformer):
        """PyNNDescentTransformer returning ``scipy.sparse.csr_matrix`` graphs."""

        def transform(self, X, y=None):
            return as_csr_matrix(super().transform(X, y=y))

        def fit_transform(self, X, y=None, **fit_params):
            return as_csr_matrix(super().fit_transform(X, y=y, **fit_params))

    return _CsrMatrixPyNNDescentTransformer


def _scanpy_knn_transformer(sc, adata, args):
    """The csr_matrix PyNNDescent transformer scanpy would build for ``args``, else None.

    ``args`` are the bound ``sc.pp.neighbors`` arguments with scanpy defaults applied.
    Mirrors scanpy 1.11.3 ``Neighbors.compute_neighbors``/``_handle_transformer``.
    """
    n_obs = adata.n_obs
    knn, metric = args['knn'], args['metric']
    # _handle_transformer: shortcut (exact sklearn) iff (euclidean and n_obs < 8192)
    # or not knn or n_obs < 4096 (__init__.py:655-660); 'rapids'/invalid methods and
    # explicit transformers are left to scanpy (__init__.py:663-673, 711-727).
    if (args['transformer'] is not None or args['method'] not in ('umap', 'gauss', None) or not knn
            or (metric == 'euclidean' and n_obs < 8192) or n_obs < 4096):
        return None
    n_neighbors = args['n_neighbors']
    if n_neighbors > n_obs:  # compute_neighbors small-data rule (__init__.py:565-567)
        n_neighbors = 1 + int(0.5 * n_obs)
        sc.logging.warning(f'n_obs too small: adjusting to `n_neighbors = {n_neighbors}`')
    # KwdsForTransformer (__init__.py:570-575) with metric_params renamed to
    # metric_kwds, plus UMAP's nearest_neighbors defaults (__init__.py:701-710).
    return _csr_pynndescent_class()(
        n_neighbors=n_neighbors, metric=metric, metric_kwds=args['metric_kwds'],
        random_state=args['random_state'], n_jobs=sc.settings.n_jobs,
        n_trees=min(64, 5 + round(n_obs ** 0.5 / 20.0)),
        n_iters=max(5, round(np.log2(n_obs))))


def _scanpy_neighbors(sc, adata, **kwargs):
    """``sc.pp.neighbors(adata, **kwargs)``; pynndescent graphs are passed as csr_matrix.

    Where scanpy would use its exact sklearn transformer the call is unchanged.
    Defaults are read from the function's own signature (not the possibly wrapped
    ``sc.pp.neighbors`` attribute).
    """
    from scanpy.neighbors import neighbors as scanpy_neighbors
    args = inspect.signature(scanpy_neighbors).bind(adata, **kwargs)
    args.apply_defaults()
    transformer = _scanpy_knn_transformer(sc, adata, args.arguments)
    if transformer is not None:
        kwargs = dict(kwargs, transformer=transformer)
    return sc.pp.neighbors(adata, **kwargs)


def _finish(adata, operation, key, config, native, outputs, copy):
    # Prepare all candidates (including metadata copies) before the first write.
    native = deepcopy(native)
    native['sctidy_kind'] = _OPERATIONS[operation]
    native.setdefault('params', {}).update(config)
    root = deepcopy(adata.uns.get('sctidy', {}))
    workflow = root.setdefault('dimensionality', {})
    workflow[operation] = {**workflow.get(operation, {}), **config}
    if operation in ('cluster_leiden', 'cluster_louvain'):
        root = record_cluster_columns(root, {key: dict(
            source=config['source'], algorithm=config['algorithm'],
            implementation=config['implementation'], function=operation,
            graph_key=config['neighbors_key'],
            graph_type=neighbors_graph_type(adata, config['neighbors_key']),
            use_rep=graph_reduction(adata, config['neighbors_key']),
            resolution=config['resolution'], random_seed=config['random_state'])})
    obs = _copy_metadata(adata.obs)
    var = _copy_metadata(adata.var)
    for axis, name, value in outputs:
        if axis == 'obs':
            obs[name] = value
    target = _target(adata, copy)
    uns = dict(target.uns)
    uns['sctidy'] = root
    uns[key] = native
    target.obs = obs
    target.var = var
    for axis, name, value in outputs:
        if axis != 'obs':
            getattr(target, axis)[name] = value
    target.uns = uns
    return target


@single_threaded
@accepts_sctidy_object
def run_pca(data: Data, *, source, route=None, n_comps=30, mask_var=None, key_added='pca',
            random_seed=0, overwrite=False, inplace=False) -> Data:
    """Centered PCA (Scanpy ``pp.pca``) on explicit source; mask_var=None means ALL features.

    ``route='seurat'`` uses Scanpy's ``svd_solver='covariance_eigh'`` (exact
    eigendecomposition of the feature covariance matrix; Seurat ``RunPCA`` itself
    uses irlba); ``route='scanpy'`` uses Scanpy's ``svd_solver='arpack'``. Both are
    exact and agree to rounding error. ``route=None`` follows the object's workflow
    (``set_workflow``). Only the ``mask_var`` features are copied into the PCA
    input; loadings of unselected features are exact zeros. A
    ``scale_data(mask_var=...)`` CSR layer is densified over the selected
    features; other sparse sources use Scanpy's sparse PCA.

    Parameters
    ----------
    data : required
        AnnData or sctidy_object.
    source : required
        Input matrix: ``'X'``, ``'layer:<key>'`` or ``'raw'`` (raw must share the main var axis).
    route : default None
        ``'seurat'`` (``covariance_eigh``) or ``'scanpy'`` (``arpack``); ``None`` follows the
        object's workflow (``set_workflow``): ``'scanpy'`` under ``'scanpy_default'``, else
        ``'seurat'``.
    n_comps : default 30
        Positive integer number of components; must be ``< min(n_obs, n_selected_features)``.
    mask_var : default None
        Name of a nonmissing bool var column selecting features (at least 2); ``None`` uses all
        features.
    key_added : default 'pca'
        Output name: scores in ``obsm['X_<key_added>']``, loadings in ``varm['PCs']`` (or
        ``varm[key_added]`` when not ``'pca'``), metadata in ``uns[key_added]``. Nonblank, no
        whitespace, not reserved.
    random_seed : default 0
        Integer seed in [0, 2**32-1].
    overwrite : default False
        Allow replacing existing outputs of this family.
    inplace : default False
        Modify ``data`` instead of returning a copy.

    Returns
    -------
    Object of the input type with PCA scores, loadings and ``uns[key_added]`` (variance, variance
    ratio, params); the operation is also recorded under ``uns['sctidy']['dimensionality']``.

    Examples
    --------
    >>> from sctidy.dimensionality import run_pca
    >>> adata = run_pca(adata, source='layer:scaled', n_comps=30, mask_var='highly_variable')
    """
    _bool(inplace, 'inplace')
    copy = not inplace
    solver = _PCA_SOLVERS[_route(_workflow.route(data, route), 'run_pca')]
    seed = _start(data, 'run_pca', key_added, random_seed, overwrite, copy)
    _same_axis(data, source)
    sc = _require_backend('scanpy')
    # Source type/finiteness errors precede mask_var errors, as before.
    prepared = _pca_prepare(_source(data, source)[0], 'PCA source')
    mask = None
    selected = data.n_vars
    if mask_var is not None:
        if not isinstance(mask_var, str) or mask_var not in data.var:
            raise ValueError('mask_var must be None or an existing main var bool column name')
        col = data.var[mask_var]
        if not pd.api.types.is_bool_dtype(col.dtype) or col.isna().any():
            raise ValueError('mask_var must be nonmissing bool')
        mask = col.to_numpy(dtype=bool, copy=True)
        selected = int(mask.sum())
    var = pd.DataFrame(index=data.var_names if mask is None else data.var_names[mask])
    if selected < 2:
        raise ValueError('PCA requires at least two selected features')
    n_comps = _positive_int(n_comps, 'n_comps')
    if n_comps >= min(data.n_obs, selected):
        raise ValueError('PCA requires n_comps < min(n_obs, n_selected_features)')
    obsm, varm = 'X_' + key_added, 'PCs' if key_added == 'pca' else key_added
    _conflict(data, [('obsm', obsm), ('varm', varm), ('uns', key_added)], overwrite)
    # AnnData over the selected features only: no copy of unselected columns.
    temp = ad.AnnData(_pca_select(prepared, mask, 'PCA source'),
                      obs=pd.DataFrame(index=data.obs_names), var=var)
    del prepared
    sc = _require_backend('scanpy')
    native_key = None if key_added == 'pca' else key_added
    from scipy.sparse.linalg import ArpackError
    try:
        sc.pp.pca(temp, n_comps=n_comps, mask_var=None, key_added=native_key,
                  random_state=seed, zero_center=True, svd_solver=solver)
    except (ArpackError, np.linalg.LinAlgError) as exc:
        raise ValueError(f'PCA {solver} failed; degenerate/constant data are not repaired') from exc
    scores = _array(temp.obsm['X_pca' if native_key is None else key_added],
                    (data.n_obs, n_comps), 'PCA scores')
    selected_loadings = temp.varm[varm]
    if mask is not None:
        # Scanpy's own mask_var output: zeros, then the selected rows.
        full = np.zeros(shape=(data.n_vars, n_comps))
        full[mask] = selected_loadings
        selected_loadings = full
    loadings = _array(selected_loadings, (data.n_vars, n_comps), 'PCA loadings')
    native = temp.uns[key_added]
    if mask is not None:
        # Parameters scanpy records for mask_var=<name> (the subset was done here).
        native['params']['use_highly_variable'] = mask_var == 'highly_variable'
        native['params']['mask_var'] = mask_var
    for name in ('variance', 'variance_ratio'):
        values = np.asarray(native[name])
        if values.shape != (n_comps,) or not np.isfinite(values).all() or (values < 0).any():
            raise ValueError(f'PCA produced invalid {name}; degenerate/constant data are not repaired')
    if mask is not None and np.any(loadings[~mask] != 0):
        raise ValueError('native PCA did not preserve zero loadings for unselected features')
    config = dict(source=source, n_comps=n_comps, mask_var=mask_var, key_added=key_added,
                  random_state=seed, zero_center=True, svd_solver=solver)
    _warn_downstream(data, change='representation', key=obsm,
                     exclude=[('obsm', obsm), ('varm', varm), ('uns', key_added)])
    return _finish(data, 'run_pca', key_added, config, native,
                   [('obsm', obsm, scores), ('varm', varm, loadings)], copy)


@single_threaded
@accepts_sctidy_object
@single_cell_only
def _build_scanpy_neighbors(data, *, reduction, n_neighbors=15, n_pcs=None,
                            key_added='neighbors', random_seed=0, overwrite=False, inplace=False):
    """Euclidean UMAP kNN graph from an explicit reduction ('pca' reads obsm['X_pca']), never from X.

    Parameters
    ----------
    data : required
        AnnData or sctidy_object.
    reduction : required
        Lowercase reduction name resolved to an obsm key (e.g. ``'pca'`` reads ``obsm['X_pca']``);
        storage keys such as ``'X_pca'`` are rejected.
    n_neighbors : default 15
        Integer in [2, n_obs-1].
    n_pcs : default None
        Number of leading embedding dimensions to use (at most the embedding width); ``None`` uses
        all.
    key_added : default 'neighbors'
        Graph family name: ``uns[key_added]`` plus ``obsp['distances']``/``obsp['connectivities']``
        (prefixed ``<key_added>_`` when not ``'neighbors'``).
    random_seed : default 0
        Integer seed in [0, 2**32-1].
    overwrite : default False
        Allow replacing an existing graph family.
    inplace : default False
        Modify ``data`` instead of returning a copy.

    Returns
    -------
    Object of the input type with the distances and connectivities graphs and neighbors metadata.

    Examples
    --------
    >>> from sctidy.dimensionality import build_neighbors
    >>> adata = build_neighbors(adata, route='scanpy', reduction='pca', n_neighbors=15, dims=30)
    """
    _bool(inplace, 'inplace')
    copy = not inplace
    seed = _start(data, 'build_neighbors', key_added, random_seed, overwrite, copy)
    use_rep = resolve_reduction(data, reduction)
    sc, _ = _require_backend('scanpy', 'umap')
    rep = data.obsm[use_rep]
    if isinstance(rep, pd.DataFrame):
        _columns(rep)
        if not rep.index.equals(data.obs_names) or 'obs_id' in rep.columns:
            raise ValueError('embedding DataFrame must align to obs_names without obs_id column')
        rep = rep.to_numpy(copy=True)
    rep = _numeric(rep, 'embedding')
    if data.n_obs < 3 or rep.shape[0] != data.n_obs or rep.shape[1] < 1:
        raise ValueError('embedding requires at least 3 cells and 1 dimension')
    n_neighbors = _positive_int(n_neighbors, 'n_neighbors', minimum=2, maximum=data.n_obs - 1)
    if n_pcs is not None:
        n_pcs = _positive_int(n_pcs, 'dims', maximum=rep.shape[1])
    dk = 'distances' if key_added == 'neighbors' else key_added + '_distances'
    ck = 'connectivities' if key_added == 'neighbors' else key_added + '_connectivities'
    _conflict(data, [('uns', key_added), ('obsp', dk), ('obsp', ck)], overwrite)
    _neighbors_ownership(data, key_added, dk, ck)
    old = data.uns.get(key_added, {})
    if overwrite and any(old.get(field, name) != name for field, name in
                         [('distances_key', dk), ('connectivities_key', ck)]):
        warnings.warn('Old neighbors references to noncanonical user graph keys are preserved; '
                      'only this output family is replaced.', UserWarning, skip_file_prefixes=SKIP_PACKAGE_FRAMES)
    temp = ad.AnnData(X=None, obs=pd.DataFrame(index=data.obs_names), var=pd.DataFrame(index=data.var_names))
    temp.obsm[use_rep] = rep
    sc = _require_backend('scanpy')
    # Scanpy forwards settings.n_jobs to its kNN transformer; pin it to one worker.
    jobs, sc.settings.n_jobs = sc.settings.n_jobs, 1
    try:
        _scanpy_neighbors(sc, temp, use_rep=use_rep, n_neighbors=n_neighbors, n_pcs=n_pcs,
                          method='umap', metric='euclidean', knn=True, random_state=seed,
                          key_added=None if key_added == 'neighbors' else key_added)
    finally:
        sc.settings.n_jobs = jobs
    distances = _graph(temp.obsp[dk], data.n_obs, 'distances')
    connectivities = _graph(temp.obsp[ck], data.n_obs, 'connectivities', symmetric=True, positive=True)
    native = temp.uns[key_added]
    if native.get('distances_key') != dk or native.get('connectivities_key') != ck:
        raise ValueError('unexpected native graph key mapping')
    config = dict(use_rep=use_rep, n_neighbors=n_neighbors, n_pcs=n_pcs, key_added=key_added,
                  random_state=seed, method='umap', metric='euclidean', knn=True)
    _warn_downstream(data, change='graph', key=key_added,
                     exclude=[('uns', key_added), ('obsp', dk), ('obsp', ck)])
    return _finish(data, 'build_neighbors', key_added, config, native,
                   [('obsp', dk, distances), ('obsp', ck, connectivities)], copy)


@single_threaded
@accepts_sctidy_object
@single_cell_only
def run_scanpy_umap(data: Data, *, neighbors_key, key_added='umap', min_dist=0.5, spread=1.0,
             n_components=2, random_seed=0, overwrite=False, inplace=False) -> Data:
    """Exploratory UMAP only; fixed random initialization and 200 epochs.

    Parameters
    ----------
    data : required
        AnnData or sctidy_object.
    neighbors_key : required
        Existing neighbors graph key (e.g. from ``build_neighbors``).
    key_added : default 'umap'
        Writes ``obsm['X_<key_added>']`` and ``uns[key_added]``; must not overwrite the graph's
        source representation.
    min_dist : default 0.5
        Finite nonnegative real; must be ``<= spread``.
    spread : default 1.0
        Positive real.
    n_components : default 2
        Positive integer, at most ``n_obs - 2``.
    random_seed : default 0
        Integer seed in [0, 2**32-1].
    overwrite : default False
        Allow replacing existing outputs.
    inplace : default False
        Modify ``data`` instead of returning a copy.

    Returns
    -------
    Object of the input type with the UMAP embedding and metadata.

    Examples
    --------
    >>> from sctidy.dimensionality import run_scanpy_umap
    >>> adata = run_scanpy_umap(adata, neighbors_key='neighbors', min_dist=0.3)
    """
    _bool(inplace, 'inplace')
    copy = not inplace
    seed = _start(data, 'run_umap', key_added, random_seed, overwrite, copy)
    if (isinstance(min_dist, (bool, np.bool_)) or not isinstance(min_dist, numbers.Real)
            or not np.isfinite(min_dist) or min_dist < 0):
        raise ValueError('min_dist must be finite nonnegative real, not bool')
    min_dist = float(min_dist)
    spread = _positive_real(spread, 'spread')
    if min_dist > spread:
        raise ValueError('min_dist must be <= spread')
    n_components = _positive_int(n_components, 'n_components', maximum=data.n_obs - 2)
    obsm = 'X_' + key_added
    sc, _ = _require_backend('scanpy', 'umap')
    temp = _graphs(data, neighbors_key, umap=True)
    # Inspect the original metadata: _graphs rewrites its private use_rep to X.
    if data.uns[neighbors_key]['params'].get('use_rep') == obsm:
        raise ValueError(f'UMAP output obsm[{obsm!r}] would overwrite the source representation '
                         f'of neighbors {neighbors_key!r}; choose a different key_added')
    _conflict(data, [('obsm', obsm), ('uns', key_added)], overwrite)
    sc = _require_backend('scanpy')
    sc.tl.umap(temp, neighbors_key=neighbors_key, key_added=None if key_added == 'umap' else key_added,
               min_dist=min_dist, spread=spread, n_components=n_components,
               random_state=seed, init_pos='random', maxiter=200)
    embedding = _array(temp.obsm['X_umap' if key_added == 'umap' else key_added],
                       (data.n_obs, n_components), 'UMAP embedding')
    config = dict(neighbors_key=neighbors_key, key_added=key_added, min_dist=min_dist,
                  spread=spread, n_components=n_components, random_state=seed,
                  init_pos='random', maxiter=200)
    _warn_downstream(data, change='representation', key=obsm,
                     exclude=[('obsm', obsm), ('uns', key_added)])
    return _finish(data, 'run_umap', key_added, config, temp.uns[key_added], [('obsm', obsm, embedding)], copy)


@single_threaded
@accepts_sctidy_object
@single_cell_only
def _cluster_scanpy_resolutions(data, *, neighbors_key, resolutions, cluster_method='leiden',
                                cluster_prefix=None, random_seed=0,
                                overwrite=False, inplace=False):
    """Run the same Leiden (or Louvain) adapter at several explicit resolutions, no overwrite.

    ``cluster_method='leiden'`` (default) uses :func:`_cluster_leiden` (igraph),
    ``'leiden_leidenalg'`` ``_cluster_leiden(flavor='leidenalg')``, ``'louvain'``
    :func:`_cluster_louvain` (igraph multilevel Louvain) and ``'louvain_vtraag'``
    ``_cluster_louvain(flavor='vtraag')``; see ``CLUSTER_METHODS``.
    Every column is named ``scanpy_{cluster_method}_res_<r>`` (for example
    ``scanpy_leiden_res_0_4``; ``r`` from ``_api_utils.format_resolution``);
    an optional ``cluster_prefix`` is prepended (``'sub'`` ->
    ``sub_scanpy_leiden_res_0_4``).
    The graph is never rebuilt and no resolution is renamed or silently reused.

    Parameters
    ----------
    data : required
        AnnData or sctidy_object.
    neighbors_key : required
        Existing neighbors graph key.
    resolutions : required
        Nonempty sequence of unique, finite, positive numbers.
    cluster_method : default 'leiden'
        ``'leiden'`` (igraph), ``'leiden_leidenalg'`` (``cluster_leiden(flavor='leidenalg')``),
        ``'louvain'`` (igraph multilevel) or ``'louvain_vtraag'``
        (``cluster_louvain(flavor='vtraag')``).
    cluster_prefix : default None
        Optional nonblank prefix without whitespace prepended to each column name (``'sub'`` gives
        ``sub_scanpy_leiden_res_0_4``).
    random_seed : default 0
        Integer seed in [0, 2**32-1] ([0, 2**31-1] for the leidenalg and vtraag methods), shared by
        all resolutions.
    overwrite : default False
        Allow replacing existing cluster columns.
    inplace : default False
        Modify ``data`` instead of returning a copy.

    Returns
    -------
    Object of the input type with one categorical obs column per resolution; the run is recorded
    under ``uns['sctidy']['dimensionality']['leiden_multiresolution']``.

    Examples
    --------
    >>> from sctidy.dimensionality import find_clusters
    >>> adata = find_clusters(adata, route='scanpy', resolutions=[0.4, 0.8, 1.2])
    """
    _bool(inplace, 'inplace')
    copy = not inplace
    if not isinstance(data, ad.AnnData):
        raise TypeError('data must be a native AnnData')
    _bool(overwrite, 'overwrite')
    _bool(copy, 'copy')
    _writable(data, copy)
    seed = _positive_int(random_seed, 'random_seed', minimum=0, maximum=2**32 - 1)
    if not isinstance(cluster_method, str) or cluster_method not in CLUSTER_METHODS:
        raise ValueError(f"cluster_method must be one of {sorted(CLUSTER_METHODS)}")
    operation, flavor, _ = CLUSTER_METHODS[cluster_method]
    _c_seed(seed, flavor, 'leidenalg' if operation == 'cluster_leiden' else 'vtraag')
    if cluster_prefix is not None and (not isinstance(cluster_prefix, str) or not cluster_prefix.strip()
                                       or any(c.isspace() for c in cluster_prefix)):
        raise ValueError('cluster_prefix must be None or nonblank without whitespace')
    if isinstance(resolutions, (str, bytes)) or not isinstance(resolutions, Sequence):
        raise TypeError('resolutions must be a nonempty sequence of positive numbers')
    values = []
    for value in resolutions:
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real) \
                or not np.isfinite(value) or value <= 0:
            raise ValueError('resolutions must contain finite positive non-bool numbers')
        values.append(float(value))
    if not values or len(set(values)) != len(values):
        raise ValueError('resolutions must be nonempty and unique')
    keys = [cluster_column('scanpy', cluster_method, value, prefix=cluster_prefix) for value in values]
    # Resolutions equal to 12 significant digits stay rejected (pre-2026-11-25 rule).
    if len(set(keys)) != len(keys) or len({format(v, '.12g') for v in values}) != len(values):
        raise ValueError('formatted resolution names collide')
    for key in keys:
        if not key.strip() or any(c.isspace() for c in key) or key in _RESERVED:
            raise ValueError(f'invalid or reserved output key: {key!r}')
        if not overwrite and key in data.obs:
            raise cluster_collision_error(data, key, graph_key=neighbors_key,
                                          use_rep=graph_reduction(data, neighbors_key),
                                          prefix=cluster_prefix)
        if not overwrite and key in data.uns:
            raise ValueError('existing output family requires overwrite=True')
    _require_backend('scanpy', 'igraph')
    if flavor == 'leidenalg':
        _require_backend('leidenalg')
    elif flavor == 'vtraag':
        _flavor_backend('vtraag')
        import louvain  # noqa: F401  (imported above under the shim; names it for the history)
    from sctidy.single_cell import _detach_target_metadata, _shared_copy
    working = _shared_copy(data)         # the runners write obs and uns only
    _detach_target_metadata(working)
    runner = _cluster_leiden if operation == 'cluster_leiden' else _cluster_louvain
    for value, key in zip(values, keys):
        runner(working, neighbors_key=neighbors_key, key_added=key,
               resolution=value, random_seed=seed, flavor=flavor, overwrite=overwrite,
               inplace=True)
    root = working.uns.setdefault('sctidy', {})
    workflow = root.setdefault('dimensionality', {})
    workflow['leiden_multiresolution'] = dict(
        neighbors_key=neighbors_key, cluster_method=cluster_method,
        cluster_prefix='unset' if cluster_prefix is None else cluster_prefix,
        random_state=seed, resolutions=values, keys=keys, n_resolutions=len(values))
    if copy:
        result = working
    else:
        obs = data.obs.copy(deep=True)
        for key in keys:
            obs[key] = working.obs[key]
        data.obs = obs
        data.uns = working.uns
        result = data
    return result


def _cluster_flavor(operation, flavor):
    """cluster_method name of ``flavor`` for ``operation`` (cluster_leiden/cluster_louvain)."""
    flavors = [f for op, f in _FLAVOR_METHODS if op == operation]
    if not isinstance(flavor, str) or (operation, flavor) not in _FLAVOR_METHODS:
        raise ValueError(f'flavor must be one of {flavors}, not {flavor!r}')
    return _FLAVOR_METHODS[operation, flavor]


def _c_seed(seed, flavor, c_flavor):
    if flavor == c_flavor and seed > _C_SEED_MAX:
        raise ValueError(f"random_seed must be at most 2**31-1 for flavor={c_flavor!r}")


def _flavor_backend(flavor):
    """Import the extra backend of a clustering flavor (leidenalg / louvain) or raise."""
    if flavor == 'leidenalg':
        _require_backend('leidenalg')
    elif flavor == 'vtraag':
        with _pkg_resources_shim(), warnings.catch_warnings():
            # louvain 0.8.2 announces it is superseded by leidenalg on import.
            warnings.filterwarnings('ignore', message='This package has been superseded',
                                    category=DeprecationWarning)
            try:
                import louvain  # noqa: F401  (scanpy imports it again from sys.modules)
            except ImportError as exc:
                raise ImportError("flavor='vtraag' requires louvain; no installation or fallback "
                                  'performed') from exc


@contextlib.contextmanager
def _pkg_resources_shim():
    """Minimal ``pkg_resources`` while importing louvain 0.8.2 (setuptools >= 81 has none).

    louvain only calls ``get_distribution(__name__).version``; the stand-in
    answers from ``importlib.metadata`` and is removed again afterwards.
    """
    import sys
    import types
    from importlib import metadata
    if 'louvain' in sys.modules or importlib.util.find_spec('pkg_resources') is not None:
        yield
        return

    class DistributionNotFound(Exception):
        pass

    def get_distribution(name):
        try:
            return types.SimpleNamespace(version=metadata.version(name))
        except metadata.PackageNotFoundError as exc:
            raise DistributionNotFound(name) from exc

    shim = types.ModuleType('pkg_resources')
    shim.get_distribution, shim.DistributionNotFound = get_distribution, DistributionNotFound
    sys.modules['pkg_resources'] = shim
    try:
        yield
    finally:
        if sys.modules.get('pkg_resources') is shim:
            del sys.modules['pkg_resources']


def _cluster_output(data, key_added, labels, method):
    if (not labels.index.equals(data.obs_names) or labels.isna().any()
            or not isinstance(labels.dtype, pd.CategoricalDtype)
            or any(not isinstance(v, str) for v in labels.cat.categories)):
        raise ValueError(f'native {method} must return aligned nonmissing string categorical labels')


@single_threaded
@accepts_sctidy_object
@single_cell_only
def _cluster_leiden(data, *, neighbors_key, key_added=None, resolution=1.0,
                    random_seed=0, flavor='igraph', overwrite=False, inplace=False):
    """Scanpy ``tl.leiden`` partition (igraph or leidenalg flavor); no biological annotation.

    ``flavor='igraph'`` (default) is scanpy's igraph flavor: weighted undirected
    ``community_leiden`` (modularity, ``n_iterations=2``). ``flavor='leidenalg'``
    is scanpy's own default flavor: leidenalg ``RBConfigurationVertexPartition``
    on the weighted directed connectivity graph, iterated until no improvement
    (``n_iterations=-1``); its seed must be at most 2**31-1.

    ``key_added=None`` names the column ``scanpy_leiden_res_<r>`` (resolution
    1.0 -> ``scanpy_leiden_res_1_0``), or ``scanpy_leiden_leidenalg_res_<r>``
    for ``flavor='leidenalg'``; an explicit ``key_added`` is used
    verbatim. ``uns[key_added]['params']`` and
    ``uns['sctidy']['cluster_columns'][key_added]`` record source 'scanpy',
    algorithm 'leiden', implementation, neighbors key, graph type, ``use_rep``
    (obsm key the graph was built on, None if unknown), resolution and seed.
    Leiden is the default of the scTidy scanpy route; Seurat ``FindClusters``
    defaults to Louvain (``find_clusters(route='seurat', cluster_method='louvain')``,
    the ``'seurat_default'`` workflow).

    Parameters
    ----------
    data : required
        AnnData or sctidy_object.
    neighbors_key : required
        Existing neighbors graph key.
    key_added : default None
        Output obs column; ``None`` gives ``scanpy_leiden_res_<r>`` (resolution 1.0 gives
        ``scanpy_leiden_res_1_0``).
    resolution : default 1.0
        Positive real.
    random_seed : default 0
        Integer seed in [0, 2**32-1] ([0, 2**31-1] for ``flavor='leidenalg'``).
    flavor : default 'igraph'
        ``'igraph'`` (weighted undirected igraph Leiden) or ``'leidenalg'`` (scanpy's default
        flavor; needs leidenalg, in the ``scanpy`` extra).
    overwrite : default False
        Allow replacing an existing column.
    inplace : default False
        Modify ``data`` instead of returning a copy.

    Returns
    -------
    Object of the input type with a categorical cluster column, ``uns[key_added]['params']`` and a
    record in ``uns['sctidy']['cluster_columns']``.

    Examples
    --------
    >>> from sctidy.dimensionality import find_clusters
    >>> adata = find_clusters(adata, route='scanpy', resolutions=0.8)
    """
    _bool(inplace, 'inplace')
    copy = not inplace
    method = _cluster_flavor('cluster_leiden', flavor)
    if key_added is None:
        key_added = cluster_column('scanpy', method, _positive_real(resolution, 'resolution'))
    seed = _start(data, 'cluster_leiden', key_added, random_seed, overwrite, copy)
    _c_seed(seed, flavor, 'leidenalg')
    resolution = _positive_real(resolution, 'resolution')
    _conflict(data, [('obs', key_added), ('uns', key_added)], overwrite)
    if flavor == 'igraph':
        sc, _ = _require_backend('scanpy', 'igraph')
        options = dict(directed=False, use_weights=True, n_iterations=2)
    else:
        sc, _, _ = _require_backend('scanpy', 'igraph', 'leidenalg')
        options = dict(directed=True, use_weights=True, n_iterations=-1)
    temp = _graphs(data, neighbors_key)
    with warnings.catch_warnings():
        # scanpy announces a future igraph default for the leidenalg flavor.
        warnings.filterwarnings('ignore', message='In the future, the default backend for leiden',
                                category=FutureWarning)
        sc.tl.leiden(temp, neighbors_key=neighbors_key, key_added=key_added,
                     resolution=resolution, random_state=seed, flavor=flavor, **options)
    labels = temp.obs[key_added]
    _cluster_output(data, key_added, labels, 'Leiden')
    config = dict(neighbors_key=neighbors_key, key_added=key_added, resolution=resolution,
                  random_state=seed, flavor=flavor, **options,
                  source='scanpy', algorithm=method, implementation=CLUSTER_METHODS[method][2])
    if flavor == 'leidenalg':
        config['partition_type'] = 'RBConfigurationVertexPartition'
    _warn_downstream(data, change='partition', key=key_added,
                     exclude=[('obs', key_added), ('uns', key_added)])
    return _finish(data, 'cluster_leiden', key_added, config, temp.uns[key_added], [('obs', key_added, labels.copy())], copy)


@single_threaded
@accepts_sctidy_object
@single_cell_only
def _cluster_louvain(data, *, neighbors_key, key_added=None, resolution=1.0,
                     random_seed=0, flavor='igraph', overwrite=False, inplace=False):
    """Louvain partition (igraph multilevel or scanpy vtraag flavor); no biological annotation.

    ``flavor='vtraag'`` runs scanpy ``tl.louvain(flavor='vtraag')`` with its
    defaults: the ``louvain`` package of Traag (``RBConfigurationVertexPartition``
    with ``resolution``) on the directed, unweighted connectivity graph; its
    seed must be at most 2**31-1 and the column is
    ``scanpy_louvain_vtraag_res_<r>``. The rest of this paragraph is the
    default ``flavor='igraph'``. The partition is igraph ``Graph.community_multilevel(weights, resolution)``
    (Blondel et al. multilevel Louvain) on the same undirected weighted
    connectivity graph that :func:`_cluster_leiden` uses, with igraph's random
    generator seeded by ``random_seed`` (deterministic; single-threaded). It is
    not the vtraag ``louvain`` package used by scanpy's default
    ``tl.louvain(flavor='vtraag')``, and labels may differ from that flavor;
    scanpy's own ``flavor='igraph'`` ignores ``resolution`` and the seed,
    which are honoured here.

    ``key_added=None`` names the column ``scanpy_louvain_res_<r>``; an
    explicit ``key_added`` is used verbatim. Records mirror :func:`_cluster_leiden`
    (algorithm 'louvain', implementation 'igraph community_multilevel').

    Parameters
    ----------
    data : required
        AnnData or sctidy_object.
    neighbors_key : required
        Existing neighbors graph key.
    key_added : default None
        Output obs column; ``None`` gives ``scanpy_louvain_res_<r>``.
    resolution : default 1.0
        Positive real.
    random_seed : default 0
        Integer seed in [0, 2**32-1] ([0, 2**31-1] for ``flavor='vtraag'``).
    flavor : default 'igraph'
        ``'igraph'`` (weighted undirected igraph multilevel Louvain, resolution and seed honoured)
        or ``'vtraag'`` (scanpy's default flavor; needs the ``louvain`` package, in the ``scanpy``
        extra).
    overwrite : default False
        Allow replacing an existing column.
    inplace : default False
        Modify ``data`` instead of returning a copy.

    Returns
    -------
    Object of the input type with a categorical cluster column and its records, as for
    ``cluster_leiden``.

    Examples
    --------
    >>> from sctidy.dimensionality import find_clusters
    >>> adata = find_clusters(adata, route='scanpy', cluster_method='louvain', resolutions=0.8)
    """
    _bool(inplace, 'inplace')
    copy = not inplace
    method = _cluster_flavor('cluster_louvain', flavor)
    if key_added is None:
        key_added = cluster_column('scanpy', method, _positive_real(resolution, 'resolution'))
    seed = _start(data, 'cluster_louvain', key_added, random_seed, overwrite, copy)
    _c_seed(seed, flavor, 'vtraag')
    resolution = _positive_real(resolution, 'resolution')
    _conflict(data, [('obs', key_added), ('uns', key_added)], overwrite)
    sc, _ = _require_backend('scanpy', 'igraph')
    if flavor == 'vtraag':
        _flavor_backend('vtraag')
        import louvain  # noqa: F401  (imported above under the shim; names it for the history)
        temp = _graphs(data, neighbors_key)
        sc.tl.louvain(temp, resolution=resolution, random_state=seed, key_added=key_added,
                      flavor='vtraag', directed=True, use_weights=False, neighbors_key=neighbors_key)
        labels = temp.obs[key_added]
        _cluster_output(data, key_added, labels, 'Louvain')
        config = dict(neighbors_key=neighbors_key, key_added=key_added, resolution=resolution,
                      random_state=seed, flavor='vtraag', directed=True, use_weights=False,
                      partition_type='RBConfigurationVertexPartition',
                      source='scanpy', algorithm=method, implementation=CLUSTER_METHODS[method][2])
        _warn_downstream(data, change='partition', key=key_added,
                         exclude=[('obs', key_added), ('uns', key_added)])
        return _finish(data, 'cluster_louvain', key_added, config, temp.uns[key_added],
                       [('obs', key_added, labels.copy())], copy)
    from natsort import natsorted
    from scanpy._utils import get_igraph_from_adjacency
    from scanpy._utils.random import set_igraph_random_state
    temp = _graphs(data, neighbors_key)
    adjacency = temp.obsp[temp.uns[neighbors_key]['connectivities_key']]
    graph = get_igraph_from_adjacency(adjacency, directed=False)
    weights = np.asarray(graph.es['weight'], dtype=np.float64)
    with set_igraph_random_state(seed):
        part = graph.community_multilevel(weights=weights, resolution=resolution)
    groups = np.asarray(part.membership)
    labels = pd.Series(pd.Categorical(groups.astype('U'),
                                      categories=natsorted(map(str, np.unique(groups)))),
                       index=data.obs_names, name=key_added)
    _cluster_output(data, key_added, labels, 'Louvain')
    config = dict(neighbors_key=neighbors_key, key_added=key_added, resolution=resolution,
                  random_state=seed, flavor='igraph_multilevel', directed=False, use_weights=True,
                  source='scanpy', algorithm='louvain', implementation=CLUSTER_METHODS['louvain'][2])
    _warn_downstream(data, change='partition', key=key_added,
                     exclude=[('obs', key_added), ('uns', key_added)])
    native = {'params': {'resolution': resolution, 'random_state': seed}}
    return _finish(data, 'cluster_louvain', key_added, config, native, [('obs', key_added, labels)], copy)


_ROUTES = ('scanpy', 'seurat')
#: method -> (default n_neighbors, default key_added) of build_neighbors.
_NEIGHBOR_DEFAULTS = {'scanpy': (15, 'neighbors'), 'seurat': (20, 'snn')}
#: PCA solver per route (Scanpy pp.pca svd_solver).
_PCA_SOLVERS = {'scanpy': 'arpack', 'seurat': 'covariance_eigh'}
#: method -> (default cluster_method, default graph_key, default resolution) of find_clusters;
#: the Seurat cluster_method comes from the workflow profile (_workflow.seurat_clustering).
_CLUSTER_DEFAULTS = {'scanpy': ('leiden', 'neighbors', 1.0), 'seurat': (None, 'snn', 0.8)}


def _route(method, function):
    if not isinstance(method, str) or method not in _ROUTES:
        raise ValueError(f"{function}: route must be 'scanpy' or 'seurat', not {method!r}")
    return method


def _route_only(function, route, **given):
    """Raise for arguments of the other route that were passed (not None)."""
    names = [name for name, value in given.items() if value is not None]
    if names:
        raise ValueError(f"{function}: {', '.join(names)} apply to route={route!r} only")


@single_threaded
def build_neighbors(data: Data, *, route=None, reduction, dims=None, n_neighbors=None, key_added=None,
                    prune_snn=None, nn_method=None, random_seed=None, overwrite=False,
                    inplace=False) -> Data:
    """Neighbour graph from an explicit reduction, Scanpy or Seurat route (never from X).

    ``route='scanpy'`` is Scanpy ``pp.neighbors`` (``method='umap'``, Euclidean
    kNN): ``obsp['distances']``/``obsp['connectivities']`` and ``uns[key_added]``
    (graph keys prefixed ``<key_added>_`` when ``key_added`` is not
    ``'neighbors'``). ``route='seurat'`` mirrors Seurat ``FindNeighbors``: kNN by
    Seurat's Annoy search (``nn_method='annoy'``, the default; same neighbours as
    Seurat) or exact Euclidean search (``'rann'``), shared-neighbour weights
    ``v / (2k - v)`` pruned below ``prune_snn``; the SNN graph is written to
    ``obsp[key_added]`` and the binary kNN graph to ``obsp[key_added + '_nn']``. In both
    routes ``n_neighbors`` counts the cell itself. Arguments of one route only
    raise for the other route. ``route=None`` follows the object's workflow
    (``set_workflow``; Seurat route unless ``'scanpy_default'``).

    Parameters
    ----------
    data : required
        AnnData or sctidy_object.
    route : default None
        ``'seurat'`` or ``'scanpy'``; ``None`` follows the object's workflow (``set_workflow``):
        ``'scanpy'`` under ``'scanpy_default'``, else ``'seurat'``.
    reduction : required
        Lowercase reduction name resolved to an obsm key (``'pca'`` reads ``obsm['X_pca']``);
        storage keys such as ``'X_pca'`` are rejected.
    dims : default None
        Use the leading ``dims`` columns (Seurat ``dims = 1:dims``, Scanpy ``n_pcs``); ``None``
        uses all.
    n_neighbors : default None
        Neighbours including the cell itself; ``None`` uses 15 (``'scanpy'``, integer in [2,
        n_obs-1]) or 20 (``'seurat'`` ``k.param``; above the cell count it becomes ``n_cells - 1``
        with a warning, as Seurat).
    key_added : default None
        Graph name; ``None`` uses ``'neighbors'`` (``'scanpy'``) or ``'snn'`` (``'seurat'``).
    prune_snn : default None
        ``route='seurat'`` only: real in [0, 1); SNN weights below it are removed (Seurat
        ``prune.SNN``); ``None`` uses 1/15.
    nn_method : default None
        ``route='seurat'`` only: Seurat ``nn.method``; ``None`` uses ``'annoy'`` (Seurat's Annoy
        search, 50 trees, the same neighbours as Seurat); ``'rann'`` is exact Euclidean search.
    random_seed : default None
        ``route='scanpy'`` only: integer seed in [0, 2**32-1]; ``None`` uses 0. The Seurat route
        takes no seed (Seurat's Annoy search uses Annoy's fixed seed).
    overwrite : default False
        Allow replacing an existing graph.
    inplace : default False
        Modify ``data`` instead of returning a copy.

    Returns
    -------
    Object of the input type with the graph; record under ``uns['sctidy']['dimensionality']``
    (``'scanpy'``) or ``uns['sctidy']['snn_clustering']['build_snn_graph']`` (``'seurat'``).

    Examples
    --------
    >>> from sctidy.dimensionality import build_neighbors
    >>> adata = build_neighbors(adata, route='seurat', reduction='pca', dims=30)
    """
    method = _route(_workflow.route(data, route), 'build_neighbors')
    default_k, default_key = _NEIGHBOR_DEFAULTS[method]
    n_neighbors = default_k if n_neighbors is None else n_neighbors
    key_added = default_key if key_added is None else key_added
    if method == 'scanpy':
        _route_only('build_neighbors', 'seurat', prune_snn=prune_snn, nn_method=nn_method)
        return _build_scanpy_neighbors(data, reduction=reduction, n_neighbors=n_neighbors,
                                       n_pcs=dims, key_added=key_added,
                                       random_seed=0 if random_seed is None else random_seed,
                                       overwrite=overwrite, inplace=inplace)
    _route_only('build_neighbors', 'scanpy', random_seed=random_seed)
    from sctidy.sc_snn_clustering import _build_snn_graph
    return _build_snn_graph(data, reduction=reduction, n_dims=dims, k_param=n_neighbors,
                            prune_snn=1 / 15 if prune_snn is None else prune_snn,
                            nn_method='annoy' if nn_method is None else nn_method,
                            key_added=key_added, overwrite=overwrite, inplace=inplace)


@single_threaded
def find_clusters(data: Data, *, route=None, cluster_method=None, graph_key=None, resolutions=None,
                  random_seed=0, cluster_prefix=None, modularity_function=None, n_start=None,
                  n_iter=None, group_singletons=None, leiden_method=None, overwrite=False,
                  inplace=False) -> Data:
    """Graph clustering at one or more resolutions, Scanpy or Seurat route; no annotation.

    ``route='scanpy'`` runs the Scanpy partition on a ``build_neighbors(route='scanpy')``
    graph: ``cluster_method`` ``'leiden'`` (default; igraph ``community_leiden``,
    weighted undirected, 2 iterations), ``'leiden_leidenalg'`` (Scanpy's default
    ``tl.leiden`` flavor: leidenalg ``RBConfigurationVertexPartition``),
    ``'louvain'`` (igraph multilevel Louvain with resolution and seed honoured) or
    ``'louvain_vtraag'`` (Scanpy's default ``tl.louvain`` flavor, louvain package).
    ``route='seurat'`` is a port of Seurat ``FindClusters`` on a
    ``build_neighbors(route='seurat')`` SNN graph: ``cluster_method`` ``'louvain'``
    (algorithm 1), ``'louvain_mlr'`` (2), ``'slm'`` (3) — an exact port of
    Seurat's ModularityOptimizer, labels equal Seurat's for the same graph and
    seed — or ``'leiden'`` (4, Seurat ``RunLeiden``), followed by ``GroupSingletons``.
    Seurat Leiden with ``leiden_method='igraph'`` runs igraph
    ``cluster_leiden`` on the weighted undirected SNN graph, replaying R's random
    stream, so labels equal Seurat ``FindClusters(algorithm = 4, leiden_method =
    "igraph")`` for the same graph and seed; ``'leidenbase'`` (Seurat's own default)
    runs leidenalg on the directed, unweighted graph.

    One categorical obs column per resolution, named
    ``[<cluster_prefix>_]<method>_<cluster_method>_res_<r>`` (``r`` from
    ``_api_utils.format_resolution``: 0.8 -> ``seurat_louvain_res_0_8``); Seurat
    Leiden with ``leiden_method='igraph'`` gives ``seurat_leiden_igraph_res_<r>``. An
    existing column of the same name raises unless ``overwrite=True``. A Seurat
    graph not recorded as SNN by ``build_neighbors`` (for example its ``_nn`` kNN
    graph) is clustered as given with a warning. Arguments of one route only
    raise for the other route.

    Arguments left ``None`` follow the object's workflow (``set_workflow``):
    ``'sctidy'`` (default) uses the Seurat route with ``cluster_method='leiden'``,
    ``leiden_method='igraph'``; ``'seurat_default'`` the Seurat route with
    ``'louvain'`` (Seurat's ``FindClusters`` defaults; ``'leiden'`` then uses
    ``'leidenbase'``); ``'scanpy_default'`` the Scanpy route.

    Parameters
    ----------
    data : required
        AnnData or sctidy_object.
    route : default None
        ``'seurat'`` or ``'scanpy'``; ``None`` follows the object's workflow (``set_workflow``):
        ``'scanpy'`` under ``'scanpy_default'``, else ``'seurat'``.
    cluster_method : default None
        Algorithm of the route: ``'scanpy'`` takes ``'leiden'`` (``None``; igraph),
        ``'leiden_leidenalg'``, ``'louvain'`` (igraph multilevel) or ``'louvain_vtraag'``;
        ``'seurat'`` takes ``'louvain'`` (algorithm 1; ``None`` under the ``'seurat_default'``
        workflow), ``'louvain_mlr'`` (2), ``'slm'`` (3) or ``'leiden'`` (4; ``None`` under the
        other workflows). Leidenalg-based methods need leidenalg and ``'louvain_vtraag'`` needs
        louvain (both in the ``scanpy`` extra).
    graph_key : default None
        Graph to cluster: a Scanpy neighbors key (``'scanpy'``) or an ``obsp`` graph (``'seurat'``;
        only the strict lower triangle is read, as Seurat); ``None`` uses ``'neighbors'`` or
        ``'snn'``.
    resolutions : default None
        Positive number or nonempty sequence of unique positive numbers; ``None`` uses 1.0
        (``'scanpy'``, ``tl.leiden``) or 0.8 (``'seurat'``, ``FindClusters``).
    random_seed : default 0
        Integer seed shared by all resolutions: [0, 2**32-1] for ``'scanpy'`` ([0, 2**31-1] for
        ``'leiden_leidenalg'``/``'louvain_vtraag'``), a signed 32-bit integer for ``'seurat'``
        (Seurat ``random.seed``).
    cluster_prefix : default None
        Optional nonblank prefix without whitespace prepended to each column name.
    modularity_function : default None
        ``route='seurat'`` algorithms 1-3 only: ``1`` standard (``None``) or ``2`` alternative
        modularity (resolution <= 1).
    n_start : default None
        ``route='seurat'`` only: random starts (Seurat ``n.start``); ``None`` uses 10.
    n_iter : default None
        ``route='seurat'`` only: iterations per start (Seurat ``n.iter``); ``None`` uses 10.
    group_singletons : default None
        ``route='seurat'`` only: merge single-cell clusters into the most connected cluster
        (``None``, Seurat default) or, if False, label them ``'singleton'``.
    leiden_method : default None
        ``route='seurat'``, ``cluster_method='leiden'`` only (Seurat ``leiden_method``):
        ``'igraph'`` (weighted SNN, needs igraph) or ``'leidenbase'`` (Seurat's default;
        unweighted, needs leidenalg); ``None`` uses ``'leidenbase'`` under the ``'seurat_default'``
        workflow and ``'igraph'`` otherwise.
    overwrite : default False
        Allow replacing existing columns with the same name.
    inplace : default False
        Modify ``data`` instead of returning a copy.

    Returns
    -------
    Object of the input type with the label columns, per-column records in
    ``uns['sctidy']['cluster_columns']`` and a call record under
    ``uns['sctidy']['dimensionality']['leiden_multiresolution']`` (``'scanpy'``) or
    ``uns['sctidy']['snn_clustering']['find_snn_clusters']`` (``'seurat'``).

    Examples
    --------
    >>> from sctidy.dimensionality import find_clusters
    >>> adata = find_clusters(adata, route='seurat', resolutions=[0.5, 0.8])
    """
    method = _route(_workflow.route(data, route), 'find_clusters')
    default_method, default_graph, default_resolution = _CLUSTER_DEFAULTS[method]
    if method == 'scanpy':
        cluster_method = default_method if cluster_method is None else cluster_method
    else:
        if leiden_method is not None and cluster_method is not None and cluster_method != 'leiden':
            raise ValueError("find_clusters: leiden_method applies to cluster_method='leiden' only")
        cluster_method, leiden_method = _workflow.seurat_clustering(data, cluster_method, leiden_method)
    graph_key = default_graph if graph_key is None else graph_key
    resolutions = default_resolution if resolutions is None else resolutions
    if method == 'scanpy':
        _route_only('find_clusters', 'seurat', modularity_function=modularity_function,
                    n_start=n_start, n_iter=n_iter, group_singletons=group_singletons,
                    leiden_method=leiden_method)
        if isinstance(resolutions, numbers.Real) and not isinstance(resolutions, (bool, np.bool_)):
            resolutions = [resolutions]
        return _cluster_scanpy_resolutions(data, neighbors_key=graph_key, resolutions=resolutions,
                                           cluster_method=cluster_method,
                                           cluster_prefix=cluster_prefix, random_seed=random_seed,
                                           overwrite=overwrite, inplace=inplace)
    from sctidy.sc_snn_clustering import _find_snn_clusters
    from sctidy._api_utils import SEURAT_CLUSTER_ALGORITHMS
    algorithms = {name: number for number, name in SEURAT_CLUSTER_ALGORITHMS.items()}
    if not isinstance(cluster_method, str) or cluster_method not in algorithms:
        raise ValueError(f"find_clusters: route='seurat' cluster_method must be one of "
                         f"{list(algorithms)}, not {cluster_method!r}")
    if leiden_method is not None and cluster_method != 'leiden':
        raise ValueError("find_clusters: leiden_method applies to cluster_method='leiden' only")
    return _find_snn_clusters(
        data, graph_key=graph_key, resolutions=resolutions,
        algorithm=algorithms[cluster_method],
        modularity_function=1 if modularity_function is None else modularity_function,
        n_start=10 if n_start is None else n_start, n_iter=10 if n_iter is None else n_iter,
        random_seed=random_seed,
        group_singletons=True if group_singletons is None else group_singletons,
        leiden_method='leidenbase' if leiden_method is None else leiden_method,
        cluster_prefix=cluster_prefix, overwrite=overwrite, inplace=inplace)


@single_threaded
@accepts_sctidy_object
def run_diffusion_map(data: Data, *, source, mask_var=None, n_comps=20, metric='cosine',
                      distance_matrix=None, weight_by_var=True, key_added='diffmap',
                      random_seed=101, overwrite=False, inplace=False) -> Data:
    """Native port of Seurat 6.0.1 ``RunDiffusionMap`` (destiny 3.28.0 ``DiffusionMap``).

    Not scanpy ``tl.diffmap``: destiny's local-sigma Gaussian kernel with
    density normalisation is reproduced (see ``_destiny_diffmap`` and
    docs/SEURAT6_SAMPLE_LEVEL.md).

    Parameters
    ----------
    source : str
        Expression matrix: ``'X'``, ``'layer:<key>'`` or ``'raw'`` (raw must have
        the main var axis).  Seurat's default is the ``scale.data`` layer; pass
        the scaled matrix explicitly.  Sparse input is densified (destiny itself
        only accepts a dense matrix).
    mask_var : str or None
        Existing bool ``var`` column selecting features (Seurat ``features``;
        Seurat's default is ``VariableFeatures``, e.g. ``mask_var='highly_variable'``).
        ``None`` uses all source features.  Like Seurat ``PrepDR5``, selected
        features that are constant across cells are dropped with a warning; an
        error is raised when none vary.  Not allowed with ``distance_matrix``
        (Seurat ignores ``features`` then and checks all features).
    n_comps : int
        Seurat ``ncomp``; capped at ``n_obs`` like Seurat, and destiny requires
        ``n_obs > n_comps + 1``.
    metric : {'cosine', 'euclidean', 'rankcor'}
        destiny/knn.covertree distance.  ``'cosine'`` is ``1 - Pearson
        correlation`` of the two cell vectors (knn.covertree definition).
        destiny's ``'l2'`` is not supported by the cover-tree backend and fails
        in R; it is rejected here.
    distance_matrix : numpy.ndarray, pandas.DataFrame or None
        Precomputed n_obs x n_obs symmetric, non-negative distances with zero
        diagonal in ``obs_names`` order (DataFrame labels must equal obs_names).
        Seurat passes it straight to destiny, which accepts ``dist`` objects or
        sparse symmetric matrices (a dense base matrix fails inside destiny).
    weight_by_var : bool
        If True embeddings are ``eigenvectors * sqrt(max(eigenvalue, 0))``.
    random_seed : int
        Seurat ``seed.use``.  Only the ARPACK start vector for very large data
        (> 3000 cells) depends on it; smaller data use an exact dense solver.
    data : required
        AnnData or sctidy_object.
    key_added : default 'diffmap'
        Writes ``obsm['X_<key_added>']`` and ``uns[key_added]``.
    overwrite : default False
        Allow replacing existing outputs.
    inplace : default False
        Modify ``data`` instead of returning a copy.

    Returns
    -------
    AnnData (copy unless ``inplace=True``) with ``obsm['X_<key_added>']``
    (cells x n_comps) and ``uns[key_added]`` holding ``stdev`` (raw destiny
    eigenvalues, the values Seurat stores as ``stdev``), ``sigma`` (local
    kernel widths), ``features`` and ``params``.  Eigenvector signs are
    normalised so each component's largest-magnitude entry is positive (R signs
    are arbitrary).  Duplicate cells are rejected: destiny silently drops
    duplicated rows, which misaligns Seurat's cell names.

    Examples
    --------
    >>> from sctidy.dimensionality import run_diffusion_map
    >>> adata = run_diffusion_map(adata, source='layer:scaled', mask_var='highly_variable', n_comps=20)
    """
    from sctidy._destiny_diffmap import METRICS, diffusion_map
    _bool(inplace, 'inplace')
    _bool(weight_by_var, 'weight_by_var')
    copy = not inplace
    seed = _start(data, 'run_diffusion_map', key_added, random_seed, overwrite, copy)
    _same_axis(data, source)
    if not isinstance(metric, str) or metric not in METRICS:
        raise ValueError(f"metric must be one of {METRICS}; destiny 'l2' is unsupported by knn.covertree")
    n_comps = _positive_int(n_comps, 'n_comps')
    obsm = 'X_' + key_added
    _conflict(data, [('obsm', obsm), ('uns', key_added)], overwrite)
    matrix = _numeric(_source(data, source)[0], 'diffusion map source')
    if sparse.issparse(matrix):
        # scale_data(mask_var=...) CSR layer: its exact dense bits (stored -0.0 kept).
        columns = _selected_csr_columns(matrix)
        matrix = matrix.toarray() if columns is None else _selected_csr_dense(matrix, columns, None)
    features = np.ones(data.n_vars, dtype=bool)
    if mask_var is not None:
        if distance_matrix is not None:
            raise ValueError('mask_var cannot be combined with distance_matrix '
                             '(Seurat ignores features when a distance matrix is given)')
        if not isinstance(mask_var, str) or mask_var not in data.var:
            raise ValueError('mask_var must be None or an existing main var bool column name')
        col = data.var[mask_var]
        if not pd.api.types.is_bool_dtype(col.dtype) or col.isna().any():
            raise ValueError('mask_var must be nonmissing bool')
        features = col.to_numpy(dtype=bool, copy=True)
        if not features.any():
            raise ValueError('mask_var selects no features')
    # PrepDR5: drop selected features with zero variance across cells.
    constant = np.zeros(data.n_vars, dtype=bool)
    if data.n_obs:
        constant = matrix.max(axis=0) == matrix.min(axis=0)
    zero_var = features & constant
    keep = features & ~constant
    if not keep.any():
        raise ValueError('None of the requested features have any variance')
    if zero_var.any():
        names = ', '.join(map(str, data.var_names[zero_var]))
        warnings.warn(f'The following {int(zero_var.sum())} features requested have zero variance; '
                      f'running reduction without them: {names}', UserWarning, skip_file_prefixes=SKIP_PACKAGE_FRAMES)
    n_comps = min(n_comps, data.n_obs)
    if distance_matrix is None:
        features = matrix[:, keep]
        if len(np.unique(features, axis=0)) != data.n_obs:
            raise ValueError('duplicate cells in the selected features: destiny drops duplicated rows, '
                             'which misaligns Seurat cell names; remove duplicates explicitly')
        result_dm = None
    else:
        if isinstance(distance_matrix, pd.DataFrame):
            if not (distance_matrix.index.equals(data.obs_names)
                    and distance_matrix.columns.equals(data.obs_names)):
                raise ValueError('distance_matrix DataFrame index and columns must equal obs_names')
            distance_matrix = distance_matrix.to_numpy()
        if not isinstance(distance_matrix, np.ndarray) or distance_matrix.shape != (data.n_obs, data.n_obs):
            raise ValueError('distance_matrix must be an (n_obs, n_obs) numpy array or DataFrame')
        result_dm = _numeric(distance_matrix, 'distance_matrix')
        off = ~np.eye(data.n_obs, dtype=bool)
        if (not np.array_equal(result_dm, result_dm.T) or (np.diag(result_dm) != 0).any()
                or (result_dm[off] <= 0).any()):
            raise ValueError('distance_matrix must be exactly symmetric with zero diagonal and '
                             'positive off-diagonal entries (zero distances mean duplicate cells)')
        features = None
    res = diffusion_map(features, metric=metric, distance=result_dm, n_eigs=n_comps, random_state=seed)
    stdev = np.asarray(res['eigenvalues'], dtype=float)
    embedding = res['eigenvectors']
    if weight_by_var:
        embedding = embedding * np.sqrt(np.where(stdev < 0, 0.0, stdev))
    embedding = np.ascontiguousarray(embedding, dtype=np.float64)
    config = dict(source=source, mask_var=mask_var, n_comps=n_comps,
                  metric=None if distance_matrix is not None else metric,
                  distance_matrix=distance_matrix is not None, weight_by_var=weight_by_var,
                  key_added=key_added, random_state=seed, k=int(res['k']),
                  n_local=[int(v) for v in res['n_local']], sigma_method='local', density_norm=True)
    native = dict(stdev=stdev, sigma=np.asarray(res['sigma'], dtype=float),
                  features=[str(v) for v in data.var_names[keep]])
    _warn_downstream(data, change='representation', key=obsm,
                     exclude=[('obsm', obsm), ('uns', key_added)])
    return _finish(data, 'run_diffusion_map', key_added, config, native,
                   [('obsm', obsm, embedding)], copy)
