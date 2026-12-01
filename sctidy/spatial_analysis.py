"""Explicit library-local coordinate graphs and descriptive spatial summaries.

kNN ties use cKDTree's deterministic selection on lexicographically sorted
observation IDs (not all equidistant neighbors); the union is symmetrized.
Distances are in caller-declared coordinate units, never inferred/rescaled.
"""
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.spatial import cKDTree

from sctidy.sc_annotation_transfer import _native, _candidate
from sctidy.sc_tidy_object import ScTidyObject
from sctidy.scanpy_workflow import _source, _positive_int, _positive_real, _bool
from sctidy.single_cell import _ids, _copy_metadata
from sctidy._threads import single_threaded

__all__ = ['build_spatial_neighbors', 'spatial_autocorrelation',
           'summarize_spatial_neighborhoods']


def _libraries(a, column):
    if column not in a.obs or a.obs[column].isna().any():
        raise ValueError('library_column must exist and contain no missing values')
    values = a.obs[column]
    return values.to_numpy(), list(pd.unique(values))


@single_threaded
def build_spatial_neighbors(data, *, coordinate_key, library_column, key_added,
                            units, k=None, radius=None, overwrite=False, inplace=False):
    """Build binary symmetric off-diagonal CSR graphs, independently per library.

    Exactly one of k/radius is required. k is capped at library size minus one;
    radius includes its boundary. Coincident observations remain distinct with
    zero physical distance, explicitly stored on the connectivity support.
    Default returns a detached object of the input type; inplace returns input.
    """
    a = _native(data)
    _bool(overwrite, 'overwrite')
    _bool(inplace, 'inplace')
    if inplace and a.is_view:
        raise ValueError('inplace views are unsupported')
    if not isinstance(key_added, str) or not key_added.strip():
        raise ValueError('key_added must be a nonblank string')
    if not isinstance(units, str) or not units.strip():
        raise ValueError('units must explicitly describe the coordinate units')
    if (k is None) == (radius is None):
        raise ValueError('provide exactly one of k or radius')
    if k is not None:
        k = _positive_int(k, 'k')
    if radius is not None:
        radius = _positive_real(radius, 'radius')
    libs, levels = _libraries(a, library_column)
    if coordinate_key not in a.obsm:
        raise ValueError('unknown coordinate_key')
    coords = np.asarray(a.obsm[coordinate_key])
    if (coords.ndim != 2 or coords.shape[1] < 2 or coords.dtype.kind not in 'iuf'
            or not np.isfinite(coords).all()):
        raise ValueError('coordinates must be finite real numeric with at least two dimensions')
    coords = coords.astype(float)
    ck, dk = key_added + '_connectivities', key_added + '_distances'
    if not overwrite and (key_added in a.uns or ck in a.obsp or dk in a.obsp):
        raise ValueError('existing graph destination requires overwrite=True')
    rows, cols = [], []
    for lib in levels:
        ix = np.flatnonzero(libs == lib)
        ix = ix[np.argsort(a.obs_names.to_numpy()[ix], kind='stable')]
        if len(ix) < 2:
            continue
        tree = cKDTree(coords[ix])
        if k is not None:
            # Query only O(n*k) candidates, never an n-by-n distance matrix.
            count = min(k + 1, len(ix))
            for j in range(len(ix)):
                _, neighbors = tree.query(coords[ix[j]], k=count, workers=1)
                neighbors = np.atleast_1d(neighbors)
                neighbors = neighbors[neighbors != j][:min(k, len(ix)-1)]
                rows.extend([int(ix[j])] * len(neighbors))
                cols.extend(ix[neighbors].tolist())
        else:
            # A dense radius graph necessarily has O(n^2) output edges, not a
            # dense fallback. Enumerate one neighborhood at a time.
            for j in range(len(ix)):
                neighbors = [v for v in tree.query_ball_point(coords[ix[j]], radius, workers=1) if v != j]
                rows.extend([int(ix[j])] * len(neighbors))
                cols.extend(ix[neighbors].tolist())
    w = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(a.n_obs, a.n_obs))
    w = w.maximum(w.T)
    w.setdiag(0)
    w.eliminate_zeros()
    w.data[:] = 1
    rr, cc = w.nonzero()
    distances = np.linalg.norm(coords[rr] - coords[cc], axis=1)
    if not np.isfinite(distances).all():
        raise ValueError('coordinate distance overflow')
    d = sparse.csr_matrix((distances, (rr, cc)), shape=w.shape)
    metadata = dict(connectivities_key=ck, distances_key=dk,
                    coordinate_key=coordinate_key, library_column=library_column,
                    units=units, method='knn' if k is not None else 'radius',
                    parameter=k if k is not None else radius,
                    tie_policy='cKDTree selection on sorted obs IDs; symmetric union',
                    coordinate_conversion='none')
    # Compute and validate everything before modifying the input.
    target = a if inplace else _candidate(a)
    target.obsp[ck] = w
    target.obsp[dk] = d
    target.uns[key_added] = metadata
    return data if inplace else (ScTidyObject(target) if isinstance(data, ScTidyObject) else target)


def _graph(a, graph_key, library_column):
    libs, levels = _libraries(a, library_column)
    if graph_key not in a.obsp or not sparse.issparse(a.obsp[graph_key]):
        raise ValueError('graph_key must explicitly name a sparse obsp graph')
    if a.obsp[graph_key].dtype.kind not in 'biuf':
        raise ValueError('graph must have real binary connectivity weights')
    w = a.obsp[graph_key].astype(float).tocsr(copy=True)
    w.sum_duplicates()
    w.eliminate_zeros()
    if not np.isfinite(w.data).all() or np.any(w.data != 1):
        raise ValueError('graph must have finite binary connectivity weights')
    if (w != w.T).nnz:
        raise ValueError('graph must be symmetric')
    r, c = w.nonzero()
    if np.any(libs[r] != libs[c]):
        raise ValueError('cross-library graph edges are forbidden')
    # Ignore self loops for both summaries.
    w.setdiag(0)
    w.eliminate_zeros()
    return w, libs, levels


def _bh_full(p):
    out = np.full(len(p), np.nan)
    valid = np.flatnonzero(np.isfinite(p))
    order = valid[np.argsort(p[valid], kind='stable')]
    if len(order):
        adjusted = p[order] * len(p) / np.arange(1, len(order) + 1)
        out[order] = np.minimum(1, np.minimum.accumulate(adjusted[::-1])[::-1])
    return out


@single_threaded
def spatial_autocorrelation(data, *, source, graph_key, library_column,
                            features, n_permutations, random_seed):
    """Global Moran I per library/feature, excluding isolates; no patient inference.

    Positive-autocorrelation right-tail permutations use the actual seeded RNG.
    BH uses the full requested feature family per library, including undefined
    tests in the family size. Feature IDs and request order are preserved.
    """
    a = _native(data)
    b = _positive_int(n_permutations, 'n_permutations', minimum=0)
    random_seed = _positive_int(random_seed, 'random_seed', minimum=0)
    rng = np.random.default_rng(random_seed)
    w, libs, levels = _graph(a, graph_key, library_column)
    x, var = _source(a, source)
    names = _ids(features, 'features')
    if not len(names) or not names.isin(var.index).all():
        raise ValueError('features must be nonempty exact source feature IDs')
    if not (sparse.issparse(x) or isinstance(x, np.ndarray)) or x.dtype.kind not in 'iuf':
        raise ValueError('expression source must be real numeric in-memory storage')
    if sparse.issparse(x):
        x = x.tocsc()
    # Validate requested expression even at isolates; never silently drop NaNs.
    for j in var.index.get_indexer(names):
        column = x[:, j]
        values = column.data if sparse.issparse(column) else column
        if not np.isfinite(values).all():
            raise ValueError('requested expression contains nonfinite values')
    rows = []
    for lib in levels:
        ix = np.flatnonzero(libs == lib)
        local = w[ix][:, ix]
        active = np.asarray(local.sum(axis=1)).ravel() > 0
        ix = ix[active]
        local = local[active][:, active]
        n, s0 = len(ix), float(local.sum())
        first = len(rows)
        for name, j in zip(names, var.index.get_indexer(names)):
            col = x[ix, j]
            y = np.asarray(col.toarray() if sparse.issparse(col) else col, dtype=float).ravel()
            z = y - y.mean() if n else y
            denom = float(z @ z)
            value, p = np.nan, np.nan
            if n >= 3 and s0 > 0 and denom > 0:
                def statistic(v):
                    return float(n / s0 * (v @ (local @ v)) / denom)
                value = statistic(z)
                if b:
                    exceed = sum(statistic(rng.permutation(z)) >= value for _ in range(b))
                    p = (1 + exceed) / (b + 1)
            rows.append(dict(library=lib, feature_id=name, n_obs=n, S0=s0,
                             morans_I=value, p_value=p))
        q = _bh_full(np.array([r['p_value'] for r in rows[first:]]))
        for row, adjusted in zip(rows[first:], q):
            row['fdr'] = adjusted
    return pd.DataFrame(rows)


@single_threaded
def summarize_spatial_neighborhoods(data, *, graph_key, library_column, annotation_column):
    """Long observed neighbor counts, not enrichment or a significance test.

    Return named tables so the complete, detached original obs metadata is kept
    without colliding with reserved result-column names. Missing labels are not
    categories; a valid numeric zero is. Proportions divide by labeled neighbors.
    """
    a = _native(data)
    w, _, _ = _graph(a, graph_key, library_column)
    if annotation_column not in a.obs:
        raise ValueError('unknown annotation_column')
    labels = a.obs[annotation_column]
    groups = list(pd.unique(labels.dropna()))
    valid = labels.notna().to_numpy()
    totals = np.asarray(w.sum(axis=1)).ravel().astype(int)
    labeled = np.asarray(w @ valid.astype(int)).ravel().astype(int)
    rows = []
    for group in groups:
        mask = labels.eq(group).fillna(False).to_numpy(dtype=bool)
        counts = np.asarray(w @ mask.astype(int)).ravel().astype(int)
        for i, obs_id in enumerate(a.obs_names):
            rows.append(dict(obs_id=obs_id, neighbor_group=group,
                             neighbor_count=counts[i], n_neighbors=totals[i],
                             n_labeled_neighbors=labeled[i],
                             proportion=counts[i] / labeled[i] if labeled[i] else np.nan))
    table = pd.DataFrame(rows, columns=['obs_id', 'neighbor_group', 'neighbor_count',
                                      'n_neighbors', 'n_labeled_neighbors', 'proportion'])
    if len(table):
        order = {name: i for i, name in enumerate(a.obs_names)}
        table = table.sort_values('obs_id', key=lambda s: s.map(order), kind='stable').reset_index(drop=True)
    return {'neighborhoods': table, 'obs': _copy_metadata(a.obs)}
