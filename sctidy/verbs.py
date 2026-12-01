"""dplyr/Seurat-style tidy verbs on cell metadata, as thin pandas/AnnData wrappers.

Function forms take the data as the first positional argument so that they
compose with the ``>>>`` pipeline (``obj >>> filter("celltype == 'T'") >>>
count("sample")``). ``ScTidyObject`` exposes the same verbs as methods.

Names follow dplyr. Use the ``ScTidyObject`` methods or a module prefix
(``from sctidy import verbs as tv``; ``tv.filter(...)``) so that nothing in the
caller's namespace is replaced. ``from sctidy.verbs import filter`` (or ``*``)
shadows Python's builtin ``filter``, as ``dplyr::filter`` masks
``stats::filter`` in R; an unqualified ``select`` likewise replaces a
``from numpy import select``. ``__all__`` limits ``*`` imports to the public
verbs, selectors and classes.

Semantics (see docs/TIDY_VERBS.md):

- Expression strings are evaluated with ``DataFrame.eval`` (python engine) on
  the relevant table; ``@name`` resolves ``name`` in the caller's scope,
  including through ``>>>`` pipeline stages.
- NA in a filter condition drops the cell (dplyr behaviour). String conditions
  are evaluated on a nullable-dtype view, so ``x != v`` is NA (dropped) where
  ``x`` is missing, for float, object and categorical columns alike.
- ``col`` builds deferred column expressions (``tv.col.celltype == 'T'``,
  ``tv.col('pct.1') > 0.1``) accepted wherever a condition, mutate value or
  summarise aggregation is; in filter/subset they follow the same NA rules.
- DataFrame-only use (tables path) does not import AnnData or SciPy.
- Results are new objects/tables; ``inplace=True`` (ScTidyObject only) modifies
  and returns the same wrapper.
"""
import re

import numpy as np
import pandas as pd

from sctidy.tidy_table import _copy_metadata
from sctidy._tidy_frame import (  # noqa: F401  (re-exported for ScTidyObject)
    _ColumnExpression, _ColumnReference, _Descending, _Selector, _arrange_order, _as_mask,
    _caller_env, _check_sort_key, _column, _condition, _conditions, _count, _detached, _flatten,
    _group_columns, _is_boolish, _mutated, _resolve, _summarise, _unknown,
    _case_when, _coalesce, _distinct_mask, _join_frames, _n, _recode, _renamed_columns,
    _row_match, _slice_head_positions, _slice_sample_positions, _str_c,
    _bind_rows, _pivot_longer, _pivot_wider, _separate, _unite)

__all__ = ['Selector', 'GroupedFrame', 'col', 'col_contains', 'col_starts_with', 'col_ends_with',
           'col_matches', 'everything', 'row_contains', 'row_starts_with', 'row_ends_with',
           'row_matches', 'desc', 'case_when', 'recode', 'coalesce', 'str_c', 'n',
           'filter', 'arrange', 'select', 'select_features', 'mutate', 'subset', 'fetch', 'count',
           'group_by', 'summarise', 'distinct', 'rename', 'slice_head', 'slice_sample', 'join',
           'separate', 'unite', 'bind_rows', 'pivot_longer', 'pivot_wider']

# AnnData-facing helpers are imported lazily so DataFrame-only verbs stay light.


def _sc():
    from sctidy import sc_tidy_object
    return sc_tidy_object

_PREFIXES = ('obs:', 'feature:', 'embedding:')


class Selector(_Selector):
    """Lazy column selector resolved against a table's column names."""

    def __init__(self, kind, patterns=(), ignore_case=True):
        super().__init__(kind, patterns, ignore_case)

    def resolve(self, columns):
        """Matched names: pattern order, then table order; de-duplicated."""
        return super().resolve(columns)


def col_contains(*patterns, ignore_case=True):
    """Columns whose names contain any literal substring (dplyr ``contains``)."""
    return Selector('contains', patterns, ignore_case)


def col_starts_with(*prefixes, ignore_case=True):
    """Columns whose names start with any prefix (dplyr ``starts_with``)."""
    return Selector('starts_with', prefixes, ignore_case)


def col_ends_with(*suffixes, ignore_case=True):
    """Columns whose names end with any suffix (dplyr ``ends_with``)."""
    return Selector('ends_with', suffixes, ignore_case)


def col_matches(*patterns, ignore_case=True):
    """Columns whose names any regular expression matches (``re.search``; dplyr ``matches``)."""
    return Selector('matches', patterns, ignore_case)


def everything():
    """All columns in table order (dplyr ``everything``)."""
    return Selector('everything')

col = _ColumnReference()


# Row-level text tests: the same pattern rules as the col_* selectors, applied to
# each value of ``x`` (stringr ``str_detect`` / ``str_starts`` / ``str_ends``).
# Non-text values are compared as ``str(value)``; a missing value gives NA, which
# ``filter`` drops. Several patterns combine with OR.
def row_contains(x, /, *patterns, ignore_case=True):
    """Per row: does ``x`` contain any literal substring? (boolean, NA where missing)."""
    return _row_match('contains', x, patterns, ignore_case)


def row_starts_with(x, /, *prefixes, ignore_case=True):
    """Per row: does ``x`` start with any prefix? (boolean, NA where missing)."""
    return _row_match('starts_with', x, prefixes, ignore_case)


def row_ends_with(x, /, *suffixes, ignore_case=True):
    """Per row: does ``x`` end with any suffix? (boolean, NA where missing)."""
    return _row_match('ends_with', x, suffixes, ignore_case)


def row_matches(x, /, *patterns, ignore_case=True):
    """Per row: does any regular expression match ``x`` (``re.search``)? (boolean, NA where missing)."""
    return _row_match('matches', x, patterns, ignore_case)


def desc(key, /):
    """Descending sort key for ``arrange`` (dplyr ``desc``); missing values stay last."""
    if isinstance(key, _Descending):
        raise TypeError('desc(desc(...)) is not supported; pass the key itself')
    _check_sort_key(key)
    return _Descending(key)


# --------------------------------------------------------------------------- #
# Value functions (deferred; used in mutate, summarise and filter)
# --------------------------------------------------------------------------- #
def case_when(*cases, default=None):
    """Value of the first true ``(condition, value)`` case per row; ``default`` otherwise.

    Conditions follow the ``filter`` rules: a query string (``@name`` resolves
    here), col expression, boolean vector or callable, and a comparison with
    a missing value is not true. ``default`` is NA unless given;
    ``default=tv.col.x`` keeps ``x`` where no case applies. String results are
    categorical, levels in case order then ``default``.
    """
    return _case_when(cases, default, _caller_env(1))


def recode(x, /, mapping, *, unmatched='keep', check_keys=True):
    """Replace column values by ``mapping`` ({old: new}; ``None`` sets NA).

    ``unmatched`` decides values without a mapping: keep them (``'keep'``),
    set NA (``'na'``) or raise (``'error'``). Keys found nowhere in the column
    (categorical: not a level) raise unless ``check_keys=False``. Categorical
    columns keep their level order; levels are renamed or merged.
    """
    return _recode(x, mapping, unmatched, check_keys)


def coalesce(*values):
    """First non-missing value per row across col expressions, scalars or vectors.

    Categorical inputs keep their levels and gain the fill values as levels;
    mixing value types (e.g. strings and numbers) raises ``TypeError``.
    """
    return _coalesce(values)


def str_c(*values, sep=''):
    """Join values row-wise into strings; a missing part gives NA (stringr ``str_c``)."""
    return _str_c(values, sep)


def n():
    """Row count: per group in grouped ``mutate``/``summarise``, else of the table."""
    return _n()


class GroupedFrame:
    """Grouped view of a metadata table (dplyr ``group_by``); read-only."""

    def __init__(self, frame, columns, drop_unused=True):
        if not isinstance(frame, pd.DataFrame):
            raise TypeError('GroupedFrame wraps a pandas DataFrame')
        if not isinstance(drop_unused, bool):
            raise TypeError('drop_unused must be bool')
        self._frame = frame.copy(deep=True)
        self._columns = _group_columns(self._frame, columns)
        if not self._columns:
            raise ValueError('group_by() needs at least one column')
        self._drop_unused = drop_unused

    @property
    def groups(self):
        return list(self._columns)

    @property
    def data(self):
        return self._frame.copy(deep=True)

    def summarise(self, /, **aggregations):
        """One row per group; aggregations are (column, func), callables or expressions."""
        return _summarise(self._frame, self._columns, self._drop_unused, aggregations, _caller_env(1))


    def count(self, *, prop=False, sort=False, name='n'):
        return _count(self._frame, self._columns, prop, sort, name, self._drop_unused)

    def ungroup(self):
        return self._frame.copy(deep=True)

    def __repr__(self):
        return (f'GroupedFrame(rows={len(self._frame)}, groups={self._columns!r}, '
                f'drop_unused={self._drop_unused})')


# --------------------------------------------------------------------------- #
# Object-level implementations (shared by ScTidyObject methods and functions)
# --------------------------------------------------------------------------- #
def _bool(value, name='inplace'):
    if not isinstance(value, (bool, np.bool_)):
        raise TypeError(f'{name} must be bool')
    return bool(value)


def _metadata_copy(adata, *, obs=None, var=None):
    """New AnnData sharing X/layers/obsm/obsp/varm/varp/raw buffers with ``adata``.

    Only metadata (obs, var, uns) is copied; non-inplace metadata verbs must not
    duplicate expression matrices or graphs.
    """
    import anndata as ad
    from copy import deepcopy
    result = ad.AnnData(
        X=adata.X,
        obs=_copy_metadata(adata.obs) if obs is None else obs,
        var=_copy_metadata(adata.var) if var is None else var,
        uns=deepcopy(dict(adata.uns)),
        obsm=dict(adata.obsm), varm=dict(adata.varm),
        layers=dict(adata.layers), obsp=dict(adata.obsp), varp=dict(adata.varp))
    if adata.raw is not None:
        result.raw = adata.raw
    return result


def _check_idents(obj, frame, verb):
    """Refuse results that would drop the registered idents column or make it
    non-categorical; the user must change idents first."""
    sc = _sc()
    ident = sc._mapping(sc._record(obj._adata), 'defaults').get('idents')
    if not isinstance(ident, str) or ident not in obj._adata.obs:
        return
    if ident not in frame.columns:
        raise ValueError(f'{verb}() would drop the registered idents column {ident!r}; change '
                         f"idents first, e.g. obj = obj.SetIdents('<other column>')")
    if not isinstance(frame[ident].dtype, pd.CategoricalDtype):
        raise ValueError(f'{verb}() would make the registered idents column {ident!r} '
                         f'non-categorical ({frame[ident].dtype}); change idents first with '
                         f"obj.SetIdents('<other column>'), or keep {ident!r} categorical")


def _commit_obs(obj, frame, inplace, verb='mutate'):
    _check_idents(obj, frame, verb)
    if inplace:
        obj._adata.obs = frame
        return obj
    return _sc().ScTidyObject(_metadata_copy(obj._adata, obs=frame))


def _select_frame(frame, columns, drop, label):
    if not columns and drop is None:
        raise TypeError('select() needs at least one column, selector, or drop=')
    keep = _resolve(frame.columns, columns, label) if columns else list(frame.columns)
    if drop is not None:
        drop = [drop] if isinstance(drop, (str, _Selector)) else drop
        removed = set(_resolve(frame.columns, [drop], label))
        keep = [c for c in keep if c not in removed]
    return keep


def _select_object(obj, columns, drop, inplace, axis):
    inplace = _bool(inplace)
    frame = obj._adata.obs if axis == 'obs' else obj._adata.var
    keep = _select_frame(frame, columns, drop, 'metadata column' if axis == 'obs' else 'feature column')
    result = _copy_metadata(frame.loc[:, keep])
    if axis == 'obs':
        return _commit_obs(obj, result, inplace, 'select')
    if inplace:
        obj._adata.var = result
        return obj
    return _sc().ScTidyObject(_metadata_copy(obj._adata, var=result))


def _drop_levels_frame(frame):
    """Copy of ``frame`` without unused categorical levels; the kept levels keep their order."""
    result = frame.copy(deep=False)
    for i, name in enumerate(frame.columns):
        column = frame.iloc[:, i]
        if isinstance(column.dtype, pd.CategoricalDtype):
            result.isetitem(i, column.cat.remove_unused_categories())
    return result


def _drop_levels_adata(adata):
    """Drop unused obs/var levels in place; trim matching ``uns['<col>_colors']``."""
    for axis in ('obs', 'var'):
        frame = getattr(adata, axis)
        pruned = _drop_levels_frame(frame)
        for name in frame.columns:
            if not isinstance(frame[name].dtype, pd.CategoricalDtype):
                continue
            old, new = list(frame[name].cat.categories), list(pruned[name].cat.categories)
            key = f'{name}_colors'
            if axis == 'obs' and len(new) < len(old) and key in adata.uns:
                colors = adata.uns[key]
                try:
                    if len(colors) == len(old):
                        keep = [old.index(c) for c in new]
                        adata.uns[key] = (colors[keep] if isinstance(colors, np.ndarray)
                                          else [colors[i] for i in keep])
                except TypeError:
                    pass
        setattr(adata, axis, pruned)


def _subset_object(obj, obs_ids, feature_ids, inplace, drop_levels=False):
    from sctidy.single_cell import subset as subset_adata
    result = subset_adata(obj._adata, obs_ids=obs_ids, feature_ids=feature_ids)
    if drop_levels:
        _drop_levels_adata(result)
    if inplace:
        obj._adata = result
        return obj
    return _sc().ScTidyObject(result)


def _filter_object(obj, conditions, env, inplace, drop_levels=False):
    inplace = _bool(inplace)
    drop_levels = _bool(drop_levels, 'drop_levels')
    meta = obj._adata.obs
    mask = _conditions(meta, conditions, env)
    if not mask.any():
        raise ValueError('no cells satisfy the filter conditions')
    return _subset_object(obj, meta.index[mask].tolist(), None, inplace, drop_levels)


def _keep_cells(obj, positions, inplace, verb):
    """Subset cells to ``positions`` (kept in the object's cell order)."""
    inplace = _bool(inplace)
    positions = np.asarray(positions, dtype=np.intp)
    if not len(positions):
        raise ValueError(f'{verb}() selects no cells')
    if len(np.unique(positions)) != len(positions):
        raise ValueError(f'{verb}() would repeat cells; an object cannot hold duplicate cells')
    names = obj._adata.obs_names
    return _subset_object(obj, names[np.sort(positions)].tolist(), None, inplace)


def _slice_head_object(obj, n, prop, by, order_by, inplace):
    return _keep_cells(obj, _slice_head_positions(obj._adata.obs, n, prop, by, order_by),
                       inplace, 'slice_head')


def _slice_sample_object(obj, n, prop, by, replace, random_seed, inplace):
    if _bool(replace, 'replace'):
        raise ValueError('slice_sample(replace=True) would repeat cells; an object cannot hold '
                         'duplicate cells (sample obj.meta instead)')
    positions = _slice_sample_positions(obj._adata.obs, n, prop, by, replace, random_seed)
    return _keep_cells(obj, positions, inplace, 'slice_sample')


def _distinct_object(obj, columns, keep, inplace):
    mask = _distinct_mask(obj._adata.obs, columns, keep)
    return _keep_cells(obj, np.flatnonzero(mask), inplace, 'distinct')


def _rename_object(obj, mapping, inplace):
    """Rename obs columns; the registered idents column and colour palettes follow."""
    inplace = _bool(inplace)
    adata = obj._adata
    names = _renamed_columns(list(adata.obs.columns), mapping)
    frame = _copy_metadata(adata.obs)
    frame.columns = names
    sc = _sc()
    ident = sc._mapping(sc._record(adata), 'defaults').get('idents')
    if inplace:
        adata.obs = frame
        target = obj
    else:
        target = sc.ScTidyObject(_metadata_copy(adata, obs=frame))
    uns = target._adata.uns
    if isinstance(ident, str) and ident in mapping:
        uns['sctidy']['defaults']['idents'] = mapping[ident]
    palettes = {old: uns.pop(f'{old}_colors') for old in mapping if f'{old}_colors' in uns}
    for old, colors in palettes.items():
        uns[f'{mapping[old]}_colors'] = colors
    return target


def _separate_object(obj, column, into, sep, too_few, too_many, remove, inplace):
    inplace = _bool(inplace)
    frame = _separate(obj._adata.obs, column, into, sep, too_few, too_many, remove)
    return _commit_obs(obj, frame, inplace, 'separate')


def _unite_object(obj, column, columns, sep, remove, skip_na, inplace):
    inplace = _bool(inplace)
    frame = _unite(obj._adata.obs, column, columns, sep, remove, skip_na)
    return _commit_obs(obj, frame, inplace, 'unite')


def _join_object(obj, y, by, relationship, suffix, inplace):
    """Left join a table onto the cell metadata; never adds or drops cells."""
    inplace = _bool(inplace)
    if relationship not in ('many-to-one', 'one-to-one'):
        raise ValueError("join() on an object adds columns to cells and cannot add rows; "
                         "relationship must be 'many-to-one' or 'one-to-one'")
    result = _join_frames(obj._adata.obs, y, by, 'left', relationship, suffix)
    return _commit_obs(obj, result, inplace, 'join')


def _arrange_object(obj, keys, inplace, na_position='last'):
    from sctidy.single_cell import _detach_target_metadata, _restore_category_colors, _validate
    inplace = _bool(inplace)
    adata = obj._adata
    _validate(adata)
    if adata.isbacked:
        raise ValueError('arrange() reorders the matrices; call to_memory() on a backed AnnData first')
    order = _arrange_order(adata.obs, keys, na_position)
    result = adata[order].copy()
    # Keep complete categorical levels and colours, as single_cell.subset does.
    result.obs = _copy_metadata(adata.obs.iloc[order])
    _detach_target_metadata(result)
    _restore_category_colors(adata, result)
    if inplace:
        obj._adata = result
        return obj
    return _sc().ScTidyObject(result)


def _ids_from(spec, index, frame, env, label):
    """Resolve cells/features: condition, callable, ID list, selector or mask."""
    if spec is None:
        return None
    if isinstance(spec, _Selector):
        ids = spec.resolve(index)
    elif isinstance(spec, str) or callable(spec):
        ids = index[_condition(frame, spec, env, label)].tolist()
    else:
        values = spec if isinstance(spec, (pd.Series, np.ndarray)) else np.asarray(list(spec), dtype=object)
        dtype = values.dtype
        if len(values) and (dtype == bool or pd.api.types.is_bool_dtype(dtype)
                            or (dtype == object and _is_boolish(values) and pd.notna(values).any())):
            ids = index[_as_mask(values, index, f'{label} mask')].tolist()
        else:
            ids = list(values)
            for item in ids:
                if not isinstance(item, str):
                    raise TypeError(f'{label} IDs must be strings, or pass a boolean mask')
                if item not in index:
                    raise KeyError(_unknown(item, index, label))
    if not ids:
        raise ValueError(f'no {label}s selected')
    return ids


def _reduction_lookup(adata):
    """Lowercase reduction name -> obsm keys (registered names take precedence)."""
    from sctidy._api_utils import reduction_names
    return reduction_names(adata)


def _embedding_hit(adata, lookup, name):
    """(obsm key, 0-based column), None, or a ValueError describing a bad match.

    Embedding columns are ``<reduction>_<k>`` with a lowercase reduction name
    (``umap_1``, ``pca_2``); 'UMAP_1' or 'X_umap_1' are rejected with the
    name to use.
    """
    found = re.fullmatch(r'(.+)_(\d+)', name)
    if not found:
        return None
    prefix, component = found.group(1), int(found.group(2))
    keys = lookup.get(prefix)
    if not keys:
        stem = prefix[2:] if prefix.startswith('X_') and len(prefix) > 2 else prefix
        if stem.lower() in lookup:
            return ValueError(f'unknown embedding column {name!r}; use {f"{stem.lower()}_{component}"!r} '
                              '(lowercase <reduction>_<k>)')
        return None
    if len(keys) > 1:
        return ValueError(f'{name!r} matches several embeddings {sorted(keys)}; register the '
                          "intended one in uns['sctidy']['reductions'] (registered names win)")
    key = next(iter(keys))
    width = adata.obsm[key].shape[1]
    if not 1 <= component <= width:
        return ValueError(f'{name!r}: component {component} is outside 1..{width} of obsm[{key!r}]')
    return key, component - 1


def _available_sources(adata):
    sc = _sc()
    names = [n for n in sc._mapping(sc._record(adata), 'sources') if isinstance(n, str)]
    if adata.X is not None:
        names.append('X')
    if adata.raw is not None:
        names.append('raw')
    names += [f'layer:{name}' for name in adata.layers.keys()]
    return list(dict.fromkeys(names))


def _no_source_message(adata, gene):
    sources = _available_sources(adata)
    if not sources:
        return 'features requested but the object has no expression matrix (X, raw or layers)'
    example = next((s for s in sources if s.startswith('layer:')), sources[0])
    return (f'features requested but no expression source is set. Available sources: '
            f'{", ".join(repr(s) for s in sources)}. Choose one per call, e.g. '
            f'obj.fetch({gene!r}, source={example!r}), or set a default with '
            f'obj = obj.SetDefaultSource({example!r})')


def _fetch_object(obj, variables, source, layer, max_values):
    adata = obj._adata
    if layer is not None:
        if source is not None:
            raise ValueError('pass either source= or layer=, not both')
        if not isinstance(layer, str) or not layer:
            raise TypeError('layer must be a nonempty layer name')
        source = f'layer:{layer}'
    if source is None:
        sc = _sc()
        source = sc._mapping(sc._record(adata), 'defaults').get('source')
    if isinstance(max_values, bool) or not isinstance(max_values, (int, np.integer)) or max_values < 0:
        raise ValueError('max_values must be a nonnegative integer')
    features = adata.raw.var_names if source == 'raw' and adata.raw is not None else adata.var_names
    obs_columns = adata.obs.columns
    lookup = _reduction_lookup(adata)
    requested = []
    for spec in _flatten(variables):
        if isinstance(spec, _Selector):
            pool = list(dict.fromkeys([*map(str, obs_columns), *map(str, features)]))
            requested.extend(spec.resolve(pool))
        elif isinstance(spec, str):
            requested.append(spec)
        else:
            raise TypeError(f'fetch() variables must be names or selectors, not {type(spec).__name__}')
    requested = list(dict.fromkeys(requested))
    if not requested:
        raise ValueError('fetch() needs at least one variable')
    plan = []
    for name in requested:
        prefixed = name not in obs_columns and name not in features and name.startswith(_PREFIXES)
        if prefixed:
            kind, name = name.split(':', 1)
            kinds = (kind,)
        else:
            kinds = ('obs', 'feature', 'embedding')
        hits, problem = {}, None
        for kind in kinds:
            if kind == 'obs':
                hit = name in obs_columns
            elif kind == 'feature':
                hit = name in features
            else:
                hit = _embedding_hit(adata, lookup, name)
                if isinstance(hit, ValueError):
                    problem, hit = hit, None
            if hit:
                hits[kind] = hit
        if len(hits) > 1:
            choices = ', '.join(f"'{k}:{name}'" for k in hits)
            raise ValueError(f'{name!r} is ambiguous ({" and ".join(hits)}); disambiguate with {choices}')
        if not hits:
            if problem is not None:
                raise problem
            pool = {'obs': list(obs_columns), 'feature': list(features),
                    'embedding': [f'{n}_1' for n in sorted(lookup)]}
            candidates = [str(x) for k in kinds for x in pool[k]]
            raise KeyError(_unknown(name, candidates, kinds[0] if prefixed else 'variable'))
        kind, hit = next(iter(hits.items()))
        plan.append((name, kind, hit))
    names = [p[0] for p in plan]
    duplicated = sorted({x for x in names if names.count(x) > 1})
    if duplicated:
        raise ValueError(f'duplicate output columns: {duplicated}')
    genes = [name for name, kind, _ in plan if kind == 'feature']
    columns = {}
    if genes:
        if source is None:
            raise ValueError(_no_source_message(adata, genes[0]))
        if adata.n_obs * len(genes) > max_values:
            raise ValueError('expression exceeds max_values before densification')
        from scipy import sparse
        from sctidy.single_cell import get_expression
        expression = get_expression(adata, source=source, feature_ids=genes, order='request')
        matrix = expression.matrix
        matrix = matrix.toarray() if sparse.issparse(matrix) else np.asarray(matrix)
        for i, gene in enumerate(expression.feature_ids):
            columns[gene] = pd.Series(matrix[:, i], index=adata.obs_names)
    obs = [name for name, kind, _ in plan if kind == 'obs']
    if obs:
        detached = _copy_metadata(adata.obs.loc[:, obs])
        for name in obs:
            columns[name] = detached[name]
    if any(kind == 'embedding' for _, kind, _ in plan):
        from sctidy.single_cell import _embedding
    for name, kind, hit in plan:
        if kind == 'embedding':
            key, component = hit
            columns[name] = _embedding(adata, key).iloc[:, component].rename(name)
    result = pd.DataFrame({name: columns[name] for name in names}, index=adata.obs_names.copy())
    return result


# --------------------------------------------------------------------------- #
# Input dispatch for the function forms
# --------------------------------------------------------------------------- #
def _object(data, verb, inplace=False):
    ScTidyObject = _sc().ScTidyObject
    import anndata as ad
    if isinstance(data, ScTidyObject):
        return data
    if isinstance(data, ad.AnnData):
        if _bool(inplace):
            raise TypeError(f'{verb}(inplace=True) needs a ScTidyObject; wrap the AnnData explicitly')
        return ScTidyObject(data)
    raise TypeError(f'{verb}() expects a ScTidyObject or AnnData, not {type(data).__name__}')


def _frame_input(data, verb, inplace=False):
    if isinstance(data, pd.DataFrame):
        if _bool(inplace):
            raise TypeError(f'{verb}(inplace=True) is not supported for DataFrame input')
        return True
    return False


def _meta_frame(data, verb):
    if isinstance(data, pd.DataFrame):
        return data
    return _object(data, verb).meta


# --------------------------------------------------------------------------- #
# Public function forms (pipeline friendly)
# --------------------------------------------------------------------------- #
def filter(data, /, *conditions, drop_levels=False, inplace=False):
    """Keep cells (rows) satisfying all conditions; NA drops the cell.

    ``drop_levels=True`` removes categorical levels no kept row uses.
    """
    env = _caller_env(1)
    if _frame_input(data, 'filter', inplace):
        result = _detached(data.loc[_conditions(data, conditions, env)])
        return _drop_levels_frame(result) if _bool(drop_levels, 'drop_levels') else result
    return _filter_object(_object(data, 'filter', inplace), conditions, env, inplace, drop_levels)


def arrange(data, /, *keys, na_position='last', inplace=False):
    """Reorder cells (rows) by keys (dplyr ``arrange``); stable, missing values last or first."""
    if _frame_input(data, 'arrange', inplace):
        return _detached(data.iloc[_arrange_order(data, keys, na_position)])
    return _arrange_object(_object(data, 'arrange', inplace), keys, inplace, na_position)


def select(data, /, *columns, drop=None, inplace=False):
    """Keep chosen cell metadata columns; ``drop=`` excludes names/selectors."""
    if _frame_input(data, 'select', inplace):
        return _detached(data.loc[:, _select_frame(data, columns, drop, 'column')])
    return _select_object(_object(data, 'select', inplace), columns, drop, inplace, 'obs')


def select_features(data, /, *columns, drop=None, inplace=False):
    """Keep chosen feature (var) metadata columns."""
    return _select_object(_object(data, 'select_features', inplace), columns, drop, inplace, 'var')


def mutate(data, /, *, by=None, inplace=False, **columns):
    """Add or replace cell metadata columns (sequential, like dplyr).

    ``by`` evaluates each value within groups of these columns (dplyr ``.by``).
    """
    env = _caller_env(1)
    if _frame_input(data, 'mutate', inplace):
        return _mutated(data, columns, env, by)
    obj = _object(data, 'mutate', inplace)
    inplace = _bool(inplace)
    return _commit_obs(obj, _mutated(obj.meta, columns, env, by), inplace)


def subset(data, /, cells=None, features=None, *, drop_levels=False, inplace=False):
    """Seurat-style subset by cells and/or features; ``drop_levels`` prunes unused levels."""
    env = _caller_env(1)
    obj = _object(data, 'subset', inplace)
    inplace = _bool(inplace)
    drop_levels = _bool(drop_levels, 'drop_levels')
    obs_ids = _ids_from(cells, obj._adata.obs_names, obj._adata.obs, env, 'cell')
    feature_ids = _ids_from(features, obj._adata.var_names, obj._adata.var, env, 'feature')
    return _subset_object(obj, obs_ids, feature_ids, inplace, drop_levels)


def fetch(data, /, *variables, source=None, layer=None, max_values=1000000):
    """Seurat ``FetchData``: metadata, features and embedding columns by cell."""
    return _fetch_object(_object(data, 'fetch'), variables, source, layer, max_values)


def count(data, /, *columns, prop=False, sort=False, name='n', drop_unused=True):
    """Cells per combination of metadata columns (dplyr ``count``)."""
    if isinstance(data, GroupedFrame):
        if columns or not drop_unused:
            raise ValueError('grouped count() uses the group_by() columns and drop_unused')
        return data.count(prop=prop, sort=sort, name=name)
    return _count(_meta_frame(data, 'count'), columns, prop, sort, name, drop_unused)


def group_by(data, /, *columns, drop_unused=True):
    """Grouped view for ``summarise``/``count``."""
    return GroupedFrame(_meta_frame(data, 'group_by'), columns, drop_unused)


def summarise(data, /, *, by=None, **aggregations):
    """Summarise metadata: per group for a ``group_by`` result or ``by`` columns."""
    env = _caller_env(1)
    if isinstance(data, GroupedFrame):
        if by is not None:
            raise ValueError('summarise(): pass by= or a group_by() result, not both')
        return _summarise(data._frame, data._columns, data._drop_unused, aggregations, env)
    frame = _meta_frame(data, 'summarise')
    columns = [] if by is None else _group_columns(frame, [by])
    return _summarise(frame, columns, True, aggregations, env)


def _grouped_input(data, by, verb):
    """(frame or object, by) for verbs that also accept a GroupedFrame."""
    if isinstance(data, GroupedFrame):
        if by is not None:
            raise ValueError(f'{verb}(): pass by= or a group_by() result, not both')
        return data._frame, data._columns
    return data, by


def slice_head(data, /, n=None, *, prop=None, by=None, order_by=None, inplace=False):
    """First ``n`` (or ``prop``) rows per group, optionally after ``order_by``.

    ``order_by`` takes ``arrange`` keys (a name, col expression, ``desc(...)``
    or a list); ``slice_head(n=3, order_by=desc('score'), by='cluster')`` is
    dplyr ``slice_max(score, n = 3, with_ties = FALSE, by = cluster)``. Ties
    never add rows. DataFrames come back group by group (groups in order of
    first appearance); objects keep their cell order.
    """
    data, by = _grouped_input(data, by, 'slice_head')
    if _frame_input(data, 'slice_head', inplace):
        return _detached(data.iloc[_slice_head_positions(data, n, prop, by, order_by)])
    return _slice_head_object(_object(data, 'slice_head', inplace), n, prop, by, order_by, inplace)


def slice_sample(data, /, n=None, *, prop=None, by=None, replace=False, random_seed=0, inplace=False):
    """Random ``n`` (or ``prop``) rows per group (NumPy ``default_rng(random_seed)``).

    Without ``replace`` a group gives at most all of its rows. Objects keep
    their cell order and cannot sample with replacement.
    """
    data, by = _grouped_input(data, by, 'slice_sample')
    if _frame_input(data, 'slice_sample', inplace):
        return _detached(data.iloc[_slice_sample_positions(data, n, prop, by, replace, random_seed)])
    obj = _object(data, 'slice_sample', inplace)
    return _slice_sample_object(obj, n, prop, by, replace, random_seed, inplace)


def distinct(data, /, *columns, keep='first', inplace=False):
    """Rows whose ``columns`` (default: all) are not repeated; all columns are kept.

    ``keep``: ``'first'`` or ``'last'`` occurrence, or ``False`` to drop every
    repeated row. Missing values compare equal.
    """
    if _frame_input(data, 'distinct', inplace):
        return _detached(data.loc[_distinct_mask(data, columns, keep)])
    return _distinct_object(_object(data, 'distinct', inplace), columns, keep, inplace)


def rename(data, /, mapping, *, inplace=False):
    """Rename columns with ``mapping={'old': 'new'}``.

    On objects the registered idents column and ``uns['<col>_colors']`` follow.
    """
    if _frame_input(data, 'rename', inplace):
        result = _detached(data)
        result.columns = _renamed_columns(list(data.columns), mapping)
        return result
    return _rename_object(_object(data, 'rename', inplace), mapping, inplace)


def join(data, y, /, by, *, how='left', relationship='many-to-one', suffix=None, inplace=False):
    """Join table ``y`` onto ``data`` by key columns.

    ``by``: a name, a list of names, or ``{'x_column': 'y_column'}``. ``how``:
    ``'left'``, ``'inner'``, ``'full'``, ``'semi'`` or ``'anti'``. Missing keys
    never match. ``relationship`` is checked (default: each row matches at
    most one row of ``y``). Key types must agree (e.g. not strings against
    integers). Shared non-key columns raise unless ``suffix=('_x', '_y')``.
    Left/inner/semi/anti keep the row index of ``data``; full gives a new
    RangeIndex. Objects take ``how='left'`` only and gain columns, never cells.
    """
    if _frame_input(data, 'join', inplace):
        return _join_frames(data, y, by, how, relationship, suffix)
    obj = _object(data, 'join', inplace)
    if how != 'left':
        raise ValueError(f"join() on an object supports how='left' only (got {how!r}); "
                         'filter cells with semi/anti results via obj.meta if needed')
    return _join_object(obj, y, by, relationship, suffix, inplace)


def separate(data, /, column, into, *, sep='_', too_few='error', too_many='error', remove=True,
             inplace=False):
    """Split text ``column`` at the literal ``sep`` into the columns ``into``.

    tidyr ``separate_wider_delim``. ``into`` lists the new names; ``None``
    skips a piece. A value with fewer pieces raises unless
    ``too_few='align_start'`` (missing pieces are NA); more pieces raise unless
    ``too_many='drop'`` (extra pieces dropped) or ``'merge'`` (kept in the last
    column). Missing values give NA in every new column. A categorical column
    gives categorical columns (levels in the order of the original levels);
    other columns give strings. The new columns take the place of ``column``
    (after it with ``remove=False``).
    """
    if _frame_input(data, 'separate', inplace):
        return _separate(data, column, into, sep, too_few, too_many, remove)
    return _separate_object(_object(data, 'separate', inplace), column, into, sep, too_few,
                            too_many, remove, inplace)


def unite(data, /, column, *columns, sep='_', remove=True, skip_na=False, inplace=False):
    """Join ``columns`` (names or selectors) into the text column ``column``.

    tidyr ``unite``. Values are converted to text and joined with ``sep``. A
    missing value gives NA (tidyr writes ``"NA"``); ``skip_na=True`` joins the
    remaining values and gives NA only when all are missing. The new column
    takes the place of the leftmost joined column; ``remove=False`` keeps the
    joined columns.
    """
    if _frame_input(data, 'unite', inplace):
        return _unite(data, column, columns, sep, remove, skip_na)
    return _unite_object(_object(data, 'unite', inplace), column, columns, sep, remove, skip_na,
                         inplace)


# --------------------------------------------------------------------------- #
# Reshaping (DataFrames only)
# --------------------------------------------------------------------------- #
def _table_only(data, verb):
    if isinstance(data, pd.DataFrame):
        return data
    hint = 'use obj.meta or fetch(...)' if hasattr(data, '_adata') or hasattr(data, 'obs') else \
        'pass a pandas DataFrame'
    raise TypeError(f'{verb}() works on pandas DataFrames, not {type(data).__name__}; {hint}')


def bind_rows(*tables, id_column=None, ignore_index=False):
    """Stack tables by column name (dplyr ``bind_rows``).

    ``tables``: DataFrames, or one list or dict of them. Columns are united in
    order of appearance; a column missing from a table is NA there (integer and
    boolean columns become nullable). Value types must agree per column;
    categorical levels are united. ``id_column`` adds a categorical column
    holding the dict key (or ``'1'``, ``'2'``, ...) of each row's table. Row
    labels are kept and must not repeat; ``ignore_index=True`` gives a new
    RangeIndex.
    """
    return _bind_rows(tables, id_column, ignore_index)


def pivot_longer(data, /, *columns, names_to='name', values_to='value', index_to=None, drop_na=False):
    """Turn ``columns`` into rows (tidyr ``pivot_longer``).

    Each input row gives one row per pivoted column, in input order: the other
    columns repeated, ``names_to`` (categorical, levels in column order) and
    ``values_to``. Pivoted columns must share a value type. The result has a new
    RangeIndex; ``index_to='cell'`` keeps the input row labels in that column.
    ``drop_na=True`` drops rows whose value is missing.
    """
    return _pivot_longer(_table_only(data, 'pivot_longer'), columns, names_to, values_to,
                         index_to, drop_na)


def pivot_wider(data, /, names_from, values_from, *, id_columns=None, values_fill=None, names_sep='_'):
    """Turn the values of ``names_from`` into columns (tidyr ``pivot_wider``).

    One row per combination of ``id_columns`` (default: all other columns), in
    order of first appearance. New columns follow the level order of a
    categorical ``names_from``, else first appearance; several ``values_from``
    columns give ``<value><names_sep><name>``. Missing combinations are NA, or
    ``values_fill`` (a scalar or ``{values_column: scalar}``). Repeated id/name
    combinations and missing names raise; summarise first.
    """
    return _pivot_wider(_table_only(data, 'pivot_wider'), names_from, values_from, id_columns,
                        values_fill, names_sep)
