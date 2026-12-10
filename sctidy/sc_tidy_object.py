"""Thin preference facade over native AnnData."""
from copy import deepcopy
import anndata as ad
import pandas as pd
from sctidy.single_cell import _copy_metadata, _validate, get_embedding, get_expression
from sctidy._species import DEFAULT_SPECIES
from sctidy._threads import single_threaded
from sctidy._pandas_methods import register as _register_pandas_methods


def _record(a):
    value = a.uns.get('sctidy', {})
    if not value and 'sctidy' not in a.uns: return {}
    if not isinstance(value, dict):
        raise ValueError('uns[sctidy] must be a mapping')
    return value


def _mapping(record, key):
    value = record.get(key, {})
    if not isinstance(value, dict):
        raise ValueError(f'uns[sctidy][{key!r}] must be a mapping')
    return value


_REPR_ITEMS = 8


def _names(values):
    values = [str(v) for v in values]
    shown = ', '.join(values[:_REPR_ITEMS])
    if len(values) > _REPR_ITEMS:
        shown += f', ... (+{len(values) - _REPR_ITEMS})'
    return shown or '-'


def _summary_rows(adata):
    """Compact (label, text) rows for repr; never raises on malformed metadata."""
    rows = []
    try:
        record = adata.uns.get('sctidy', {})
        record = record if isinstance(record, dict) else {}
        rows.append(('metadata', _names(adata.obs.columns)))
        rows.append(('layers', _names(adata.layers.keys())))
        rows.append(('reductions', _names(
            f'{k} ({v.shape[1]})' if getattr(v, 'ndim', 0) == 2 else k for k, v in adata.obsm.items())))
        clusters = record.get('cluster_columns', {})
        if isinstance(clusters, dict) and clusters:
            rows.append(('clusters', _names(clusters)))
        sources = record.get('sources', {})
        if isinstance(sources, dict) and sources:
            rows.append(('sources', _names(sources)))
        defaults = record.get('defaults', {})
        if isinstance(defaults, dict) and defaults:
            rows.append(('defaults', _names(f'{k}={v!r}' for k, v in defaults.items())))
        history = record.get('history', {})
        if isinstance(history, dict) and history:
            steps = sorted((k for k in history if isinstance(k, str) and k.isdigit()), key=int)
            last = [f"{k} {history[k].get('function', '?') if isinstance(history[k], dict) else '?'}"
                    for k in steps[-3:]]
            rows.append((f'history ({len(steps)} steps)', '; '.join(last) or '-'))
    except Exception as exc:  # repr must not fail on unexpected metadata
        rows.append(('summary', f'unavailable ({type(exc).__name__})'))
    return [(label, text if len(text) <= 400 else text[:397] + '...') for label, text in rows]


_register_pandas_methods()   # df.peek() once sctidy_object is in use
from sctidy._h5ad_io import register as _register_h5ad_io
_register_h5ad_io()          # sctidy_dict in uns writable by anndata's h5ad/zarr writers


class sctidy_object:
    """Wraps an in-memory ``AnnData`` (backed AnnData is rejected; call ``.to_memory()`` first). By
    default the wrapper shares the AnnData object; analysis methods follow the module contracts
    (most return a new object unless ``inplace=True``). ``obj['col']`` returns a detached obs
    column ``Series``.

    Properties: ``adata`` (the wrapped AnnData), ``meta`` / ``metadata`` (obs), ``features`` (var),
    ``idents`` (categorical copy of the registered active identity column), ``type`` (the class
    name ``'sctidy_object'``).

    AnnData attributes are forwarded to the wrapped object, so AnnData-style code keeps working:
    ``X``, ``obs``, ``var``, ``layers``, ``obsm``, ``varm``, ``obsp``, ``varp``, ``uns``, ``raw``,
    ``obs_names`` and ``var_names`` (read and assign), and ``n_obs``, ``n_vars``, ``shape`` and
    ``is_view`` (read only). They read and write the shared AnnData directly (no copy, no
    re-validation). ``copy()`` and ``write_h5ad(filename, **kwargs)`` behave as on AnnData. ``obj[...]`` stays a metadata column lookup (use ``subset`` or
    ``obj.adata[...]`` to slice), and functions that check ``isinstance(x, AnnData)`` (e.g.
    Scanpy) still need ``obj.adata``.

    Core methods:

    - ``filter``, ``arrange``, ``select``, ``select_features``, ``mutate``, ``subset``, ``fetch``,
    ``count``, ``group_by``, ``summarise``, ``slice_head``, ``slice_sample``, ``distinct``,
    ``rename``, ``join``, ``separate``, ``unite``: tidy verbs on cell metadata (see
    ``sctidy.verbs``); ``bind_rows``, ``pivot_longer``, ``pivot_wider``: DataFrame reshaping.

    - ``validate(strict=False)``: checks the AnnData and the ``uns['sctidy']`` registry (strict
    mode checks registered sources, reductions and defaults); returns ``{'cells', 'features',
    'registered'}``.

    - ``expression(source=None, obs_ids=None, feature_ids=None, copy=True)``: matrix from a
    registered source (default source if ``None``).

    - ``embedding(name=None)``: a registered reduction or ``obsm`` key (default reduction if
    ``None``).

    - ``results(kind, name=None)``: deep copy of a recorded result in
    ``uns['sctidy']['analyses']``.

    - ``set_idents(column, *, levels=None, ordered=None, inplace=False)``: registers a categorical
    active identity column.

    - ``set_default_source(source, *, inplace=False)``: registers ``'X'``, ``'raw'`` or
    ``'layer:<name>'`` as the default expression source.

    - ``get_history()``, ``methods_text()``: recorded analysis history and Methods text (see
    ``sctidy.history``).

    Analysis methods: each has the name of the function it delegates to, with the object as
    ``data`` (``obj.filter_qc(...)`` is ``filter_qc(obj, ...)``). The Seurat name of the
    corresponding R function is given in parentheses where it differs:

    - Input and QC: ``check_sc_input``, ``annotate_sc_features``, ``calculate_qc``,
    ``calculate_gene_qc``, ``calculate_qc_metrics``, ``preview_qc``, ``filter_qc``,
    ``flag_sc_qc``, ``filter_flagged_cells``, ``summarize_cell_retention``,
    ``call_droplet_cells``, ``run_scrublet``, ``run_scdblfinder``, ``remove_doublets``.

    - Normalisation, features and reductions: ``normalize_log1p`` (NormalizeData),
    ``mark_low_expression``, ``select_highly_variable`` (FindVariableFeatures), ``scale_data``
    (ScaleData), ``run_sctransform`` (SCTransform), ``add_module_score`` (AddModuleScore),
    ``score_cell_cycle`` (CellCycleScoring), ``run_pca`` (RunPCA), ``run_scanpy_umap`` (RunUMAP),
    ``run_seurat_umap`` (RunUMAP), ``rerun_umap``.

    - Integration and clustering: ``run_harmony`` (RunHarmony), ``run_seurat_integration``
    (IntegrateLayers), ``run_samples_clustering``, ``build_neighbors`` (FindNeighbors; Scanpy or
    Seurat SNN), ``find_clusters`` (FindClusters; Scanpy or Seurat), ``find_subclusters``
    (FindSubCluster), ``rerun_subclustering``, ``summarize_cluster_transitions``,
    ``plot_clustree_overlay``.

    - Markers and annotation: ``find_all_markers`` (FindAllMarkers), ``annotate_cells_manual``,
    ``summarize_celltype_qc``, ``transfer_cell_labels``, ``predict_cell_labels``,
    ``find_transfer_anchors`` (FindTransferAnchors), ``apply_cell_label_prediction``,
    ``calculate_gene_score_correlation``, ``summarize_celltype_state_expression``,
    ``summarize_state_expression``.

    - Sample handling: ``split_by_sample``, ``split_by_ident``, ``rename_cells_to_barcode``,
    ``remove_cell_prefix``.

    - Trajectories: ``preprocess_monocle3_cds``, ``align_monocle3_cds``,
    ``reduce_monocle3_dimension``, ``cluster_monocle3_cells``, ``learn_monocle3_graph``,
    ``order_monocle3_cells`` (Monocle 3), ``downsample_cells``, ``build_trajectory_input``,
    ``prepare_trajectory_input``, ``run_paga``, ``run_dpt``,
    ``select_pseudotime_composition_bins``, ``compare_pseudotime_composition_bin_sensitivity``,
    ``apply_pseudotime_composition_bins``.

    - Velocity and fate: ``add_velocity_layers_from_loom``, ``prepare_velocity_input``,
    ``run_velocity``, ``plot_rna_velocity``, ``plot_velocity_result``,
    ``run_cellrank_transition``, ``run_cellrank_fate``, ``plot_cellrank_result``.

    - Cell-cell communication: ``run_nichenet``.

    Parameters
    ----------
    adata : required
        Native in-memory ``anndata.AnnData``.
    copy : default False
        Bool; ``True`` wraps a copy (including copied obs/var metadata) instead of the given
        object.
    validate : default 'basic'
        ``'basic'`` (structural validation plus ``validate(strict=False)``), ``'strict'``
        (``validate(strict=True)``) or ``False`` (structural validation only).

    Examples
    --------
    >>> from sctidy.sc_tidy_object import sctidy_object
    >>> obj = sctidy_object(adata, validate='strict')
    """
    def __init__(self, adata, *, copy=False, validate='basic'):
        if isinstance(adata, sctidy_object): adata = adata._adata   # re-wrapping shares the same AnnData
        if not isinstance(adata, ad.AnnData): raise TypeError('expected native AnnData or sctidy_object')
        if adata.isbacked: raise ValueError('backed AnnData is unsupported; call .to_memory() explicitly')
        if not isinstance(copy, bool): raise TypeError('copy must be bool')
        if validate not in ('basic', 'strict', False): raise ValueError("validate must be 'basic', 'strict', or False")
        _validate(adata)
        self._adata = adata.copy() if copy else adata
        if copy:
            self._adata.obs = _copy_metadata(self._adata.obs); self._adata.var = _copy_metadata(self._adata.var)
        if validate is not False: self.validate(strict=validate == 'strict')

    @property
    def adata(self): return self._adata
    @property
    def type(self):
        """Class name, ``'sctidy_object'`` (read only); see also ``shape``."""
        return type(self).__name__
    @property
    def meta(self): return self._adata.obs
    @property
    def features(self): return self._adata.var
    @property
    def metadata(self):
        """Alias of ``meta`` (cell metadata, like Seurat ``obj@meta.data``)."""
        return self._adata.obs

    def __getitem__(self, column):
        """``obj['col']``: detached metadata column Series (like Seurat ``obj$col``)."""
        from sctidy.verbs import _column
        return _column(self._adata.obs, column)

    # __getitem__ must not make the wrapper iterable through the legacy protocol.
    __iter__ = None

    # Tidy verbs on cell metadata; implementations live in sctidy.verbs
    # (see docs/TIDY_VERBS.md). ``@name`` in expressions resolves in the caller.
    def filter(self, *conditions, drop_levels=False, inplace=False):
        """Keep cells satisfying all query strings/callables; NA drops the cell.

        Parameters
        ----------
        *conditions
            Query strings, boolean Series/arrays or callables taking the metadata frame and
            returning one boolean per row.
        drop_levels : default False
            Bool; ``True`` removes categorical levels no kept row uses and trims
            ``uns['<column>_colors']`` to the kept levels.
        inplace : default False
            Bool; ``True`` (sctidy_object only) modifies and returns the same wrapper.

        Returns
        -------
        filtered ``sctidy_object`` (expression and metadata subset), or a detached ``DataFrame``
        for DataFrame input. Raises if no cell is kept (object input only; DataFrame input may
        return an empty table).

        Examples
        --------
        >>> obj = obj.filter("pct_mt < 5", "nCount_RNA > 500")
        """
        from sctidy.verbs import _caller_env, _filter_object
        return _filter_object(self, conditions, _caller_env(1), inplace, drop_levels)

    def arrange(self, *keys, na_position='last', inplace=False):
        """Reorder cells by metadata keys (names, col expressions, desc); NA last or first.

        Parameters
        ----------
        *keys
            Column names, ``col`` expressions or ``desc(key)``; earlier keys take precedence. No
            keys keeps the order.
        na_position : default 'last'
            ``'last'`` or ``'first'``: where missing values go.
        inplace : default False
            Bool; ``True`` (sctidy_object only) rebinds the wrapper to the reordered AnnData and
            returns it.

        Returns
        -------
        reordered ``sctidy_object``, or a detached ``DataFrame`` for DataFrame input.

        Examples
        --------
        >>> obj = obj.arrange('sample', 'nCount_RNA')
        """
        from sctidy.verbs import _arrange_object
        return _arrange_object(self, keys, inplace, na_position)

    def select(self, *columns, drop=None, inplace=False):
        """Keep chosen obs metadata columns (names/selectors); ``drop=`` excludes.

        Parameters
        ----------
        *columns
            Column names, lists of names or selectors to keep; if empty, all columns are kept
            before ``drop``.
        drop : default None
            Name, selector or list of them to exclude.
        inplace : default False
            Bool; ``True`` (sctidy_object only) modifies and returns the same wrapper.

        Returns
        -------
        ``sctidy_object`` with the selected obs columns (expression matrices are shared, metadata
        copied), or a ``DataFrame`` for DataFrame input.

        Examples
        --------
        >>> obj = obj.select('sample', 'celltype', 'pct_mt')
        """
        from sctidy.verbs import _select_object
        return _select_object(self, columns, drop, inplace, 'obs')

    def select_features(self, *columns, drop=None, inplace=False):
        """Keep chosen var (feature metadata) columns; ``drop=`` excludes.

        Parameters
        ----------
        *columns
            var column names or selectors to keep.
        drop : default None
            Name, selector or list of them to exclude.
        inplace : default False
            Bool; ``True`` (sctidy_object only) modifies and returns the same wrapper.

        Returns
        -------
        ``sctidy_object`` with the selected var columns.

        Examples
        --------
        >>> obj = obj.select_features('highly_variable')
        """
        from sctidy.verbs import _select_object
        return _select_object(self, columns, drop, inplace, 'var')

    def mutate(self, /, *, by=None, inplace=False, **columns):
        """Add/replace obs columns from expressions, callables, scalars or arrays.

        Parameters
        ----------
        by : default None
            Column name or list (dplyr ``.by``): each value is evaluated within each group; row
            order is kept; grouping columns cannot be overwritten.
        inplace : default False
            Bool; ``True`` (sctidy_object only) modifies and returns the same wrapper.
        **columns
            ``name=value``, where value is an expression string, a ``col`` expression or value
            function (``case_when``, ``recode``, ``coalesce``, ``str_c``, ``n``), a callable taking
            the frame, a scalar, an aligned Series or an array of length n_cells.

        Returns
        -------
        ``sctidy_object`` with updated obs, or a new ``DataFrame`` for DataFrame input.

        Examples
        --------
        >>> obj = obj.mutate(high_mt='pct_mt > 10')
        """
        from sctidy.verbs import _bool, _caller_env, _commit_obs, _mutated
        env = _caller_env(1); inplace = _bool(inplace)
        return _commit_obs(self, _mutated(self._adata.obs, columns, env, by), inplace)

    def subset(self, cells=None, features=None, *, drop_levels=False, inplace=False):
        """Seurat-style subset: cells/features as condition, IDs, selector or mask.

        Parameters
        ----------
        cells : default None
            Condition string or callable on obs, list of cell IDs, ``Selector`` on cell names, or
            boolean mask; ``None`` keeps all cells.
        features : default None
            Same forms evaluated against var / feature IDs; ``None`` keeps all features.
        drop_levels : default False
            Bool; as in ``filter``.
        inplace : default False
            Bool; ``True`` (sctidy_object only) modifies and returns the same wrapper.

        Returns
        -------
        subset ``sctidy_object``. Raises if nothing is selected.

        Examples
        --------
        >>> obj = obj.subset(cells="celltype == 'T cell'", features=['CD3E', 'CD3D', 'CD8A'])
        """
        from sctidy.verbs import _bool, _caller_env, _ids_from, _subset_object
        env = _caller_env(1); inplace = _bool(inplace)
        drop_levels = _bool(drop_levels, 'drop_levels')
        obs_ids = _ids_from(cells, self._adata.obs_names, self._adata.obs, env, 'cell')
        feature_ids = _ids_from(features, self._adata.var_names, self._adata.var, env, 'feature')
        return _subset_object(self, obs_ids, feature_ids, inplace, drop_levels)

    def fetch(self, variables, *, source=None, layer=None, max_values=1000000):
        """Seurat ``FetchData``: metadata, features and embedding columns by cell.

        Parameters
        ----------
        variables : required
            One name (optionally prefixed) or selector, or a list of them (R ``c(...)``); selectors
            match obs columns and feature names.
        source : default None
            Expression source for features (``'X'``, ``'raw'``, ``'layer:<name>'``); ``None`` uses
            the registered default source.
        layer : default None
            Shortcut for ``source='layer:<layer>'``; cannot be combined with ``source``.
        max_values : default 1000000
            Maximum n_cells x n_features values densified for feature columns; larger requests
            raise.

        Returns
        -------
        ``pandas.DataFrame`` indexed by cell, one column per requested variable in request order.

        Examples
        --------
        >>> df = obj.fetch(['celltype', 'CD3E', 'MS4A1'], layer='lognorm')
        """
        from sctidy.verbs import _fetch_object, _spec_list
        return _fetch_object(self, _spec_list(variables, 'fetch() variables'), source, layer,
                             max_values)

    def count(self, *columns, prop=False, sort=False, name='n', drop_unused=True):
        """Cells per metadata combination; ``prop`` is within all-but-last groups.

        Parameters
        ----------
        *columns
            Grouping column names or selectors; none gives the total count.
        prop : default False
            Bool; add a ``prop`` column, the proportion within all-but-the-last grouping column
            (within the total for one column).
        sort : default False
            Bool; sort by count, descending.
        name : default 'n'
            Name of the count column.
        drop_unused : default True
            Bool; ``False`` includes empty combinations like dplyr ``.drop = FALSE``.

        Returns
        -------
        ``pandas.DataFrame`` with the grouping columns, the count column and optionally ``prop``.

        Examples
        --------
        >>> counts = obj.count('sample', 'celltype', prop=True)
        """
        from sctidy.verbs import _count
        return _count(self._adata.obs, columns, prop, sort, name, drop_unused)

    def group_by(self, *columns, drop_unused=True):
        """Grouped metadata view with ``summarise``/``count``.

        Parameters
        ----------
        *columns
            Grouping column names or selectors (at least one).
        drop_unused : default True
            Bool; as in ``count``.

        Returns
        -------
        ``GroupedFrame``.

        Examples
        --------
        >>> grouped = obj.group_by('sample')
        """
        from sctidy.verbs import GroupedFrame
        return GroupedFrame(self._adata.obs, columns, drop_unused)

    def summarise(self, /, *, by=None, **aggregations):
        """Metadata summary: one row, or one per group of the ``by`` columns.

        Parameters
        ----------
        by : default None
            Column name or list; same as ``group_by(...).summarise(...)`` with observed groups. Not
            allowed with a ``GroupedFrame``.
        **aggregations
            ``name=spec``, where spec is a ``(column, function name or callable)`` tuple, a
            callable taking the (group) frame, an expression string, or a ``col`` expression /
            value function such as ``n()``; each must reduce to one value. At least one is
            required.

        Returns
        -------
        ``pandas.DataFrame`` with the grouping columns (if any) and one column per aggregation.

        Examples
        --------
        >>> summary = obj.summarise(by='celltype', mean_pct_mt=('pct_mt', 'mean'))
        """
        from sctidy.verbs import _caller_env, _group_columns, _summarise
        frame = self._adata.obs
        columns = [] if by is None else _group_columns(frame, [by])
        return _summarise(frame, columns, True, aggregations, _caller_env(1))

    def slice_head(self, n=None, *, prop=None, by=None, order_by=None, inplace=False):
        """First ``n``/``prop`` cells per group after ``order_by``; cell order is kept.

        Parameters
        ----------
        n : default None
            Nonnegative int rows per group; ``None`` gives 1 when ``prop`` is also ``None``.
        prop : default None
            Fraction in [0, 1] per group, rounded down; not with ``n``.
        by : default None
            Grouping column name or list; not with a ``GroupedFrame``.
        order_by : default None
            ``arrange`` key or list of keys (e.g. ``desc('score')``); missing values last.
        inplace : default False
            Bool; ``True`` (sctidy_object only) rebinds the wrapper and returns it.

        Returns
        -------
        ``sctidy_object`` (raises if no cell is kept) or ``DataFrame``.

        Examples
        --------
        >>> obj = obj.slice_head(n=100, by='celltype', order_by='nCount_RNA')
        """
        from sctidy.verbs import _slice_head_object
        return _slice_head_object(self, n, prop, by, order_by, inplace)

    def slice_sample(self, n=None, *, prop=None, by=None, replace=False, random_seed=0,
                     inplace=False):
        """Random ``n``/``prop`` cells per group; cell order is kept.

        Parameters
        ----------
        n : default None
            Nonnegative int per group (1 when ``n`` and ``prop`` are ``None``); without ``replace``
            at most the group size.
        prop : default None
            Fraction per group, rounded down; above 1 only with ``replace``.
        by : default None
            Grouping column name or list.
        replace : default False
            Bool; sample with replacement (DataFrames only; objects raise).
        random_seed : default 0
            Nonnegative int seed.
        inplace : default False
            Bool; ``True`` (sctidy_object only) rebinds the wrapper and returns it.

        Returns
        -------
        ``sctidy_object`` (cell order kept) or ``DataFrame``.

        Examples
        --------
        >>> obj = obj.slice_sample(n=500, by='sample', random_seed=1)
        """
        from sctidy.verbs import _slice_sample_object
        return _slice_sample_object(self, n, prop, by, replace, random_seed, inplace)

    def distinct(self, *columns, keep='first', inplace=False):
        """Cells whose metadata ``columns`` values are not repeated.

        Parameters
        ----------
        *columns
            Column names or selectors; none uses all columns.
        keep : default 'first'
            ``'first'``, ``'last'`` or ``False`` (drop every repeated row).
        inplace : default False
            Bool; ``True`` (sctidy_object only) rebinds the wrapper and returns it.

        Returns
        -------
        ``sctidy_object`` or ``DataFrame``.

        Examples
        --------
        >>> obj = obj.distinct('sample', 'celltype')
        """
        from sctidy.verbs import _distinct_object
        return _distinct_object(self, columns, keep, inplace)

    def rename(self, mapping, *, inplace=False):
        """Rename obs columns ({'old': 'new'}); idents record and palettes follow.

        Parameters
        ----------
        mapping : required
            ``dict`` ``{'old': 'new'}`` of non-empty names.
        inplace : default False
            Bool; ``True`` (sctidy_object only) modifies and returns the same wrapper.

        Returns
        -------
        ``sctidy_object`` or ``DataFrame``.

        Examples
        --------
        >>> obj = obj.rename({'celltype': 'cell_type'})
        """
        from sctidy.verbs import _rename_object
        return _rename_object(self, mapping, inplace)

    def separate(self, column, into, *, sep='_', too_few='error', too_many='error', remove=True,
                 inplace=False):
        """Split the text obs ``column`` at ``sep`` into the obs columns ``into``.

        Parameters
        ----------
        column : required
            Text (string or categorical) column to split.
        into : required
            List of new column names; ``None`` skips a piece.
        sep : default '_'
            Nonempty separator, matched literally.
        too_few : default 'error'
            ``'error'`` or ``'align_start'`` (missing pieces are NA).
        too_many : default 'error'
            ``'error'``, ``'drop'`` (extra pieces dropped) or ``'merge'`` (rest kept in the last
            column).
        remove : default True
            Bool; drop ``column``.
        inplace : default False
            Bool; ``True`` (sctidy_object only) modifies and returns the same wrapper.

        Returns
        -------
        ``sctidy_object`` or ``DataFrame``.

        Examples
        --------
        >>> obj = obj.separate('sample', ['donor', 'timepoint'], sep='_')
        """
        from sctidy.verbs import _separate_object
        return _separate_object(self, column, into, sep, too_few, too_many, remove, inplace)

    def unite(self, column, *columns, sep='_', remove=True, skip_na=False, inplace=False):
        """Join obs ``columns`` into the text obs column ``column`` with ``sep``.

        Parameters
        ----------
        column : required
            Name of the new column; may reuse a joined column's name when ``remove=True``.
        *columns
            Column names or selectors to join (at least one).
        sep : default '_'
            Separator string.
        remove : default True
            Bool; drop the joined columns.
        skip_na : default False
            Bool; join the values present instead of giving NA (NA when all are missing).
        inplace : default False
            Bool; ``True`` (sctidy_object only) modifies and returns the same wrapper.

        Returns
        -------
        ``sctidy_object`` or ``DataFrame``.

        Examples
        --------
        >>> obj = obj.unite('sample_celltype', 'sample', 'celltype', remove=False)
        """
        from sctidy.verbs import _unite_object
        return _unite_object(self, column, columns, sep, remove, skip_na, inplace)

    def join(self, y, /, by, *, how='left', relationship='many-to-one', suffix=None,
             inplace=False):
        """Left join table ``y`` onto the cell metadata by key columns.

        Parameters
        ----------
        y : required
            ``pandas.DataFrame``.
        by : required
            Key name, list of names or ``dict`` ``{x_column: y_column}``.
        how : default 'left'
            ``'left'``, ``'inner'``, ``'full'``, ``'semi'`` or ``'anti'``; objects: ``'left'``
            only.
        relationship : default 'many-to-one'
            Checked key multiplicity: ``'many-to-one'``, ``'one-to-one'``, ``'one-to-many'`` or
            ``'many-to-many'``; objects: the first two only.
        suffix : default None
            ``(x_suffix, y_suffix)`` for shared non-key columns.
        inplace : default False
            Bool; ``True`` (sctidy_object only) modifies and returns the same wrapper.

        Returns
        -------
        ``sctidy_object`` with added obs columns (cells unchanged) or ``DataFrame``.

        Examples
        --------
        >>> obj = obj.join(sample_info, by='sample')
        """
        from sctidy.verbs import join
        return join(self, y, by, how=how, relationship=relationship, suffix=suffix,
                    inplace=inplace)


    @property
    def idents(self):
        record = _record(self._adata); defaults = _mapping(record, 'defaults')
        col = defaults.get('idents')
        if not isinstance(col, str) or col not in self.meta: raise ValueError(f'active identities column {col!r} is absent')
        s = self.meta[col]
        return s.copy(deep=True) if isinstance(s.dtype, pd.CategoricalDtype) else pd.Series(pd.Categorical(s), index=s.index, name=s.name)

    def copy(self):
        """Independent deep copy (AnnData and metadata copied), as ``sctidy_object(obj, copy=True)``.

        Returns
        -------
        ``sctidy_object`` wrapping a copy of the AnnData.

        Examples
        --------
        >>> backup = obj.copy()
        """
        return sctidy_object(self._adata, copy=True, validate=False)

    def write_h5ad(self, filename, **kwargs):
        """Writes the wrapped AnnData to an ``.h5ad`` file (``AnnData.write_h5ad``); explicit save only.

        Parameters
        ----------
        filename : required
            Output path.
        **kwargs
            Passed to ``AnnData.write_h5ad`` (e.g. ``compression='gzip'``).

        Returns
        -------
        ``None``.

        Examples
        --------
        >>> obj.write_h5ad('cleaned.h5ad')
        """
        from sctidy._h5ad_io import plan_h5ad, warn_conversions, write_atomic
        adata = self._adata
        plan = plan_h5ad(adata)              # TypeError before anything is written
        if adata.is_view and plan.swaps:     # never turn the wrapped view into a copy
            adata = adata.copy()
            plan = plan_h5ad(adata)
        warn_conversions(plan)
        write_atomic(adata, filename, plan, **kwargs)

    def validate(self, strict=False):
        """Checks the AnnData and the ``uns['sctidy']`` registry.

        Parameters
        ----------
        strict : default False
            Bool; ``True`` also checks that the schema version is ``'1.0'`` and that every
            registered source, reduction and default exists with valid dimensions.

        Returns
        -------
        dict ``{'cells', 'features', 'registered'}``.

        Examples
        --------
        >>> report = obj.validate(strict=True)
        """
        if not isinstance(strict, bool): raise TypeError('strict must be bool')
        _validate(self._adata); r = _record(self._adata)
        sources, reds, defaults = (_mapping(r, k) for k in ('sources','reductions','defaults'))
        if 'schema_version' in r and r['schema_version'] != '1.0': raise ValueError("schema_version must be '1.0'")
        if strict:
            if r.get('schema_version') != '1.0': raise ValueError("strict validation requires schema_version '1.0'")
            for name, entry in sources.items():
                if name == 'X': matrix = self._adata.X
                elif name == 'raw' and self._adata.raw is not None: matrix = self._adata.raw.X
                elif isinstance(name,str) and name.startswith('layer:') and name[6:] in self._adata.layers: matrix=self._adata.layers[name[6:]]
                else: raise ValueError(f'registered source {name!r} has no physical matrix')
                if matrix is None or matrix.shape[0] != self._adata.n_obs: raise ValueError(f'registered source {name!r} has invalid dimensions')
                if not isinstance(entry,dict): raise ValueError(f'source {name!r} registration must be a mapping')
            for name,entry in reds.items():
                if isinstance(entry, str): key=entry; dims=None; source=None
                elif isinstance(entry, dict): key=entry.get('key'); dims=entry.get('n_dims'); source=entry.get('source')
                else: raise ValueError(f'registered reduction {name!r} must be a string or mapping')
                if not isinstance(key,str) or key not in self._adata.obsm: raise ValueError(f'registered reduction {name!r} key {key!r} is absent')
                x=self._adata.obsm[key]
                if getattr(x,'ndim',0)!=2 or x.shape[0]!=self._adata.n_obs or (dims is not None and x.shape[1]!=dims): raise ValueError(f'reduction {name!r} has invalid dimensions')
                if source not in (None, 'unknown') and source not in sources: raise ValueError(f'reduction {name!r} source is not registered')
            src=defaults.get('source'); red=defaults.get('reduction')
            if src is not None and src not in sources: raise ValueError('default source is not registered')
            if red is not None and red not in reds: raise ValueError('default reduction is not registered')
            ident=defaults.get('idents')
            if ident is not None:
                if not isinstance(ident,str) or ident not in self.meta: raise ValueError(f'active identities column {ident!r} is absent')
                if not isinstance(self.meta[ident].dtype,pd.CategoricalDtype): raise ValueError('active identities must be categorical')
        # Analysis history alone is not a registration.
        return {'cells':self._adata.n_obs,'features':self._adata.n_vars,'registered':any(k != 'history' for k in r)}

    def expression(self, source=None, obs_ids=None, feature_ids=None, copy=True):
        """Expression matrix from a registered source (see ``get_expression``); sparse storage is
        kept.

        Parameters
        ----------
        source : default None
            ``'X'``, ``'raw'`` or ``'layer:<name>'``; ``None`` uses the registered default source
            (an error if none is registered).
        obs_ids : default None
            Cell IDs to select, in the requested order; ``None`` keeps all cells.
        feature_ids : default None
            Feature IDs to select, in the requested order; ``None`` keeps all features.
        copy : default True
            Bool; return a copy instead of a view of the stored matrix.

        Returns
        -------
        the selected expression matrix with its axes (as ``get_expression``).

        Examples
        --------
        >>> mat = obj.expression(source='layer:counts', feature_ids=['CD3E', 'MS4A1'])
        """
        if source is None: source=_mapping(_record(self._adata),'defaults').get('source')
        if source is None: raise ValueError('no default source registered; provide source explicitly')
        return get_expression(self._adata,source=source,obs_ids=obs_ids,feature_ids=feature_ids,copy=copy)

    def embedding(self,name=None):
        """A registered reduction or ``obsm`` key as a table aligned to cell IDs (see
        ``get_embedding``).

        Parameters
        ----------
        name : default None
            Registered reduction name (e.g. ``'umap'``) or an ``obsm`` key starting with ``X_``;
            ``None`` uses the registered default reduction.

        Returns
        -------
        DataFrame of embedding coordinates indexed by cell.

        Examples
        --------
        >>> umap = obj.embedding('umap')
        """
        r=_record(self._adata); reds=_mapping(r,'reductions')
        if name is None: name=_mapping(r,'defaults').get('reduction')
        if name is None: raise ValueError('no default reduction registered; provide name')
        if not isinstance(name,str): raise TypeError('embedding name must be a string')
        entry=name if name.startswith('X_') and name in self._adata.obsm else reds.get(name,name)
        key=entry.get('key') if isinstance(entry,dict) else entry
        if not isinstance(key,str): raise ValueError(f'invalid embedding key for {name!r}')
        physical=key if key in self._adata.obsm else (f'X_{key}' if not key.startswith('X_') and f'X_{key}' in self._adata.obsm else None)
        if physical is None: raise ValueError(f'embedding {name!r} (key {key!r}) is absent')
        return get_embedding(self._adata,physical)

    @single_threaded
    def preprocess_monocle3_cds(self, *, source, method='PCA', n_dims=50, normalization_method='log',
                      use_genes=None, scaling=True, random_seed=2016, output_key=None,
                      size_factor_column='monocle3_size_factor',
                      result_key='monocle3_preprocessing', inplace=False):
        """Monocle3 preprocess_cds; see preprocess_monocle3_cds.

        Parameters
        ----------
        source : required
            Raw integer counts: ``'X'`` or ``'layer:<key>'`` naming an existing layer (``raw``
            unsupported: its own feature axis); required.
        method : default 'PCA'
            Reduction method: ``'PCA'`` or ``'LSI'``.
        n_dims : default 50
            Number of components; must be smaller than both the number of cells and the number of
            retained genes (no silent truncation).
        normalization_method : default 'log'
            ``'log'`` (log2(count/SF+1)), ``'size_only'`` (count/SF) or ``'none'``.
        use_genes : default None
            Optional feature IDs to restrict the reduction to; all must exist in ``var_names``.
            Genes with zero total after normalization are always dropped.
        scaling : default True
            PCA only: scale genes to unit sample SD before the SVD (PCA always centers). Ignored
            for LSI.
        random_seed : default 2016
            Seed passed to the sparse SVD solver.
        output_key : default None
            ``obsm`` key for the coordinates; ``None`` uses ``'X_monocle3_pca'`` or
            ``'X_monocle3_lsi'``.
        size_factor_column : default 'monocle3_size_factor'
            ``obs`` column that receives the size factors.
        result_key : default 'monocle3_preprocessing'
            ``uns`` key for the fitted model (loadings, singular values, center/scale, explained
            variance, retained feature IDs, parameters).
        inplace : default False
            If ``True``, write into ``data`` and return it; otherwise write into a copy. Views
            cannot be modified in place.

        Returns
        -------
        AnnData (or ``sctidy_object`` when given one) with ``obs[size_factor_column]``,
        ``obsm[output_key]`` and ``uns[result_key]`` added.

        Examples
        --------
        >>> obj = obj.preprocess_monocle3_cds(source='layer:counts', method='PCA', n_dims=50)
        """
        from sctidy.monocle3_preprocessing import preprocess_monocle3_cds
        return preprocess_monocle3_cds(self, source=source, method=method,
            n_dims=n_dims, normalization_method=normalization_method, use_genes=use_genes, scaling=scaling,
            random_seed=random_seed, output_key=output_key,
            size_factor_column=size_factor_column, result_key=result_key, inplace=inplace)

    @single_threaded
    def align_monocle3_cds(self, *, reduction, alignment_group=None, alignment_k=20,
                 residual_model_formula_str=None, batch_order=None,
                 output_key='X_monocle3_aligned', result_key='monocle3_alignment', inplace=False):
        """Monocle3 align_cds; see align_monocle3_cds.

        Parameters
        ----------
        reduction : required
            Lowercase reduction name of the embedding to align (e.g. ``'monocle3_pca'``).
        alignment_group : default None
            ``obs`` column with batch labels for MNN; missing labels are rejected. ``None`` skips
            MNN.
        alignment_k : default 20
            Number of nearest neighbors used to find mutual pairs.
        residual_model_formula_str : default None
            One-sided Patsy formula (e.g. ``'~ Q("bg.300.loading") + qc'``) of ``obs`` covariates
            to regress out; must include an intercept and have full column rank. ``None`` skips
            regression.
        batch_order : default None
            Explicit batch merge order; requires ``alignment_group``. ``None`` uses categorical
            level order, otherwise sorted labels.
        output_key : default 'X_monocle3_aligned'
            ``obsm`` key for the aligned coordinates.
        result_key : default 'monocle3_alignment'
            ``uns`` key for residual-fit and MNN merge diagnostics.
        inplace : default False
            If ``True``, write into ``data`` and return it; otherwise write into a copy.

        Returns
        -------
        AnnData (or ``sctidy_object``) with ``obsm[output_key]`` and ``uns[result_key]`` (keys
        ``embedding_key``, ``output_key``, ``alignment_group``, ``residual``, ``mnn``, ``backend``,
        ``schema_version``).

        Examples
        --------
        >>> obj = obj.align_monocle3_cds(reduction='monocle3_pca', alignment_group='sample')
        """
        from sctidy.monocle3_alignment import align_monocle3_cds
        return align_monocle3_cds(self, reduction=reduction,
            alignment_group=alignment_group, alignment_k=alignment_k,
            residual_model_formula_str=residual_model_formula_str, batch_order=batch_order,
            output_key=output_key, result_key=result_key, inplace=inplace)

    @single_threaded
    def reduce_monocle3_dimension(self, *, reduction, output_key='X_monocle3_umap',
                        result_key='monocle3_umap', n_neighbors=15, min_dist=0.1,
                        metric='cosine', n_dims=2, random_seed=2016, inplace=False):
        """Monocle3 reduce_dimension (UMAP); see reduce_monocle3_dimension.

        Parameters
        ----------
        reduction : required
            Lowercase reduction name of the input embedding (e.g. ``'monocle3_pca'`` for
            ``obsm['X_monocle3_pca']``); storage keys such as ``'X_pca'`` are rejected.
        output_key : default 'X_monocle3_umap'
            ``obsm`` key for the UMAP coordinates.
        result_key : default 'monocle3_umap'
            ``uns`` key recording the embedding key, seed and UMAP parameters.
        n_neighbors : default 15
            UMAP neighbor count; integer >= 2 and smaller than the number of cells.
        min_dist : default 0.1
            UMAP ``min_dist``, in [0, 1].
        metric : default 'cosine'
            Distance metric passed to umap-learn.
        n_dims : default 2
            Number of output dimensions.
        random_seed : default 2016
            UMAP ``random_state`` and ``transform_seed``.
        inplace : default False
            If ``True``, write into ``data`` and return it; otherwise write into a copy.

        Returns
        -------
        AnnData (or ``sctidy_object``) with ``obsm[output_key]`` and ``uns[result_key]`` added.

        Examples
        --------
        >>> obj = obj.reduce_monocle3_dimension(reduction='monocle3_aligned')
        """
        from sctidy.monocle3_preprocessing import reduce_monocle3_dimension
        return reduce_monocle3_dimension(self, reduction=reduction,
            output_key=output_key, result_key=result_key, n_neighbors=n_neighbors,
            min_dist=min_dist, metric=metric, n_dims=n_dims, random_seed=random_seed,
            inplace=inplace)

    @single_threaded
    def cluster_monocle3_cells(self, *, reduction, k=20, cluster_method='leiden', n_iter=2,
                     resolution=None, partition_adjusted_p_value_cutoff=0.05, weight=False, metric='euclidean',
                     random_seed=42, cluster_column='monocle3_clusters',
                     partition_column='monocle3_partitions', result_key='monocle3_clustering',
                     max_memory_bytes=1073741824, inplace=False):
        """Monocle3 cluster_cells; see cluster_monocle3_cells.

        Parameters
        ----------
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
            ``uns`` key for neighbors, edges, weights, membership, partition statistics,
            diagnostics and parameters.
        max_memory_bytes : default 1073741824
            Upper bound on estimated graph storage; exceeding it raises ``MemoryError``.
        inplace : default False
            If ``True``, write into ``data`` and return it; otherwise write into a copy.

        Returns
        -------
        AnnData (or ``sctidy_object``) with ``obs[cluster_column]``, ``obs[partition_column]`` and
        ``uns[result_key]`` added.

        Examples
        --------
        >>> obj = obj.cluster_monocle3_cells(reduction='monocle3_umap', k=20)
        """
        from sctidy.monocle3_clustering import cluster_monocle3_cells
        return cluster_monocle3_cells(self, reduction=reduction, k=k,
            cluster_method=cluster_method, n_iter=n_iter, resolution=resolution,
            partition_adjusted_p_value_cutoff=partition_adjusted_p_value_cutoff, weight=weight, metric=metric,
            random_seed=random_seed, cluster_column=cluster_column,
            partition_column=partition_column, result_key=result_key,
            max_memory_bytes=max_memory_bytes, inplace=inplace)

    @single_threaded
    def learn_monocle3_graph(self, *, reduction, partitions=None, clusters=None, n_centers=None,
                           random_seed=2016, max_iter=100, tolerance=1e-05, gamma=0.5,
                           sigma=0.01, close_loop=True, prune_graph=True, minimal_branch_len=10,
                           euclidean_distance_ratio=1.0, geodesic_distance_ratio=1 / 3,
                           adjusted_p_value_cutoff=0.05, nn_k=25, orthogonal_proj_tip=False,
                           inplace=False, overwrite=False):
        """Learn SimplePPT on an explicitly selected reduction; see learn_monocle3_graph.

        Parameters
        ----------
        reduction : required
            Required for object input: lowercase reduction name (e.g. ``'umap'``,
            ``'monocle3_umap'``; storage ``obsm['X_<reduction>']``). Must be ``None`` for DataFrame
            input.
        partitions : default None
            Partition label per cell (Series aligned to the cells or a sequence), or an ``obs``
            column name for object input; ``None`` means a single partition. Missing labels are
            rejected.
        clusters : default None
            Cluster label per cell, same forms as ``partitions``; used to set the default number of
            centers. ``None`` means one cluster.
        n_centers : default None
            Positive integer number of principal nodes per partition (capped at the partition
            size). ``None`` uses ``round(n_clusters_in_partition * 15 * log10(n))``, bounded to [1,
            n - 1].
        random_seed : default 2016
            Nonnegative integer seed for k-means initialization.
        max_iter : default 100
            Maximum SimplePPT iterations per partition.
        tolerance : default 1e-05
            SimplePPT convergence tolerance.
        gamma : default 0.5
            SimplePPT regularization weight.
        sigma : default 0.01
            SimplePPT bandwidth.
        close_loop : default True
            Bool; add loop edges between tips that pass both the Holm-adjusted link test and the
            geometric criteria. Only principal nodes with cells enter the link test; membership is
            the final principal node and neighbors are exact (documented deviations from R).
        prune_graph : default True
            Bool; prune short branches of the principal graph.
        minimal_branch_len : default 10
            Positive integer minimal branch length kept when pruning.
        euclidean_distance_ratio : default 1.0
            Positive geometric threshold (Euclidean) for loop closure.
        geodesic_distance_ratio : default 1 / 3
            Positive geometric threshold (geodesic) for loop closure.
        adjusted_p_value_cutoff : default 0.05
            Threshold on the Holm-adjusted cluster-link p-values used for loop closure (R
            ``connect_tips``/``compute_partitions``, where it is fixed at 0.05); in (0, 1].
        nn_k : default 25
            Positive integer neighbor count used for node density and loop closure.
        orthogonal_proj_tip : default False
            Bool; passed to the cell projection for cells at graph tips.
        inplace : default False
            Object input only: if ``True``, edit and return the input; otherwise work on a copy.
        overwrite : default False
            Object input only: if ``True``, replace an existing ``uns['monocle3_graph']``;
            otherwise an existing key raises an error.

        Returns
        -------
        for DataFrame input, a dict with ``embedding``, ``partitions``, ``clusters``,
        ``partition_codes``, ``node_partition_codes``, ``nodes``, ``edges``, ``projection``,
        ``closest_node``, ``augmented_edges``, ``diagnostics``, ``parameters``, ``schema_version``;
        for object input, AnnData/``sctidy_object`` with that dict in ``uns['monocle3_graph']``.

        Examples
        --------
        >>> obj = obj.learn_monocle3_graph(reduction='monocle3_umap', partitions='monocle3_partitions', clusters='monocle3_clusters')
        """
        from sctidy.monocle3_trajectory import learn_monocle3_graph
        return learn_monocle3_graph(self, reduction=reduction, partitions=partitions,
            clusters=clusters, n_centers=n_centers, random_seed=random_seed,
            max_iter=max_iter, tolerance=tolerance, gamma=gamma, sigma=sigma,
            close_loop=close_loop, prune_graph=prune_graph,
            minimal_branch_len=minimal_branch_len,
            euclidean_distance_ratio=euclidean_distance_ratio,
            geodesic_distance_ratio=geodesic_distance_ratio,
            adjusted_p_value_cutoff=adjusted_p_value_cutoff, nn_k=nn_k,
            orthogonal_proj_tip=orthogonal_proj_tip, inplace=inplace, overwrite=overwrite)

    @single_threaded
    def order_monocle3_cells(self, *, root_cells=None, root_pr_nodes=None, inplace=False, overwrite=False):
        """Order cells on uns['monocle3_graph']; see order_monocle3_cells.

        Parameters
        ----------
        root_cells : default None
            Nonempty unique sequence of cell IDs used as roots. Exactly one of ``root_cells`` and
            ``root_pr_nodes`` is required.
        root_pr_nodes : default None
            Nonempty unique sequence of principal-node names (e.g. ``'Y_1'``) used as roots.
        inplace : default False
            Object input only: if ``True``, edit and return the input; otherwise work on a copy.
        overwrite : default False
            Object input only: if ``True``, replace existing
            ``obs['monocle3_pseudotime']``/``uns['monocle3_ordering']``.

        Returns
        -------
        for dict input, a dict with ``pseudotime`` (DataFrame with column ``Pseudotime``),
        ``root_pr_nodes``, ``root_nearest_cells``; for object input, AnnData/``sctidy_object`` with
        ``obs['monocle3_pseudotime']`` and that dict in ``uns['monocle3_ordering']``.

        Examples
        --------
        >>> obj = obj.order_monocle3_cells(root_pr_nodes=['Y_1'])
        """
        from sctidy.monocle3_trajectory import order_monocle3_cells
        return order_monocle3_cells(self, root_cells=root_cells, root_pr_nodes=root_pr_nodes,
                                    inplace=inplace, overwrite=overwrite)

    def results(self,kind,name=None):
        """Deep copy of a recorded result in ``uns['sctidy']['analyses']``.

        Parameters
        ----------
        kind : required
            Analysis kind recorded under ``uns['sctidy']['analyses']``.
        name : default None
            Result name within that kind; ``None`` returns the whole kind.

        Returns
        -------
        deep copy of the recorded result.

        Examples
        --------
        >>> velocity_record = obj.results('velocity')
        """
        analyses=_mapping(_record(self._adata),'analyses')
        if kind not in analyses: raise ValueError(f'no recorded results for {kind!r}')
        value=analyses[kind]
        if name is not None:
            if not isinstance(value,dict) or name not in value: raise ValueError(f'no result {name!r}')
            value=value[name]
        return deepcopy(value)

    @single_threaded
    def set_idents(self,column,*,levels=None,ordered=None,inplace=False):
        """Choose categorical identities; plain numeric labels require explicit conversion.

        Existing numeric categorical levels are preserved when levels is omitted.
        Explicit levels must be a sequence of nonempty string labels.

        Parameters
        ----------
        column : required
            Existing categorical (or string) obs column to register as the active identity.
        levels : default None
            Sequence of unique, nonempty string categories giving the level order; ``None`` keeps
            existing categorical levels.
        ordered : default None
            Bool or ``None``; whether the categorical is ordered (``None`` keeps the current
            setting).
        inplace : default False
            Modify this object instead of returning a copy.

        Returns
        -------
        ``sctidy_object`` with the identity registered (``self`` when ``inplace=True``).

        Examples
        --------
        >>> obj = obj.set_idents('celltype')
        """
        if not isinstance(inplace,bool): raise TypeError('inplace must be bool')
        if ordered is not None and not isinstance(ordered,bool): raise TypeError('ordered must be bool or None')
        if column not in self.meta: raise ValueError(f'unknown metadata column {column!r}')
        s=self.meta[column]
        if levels is not None:
            if isinstance(levels,str): raise TypeError('levels must be a sequence of categories, not a string')
            cats=list(levels)
            if len(cats)!=len(set(cats)) or not cats or any(pd.isna(x) or (isinstance(x,str) and not x.strip()) for x in cats): raise ValueError('levels must be nonempty, unique, nonmissing categories')
            if not all(isinstance(x,str) for x in cats): raise TypeError('levels must use homogeneous string categories')
        elif isinstance(s.dtype,pd.CategoricalDtype): cats=list(s.cat.categories)
        else:
            vals=s.dropna().tolist()
            if any(not isinstance(x,str) for x in vals): raise TypeError('identity labels must be strings; convert explicitly')
            if any(not x.strip() for x in vals): raise ValueError('identity labels cannot be empty or whitespace')
            cats=list(dict.fromkeys(vals))
        if any(isinstance(x,str) and not x.strip() for x in cats): raise ValueError('identity labels cannot be empty or whitespace')
        observed=set(s.dropna().tolist())
        missing = observed.difference(cats)
        if missing: raise ValueError(f'levels omit observed labels: {sorted(missing)}')
        isord=ordered if ordered is not None else (s.cat.ordered if isinstance(s.dtype,pd.CategoricalDtype) else False)
        result=pd.Series(pd.Categorical(s,categories=cats,ordered=isord),index=s.index,name=s.name)
        if result.isna().sum() > s.isna().sum(): raise ValueError('identity levels would discard observed labels')
        target = self if inplace else sctidy_object(self._adata, copy=True)
        r = _record(target._adata)
        if not r:
            r = {'schema_version':'1.0', 'sources':{}, 'reductions':{}, 'defaults':{}}
            target._adata.uns['sctidy'] = r
        else:
            if 'defaults' in r and not isinstance(r.get('defaults'), dict): raise ValueError("uns[sctidy]['defaults'] must be a mapping")
            r.setdefault('schema_version','1.0'); r.setdefault('sources',{}); r.setdefault('reductions',{}); r.setdefault('defaults',{})
        r['defaults']['idents'] = column
        target.meta[column] = result
        return target

    @single_threaded
    def set_workflow(self, workflow, *, inplace=False):
        """Choose the workflow (``'sctidy'``, ``'seurat_default'`` or ``'scanpy_default'``) that
        routed methods follow when their route arguments are None.

        Method form of ``sctidy.sc_workflow.set_workflow`` applied to this object.

        Parameters
        ----------
        workflow : required
            ``'sctidy'``, ``'seurat_default'`` or ``'scanpy_default'``.
        inplace : default False
            Modify this object instead of returning a copy.

        Returns
        -------
        ``sctidy_object`` with the workflow recorded (``self`` when ``inplace=True``).

        Examples
        --------
        >>> obj = obj.set_workflow('seurat_default')
        """
        from sctidy.sc_workflow import set_workflow
        return set_workflow(self, workflow, inplace=inplace)

    def get_workflow(self):
        """Active workflow: the one set with ``set_workflow``, else ``'sctidy'``.

        Returns
        -------
        ``str``: ``'sctidy'``, ``'seurat_default'`` or ``'scanpy_default'``.

        Examples
        --------
        >>> obj.get_workflow()
        """
        from sctidy.sc_workflow import get_workflow
        return get_workflow(self)

    @single_threaded
    def set_default_source(self,source,*,inplace=False):
        """Registers the default expression source used by ``expression()`` and by methods called
        without ``source``.

        Parameters
        ----------
        source : required
            ``'X'``, ``'raw'`` or ``'layer:<name>'``; the matrix must exist.
        inplace : default False
            Modify this object instead of returning a copy.

        Returns
        -------
        ``sctidy_object`` with the default registered (``self`` when ``inplace=True``).

        Examples
        --------
        >>> obj = obj.set_default_source('layer:lognorm')
        """
        if not isinstance(inplace,bool): raise TypeError('inplace must be bool')
        if source=='X': exists=self._adata.X is not None
        elif source=='raw': exists=self._adata.raw is not None
        elif isinstance(source,str) and source.startswith('layer:'): exists=source[6:] in self._adata.layers
        else: exists=False
        if not exists: raise ValueError(f'source {source!r} has no physical matrix')
        r=_record(self._adata); sources=_mapping(r,'sources'); defaults=_mapping(r,'defaults')
        if source in sources and not isinstance(sources[source],dict): raise ValueError(f'invalid source registration for {source!r}')
        target = self if inplace else sctidy_object(self._adata, copy=True)
        q = _record(target._adata)
        if not q:
            q = {'schema_version':'1.0', 'sources':{}, 'reductions':{}, 'defaults':{}}
            target._adata.uns['sctidy'] = q
        else:
            q.setdefault('schema_version','1.0'); q.setdefault('sources',{}); q.setdefault('reductions',{}); q.setdefault('defaults',{})
        q['sources'].setdefault(source, {'kind':'unknown'})
        q['defaults']['source'] = source
        return target

    @single_threaded
    def summarize_celltype_state_expression(self, *, source, group_1, group_2,
            cell_type_column, state_column, sample_column, expression_scale,
            normalization_method, size_factor_column, pseudocount, feature_ids=None, max_values=1000000):
        """Return descriptive expression tables without changing this object.

        Parameters
        ----------
        source : required
            ``'X'``, ``'raw'`` or ``'layer:<key>'`` with finite non-negative linear expression.
        group_1 : required
            Two values ``(cell_type, state)`` defining group 1 (strings, booleans or finite
            numbers; typed matching).
        group_2 : required
            Two values ``(cell_type, state)`` defining group 2.
        cell_type_column : required
            ``obs`` column with cell-type labels.
        state_column : required
            ``obs`` column with state labels.
        sample_column : required
            ``obs`` column with sample IDs for per-sample means, or ``None`` (sample counts
            unknown).
        expression_scale : required
            Must be ``'linear_nonnegative'``.
        normalization_method : required
            ``'none'`` (requires ``size_factor_column=None``) or ``'size_factor'`` (divide each
            cell by its size factor).
        size_factor_column : required
            ``obs`` column with positive finite size factors, or ``None`` with
            ``normalization_method='none'``.
        pseudocount : required
            Finite non-negative value added to means before ``log2``; with 0, zero means give
            infinite or undefined effects flagged in ``effect_status``.
        feature_ids : default None
            Unique feature IDs to include (kept in source order); ``None`` uses all source
            features.
        max_values : default 1000000
            Positive integer cap on output table values (5 per feature, plus 5 per feature per
            sample-group); exceeding it raises.

        Returns
        -------
        ``dict`` with ``'statistics'`` (``feature_id``, ``mean_group_1``, ``mean_group_2``,
        ``log2_fc``, ``effect_status``), ``'sample_statistics'``, ``'group_info'``,
        ``'diagnostics'`` and ``'parameters'`` (all DataFrames).

        Examples
        --------
        >>> comparison = obj.summarize_celltype_state_expression(source='layer:counts', group_1=('T cell', 'stim'), group_2=('T cell', 'ctrl'), cell_type_column='celltype', state_column='condition', sample_column='sample', expression_scale='linear_nonnegative', normalization_method='none', size_factor_column=None, pseudocount=1)
        """
        from sctidy.sc_expression_comparison import summarize_celltype_state_expression
        return summarize_celltype_state_expression(self, source=source, group_1=group_1,
            group_2=group_2, cell_type_column=cell_type_column, state_column=state_column,
            sample_column=sample_column, expression_scale=expression_scale,
            normalization_method=normalization_method, size_factor_column=size_factor_column,
            pseudocount=pseudocount, feature_ids=feature_ids, max_values=max_values)

    @single_threaded
    def summarize_state_expression(self, *, source, state_values, state_column,
            sample_column, expression_scale, normalization_method, size_factor_column,
            pseudocount, feature_ids=None, max_values=1000000):
        """Return cell-weighted pooled and observed sample/group means.

        Parameters
        ----------
        source : required
            ``'X'``, ``'raw'`` or ``'layer:<key>'`` with finite non-negative linear expression.
        state_values : required
            Two distinct state values: group 1 and group 2.
        state_column : required
            ``obs`` column with state labels.
        sample_column : required
            ``obs`` column with sample IDs, or ``None``.
        expression_scale : required
            Must be ``'linear_nonnegative'``.
        normalization_method : required
            ``'none'`` or ``'size_factor'``.
        size_factor_column : required
            ``obs`` column with positive size factors, or ``None`` with
            ``normalization_method='none'``.
        pseudocount : required
            Finite non-negative value added to means before ``log2``.
        feature_ids : default None
            Unique feature IDs to include; ``None`` uses all source features.
        max_values : default 1000000
            Positive integer cap on output table values.

        Returns
        -------
        ``dict`` with ``'statistics'``, ``'sample_statistics'``, ``'group_info'``,
        ``'diagnostics'`` and ``'parameters'``.

        Examples
        --------
        >>> comparison = obj.summarize_state_expression(source='layer:counts', state_values=('stim', 'ctrl'), state_column='condition', sample_column='sample', expression_scale='linear_nonnegative', normalization_method='none', size_factor_column=None, pseudocount=1)
        """
        from sctidy.sc_expression_comparison import summarize_state_expression
        return summarize_state_expression(self, source=source, state_values=state_values,
            state_column=state_column, sample_column=sample_column,
            expression_scale=expression_scale, normalization_method=normalization_method,
            size_factor_column=size_factor_column, pseudocount=pseudocount,
            feature_ids=feature_ids, max_values=max_values)

    @single_threaded
    def summarize_cluster_transitions(self, *, prefix='scanpy_leiden_res_', reduction='umap', dims=(0, 1)):
        """Read-only native nodes/edges tables; see sc_cluster_visualization.

        Parameters
        ----------
        prefix : default 'scanpy_leiden_res_'
            Prefix of the clustering columns; e.g. ``'seurat_leiden_igraph_res_'`` for
            ``find_clusters(route='seurat')`` output under the ``'sctidy'`` workflow. Columns
            without a resolution token are ignored.
        reduction : default 'umap'
            Embedding in ``obsm`` (resolved like other scTidy reductions) used for node positions.
        dims : default (0, 1)
            Two distinct zero-based embedding dimensions; values must be finite.

        Returns
        -------
        ``ClusterTransitions`` with ``nodes`` (``node_id``, ``column``, ``resolution``,
        ``cluster``, ``label``, ``n_cells``, ``x``, ``y``) and ``edges`` (``source``, ``target``,
        ``n_shared``, ``outgoing_proportion``, ``incoming_proportion``).

        Examples
        --------
        >>> transitions = obj.summarize_cluster_transitions(prefix='seurat_leiden_igraph_res_', reduction='umap')
        """
        from sctidy.sc_cluster_visualization import summarize_cluster_transitions
        return summarize_cluster_transitions(self, prefix=prefix, reduction=reduction, dims=dims)

    @single_threaded
    def plot_clustree_overlay(self, *, prefix='seurat_leiden_igraph_res_', reduction='umap',
                                  components=(0, 1), library_column=None, **plot_options):
        """prepare_clustree_overlay then plot_clustree_overlay; returns the plot.

        Parameters
        ----------
        prefix : default 'seurat_leiden_igraph_res_'
            Prefix of clustering columns ``<prefix><r>`` with a scTidy resolution token (default
            matches ``find_clusters(route='seurat')`` under the ``'sctidy'`` workflow;
            ``'seurat_louvain_res_'`` for Louvain or imported Seurat clusters,
            ``'scanpy_leiden_res_'`` for the Scanpy route). At least two are required.
        reduction : default 'umap'
            Embedding name (``'umap'`` reads ``obsm['X_umap']``).
        components : default (0, 1)
            Two zero-based embedding components used as x and y.
        library_column : default None
            Optional ``obs`` column checked to contain exactly one non-missing library; ``None``
            means the caller asserts a single library.
        **plot_options
            Forwarded to ``plot_clustree_overlay``.

        Returns
        -------
        the clustree overlay plot (as ``plot_clustree_overlay``).

        Examples
        --------
        >>> plot = obj.plot_clustree_overlay(prefix='seurat_leiden_igraph_res_', reduction='umap', label_nodes=False)
        """
        from sctidy.sc_clustree_plotting import plot_clustree_overlay, prepare_clustree_overlay
        prepared = prepare_clustree_overlay(self, prefix=prefix, reduction=reduction,
                                            components=components, library_column=library_column)
        return plot_clustree_overlay(prepared, **plot_options)

    @single_threaded
    def prepare_umap(self, *, reduction='umap', cell_type_column=None, features=None,
                            source=None, split_by=None, split_levels=None, filter_unassigned=False,
                            order=True, facet_column=None):
        """UMAP plot data for this object; draw it with ``.plot_umap()``.

        Parameters
        ----------
        reduction : default 'umap'
            Lowercase reduction name (``'umap'`` reads ``obsm['X_umap']``); the first two
            dimensions are used.
        cell_type_column : default None
            Categorical ``obs`` column to colour by; exactly one of this and ``features`` is
            required.
        features : default None
            One feature name (continuous colouring) or a sequence of names, which returns one
            prepared panel per feature.
        source : default None
            Required for gene features: ``'X'``, ``'raw'`` or ``'layer:<key>'``; ``'obs'`` reads a
            numeric ``obs`` column.
        split_by : default None
            ``obs`` column defining facet panels; ``True`` means ``'sample_id'``. Split labels of
            selected cells must be non-missing and non-empty.
        split_levels : default None
            Panels to keep and their order (requires ``split_by``); otherwise first appearance or
            ``facet_column`` levels.
        filter_unassigned : default False
            Bool; exclude missing/empty categories instead of labelling them ``'unassigned'``.
        order : default True
            Bool; for continuous features, sort cells by value so higher values are drawn last.
        facet_column : default None
            Categorical ``obs`` column with non-missing labels; sets ``split_by`` to it (a given
            ``split_by`` must match) and orders panels by its levels.

        Returns
        -------
        ``sctidy_plot_dict`` (the ``prepare_umap`` result).

        Examples
        --------
        >>> fig = obj.prepare_umap(cell_type_column='seurat_louvain_res_0_5').plot_umap()
        """
        from sctidy.plot_data import _make_plot_data as make_plot_data
        from sctidy.sc_embedding_plotting import prepare_umap
        return make_plot_data(prepare_umap(
            self, reduction=reduction, cell_type_column=cell_type_column, features=features,
            source=source, split_by=split_by, split_levels=split_levels,
            filter_unassigned=filter_unassigned, order=order, facet_column=facet_column),
            'prepare_umap')

    @single_threaded
    def prepare_dotplot(self, *, source, cell_type_column, features=None,
                               additional_features=None, group_order=None, input_scale='log1p',
                               scale=True, scale_min=0, scale_max=2.5, sort_by_percent=True,
                               facet_column=None, feature_label=None):
        """Dot-plot table for this object; draw it with ``.plot_dotplot()``.

        Parameters
        ----------
        source : required
            ``'X'``, ``'raw'`` or ``'layer:<key>'`` with non-negative expression on the declared
            ``input_scale``.
        cell_type_column : required
            ``obs`` column with group labels; string groups are ordered by C-locale sort,
            categorical groups by category order.
        features : default None
            Sequence of feature IDs, or a mapping panel name -> feature IDs (named panels);
            duplicates are removed as R ``unique()``.
        additional_features : default None
            Extra feature IDs; with named panels they form a final panel named ``''``.
        group_order : default None
            Groups to keep, in order; other groups (and cells with missing labels) are dropped with
            a warning before aggregation. Without it, missing labels are rejected.
        input_scale : default 'log1p'
            ``'log1p'`` or ``'linear'``.
        scale : default True
            Bool; standardise ``log1p(avg_exp)`` per gene across groups. Skipped with a warning
            when only one group/combination is retained.
        scale_min : default 0
            Lower clip of the scaled colour value; must be below ``scale_max``.
        scale_max : default 2.5
            Upper clip of the scaled colour value.
        sort_by_percent : default True
            Bool; order features (within panels) by decreasing maximum ``pct_exp``.
        facet_column : default None
            Optional categorical ``obs`` column with non-missing labels; summaries are computed per
            observed group x facet combination (column ``plot_facet``).
        feature_label : default None
            Optional column on the source feature axis used as display text (``feature_label``
            column; blank falls back to the ID, duplicates get an `` [ID]`` suffix).

        Returns
        -------
        ``sctidy_plot_table`` (the ``prepare_dotplot`` result).

        Examples
        --------
        >>> fig = obj.prepare_dotplot(source='layer:lognorm', cell_type_column='seurat_louvain_res_0_5', features=['CD3E', 'MS4A1']).plot_dotplot()
        """
        from sctidy.plot_data import _make_plot_data as make_plot_data
        from sctidy.sc_dotplot import prepare_dotplot
        return make_plot_data(prepare_dotplot(
            self, source=source, cell_type_column=cell_type_column, features=features,
            additional_features=additional_features, group_order=group_order,
            input_scale=input_scale, scale=scale, scale_min=scale_min, scale_max=scale_max,
            sort_by_percent=sort_by_percent, facet_column=facet_column,
            feature_label=feature_label), 'prepare_dotplot')

    @single_threaded
    def prepare_sc_violin(self, *, source, features, groupby, group_order=None,
                              facet_column=None):
        """Violin-plot table for this object; draw it with ``.plot_sc_violin()``.

        Parameters
        ----------
        source : required
            ``'X'``, ``'raw'`` or ``'layer:<key>'`` for genes, or ``'obs'`` for numeric metadata
            features.
        features : required
            Feature IDs (or ``obs`` column names with ``source='obs'``); must differ from
            ``groupby``.
        groupby : required
            ``obs`` column with group labels (whitespace stripped; empty labels excluded). Groups
            are sorted.
        group_order : default None
            Groups to place first in this order; others follow.
        facet_column : default None
            Optional categorical ``obs`` column (non-missing labels) added as ``facet_value``.

        Returns
        -------
        ``sctidy_plot_table`` (the ``prepare_sc_violin`` result).

        Examples
        --------
        >>> fig = obj.prepare_sc_violin(source='layer:lognorm', features=['CD3E'], groupby='seurat_louvain_res_0_5').plot_sc_violin()
        """
        from sctidy.expression_violin import prepare_sc_violin
        from sctidy.plot_data import _make_plot_data as make_plot_data
        return make_plot_data(prepare_sc_violin(
            self, source=source, features=features, groupby=groupby, group_order=group_order,
            facet_column=facet_column), 'prepare_sc_violin')

    @single_threaded
    def prepare_spatial(self, *, coordinate_key=None, coordinate_columns=None,
                               cell_type_column=None, features=None, source=None, split_by=None,
                               max_cell_count=200000, random_seed=42, order=False,
                               library_column=None, image_mapping=None, facet_column=None,
                               visium=None):
        """Spatial plot data for this object; draw it with ``.plot_spatial()``.

        Parameters
        ----------
        coordinate_key : default None
            ``obsm`` key whose first two columns are x then y. Exactly one of ``coordinate_key`` or
            ``coordinate_columns`` is required. With ``visium``, must hold full-resolution pixel
            coordinates (column, row).
        coordinate_columns : default None
            Two ``obs`` column names (x then y).
        cell_type_column : default None
            ``obs`` column for a categorical colour plot. Exactly one of ``cell_type_column`` or
            ``features`` is required.
        features : default None
            Feature name or list of names for continuous colour plots; one panel per feature.
        source : default None
            Required with ``features``: ``'X'``, ``'raw'``, ``'layer:<key>'`` or ``'obs'`` (read
            features as numeric ``obs`` columns). Must be ``None`` for categorical plots.
        split_by : default None
            Optional ``obs`` column whose values define facets (missing values kept in a final "NA"
            facet); levels are categories, or sorted labels for strings.
        max_cell_count : default 200000
            Positive integer; when there are more observations, this many are sampled with the
            R-compatible RNG. ``None`` disables sampling.
        random_seed : default 42
            Integer in 0..2147483647 for the sampling RNG.
        order : default False
            Bool stored in the result; when ``True``, drawing stably sorts points by feature value.
            Rejected on the Visium path.
        library_column : default None
            ``obs`` column of library IDs; used together with ``image_mapping`` for multiple
            libraries/images.
        image_mapping : default None
            Mapping ``{image_id: {'library', 'coordinate_unit', 'y_direction' ('up'/'down'),
            optional 'image', 'image_extent'}}`` covering every observed library; coordinates are
            never transformed or combined.
        facet_column : default None
            Categorical ``obs`` column with nonmissing nonblank labels; sets ``split_by`` to this
            column (a given ``split_by`` must match) and orders facets by its levels.
        visium : default None
            Dict ``{'library_id': key of uns['spatial'], 'image_scale': 'lowres' or 'hires',
            'pt_size_factor': ...}`` selecting the native Seurat image path for one Visium library;
            ``order`` and ``image_mapping`` are rejected there.

        Returns
        -------
        ``sctidy_plot_dict`` (the ``prepare_spatial`` result).

        Examples
        --------
        >>> fig = obj.prepare_spatial(cell_type_column='seurat_louvain_res_0_5').plot_spatial()
        """
        from sctidy.plot_data import _make_plot_data as make_plot_data
        from sctidy.sc_spatial_plotting import prepare_spatial
        return make_plot_data(prepare_spatial(
            self, coordinate_key=coordinate_key, coordinate_columns=coordinate_columns,
            cell_type_column=cell_type_column, features=features, source=source,
            split_by=split_by, max_cell_count=max_cell_count, random_seed=random_seed,
            order=order, library_column=library_column, image_mapping=image_mapping,
            facet_column=facet_column, visium=visium), 'prepare_spatial')

    @single_threaded
    def prepare_clustree_overlay(self, *, prefix='seurat_leiden_igraph_res_', reduction='umap',
                                 components=(0, 1), library_column=None):
        """Clustree overlay data for this object; draw it with ``.plot_clustree_overlay()``.

        Parameters
        ----------
        prefix : default 'seurat_leiden_igraph_res_'
            Prefix of clustering columns ``<prefix><r>`` with a scTidy resolution token (default
            matches ``find_clusters(route='seurat')`` under the ``'sctidy'`` workflow;
            ``'seurat_louvain_res_'`` for Louvain or imported Seurat clusters,
            ``'scanpy_leiden_res_'`` for the Scanpy route). At least two are required.
        reduction : default 'umap'
            Embedding name (``'umap'`` reads ``obsm['X_umap']``).
        components : default (0, 1)
            Two zero-based embedding components used as x and y.
        library_column : default None
            Optional ``obs`` column checked to contain exactly one non-missing library; ``None``
            means the caller asserts a single library.

        Returns
        -------
        ``sctidy_plot_dict`` (the ``prepare_clustree_overlay`` result).

        Examples
        --------
        >>> fig = obj.prepare_clustree_overlay(prefix='seurat_leiden_igraph_res_').plot_clustree_overlay()
        """
        from sctidy.plot_data import _make_plot_data as make_plot_data
        from sctidy.sc_clustree_plotting import prepare_clustree_overlay
        return make_plot_data(prepare_clustree_overlay(
            self, prefix=prefix, reduction=reduction, components=components,
            library_column=library_column), 'prepare_clustree_overlay')

    @single_threaded
    def prepare_cell_type_percentage(self, groupby='sample_id', cell_type_column='celltype',
                                            *, group_order=None, cell_type_order=None,
                                            facet_column=None):
        """Cell-type percentages from this object's ``obs``; draw with
        ``.plot_cell_type_percentage()``.

        Parameters
        ----------
        groupby : default 'sample_id'
            Non-empty name of the grouping column (bars).
        cell_type_column : default 'celltype'
            Non-empty name of the cell-type column (stack categories).
        group_order : default None
            Optional non-empty unique string(s) moved to the front of the group levels (otherwise
            first-appearance order); unobserved names are ignored.
        cell_type_order : default None
            Same as ``group_order``, for cell-type levels.
        facet_column : default None
            Optional existing column of non-missing, non-blank labels used as facets; levels follow
            category order for categoricals, otherwise first appearance.

        Returns
        -------
        ``sctidy_plot_dict`` (the ``prepare_cell_type_percentage`` result).

        Examples
        --------
        >>> fig = obj.prepare_cell_type_percentage('sample_id', 'seurat_louvain_res_0_5').plot_cell_type_percentage()
        """
        from sctidy.plot_data import _make_plot_data as make_plot_data
        from sctidy.sc_composition_plotting import prepare_cell_type_percentage
        return make_plot_data(prepare_cell_type_percentage(
            self._adata.obs, groupby, cell_type_column, group_order=group_order,
            cell_type_order=cell_type_order, facet_column=facet_column),
            'prepare_cell_type_percentage')

    @single_threaded
    def plot_umap(self, *, reduction='umap', cell_type_column=None, features=None, source=None,
                        split_by=None, split_levels=None, filter_unassigned=False, order=True,
                        facet_column=None, point_size=0.5, point_alpha=0.6, color_values=None,
                        expression_range=None, expression_colors=None, label_repel=True,
                        show_counts=True, count_position=25, axis_labels=True,
                        facet_n_columns=None, legend_position='top', plot_n_columns=None):
        """UMAP (or another two-dimensional reduction) of this object in one call: ``prepare_umap``
        then ``plot_umap``; returns the figure.

        Parameters
        ----------
        reduction : default 'umap'
            Lowercase reduction name (``'umap'`` reads ``obsm['X_umap']``); the first two
            dimensions are used.
        cell_type_column : default None
            Categorical ``obs`` column to colour by; exactly one of this and ``features`` is
            required.
        features : default None
            One feature name (continuous colouring) or a sequence of names, which returns one
            prepared panel per feature.
        source : default None
            Required for gene features: ``'X'``, ``'raw'`` or ``'layer:<key>'``; ``'obs'`` reads a
            numeric ``obs`` column.
        split_by : default None
            ``obs`` column defining facet panels; ``True`` means ``'sample_id'``. Split labels of
            selected cells must be non-missing and non-empty.
        split_levels : default None
            Panels to keep and their order (requires ``split_by``); otherwise first appearance or
            ``facet_column`` levels.
        filter_unassigned : default False
            Bool; exclude missing/empty categories instead of labelling them ``'unassigned'``.
        order : default True
            Bool; for continuous features, sort cells by value so higher values are drawn last.
        facet_column : default None
            Categorical ``obs`` column with non-missing labels; sets ``split_by`` to it (a given
            ``split_by`` must match) and orders panels by its levels.
        point_size : default 0.5
            Non-negative point size.
        point_alpha : default 0.6
            Point alpha in (0, 1].
        color_values : default None
            Categorical only: mapping category -> colour (partial; others use the default hue) or a
            sequence with at least one colour per level.
        expression_range : default None
            Continuous only: finite increasing ``(low, high)`` colour limits; out-of-range values
            are squished.
        expression_colors : default None
            Continuous only: at least two colours for the gradient (default viridis).
        label_repel : default True
            Bool; draw median group labels (categorical; skipped for ``reduction='spatial'``).
        show_counts : default True
            Bool; draw one multi-line count/percent block per panel (categorical).
        count_position : default 25
            Offset subtracted from the maximum x coordinate to place the count block.
        axis_labels : default True
            Bool; show axis titles from ``dim_names``.
        facet_n_columns : default None
            Positive integer columns for split panels (default ``min(4, n_panels)``).
        legend_position : default 'top'
            ``'top'``, ``'bottom'``, ``'left'``, ``'right'`` or ``'none'``.
        plot_n_columns : default None
            Positive integer panels per row for multi-feature input (default ``min(4,
            n_features)``).

        Returns
        -------
        plotnine ``ggplot``, or a plotnine composition of titled panels for multi-feature input.

        Examples
        --------
        >>> fig = obj.plot_umap(cell_type_column='seurat_leiden_igraph_res_0_5', point_size=1)
        """
        from sctidy.sc_embedding_plotting import plot_umap, prepare_umap
        prepared = prepare_umap(self, reduction=reduction, cell_type_column=cell_type_column,
                                features=features, source=source, split_by=split_by,
                                split_levels=split_levels, filter_unassigned=filter_unassigned,
                                order=order, facet_column=facet_column)
        return plot_umap(prepared, point_size=point_size, point_alpha=point_alpha,
                         color_values=color_values, expression_range=expression_range,
                         expression_colors=expression_colors, label_repel=label_repel,
                         show_counts=show_counts, count_position=count_position,
                         axis_labels=axis_labels, facet_n_columns=facet_n_columns,
                         legend_position=legend_position, plot_n_columns=plot_n_columns)

    @single_threaded
    def plot_dotplot(self, *, source, cell_type_column, features=None, additional_features=None,
                           group_order=None, input_scale='log1p', scale=True, scale_min=0,
                           scale_max=2.5, sort_by_percent=True, facet_column=None,
                           feature_label=None, point_size=10, legend_position='right',
                           x_axis_text_angle=45, title=None, color_values=('#D3D3D3', '#0000FF')):
        """Seurat-style dot plot of this object in one call: ``prepare_dotplot`` then
        ``plot_dotplot``; returns the figure.

        Parameters
        ----------
        source : required
            ``'X'``, ``'raw'`` or ``'layer:<key>'`` with non-negative expression on the declared
            ``input_scale``.
        cell_type_column : required
            ``obs`` column with group labels; string groups are ordered by C-locale sort,
            categorical groups by category order.
        features : default None
            Sequence of feature IDs, or a mapping panel name -> feature IDs (named panels);
            duplicates are removed as R ``unique()``.
        additional_features : default None
            Extra feature IDs; with named panels they form a final panel named ``''``.
        group_order : default None
            Groups to keep, in order; other groups (and cells with missing labels) are dropped with
            a warning before aggregation. Without it, missing labels are rejected.
        input_scale : default 'log1p'
            ``'log1p'`` or ``'linear'``.
        scale : default True
            Bool; standardise ``log1p(avg_exp)`` per gene across groups. Skipped with a warning
            when only one group/combination is retained.
        scale_min : default 0
            Lower clip of the scaled colour value; must be below ``scale_max``.
        scale_max : default 2.5
            Upper clip of the scaled colour value.
        sort_by_percent : default True
            Bool; order features (within panels) by decreasing maximum ``pct_exp``.
        facet_column : default None
            Optional categorical ``obs`` column with non-missing labels; summaries are computed per
            observed group x facet combination (column ``plot_facet``).
        feature_label : default None
            Optional column on the source feature axis used as display text (``feature_label``
            column; blank falls back to the ID, duplicates get an `` [ID]`` suffix).
        point_size : default 10
            Positive maximum dot radius (``scale_radius(range = c(0, point_size))``).
        legend_position : default 'right'
            ``'left'``, ``'right'``, ``'top'``, ``'bottom'`` or ``'none'``.
        x_axis_text_angle : default 45
            Rotation of x-axis feature labels in degrees.
        title : default None
            Optional plot title string.
        color_values : default ('#D3D3D3', '#0000FF')
            At least two valid colours for the gradient (low to high).

        Returns
        -------
        plotnine ``ggplot``.

        Examples
        --------
        >>> fig = obj.plot_dotplot(source='layer:lognorm', cell_type_column='seurat_leiden_igraph_res_0_5', features=['CD3E', 'MS4A1'])
        """
        from sctidy.sc_dotplot import plot_dotplot, prepare_dotplot
        prepared = prepare_dotplot(self, source=source, cell_type_column=cell_type_column,
                                   features=features, additional_features=additional_features,
                                   group_order=group_order, input_scale=input_scale, scale=scale,
                                   scale_min=scale_min, scale_max=scale_max,
                                   sort_by_percent=sort_by_percent, facet_column=facet_column,
                                   feature_label=feature_label)
        return plot_dotplot(prepared, point_size=point_size, legend_position=legend_position,
                            x_axis_text_angle=x_axis_text_angle, title=title,
                            color_values=color_values)

    @single_threaded
    def plot_sc_violin(self, *, source, features, groupby, group_order=None, facet_column=None,
                             stats=None, point_size=0.02, plot_n_columns=None,
                             p_value_label_offset=0.03, random_seed=42, color_values=None,
                             facet_n_columns=None):
        """Violin plots of this object in one call: ``prepare_sc_violin`` then ``plot_sc_violin``;
        returns the figure.

        Parameters
        ----------
        source : required
            ``'X'``, ``'raw'`` or ``'layer:<key>'`` for genes, or ``'obs'`` for numeric metadata
            features.
        features : required
            Feature IDs (or ``obs`` column names with ``source='obs'``); must differ from
            ``groupby``.
        groupby : required
            ``obs`` column with group labels (whitespace stripped; empty labels excluded). Groups
            are sorted.
        group_order : default None
            Groups to place first in this order; others follow.
        facet_column : default None
            Optional categorical ``obs`` column (non-missing labels) added as ``facet_value``.
        stats : default None
            Optional result of ``compare_sc_violin_groups`` used for brackets and labels.
        point_size : default 0.02
            Non-negative jitter point size.
        plot_n_columns : default None
            Positive integer plots per row (default ``min(n_features, 3)``).
        p_value_label_offset : default 0.03
            Non-negative label offset as a fraction of the y range.
        random_seed : default 42
            Non-negative 32-bit integer seed for the jitter.
        color_values : default None
            Mapping group -> colour or a colour sequence, resolved against the first feature's
            groups; ``None`` uses the ggplot hue palette (faceted: ``hcl.colors(n, "Dark 3")``).
        facet_n_columns : default None
            Positive integer facet panels per row for faceted tables.

        Returns
        -------
        plotnine plot or composition of per-feature plots.

        Examples
        --------
        >>> fig = obj.plot_sc_violin(source='layer:lognorm', features=['CD3E'], groupby='seurat_leiden_igraph_res_0_5')
        """
        from sctidy.expression_violin import plot_sc_violin, prepare_sc_violin
        prepared = prepare_sc_violin(self, source=source, features=features, groupby=groupby,
                                     group_order=group_order, facet_column=facet_column)
        return plot_sc_violin(prepared, stats=stats, point_size=point_size,
                              plot_n_columns=plot_n_columns,
                              p_value_label_offset=p_value_label_offset, random_seed=random_seed,
                              color_values=color_values, facet_n_columns=facet_n_columns)

    @single_threaded
    def plot_spatial(self, *, coordinate_key=None, coordinate_columns=None, cell_type_column=None,
                           features=None, source=None, split_by=None, max_cell_count=200000,
                           random_seed=42, order=False, library_column=None, image_mapping=None,
                           facet_column=None, visium=None, y_direction=None, point_size=1,
                           point_alpha=0.8, color_values=None, expression_range=None,
                           expression_colors=None, plot_n_columns=None, title=None, image=None,
                           image_extent=None):
        """Spatial plot of this object in one call: ``prepare_spatial`` then ``plot_spatial``;
        returns the figure.

        Parameters
        ----------
        coordinate_key : default None
            ``obsm`` key whose first two columns are x then y. Exactly one of ``coordinate_key`` or
            ``coordinate_columns`` is required. With ``visium``, must hold full-resolution pixel
            coordinates (column, row).
        coordinate_columns : default None
            Two ``obs`` column names (x then y).
        cell_type_column : default None
            ``obs`` column for a categorical colour plot. Exactly one of ``cell_type_column`` or
            ``features`` is required.
        features : default None
            Feature name or list of names for continuous colour plots; one panel per feature.
        source : default None
            Required with ``features``: ``'X'``, ``'raw'``, ``'layer:<key>'`` or ``'obs'`` (read
            features as numeric ``obs`` columns). Must be ``None`` for categorical plots.
        split_by : default None
            Optional ``obs`` column whose values define facets (missing values kept in a final "NA"
            facet); levels are categories, or sorted labels for strings.
        max_cell_count : default 200000
            Positive integer; when there are more observations, this many are sampled with the
            R-compatible RNG. ``None`` disables sampling.
        random_seed : default 42
            Integer in 0..2147483647 for the sampling RNG.
        order : default False
            Bool stored in the result; when ``True``, drawing stably sorts points by feature value.
            Rejected on the Visium path.
        library_column : default None
            ``obs`` column of library IDs; used together with ``image_mapping`` for multiple
            libraries/images.
        image_mapping : default None
            Mapping ``{image_id: {'library', 'coordinate_unit', 'y_direction' ('up'/'down'),
            optional 'image', 'image_extent'}}`` covering every observed library; coordinates are
            never transformed or combined.
        facet_column : default None
            Categorical ``obs`` column with nonmissing nonblank labels; sets ``split_by`` to this
            column (a given ``split_by`` must match) and orders facets by its levels.
        visium : default None
            Dict ``{'library_id': key of uns['spatial'], 'image_scale': 'lowres' or 'hires',
            'pt_size_factor': ...}`` selecting the native Seurat image path for one Visium library;
            ``order`` and ``image_mapping`` are rejected there.
        y_direction : default None
            ``'up'`` (as R) or ``'down'`` (reverses y); required on the coordinate fallback path;
            must be unset for Visium and image-mapped preparations.
        point_size : default 1
            Positive point size (drawn as ``point_size / 5``); must stay at default on the Visium
            path.
        point_alpha : default 0.8
            Point opacity in (0, 1]; must stay at default on the Visium path.
        color_values : default None
            Categorical colours: named (possibly partial) mapping or unnamed per-level list.
            Rejected for feature plots.
        expression_range : default None
            Two finite increasing numbers used as continuous colour limits (values squished).
            Feature plots only; on the native Visium image path rejected unless one plot is
            faceted.
        expression_colors : default None
            At least two colours for the continuous gradient instead of viridis. Feature plots
            only; on the native Visium image path rejected unless one plot is faceted.
        plot_n_columns : default None
            Positive integer number of columns when several plots are wrapped; default ``min(4,
            n)``.
        title : default None
            String title for a single plot; rejected with several features (each is titled by its
            feature).
        image : default None
            One caller-registered RGB/RGBA array drawn under every panel on the fallback path
            (Python extension).
        image_extent : default None
            ``(xmin, xmax, ymin, ymax)`` extent of ``image``.

        Returns
        -------
        plotnine ``ggplot`` for a single plot, or a plotnine composition wrapping several plots.

        Examples
        --------
        >>> fig = obj.plot_spatial(coordinate_key='spatial', cell_type_column='seurat_leiden_igraph_res_0_5', y_direction='down')
        """
        from sctidy.sc_spatial_plotting import plot_spatial, prepare_spatial
        prepared = prepare_spatial(self, coordinate_key=coordinate_key,
                                   coordinate_columns=coordinate_columns,
                                   cell_type_column=cell_type_column, features=features,
                                   source=source, split_by=split_by, max_cell_count=max_cell_count,
                                   random_seed=random_seed, order=order,
                                   library_column=library_column, image_mapping=image_mapping,
                                   facet_column=facet_column, visium=visium)
        return plot_spatial(prepared, y_direction=y_direction, point_size=point_size,
                            point_alpha=point_alpha, color_values=color_values,
                            expression_range=expression_range, expression_colors=expression_colors,
                            plot_n_columns=plot_n_columns, title=title, image=image,
                            image_extent=image_extent)

    @single_threaded
    def plot_cell_type_percentage(self, groupby='sample_id', cell_type_column='celltype', *,
                                        group_order=None, cell_type_order=None, facet_column=None,
                                        color_values=None, show_value=True, show_line=True,
                                        bar_width=0.6, legend_position='right', title=None):
        """Stacked cell-type percentage bars from this object's ``obs`` in one call:
        ``prepare_cell_type_percentage`` then ``plot_cell_type_percentage``; returns the figure.

        Parameters
        ----------
        groupby : default 'sample_id'
            Non-empty name of the grouping column (bars).
        cell_type_column : default 'celltype'
            Non-empty name of the cell-type column (stack categories).
        group_order : default None
            Optional non-empty unique string(s) moved to the front of the group levels (otherwise
            first-appearance order); unobserved names are ignored.
        cell_type_order : default None
            Same as ``group_order``, for cell-type levels.
        facet_column : default None
            Optional existing column of non-missing, non-blank labels used as facets; levels follow
            category order for categoricals, otherwise first appearance.
        color_values : default None
            ``None`` (``scales::hue_pal()`` over all cell types), a dict overriding matching cell
            types (unmatched names warn; no match raises), or a sequence with at least one colour
            per cell type (the first ones are used). Colours must be valid matplotlib colours.
        show_value : default True
            Bool; draw percentage and count labels.
        show_line : default True
            Bool; draw boundary segments between adjacent bars (only when there is more than one
            group).
        bar_width : default 0.6
            Finite bar width in (0, 1].
        legend_position : default 'right'
            One of ``'right'``, ``'left'``, ``'top'``, ``'bottom'``, ``'none'``.
        title : default None
            Optional plot title string.

        Returns
        -------
        plotnine ``ggplot``.

        Examples
        --------
        >>> fig = obj.plot_cell_type_percentage('sample_id', 'seurat_leiden_igraph_res_0_5', show_value=False)
        """
        from sctidy.sc_composition_plotting import plot_cell_type_percentage, prepare_cell_type_percentage
        prepared = prepare_cell_type_percentage(self._adata.obs, groupby=groupby,
                                                cell_type_column=cell_type_column,
                                                group_order=group_order,
                                                cell_type_order=cell_type_order,
                                                facet_column=facet_column)
        return plot_cell_type_percentage(prepared, color_values=color_values,
                                         show_value=show_value, show_line=show_line,
                                         bar_width=bar_width, legend_position=legend_position,
                                         title=title)

    @single_threaded
    def transfer_cell_labels(self, source, *, columns, overwrite=True,
                           unmatched='keep', source_only='error',
                           missing_labels='error', inplace=False,
                           output_column=None, fallback_column=None):
        """Delegate exact shared-barcode annotation transfer lazily.

        Parameters
        ----------
        source : required
            In-memory AnnData or ``sctidy_object`` providing the labels.
        columns : required
            Non-empty sequence of unique ``source.obs`` column names (not a single string;
            ``'obs_id'`` not allowed).
        overwrite : default True
            Bool; required to replace existing target columns of the same name.
        unmatched : default 'keep'
            Target cells without a source match: ``'keep'`` (retain existing values, NA in new
            columns) or ``'error'``.
        source_only : default 'error'
            Source cells absent from the target: ``'error'`` or ``'ignore'``.
        missing_labels : default 'error'
            NA or empty-string labels in shared source cells: ``'error'`` or ``'propagate'``.
        inplace : default False
            Bool; commit the new ``obs`` to ``data`` and return it (views rejected).
        output_column : default None
            With ``fallback_column``, write the single selected source column under this new name;
            unmatched cells take the fallback value.
        fallback_column : default None
            Existing target ``obs`` column whose values are kept for unmatched cells; must be given
            together with ``output_column``.

        Returns
        -------
        Object of ``data``'s type with the transferred ``obs`` columns.

        Examples
        --------
        >>> obj = obj.transfer_cell_labels(ref, columns=['celltype'], unmatched='keep', source_only='ignore')
        """
        from sctidy.sc_annotation_transfer import transfer_cell_labels
        return transfer_cell_labels(self, source, columns=columns, overwrite=overwrite,
            unmatched=unmatched, source_only=source_only,
            missing_labels=missing_labels, inplace=inplace,
            output_column=output_column, fallback_column=fallback_column)

    @single_threaded
    def predict_cell_labels(self, reference, *, label_column, reference_source,
                          query_source, same_scale, scale_description, features=None,
                          n_components=30, n_neighbors=15, min_support=None,
                          min_score_margin=None, max_dense_bytes=268435456, random_seed=42):
        """Predict query labels from a reference without changing either object.

        Parameters
        ----------
        reference : required
            Reference AnnData or ``sctidy_object`` (in memory).
        label_column : required
            Reference ``obs`` column with at least two classes (non-blank strings or integers).
        reference_source : required
            ``'X'``, ``'layer:<key>'`` or ``'raw'``; real numeric ndarray/CSR/CSC storage.
        query_source : required
            Same choices as ``reference_source``.
        same_scale : required
            Must be ``True``: caller's declaration that both sources are on the same scale.
        scale_description : required
            Non-blank text describing that scale, stored in provenance.
        features : default None
            Ordered feature IDs present in both sources; ``None`` uses all reference source
            features also in the query source.
        n_components : default 30
            Number of PCA components (at most ``min(n_reference - 1, n_features)``).
        n_neighbors : default 15
            Number of nearest reference cells that vote (at most the number of reference cells).
        min_support : default None
            Optional inclusive threshold in [0, 1] on the winning vote fraction.
        min_score_margin : default None
            Optional inclusive threshold in [0, 1] on the top-two vote-fraction difference.
        max_dense_bytes : default 268435456
            Preflight budget for dense working arrays; exceeding it raises before materialization.
        random_seed : default 42
            Integer in [0, 2**32 - 1] passed to scikit-learn ``PCA``.

        Returns
        -------
        ``DataFrame`` indexed by query ``obs_id`` with ``winning_label``, ``predicted_label``,
        ``vote_support``, ``vote_margin``, ``assigned``; provenance in
        ``attrs['sctidy_label_prediction']``.

        Examples
        --------
        >>> predictions = obj.predict_cell_labels(ref, label_column='celltype', reference_source='layer:lognorm', query_source='layer:lognorm', same_scale=True, scale_description='log1p of counts per 10,000')
        """
        from sctidy.sc_label_prediction import predict_cell_labels
        return predict_cell_labels(reference, self, label_column=label_column,
            reference_source=reference_source, query_source=query_source,
            same_scale=same_scale, scale_description=scale_description, features=features,
            n_components=n_components, n_neighbors=n_neighbors, min_support=min_support,
            max_dense_bytes=max_dense_bytes, random_seed=random_seed,
            min_score_margin=min_score_margin)

    @single_threaded
    def find_transfer_anchors(self, reference, *, features=None, reference_source, query_source,
                            normalization_method='LogNormalize', reduction='pcaproject',
                            expression_scale, n_pcs=30, k_anchor=5, k_score=30, k_filter=None,
                            l2_norm=True, nn_method='exact', approx_pca=False,
                            max_dense_bytes=268435456):
        """Find native Seurat 5.4.0 exact-mode anchors with self as query.

        Parameters
        ----------
        reference : required
            Reference AnnData or ``sctidy_object`` (in memory).
        features : default None
            Ordered unique feature IDs present in both sources; ``None`` uses reference
            ``var['highly_variable']`` (bool, no NA) intersected with both sources.
        reference_source : required
            ``'X'``, ``'layer:<key>'`` or ``'raw'`` with non-negative LogNormalize values.
        query_source : required
            Same choices as ``reference_source``, in the same units.
        normalization_method : default 'LogNormalize'
            Only ``'LogNormalize'`` is implemented (SCT is not).
        reduction : default 'pcaproject'
            ``'pcaproject'``, ``'rpca'`` or ``'cca'``; ``'jpca'`` is rejected as in Seurat 6.0.1.
        expression_scale : required
            Must be ``'LogNormalize'`` (explicit declaration that data are pre-normalized).
        n_pcs : default 30
            Number of components; dims ``1..n_pcs`` are all used. Upper limit depends on cells,
            features and ``reduction``.
        k_anchor : default 5
            Neighbours used to find reciprocal anchors.
        k_score : default 30
            Neighbours used for anchor scoring.
        k_filter : default None
            Neighbours for anchor filtering in unscaled expression space; ``None`` disables
            filtering (Seurat ``k.filter=NA``).
        l2_norm : default True
            Bool; L2-normalise embeddings before the anchor search.
        nn_method : default 'exact'
            Only ``'exact'`` is implemented (no Annoy).
        approx_pca : default False
            Only ``False`` is implemented (full SVD).
        max_dense_bytes : default 268435456
            Preflight budget for estimated dense working arrays; exceeding it raises before
            materialization (not an RSS guarantee).

        Returns
        -------
        ``dict`` with ``'anchors'`` (DataFrame ``reference_cell``, ``query_cell``, ``score``,
        ``shared_neighbors``), ``'reference_embedding'``, ``'query_embedding'``, ``'loadings'``,
        ``'weight_embeddings'`` (query embeddings available for weighting),
        ``'feature_statistics'``, ``'reciprocal'`` (only for ``rpca``) and ``'provenance'``.

        Examples
        --------
        >>> anchors = obj.find_transfer_anchors(ref, reference_source='layer:lognorm', query_source='layer:lognorm', expression_scale='LogNormalize', reduction='pcaproject', n_pcs=30)
        """
        from sctidy.sc_anchor_transfer import find_transfer_anchors
        return find_transfer_anchors(reference, self, features=features,
            reference_source=reference_source, query_source=query_source,
            normalization_method=normalization_method, reduction=reduction,
            expression_scale=expression_scale, n_pcs=n_pcs, k_anchor=k_anchor, k_score=k_score,
            k_filter=k_filter, l2_norm=l2_norm, nn_method=nn_method, approx_pca=approx_pca,
            max_dense_bytes=max_dense_bytes)

    @single_threaded
    def apply_cell_label_prediction(self, predictions, *, prefix='label_prediction_',
                                 overwrite=False, inplace=False):
        """Apply a separately reviewed prediction table to this object.

        Parameters
        ----------
        predictions : required
            Unmodified result of ``predict_cell_labels`` (including its ``attrs`` provenance).
        prefix : default 'label_prediction_'
            Non-blank prefix for the written columns.
        overwrite : default False
            Bool; required to replace existing destination columns.
        inplace : default False
            Bool; commit the new ``obs`` to ``data`` and return it (views rejected).

        Returns
        -------
        Object of ``data``'s type with the prefixed prediction columns.

        Examples
        --------
        >>> obj = obj.apply_cell_label_prediction(predictions)
        """
        from sctidy.sc_label_prediction import apply_cell_label_prediction
        return apply_cell_label_prediction(self, predictions, prefix=prefix,
            overwrite=overwrite, inplace=inplace)

    @single_threaded
    def split_by_sample(self, *, sample_column, missing='error', keep_metadata_columns=None):
        """Return a Python list of independent sample wrappers.

        Parameters
        ----------
        sample_column : required
            Existing ``obs`` column of sample labels (nonblank strings or finite non-bool numbers;
            numeric types are kept distinct).
        missing : default 'error'
            Missing-label policy; only ``'error'`` is supported.
        keep_metadata_columns : default None
            Optional sequence of ``obs`` columns to keep in each child (plus ``sample_column``;
            must include the active identity column if set). ``None`` keeps all columns.

        Returns
        -------
        list of AnnData or ``sctidy_object`` children (same type as input), one per sample.

        Examples
        --------
        >>> children = obj.split_by_sample(sample_column='sample')
        """
        from sctidy.sc_sample_split import split_by_sample
        return split_by_sample(self, sample_column=sample_column, missing=missing,
                               keep_metadata_columns=keep_metadata_columns)

    @single_threaded
    def split_by_ident(self, *, source, identity_column='sample_id', species=DEFAULT_SPECIES,
                     keep_metadata_columns=None, preserve_existing_mitochondrial=False,
                     run_qc=False, qc_columns=('nFeature_RNA', 'nCount_RNA', 'pct_mt'), n_mads=4,
                     directions=('both', 'both', 'higher'), log_columns=('nFeature_RNA', 'nCount_RNA'),
                     return_qc_report=False):
        """Return a dict of R split_seurat_by_ident-style sample wrappers.

        ``obs`` must hold the Seurat columns ``orig_ident``, ``nCount_RNA`` and ``nFeature_RNA``
        (an object read from a Seurat file has them; a merge from ``run_samples_integration`` does
        not).

        Parameters
        ----------
        source : required
            Count source for the QC percentages: ``'X'``, ``'layer:<key>'`` or ``'raw'``.
        identity_column : default 'sample_id'
            Existing ``obs`` column whose labels (R ``as.character``) define the split.
        species : default DEFAULT_SPECIES
            ``'human'`` (``^MT-``, ``^HB[^P]``, ``^RP[SL]``) or ``'mouse'`` (``^mt-``, ``^Hb[^p]``,
            ``^Rp[sl]``); when omitted, defaults to human and warns if features look mouse-like.
        keep_metadata_columns : default None
            Optional sequence of extra ``obs`` columns kept after the crop (e.g. ``sample``,
            ``pct_hb``, ``pct_rb``); must include the active identity column if set.
        preserve_existing_mitochondrial : default False
            Bool; ``True`` keeps an existing ``pct_mt`` column instead of recomputing it.
        run_qc : default False
            Bool; ``True`` applies ``sc_qc_filter.filter_qc`` MAD filtering to each sample before
            the crop; a sample left empty raises.
        qc_columns : default ('nFeature_RNA', 'nCount_RNA', 'pct_mt')
            Nonempty unique sequence of ``obs`` metrics filtered when ``run_qc=True``; default
            ``('nFeature_RNA', 'nCount_RNA', 'pct_mt')``.
        n_mads : default 4
            Number of MADs for the QC bounds (used when ``run_qc=True``).
        directions : default ('both', 'both', 'higher')
            Per-metric outlier direction (``'both'``, ``'lower'`` or ``'higher'``), length 1
            (recycled) or ``len(qc_columns)``.
        log_columns : default ('nFeature_RNA', 'nCount_RNA')
            Metrics transformed with log10(x + 1) before MAD bounds.
        return_qc_report : default False
            Bool; ``True`` returns both objects and per-sample QC reports.

        Returns
        -------
        dict ``{sample_label: child}``; with ``return_qc_report=True``, dict with ``objects`` (that
        dict) and ``qc_reports`` (per-sample reports, or ``None`` without ``run_qc``).

        Examples
        --------
        >>> per_sample = obj.split_by_ident(source='layer:counts', identity_column='sample', species='human')
        """
        from sctidy.sc_sample_split import split_by_ident
        return split_by_ident(self, source=source, identity_column=identity_column, species=species,
                              keep_metadata_columns=keep_metadata_columns,
                              preserve_existing_mitochondrial=preserve_existing_mitochondrial,
                              run_qc=run_qc, qc_columns=qc_columns, n_mads=n_mads, directions=directions,
                              log_columns=log_columns, return_qc_report=return_qc_report)

    @single_threaded
    def rename_cells_to_barcode(self):
        """Return a copy whose cell names are their terminal barcodes.

        Returns
        -------
        renamed copy of the input (same type).

        Examples
        --------
        >>> obj = obj.rename_cells_to_barcode()
        """
        from sctidy.sc_sample_split import rename_cells_to_barcode
        return rename_cells_to_barcode(self)

    @single_threaded
    def remove_cell_prefix(self, *, prefix=None, identity_column='sample_id'):
        """Return a copy with sample prefixes removed from cell names.

        Parameters
        ----------
        prefix : default None
            Prefix removed from every cell as ``^<prefix>_*``. ``None`` removes, per cell, its own
            ``identity_column`` label followed by one or more underscores (``^<label>_+``).
        identity_column : default 'sample_id'
            Existing ``obs`` column whose labels are used when ``prefix=None`` (must name an
            existing column in either case).

        Returns
        -------
        renamed copy of the input (same type).

        Examples
        --------
        >>> obj = obj.remove_cell_prefix(identity_column='sample')
        """
        from sctidy.sc_sample_split import remove_cell_prefix
        return remove_cell_prefix(self, prefix=prefix, identity_column=identity_column)

    @single_threaded
    def find_subclusters(self, *, groupby, groups, resolutions, route=None, cluster_method=None,
                         leiden_method=None, graph_key=None, cluster_prefix='subcluster',
                         random_seed=0, overwrite=False, inplace=False):
        """Subcluster selected groups on the existing graph; labels cover all cells.

        Parameters
        ----------
        groupby : required
            Existing obs column holding group labels.
        groups : required
            Nonempty sequence of unique labels that all occur in ``groupby``.
        resolutions : required
            Positive number or nonempty sequence of unique positive numbers.
        route : default None
            ``'seurat'`` or ``'scanpy'``; ``None`` follows the object's workflow
            (``set_workflow``): ``'scanpy'`` under ``'scanpy_default'``, else ``'seurat'``.
        cluster_method : default None
            Algorithm of the route, as in ``find_clusters``; ``None`` follows the workflow.
        leiden_method : default None
            ``route='seurat'``, ``cluster_method='leiden'`` only; ``None`` follows the workflow.
        graph_key : default None
            ``obsp`` SNN graph (``'seurat'``) or neighbours key (``'scanpy'``); ``None`` uses
            ``'snn'`` or ``'neighbors'``.
        cluster_prefix : default 'subcluster'
            Prefix of the label columns.
        random_seed : default 0
            Integer seed shared by all resolutions.
        overwrite : default False
            Allow replacing existing columns with the same name.
        inplace : default False
            Modify this object instead of returning a new one.

        Returns
        -------
        sctidy_object with all cells and the subcluster label columns.

        Examples
        --------
        >>> obj = obj.find_subclusters(groupby='seurat_leiden_igraph_res_0_5', groups=['3'], resolutions=[0.3, 0.5])
        """
        from sctidy.sc_subcluster import find_subclusters
        return find_subclusters(self, groupby=groupby, groups=groups, resolutions=resolutions,
                                route=route, cluster_method=cluster_method,
                                leiden_method=leiden_method, graph_key=graph_key,
                                cluster_prefix=cluster_prefix, random_seed=random_seed,
                                overwrite=overwrite, inplace=inplace)

    @single_threaded
    def rerun_subclustering(self, *, groupby, groups, counts_source, resolutions, n_top_genes,
                            n_comps, n_neighbors, output_prefix='subcluster', target_sum=10000.0,
                            scale=False, allow_dense=False, max_dense_bytes=20_000_000_000,
                            integration_method='none', batch_column=None, harmony_n_clusters=None,
                            min_dist=0.5, spread=1.0, random_seed=42, hvg_route='scanpy'):
        """Reprocess the selected cells; returns the selected cells only.

        Parameters
        ----------
        groupby : required
            Existing obs column holding group labels.
        groups : required
            Nonempty sequence of unique labels that all occur in ``groupby``; at least four cells
            must be selected.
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
            Dense-memory limit in bytes forwarded to ``scale_data`` (used only when
            ``scale=True``).
        integration_method : default 'none'
            ``'none'`` or ``'harmony'`` (run ``run_harmony`` on the subset PCA).
        batch_column : default None
            Obs column with at least two batches among selected cells; required for, and only
            allowed with, ``'harmony'``.
        harmony_n_clusters : default None
            ``n_clusters`` forwarded to ``run_harmony``; only allowed with ``'harmony'``.
        min_dist : default 0.5
            UMAP ``min_dist``.
        spread : default 1.0
            UMAP ``spread``.
        random_seed : default 42
            Integer seed in [0, 2**32-1] shared by PCA, Harmony, graph, clustering and UMAP.
        hvg_route : default 'scanpy'
            ``'scanpy'`` (log-normalised dispersion) or ``'seurat'`` (Seurat ``vst`` on subset raw
            counts; requires scikit-misc, no fallback).

        Returns
        -------
        sctidy_object with the selected cells only.

        Examples
        --------
        >>> sub = obj.rerun_subclustering(groupby='celltype', groups=['T cell'], counts_source='layer:counts', resolutions=[0.3, 0.5], n_top_genes=2000, n_comps=30, n_neighbors=15)
        """
        from sctidy.sc_subcluster import rerun_subclustering
        return rerun_subclustering(
            self, groupby=groupby, groups=groups, counts_source=counts_source,
            resolutions=resolutions, n_top_genes=n_top_genes, n_comps=n_comps,
            n_neighbors=n_neighbors, output_prefix=output_prefix, target_sum=target_sum,
            scale=scale, allow_dense=allow_dense, max_dense_bytes=max_dense_bytes,
            integration_method=integration_method, batch_column=batch_column,
            harmony_n_clusters=harmony_n_clusters, min_dist=min_dist, spread=spread,
            random_seed=random_seed, hvg_route=hvg_route)

    @single_threaded
    def run_harmony(self, *, batch_column, reduction='pca', key_added='X_pca_harmony',
                   random_seed=0, theta=None, lamb=None, sigma=0.1, n_clusters=None,
                   max_iter_harmony=10, max_iter_kmeans=20, epsilon_harmony=None,
                   epsilon_cluster=1e-5, backend='harmonypy', overwrite=False, inplace=False):
        """Delegate explicit embedding integration; see sc_integration.run_harmony.

        Parameters
        ----------
        batch_column : required
            Existing obs column with at least two batches of finite numbers or nonempty strings (no
            missing, bool or mixed values).
        reduction : default 'pca'
            Lowercase reduction name of the input embedding (e.g. ``'pca'`` reads
            ``obsm['X_pca']``).
        key_added : default 'X_pca_harmony'
            Exact output obsm key (no ``X_`` prefix added); nonblank, no whitespace or slash; must
            not be the source or another protected representation.
        random_seed : default 0
            Integer seed in [0, 2**32-1] (``harmonypy``) or [0, 2**31-1] (``harmony_r``).
        theta : default None
            Scalar diversity penalty (0 or positive); ``None`` keeps the backend default.
        lamb : default None
            Scalar positive ridge penalty; ``None`` keeps the backend default (1 in harmonypy;
            automatic lambda in ``harmony_r``).
        sigma : default 0.1
            Positive soft-clustering width.
        n_clusters : default None
            Number of clusters in [2, n_obs]; ``None`` uses ``min(round(n_obs/30), 100)`` and
            raises if that is below 2.
        max_iter_harmony : default 10
            Positive integer maximum Harmony iterations.
        max_iter_kmeans : default 20
            Positive integer maximum clustering iterations per round.
        epsilon_harmony : default None
            Positive Harmony convergence tolerance; ``None`` gives 1e-4 (``harmonypy``) or 1e-2
            (``harmony_r``).
        epsilon_cluster : default 1e-05
            Positive clustering convergence tolerance.
        backend : default 'harmonypy'
            ``'harmonypy'`` or ``'harmony_r'``.
        overwrite : default False
            Allow replacing an existing ``obsm[key_added]``.
        inplace : default False
            Modify and return ``data`` instead of an independent copy.

        Returns
        -------
        Object of the input type with the corrected embedding in ``obsm[key_added]`` and the
        configuration (including convergence status) in
        ``uns['sctidy']['integration']['run_harmony']``.

        Examples
        --------
        >>> obj = obj.run_harmony(batch_column='sample', reduction='pca')
        """
        from sctidy.sc_integration import run_harmony
        return run_harmony(self, batch_column=batch_column, reduction=reduction,
                           key_added=key_added, random_seed=random_seed, theta=theta,
                           lamb=lamb, sigma=sigma, n_clusters=n_clusters,
                           max_iter_harmony=max_iter_harmony, max_iter_kmeans=max_iter_kmeans,
                           epsilon_harmony=epsilon_harmony, epsilon_cluster=epsilon_cluster,
                           backend=backend, overwrite=overwrite, inplace=inplace)

    @single_threaded
    def run_seurat_integration(self, *, source, batch_column, method='cca', reduction='pca',
                        features=None, dims=30, k_anchor=5, k_score=30, k_filter=None,
                        max_features=200, l2_norm=True, dims_to_integrate=None, k_weight=100,
                        sd_weight=1., reference=None, sample_tree=None, preserve_order=False,
                        weight_reduction=None, normalization_method='LogNormalize',
                        nn_method='exact', key_added=None, overwrite=False, inplace=False,
                        max_dense_bytes=4294967296, scale_source=None):
        """Delegate Seurat 6.0.1 CCA/RPCA integration; see sc_seurat_integration.run_seurat_integration.

        Parameters
        ----------
        source : required
            Explicit nonnegative LogNormalize expression (Seurat ``data`` layer, e.g.
            ``'layer:lognorm'``), never counts.
        batch_column : required
            Existing obs column whose values define the batches (Seurat layers from ``split``).
        method : default 'cca'
            ``'cca'`` (CCAIntegration) or ``'rpca'`` (RPCAIntegration).
        reduction : default 'pca'
            Lowercase reduction name of the embedding to integrate (Seurat ``orig.reduction``).
        features : default None
            Explicit unique ordered feature sequence present in ``source``; ``None`` uses bool
            ``var['highly_variable']`` in var order.
        dims : default 30
            Positive integer; dimensions ``1:dims`` are used for anchor finding. Every batch needs
            more than ``dims`` cells.
        k_anchor : default 5
            Positive integer (Seurat ``k.anchor``); ``max(k_anchor, k_score) + 1`` must not exceed
            the smallest batch.
        k_score : default 30
            Positive integer (Seurat ``k.score``).
        k_filter : default None
            Positive integer (Seurat ``k.filter``) or ``None`` for disabled (Seurat ``NA``); must
            be ``None`` for ``'rpca'``.
        max_features : default 200
            Positive integer (Seurat ``max.features``), used when filtering anchors.
        l2_norm : default True
            Bool (Seurat ``l2.norm``); L2-normalise the anchor space.
        dims_to_integrate : default None
            ``None`` (all embedding columns) or unique 1-based column indices; indices beyond the
            width reset to all columns with a warning.
        k_weight : default 100
            Positive integer (Seurat ``k.weight``), at most the smallest batch size.
        sd_weight : default 1.0
            Positive real (Seurat ``sd.weight``).
        reference : default None
            ``None`` (all batches) or a sequence of existing batch labels; only pairs including a
            reference batch are searched.
        sample_tree : default None
            Optional R merge matrix whose negative entries are 1-based batch positions; ``None``
            builds it from anchor similarity with R ``hclust``.
        preserve_order : default False
            Bool (Seurat ``preserve.order``); if False, merge pairs are swapped by size.
        weight_reduction : default None
            Only ``None`` (Seurat default) is implemented.
        normalization_method : default 'LogNormalize'
            Only ``'LogNormalize'`` is accepted; ``'SCT'`` raises.
        nn_method : default 'exact'
            Only ``'exact'`` is accepted (Annoy is not ported).
        key_added : default None
            Output obsm key; ``None`` gives ``X_integrated_cca`` or ``X_integrated_rpca``.
            Nonblank, no whitespace or slash.
        overwrite : default False
            Allow replacing an existing ``obsm[key_added]``.
        inplace : default False
            Modify and return ``data`` instead of an independent copy.
        max_dense_bytes : default 4294967296
            Positive integer memory budget checked before dense matrices are materialised.
        scale_source : default None
            ``None`` recomputes scale.data from ``source`` (no regression). For ``method='cca'`` an
            explicit source (``'X'``, ``'raw'`` or ``'layer:<key>'``, e.g. ``'layer:scaled'``)
            holding the Seurat scale.data values, possibly regressed, for every ``features`` entry;
            values must be finite. Must be ``None`` for ``'rpca'`` (Seurat 6.0.1 RPCAIntegration
            rescales each batch without regression).

        Returns
        -------
        Object of the input type with the integrated embedding in ``obsm[key_added]`` (width of the
        used ``dims_to_integrate``) and a record under
        ``uns['sctidy']['integration']['run_seurat_integration'][key_added]`` (method id, effective
        parameters, batch order and sizes, sample tree, anchor counts).

        Examples
        --------
        >>> obj = obj.run_seurat_integration(source='layer:lognorm', batch_column='sample', method='rpca', dims=30)
        """
        from sctidy.sc_seurat_integration import run_seurat_integration
        return run_seurat_integration(
            self, source=source, batch_column=batch_column, method=method, reduction=reduction,
            features=features, dims=dims, k_anchor=k_anchor, k_score=k_score, k_filter=k_filter,
            max_features=max_features, l2_norm=l2_norm, dims_to_integrate=dims_to_integrate,
            k_weight=k_weight, sd_weight=sd_weight, reference=reference, sample_tree=sample_tree,
            preserve_order=preserve_order, weight_reduction=weight_reduction,
            normalization_method=normalization_method, nn_method=nn_method, key_added=key_added,
            overwrite=overwrite, inplace=inplace, max_dense_bytes=max_dense_bytes,
            scale_source=scale_source)

    @single_threaded
    def run_sctransform(self, *, source, library_column=None, n_cells=5000, n_genes=2000, min_cells=5,
                    variable_features_n=3000, variable_features_rv_th=1.3, clip_range=None,
                    do_correct_umi=True, do_center=True, do_scale=False, vars_to_regress=None,
                    conserve_memory=False, residual_features=None, return_only_var_genes=True,
                    random_seed=1448145, key_added='sct', max_dense_bytes=4294967296,
                    chunk_size=None, inplace=False, overwrite=False):
        """Delegate Seurat 6.0.1 SCTransform(vst.flavor="v2"); see sc_sctransform.run_sctransform.

        Parameters
        ----------
        source : required
            Counts source (``'X'``, ``'raw'`` or ``'layer:<key>'``) whose feature axis exactly
            matches main ``var``; cannot be an output layer of the same key.
        library_column : default None
            Optional complete obs column; it must contain exactly one library (multi-layer
            SCTransform is not ported).
        n_cells : default 5000
            Integer >= 1: number of cells sampled for step-1 model fitting (``min(n_cells,
            n_cells)``).
        n_genes : default 2000
            Integer >= 1: number of genes sampled for step-1 fitting, or ``None`` for no gene
            subsampling.
        min_cells : default 5
            Integer >= 1: genes detected in fewer cells are not modelled (NaN attributes, zero
            corrected counts).
        variable_features_n : default 3000
            Integer >= 1: number of variable features by residual variance, or ``None`` to select
            by ``variable_features_rv_th``.
        variable_features_rv_th : default 1.3
            Finite residual-variance threshold used when ``variable_features_n=None``.
        clip_range : default None
            Two real bounds for clipping the scale.data residuals; ``None`` uses ``+/- sqrt(n_cells
            / 30)`` (statistics always use ``+/- sqrt(n_cells)``).
        do_correct_umi : default True
            Bool. ``True`` writes corrected counts; ``False`` stores the input counts in
            ``<key>_counts`` (only with ``return_only_var_genes=True``).
        do_center : default True
            Must be ``True``; ``False`` is not reproduced and raises.
        do_scale : default False
            Must be ``False``; ``True`` is not reproduced and raises.
        vars_to_regress : default None
            Must be ``None``; regression is not reproduced.
        conserve_memory : default False
            Must be ``False``; memory is bounded instead by ``max_dense_bytes`` and chunking.
        residual_features : default None
            Must be ``None``; not reproduced.
        return_only_var_genes : default True
            Bool. ``True`` stores scale.data for the variable features only; ``False`` for all
            modelled genes.
        random_seed : default 1448145
            Integer in [0, 2**31): R ``set.seed`` value for step-1 cell and gene sampling.
        key_added : default 'sct'
            Nonblank prefix without whitespace or ``/`` for the output names.
        max_dense_bytes : default 4294967296
            Positive integer limit on dense allocations (scale.data output plus one gene chunk);
            exceeding it raises.
        chunk_size : default None
            Positive integer number of genes per output chunk, or ``None`` to derive it from
            ``max_dense_bytes``. Results do not depend on it.
        inplace : default False
            Bool. ``True`` writes into the input and returns it.
        overwrite : default False
            Bool. Required if any output layer, obsm entry, var column or record for ``key_added``
            exists.

        Returns
        -------
        Same type as ``data`` with the SCT layers, ``obsm['<key>_scale_data']``, ``var`` columns
        and record.

        Examples
        --------
        >>> obj = obj.run_sctransform(source='layer:counts', variable_features_n=3000)
        """
        from sctidy.sc_sctransform import run_sctransform
        return run_sctransform(
            self, source=source, library_column=library_column, n_cells=n_cells, n_genes=n_genes,
            min_cells=min_cells, variable_features_n=variable_features_n,
            variable_features_rv_th=variable_features_rv_th, clip_range=clip_range,
            do_correct_umi=do_correct_umi, do_center=do_center, do_scale=do_scale,
            vars_to_regress=vars_to_regress, conserve_memory=conserve_memory,
            residual_features=residual_features, return_only_var_genes=return_only_var_genes,
            random_seed=random_seed, key_added=key_added, max_dense_bytes=max_dense_bytes,
            chunk_size=chunk_size, inplace=inplace, overwrite=overwrite)

    @single_threaded
    def prepare_velocity_input(self, velocity_data, *, source, spliced_source,
                             unspliced_source, obs_ids=None, feature_ids=None,
                             barcode_map=None, cell_policy='exact', gene_policy='exact',
                             overwrite=False, inplace=False):
        """Attach aligned counts on a copy; no velocity inference or saving.

        Parameters
        ----------
        velocity_data : required
            Donor AnnData or ``sctidy_object`` holding the splice counts.
        source : required
            Target count matrix copied to X: ``'X'`` or ``'layer:<key>'`` (``raw`` unsupported).
        spliced_source : required
            Donor spliced counts: ``'X'`` or ``'layer:<key>'``.
        unspliced_source : required
            Donor unspliced counts: ``'X'`` or ``'layer:<key>'``.
        obs_ids : default None
            Optional target cell IDs to keep; ``None`` uses all target cells.
        feature_ids : default None
            Optional target feature IDs to keep; ``None`` uses all target features.
        barcode_map : default None
            Plain dict mapping donor cell IDs to target cell IDs; unmapped donor IDs are used
            unchanged.
        cell_policy : default 'exact'
            ``'exact'`` (every requested target cell must exist in the donor) or ``'intersection'``
            (drop unmatched cells).
        gene_policy : default 'exact'
            ``'exact'`` or ``'intersection'``, as for cells.
        overwrite : default False
            Bool; allow replacing existing ``spliced``/``unspliced`` layers and the preparation
            record.
        inplace : default False
            Must be ``False``; ``True`` raises an error.

        Returns
        -------
        AnnData (or ``sctidy_object`` when ``data`` is one) with aligned cells/features, counts in
        X, ``spliced``/``unspliced`` layers, and a record (alignment counts, cell/feature support,
        barcode mapping, inherited-status table) in
        ``uns['sctidy']['analyses']['prepare_velocity_input']``.

        Examples
        --------
        >>> obj = obj.prepare_velocity_input(velocity_adata, source='layer:counts', spliced_source='layer:spliced', unspliced_source='layer:unspliced', cell_policy='intersection')
        """
        from sctidy.velocity_analysis import prepare_velocity_input
        return prepare_velocity_input(
            self, velocity_data, source=source, spliced_source=spliced_source,
            unspliced_source=unspliced_source, obs_ids=obs_ids, feature_ids=feature_ids,
            barcode_map=barcode_map, cell_policy=cell_policy, gene_policy=gene_policy,
            overwrite=overwrite, inplace=inplace)

    @single_threaded
    def add_velocity_layers_from_loom(self, loom_files, *, sample_column='sample_id',
                                  gene_attribute='Gene', var_column=None,
                                  layers=('spliced', 'unspliced'),
                                  min_cell_fraction=0.9, overwrite=False):
        """Add spliced/unspliced (optionally ambiguous) count layers from existing velocyto loom files.

        Parameters
        ----------
        loom_files : required
            One loom path (all cells from one sample), or a mapping ``sample -> loom path`` whose
            keys are values of ``obs[sample_column]`` (e.g. from ``find_loom_paths``).
        sample_column : default 'sample_id'
            Obs column naming the sample of each cell; used with a mapping of looms.
        gene_attribute : default 'Gene'
            ``'Gene'`` (symbols) or ``'Accession'`` (Ensembl IDs without version).
        var_column : default None
            Var column with the gene names or IDs to match; ``None`` uses ``var_names``.
        layers : default ('spliced', 'unspliced')
            Loom layers to add; must contain ``spliced`` and ``unspliced``; add ``'ambiguous'`` if
            needed.
        min_cell_fraction : default 0.9
            Error when fewer than this fraction of a sample's cells is found in its loom.
        overwrite : default False
            Bool; allow replacing existing splice layers.

        Returns
        -------
        ``sctidy_object`` with integer sparse ``spliced``/``unspliced`` (and ``ambiguous`` if
        requested) layers and a record in ``uns['sctidy']['analyses']['velocity_loom']``; X,
        embeddings and graphs are unchanged.

        Examples
        --------
        >>> obj = obj.add_velocity_layers_from_loom({'S1': 'velocyto/S1.loom', 'S2': 'velocyto/S2.loom'})
        """
        from sctidy.velocity_loom import add_velocity_layers_from_loom
        return add_velocity_layers_from_loom(
            self, loom_files, sample_column=sample_column, gene_attribute=gene_attribute,
            var_column=var_column, layers=layers, min_cell_fraction=min_cell_fraction,
            overwrite=overwrite)

    @single_threaded
    def run_velocity(self, *, method='scvelo', n_jobs=1, random_seed=42,
                    min_shared_counts=20, n_top_genes=2000, n_pcs=30, n_neighbors=30,
                    dynamical=False, counts_source='layer:counts', velocity_data=None,
                    spliced_source=None, unspliced_source=None, barcode_map=None,
                    cell_policy='exact', gene_policy='exact', add_metrics=True,
                    overwrite=False, inplace=False):
        """Delegate copy-only stochastic velocity; inplace=True is always rejected; only ``n_jobs=1`` is supported in this release.

        Parameters
        ----------
        method : default 'scvelo'
            Only ``'scvelo'`` (stochastic) is supported; other values raise
            ``NotImplementedError``.
        n_jobs : default 1
            Only ``1`` is supported in this release.
        random_seed : default 42
            Integer in [0, 2**32 - 1] for NumPy/Python RNG, PCA and neighbors.
        min_shared_counts : default 20
            Integer >= 0 passed to scVelo ``filter_and_normalize``.
        n_top_genes : default 2000
            Integer >= 2 number of Seurat-flavor HVGs (must not exceed genes left after filtering);
            ``None`` skips HVG selection.
        n_pcs : default 30
            Number of principal components; must be smaller than retained cells and genes.
        n_neighbors : default 30
            Neighbor count (integer >= 2, smaller than the number of cells) for neighbors and
            moments.
        dynamical : default False
            Only ``False``; ``True`` raises ``NotImplementedError``.
        counts_source : default 'layer:counts'
            ``'X'`` or ``'layer:<key>'`` holding raw integer counts written (filtered, normalized,
            log1p) to output X; cannot be a spliced/unspliced or model output layer.
        velocity_data : default None
            Optional donor AnnData or ``sctidy_object`` with the splice counts; when given,
            ``prepare_velocity_input`` runs first. ``None`` expects ``spliced``/``unspliced``
            layers in ``data``.
        spliced_source : default None
            Donor spliced counts (``'X'`` or ``'layer:<key>'``); required with ``velocity_data``,
            otherwise must be ``None``.
        unspliced_source : default None
            Donor unspliced counts (``'X'`` or ``'layer:<key>'``); required with ``velocity_data``,
            otherwise must be ``None``.
        barcode_map : default None
            Passed to ``prepare_velocity_input``; only with ``velocity_data``.
        cell_policy : default 'exact'
            Passed to ``prepare_velocity_input`` (``'exact'`` or ``'intersection'``); only with
            ``velocity_data``.
        gene_policy : default 'exact'
            Passed to ``prepare_velocity_input`` (``'exact'`` or ``'intersection'``); only with
            ``velocity_data``.
        add_metrics : default True
            Bool; compute ``velocity_confidence`` (with ``velocity_length``,
            ``velocity_confidence_transition``) and ``velocity_pseudotime`` (with ``root_cells``,
            ``end_points``) in ``obs``.
        overwrite : default False
            Bool; allow replacing existing velocity, PCA, neighbors, HVG and related output
            namespaces.
        inplace : default False
            Must be ``False``; ``True`` raises an error (copy-only).

        Returns
        -------
        AnnData (or ``sctidy_object``) restricted to the retained genes, with log1p X, layers
        ``Ms``, ``Mu``, ``velocity``, ``variance_velocity``, normalized ``spliced``/``unspliced``
        and raw ``spliced_counts``/``unspliced_counts``, ``obsm['X_pca']``, neighbors graphs,
        ``uns['velocity_graph']``, the ``add_metrics`` columns in ``obs``, and a record in
        ``uns['sctidy']['analyses']['velocity']``.

        Examples
        --------
        >>> obj = obj.run_velocity(counts_source='layer:counts', n_top_genes=2000)
        """
        from sctidy.velocity_analysis import run_velocity
        return run_velocity(self, method=method, n_jobs=n_jobs, random_seed=random_seed,
            min_shared_counts=min_shared_counts, n_top_genes=n_top_genes, n_pcs=n_pcs,
            n_neighbors=n_neighbors, dynamical=dynamical, counts_source=counts_source,
            velocity_data=velocity_data, spliced_source=spliced_source,
            unspliced_source=unspliced_source, barcode_map=barcode_map, cell_policy=cell_policy,
            gene_policy=gene_policy, add_metrics=add_metrics, overwrite=overwrite, inplace=inplace)

    @single_threaded
    def plot_rna_velocity(self, *, color, plot='stream', reduction='umap', smooth=0.8, min_mass=1.0):
        """Read-only scVelo plot(s) on a detached copy; see velocity_analysis.

        Parameters
        ----------
        color : required
            ``obs`` column name, or list/tuple of unique column names (one figure each).
        plot : default 'stream'
            ``'stream'``, ``'grid'``, ``'embedding'`` (scVelo arrows) or ``'umap'`` (plain Scanpy
            embedding).
        reduction : default 'umap'
            Reduction name of the embedding (``obsm['X_<reduction>']``).
        smooth : default 0.8
            Nonnegative smoothing passed to scVelo stream/grid plots.
        min_mass : default 1.0
            Nonnegative minimum mass passed to scVelo stream/grid plots.

        Returns
        -------
        Matplotlib Axes for a single colour name, or dict colour -> Axes for a list/tuple.

        Examples
        --------
        >>> ax = obj.plot_rna_velocity(color='celltype', plot='stream')
        """
        from sctidy.velocity_analysis import plot_rna_velocity
        return plot_rna_velocity(self, color=color, plot=plot, reduction=reduction, smooth=smooth,
            min_mass=min_mass)

    @single_threaded
    def plot_velocity_result(self, *, method, annotation_column, smooth=0.8, min_mass=1.0,
                           time_cmap='coolwarm'):
        """Read-only method-specific velocity panels; see velocity_analysis.

        Parameters
        ----------
        method : required
            ``'scvelo'`` or ``'velovi'`` (case-insensitive); ``'unitvelo'`` raises an error
            (backend removed).
        annotation_column : required
            ``obs`` column used for the annotation panel and the stream plot colour.
        smooth : default 0.8
            Nonnegative smoothing passed to the stream plot.
        min_mass : default 1.0
            Nonnegative minimum mass passed to the stream plot.
        time_cmap : default 'coolwarm'
            Matplotlib colormap name or ``Colormap`` for the continuous panels.

        Returns
        -------
        dict with ``embedding`` (Matplotlib Figure, 10 x 8 inches) and ``stream`` (Axes, 8 x 8
        inches).

        Examples
        --------
        >>> figs = obj.plot_velocity_result(method='scvelo', annotation_column='celltype')
        """
        from sctidy.velocity_analysis import plot_velocity_result
        return plot_velocity_result(self, method=method, annotation_column=annotation_column,
            smooth=smooth, min_mass=min_mass, time_cmap=time_cmap)

    @single_threaded
    def run_cellrank_transition(self, *, expression_source='layer:Ms', velocity_source='layer:velocity',
                              neighbors_key='neighbors', backward=False, n_jobs=1, random_seed=42,
                              transition_key='cellrank_transition', overwrite=False, inplace=False):
        """Delegate deterministic CPU transition calculation on a copy; only ``n_jobs=1`` is supported in this release.

        Parameters
        ----------
        expression_source : default 'layer:Ms'
            ``'layer:<key>'`` with nonnegative finite expression moments aligned to the object.
        velocity_source : default 'layer:velocity'
            ``'layer:<key>'`` with finite velocities aligned to the object.
        neighbors_key : default 'neighbors'
            ``uns`` key of neighbors metadata whose ``connectivities_key``/``distances_key``
            resolve to existing ``obsp`` graphs.
        backward : default False
            Bool; compute the backward kernel.
        n_jobs : default 1
            Only ``1`` is supported in this release.
        random_seed : default 42
            Integer in [0, 2**32 - 1] used only to scope RNG state; the kernel has no Monte Carlo
            sampling.
        transition_key : default 'cellrank_transition'
            ``obsp`` key for the transition matrix; nonblank, no slash, must differ from the input
            graph keys.
        overwrite : default False
            Bool; allow replacing an existing transition output and record.
        inplace : default False
            Must be ``False``; ``True`` raises an error (copy-only).

        Returns
        -------
        AnnData (or ``sctidy_object``) with ``obsp[transition_key]`` (CSR) and a record in
        ``uns['sctidy']['analyses']['cellrank_transition']``.

        Examples
        --------
        >>> obj = obj.run_cellrank_transition()
        """
        from sctidy.cellrank_analysis import run_cellrank_transition
        return run_cellrank_transition(self, expression_source=expression_source,
            velocity_source=velocity_source, neighbors_key=neighbors_key, backward=backward,
            n_jobs=n_jobs, random_seed=random_seed, transition_key=transition_key,
            overwrite=overwrite, inplace=inplace)

    @single_threaded
    def run_cellrank_fate(self, *, terminal_states, transition_key='cellrank_transition',
                       n_jobs=1, overwrite=False, inplace=False):
        """Delegate direct absorption probabilities for user-specified terminal barcodes; only ``n_jobs=1`` is supported in this release.

        Parameters
        ----------
        terminal_states : required
            Nonempty dict of state name (nonblank, no slash) -> nonempty sequence of barcodes; sets
            must be unique and disjoint.
        transition_key : default 'cellrank_transition'
            ``obsp`` key of a row-stochastic transition matrix.
        n_jobs : default 1
            Only ``1`` is supported in this release.
        overwrite : default False
            Bool; allow replacing an existing fate output and record.
        inplace : default False
            Must be ``False``; ``True`` raises an error (copy-only).

        Returns
        -------
        AnnData (or ``sctidy_object``) with ``obsm['cellrank_fate_probabilities']`` (DataFrame,
        cells x terminal states in input order) and a record in
        ``uns['sctidy']['analyses']['cellrank_fate']`` (including the terminal-state barcode
        table).

        Examples
        --------
        >>> plasma_cells = obj.meta.index[obj.meta['celltype'] == 'Plasma cell'].tolist()
        >>> obj = obj.run_cellrank_fate(terminal_states={'Plasma': plasma_cells})
        """
        from sctidy.cellrank_analysis import run_cellrank_fate
        return run_cellrank_fate(self, terminal_states=terminal_states,
            transition_key=transition_key, n_jobs=n_jobs, overwrite=overwrite, inplace=inplace)

    @single_threaded
    def plot_cellrank_result(self):
        """Read-only terminal-state and fate-probability figures; see cellrank_analysis.

        Returns
        -------
        dict with ``terminal_states`` and ``fate_probabilities`` (Matplotlib Figures).

        Examples
        --------
        >>> figs = obj.plot_cellrank_result()
        """
        from sctidy.cellrank_analysis import plot_cellrank_result
        return plot_cellrank_result(self)

    @single_threaded
    def annotate_sc_features(self, *, species=DEFAULT_SPECIES, from_type='auto', strip_ensembl_version=True,
                           qc_feature_sets=None, overwrite=False, inplace=False):
        """Maps original feature IDs to gene symbols and derives mitochondrial, ribosomal and
        haemoglobin QC flags from symbol rules (regex for mt/ribo, a fixed symbol list for hb) or
        from explicit feature sets. Expression, IDs and raw annotation are untouched; ambiguous
        mappings give no symbol and a combined label. Lazy or backed arrays are rejected.

        Method form of ``sctidy.sc_features.annotate_sc_features`` applied to this object.

        Parameters
        ----------
        species : default DEFAULT_SPECIES
            ``'human'`` or ``'mouse'``; when omitted, defaults to human and warns if features look
            mouse-like.
        from_type : default 'auto'
            Input ID type: ``'auto'``, ``'ENSEMBL'``, ``'ENTREZID'`` or ``'SYMBOL'``.
        strip_ensembl_version : default True
            Bool; look up Ensembl IDs without their ``.N`` version suffix (``ENSG00000129824.16``
            -> ``ENSG00000129824``); the original IDs are kept. ``False`` only for exact versioned
            lookup.
        qc_feature_sets : default None
            Optional dict with keys among ``'mt'``, ``'ribo'``, ``'hb'``, each a sequence of
            existing feature IDs that replaces the symbol rule for that flag.
        overwrite : default False
            Allow replacing existing annotation columns and record.
        inplace : default False
            Modify and return ``data`` instead of a copy.

        Returns
        -------
        Object of the input type with var columns ``gene_symbol`` (categorical, NA when unmapped or
        ambiguous), ``gene_label``, and float flags ``qc_mt``, ``qc_ribo``, ``qc_hb`` (NaN when no
        symbol), plus a record in ``uns['sctidy']['feature_annotation']``.

        Examples
        --------
        >>> obj = obj.annotate_sc_features(species='human', from_type='SYMBOL')
        """
        from sctidy.sc_features import annotate_sc_features
        return annotate_sc_features(
            self, species=species, from_type=from_type,
            strip_ensembl_version=strip_ensembl_version,
            qc_feature_sets=qc_feature_sets, overwrite=overwrite, inplace=inplace,
        )

    @single_threaded
    def calculate_qc(self, *, source, overwrite=False, inplace=False):
        """Writes eight per-cell obs columns: ``nCount_<assay>``, ``nFeature_<assay>``, ``pct_mt``,
        ``pct_rb``, ``pct_hb`` and ``pct_mt_unknown``/``pct_rb_unknown``/``pct_hb_unknown``
        (``<assay>`` is ``Spatial`` when ``uns['sctidy']['assay'] == 'Spatial'``, else ``RNA``).
        Percentages are on a 0-100 scale and use the ``qc_mt``/``qc_ribo``/``qc_hb`` feature flags
        of the source feature axis (written by ``annotate_sc_features``); with partially unknown
        flags the confirmed percentage is a lower bound, and zero-total cells get NaN. The QC
        configuration is stored in ``uns['sctidy']['qc']``. Bulk objects are rejected.

        Method form of ``sctidy.sc_qc.calculate_qc`` applied to this object.

        Parameters
        ----------
        source : required
            Counts source: ``'X'``, ``'raw'`` or ``'layer:<key>'``. Must hold finite nonnegative
            integers; a source registered as non-counts is rejected, and an unregistered (unknown
            provenance) source triggers a ``UserWarning``. ``raw`` may have its own feature axis
            and its own flag columns.
        overwrite : default False
            Python bool. Must be ``True`` when any output column or an existing
            ``uns['sctidy']['qc']`` record is present.
        inplace : default False
            Python bool. ``False`` returns an independent copy; ``True`` writes into the input and
            returns it (views are rejected).

        Returns
        -------
        Same type as ``data`` (``AnnData`` or ``sctidy_object``) with the QC columns and record
        added.

        Examples
        --------
        >>> obj = obj.calculate_qc(source='layer:counts')
        """
        from sctidy.sc_qc import calculate_qc
        return calculate_qc(self, source=source, overwrite=overwrite, inplace=inplace)

    @single_threaded
    def calculate_gene_qc(self, *, source, overwrite=False, inplace=False):
        """Writes per-feature detection and count summaries to ``var`` without filtering features:
        ``gene_qc_n_cells_detected``, ``gene_qc_pct_cells_detected`` (0-100),
        ``gene_qc_total_counts`` and ``gene_qc_mean_counts``. Zero-total features get valid zeros.
        The configuration is stored in ``uns['sctidy']['gene_qc']``.

        Method form of ``sctidy.sc_qc.calculate_gene_qc`` applied to this object.

        Parameters
        ----------
        source : required
            Counts source: ``'X'``, ``'raw'`` or ``'layer:<key>'``. Its feature axis must exactly
            match the main ``var`` axis (a differently indexed ``raw`` is rejected). Non-counts
            registrations are rejected; unknown provenance warns.
        overwrite : default False
            Python bool. Must be ``True`` when any output column or an existing ``gene_qc`` record
            is present.
        inplace : default False
            Python bool. ``False`` returns an independent copy; ``True`` writes into the input and
            returns it (views are rejected).

        Returns
        -------
        Same type as ``data`` with the four ``gene_qc_*`` var columns and record added.

        Examples
        --------
        >>> obj = obj.calculate_gene_qc(source='layer:counts')
        """
        from sctidy.sc_qc import calculate_gene_qc
        return calculate_gene_qc(self, source=source, overwrite=overwrite, inplace=inplace)

    @single_threaded
    def calculate_qc_metrics(self, *, source, overwrite=False, inplace=False):
        """Runs ``calculate_qc`` and ``calculate_gene_qc`` on an isolated candidate and commits both
        results together, so a failure in either leaves the input unchanged. Counts are not changed
        and nothing is filtered.

        Method form of ``sctidy.sc_qc.calculate_qc_metrics`` applied to this object.

        Parameters
        ----------
        source : required
            Counts source: ``'X'``, ``'raw'`` or ``'layer:<key>'``; must satisfy the requirements
            of both ``calculate_qc`` and ``calculate_gene_qc`` (feature axis identical to main
            ``var``).
        overwrite : default False
            Python bool. Must be ``True`` if either the cell-level or gene-level outputs already
            exist.
        inplace : default False
            Python bool. ``True`` writes the obs/var columns and both records into the input and
            returns it.

        Returns
        -------
        Same type as ``data`` with both cell-level and gene-level QC outputs.

        Examples
        --------
        >>> obj = obj.calculate_qc_metrics(source='layer:counts')
        """
        from sctidy.sc_qc import calculate_qc_metrics
        return calculate_qc_metrics(self, source=source, overwrite=overwrite, inplace=inplace)

    @single_threaded
    def preview_qc(self, *, method='mad', thresholds=None, qc_columns=None,
                  batch_column=None, n_mads=4, directions=None, log_columns=None,
                  min_cells=3, missing='drop'):
        """Read-only preview that runs exactly the ``filter_qc`` decision engine with
        ``return_type='report'`` on existing obs metrics; no expression data is read and the input
        is not modified. Parameters have the same meaning as in ``sc_qc_filter.filter_qc``.

        Method form of ``sctidy.sc_qc.preview_qc`` applied to this object.

        Parameters
        ----------
        method : default 'mad'
            ``'mad'`` (per-batch median absolute deviation bounds) or ``'fixed'`` (explicit
            thresholds).
        thresholds : default None
            For ``method='fixed'``: nonempty dict ``{metric: (lower, upper)}`` with finite bounds
            or ``None`` for an open side (at least one bound). Must be ``None`` for ``'mad'``.
        qc_columns : default None
            For ``'mad'``: obs metric columns to evaluate. ``None`` uses ``nFeature_<assay>``,
            ``nCount_<assay>`` and ``pct_mt``. Must be ``None`` for ``'fixed'``.
        batch_column : default None
            Obs column whose values define batches for per-batch MAD bounds (nonmissing strings or
            numbers of one kind). ``None`` treats all cells as one batch.
        n_mads : default 4
            Finite positive number of scaled MADs (MAD x 1.4826) from the median.
        directions : default None
            For ``'mad'``: one of ``'both'``, ``'lower'``, ``'higher'``, either as a single string
            or as a dict covering exactly the selected metrics. ``None`` uses ``'both'`` for count
            metrics and ``'higher'`` for others.
        log_columns : default None
            For ``'mad'``: subset of metrics evaluated on the ``log10(x + 1)`` scale. ``None`` uses
            the count metrics among the selected ones.
        min_cells : default 3
            Integer >= 1: minimum number of non-missing values per batch and metric for MAD bounds;
            fewer raises an error.
        missing : default 'drop'
            Handling of missing metric values: ``'drop'`` (cell is removed), ``'keep'`` (cell kept
            unless it is an outlier on another metric) or ``'error'`` (raise).

        Returns
        -------
        ``dict`` report with keys ``config`` (settings and counts before/kept/removed),
        ``thresholds`` (DataFrame of per-batch, per-metric bounds on the evaluation and raw
        scales), ``cells`` (per-cell DataFrame with metric values, lower/upper/missing flags,
        ``keep``, ``is_outlier``, ``has_missing``, ``reasons``) and ``summary`` (per-batch
        before/kept/removed counts).

        Examples
        --------
        >>> qc_report = obj.preview_qc(method='mad', batch_column='sample', n_mads=4)
        """
        from sctidy.sc_qc import preview_qc
        return preview_qc(self, method=method, thresholds=thresholds, qc_columns=qc_columns,
            batch_column=batch_column, n_mads=n_mads, directions=directions,
            log_columns=log_columns, min_cells=min_cells, missing=missing)

    @single_threaded
    def filter_qc(self, *, method='mad', thresholds=None, qc_columns=None,
                 batch_column=None, n_mads=4, directions=None, log_columns=None,
                 min_cells=3, missing='drop', overwrite=False, inplace=False, return_type='object'):
        """Removes cells whose obs QC metrics fall outside fixed inclusive bounds or outside per-batch
        MAD bounds (median +/- ``n_mads`` x 1.4826 x MAD; cells strictly beyond the bound are
        outliers). QC metrics are not computed here. The audit (config, thresholds table, per-cell
        table and per-batch summary) is stored in ``uns['sctidy']['qc_filter']``. Existing graphs
        are only subset, not recomputed; a warning is issued when cells are removed and downstream
        results are inherited.

        Method form of ``sctidy.sc_qc_filter.filter_qc`` applied to this object.

        Parameters
        ----------
        method : default 'mad'
            ``'mad'`` (per-batch MAD outlier bounds) or ``'fixed'`` (explicit inclusive
            thresholds).
        thresholds : default None
            Required for ``'fixed'``: nonempty dict ``{metric: (lower, upper)}`` with finite real
            bounds, ``None`` for an open side, at least one bound, and ``lower <= upper``. Must be
            ``None`` for ``'mad'``.
        qc_columns : default None
            For ``'mad'``: unique obs metric columns to evaluate (real numeric, no inf). ``None``
            uses ``nFeature_<assay>``, ``nCount_<assay>`` and ``pct_mt``. Must be ``None`` for
            ``'fixed'`` (metrics come from ``thresholds``).
        batch_column : default None
            Obs column defining batches for per-batch bounds; values must be nonmissing and all
            strings or all numbers. ``None`` treats all cells as one batch.
        n_mads : default 4
            Finite positive real: number of scaled MADs from the median.
        directions : default None
            For ``'mad'``: ``'both'``, ``'lower'`` or ``'higher'``, given as one string for all
            metrics or as a dict covering exactly the selected metrics. ``None`` uses ``'both'``
            for ``nCount_*``/``nFeature_*`` and ``'higher'`` otherwise. Must be ``None`` for
            ``'fixed'``.
        log_columns : default None
            For ``'mad'``: subset of the selected metrics evaluated on the ``log10(x + 1)`` scale
            (values must be > -1). ``None`` uses the ``nCount_*``/``nFeature_*`` metrics among
            them; an empty sequence disables log scaling. Must be ``None`` for ``'fixed'``.
        min_cells : default 3
            Integer >= 1 (MAD only): minimum non-missing values per batch and metric; fewer raises
            an error.
        missing : default 'drop'
            Missing metric values: ``'drop'`` removes the cell, ``'keep'`` keeps it (unless it is
            an outlier on another metric), ``'error'`` raises.
        overwrite : default False
            Python bool. Must be ``True`` when a ``qc_filter`` record already exists.
        inplace : default False
            Python bool. ``True`` subsets the input (a wrapper's internal ``adata`` is replaced by
            the subset; a native AnnData is subset in place) and returns it. Not allowed with
            ``return_type='report'``.
        return_type : default 'object'
            ``'object'`` (filtered data), ``'report'`` (audit dict only; read-only) or ``'both'``.

        Returns
        -------
        For ``'object'``, the filtered ``AnnData``/``sctidy_object``. For ``'report'``, a ``dict``
        with keys ``config``, ``thresholds``, ``cells`` and ``summary``. For ``'both'``, a ``dict``
        with keys ``object`` and ``report``.

        Examples
        --------
        >>> obj = obj.filter_qc(method='fixed', thresholds={'nCount_RNA': (500, None), 'pct_mt': (None, 20)})
        """
        from sctidy.sc_qc_filter import filter_qc
        result = filter_qc(
            self, method=method, thresholds=thresholds, qc_columns=qc_columns,
            batch_column=batch_column, n_mads=n_mads, directions=directions,
            log_columns=log_columns, min_cells=min_cells, missing=missing,
            overwrite=overwrite, inplace=inplace, return_type=return_type,
        )
        return result

    @single_threaded
    def call_droplet_cells(self, *, raw_droplets, source, library_column,
                         lower=100, retain=float('inf'), null_model='multinomial',
                         n_iter=10000, random_seed=42, batch_size=256, test_ambient=False):
        """For each capture library, pools droplets with ``Total <= lower`` into an ambient profile
        (Simple Good-Turing), computes the multinomial log-likelihood of each tested droplet,
        derives Monte Carlo p-values ``(hits + 1) / (n_iter + 1)`` and applies BH within the
        library to droplets with ``Total > lower``. Retained droplets (``Total >= retain``) enter
        BH with p = 0 while keeping their reported p-value. Read-only.

        Method form of ``sctidy.sc_cell_calling.call_droplet_cells`` applied to this object.

        Parameters
        ----------
        raw_droplets : required
            Must be ``True``: declares that the input holds unfiltered droplet counts (this is not
            a request to read ``AnnData.raw``).
        source : required
            Counts source: ``'X'``, ``'raw'`` or ``'layer:<key>'``; finite nonnegative integers,
            per-droplet totals <= 2**31-1. A source registered as non-counts is rejected.
        library_column : required
            Obs column with complete nonblank string capture-library labels; each library is
            processed independently.
        lower : default 100
            Integer >= 1. Droplets with ``Total <= lower`` form the ambient pool and are excluded
            from testing and BH.
        retain : default float('inf')
            Number greater than ``lower``; droplets with ``Total >= retain`` are treated as cells
            in BH (p = 0). Infinity disables retention; there is no automatic knee detection.
        null_model : default 'multinomial'
            Only ``'multinomial'`` is supported.
        n_iter : default 10000
            Integer >= 1: number of Monte Carlo draws; the minimum p-value is ``1 / (n_iter + 1)``.
        random_seed : default 42
            Integer >= 0. Combined with a SHA-256 of each library label so each library's random
            stream is independent of the others.
        batch_size : default 256
            Integer >= 1: Monte Carlo draws per batch (further capped at 1,000,000 draw elements).
            Controls memory use.
        test_ambient : default False
            Python bool. ``True`` also tests positive droplets with ``Total <= lower`` for
            diagnostics; they are excluded from BH.

        Returns
        -------
        ``dict`` of DataFrames: ``statistics`` (per droplet: ``library``, ``Total``, ``Tested``,
        ``Retained``, ``log_prob``, ``p_value``, ``Limited``, ``fdr``; the last three are upstream
        EmptyDrops ``LogProb``/``PValue``/``FDR`` renamed), ``ambient`` (per library and feature:
        ``pooled_counts``, ``active``, ``probability``), ``support`` (per-library counts) and
        ``parameters`` (per-library settings and derived seed).

        Examples
        --------
        >>> droplets = obj.call_droplet_cells(raw_droplets=True, source='layer:counts', library_column='sample', lower=100)
        """
        from sctidy.sc_cell_calling import call_droplet_cells
        return call_droplet_cells(self, raw_droplets=raw_droplets, source=source,
            library_column=library_column, lower=lower, retain=retain,
            null_model=null_model, n_iter=n_iter, random_seed=random_seed,
            batch_size=batch_size, test_ambient=test_ambient)

    @single_threaded
    def run_scrublet(self, *, source, library_column, n_prin_comps=30,
                    n_neighbors=None, sim_doublet_ratio=2.0,
                    expected_doublet_rate=0.1, threshold=None, min_cells=30,
                    random_seed=42, overwrite=False, inplace=False):
        """Runs Scrublet separately for each capture library and writes ``obs['scrublet_score']`` and
        categorical ``obs['scrublet_class']`` (``singlet``/``doublet``); configuration, backend
        defaults, dependency versions, per-library summaries and per-cell records go to
        ``uns['sctidy']['scrublet']``. Zero-count cells and libraries below ``min_cells`` stay
        unassessed; if the automatic threshold fails, scores are kept with NA calls (no fallback
        threshold).

        Method form of ``sctidy.sc_doublets.run_scrublet`` applied to this object.

        Parameters
        ----------
        source : required
            Integer counts source: ``'X'``, ``'raw'`` or ``'layer:<key>'``. Non-counts
            registrations are rejected; unknown provenance warns.
        library_column : required
            Obs column with complete capture-library labels (all nonblank strings or all
            integer-like numbers); each library is scored independently. Sample/donor is not
            assumed to be a capture.
        n_prin_comps : default 30
            Integer >= 1: number of principal components passed to Scrublet.
        n_neighbors : default None
            Positive integer number of neighbours for the KNN graph, or ``None`` for Scrublet's
            default ``round(0.5 * sqrt(n_cells))``.
        sim_doublet_ratio : default 2.0
            Positive finite number of simulated doublets relative to observed cells.
        expected_doublet_rate : default 0.1
            Expected doublet rate strictly between 0 and 1 (a fixed prior, not estimated from
            library size), as a scalar or a mapping covering exactly the observed libraries.
        threshold : default None
            Score threshold in [0, 1] as a scalar or per-library mapping; ``None`` uses Scrublet's
            automatic threshold.
        min_cells : default 30
            Integer >= 1: minimum number of nonzero cells for a library to be scored (eligibility,
            not gene filtering).
        random_seed : default 42
            Integer in [0, 2**32-1]; a per-library seed is derived from it and the library label.
            The global NumPy random state is saved and restored.
        overwrite : default False
            Python bool. Must be ``True`` when Scrublet columns or the ``scrublet`` record already
            exist.
        inplace : default False
            Python bool. ``True`` writes into the input and returns it.

        Returns
        -------
        Same type as ``data`` with the Scrublet score/class columns and audit record.

        Examples
        --------
        >>> obj = obj.run_scrublet(source='layer:counts', library_column='sample', expected_doublet_rate=0.08)
        """
        from sctidy.sc_doublets import run_scrublet
        return run_scrublet(self, source=source, library_column=library_column,
            n_prin_comps=n_prin_comps, n_neighbors=n_neighbors,
            sim_doublet_ratio=sim_doublet_ratio,
            expected_doublet_rate=expected_doublet_rate, threshold=threshold,
            min_cells=min_cells, random_seed=random_seed, overwrite=overwrite, inplace=inplace)

    @single_threaded
    def run_scdblfinder(self, *, source, library_column, expected_doublet_rate=None,
                       cluster_column=None, n_features=1352, n_components=20,
                       n_artificial=None, n_iter=3, min_cells=30, random_seed=42,
                       n_jobs=1, overwrite=False, inplace=False):
        """Delegate to ``sc_doublets.run_scdblfinder``; only ``n_jobs=1`` is supported in this release.

        Parameters
        ----------
        source : required
            Integer counts source: ``'X'``, ``'raw'`` or ``'layer:<key>'``.
        library_column : required
            Obs column with complete capture-library labels (all strings or all integer-like).
        expected_doublet_rate : default None
            Rate strictly between 0 and 1, as a scalar or a mapping covering exactly the observed
            libraries. ``None`` uses the 10x heuristic ``0.008 * n_library_cells / 1000`` and
            warns; other chemistries require an explicit rate.
        cluster_column : default None
            Optional obs column of cluster labels; enables the scDblFinder cluster-based doublet
            simulation. ``None`` uses random-pair simulation.
        n_features : default 1352
            Integer >= 3: number of features selected for scoring (highest totals; per-cluster
            interleaving in cluster mode).
        n_components : default 20
            Integer >= 2: number of principal components (capped by the data size).
        n_artificial : default None
            Integer >= 10: number of artificial doublets. ``None`` uses ``min(25000, max(1500,
            ceil(0.8 * n_cells), 10 * n_clusters**2))`` (the cluster term only with
            ``cluster_column``).
        n_iter : default 3
            Integer >= 1: number of classifier training iterations.
        min_cells : default 30
            Integer >= 10: minimum number of nonzero cells for a library to be scored.
        random_seed : default 42
            Integer in [0, 2**32-1]; a per-library seed is derived from it and the library label
            (local generators only).
        n_jobs : default 1
            Only ``1`` is supported in this release.
        overwrite : default False
            Python bool. Must be ``True`` when scDblFinder columns or record already exist.
        inplace : default False
            Python bool. ``True`` writes into the input and returns it.

        Returns
        -------
        Same type as ``data`` with the scDblFinder score/class columns and audit record.

        Examples
        --------
        >>> obj = obj.run_scdblfinder(source='layer:counts', library_column='sample', expected_doublet_rate=0.08)
        """
        from sctidy.sc_doublets import run_scdblfinder
        return run_scdblfinder(self, source=source, library_column=library_column,
            expected_doublet_rate=expected_doublet_rate, cluster_column=cluster_column,
            n_features=n_features, n_components=n_components, n_artificial=n_artificial,
            n_iter=n_iter, min_cells=min_cells, random_seed=random_seed,
            n_jobs=n_jobs, overwrite=overwrite, inplace=inplace)

    @single_threaded
    def remove_doublets(self, *, method='auto', unassessed='keep', inplace=False):
        """Removes the cells called ``doublet`` by one backend's own recorded scoring, after
        re-verifying the obs scores and classes against the stored audit. The removal policy is
        recorded under the backend record's ``removal`` key; a warning notes that inherited graphs
        and representations are not recomputed.

        Method form of ``sctidy.sc_doublets.remove_doublets`` applied to this object.

        Parameters
        ----------
        method : default 'auto'
            ``'scrublet'``, ``'scdblfinder'`` or ``'auto'`` (uses the single record present; raises
            if both or neither exist).
        unassessed : default 'keep'
            Cells with NA class: ``'keep'``, ``'drop'`` or ``'error'`` (raise if any exist).
        inplace : default False
            Bool. ``True`` subsets the input (a wrapper's internal ``adata`` is replaced) and
            returns it.

        Returns
        -------
        Same type as ``data`` without the removed cells.

        Examples
        --------
        >>> obj = obj.remove_doublets(method='scrublet', unassessed='keep')
        """
        from sctidy.sc_doublets import remove_doublets
        return remove_doublets(self, method=method, unassessed=unassessed, inplace=inplace)

    @single_threaded
    def flag_sc_qc(self, *, method='mad', thresholds=None, qc_columns=None,
                 batch_column=None, n_mads=4, directions=None, log_columns=None,
                 min_cells=3, missing='error', review_metrics=None,
                 overwrite=False, inplace=False):
        """Marks each cell's QC status from existing obs metrics without subsetting. For each metric a
        categorical ``qc_flag_<metric>`` column (``ok``/``low``/``high``/``review``/``missing``) is
        written, plus ``qc_flag`` (non-review failure), ``qc_review`` (high value on a review
        metric; never removed here), ``qc_missing``, ``qc_flag_severity``
        (``pass``/``review``/``fail``) and ``qc_flag_reasons``. Bounds are computed as in
        ``filter_qc`` (fixed inclusive bounds or per-batch MAD with constant 1.4826); the record is
        stored in ``uns['sctidy']['qc_flags']``.

        Method form of ``sctidy.sc_qc_flags.flag_sc_qc`` applied to this object.

        Parameters
        ----------
        method : default 'mad'
            ``'mad'`` or ``'fixed'``.
        thresholds : default None
            For ``'fixed'``: nonempty dict ``{metric: (lower, upper)}`` (finite bounds or ``None``,
            at least one bound). Must be ``None`` for ``'mad'``.
        qc_columns : default None
            For ``'mad'``: obs metric columns. ``None`` uses ``nFeature_<assay>``,
            ``nCount_<assay>`` and ``pct_mt``. Must be ``None`` for ``'fixed'``.
        batch_column : default None
            Obs column defining batches for per-batch bounds; ``None`` uses one batch.
        n_mads : default 4
            Finite positive number of scaled MADs.
        directions : default None
            For ``'mad'``: ``'both'``, ``'lower'`` or ``'higher'`` as one string or a dict covering
            exactly the metrics. ``None`` uses ``'both'`` for count metrics and ``'higher'``
            otherwise.
        log_columns : default None
            For ``'mad'``: subset of metrics evaluated on ``log10(x + 1)``. ``None`` uses the count
            metrics among them.
        min_cells : default 3
            Integer >= 1 (MAD only): minimum non-missing values per batch and metric; fewer raises.
        missing : default 'error'
            ``'error'`` (raise if any selected metric is missing) or ``'flag'`` (mark the value
            ``missing`` and set ``qc_missing``).
        review_metrics : default None
            Subset of the selected metrics whose high outliers are review-only instead of failures.
            ``None`` uses the ``nCount_*``/``nFeature_*`` metrics among them.
        overwrite : default False
            Python bool. Must be ``True`` when flag output columns or a ``qc_flags`` record already
            exist (existing flag columns are then dropped first).
        inplace : default False
            Python bool. ``True`` writes into the input and returns it.

        Returns
        -------
        Same type as ``data`` with the flag columns in ``obs`` and ``uns['sctidy']['qc_flags']``
        (keys ``config``, ``thresholds``, ``summary``).

        Examples
        --------
        >>> obj = obj.flag_sc_qc(method='mad', batch_column='sample')
        """
        from sctidy.sc_qc_flags import flag_sc_qc
        return flag_sc_qc(
            self, method=method, thresholds=thresholds, qc_columns=qc_columns,
            batch_column=batch_column, n_mads=n_mads, directions=directions,
            log_columns=log_columns, min_cells=min_cells, missing=missing,
            review_metrics=review_metrics, overwrite=overwrite, inplace=inplace,
        )

    @single_threaded
    def filter_flagged_cells(self, *, flag_column='qc_flag', review_column='qc_review',
                           exclude_review=False, sample_column=None,
                           overwrite=False, inplace=False):
        """Subsets cells using only the explicitly named boolean flag columns; review-only cells are
        kept by default. A per-sample audit is stored in ``uns['sctidy']['qc_flag_filter']`` and a
        warning notes that inherited graphs and representations require reassessment. Nothing is
        saved automatically.

        Method form of ``sctidy.sc_qc_flags.filter_flagged_cells`` applied to this object.

        Parameters
        ----------
        flag_column : default 'qc_flag'
            Existing nonmissing boolean obs column; ``True`` cells are removed.
        review_column : default 'qc_review'
            Existing nonmissing boolean obs column used only when ``exclude_review=True``.
        exclude_review : default False
            Python bool. ``True`` also removes cells flagged in ``review_column`` and, if present,
            in ``qc_missing``.
        sample_column : default None
            Obs column used for per-sample counts in the audit; ``None`` gives one ``all_cells``
            group. Cannot be ``flag``, ``review``, ``keep`` or ``reasons``.
        overwrite : default False
            Python bool. Must be ``True`` when a ``qc_flag_filter`` record already exists.
        inplace : default False
            Python bool. ``True`` subsets the input (a wrapper's internal ``adata`` is replaced)
            and returns it.

        Returns
        -------
        Same type as ``data``, subset to the kept cells, with the audit (keys ``config``,
        ``summary``, ``reasons``, ``cells``) in ``uns['sctidy']['qc_flag_filter']``.

        Examples
        --------
        >>> obj = obj.filter_flagged_cells(sample_column='sample')
        """
        from sctidy.sc_qc_flags import filter_flagged_cells
        return filter_flagged_cells(
            self, flag_column=flag_column, review_column=review_column,
            exclude_review=exclude_review, sample_column=sample_column,
            overwrite=overwrite, inplace=inplace,
        )

    @single_threaded
    def summarize_cell_retention(self, *, sample_column=None):
        """Counts each cell once across the current object and the recorded ``qc_filter``,
        ``qc_flag_filter`` and ``scrublet`` audits, and reports why absent cells were removed.
        Missing stage history is reported as ``unknown``, never inferred. Read-only.

        Method form of ``sctidy.sc_qc_flags.summarize_cell_retention`` applied to this object.

        Parameters
        ----------
        sample_column : default None
            Existing obs column providing sample labels (also read from recorded audits when
            present; conflicting labels are reported). ``None`` assigns all cells to ``all_cells``;
            removed cells without a recorded label get ``unknown``.

        Returns
        -------
        ``dict`` with keys ``cells`` (per-cell DataFrame: ``sample_id``, ``current``,
        ``qc_status``, ``doublet_status``, ``removed_by``), ``summary`` (counts by sample and
        status), ``stages`` (counted universe, retained and removal-reason counts),
        ``chain_verified`` (bool), ``reconciles`` (bool) and ``conflicts`` (DataFrame of
        ``cell_id``, ``issue``, ``detail``).

        Examples
        --------
        >>> retention = obj.summarize_cell_retention(sample_column='sample')
        """
        from sctidy.sc_qc_flags import summarize_cell_retention
        return summarize_cell_retention(self, sample_column=sample_column)

    @single_threaded
    def annotate_cells_manual(self, *, groupby, mapping, column, evidence=None,
                            unmapped='uncertain', uncertain_label='Uncertain',
                            overwrite=True, inplace=False):
        """Assigns user-declared labels to groups of an existing ``obs`` column and records the
        mapping table and evidence in ``uns['sctidy']['manual_annotation'][column]``. No
        marker-based naming is performed; the ``groupby`` column is kept. Returns a new object
        unless ``inplace=True``.

        Method form of ``sctidy.sc_annotation.annotate_cells_manual`` applied to this object.

        Parameters
        ----------
        groupby : required
            Existing ``obs`` column with string group labels or NA (numeric labels are rejected).
        mapping : required
            Mapping of observed group labels to non-blank string labels; keys not present in
            ``groupby`` are rejected.
        column : required
            Output ``obs`` column; must differ from ``groupby``, ``'obs_id'`` and the active
            identity column.
        evidence : default None
            Optional evidence per group: a mapping group -> non-blank string, or a DataFrame with
            unique ``group`` and ``evidence`` columns.
        unmapped : default 'uncertain'
            Handling of groups absent from ``mapping``: ``'uncertain'`` (use ``uncertain_label``),
            ``'na'`` (write NA), ``'original'`` (keep the group label) or ``'error'``.
        uncertain_label : default 'Uncertain'
            Non-blank label used when ``unmapped='uncertain'``.
        overwrite : default True
            Python bool; required to replace an existing output column or annotation record.
        inplace : default False
            Python bool; write into the input and return it instead of a copy.

        Returns
        -------
        Object of the input type with the label column and the ``manual_annotation`` record
        (mapping table with ``group``, ``label``, ``evidence``, ``uncertain``, ``n_cells``).

        Examples
        --------
        >>> obj = obj.annotate_cells_manual(groupby='seurat_louvain_res_0_5', mapping={'0': 'T cell', '1': 'B cell', '2': 'Monocyte'}, column='celltype_manual')
        """
        from sctidy.sc_annotation import annotate_cells_manual
        return annotate_cells_manual(
            self, groupby=groupby, mapping=mapping, column=column, evidence=evidence,
            unmapped=unmapped, uncertain_label=uncertain_label,
            overwrite=overwrite, inplace=inplace,
        )

    @single_threaded
    def summarize_celltype_qc(self, *, sample_column, cell_type_column,
                            qc_flag_column='qc_flag', qc_review_column='qc_review',
                            qc_missing_column='qc_missing',
                            doublet_column='scrublet_class', missing='error'):
        """Counts QC-flagged, review, QC-missing, doublet and unassessed cells per observed sample by
        cell-type group. Descriptive only; never removes cells. QC or doublet columns that are
        absent give NA counts, but at least one must be present. Read-only.

        Method form of ``sctidy.sc_annotation.summarize_celltype_qc`` applied to this object.

        Parameters
        ----------
        sample_column : required
            ``obs`` column with sample labels.
        cell_type_column : required
            ``obs`` column with cell-type labels.
        qc_flag_column : default 'qc_flag'
            Optional non-missing bool ``obs`` column counted as QC failures (``n_qc_fail``).
        qc_review_column : default 'qc_review'
            Optional non-missing bool ``obs`` column counted as ``n_qc_review``.
        qc_missing_column : default 'qc_missing'
            Optional non-missing bool ``obs`` column counted as ``n_qc_missing``.
        doublet_column : default 'scrublet_class'
            Optional ``obs`` column with ``'singlet'``/``'doublet'``/NA; gives ``n_doublet`` and
            ``n_unassessed`` (NA).
        missing : default 'error'
            Missing sample or cell-type labels: ``'error'`` or ``'exclude'``.

        Returns
        -------
        ``DataFrame`` with ``sample_id``, ``cell_type``, ``n_cells`` and count/percent columns
        ``n_qc_fail``, ``pct_qc_fail``, ``n_qc_review``, ``pct_qc_review``, ``n_qc_missing``,
        ``pct_qc_missing``, ``n_doublet``, ``pct_doublet``, ``n_unassessed``, ``pct_unassessed``
        (percent on 0-100).

        Examples
        --------
        >>> qc_table = obj.summarize_celltype_qc(sample_column='sample', cell_type_column='celltype')
        """
        from sctidy.sc_annotation import summarize_celltype_qc
        return summarize_celltype_qc(
            self, sample_column=sample_column, cell_type_column=cell_type_column,
            qc_flag_column=qc_flag_column, qc_review_column=qc_review_column,
            qc_missing_column=qc_missing_column, doublet_column=doublet_column,
            missing=missing,
        )

    @single_threaded
    def check_sc_input(self, *, source=None, sample_column=None, library_column=None,
                     gene_symbol_column=None, species=None, cell_calling='unknown'):
        """Checks obs/feature IDs and column names, the source registry in ``uns['sctidy']``, the
        declared kind of the selected source (raw counts required), the matrix values (finite,
        non-negative, integer; sparse entries are checked before and after coalescing) and the
        declared annotation columns. It does not mutate the input, infer provenance or compute QC;
        caller errors raise ``TypeError``/``ValueError``, data problems become rows. Backed AnnData
        and lazy matrices are reported, not loaded.

        Method form of ``sctidy.sc_input.check_sc_input`` applied to this object.

        Parameters
        ----------
        source : default None
            Source to check: ``'X'``, ``'layer:<name>'`` or ``'raw'``; ``None`` uses the registered
            default source (no counts discovery).
        sample_column : default None
            obs column holding sample identity; checked for missing/blank values. ``None`` adds an
            info row.
        library_column : default None
            obs column holding library/capture identity; checked like ``sample_column``. ``None``
            adds an info row.
        gene_symbol_column : default None
            var column holding gene symbols; values must be non-blank strings. ``None`` adds an
            info row.
        species : default None
            ``'human'``, ``'mouse'`` or ``None`` (info row; no species inference).
        cell_calling : default 'unknown'
            Declared upstream cell calling: ``'unknown'`` (info row), ``'filtered'`` or
            ``'raw_droplets'`` (warning row).

        Returns
        -------
        ``pandas.DataFrame`` with columns ``severity`` (``'error'``, ``'warning'`` or ``'info'``),
        ``check``, ``message`` and ``n_affected`` (nullable integer). An empty table means no
        issues in the checks performed, not downstream readiness.

        Examples
        --------
        >>> issues = obj.check_sc_input(source='layer:counts', sample_column='sample', species='human', cell_calling='filtered')
        """
        from sctidy.sc_input import check_sc_input
        return check_sc_input(self, source=source, sample_column=sample_column,
                              library_column=library_column, gene_symbol_column=gene_symbol_column,
                              species=species, cell_calling=cell_calling)

    @single_threaded
    def downsample_cells(self, *, groupby, target_cells=None, fraction=None, balance_samples=False, sample_column=None, random_seed=42, rng='numpy'):
        """Deterministically samples cells stratified by group: a global target with proportional
        allocation (at least one cell per group when the target allows), a per-group fraction, or a
        per-sample balanced cap. Selected cells keep input order; the configuration is recorded in
        ``uns['sctidy']['sampling']``. Balanced sampling does not make samples biological
        replicates.

        Method form of ``sctidy.sc_trajectory_input.downsample_cells`` applied to this object.

        Parameters
        ----------
        groupby : required
            ``obs`` column of strata labels (nonblank strings or finite numbers, no missing or
            boolean values).
        target_cells : default None
            Positive integer total target (or per-sample cap with ``balance_samples``). Exactly one
            of ``target_cells`` and ``fraction`` is required. A target at or above the cell count
            keeps all cells.
        fraction : default None
            Fraction in (0, 1] sampled within each group (``round(n * fraction)``, at least 1 per
            group). Incompatible with ``balance_samples``.
        balance_samples : default False
            Bool; cap each sample at ``min(target_cells, smallest sample size)`` with
            group-stratified allocation within each sample. Requires ``target_cells`` and
            ``sample_column``.
        sample_column : default None
            ``obs`` column of sample labels; required for ``balance_samples`` and otherwise only
            validated.
        random_seed : default 42
            Integer seed in uint32 range.
        rng : default 'numpy'
            ``'numpy'`` (``numpy.random.default_rng``, first-appearance group order) or ``'r'``
            (reproduces R ``downsample_seurat_cells`` from
            ``r_scripts/build_trajectory_input_from_seurat.R``: R Mersenne-Twister ``sample.int``,
            R factor-level order, per-sample seeds ``random_seed + i``, global fallback with a
            warning when fewer than two samples are present).

        Returns
        -------
        AnnData (or ``sctidy_object``) subset to the sampled cells, with
        ``uns['sctidy']['sampling']`` (mode, grouping, options, seed, input/output counts,
        per-sample quota when balanced).

        Examples
        --------
        >>> obj = obj.downsample_cells(groupby='celltype', target_cells=5000)
        """
        from sctidy.sc_trajectory_input import downsample_cells
        return downsample_cells(self, groupby=groupby, target_cells=target_cells, fraction=fraction,
                                balance_samples=balance_samples, sample_column=sample_column,
                                random_seed=random_seed, rng=rng)

    @single_threaded
    def build_trajectory_input(self, *, source, groupby, min_cells_expressed=20, min_mean_counts=0.1):
        """Validates an explicit same-axis count source (finite, nonnegative, integer-valued) and
        keeps genes detected in enough cells and with a high enough mean count; the source itself
        is not modified. Sparse input is not densified.

        Method form of ``sctidy.sc_trajectory_input.build_trajectory_input`` applied to this object.

        Parameters
        ----------
        source : required
            Count matrix: ``'X'`` or ``'layer:<name>'``; ``'raw'`` is rejected. A source registered
            with a kind other than ``counts`` is rejected.
        groupby : required
            ``obs`` column of group labels; validated (no missing/blank/boolean labels) and
            recorded.
        min_cells_expressed : default 20
            Nonnegative integer; keep genes with counts > 0 in at least this many cells.
        min_mean_counts : default 0.1
            Nonnegative finite value; when positive, keep only genes whose mean count across cells
            is strictly greater.

        Returns
        -------
        AnnData (or ``sctidy_object``) subset to the kept genes, with the filter settings in
        ``uns['sctidy']['trajectory_input']``. Raises an error if no gene passes.

        Examples
        --------
        >>> obj = obj.build_trajectory_input(source='layer:counts', groupby='celltype')
        """
        from sctidy.sc_trajectory_input import build_trajectory_input
        return build_trajectory_input(self, source=source, groupby=groupby,
                                      min_cells_expressed=min_cells_expressed,
                                      min_mean_counts=min_mean_counts)

    @single_threaded
    def prepare_trajectory_input(self, *, source, groupby, target_cells=None, fraction=None,
                               balance_samples=False, sample_column=None, random_seed=42,
                               min_cells_expressed=20, min_mean_counts=0.1, rng='numpy'):
        """Validates counts, optionally samples cells with ``downsample_cells``, then filters genes
        with ``build_trajectory_input``. With neither ``target_cells`` nor ``fraction`` all cells
        are kept (sampling mode ``'keep-all'``). With ``rng='r'`` and the R defaults
        (``random_seed=123``, ``target_cells=6000``) it reproduces the cell selection and gene
        filtering of R ``build_trajectory_input_from_seurat``.

        Method form of ``sctidy.sc_trajectory_input.prepare_trajectory_input`` applied to this object.

        Parameters
        ----------
        source : required
            Count matrix: ``'X'`` or ``'layer:<name>'``.
        groupby : required
            ``obs`` column of group labels used for stratified sampling.
        target_cells : default None
            Forwarded to ``downsample_cells``.
        fraction : default None
            Forwarded to ``downsample_cells``.
        balance_samples : default False
            Forwarded to ``downsample_cells``; requires ``target_cells``.
        sample_column : default None
            Forwarded to ``downsample_cells``.
        random_seed : default 42
            Forwarded to ``downsample_cells``.
        min_cells_expressed : default 20
            Forwarded to ``build_trajectory_input``.
        min_mean_counts : default 0.1
            Forwarded to ``build_trajectory_input``.
        rng : default 'numpy'
            Forwarded to ``downsample_cells``: ``'numpy'`` or ``'r'``.

        Returns
        -------
        AnnData (or ``sctidy_object``) with sampled cells and filtered genes, and
        ``uns['sctidy']['sampling']`` and ``uns['sctidy']['trajectory_input']`` records.

        Examples
        --------
        >>> obj = obj.prepare_trajectory_input(source='layer:counts', groupby='celltype', target_cells=3000, balance_samples=True, sample_column='sample')
        """
        from sctidy.sc_trajectory_input import prepare_trajectory_input
        return prepare_trajectory_input(self, source=source, groupby=groupby,
            target_cells=target_cells, fraction=fraction, balance_samples=balance_samples,
            sample_column=sample_column, random_seed=random_seed,
            min_cells_expressed=min_cells_expressed, min_mean_counts=min_mean_counts, rng=rng)

    @single_threaded
    def run_paga(self, *, groupby, neighbors_key, key_added='trajectory_paga', inplace=False):
        """Runs Scanpy ``tl.paga`` (model ``v1.2``, no RNA velocity) on an isolated copy of the
        neighbors graph and stores the undirected group connectivity. Returns a detached object by
        default; output keys must be new.

        Method form of ``sctidy.sc_trajectory.run_paga`` applied to this object.

        Parameters
        ----------
        groupby : required
            ``obs`` column of group labels (nonblank strings or finite numbers, no missing values);
            at least two observed groups. Categories follow order of first appearance.
        neighbors_key : required
            ``uns`` key of an existing neighbors graph (its ``params.n_neighbors`` must be a
            positive integer).
        key_added : default 'trajectory_paga'
            ``uns`` key for the result; nonblank, no slash/whitespace, not a reserved name
            (``pca``, ``neighbors``, ``umap``, ``log1p``, ``hvg``, ``sctidy``).
        inplace : default False
            Bool; commit into the input and return it, otherwise return a new object.

        Returns
        -------
        AnnData (or ``sctidy_object``) with ``uns[key_added]`` containing ``connectivities`` (CSR),
        optional ``connectivities_tree``, ``category_order``, ``params``, ``sctidy_kind``; the call
        is recorded under ``uns['sctidy']['trajectory']['run_paga']``.

        Examples
        --------
        >>> obj = obj.run_paga(groupby='celltype', neighbors_key='neighbors')
        """
        from sctidy.sc_trajectory import run_paga
        result = run_paga(self, groupby=groupby, neighbors_key=neighbors_key,
                          key_added=key_added, inplace=inplace)
        return self if inplace else result

    @single_threaded
    def run_dpt(self, *, root_cell, neighbors_key, n_components=10, n_dcs=10,
               random_seed=42, key_added='trajectory_dpt', inplace=False):
        """Runs Scanpy ``tl.diffmap`` and ``tl.dpt`` (no branchings) from an explicit root cell.
        Pseudotime is in [0, 1] within the root's connected graph component (at least three cells)
        and missing (NaN) elsewhere. Returns a detached object by default; output keys must be new.

        Method form of ``sctidy.sc_trajectory.run_dpt`` applied to this object.

        Parameters
        ----------
        root_cell : required
            Barcode in ``obs_names`` used as the root.
        neighbors_key : required
            ``uns`` key of an existing neighbors graph.
        n_components : default 10
            Number of diffusion components; integer >= 3 and smaller than the number of cells.
        n_dcs : default 10
            Number of diffusion components used by DPT; integer with 3 <= ``n_dcs`` <=
            ``n_components``.
        random_seed : default 42
            Integer in uint32 range passed to ``diffmap`` as ``random_state``.
        key_added : default 'trajectory_dpt'
            Output namespace (same naming rules as in ``run_paga``).
        inplace : default False
            Bool; commit into the input and return it, otherwise return a new object.

        Returns
        -------
        AnnData (or ``sctidy_object``) with ``obs[f'{key_added}_pseudotime']``,
        ``obs[f'{key_added}_component']`` (graph component labels), ``obsm[f'X_{key_added}']``
        (diffusion coordinates) and ``uns[key_added]`` (``diffmap_evals``, ``root_cell``,
        ``root_index``, ``neighbors_key``, ``params``, cell counts, ``sctidy_kind``).

        Examples
        --------
        >>> obj = obj.run_dpt(root_cell='AAACCTGAGAAACCAT-1', neighbors_key='neighbors')
        """
        from sctidy.sc_trajectory import run_dpt
        result = run_dpt(self, root_cell=root_cell, neighbors_key=neighbors_key,
                         n_components=n_components, n_dcs=n_dcs,
                         random_seed=random_seed, key_added=key_added, inplace=inplace)
        return self if inplace else result

    @single_threaded
    def select_pseudotime_composition_bins(self, *, pseudotime_column, groupby,
                                       sample_column=None, bin_candidates=None,
                                       min_cells_candidates=None, max_bins=40,
                                       auto_merge=True, group_order=None):
        """Evaluates every (seed bin count, minimum support) combination, then selects by score
        ascending, final segment count ascending, seed count descending, support ascending. Usable
        cells have finite pseudotime and a nonblank string group; cells are ordered by pseudotime
        then barcode. Each seed bin must meet the requested support before optimization. A zero
        pseudotime span or no feasible combination gives no recommendation (``binning=None``).
        Work-size limits (grid sizes, seed counts <= 256, DP work, cells x groups) raise an error
        when exceeded.

        Method form of ``sctidy.sc_pseudotime_composition.select_pseudotime_composition_bins`` applied to this object.

        Parameters
        ----------
        pseudotime_column : required
            Real numeric (non-boolean) metadata column of pseudotime.
        groupby : required
            String or categorical metadata column of group labels (e.g. cell types).
        sample_column : default None
            Optional metadata column of sample labels used only for the descriptive
            ``sample_support`` table; missing labels do not exclude cells.
        bin_candidates : default None
            Grid of positive integer seed bin counts (sorted, deduplicated, not clipped by
            ``max_bins``). ``None`` uses 10 through ``min(40, max_bins)`` (1 through that bound
            when it is below 10).
        min_cells_candidates : default None
            Grid of positive integer minimum cells per seed bin. ``None`` uses 10 through 40.
        max_bins : default 40
            Positive integer upper bound for the default seed grid.
        auto_merge : default True
            Bool; ``True`` merges seed bins by dynamic programming, ``False`` scores the unmerged
            seed partition.
        group_order : default None
            Unique nonblank group labels placed first in the level order; remaining observed labels
            follow lexically.

        Returns
        -------
        dict with ``cell_groups`` (all input rows with metadata and ``composition_bin``,
        ``composition_group_id``, ``composition_group_label``, ``composition_region_type``,
        ``composition_pt_min``, ``composition_pt_max``), ``bin_table``, ``composition_table``,
        ``boundary_table``, ``assignments``, ``sample_support``, ``candidate_table``, ``binning``
        (replayable specification or ``None``), ``selection``, ``configuration``, ``diagnostics``.

        Examples
        --------
        >>> bins = obj.select_pseudotime_composition_bins(pseudotime_column='trajectory_dpt_pseudotime', groupby='celltype', sample_column='sample')
        """
        from sctidy.sc_pseudotime_composition import select_pseudotime_composition_bins
        return select_pseudotime_composition_bins(self, pseudotime_column=pseudotime_column,
            groupby=groupby, sample_column=sample_column, bin_candidates=bin_candidates,
            min_cells_candidates=min_cells_candidates, max_bins=max_bins,
            auto_merge=auto_merge, group_order=group_order)

    @single_threaded
    def compare_pseudotime_composition_bin_sensitivity(self, *, pseudotime_column, groupby,
                                                  sample_column=None, bin_candidates=None,
                                                  min_cells_values=(10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40), max_bins=40,
                                                  auto_merge=True, group_order=None):
        """Mirrors R ``compare_monocle2_composition_bin_sensitivity``: runs
        ``select_pseudotime_composition_bins`` with ``min_cells_values`` as the support grid and
        returns R's named result. Tables keep the selector's Python column names.

        Method form of ``sctidy.sc_pseudotime_composition.compare_pseudotime_composition_bin_sensitivity`` applied to this object.

        Parameters
        ----------
        pseudotime_column : required
            Numeric metadata column of pseudotime.
        groupby : required
            String or categorical metadata column of group labels.
        sample_column : default None
            Optional sample-label column (descriptive support only).
        bin_candidates : default None
            Seed bin count grid, as in ``select_pseudotime_composition_bins``.
        min_cells_values : default (10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40)
            Positive integer support values (a scalar is accepted) passed as
            ``min_cells_candidates``.
        max_bins : default 40
            Upper bound for the default seed grid.
        auto_merge : default True
            Bool; merge seed bins by dynamic programming.
        group_order : default None
            Labels placed first in the group level order.

        Returns
        -------
        dict with ``resolution_summary`` (candidate table), ``breakpoint_table`` (bin table, empty
        without a recommendation), ``type_location_summary`` (composition table, likewise),
        ``selector_result`` (full selector dict), ``status``, ``recommendation_available``,
        ``diagnostics``, ``interpretation``.

        Examples
        --------
        >>> sensitivity = obj.compare_pseudotime_composition_bin_sensitivity(pseudotime_column='trajectory_dpt_pseudotime', groupby='celltype', min_cells_values=(10, 20, 30))
        """
        from sctidy.sc_pseudotime_composition import compare_pseudotime_composition_bin_sensitivity
        return compare_pseudotime_composition_bin_sensitivity(self,
            pseudotime_column=pseudotime_column, groupby=groupby, sample_column=sample_column,
            bin_candidates=bin_candidates, min_cells_values=min_cells_values, max_bins=max_bins,
            auto_merge=auto_merge, group_order=group_order)

    @single_threaded
    def apply_pseudotime_composition_bins(self, *, binning, pseudotime_column, groupby,
                                      sample_column=None, group_order=None):
        """Replays a stored ``binning`` specification after validating its version, source cell
        IDs/pseudotime/groups (including excluded rows), ``auto_merge`` mode, recomputed cuts,
        initial support and assignments. Row reordering is allowed; any change in source identity
        or an inconsistent specification raises an error. Does not modify the input.

        Method form of ``sctidy.sc_pseudotime_composition.apply_pseudotime_composition_bins`` applied to this object.

        Parameters
        ----------
        binning : required
            Specification dict from a selector result (``result['binning']``).
        pseudotime_column : required
            Metadata column of pseudotime (must match the stored source identity).
        groupby : required
            Metadata column of group labels (must match the stored source identity).
        sample_column : default None
            Optional sample-label column for the descriptive ``sample_support`` table.
        group_order : default None
            Group order; ``None`` uses the stored order. The resulting level order must equal the
            stored one.

        Returns
        -------
        dict with ``cell_groups``, ``bin_table``, ``composition_table``, ``boundary_table``,
        ``assignments``, ``sample_support``, ``binning``, ``diagnostics``.

        Examples
        --------
        >>> bins = obj.select_pseudotime_composition_bins(pseudotime_column='trajectory_dpt_pseudotime', groupby='celltype')
        >>> applied = obj.apply_pseudotime_composition_bins(binning=bins['binning'], pseudotime_column='trajectory_dpt_pseudotime', groupby='celltype')
        """
        from sctidy.sc_pseudotime_composition import apply_pseudotime_composition_bins
        return apply_pseudotime_composition_bins(self, binning=binning,
            pseudotime_column=pseudotime_column, groupby=groupby,
            sample_column=sample_column, group_order=group_order)

    @single_threaded
    def calculate_gene_score_correlation(self, gene_vec1, gene_vec2, *, score_names=('score1', 'score2'),
                                       source='X', groupby=None, sample_column=None,
                                       correlation_method='spearman', max_rank=1500,
                                       facet_column=None):
        """Scores two unsigned gene sets once with ``add_ucell_score`` (``missing_genes='skip'``,
        ``ties_method='average'``) and passes the scores to ``correlate_gene_scores``. Missing
        genes are excluded with a warning; overlapping genes are reported and warned. The input is
        not modified.

        Method form of ``sctidy.gene_score_correlation.calculate_gene_score_correlation`` applied to this object.

        Parameters
        ----------
        gene_vec1 : required
            Non-empty sequence of unsigned gene IDs for the first score (duplicates removed).
        gene_vec2 : required
            Non-empty sequence of unsigned gene IDs for the second score.
        score_names : default ('score1', 'score2')
            Names of the two score columns.
        source : default 'X'
            ``'X'``, ``'raw'`` or ``'layer:<key>'`` expression used for UCell (needs at least two
            genes).
        groupby : default None
            Passed to ``correlate_gene_scores``.
        sample_column : default None
            Passed to ``correlate_gene_scores``.
        correlation_method : default 'spearman'
            ``'spearman'`` or ``'pearson'``.
        max_rank : default 1500
            Positive integer UCell maximum rank; capped at the number of source genes.
        facet_column : default None
            Passed to ``correlate_gene_scores``.

        Returns
        -------
        ``sctidy_plot_dict`` as from ``correlate_gene_scores``, plus ``'gene_sets'``
        (``requested``, ``used``, ``missing``, ``overlap``); ``'parameters'`` also records source
        and ranks. Drawn with ``.plot_gene_score_correlation()``.

        Examples
        --------
        >>> corr = obj.calculate_gene_score_correlation(['CD3E', 'CD3D', 'CD2'], ['GZMB', 'PRF1', 'NKG7'], score_names=('t_cell', 'cytotoxic'), source='layer:lognorm', groupby='celltype')
        """
        from sctidy.gene_score_correlation import calculate_gene_score_correlation
        from sctidy.plot_data import _make_plot_data as make_plot_data
        return make_plot_data(calculate_gene_score_correlation(
            self, gene_vec1, gene_vec2, score_names=score_names, source=source, groupby=groupby,
            sample_column=sample_column, correlation_method=correlation_method,
            max_rank=max_rank, facet_column=facet_column), 'calculate_gene_score_correlation')

    def __repr__(self):
        head = f"sctidy_object(cells={self._adata.n_obs}, features={self._adata.n_vars})"
        return '\n'.join([head] + [f'{label}: {text}' for label, text in _summary_rows(self._adata)])

    def _repr_html_(self):
        from html import escape
        rows = ''.join(f'<tr><th style="text-align:left;padding:0 8px 0 0;vertical-align:top">'
                       f'{escape(label)}</th><td style="text-align:left">{escape(text)}</td></tr>'
                       for label, text in _summary_rows(self._adata))
        return (f'<div style="border:1px solid #ccc;border-radius:4px;padding:6px 10px;'
                f'display:inline-block;font-family:monospace;font-size:12px">'
                f'<div style="font-weight:bold;margin-bottom:4px">sctidy_object '
                f'{escape(str(self._adata.n_obs))} cells &times; {escape(str(self._adata.n_vars))} features'
                f'</div><table style="border-collapse:collapse">{rows}</table></div>')

    def get_history(self):
        """Recorded analysis history as a DataFrame; see sctidy.history.get_history.

        Returns
        -------
        ``pandas.DataFrame``, one row per step, with columns ``step``, ``function`` (called name,
        e.g. a facade method), ``module``, ``input``, ``output`` (decoded summary), ``params``
        (dict of explicit non-default parameters), ``defaults`` (dict of effective default values),
        ``versions`` (dict of package versions) and ``timestamp`` (UTC ISO 8601).

        Examples
        --------
        >>> history = obj.get_history()
        """
        from sctidy.history import get_history
        return get_history(self)

    def tidy_records(self, path=None, *, keys=None):
        """One step record as a table; see sctidy.records.tidy_records.

        On a merged object the records kept per sample give one row (or block) per sample.

        Parameters
        ----------
        path : default None
            Dotted path of one record, e.g. ``'ambient_rna'``, ``'qc_filter.thresholds'``,
            ``'scdblfinder.removal'``. ``None`` lists the available records instead: one row per
            record and per dict/table inside it (entries such as history steps or cluster columns
            are not expanded; registries and history last) with ``kind`` (``'fields'``,
            ``'entries'``, ``'table'``, ``'value'`` or ``'list'``), ``level`` (``'sample'``, or
            ``'object'`` for a record of a merged object itself) and ``n_samples`` (samples holding
            it).
        keys : default None
            Optional list of field (or table column) names to keep, in that order; a name no sample
            has raises. Naming a list or array field keeps it as one value per row.

        Returns
        -------
        ``pandas.DataFrame`` as from ``tidy_records``.

        Examples
        --------
        >>> rho = obj.tidy_records('ambient_rna', keys=['rho', 'rho_low', 'rho_high'])
        """
        from sctidy.records import tidy_records
        return tidy_records(self, path, keys=keys)

    def methods_text(self):
        """English Methods text for the recorded history; see sctidy.history.methods_text.

        Returns
        -------
        ``str`` Methods text.

        Examples
        --------
        >>> methods = obj.methods_text()
        """
        from sctidy.history import methods_text
        return methods_text(self)

    @single_threaded
    def normalize_log1p(self, *, source, target_sum=10000.0, layer='lognorm', set_x=False, route=None, overwrite=False, inplace=False):
        """Library-size normalisation followed by natural ``log1p``, written as a float CSR layer;
        counts are never replaced. Zero-library cells stay zero with a warning.

        Method form of ``sctidy.scanpy_workflow.normalize_log1p`` applied to this object.

        Parameters
        ----------
        source : required
            Counts source (``'X'``, ``'raw'`` or ``'layer:<key>'``) with nonnegative integers; its
            feature axis must exactly match the main ``var``.
        target_sum : default 10000.0
            Finite positive total per cell after scaling. Must be a whole number for
            ``route='seurat'``.
        layer : default 'lognorm'
            Nonblank name of the output layer; cannot be the source layer.
        set_x : default False
            Bool. ``True`` also replaces ``X`` with the normalised values and sets
            ``uns['log1p']``; not allowed with ``source='X'``.
        route : default None
            ``'seurat'`` (Seurat route: reproduces Seurat 6.0.1
            ``NormalizeData(normalization.method='LogNormalize')``) or ``'scanpy'`` (scanpy route:
            ``scanpy.pp.normalize_total`` + ``scanpy.pp.log1p``). The two differ only in
            floating-point rounding. ``None`` follows the object's workflow (``set_workflow``):
            ``'scanpy'`` under ``'scanpy_default'``, else ``'seurat'``.
        overwrite : default False
            Bool. Required if the target layer already exists.
        inplace : default False
            Bool. ``True`` writes into the input.

        Returns
        -------
        Same type as ``data`` with the normalised layer (and ``X`` when ``set_x=True``).

        Examples
        --------
        >>> obj = obj.normalize_log1p(source='layer:counts', target_sum=1e4, layer='lognorm')
        """
        from sctidy.scanpy_workflow import normalize_log1p
        result = normalize_log1p(self, source=source, target_sum=target_sum, layer=layer, set_x=set_x, route=route, overwrite=overwrite, inplace=inplace)
        return self if inplace else result

    @single_threaded
    def mark_low_expression(self, *, source, min_cells=3, min_counts=0, key_added='low_expression', overwrite=False, inplace=False):
        """Adds a boolean ``var`` column marking features detected (``count > min_counts``) in fewer
        than ``min_cells`` cells. Features are not removed and the matrix is unchanged.

        Method form of ``sctidy.scanpy_workflow.mark_low_expression`` applied to this object.

        Parameters
        ----------
        source : required
            Counts source with the same feature axis as main ``var``.
        min_cells : default 3
            Integer >= 1: features detected in fewer cells are marked ``True``.
        min_counts : default 0
            Integer >= 0: a cell counts as detecting a feature when its count is strictly greater
            than this value.
        key_added : default 'low_expression'
            Nonblank name of the output ``var`` column.
        overwrite : default False
            Bool. Required if ``key_added`` already exists.
        inplace : default False
            Bool. ``True`` writes into the input.

        Returns
        -------
        Same type as ``data`` with the boolean ``var[key_added]`` column.

        Examples
        --------
        >>> obj = obj.mark_low_expression(source='layer:counts', min_cells=3)
        """
        from sctidy.scanpy_workflow import mark_low_expression
        result = mark_low_expression(self, source=source, min_cells=min_cells, min_counts=min_counts, key_added=key_added, overwrite=overwrite, inplace=inplace)
        return self if inplace else result

    @single_threaded
    def select_highly_variable(self, *, source, route=None, n_top_genes, batch_column=None, n_bins=20, span=0.3, batch_combine=None, exclude_genes=None, overwrite=False, inplace=False):
        """Marks (never subsets) highly variable genes with ``scanpy.pp.highly_variable_genes``,
        writing the Scanpy HVG columns (``highly_variable``, ``means``, ...) to ``var`` and
        settings to ``uns['hvg']``. Existing HVG columns are reserved and cleared only with
        ``overwrite=True``; downstream graphs and representations are not recomputed.

        Method form of ``sctidy.scanpy_workflow.select_highly_variable`` applied to this object.

        Parameters
        ----------
        source : required
            Source with the same feature axis as main ``var``: integer counts for ``'seurat'``
            (vst), natural-log1p normalised values for ``'scanpy'``.
        route : default None
            ``'seurat'`` (Seurat route: Seurat ``vst`` on counts, run as Scanpy
            ``flavor='seurat_v3'``; requires ``scikit-misc``) or ``'scanpy'`` (scanpy route:
            Scanpy's default dispersion rule, Scanpy ``flavor='seurat'``; the caller declares the
            source is natural-log1p normalised). No automatic fallback. ``None`` follows the
            object's workflow (``set_workflow``): ``'scanpy'`` under ``'scanpy_default'``, else
            ``'seurat'``.
        n_top_genes : required
            Integer in [1, n_vars]: number of genes to mark (ties may change the exact number).
        batch_column : default None
            Optional obs column of string batch labels for batch-aware selection.
        n_bins : default 20
            Integer >= 2, forwarded to Scanpy (number of mean-expression bins).
        span : default 0.3
            Real in (0, 1], forwarded to Scanpy (loess span for ``route='seurat'``).
        batch_combine : default None
            How per-batch selections are merged when ``batch_column`` is given: ``'seurat'``
            (Seurat route: Seurat 5+/6 ``FindVariableFeatures`` on split layers with
            ``.GetConsensusFeatures``; requires ``route='seurat'``) or ``'scanpy'`` (Scanpy's
            rule); ``None`` uses the value of ``route``. Ignored without ``batch_column``.
        exclude_genes : default None
            Optional gene ID or list of gene IDs (``var_names``) masked before the computation,
            e.g. chrY genes and ``XIST``/``TSIX`` in a mixed-sex integration. The ``n_top_genes``
            are chosen among the remaining genes (bins, ranks and batch counts are computed without
            the masked genes); masked genes are not variable and have NaN statistics. Absent IDs
            are ignored with a warning; ``n_top_genes`` must not exceed the remaining genes.
        overwrite : default False
            Bool. Required when HVG columns or ``uns['hvg']`` already exist.
        inplace : default False
            Bool. ``True`` writes into the input.

        Returns
        -------
        Same type as ``data`` with HVG columns in ``var``.

        Examples
        --------
        >>> obj = obj.select_highly_variable(source='layer:counts', n_top_genes=2000)
        """
        from sctidy.scanpy_workflow import select_highly_variable
        result = select_highly_variable(self, source=source, route=route, n_top_genes=n_top_genes, batch_column=batch_column, n_bins=n_bins, span=span, batch_combine=batch_combine, exclude_genes=exclude_genes, overwrite=overwrite, inplace=inplace)
        return self if inplace else result

    @single_threaded
    def scale_data(self, *, source, layer='scaled', zero_center=True, max_value=None, mask_var=None, allow_dense=False, max_dense_bytes=20_000_000_000, route=None, vars_to_regress=None, overwrite=False, inplace=False):
        """Per-feature scaling into a separate layer; the source is unchanged. Without ``mask_var``
        the layer is dense float64 over all features; with ``mask_var`` only the selected features
        are scaled and stored in a CSR layer (zeros for unselected features). Non-finite scaled
        values raise an error.

        Method form of ``sctidy.scanpy_workflow.scale_data`` applied to this object.

        Parameters
        ----------
        source : required
            Finite numeric source (``'X'``, ``'raw'`` or ``'layer:<key>'``) with the same feature
            axis as main ``var``.
        layer : default 'scaled'
            Nonblank output layer name; cannot be the source layer.
        zero_center : default True
            Bool. Centre each feature to mean zero.
        max_value : default None
            Positive clipping value, or ``None`` for no clipping. ``'scanpy'`` clips both tails
            (only the upper tail when ``zero_center=False``); ``'seurat'`` clips only the upper
            tail (Seurat's default is 10).
        mask_var : default None
            Name of a nonmissing boolean ``var`` column selecting the features to scale; ``None``
            scales all features.
        allow_dense : default False
            Bool. Must be ``True`` to densify a sparse source.
        max_dense_bytes : default 20000000000
            Positive limit in bytes on the dense work array plus the output layer; exceeding it
            raises an error.
        route : default None
            ``'seurat'`` (Seurat route: mirrors Seurat ``ScaleData``: optional regression,
            centring, sd with n-1, constant features set to 0, upper-tail clipping; pass
            ``max_value=10`` for the ScaleData clip) or ``'scanpy'`` (scanpy route:
            ``scanpy.pp.scale``). ``None`` follows the object's workflow (``set_workflow``):
            ``'scanpy'`` under ``'scanpy_default'``, else ``'seurat'``.
        vars_to_regress : default None
            Obs column name or list of unique names regressed out by OLS with intercept before
            scaling (numeric columns as is, string/categorical treatment-coded). Requires
            ``route='seurat'``.
        overwrite : default False
            Bool. Required if the target layer already exists.
        inplace : default False
            Bool. ``True`` writes into the input.

        Returns
        -------
        Same type as ``data`` with the scaled layer.

        Examples
        --------
        >>> obj = obj.scale_data(source='layer:lognorm', mask_var='highly_variable', max_value=10, allow_dense=True)
        """
        from sctidy.scanpy_workflow import scale_data
        result = scale_data(self, source=source, layer=layer, zero_center=zero_center, max_value=max_value, mask_var=mask_var, allow_dense=allow_dense, max_dense_bytes=max_dense_bytes, route=route, vars_to_regress=vars_to_regress, overwrite=overwrite, inplace=inplace)
        return self if inplace else result

    @single_threaded
    def add_module_score(self, *, source, features, pool=None, n_bins=24, n_ctrl=100, random_seed=1,
                       split_column=None, overwrite=False, inplace=False):
        """For each module, the pool genes are binned by mean expression; each module gene draws
        ``n_ctrl`` control genes without replacement from its own bin, and the score is mean(module
        genes) - mean(control genes) per cell. Missing module genes are dropped with a warning.
        Score columns are written to ``obs`` and the drawn controls to
        ``uns['sctidy']['module_score']['add_module_score']``.

        Method form of ``sctidy.sc_cell_cycle.add_module_score`` applied to this object.

        Parameters
        ----------
        source : required
            ``'X'``, ``'raw'`` or ``'layer:<key>'`` with finite values; the log-normalised source
            corresponds to Seurat ``slot='data'``.
        features : required
            Nonempty mapping of output obs column name to a sequence of gene IDs. Each module needs
            at least one gene present in the source.
        pool : default None
            Sequence of feature IDs used as the control pool (all must exist, at least ``n_bins``
            of them); ``None`` uses all source features.
        n_bins : default 24
            Integer >= 2: number of mean-expression bins (Seurat ``nbin``).
        n_ctrl : default 100
            Integer >= 1: control genes drawn per module gene (Seurat ``ctrl``); must not exceed
            the bin size.
        random_seed : default 1
            Integer fitting a signed 32-bit R integer; used as R ``set.seed``, so the same seed
            reproduces Seurat's control genes.
        split_column : default None
            Optional obs column (no missing values); each group is scored separately in
            first-appearance order with one continuing RNG stream, mirroring Seurat v5 split
            layers.
        overwrite : default False
            Python bool. Must be ``True`` if an output column already exists.
        inplace : default False
            Python bool. ``True`` writes into the input and returns it.

        Returns
        -------
        Same type as ``data`` with one score column per module in ``obs``.

        Examples
        --------
        >>> obj = obj.add_module_score(source='layer:lognorm', features={'t_cell_score': ['CD3E', 'CD3D', 'CD2']})
        """
        from sctidy.sc_cell_cycle import add_module_score
        result = add_module_score(self, source=source, features=features, pool=pool, n_bins=n_bins,
            n_ctrl=n_ctrl, random_seed=random_seed, split_column=split_column,
            overwrite=overwrite, inplace=inplace)
        return self if inplace else result

    @single_threaded
    def score_cell_cycle(self, *, source, species=DEFAULT_SPECIES, s_genes=None, g2m_genes=None,
                         n_ctrl=None, n_bins=24, random_seed=1, split_column=None,
                         overwrite=False, inplace=False):
        """Computes ``S_Score`` and ``G2M_Score`` with the module-score procedure and assigns
        ``Phase``: ``G1`` when both scores are negative, ``Undecided`` on a tie, otherwise the
        larger of ``S``/``G2M``. Controls are recorded in
        ``uns['sctidy']['module_score']['score_cell_cycle']``.

        Method form of ``sctidy.sc_cell_cycle.score_cell_cycle`` applied to this object.

        Parameters
        ----------
        source : required
            ``'X'``, ``'raw'`` or ``'layer:<key>'`` (log-normalised data, as Seurat
            ``slot='data'``).
        species : default DEFAULT_SPECIES
            ``'human'`` or ``'mouse'``. The default gene lists are human symbols and require
            ``'human'``; for mouse pass both gene lists. When omitted with the default lists,
            mouse-like feature names emit a warning.
        s_genes : default None
            S-phase gene IDs; ``None`` uses ``CC_GENES_2019['s_genes']`` (Seurat
            ``cc.genes.updated.2019``).
        g2m_genes : default None
            G2/M-phase gene IDs; ``None`` uses ``CC_GENES_2019['g2m_genes']``.
        n_ctrl : default None
            Integer >= 1 control genes per module gene; ``None`` uses ``min(len(s_genes),
            len(g2m_genes))`` as in Seurat.
        n_bins : default 24
            Integer >= 2: number of mean-expression bins.
        random_seed : default 1
            R ``set.seed`` value (signed 32-bit integer).
        split_column : default None
            Optional obs column for per-group scoring (Seurat v5 split layers).
        overwrite : default False
            Python bool. Must be ``True`` if ``S_Score``, ``G2M_Score`` or ``Phase`` exists.
        inplace : default False
            Python bool. ``True`` writes into the input and returns it.

        Returns
        -------
        Same type as ``data`` with ``S_Score``, ``G2M_Score`` and ``Phase`` in ``obs``.

        Examples
        --------
        >>> obj = obj.score_cell_cycle(source='layer:lognorm', species='human')
        """
        from sctidy.sc_cell_cycle import score_cell_cycle
        result = score_cell_cycle(self, source=source, species=species, s_genes=s_genes,
            g2m_genes=g2m_genes, n_ctrl=n_ctrl, n_bins=n_bins, random_seed=random_seed,
            split_column=split_column, overwrite=overwrite, inplace=inplace)
        return self if inplace else result

    @single_threaded
    def run_pca(self, *, source, route=None, n_comps=30, mask_var=None, key_added='pca',
                random_seed=0, overwrite=False, inplace=False):
        """Centred PCA (Scanpy ``pp.pca``) on an explicit source matrix: ``covariance_eigh`` on the
        Seurat route, ``arpack`` on the scanpy route (``route=None`` follows the workflow). Only
        ``mask_var`` features enter PCA; loadings of unselected features are exact zeros.
        Degenerate or constant data raise instead of being repaired.

        Method form of ``sctidy.dimensionality.run_pca`` applied to this object.

        Parameters
        ----------
        source : required
            Input matrix: ``'X'``, ``'layer:<key>'`` or ``'raw'`` (raw must share the main var
            axis).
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
        Object of the input type with PCA scores, loadings and ``uns[key_added]`` (variance,
        variance ratio, params); the operation is also recorded under
        ``uns['sctidy']['dimensionality']``.

        Examples
        --------
        >>> obj = obj.run_pca(source='layer:scaled', n_comps=50, mask_var='highly_variable')
        """
        from sctidy.dimensionality import run_pca
        result = run_pca(self, source=source, route=route, n_comps=n_comps, mask_var=mask_var, key_added=key_added, random_seed=random_seed, overwrite=overwrite, inplace=inplace)
        return self if inplace else result

    @single_threaded
    def build_neighbors(self, *, route=None, reduction, dims=None, n_neighbors=None, key_added=None,
                        prune_snn=None, nn_method=None, random_seed=None, overwrite=False,
                        inplace=False):
        """Neighbour graph from an explicit reduction: Scanpy ``pp.neighbors``
        (``route='scanpy'``) or Seurat ``FindNeighbors`` SNN (``route='seurat'``; Seurat's
        Annoy neighbours by default, exact with ``nn_method='rann'``). ``route=None`` follows the workflow (``set_workflow``);
        arguments of one route only raise for the other route. Single-cell data only.

        Method form of ``sctidy.dimensionality.build_neighbors`` applied to this object.

        Parameters
        ----------
        route : default None
            ``'seurat'`` or ``'scanpy'``; ``None`` follows the object's workflow
            (``set_workflow``): ``'scanpy'`` under ``'scanpy_default'``, else ``'seurat'``.
        reduction : required
            Lowercase reduction name resolved to an obsm key (``'pca'`` reads ``obsm['X_pca']``);
            storage keys such as ``'X_pca'`` are rejected.
        dims : default None
            Use the leading ``dims`` columns (Seurat ``dims = 1:dims``, Scanpy ``n_pcs``); ``None``
            uses all.
        n_neighbors : default None
            Neighbours including the cell itself; ``None`` uses 15 (``'scanpy'``, integer in [2,
            n_obs-1]) or 20 (``'seurat'`` ``k.param``; above the cell count it becomes ``n_cells -
            1`` with a warning, as Seurat).
        key_added : default None
            Graph name; ``None`` uses ``'neighbors'`` (``'scanpy'``) or ``'snn'`` (``'seurat'``).
        prune_snn : default None
            ``route='seurat'`` only: real in [0, 1); SNN weights below it are removed (Seurat
            ``prune.SNN``); ``None`` uses 1/15.
        nn_method : default None
            ``route='seurat'`` only: Seurat ``nn.method``; ``None`` uses ``'annoy'`` (Seurat's
            Annoy search, 50 trees, the same neighbours as Seurat); ``'rann'`` is exact Euclidean
            search.
        random_seed : default None
            ``route='scanpy'`` only: integer seed in [0, 2**32-1]; ``None`` uses 0. The Seurat
            route takes no seed (Seurat's Annoy search uses Annoy's fixed seed).
        overwrite : default False
            Allow replacing an existing graph.
        inplace : default False
            Modify ``data`` instead of returning a copy.

        Returns
        -------
        Object of the input type with the graph and its record.

        Examples
        --------
        >>> obj = obj.build_neighbors(route='seurat', reduction='pca', dims=30)
        """
        from sctidy.dimensionality import build_neighbors
        result = build_neighbors(self, route=route, reduction=reduction, dims=dims,
            n_neighbors=n_neighbors, key_added=key_added, prune_snn=prune_snn,
            nn_method=nn_method, random_seed=random_seed, overwrite=overwrite, inplace=inplace)
        return self if inplace else result

    @single_threaded
    def find_clusters(self, *, route=None, cluster_method=None, graph_key=None, resolutions=None,
                      random_seed=0, cluster_prefix=None, modularity_function=None, n_start=None,
                      n_iter=None, group_singletons=None, leiden_method=None, overwrite=False,
                      inplace=False):
        """Graph clustering at one or more resolutions: Scanpy Leiden/Louvain
        (``route='scanpy'``) or the port of Seurat ``FindClusters`` (``route='seurat'``; labels
        equal Seurat's for the same SNN graph and seed). Columns are
        ``[<cluster_prefix>_]<method>_<cluster_method>_res_<r>``; the last one becomes the active
        identity (Seurat ``FindClusters``). Arguments left ``None`` follow the workflow
        (``set_workflow``). Single-cell data only.

        Method form of ``sctidy.dimensionality.find_clusters`` applied to this object.

        Parameters
        ----------
        route : default None
            ``'seurat'`` or ``'scanpy'``; ``None`` follows the object's workflow
            (``set_workflow``): ``'scanpy'`` under ``'scanpy_default'``, else ``'seurat'``.
        cluster_method : default None
            Algorithm of the route: ``'scanpy'`` takes ``'leiden'`` (``None``; igraph),
            ``'leiden_leidenalg'``, ``'louvain'`` (igraph multilevel) or ``'louvain_vtraag'``;
            ``'seurat'`` takes ``'louvain'`` (algorithm 1; ``None`` under the ``'seurat_default'``
            workflow), ``'louvain_mlr'`` (2), ``'slm'`` (3) or ``'leiden'`` (4; ``None`` under the
            other workflows). Leidenalg-based methods need leidenalg and ``'louvain_vtraag'`` needs
            louvain (both in the ``scanpy`` extra).
        graph_key : default None
            Graph to cluster: a Scanpy neighbors key (``'scanpy'``) or an ``obsp`` graph
            (``'seurat'``; only the strict lower triangle is read, as Seurat); ``None`` uses
            ``'neighbors'`` or ``'snn'``.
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
            unweighted, needs leidenalg); ``None`` uses ``'leidenbase'`` under the
            ``'seurat_default'`` workflow and ``'igraph'`` otherwise.
        overwrite : default False
            Allow replacing existing columns with the same name.
        inplace : default False
            Modify ``data`` instead of returning a copy.

        Returns
        -------
        Object of the input type with categorical label columns, their records and the last column
        as active identity.

        Examples
        --------
        >>> obj = obj.find_clusters(route='seurat', resolutions=[0.5, 0.8])
        """
        from sctidy import _workflow
        from sctidy.dimensionality import find_clusters
        resolved = _workflow.route(self, route)  # the route find_clusters runs (route=None: the workflow's)
        result = find_clusters(self, route=route, cluster_method=cluster_method,
            graph_key=graph_key, resolutions=resolutions, random_seed=random_seed,
            cluster_prefix=cluster_prefix, modularity_function=modularity_function,
            n_start=n_start, n_iter=n_iter, group_singletons=group_singletons,
            leiden_method=leiden_method, overwrite=overwrite, inplace=inplace)
        target = self if inplace else result
        root = target.adata.uns['sctidy']
        if resolved == 'seurat':
            column = root['snn_clustering']['find_snn_clusters']['columns'][-1]
        else:
            column = root['dimensionality']['leiden_multiresolution']['keys'][-1]
        # Active identities follow the last resolution column (Seurat FindClusters).
        target.set_idents(column, inplace=True)
        return target

    @single_threaded
    def run_scanpy_umap(self, *, neighbors_key, key_added='umap', min_dist=0.5, spread=1.0, n_components=2, random_seed=0, overwrite=False, inplace=False):
        """Exploratory UMAP (Scanpy ``tl.umap``) on an existing neighbors graph, with random
        initialisation and 200 epochs. Single-cell data only.

        Method form of ``sctidy.dimensionality.run_scanpy_umap`` applied to this object.

        Parameters
        ----------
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
        >>> obj = obj.run_scanpy_umap(neighbors_key='neighbors', min_dist=0.3)
        """
        from sctidy.dimensionality import run_scanpy_umap
        result = run_scanpy_umap(self, neighbors_key=neighbors_key, key_added=key_added, min_dist=min_dist, spread=spread, n_components=n_components, random_seed=random_seed, overwrite=overwrite, inplace=inplace)
        return self if inplace else result

    @single_threaded
    def run_seurat_umap(self, *, reduction='pca', dims=None, n_neighbors=30, n_components=2,
                        metric='cosine', n_epochs=None, learning_rate=1.0, min_dist=0.3, spread=1.0,
                        set_op_mix_ratio=1.0, local_connectivity=1, repulsion_strength=1.0,
                        negative_sample_rate=5, a=None, b=None, random_seed=42,
                        reduction_name='umap', overwrite=False, inplace=False):
        """Seurat ``RunUMAP`` on an existing reduction, without rerunning neighbours or clustering
        (R ``rerun_seurat_umap.R``). A new ``random_seed`` changes the layout only; cluster labels
        stay as they are.

        Method form of ``sctidy.sc_snn_clustering.run_seurat_umap`` applied to this object.

        Parameters
        ----------
        reduction : default 'pca'
            Reduction name (reads ``obsm['X_<reduction>']``); storage keys such as ``'X_pca'``
            raise.
        dims : default None
            Use the leading ``dims`` columns (Seurat ``dims = 1:dims``); ``None`` uses all; must be
            >= ``n_components``.
        n_neighbors : default 30
            Integer >= 2, at most the cell count (Seurat ``n.neighbors``).
        n_components : default 2
            Positive integer smaller than ``n_cells - 1``.
        metric : default 'cosine'
            Nonempty distance name passed to umap-learn.
        n_epochs : default None
            Positive integer; ``None`` gives 500 for <= 10000 cells, else 200.
        learning_rate : default 1.0
            Positive real.
        min_dist : default 0.3
            Nonnegative real, ``<= spread``.
        spread : default 1.0
            Positive real.
        set_op_mix_ratio : default 1.0
            Real in [0, 1].
        local_connectivity : default 1
            Positive real.
        repulsion_strength : default 1.0
            Positive real.
        negative_sample_rate : default 5
            Positive integer.
        a : default None
            Positive curve parameter; give together with ``b`` or leave both ``None``.
        b : default None
            Positive curve parameter; give together with ``a``.
        random_seed : default 42
            Integer in [0, 2**32) (Seurat ``seed.use``); optimisation runs single-threaded.
        reduction_name : default 'umap'
            Writes ``obsm['X_' + reduction_name]`` and ``uns[reduction_name]['params']`` (a, b).
        overwrite : default False
            Allow replacing existing outputs.
        inplace : default False
            Modify this object instead of returning a copy.

        Returns
        -------
        Object of the input type with the UMAP embedding and a record in
        ``uns['sctidy']['snn_clustering']['run_seurat_umap']``.

        Examples
        --------
        >>> obj = obj.run_seurat_umap(reduction='pca_harmony', dims=30, random_seed=7, reduction_name='umap_seed7')
        """
        from sctidy.sc_snn_clustering import run_seurat_umap
        result = run_seurat_umap(
            self, reduction=reduction, dims=dims, n_neighbors=n_neighbors,
            n_components=n_components, metric=metric, n_epochs=n_epochs,
            learning_rate=learning_rate, min_dist=min_dist, spread=spread,
            set_op_mix_ratio=set_op_mix_ratio, local_connectivity=local_connectivity,
            repulsion_strength=repulsion_strength, negative_sample_rate=negative_sample_rate,
            a=a, b=b, random_seed=random_seed, reduction_name=reduction_name,
            overwrite=overwrite, inplace=inplace)
        return self if inplace else result

    @single_threaded
    def rerun_umap(self, *, random_seed=None, umap_key='umap', key_added=None, min_dist=None,
                   spread=None, overwrite=False, inplace=False):
        """Recompute an existing UMAP from its recorded input and arguments with a new seed.

        Method form of ``sctidy.sc_workflow.rerun_umap`` applied to this object.

        Parameters
        ----------
        random_seed : default None
            New integer seed; ``None`` keeps the recorded seed.
        umap_key : default 'umap'
            UMAP to recompute (``obsm['X_<umap_key>']``), without the ``X_`` prefix.
        key_added : default None
            Output name; ``None`` replaces ``umap_key``, another name keeps both layouts.
        min_dist : default None
            New UMAP ``min_dist``; ``None`` keeps the recorded value.
        spread : default None
            New UMAP ``spread``; ``None`` keeps the recorded value.
        overwrite : default False
            Bool; allow replacing an existing ``key_added`` output (replacing ``umap_key`` itself
            needs no flag).
        inplace : default False
            Modify this object instead of returning a copy.

        Returns
        -------
        Object of the input type with the recomputed UMAP and a record in
        ``uns['sctidy']['workflows']['rerun_umap']``.

        Examples
        --------
        >>> obj = obj.rerun_umap(random_seed=7, key_added='umap_seed7')
        """
        from sctidy.sc_workflow import rerun_umap
        result = rerun_umap(self, random_seed=random_seed, umap_key=umap_key, key_added=key_added,
                            min_dist=min_dist, spread=spread, overwrite=overwrite, inplace=inplace)
        return self if inplace else result

    @single_threaded
    def plot_embedding(self, *, reduction, color=None, components=(0, 1), palette=None,
                       na_color='#bdbdbd', point_size=8.0, alpha=0.8, ax=None):
        """Scatter plot of two embedding components, optionally coloured by an ``obs`` column.

        Method form of ``sctidy.visualization.plot_embedding`` applied to this object.

        Parameters
        ----------
        reduction : required
            Embedding name resolved in ``obsm`` (ndarray, sparse or index-aligned DataFrame).
        color : default None
            Optional existing ``obs`` column; ``None`` draws uniform points.
        components : default (0, 1)
            Two distinct zero-based integer components.
        palette : default None
            Dict whose keys exactly match the observed discrete labels; only for discrete ``color``
            (default ``tab20``; ``uns`` palettes are never used).
        na_color : default '#bdbdbd'
            Valid Matplotlib colour for missing values.
        point_size : default 8.0
            Positive finite marker size.
        alpha : default 0.8
            Point alpha in [0, 1].
        ax : default None
            Optional Matplotlib ``Axes`` to draw on; otherwise a new figure is created.

        Returns
        -------
        ``matplotlib.axes.Axes`` (as ``plot_embedding``).

        Examples
        --------
        >>> ax = obj.plot_embedding(reduction='umap', color='seurat_louvain_res_0_5')
        """
        from sctidy.visualization import plot_embedding
        return plot_embedding(self, reduction=reduction, color=color, components=components,
            palette=palette, na_color=na_color, point_size=point_size, alpha=alpha, ax=ax)

    @single_threaded
    def plot_feature(self, *, reduction, source, feature, components=(0, 1), cmap='viridis',
                     na_color='#bdbdbd', point_size=8.0, alpha=0.8, ax=None, feature_label=None):
        """Embedding points coloured by one feature from an explicit source, values unchanged.

        Method form of ``sctidy.visualization.plot_feature`` applied to this object.

        Parameters
        ----------
        reduction : required
            Embedding name resolved in ``obsm``.
        source : required
            Explicit expression source: ``'X'``, ``'layer:<key>'`` or ``'raw'``.
        feature : required
            Non-empty exact feature ID.
        components : default (0, 1)
            Two distinct zero-based integer components.
        cmap : default 'viridis'
            Matplotlib colormap name or ``Colormap``.
        na_color : default '#bdbdbd'
            Valid Matplotlib colour for missing values.
        point_size : default 8.0
            Positive finite marker size.
        alpha : default 0.8
            Point alpha in [0, 1].
        ax : default None
            Optional Matplotlib ``Axes`` to draw on.
        feature_label : default None
            Optional column on the source feature axis used for display text only; missing or blank
            values fall back to the ID.

        Returns
        -------
        ``matplotlib.axes.Axes`` (as ``plot_feature``).

        Examples
        --------
        >>> ax = obj.plot_feature(reduction='umap', source='layer:lognorm', feature='CD3E')
        """
        from sctidy.visualization import plot_feature
        return plot_feature(self, reduction=reduction, source=source, feature=feature,
            components=components, cmap=cmap, na_color=na_color, point_size=point_size, alpha=alpha,
            ax=ax, feature_label=feature_label)

    @single_threaded
    def plot_qc_overview(self, *, qc_columns=('nFeature_RNA', 'nCount_RNA', 'pct_mt'),
                         log_columns=('nFeature_RNA', 'nCount_RNA'), sqrt_columns=('pct_mt',),
                         thresholds=None, batch_column=None, scatter_x='nCount_RNA',
                         scatter_y='nFeature_RNA', color_column='pct_mt', title=None,
                         metric_limits=None, raw_limits=None, bins=50, point_size=0.3,
                         point_alpha=0.5):
        """One row of QC panels (metric distributions and a scatter), as R ``plot_qc_overview``.

        Method form of ``sctidy.sc_qc_plotting.plot_qc_overview`` applied to this object.

        Parameters
        ----------
        qc_columns : default ('nFeature_RNA', 'nCount_RNA', 'pct_mt')
            Sequence of unique numeric obs columns, one raw-scale distribution panel each.
        log_columns : default ('nFeature_RNA', 'nCount_RNA')
            Columns drawn on log10(x + 1) in the scatters.
        sqrt_columns : default ('pct_mt',)
            Long-tailed columns: drawn on a square-root axis with raw-value tick labels in the
            scatters, and their distribution panel x axis is cut at max(Q3 + 3 IQR, cutoffs) plus
            5%; ignored for columns in ``log_columns``, absent from ``obs`` or with negative
            values. ``None`` or ``()`` keeps the raw scale and the full range.
        thresholds : default None
            ``None`` (no lines), the ``thresholds`` table returned by ``filter_qc_mad`` /
            ``run_qc_report``, or ``{metric: (min, max)}`` on the raw scale (``None`` = no bound).
        batch_column : default None
            Optional obs column; one density curve (and cutoff line colour) per batch.
        scatter_x : default 'nCount_RNA'
            Numeric obs column for the scatter x axis.
        scatter_y : default 'nFeature_RNA'
            Numeric obs column for the first scatter y axis.
        color_column : default 'pct_mt'
            Numeric obs column on the y axis of the second scatter (with a linear fit and
            correlations); that scatter is skipped when the column is absent, ``None``, or equal to
            ``scatter_x``/``scatter_y``.
        title : default None
            Optional figure title (shown with the cell count above the first scatter).
        metric_limits : default None
            Optional ``{column: (min, max)}`` axis ranges on the plotted (scatter) scale, used to
            share axes between a before and an after figure; distribution panels not in
            ``raw_limits`` use the same ranges converted back to raw units.
        raw_limits : default None
            Optional ``{column: (min, max)}`` x ranges of the distribution panels in raw units, to
            share the cut range of ``sqrt_columns`` between a before and an after figure; ``None``
            cuts ``sqrt_columns`` from this figure's data and cutoffs.
        bins : default 50
            Positive number of histogram bins.
        point_size : default 0.3
            Scatter point size (>= 0).
        point_alpha : default 0.5
            Scatter point transparency in (0, 1].

        Returns
        -------
        plotnine figure (as ``plot_qc_overview``).

        Examples
        --------
        >>> fig = obj.plot_qc_overview()
        """
        from sctidy.sc_qc_plotting import plot_qc_overview
        return plot_qc_overview(self, qc_columns=qc_columns, log_columns=log_columns,
            sqrt_columns=sqrt_columns, thresholds=thresholds, batch_column=batch_column,
            scatter_x=scatter_x, scatter_y=scatter_y, color_column=color_column, title=title,
            metric_limits=metric_limits, raw_limits=raw_limits, bins=bins, point_size=point_size,
            point_alpha=point_alpha)

    @single_threaded
    def plot_annotated_heatmap(self, *, features, sort_by, source, annotation_columns=None,
                               annotation_colors=None, limits=(-2, 0, 2), colors=('#4575b4',
                               'white', '#d73027'), cluster_rows=False, cluster_columns=False,
                               show_column_names=False, row_font_size=12):
        """Cells ordered by ``sort_by`` with annotation bars, as ComplexHeatmap.

        Method form of ``sctidy.sc_annotated_heatmap.plot_annotated_heatmap`` applied to this object.

        Parameters
        ----------
        features : required
            Feature name or sequence of names (heatmap rows), de-duplicated in order; absent
            features are dropped with a warning and none present is an error.
        sort_by : required
            ``obs`` column or columns ordering cells (later columns break ties, missing values
            last, ties keep ``obs`` order); columns must be numeric, bool, string or categorical.
        source : required
            ``'X'``, ``'layer:<key>'`` or ``'raw'``; numeric, no infinite values. Seurat defaults
            to ``scale.data``, so pass the scaled matrix explicitly.
        annotation_columns : default None
            ``obs`` column or columns drawn as top annotation bars (R ``anno.var``); numeric
            columns use a three-colour ramp at (min, median, max), others one colour per present
            level; missing values are grey.
        annotation_colors : default None
            R ``anno.colors``: a mapping keyed by annotation column or a sequence with one entry
            per column; ``None`` entries use defaults (blue-white-red numeric,
            ``scales::hue_pal()`` categorical). Numeric columns need three colours; categorical
            colours are assigned to levels by position. Requires ``annotation_columns``.
        limits : default (-2, 0, 2)
            Finite numeric body colour breakpoints (R ``hm.limit``); same length as ``colors``, at
            least two distinct values.
        colors : default ('#4575b4', 'white', '#d73027')
            Body colours (R ``hm.colors``); semi-transparent colours are not supported.
        cluster_rows : default False
            Cluster features (euclidean, complete linkage, dendrogram reordered by negative row
            means) and draw the dendrogram; requires no missing values.
        cluster_columns : default False
            Cluster cells the same way (overrides ``sort_by``) and draw the dendrogram; requires no
            missing values.
        show_column_names : default False
            Bool; draw cell names under the body.
        row_font_size : default 12
            Positive finite font size of the feature names.

        Returns
        -------
        ``matplotlib.figure.Figure`` (as ``plot_annotated_heatmap``).

        Examples
        --------
        >>> fig = obj.plot_annotated_heatmap(features=['CD3E', 'LYZ'], sort_by='seurat_louvain_res_0_5', source='layer:scaled')
        """
        from sctidy.sc_annotated_heatmap import plot_annotated_heatmap
        return plot_annotated_heatmap(self._adata, features=features, sort_by=sort_by,
            source=source, annotation_columns=annotation_columns,
            annotation_colors=annotation_colors, limits=limits, colors=colors,
            cluster_rows=cluster_rows, cluster_columns=cluster_columns,
            show_column_names=show_column_names, row_font_size=row_font_size)

    @single_threaded
    def plot_expression_violin(self, features, groupby='groups_', comparisons=None, *,
                               sample_metadata=None, source=None, group_order=None,
                               plot_n_columns=None, point_size=None, p_value_label_offset=None,
                               random_seed=42, color_values=None, gene_column=0,
                               sample_column='sample_id', log_transform=True, feature_aliases=None,
                               row_names=None, sample_names=None, facet_column=None,
                               facet_n_columns=None):
        """Violin plots of features by group, with optional comparisons, as R ``plot_expression_violin``.

        Method form of ``sctidy.expression_violin.plot_expression_violin`` applied to this object.

        Parameters
        ----------
        features : required
            Unique feature IDs.
        groupby : default 'groups_'
            Group column (``obs`` for cells, ``sample_metadata`` for bulk).
        comparisons : default None
            Unique unordered group pairs; required for bulk, optional for cells.
        sample_metadata : default None
            Bulk only: sample metadata ``DataFrame``; must be ``None`` for AnnData.
        source : default None
            Cells only: ``'X'``, ``'raw'``, ``'layer:<key>'`` or ``'obs'``; must be ``None`` for
            bulk.
        group_order : default None
            Groups to place first in this order.
        plot_n_columns : default None
            Plots per row; ``None`` gives at most 3 (cells), 5 (bulk) or ``min(n, 5)`` (faceted
            bulk).
        point_size : default None
            Jitter point size; ``None`` gives 0.02 (cells) or 1.0 (bulk).
        p_value_label_offset : default None
            Label offset; ``None`` gives 0.03 (cells) or 0.12 (bulk).
        random_seed : default 42
            Seed for the local plot jitter.
        color_values : default None
            Mapping group -> colour or a colour sequence in final group order; ``None`` keeps R
            defaults.
        gene_column : default 0
            Bulk only: gene ID column name or zero-based position.
        sample_column : default 'sample_id'
            Bulk only: metadata sample ID column.
        log_transform : default True
            Bulk only: apply ``log2(x+1)``; ignored for cells.
        feature_aliases : default None
            Bulk only: mapping requested -> actual feature IDs.
        row_names : default None
            Bulk NumPy input only: gene IDs.
        sample_names : default None
            Bulk NumPy input only: sample IDs.
        facet_column : default None
            Optional categorical metadata column for faceted plots and per-facet tests.
        facet_n_columns : default None
            Positive integer facet panels per row.

        Returns
        -------
        figure (as ``plot_expression_violin``).

        Examples
        --------
        >>> fig = obj.plot_expression_violin(['CD3E'], groupby='seurat_louvain_res_0_5', source='layer:lognorm')
        """
        from sctidy.expression_violin import plot_expression_violin
        return plot_expression_violin(self, features, groupby, comparisons,
            sample_metadata=sample_metadata, source=source, group_order=group_order,
            plot_n_columns=plot_n_columns, point_size=point_size,
            p_value_label_offset=p_value_label_offset, random_seed=random_seed,
            color_values=color_values, gene_column=gene_column, sample_column=sample_column,
            log_transform=log_transform, feature_aliases=feature_aliases, row_names=row_names,
            sample_names=sample_names, facet_column=facet_column, facet_n_columns=facet_n_columns)

    @single_threaded
    def summarize_expression(self, *, source, features, groupby, groups=None,
                             expression_threshold=0.0, missing_groups='error', statistics=None,
                             sample_column=None, nonzero_only=False):
        """Per-group expression summary table (mean, percentage expressing, ...) of selected features.

        Method form of ``sctidy.visualization.summarize_expression`` applied to this object.

        Parameters
        ----------
        source : required
            Explicit expression source: ``'X'``, ``'layer:<key>'`` or ``'raw'``.
        features : required
            Non-empty sequence of unique feature IDs, matched exactly on the source feature axis.
        groupby : required
            Existing ``obs`` column of string or string-categorical labels.
        groups : default None
            Optional non-empty sequence of unique groups to report, in the given order; unknown
            groups raise.
        expression_threshold : default 0.0
            Finite real threshold for ``pct_expressing`` (values strictly above it); negative
            values are allowed.
        missing_groups : default 'error'
            ``'error'`` raises on cells with missing group or sample labels; ``'exclude'`` drops
            them with a warning.
        statistics : default None
            Value columns in the requested order from ``'mean'``, ``'median'``, ``'sd'``,
            ``'min'``, ``'max'``, ``'q25'``, ``'q75'``, ``'sum'``, ``'pct_expressing'``; ``None``
            means ``('mean', 'pct_expressing')``.
        sample_column : default None
            Existing ``obs`` column of sample IDs; when given, rows are group x sample x feature
            and every statistic is computed within one sample.
        nonzero_only : default False
            Bool; value statistics (not ``pct_expressing``) use only non-zero valid values.

        Returns
        -------
        ``sctidy_plot_table`` (the ``summarize_expression`` table).

        Examples
        --------
        >>> fig = obj.summarize_expression(source='layer:lognorm', features=['CD3E'], groupby='seurat_louvain_res_0_5').plot_expression_summary(feature='CD3E')
        """
        from sctidy.plot_data import _make_plot_data as make_plot_data
        from sctidy.visualization import summarize_expression
        return make_plot_data(summarize_expression(self, source=source, features=features,
            groupby=groupby, groups=groups, expression_threshold=expression_threshold,
            missing_groups=missing_groups, statistics=statistics, sample_column=sample_column,
            nonzero_only=nonzero_only), 'summarize_expression')

    @single_threaded
    def summarize_composition(self, *, sample_column, groupby, samples=None, groups=None,
                              denominator='all', missing='error', format='pandas'):
        """Sample x group composition table (counts and proportions).

        Method form of ``sctidy.sample_analysis.summarize_composition`` applied to this object.

        Parameters
        ----------
        sample_column : required
            ``obs`` column of nonempty string sample IDs (no missing values).
        groupby : required
            ``obs`` column of nonempty string group labels (e.g. cell types).
        samples : default None
            Optional DataFrame with a ``sample_id`` column covering every ``obs`` sample (may add
            samples and covariate columns, which are carried to the output; reserved output names
            are rejected). ``None`` uses the observed samples.
        groups : default None
            Optional list of observed (or declared categorical) groups to report; ``None`` reports
            all.
        denominator : default 'all'
            ``'all'`` divides by all cells of the sample; ``'labeled'`` divides by cells with a
            nonmissing group label.
        missing : default 'error'
            ``'error'`` rejects missing group labels; ``'drop'`` ignores missing group labels
            (cells stay in ``n_total``).
        format : default 'pandas'
            Output format; only ``'pandas'`` is accepted.

        Returns
        -------
        ``sctidy_plot_table`` (the ``summarize_composition`` table).

        Examples
        --------
        >>> fig = obj.summarize_composition(sample_column='sample_id', groupby='seurat_louvain_res_0_5').plot_composition()
        """
        from sctidy.plot_data import _make_plot_data as make_plot_data
        from sctidy.sample_analysis import summarize_composition
        return make_plot_data(summarize_composition(self, sample_column=sample_column,
            groupby=groupby, samples=samples, groups=groups, denominator=denominator,
            missing=missing, format=format), 'summarize_composition')

    @single_threaded
    def run_samples_clustering(self, *, route=None, reduction='pca_harmony', dims=30,
                               resolutions=None, resolution_start=0.1, resolution_end=0.9,
                               resolution_step=0.1, random_seed=42, cluster_prefix=None,
                               default_resolution=None, umap_min_dist=None, n_neighbors=None,
                               spread=None, cluster_method=None, leiden_method=None, overwrite=False,
                               inplace=False):
        """Neighbour graph, clustering at a grid of resolutions and UMAP, as the Seurat workflow
        (``FindNeighbors``, ``FindClusters``, ``RunUMAP``); one label column per resolution.

        Method form of ``sctidy.sc_workflow.run_samples_clustering`` applied to this object.

        Parameters
        ----------
        route : default None
            ``'seurat'`` (SNN graph, Seurat FindClusters, Seurat RunUMAP) or ``'scanpy'`` (scanpy
            neighbours, scanpy Leiden/Louvain, scanpy UMAP); ``None`` follows the object's workflow
            (``set_workflow``): ``'scanpy'`` under ``'scanpy_default'``, else ``'seurat'``.
        reduction : default 'pca_harmony'
            Lowercase reduction name (``'pca_harmony'`` reads ``obsm['X_pca_harmony']``).
        dims : default 30
            Positive integer; the leading ``dims`` columns are used (Seurat ``dims = 1:dims``).
        resolutions : default None
            Optional explicit sequence of unique positive resolutions; ``None`` builds the R grid
            from ``resolution_start``, ``resolution_end`` and ``resolution_step``.
        resolution_start : default 0.1
            Nonnegative first resolution of the grid (zero is dropped).
        resolution_end : default 0.9
            Last resolution of the grid (>= ``resolution_start``).
        resolution_step : default 0.1
            Positive grid step.
        random_seed : default 42
            Integer in [0, 2**31-1] for graph, clustering and UMAP.
        cluster_prefix : default None
            Optional prefix prepended to the label columns (R renames the columns instead).
        default_resolution : default None
            Resolution whose labels become the active identity (match within 1e-10); a value
            matching none warns, as in R; ``None`` keeps the last resolution.
        umap_min_dist : default None
            Positive UMAP ``min_dist``; ``None`` uses 0.3 (``'seurat'``) or 0.5 (``'scanpy'``).
        n_neighbors : default None
            ``route='scanpy'`` only: integer in [2, n_cells-1]; ``None`` uses ``min(15, n_cells -
            1)``.
        spread : default None
            ``route='scanpy'`` only: positive UMAP spread (>= ``umap_min_dist``); ``None`` uses
            1.0.
        cluster_method : default None
            Clustering algorithm; ``None`` uses the workflow's choice. ``route='seurat'``:
            ``'louvain'`` (``'seurat_default'`` workflow), ``'louvain_mlr'``, ``'slm'`` or
            ``'leiden'`` (Seurat algorithms 1-4; the other workflows). ``route='scanpy'``:
            ``'leiden'`` (default), ``'leiden_leidenalg'``, ``'louvain'`` or ``'louvain_vtraag'``
            (the last needs the ``louvain`` package).
        leiden_method : default None
            ``route='seurat'``, ``cluster_method='leiden'`` only (Seurat ``leiden_method``):
            ``'igraph'`` (weighted SNN, columns ``seurat_leiden_igraph_res_<r>``) or
            ``'leidenbase'`` (Seurat's default; unweighted, needs leidenalg); ``None`` uses
            ``'leidenbase'`` under the ``'seurat_default'`` workflow and ``'igraph'`` otherwise.
        overwrite : default False
            Bool; allow replacing existing graphs, label columns and UMAP of an earlier run.
        inplace : default False
            Bool; modify and return ``data``.

        Returns
        -------
        ``sctidy_object`` with the neighbour graph, one label column per resolution,
        ``obsm['X_umap']`` and the active identity (this object when ``inplace=True``).

        Examples
        --------
        >>> clustered = integrated.run_samples_clustering(reduction='pca_harmony', dims=30)
        """
        from sctidy.sc_workflow import run_samples_clustering
        result = run_samples_clustering(
            self, route=route, reduction=reduction, dims=dims, resolutions=resolutions,
            resolution_start=resolution_start, resolution_end=resolution_end,
            resolution_step=resolution_step, random_seed=random_seed,
            cluster_prefix=cluster_prefix, default_resolution=default_resolution,
            umap_min_dist=umap_min_dist, n_neighbors=n_neighbors, spread=spread,
            cluster_method=cluster_method, leiden_method=leiden_method, overwrite=overwrite,
            inplace=inplace)
        return self if inplace else result

    @single_threaded
    def find_all_markers(self, *, source, groupby, route=None, features=None, groups=None,
                       logfc_threshold=0.1, min_pct=None, min_diff_pct=None, only_pos=None,
                       max_cells_per_ident=None, random_seed=None, min_cells_group=3,
                       return_thresh=None, pseudocount=None, base=None, test=None,
                       adjusted_p_value_cutoff=None, final_min_log2_fc=None,
                       final_min_pct_in_group=None, final_min_pct_difference=None,
                       exclude_qc_genes=None, exclude_ensembl=None, top_n=None,
                       sample_column=None, gene_symbol_column=None):
        """route='seurat': Seurat FindAllMarkers port (test 'wilcox' via presto, 't' or 'LR'); 'scanpy': Scanpy Wilcoxon, post-ranking filters.

        Parameters
        ----------
        source : required
            Expression matrix: ``'X'``, ``'layer:<key>'`` or ``'raw'``; its feature IDs and order
            must equal the main ``var_names``.
        groupby : required
            ``obs`` column with the identities to test.
        route : default None
            ``'seurat'`` or ``'scanpy'``; the two are different algorithms with non-interchangeable
            statistics. ``None`` follows the object's workflow (``set_workflow``): ``'scanpy'``
            under ``'scanpy_default'``, else ``'seurat'``.
        features : default None
            Seurat only: restrict testing to these source feature IDs (default all).
        groups : default None
            Scanpy only: groups to test (default all observed labels); unknown labels are rejected.
        logfc_threshold : default 0.1
            Minimum ``avg_log2_fc``; Seurat: pre-test filter (signed when ``only_pos``), Scanpy:
            post-ranking filter.
        min_pct : default None
            Minimum detection rate; Seurat: pre-test on max of ``pct_1``/``pct_2`` (default 0.01);
            Scanpy: post-ranking on ``pct_1`` (default 0.1).
        min_diff_pct : default None
            Seurat only: minimum ``pct_1 - pct_2`` difference before the test (default ``-inf``).
        only_pos : default None
            Seurat only: keep only positive fold changes (default ``False``).
        max_cells_per_ident : default None
            Downsample before the test (Seurat: each side to at most this many cells, R
            ``set.seed``/``sample`` port; Scanpy: each observed group to at most this many cells,
            NumPy ``default_rng``).
        random_seed : default None
            Seed for downsampling (default 1 for Seurat, 42 for Scanpy).
        min_cells_group : default 3
            Minimum cells in a group and in its rest; Seurat skips the group with a warning, Scanpy
            raises ``ValueError``.
        return_thresh : default None
            Seurat only: drop rows with ``p_value >= return_thresh`` (default 0.01).
        pseudocount : default None
            Seurat only: pseudocount in the fold-change calculation (default 1.0).
        base : default None
            Seurat only: logarithm base of the fold change (default 2.0); other bases rename the
            column ``avg_log_fc``/``avg_log{base}_fc``.
        test : default None
            Seurat only: ``'wilcox'`` (presto Wilcoxon, default), ``'t'`` (Welch t test) or
            ``'LR'`` (logistic-regression likelihood-ratio test).
        adjusted_p_value_cutoff : default None
            Scanpy only: keep rows with ``adjusted_p_value`` below this (default 0.05).
        final_min_log2_fc : default None
            Scanpy only: keep rows with ``avg_log2_fc`` above this (default 0.25).
        final_min_pct_in_group : default None
            Scanpy only: keep rows with ``pct_1`` above this (default 0.1).
        final_min_pct_difference : default None
            Scanpy only: keep rows with ``pct_1 - pct_2`` above this (default 0.1).
        exclude_qc_genes : default None
            Scanpy only: drop mitochondrial, ribosomal, heat-shock and MALAT1 names (default
            ``True``).
        exclude_ensembl : default None
            Scanpy only: drop Ensembl-ID features (default ``False``).
        top_n : default None
            Scanpy only: keep the first ``top_n`` rows per cluster.
        sample_column : default None
            Optional ``obs`` column; appends ``n_samples_group``/``n_samples_out_group`` (samples
            with at least one cell); never changes the test.
        gene_symbol_column : default None
            Optional ``var`` column appended as ``gene_symbol`` (Scanpy QC-name exclusion matches
            on it).

        Returns
        -------
        ``pandas.DataFrame`` with ``p_value, avg_log2_fc, pct_1, pct_2, adjusted_p_value, cluster,
        gene_id`` (``adjusted_p_value`` is Bonferroni for Seurat, BH for Scanpy); the Scanpy method
        adds ``score, pct_difference, marker_score, n_cells_group, n_cells_out_group``; optional
        sample-support and ``gene_symbol`` columns; ``attrs['route']`` records the method.

        Examples
        --------
        >>> markers = obj.find_all_markers(source='layer:lognorm', groupby='celltype', route='seurat', only_pos=True)
        """
        from sctidy.sc_markers import find_all_markers
        return find_all_markers(self, source=source, groupby=groupby, route=route,
            features=features, groups=groups, logfc_threshold=logfc_threshold, min_pct=min_pct,
            min_diff_pct=min_diff_pct, only_pos=only_pos, max_cells_per_ident=max_cells_per_ident,
            random_seed=random_seed, min_cells_group=min_cells_group, return_thresh=return_thresh,
            pseudocount=pseudocount, base=base, test=test, adjusted_p_value_cutoff=adjusted_p_value_cutoff,
            final_min_log2_fc=final_min_log2_fc, final_min_pct_in_group=final_min_pct_in_group,
            final_min_pct_difference=final_min_pct_difference, exclude_qc_genes=exclude_qc_genes,
            exclude_ensembl=exclude_ensembl, top_n=top_n, sample_column=sample_column,
            gene_symbol_column=gene_symbol_column)

    @single_threaded
    def run_nichenet(self, *, source, groupby, receiver, condition_column, condition_oi,
                    condition_reference, sender='all', species=DEFAULT_SPECIES, prior=None,
                    cache_dir=None, expression_pct=0.10, log2_fc_cutoff=0.25, regulation='DE',
                    filter_top_ligands=True, top_n_ligands=30, top_n_targets=200,
                    cutoff_visualization=0.33):
        """Port of nichenetr ``nichenet_seuratobj_aggregate``: expressed genes per cell type, receiver
        condition DE (Seurat ``FindMarkers`` port, wilcox, ``logfc.threshold = 0.1``, Bonferroni;
        genes with ``adjusted_p_value <= 0.05`` and the fold-change rule form the gene set),
        potential ligands with expressed receptors, ligand activities ranked by ``aupr_corrected``,
        ligand-target and ligand-receptor links, and sender DE log fold changes of the potential
        ligands. No plots are produced.

        Method form of ``sctidy.sc_nichenet.run_nichenet`` applied to this object.

        Parameters
        ----------
        source : required
            Expression source registered as ``kind='log1p_normalized'``.
        groupby : required
            ``obs`` column with cell types.
        receiver : required
            Receiver cell type label(s) present in ``groupby``.
        condition_column : required
            ``obs`` column with condition labels.
        condition_oi : required
            Condition label(s) of interest.
        condition_reference : required
            Reference condition label(s).
        sender : default 'all'
            ``'all'`` (every cell type), ``'undefined'`` (all genes and prior genes treated as
            sender-expressed; no sender DE) or sender cell type label(s).
        species : default DEFAULT_SPECIES
            ``'human'`` or ``'mouse'``; when omitted, human is used with a warning for mouse-like
            gene names. Selects the prior.
        prior : default None
            Dict from ``load_nichenet_prior``; ``None`` loads it from ``cache_dir``. Its manifest
            species must match.
        cache_dir : default None
            Prior cache directory used when ``prior`` is ``None``.
        expression_pct : default 0.1
            Detection fraction in ``[0, 1]`` for expressed genes; also the receiver DE ``min.pct``.
        log2_fc_cutoff : default 0.25
            Finite log2 fold-change cutoff for the receiver gene set.
        regulation : default 'DE'
            Gene-set rule: ``'DE'`` (
        filter_top_ligands : default True
            Strict bool; ``True`` follows up only the top ``top_n_ligands`` (ties kept), ``False``
            all ligands.
        top_n_ligands : default 30
            Positive integer number of top ligands.
        top_n_targets : default 200
            Positive integer ``n`` passed to ``get_weighted_ligand_target_links``.
        cutoff_visualization : default 0.33
            Quantile in ``[0, 1]`` passed as ``cutoff`` to ``prepare_ligand_target_visualization``.

        Returns
        -------
        ``sctidy_plot_dict`` with keys ``ligand_activities``, ``top_ligands``, ``top_targets``,
        ``top_receptors``, ``ligand_target_matrix``, ``ligand_target_df``,
        ``ligand_activity_matrix``, ``ligand_receptor_matrix``, ``ligand_receptor_df``,
        ``ligand_lfc_matrix``, ``sender_de``, ``receiver_de``, ``geneset_oi``,
        ``background_expressed_genes``, ``expressed_ligands``, ``expressed_receptors``,
        ``potential_ligands``, ``parameters``, ``provenance``.

        Examples
        --------
        >>> nichenet = obj.run_nichenet(source='layer:lognorm', groupby='celltype', receiver='T cell', condition_column='condition', condition_oi='stim', condition_reference='ctrl', species='human', cache_dir='nichenet_cache')
        """
        from sctidy.plot_data import _make_plot_data as make_plot_data
        from sctidy.sc_nichenet import run_nichenet
        return make_plot_data(run_nichenet(self, source=source, groupby=groupby, receiver=receiver,
            condition_column=condition_column, condition_oi=condition_oi,
            condition_reference=condition_reference, sender=sender, species=species, prior=prior,
            cache_dir=cache_dir, expression_pct=expression_pct, log2_fc_cutoff=log2_fc_cutoff,
            regulation=regulation, filter_top_ligands=filter_top_ligands, top_n_ligands=top_n_ligands,
            top_n_targets=top_n_targets, cutoff_visualization=cutoff_visualization), 'run_nichenet')


# AnnData attributes forwarded by sctidy_object (explicit list; no catch-all
# __getattr__, so typos still raise and AnnData methods are not exposed implicitly).
_ANNDATA_SETTABLE = ('X', 'obs', 'var', 'layers', 'obsm', 'varm', 'obsp', 'varp', 'uns', 'raw',
                     'obs_names', 'var_names')
_ANNDATA_READ_ONLY = ('n_obs', 'n_vars', 'shape', 'is_view')


def _forwarded(name, settable):
    def get(self):
        return getattr(self._adata, name)

    def put(self, value):
        setattr(self._adata, name, value)

    return property(get, put if settable else None,
                    doc=f'``adata.{name}`` of the wrapped AnnData' + ('' if settable else ' (read only)') + '.')


for _name in _ANNDATA_SETTABLE + _ANNDATA_READ_ONLY:
    if _name in vars(sctidy_object):
        raise RuntimeError(f'sctidy_object already defines {_name!r}')
    setattr(sctidy_object, _name, _forwarded(_name, _name in _ANNDATA_SETTABLE))
del _name
