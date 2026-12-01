"""Thin preference facade over native AnnData."""
from copy import deepcopy
import anndata as ad
import pandas as pd
from sctidy.single_cell import _copy_metadata, _validate, get_embedding, get_expression
from sctidy._species import DEFAULT_SPECIES
from sctidy._threads import single_threaded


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


class ScTidyObject:
    def __init__(self, adata, *, copy=False, validate='basic'):
        if not isinstance(adata, ad.AnnData): raise TypeError('expected native AnnData')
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
        """Keep cells satisfying all query strings/callables; NA drops the cell."""
        from sctidy.verbs import _caller_env, _filter_object
        return _filter_object(self, conditions, _caller_env(1), inplace, drop_levels)

    def arrange(self, *keys, na_position='last', inplace=False):
        """Reorder cells by metadata keys (names, col expressions, desc); NA last or first."""
        from sctidy.verbs import _arrange_object
        return _arrange_object(self, keys, inplace, na_position)

    def select(self, *columns, drop=None, inplace=False):
        """Keep chosen obs metadata columns (names/selectors); ``drop=`` excludes."""
        from sctidy.verbs import _select_object
        return _select_object(self, columns, drop, inplace, 'obs')

    def select_features(self, *columns, drop=None, inplace=False):
        """Keep chosen var (feature metadata) columns; ``drop=`` excludes."""
        from sctidy.verbs import _select_object
        return _select_object(self, columns, drop, inplace, 'var')

    def mutate(self, /, *, by=None, inplace=False, **columns):
        """Add/replace obs columns from expressions, callables, scalars or arrays."""
        from sctidy.verbs import _bool, _caller_env, _commit_obs, _mutated
        env = _caller_env(1); inplace = _bool(inplace)
        return _commit_obs(self, _mutated(self._adata.obs, columns, env, by), inplace)

    def subset(self, cells=None, features=None, *, drop_levels=False, inplace=False):
        """Seurat-style subset: cells/features as condition, IDs, selector or mask."""
        from sctidy.verbs import _bool, _caller_env, _ids_from, _subset_object
        env = _caller_env(1); inplace = _bool(inplace)
        drop_levels = _bool(drop_levels, 'drop_levels')
        obs_ids = _ids_from(cells, self._adata.obs_names, self._adata.obs, env, 'cell')
        feature_ids = _ids_from(features, self._adata.var_names, self._adata.var, env, 'feature')
        return _subset_object(self, obs_ids, feature_ids, inplace, drop_levels)

    def fetch(self, *variables, source=None, layer=None, max_values=1000000):
        """Seurat ``FetchData``: metadata, features and embedding columns by cell."""
        from sctidy.verbs import _fetch_object
        return _fetch_object(self, variables, source, layer, max_values)

    def count(self, *columns, prop=False, sort=False, name='n', drop_unused=True):
        """Cells per metadata combination; ``prop`` is within all-but-last groups."""
        from sctidy.verbs import _count
        return _count(self._adata.obs, columns, prop, sort, name, drop_unused)

    def group_by(self, *columns, drop_unused=True):
        """Grouped metadata view with ``summarise``/``count``."""
        from sctidy.verbs import GroupedFrame
        return GroupedFrame(self._adata.obs, columns, drop_unused)

    def summarise(self, /, *, by=None, **aggregations):
        """Metadata summary: one row, or one per group of the ``by`` columns."""
        from sctidy.verbs import _caller_env, _group_columns, _summarise
        frame = self._adata.obs
        columns = [] if by is None else _group_columns(frame, [by])
        return _summarise(frame, columns, True, aggregations, _caller_env(1))

    def slice_head(self, n=None, *, prop=None, by=None, order_by=None, inplace=False):
        """First ``n``/``prop`` cells per group after ``order_by``; cell order is kept."""
        from sctidy.verbs import _slice_head_object
        return _slice_head_object(self, n, prop, by, order_by, inplace)

    def slice_sample(self, n=None, *, prop=None, by=None, replace=False, random_seed=0,
                     inplace=False):
        """Random ``n``/``prop`` cells per group; cell order is kept."""
        from sctidy.verbs import _slice_sample_object
        return _slice_sample_object(self, n, prop, by, replace, random_seed, inplace)

    def distinct(self, *columns, keep='first', inplace=False):
        """Cells whose metadata ``columns`` values are not repeated."""
        from sctidy.verbs import _distinct_object
        return _distinct_object(self, columns, keep, inplace)

    def rename(self, mapping, *, inplace=False):
        """Rename obs columns ({'old': 'new'}); idents record and palettes follow."""
        from sctidy.verbs import _rename_object
        return _rename_object(self, mapping, inplace)

    def separate(self, column, into, *, sep='_', too_few='error', too_many='error', remove=True,
                 inplace=False):
        """Split the text obs ``column`` at ``sep`` into the obs columns ``into``."""
        from sctidy.verbs import _separate_object
        return _separate_object(self, column, into, sep, too_few, too_many, remove, inplace)

    def unite(self, column, *columns, sep='_', remove=True, skip_na=False, inplace=False):
        """Join obs ``columns`` into the text obs column ``column`` with ``sep``."""
        from sctidy.verbs import _unite_object
        return _unite_object(self, column, columns, sep, remove, skip_na, inplace)

    def join(self, y, /, by, *, how='left', relationship='many-to-one', suffix=None,
             inplace=False):
        """Left join table ``y`` onto the cell metadata by key columns."""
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

    def validate(self, strict=False):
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
        if source is None: source=_mapping(_record(self._adata),'defaults').get('source')
        if source is None: raise ValueError('no default source registered; provide source explicitly')
        return get_expression(self._adata,source=source,obs_ids=obs_ids,feature_ids=feature_ids,copy=copy)

    def embedding(self,name=None):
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
    def PreprocessCDS(self, *, counts_layer, method='PCA', n_dims=50, normalization_method='log',
                      use_genes=None, scaling=True, random_seed=2016, output_key=None,
                      size_factor_column='monocle3_size_factor',
                      result_key='monocle3_preprocessing', inplace=False):
        """Monocle3 preprocess_cds; see preprocess_monocle3_cds."""
        from sctidy.monocle3_preprocessing import preprocess_monocle3_cds
        return preprocess_monocle3_cds(self, counts_layer=counts_layer, method=method,
            n_dims=n_dims, normalization_method=normalization_method, use_genes=use_genes, scaling=scaling,
            random_seed=random_seed, output_key=output_key,
            size_factor_column=size_factor_column, result_key=result_key, inplace=inplace)

    @single_threaded
    def AlignCDS(self, *, reduction, alignment_group=None, alignment_k=20,
                 residual_model_formula_str=None, batch_order=None,
                 output_key='X_monocle3_aligned', result_key='monocle3_alignment', inplace=False):
        """Monocle3 align_cds; see align_monocle3_cds."""
        from sctidy.monocle3_alignment import align_monocle3_cds
        return align_monocle3_cds(self, reduction=reduction,
            alignment_group=alignment_group, alignment_k=alignment_k,
            residual_model_formula_str=residual_model_formula_str, batch_order=batch_order,
            output_key=output_key, result_key=result_key, inplace=inplace)

    @single_threaded
    def ReduceDimension(self, *, reduction, output_key='X_monocle3_umap',
                        result_key='monocle3_umap', n_neighbors=15, min_dist=0.1,
                        metric='cosine', n_dims=2, random_seed=2016, inplace=False):
        """Monocle3 reduce_dimension (UMAP); see reduce_monocle3_dimension."""
        from sctidy.monocle3_preprocessing import reduce_monocle3_dimension
        return reduce_monocle3_dimension(self, reduction=reduction,
            output_key=output_key, result_key=result_key, n_neighbors=n_neighbors,
            min_dist=min_dist, metric=metric, n_dims=n_dims, random_seed=random_seed,
            inplace=inplace)

    @single_threaded
    def ClusterCells(self, *, reduction, k=20, cluster_method='leiden', n_iter=2,
                     resolution=None, partition_adjusted_p_value_cutoff=0.05, weight=False, metric='euclidean',
                     random_seed=42, cluster_column='monocle3_clusters',
                     partition_column='monocle3_partitions', result_key='monocle3_clustering',
                     max_memory_bytes=1073741824, inplace=False):
        """Monocle3 cluster_cells; see cluster_monocle3_cells."""
        from sctidy.monocle3_clustering import cluster_monocle3_cells
        return cluster_monocle3_cells(self, reduction=reduction, k=k,
            cluster_method=cluster_method, n_iter=n_iter, resolution=resolution,
            partition_adjusted_p_value_cutoff=partition_adjusted_p_value_cutoff, weight=weight, metric=metric,
            random_seed=random_seed, cluster_column=cluster_column,
            partition_column=partition_column, result_key=result_key,
            max_memory_bytes=max_memory_bytes, inplace=inplace)

    @single_threaded
    def LearnMonocle3Graph(self, *, reduction, partitions=None, clusters=None, n_centers=None,
                           random_seed=2016, max_iter=100, tolerance=1e-05, gamma=0.5,
                           sigma=0.01, close_loop=True, prune_graph=True, minimal_branch_len=10,
                           euclidean_distance_ratio=1.0, geodesic_distance_ratio=1 / 3,
                           adjusted_p_value_cutoff=0.05, nn_k=25, orthogonal_proj_tip=False,
                           inplace=False, overwrite=False):
        """Learn SimplePPT on an explicitly selected reduction; see learn_monocle3_graph."""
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
    def OrderMonocle3Cells(self, *, root_cells=None, root_pr_nodes=None, inplace=False, overwrite=False):
        """Order cells on uns['monocle3_graph']; see order_monocle3_cells."""
        from sctidy.monocle3_trajectory import order_monocle3_cells
        return order_monocle3_cells(self, root_cells=root_cells, root_pr_nodes=root_pr_nodes,
                                    inplace=inplace, overwrite=overwrite)

    def results(self,kind,name=None):
        analyses=_mapping(_record(self._adata),'analyses')
        if kind not in analyses: raise ValueError(f'no recorded results for {kind!r}')
        value=analyses[kind]
        if name is not None:
            if not isinstance(value,dict) or name not in value: raise ValueError(f'no result {name!r}')
            value=value[name]
        return deepcopy(value)

    @single_threaded
    def SetIdents(self,column,*,levels=None,ordered=None,inplace=False):
        """Choose categorical identities; plain numeric labels require explicit conversion.

        Existing numeric categorical levels are preserved when levels is omitted.
        Explicit levels must be a sequence of nonempty string labels.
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
        target = self if inplace else ScTidyObject(self._adata, copy=True)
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
    def SetDefaultSource(self,source,*,inplace=False):
        if not isinstance(inplace,bool): raise TypeError('inplace must be bool')
        if source=='X': exists=self._adata.X is not None
        elif source=='raw': exists=self._adata.raw is not None
        elif isinstance(source,str) and source.startswith('layer:'): exists=source[6:] in self._adata.layers
        else: exists=False
        if not exists: raise ValueError(f'source {source!r} has no physical matrix')
        r=_record(self._adata); sources=_mapping(r,'sources'); defaults=_mapping(r,'defaults')
        if source in sources and not isinstance(sources[source],dict): raise ValueError(f'invalid source registration for {source!r}')
        target = self if inplace else ScTidyObject(self._adata, copy=True)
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
    def SummarizeCelltypeStateExpression(self, *, source, group_1, group_2,
            cell_type_column, state_column, sample_column, expression_scale,
            normalization_method, size_factor_column, pseudocount, feature_ids=None, max_values=1000000):
        """Return descriptive expression tables without changing this object."""
        from sctidy.sc_expression_comparison import summarize_celltype_state_expression
        return summarize_celltype_state_expression(self, source=source, group_1=group_1,
            group_2=group_2, cell_type_column=cell_type_column, state_column=state_column,
            sample_column=sample_column, expression_scale=expression_scale,
            normalization_method=normalization_method, size_factor_column=size_factor_column,
            pseudocount=pseudocount, feature_ids=feature_ids, max_values=max_values)

    @single_threaded
    def SummarizeStateExpression(self, *, source, state_values, state_column,
            sample_column, expression_scale, normalization_method, size_factor_column,
            pseudocount, feature_ids=None, max_values=1000000):
        """Return cell-weighted pooled and observed sample/group means."""
        from sctidy.sc_expression_comparison import summarize_state_expression
        return summarize_state_expression(self, source=source, state_values=state_values,
            state_column=state_column, sample_column=sample_column,
            expression_scale=expression_scale, normalization_method=normalization_method,
            size_factor_column=size_factor_column, pseudocount=pseudocount,
            feature_ids=feature_ids, max_values=max_values)

    @single_threaded
    def SummarizeClusterTransitions(self, *, prefix='scanpy_leiden_res_', reduction='umap', dims=(0, 1)):
        """Read-only native nodes/edges tables; see sc_cluster_visualization."""
        from sctidy.sc_cluster_visualization import summarize_cluster_transitions
        return summarize_cluster_transitions(self, prefix=prefix, reduction=reduction, dims=dims)

    @single_threaded
    def PlotSeuratClustreeOverlay(self, *, prefix='seurat_louvain_res_', reduction='umap',
                                  components=(0, 1), library_column=None, **plot_options):
        """prepare_clustree_overlay then plot_seurat_clustree_overlay; returns the plot."""
        from sctidy.sc_clustree_plotting import plot_seurat_clustree_overlay, prepare_clustree_overlay
        prepared = prepare_clustree_overlay(self, prefix=prefix, reduction=reduction,
                                            components=components, library_column=library_column)
        return plot_seurat_clustree_overlay(prepared, **plot_options)

    @single_threaded
    def TransferCellLabels(self, source, *, columns, overwrite=True,
                           unmatched='keep', source_only='error',
                           missing_labels='error', inplace=False,
                           output_column=None, fallback_column=None):
        """Delegate exact shared-barcode annotation transfer lazily."""
        from sctidy.sc_annotation_transfer import transfer_cell_labels
        return transfer_cell_labels(self, source, columns=columns, overwrite=overwrite,
            unmatched=unmatched, source_only=source_only,
            missing_labels=missing_labels, inplace=inplace,
            output_column=output_column, fallback_column=fallback_column)

    @single_threaded
    def PredictCellLabels(self, reference, *, label_column, reference_source,
                          query_source, same_scale, scale_description, features=None,
                          n_components=30, n_neighbors=15, min_support=None,
                          min_score_margin=None, max_dense_bytes=268435456, random_seed=42):
        """Predict query labels from a reference without changing either object."""
        from sctidy.sc_label_prediction import predict_cell_labels
        return predict_cell_labels(reference, self, label_column=label_column,
            reference_source=reference_source, query_source=query_source,
            same_scale=same_scale, scale_description=scale_description, features=features,
            n_components=n_components, n_neighbors=n_neighbors, min_support=min_support,
            max_dense_bytes=max_dense_bytes, random_seed=random_seed,
            min_score_margin=min_score_margin)

    @single_threaded
    def FindTransferAnchors(self, reference, *, features=None, reference_source, query_source,
                            normalization_method='LogNormalize', reduction='pcaproject',
                            expression_scale, n_pcs=30, k_anchor=5, k_score=30, k_filter=None,
                            l2_norm=True, nn_method='exact', approx_pca=False,
                            max_dense_bytes=268435456):
        """Find native Seurat 5.4.0 exact-mode anchors with self as query."""
        from sctidy.sc_anchor_transfer import find_transfer_anchors
        return find_transfer_anchors(reference, self, features=features,
            reference_source=reference_source, query_source=query_source,
            normalization_method=normalization_method, reduction=reduction,
            expression_scale=expression_scale, n_pcs=n_pcs, k_anchor=k_anchor, k_score=k_score,
            k_filter=k_filter, l2_norm=l2_norm, nn_method=nn_method, approx_pca=approx_pca,
            max_dense_bytes=max_dense_bytes)

    @single_threaded
    def ApplyCellLabelPrediction(self, predictions, *, prefix='label_prediction_',
                                 overwrite=False, inplace=False):
        """Apply a separately reviewed prediction table to this object."""
        from sctidy.sc_label_prediction import apply_cell_label_prediction
        return apply_cell_label_prediction(self, predictions, prefix=prefix,
            overwrite=overwrite, inplace=inplace)

    @single_threaded
    def SplitBySample(self, *, sample_column, missing='error', keep_metadata_columns=None):
        """Return a Python list of independent sample wrappers."""
        from sctidy.sc_sample_split import split_by_sample
        return split_by_sample(self, sample_column=sample_column, missing=missing,
                               keep_metadata_columns=keep_metadata_columns)

    @single_threaded
    def SplitByIdent(self, *, source, identity_column='sample_id', species=DEFAULT_SPECIES,
                     keep_metadata_columns=None, preserve_existing_mitochondrial=False,
                     run_qc=False, qc_columns=('nFeature_RNA', 'nCount_RNA', 'pct_mt'), n_mads=4,
                     directions=('both', 'both', 'higher'), log_columns=('nFeature_RNA', 'nCount_RNA'),
                     return_qc_report=False):
        """Return a dict of R split_seurat_by_ident-style sample wrappers."""
        from sctidy.sc_sample_split import split_by_ident
        return split_by_ident(self, source=source, identity_column=identity_column, species=species,
                              keep_metadata_columns=keep_metadata_columns,
                              preserve_existing_mitochondrial=preserve_existing_mitochondrial,
                              run_qc=run_qc, qc_columns=qc_columns, n_mads=n_mads, directions=directions,
                              log_columns=log_columns, return_qc_report=return_qc_report)

    @single_threaded
    def RenameCellsToBarcode(self):
        """Return a copy whose cell names are their terminal barcodes."""
        from sctidy.sc_sample_split import rename_cells_to_barcode
        return rename_cells_to_barcode(self)

    @single_threaded
    def RemoveCellPrefix(self, *, prefix=None, identity_column='sample_id'):
        """Return a copy with sample prefixes removed from cell names."""
        from sctidy.sc_sample_split import remove_cell_prefix
        return remove_cell_prefix(self, prefix=prefix, identity_column=identity_column)

    @single_threaded
    def RunSubclusterWorkflow(self, *, mode, groupby, groups, resolutions,
                              random_seed=42, **route_parameters):
        """Return an independent child via the explicit direct/rerun engine."""
        from sctidy.sc_subcluster import run_subcluster_workflow
        return run_subcluster_workflow(self, mode=mode, groupby=groupby,
            groups=groups, resolutions=resolutions, random_seed=random_seed,
            **route_parameters)

    @single_threaded
    def RunClustering(self, *, reduction='pca_harmony', resolutions=(0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9),
                      n_pcs=None, neighbors_key='neighbors', cluster_method='leiden',
                      cluster_prefix=None, umap_key='umap',
                      n_neighbors=15, min_dist=0.5, spread=1.0, random_seed=0,
                      default_resolution=None, identity_column=None, overwrite=False, inplace=False):
        """Delegate transactional clustering; see sc_clustering.run_clustering."""
        from sctidy.sc_clustering import run_clustering
        return run_clustering(self, reduction=reduction, resolutions=resolutions, n_pcs=n_pcs,
            neighbors_key=neighbors_key, cluster_method=cluster_method,
            cluster_prefix=cluster_prefix, umap_key=umap_key,
            n_neighbors=n_neighbors, min_dist=min_dist, spread=spread, random_seed=random_seed,
            default_resolution=default_resolution, identity_column=identity_column,
            overwrite=overwrite, inplace=inplace)

    @single_threaded
    def RunHarmony(self, *, batch_column, reduction='pca', key_added='X_pca_harmony',
                   random_seed=0, theta=None, lamb=None, sigma=0.1, n_clusters=None,
                   max_iter_harmony=10, max_iter_kmeans=20, epsilon_harmony=None,
                   epsilon_cluster=1e-5, backend='harmonypy', overwrite=False, inplace=False):
        """Delegate explicit embedding integration; see sc_integration.run_harmony."""
        from sctidy.sc_integration import run_harmony
        return run_harmony(self, batch_column=batch_column, reduction=reduction,
                           key_added=key_added, random_seed=random_seed, theta=theta,
                           lamb=lamb, sigma=sigma, n_clusters=n_clusters,
                           max_iter_harmony=max_iter_harmony, max_iter_kmeans=max_iter_kmeans,
                           epsilon_harmony=epsilon_harmony, epsilon_cluster=epsilon_cluster,
                           backend=backend, overwrite=overwrite, inplace=inplace)

    @single_threaded
    def IntegrateLayers(self, *, source, batch_column, method='cca', reduction='pca',
                        features=None, dims=30, k_anchor=5, k_score=30, k_filter=None,
                        max_features=200, l2_norm=True, dims_to_integrate=None, k_weight=100,
                        sd_weight=1., reference=None, sample_tree=None, preserve_order=False,
                        weight_reduction=None, normalization_method='LogNormalize',
                        nn_method='exact', key_added=None, overwrite=False, inplace=False,
                        max_dense_bytes=4294967296):
        """Delegate Seurat 6.0.1 CCA/RPCA integration; see sc_seurat_integration.run_seurat_integration."""
        from sctidy.sc_seurat_integration import run_seurat_integration
        return run_seurat_integration(
            self, source=source, batch_column=batch_column, method=method, reduction=reduction,
            features=features, dims=dims, k_anchor=k_anchor, k_score=k_score, k_filter=k_filter,
            max_features=max_features, l2_norm=l2_norm, dims_to_integrate=dims_to_integrate,
            k_weight=k_weight, sd_weight=sd_weight, reference=reference, sample_tree=sample_tree,
            preserve_order=preserve_order, weight_reduction=weight_reduction,
            normalization_method=normalization_method, nn_method=nn_method, key_added=key_added,
            overwrite=overwrite, inplace=inplace, max_dense_bytes=max_dense_bytes)

    @single_threaded
    def SCTransform(self, *, source, library_column=None, n_cells=5000, n_genes=2000, min_cells=5,
                    variable_features_n=3000, variable_features_rv_th=1.3, clip_range=None,
                    do_correct_umi=True, do_center=True, do_scale=False, vars_to_regress=None,
                    conserve_memory=False, residual_features=None, return_only_var_genes=True,
                    random_seed=1448145, key_added='sct', max_dense_bytes=4294967296,
                    chunk_size=None, inplace=False, overwrite=False):
        """Delegate Seurat 6.0.1 SCTransform(vst.flavor="v2"); see sc_sctransform.run_sctransform."""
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
    def PrepareVelocityInput(self, velocity_data, *, source, spliced_source,
                             unspliced_source, obs_ids=None, feature_ids=None,
                             barcode_map=None, cell_policy='exact', gene_policy='exact',
                             overwrite=False, inplace=False):
        """Attach aligned counts on a copy; no velocity inference or saving."""
        from sctidy.velocity_analysis import prepare_velocity_input
        return prepare_velocity_input(
            self, velocity_data, source=source, spliced_source=spliced_source,
            unspliced_source=unspliced_source, obs_ids=obs_ids, feature_ids=feature_ids,
            barcode_map=barcode_map, cell_policy=cell_policy, gene_policy=gene_policy,
            overwrite=overwrite, inplace=inplace)

    @single_threaded
    def RunVelocity(self, *, method='scvelo', n_jobs=1, random_seed=42,
                    min_shared_counts=20, n_top_genes=2000, n_pcs=30, n_neighbors=30,
                    dynamical=False, counts_source='layer:counts', overwrite=False, inplace=False):
        """Delegate copy-only stochastic velocity; inplace=True is always rejected; only ``n_jobs=1`` is supported in this release."""
        from sctidy.velocity_analysis import run_velocity
        return run_velocity(self, method=method, n_jobs=n_jobs, random_seed=random_seed,
            min_shared_counts=min_shared_counts, n_top_genes=n_top_genes, n_pcs=n_pcs,
            n_neighbors=n_neighbors, dynamical=dynamical, counts_source=counts_source,
            overwrite=overwrite, inplace=inplace)

    @single_threaded
    def PlotRnaVelocity(self, *, color, plot='stream', reduction='umap', smooth=0.8, min_mass=1.0):
        """Read-only scVelo plot(s) on a detached copy; see velocity_analysis."""
        from sctidy.velocity_analysis import plot_rna_velocity
        return plot_rna_velocity(self, color=color, plot=plot, reduction=reduction, smooth=smooth,
            min_mass=min_mass)

    @single_threaded
    def PlotVelocityResult(self, *, method, annotation_column, smooth=0.8, min_mass=1.0,
                           time_cmap='coolwarm'):
        """Read-only method-specific velocity panels; see velocity_analysis."""
        from sctidy.velocity_analysis import plot_velocity_result
        return plot_velocity_result(self, method=method, annotation_column=annotation_column,
            smooth=smooth, min_mass=min_mass, time_cmap=time_cmap)

    @single_threaded
    def RunCellRankTransition(self, *, expression_source='layer:Ms', velocity_source='layer:velocity',
                              neighbors_key='neighbors', backward=False, n_jobs=1, random_seed=42,
                              transition_key='cellrank_transition', overwrite=False, inplace=False):
        """Delegate deterministic CPU transition calculation on a copy; only ``n_jobs=1`` is supported in this release."""
        from sctidy.cellrank_analysis import run_cellrank_transition
        return run_cellrank_transition(self, expression_source=expression_source,
            velocity_source=velocity_source, neighbors_key=neighbors_key, backward=backward,
            n_jobs=n_jobs, random_seed=random_seed, transition_key=transition_key,
            overwrite=overwrite, inplace=inplace)

    @single_threaded
    def RunCellRankFate(self, *, terminal_states, transition_key='cellrank_transition',
                       n_jobs=1, overwrite=False, inplace=False):
        """Delegate direct absorption probabilities for user-specified terminal barcodes; only ``n_jobs=1`` is supported in this release."""
        from sctidy.cellrank_analysis import run_cellrank_fate
        return run_cellrank_fate(self, terminal_states=terminal_states,
            transition_key=transition_key, n_jobs=n_jobs, overwrite=overwrite, inplace=inplace)

    @single_threaded
    def PlotCellRankResult(self):
        """Read-only terminal-state and fate-probability figures; see cellrank_analysis."""
        from sctidy.cellrank_analysis import plot_cellrank_result
        return plot_cellrank_result(self)

    @single_threaded
    def AnnotateScFeatures(self, *, species=DEFAULT_SPECIES, from_type='auto', strip_ensembl_version=False,
                           qc_feature_sets=None, overwrite=False, inplace=False):
        from sctidy.sc_features import annotate_sc_features
        return annotate_sc_features(
            self, species=species, from_type=from_type,
            strip_ensembl_version=strip_ensembl_version,
            qc_feature_sets=qc_feature_sets, overwrite=overwrite, inplace=inplace,
        )

    @single_threaded
    def CalculateQC(self, *, source, overwrite=False, inplace=False):
        from sctidy.sc_qc import calculate_qc
        return calculate_qc(self, source=source, overwrite=overwrite, inplace=inplace)

    @single_threaded
    def CalculateGeneQC(self, *, source, overwrite=False, inplace=False):
        from sctidy.sc_qc import calculate_gene_qc
        return calculate_gene_qc(self, source=source, overwrite=overwrite, inplace=inplace)

    @single_threaded
    def CalculateQCMetrics(self, *, source, overwrite=False, inplace=False):
        from sctidy.sc_qc import calculate_qc_metrics
        return calculate_qc_metrics(self, source=source, overwrite=overwrite, inplace=inplace)

    @single_threaded
    def PreviewQC(self, *, method='mad', thresholds=None, qc_columns=None,
                  batch_column=None, n_mads=4, directions=None, log_columns=None,
                  min_cells=3, missing='drop'):
        from sctidy.sc_qc import preview_qc
        return preview_qc(self, method=method, thresholds=thresholds, qc_columns=qc_columns,
            batch_column=batch_column, n_mads=n_mads, directions=directions,
            log_columns=log_columns, min_cells=min_cells, missing=missing)

    @single_threaded
    def FilterQC(self, *, method='mad', thresholds=None, qc_columns=None,
                 batch_column=None, n_mads=4, directions=None, log_columns=None,
                 min_cells=3, missing='drop', overwrite=False, inplace=False, return_type='object'):
        from sctidy.sc_qc_filter import filter_qc
        result = filter_qc(
            self, method=method, thresholds=thresholds, qc_columns=qc_columns,
            batch_column=batch_column, n_mads=n_mads, directions=directions,
            log_columns=log_columns, min_cells=min_cells, missing=missing,
            overwrite=overwrite, inplace=inplace, return_type=return_type,
        )
        return result

    @single_threaded
    def CallDropletCells(self, *, raw_droplets, source, library_column,
                         lower=100, retain=float('inf'), null_model='multinomial',
                         n_iter=10000, random_seed=42, batch_size=256, test_ambient=False):
        from sctidy.sc_cell_calling import call_droplet_cells
        return call_droplet_cells(self, raw_droplets=raw_droplets, source=source,
            library_column=library_column, lower=lower, retain=retain,
            null_model=null_model, n_iter=n_iter, random_seed=random_seed,
            batch_size=batch_size, test_ambient=test_ambient)

    @single_threaded
    def RunScrublet(self, *, source, library_column, n_prin_comps=30,
                    n_neighbors=None, sim_doublet_ratio=2.0,
                    expected_doublet_rate=0.1, threshold=None, min_cells=30,
                    random_seed=42, overwrite=False, inplace=False):
        from sctidy.sc_doublets import run_scrublet
        return run_scrublet(self, source=source, library_column=library_column,
            n_prin_comps=n_prin_comps, n_neighbors=n_neighbors,
            sim_doublet_ratio=sim_doublet_ratio,
            expected_doublet_rate=expected_doublet_rate, threshold=threshold,
            min_cells=min_cells, random_seed=random_seed, overwrite=overwrite, inplace=inplace)

    @single_threaded
    def RunScDblFinder(self, *, source, library_column, expected_doublet_rate=None,
                       cluster_column=None, n_features=1352, n_components=20,
                       n_artificial=None, n_iter=3, min_cells=30, random_seed=42,
                       n_jobs=1, overwrite=False, inplace=False):
        """Delegate to ``sc_doublets.run_scdblfinder``; only ``n_jobs=1`` is supported in this release."""
        from sctidy.sc_doublets import run_scdblfinder
        return run_scdblfinder(self, source=source, library_column=library_column,
            expected_doublet_rate=expected_doublet_rate, cluster_column=cluster_column,
            n_features=n_features, n_components=n_components, n_artificial=n_artificial,
            n_iter=n_iter, min_cells=min_cells, random_seed=random_seed,
            n_jobs=n_jobs, overwrite=overwrite, inplace=inplace)

    @single_threaded
    def RemoveDoublets(self, *, method='auto', unassessed='keep', inplace=False):
        from sctidy.sc_doublets import remove_doublets
        return remove_doublets(self, method=method, unassessed=unassessed, inplace=inplace)

    @single_threaded
    def FlagSCQC(self, *, method='mad', thresholds=None, qc_columns=None,
                 batch_column=None, n_mads=4, directions=None, log_columns=None,
                 min_cells=3, missing='error', review_metrics=None,
                 overwrite=False, inplace=False):
        from sctidy.sc_qc_flags import flag_sc_qc
        return flag_sc_qc(
            self, method=method, thresholds=thresholds, qc_columns=qc_columns,
            batch_column=batch_column, n_mads=n_mads, directions=directions,
            log_columns=log_columns, min_cells=min_cells, missing=missing,
            review_metrics=review_metrics, overwrite=overwrite, inplace=inplace,
        )

    @single_threaded
    def FilterFlaggedCells(self, *, flag_column='qc_flag', review_column='qc_review',
                           exclude_review=False, sample_column=None,
                           overwrite=False, inplace=False):
        from sctidy.sc_qc_flags import filter_flagged_cells
        return filter_flagged_cells(
            self, flag_column=flag_column, review_column=review_column,
            exclude_review=exclude_review, sample_column=sample_column,
            overwrite=overwrite, inplace=inplace,
        )

    @single_threaded
    def SummarizeCellRetention(self, *, sample_column=None):
        from sctidy.sc_qc_flags import summarize_cell_retention
        return summarize_cell_retention(self, sample_column=sample_column)

    @single_threaded
    def AnnotateCellsManual(self, *, groupby, mapping, column, evidence=None,
                            unmapped='uncertain', uncertain_label='Uncertain',
                            overwrite=True, inplace=False):
        from sctidy.sc_annotation import annotate_cells_manual
        return annotate_cells_manual(
            self, groupby=groupby, mapping=mapping, column=column, evidence=evidence,
            unmapped=unmapped, uncertain_label=uncertain_label,
            overwrite=overwrite, inplace=inplace,
        )

    @single_threaded
    def SummarizeCelltypeQC(self, *, sample_column, cell_type_column,
                            qc_flag_column='qc_flag', qc_review_column='qc_review',
                            qc_missing_column='qc_missing',
                            doublet_column='scrublet_class', missing='error'):
        from sctidy.sc_annotation import summarize_celltype_qc
        return summarize_celltype_qc(
            self, sample_column=sample_column, cell_type_column=cell_type_column,
            qc_flag_column=qc_flag_column, qc_review_column=qc_review_column,
            qc_missing_column=qc_missing_column, doublet_column=doublet_column,
            missing=missing,
        )

    @single_threaded
    def CheckScInput(self, *, source=None, sample_column=None, library_column=None,
                     gene_symbol_column=None, species=None, cell_calling='unknown'):
        from sctidy.sc_input import check_sc_input
        return check_sc_input(self, source=source, sample_column=sample_column,
                              library_column=library_column, gene_symbol_column=gene_symbol_column,
                              species=species, cell_calling=cell_calling)

    @single_threaded
    def DownsampleCells(self, *, groupby, target_cells=None, fraction=None, balance_samples=False, sample_column=None, random_seed=42, rng='numpy'):
        from sctidy.sc_trajectory_input import downsample_cells
        return downsample_cells(self, groupby=groupby, target_cells=target_cells, fraction=fraction,
                                balance_samples=balance_samples, sample_column=sample_column,
                                random_seed=random_seed, rng=rng)

    @single_threaded
    def BuildTrajectoryInput(self, *, source, groupby, min_cells_expressed=20, min_mean_counts=0.1):
        from sctidy.sc_trajectory_input import build_trajectory_input
        return build_trajectory_input(self, source=source, groupby=groupby,
                                      min_cells_expressed=min_cells_expressed,
                                      min_mean_counts=min_mean_counts)

    @single_threaded
    def PrepareTrajectoryInput(self, *, source, groupby, target_cells=None, fraction=None,
                               balance_samples=False, sample_column=None, random_seed=42,
                               min_cells_expressed=20, min_mean_counts=0.1, rng='numpy'):
        from sctidy.sc_trajectory_input import prepare_trajectory_input
        return prepare_trajectory_input(self, source=source, groupby=groupby,
            target_cells=target_cells, fraction=fraction, balance_samples=balance_samples,
            sample_column=sample_column, random_seed=random_seed,
            min_cells_expressed=min_cells_expressed, min_mean_counts=min_mean_counts, rng=rng)

    @single_threaded
    def RunPAGA(self, *, groupby, neighbors_key, key_added='trajectory_paga', inplace=False):
        from sctidy.sc_trajectory import run_paga
        result = run_paga(self, groupby=groupby, neighbors_key=neighbors_key,
                          key_added=key_added, inplace=inplace)
        return self if inplace else result

    @single_threaded
    def RunDPT(self, *, root_cell, neighbors_key, n_components=10, n_dcs=10,
               random_seed=42, key_added='trajectory_dpt', inplace=False):
        from sctidy.sc_trajectory import run_dpt
        result = run_dpt(self, root_cell=root_cell, neighbors_key=neighbors_key,
                         n_components=n_components, n_dcs=n_dcs,
                         random_seed=random_seed, key_added=key_added, inplace=inplace)
        return self if inplace else result

    @single_threaded
    def SelectPseudotimeCompositionBins(self, *, pseudotime_column, groupby,
                                       sample_column=None, bin_candidates=None,
                                       min_cells_candidates=None, max_bins=40,
                                       auto_merge=True, group_order=None):
        from sctidy.sc_pseudotime_composition import select_pseudotime_composition_bins
        return select_pseudotime_composition_bins(self, pseudotime_column=pseudotime_column,
            groupby=groupby, sample_column=sample_column, bin_candidates=bin_candidates,
            min_cells_candidates=min_cells_candidates, max_bins=max_bins,
            auto_merge=auto_merge, group_order=group_order)

    @single_threaded
    def ComparePseudotimeCompositionBinSensitivity(self, *, pseudotime_column, groupby,
                                                  sample_column=None, bin_candidates=None,
                                                  min_cells_values=(10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40), max_bins=40,
                                                  auto_merge=True, group_order=None):
        from sctidy.sc_pseudotime_composition import compare_pseudotime_composition_bin_sensitivity
        return compare_pseudotime_composition_bin_sensitivity(self,
            pseudotime_column=pseudotime_column, groupby=groupby, sample_column=sample_column,
            bin_candidates=bin_candidates, min_cells_values=min_cells_values, max_bins=max_bins,
            auto_merge=auto_merge, group_order=group_order)

    @single_threaded
    def ApplyPseudotimeCompositionBins(self, *, binning, pseudotime_column, groupby,
                                      sample_column=None, group_order=None):
        from sctidy.sc_pseudotime_composition import apply_pseudotime_composition_bins
        return apply_pseudotime_composition_bins(self, binning=binning,
            pseudotime_column=pseudotime_column, groupby=groupby,
            sample_column=sample_column, group_order=group_order)

    @single_threaded
    def CalculateGeneScoreCorrelation(self, gene_vec1, gene_vec2, *, score_names=('score1', 'score2'),
                                       source='X', groupby=None, sample_column=None,
                                       correlation_method='spearman', max_rank=1500,
                                       facet_column=None):
        from sctidy.gene_score_correlation import calculate_gene_score_correlation
        return calculate_gene_score_correlation(self, gene_vec1, gene_vec2, score_names=score_names,
            source=source, groupby=groupby, sample_column=sample_column,
            correlation_method=correlation_method, max_rank=max_rank, facet_column=facet_column)

    def __repr__(self):
        head = f"ScTidyObject(cells={self._adata.n_obs}, features={self._adata.n_vars})"
        return '\n'.join([head] + [f'{label}: {text}' for label, text in _summary_rows(self._adata)])

    def _repr_html_(self):
        from html import escape
        rows = ''.join(f'<tr><th style="text-align:left;padding:0 8px 0 0;vertical-align:top">'
                       f'{escape(label)}</th><td style="text-align:left">{escape(text)}</td></tr>'
                       for label, text in _summary_rows(self._adata))
        return (f'<div style="border:1px solid #ccc;border-radius:4px;padding:6px 10px;'
                f'display:inline-block;font-family:monospace;font-size:12px">'
                f'<div style="font-weight:bold;margin-bottom:4px">ScTidyObject '
                f'{escape(str(self._adata.n_obs))} cells &times; {escape(str(self._adata.n_vars))} features'
                f'</div><table style="border-collapse:collapse">{rows}</table></div>')

    def History(self):
        """Recorded analysis history as a DataFrame; see sctidy.history.get_history."""
        from sctidy.history import get_history
        return get_history(self)

    def MethodsText(self):
        """English Methods text for the recorded history; see sctidy.history.methods_text."""
        from sctidy.history import methods_text
        return methods_text(self)

    @single_threaded
    def NormalizeData(self, *, source, target_sum=10000.0, layer='lognorm', set_x=False, flavor='scanpy', overwrite=False, inplace=False):
        from sctidy.scanpy_workflow import normalize_log1p
        result = normalize_log1p(self, source=source, target_sum=target_sum, layer=layer, set_x=set_x, flavor=flavor, overwrite=overwrite, inplace=inplace)
        return self if inplace else result

    @single_threaded
    def MarkLowExpression(self, *, source, min_cells=3, min_counts=0, key_added='low_expression', overwrite=False, inplace=False):
        from sctidy.scanpy_workflow import mark_low_expression
        result = mark_low_expression(self, source=source, min_cells=min_cells, min_counts=min_counts, key_added=key_added, overwrite=overwrite, inplace=inplace)
        return self if inplace else result

    @single_threaded
    def FindVariableFeatures(self, *, source, flavor, n_top_genes, batch_column=None, n_bins=20, span=0.3, batch_combine='scanpy', overwrite=False, inplace=False):
        from sctidy.scanpy_workflow import select_highly_variable
        result = select_highly_variable(self, source=source, flavor=flavor, n_top_genes=n_top_genes, batch_column=batch_column, n_bins=n_bins, span=span, batch_combine=batch_combine, overwrite=overwrite, inplace=inplace)
        return self if inplace else result

    @single_threaded
    def ScaleData(self, *, source, layer='scaled', zero_center=True, max_value=None, mask_var=None, allow_dense=False, max_dense_bytes=1_000_000_000, flavor='scanpy', vars_to_regress=None, overwrite=False, inplace=False):
        from sctidy.scanpy_workflow import scale_data
        result = scale_data(self, source=source, layer=layer, zero_center=zero_center, max_value=max_value, mask_var=mask_var, allow_dense=allow_dense, max_dense_bytes=max_dense_bytes, flavor=flavor, vars_to_regress=vars_to_regress, overwrite=overwrite, inplace=inplace)
        return self if inplace else result

    @single_threaded
    def AddModuleScore(self, *, source, features, pool=None, n_bins=24, n_ctrl=100, random_seed=1,
                       split_column=None, overwrite=False, inplace=False):
        from sctidy.sc_cell_cycle import add_module_score
        result = add_module_score(self, source=source, features=features, pool=pool, n_bins=n_bins,
            n_ctrl=n_ctrl, random_seed=random_seed, split_column=split_column,
            overwrite=overwrite, inplace=inplace)
        return self if inplace else result

    @single_threaded
    def FindNeighborsSNN(self, *, reduction, n_dims=None, k_param=20, prune_snn=1 / 15,
                         key_added='snn', overwrite=False, inplace=False):
        from sctidy.sc_snn_clustering import build_snn_graph
        result = build_snn_graph(self, reduction=reduction, n_dims=n_dims, k_param=k_param,
            prune_snn=prune_snn, key_added=key_added, overwrite=overwrite, inplace=inplace)
        return self if inplace else result

    @single_threaded
    def FindClustersSNN(self, *, graph_key='snn', resolutions=0.8, algorithm=1,
                        modularity_function=1, n_start=10, n_iter=10, random_seed=0,
                        group_singletons=True, cluster_prefix=None, overwrite=False, inplace=False):
        from sctidy.sc_snn_clustering import find_snn_clusters
        result = find_snn_clusters(self, graph_key=graph_key, resolutions=resolutions,
            algorithm=algorithm, modularity_function=modularity_function, n_start=n_start,
            n_iter=n_iter, random_seed=random_seed, group_singletons=group_singletons,
            cluster_prefix=cluster_prefix, overwrite=overwrite, inplace=inplace)
        target = self if inplace else result
        # Active identities follow the last resolution column (Seurat FindClusters).
        column = target.adata.uns['sctidy']['snn_clustering']['find_snn_clusters']['columns'][-1]
        target.SetIdents(column, inplace=True)
        return target

    @single_threaded
    def CellCycleScoring(self, *, source, species=DEFAULT_SPECIES, s_genes=None, g2m_genes=None,
                         n_ctrl=None, n_bins=24, random_seed=1, split_column=None,
                         overwrite=False, inplace=False):
        from sctidy.sc_cell_cycle import score_cell_cycle
        result = score_cell_cycle(self, source=source, species=species, s_genes=s_genes,
            g2m_genes=g2m_genes, n_ctrl=n_ctrl, n_bins=n_bins, random_seed=random_seed,
            split_column=split_column, overwrite=overwrite, inplace=inplace)
        return self if inplace else result

    @single_threaded
    def RunPCA(self, *, source, n_comps=30, mask_var=None, key_added='pca', random_seed=0, overwrite=False, inplace=False):
        from sctidy.dimensionality import run_pca
        result = run_pca(self, source=source, n_comps=n_comps, mask_var=mask_var, key_added=key_added, random_seed=random_seed, overwrite=overwrite, inplace=inplace)
        return self if inplace else result

    @single_threaded
    def FindNeighbors(self, *, reduction, n_neighbors=15, n_pcs=None, key_added='neighbors', random_seed=0, overwrite=False, inplace=False):
        from sctidy.dimensionality import build_neighbors
        result = build_neighbors(self, reduction=reduction, n_neighbors=n_neighbors, n_pcs=n_pcs, key_added=key_added, random_seed=random_seed, overwrite=overwrite, inplace=inplace)
        return self if inplace else result

    @single_threaded
    def RunUMAP(self, *, neighbors_key, key_added='umap', min_dist=0.5, spread=1.0, n_components=2, random_seed=0, overwrite=False, inplace=False):
        from sctidy.dimensionality import run_umap
        result = run_umap(self, neighbors_key=neighbors_key, key_added=key_added, min_dist=min_dist, spread=spread, n_components=n_components, random_seed=random_seed, overwrite=overwrite, inplace=inplace)
        return self if inplace else result

    @single_threaded
    def FindAllMarkers(self, *, source, groupby, method='seurat', features=None, groups=None,
                       logfc_threshold=0.1, min_pct=None, min_diff_pct=None, only_pos=None,
                       max_cells_per_ident=None, random_seed=None, min_cells_group=3,
                       return_thresh=None, pseudocount=None, base=None, test=None,
                       adjusted_p_value_cutoff=None, final_min_log2_fc=None,
                       final_min_pct_in_group=None, final_min_pct_difference=None,
                       exclude_qc_genes=None, exclude_ensembl=None, top_n=None,
                       sample_column=None, gene_symbol_column=None):
        """method='seurat': Seurat FindAllMarkers port (test 'wilcox' via presto, 't' or 'LR'); 'scanpy': Scanpy Wilcoxon, post-ranking filters."""
        from sctidy.sc_markers import find_all_markers
        return find_all_markers(self, source=source, groupby=groupby, method=method,
            features=features, groups=groups, logfc_threshold=logfc_threshold, min_pct=min_pct,
            min_diff_pct=min_diff_pct, only_pos=only_pos, max_cells_per_ident=max_cells_per_ident,
            random_seed=random_seed, min_cells_group=min_cells_group, return_thresh=return_thresh,
            pseudocount=pseudocount, base=base, test=test, adjusted_p_value_cutoff=adjusted_p_value_cutoff,
            final_min_log2_fc=final_min_log2_fc, final_min_pct_in_group=final_min_pct_in_group,
            final_min_pct_difference=final_min_pct_difference, exclude_qc_genes=exclude_qc_genes,
            exclude_ensembl=exclude_ensembl, top_n=top_n, sample_column=sample_column,
            gene_symbol_column=gene_symbol_column)

    @single_threaded
    def RunNicheNet(self, *, source, groupby, receiver, condition_column, condition_oi,
                    condition_reference, sender='all', species=DEFAULT_SPECIES, prior=None,
                    cache_dir=None, expression_pct=0.10, log2_fc_cutoff=0.25, regulation='DE',
                    filter_top_ligands=True, top_n_ligands=30, top_n_targets=200,
                    cutoff_visualization=0.33):
        from sctidy.sc_nichenet import run_nichenet
        return run_nichenet(self, source=source, groupby=groupby, receiver=receiver,
            condition_column=condition_column, condition_oi=condition_oi,
            condition_reference=condition_reference, sender=sender, species=species, prior=prior,
            cache_dir=cache_dir, expression_pct=expression_pct, log2_fc_cutoff=log2_fc_cutoff,
            regulation=regulation, filter_top_ligands=filter_top_ligands, top_n_ligands=top_n_ligands,
            top_n_targets=top_n_targets, cutoff_visualization=cutoff_visualization)
