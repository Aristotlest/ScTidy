# Native clustree overlay and cell-level AUC heatmap

Both interfaces accept AnnData or sctidy_object, are read-only, use existing
metadata/embeddings/activity, return one named dict, and never show or save.
No R runtime, real research data, inference or statistical tests are involved.
Runnable synthetic example: `examples/native_clustree_auc.py`.

## Cluster overlay

`sc_clustree_plotting.prepare_clustree_overlay(data, *, prefix='seurat_leiden_igraph_res_',
reduction='umap', components=(0, 1), library_column=None)` returns `cells`,
`nodes`, `edges`, `resolutions`, and explicit embedding/library metadata.
`plot_clustree_overlay` accepts those scientific parameters plus display
options and returns those same fields plus `plot` (plotnine ggplot).

- `components` is **zero-based**, unlike R dims. Existing coordinates must be finite.
- Only columns with the literal prefix followed by a resolution token
  `[0-9]+_[0-9]+` participate (`seurat_louvain_res_0_8` -> 0.8, `_api_utils.parse_resolution`).
  Imported Seurat `RNA_snn_res.0.8` becomes `seurat_louvain_res_0_8` (or e.g.
  `seurat_leiden_igraph_res_0_8` when the Seurat command log shows that algorithm) when read
  with `rename_columns=True` (default); with `rename_columns=False` the dotted
  name is kept, is not a resolution token, and must first be renamed
  (`standardize_column_names`). Numeric resolutions must be finite and unique;
  at least two are needed. Columns are sorted numerically, not lexically.
- Nodes are cluster mean embedding positions, sized by cell count. Cluster IDs
  retain numeric zero. Missing assignments raise rather than becoming clusters.
- Directed edges join adjacent resolutions only. `n` is the cell overlap and
  `incoming_proportion = n / destination cluster size`; proportions across
  incoming edges sum to one. No p-values, pseudotime or ancestry are inferred.
- Gray cell background and cluster nodes are overlaid with directed transition
  edges, colored by source resolution and alpha-mapped to incoming
  proportion; only edges with incoming proportion strictly above `prop_filter`
  are drawn. R plot-data parity and its scope: `docs/CLUSTREE_OVERLAY.md`.
  This is not an ordinary cell scatter plot.
- `prop_filter` filters drawn edges only, not returned data. `stretch=False`
  preserves equal coordinate units; `True` allows panel distortion without
  changing coordinates. Coordinates from different resolutions are not offset.
- One capture library only. Supply `library_column` to validate exactly one
  nonmissing library; omitting it asserts the input is already one library.
  No sample/library identity is guessed and no cross-sample inference is made.

## Cell-level AUC

`sc_regulon_auc_plotting.prepare_pyscenic_auc(activity_result, data, *,
cell_type_column, ...)` returns a complete long DataFrame. The plotting wrapper
`plot_pyscenic_auc` returns `{'plot': ggplot, 'df': full_long_dataframe}`.
This is separate from group-summary/module plots. It is the only AUC heatmap
plotting entry: the older duplicate `sc_regulon_heatmap.plot_pyscenic_auc_ggplot`
(prepared-table input) and its table-preparation helper
`prepare_pyscenic_auc_heatmap` were removed.

- Input is a named numeric DataFrame, or a mapping containing `auc_matrix` or
  `auc_mtx`. Both aliases may be supplied only when identical. Both axes must
  have unique nonempty string IDs. Exactly one axis must overlap obs barcodes;
  ambiguous or absent overlap raises. Matching cells retain input AUC order
  within groups, not arbitrary sorting or positional metadata alignment.
- Unmatched cells are excluded by barcode intersection. Missing or empty-string
  matched annotations are excluded with R's warning ("N matched cells lack
  annotations and are excluded."); as in R `nzchar`, a whitespace-only label is
  a valid group. Unobserved categories are not facets.
- `cell_type_column` is explicit metadata; its name does not establish biological
  annotation validity. `group_order` puts requested observed groups first,
  appends other observed groups, and warns for absent entries.
- `top_n=None` selects all regulons by descending sample SD; ties preserve input
  row order. `top_n` is capped to the number of regulons. Explicit unique
  `regulon_names` overrides top_n, preserves request order without clustering,
  and warns for missing names (all missing raises).
- Selection precedes optional row scaling and clustering. `scale_rows=True`
  centers each row and divides by observed sample SD (ddof=1), computed with R
  `rowMeans`/`sd` long-double arithmetic so constant rows have SD exactly 0
  (pandas gives ~1e-17 and turned them into noise z-scores before 2026-11-22).
  Zero SD or fewer than two observed values use denominator one. Constant observed values become
  zero; missing values remain missing, including all-NA rows. `auc_raw` retains
  unscaled values, including valid zero. This NA support extends the R reference,
  which rejects nonfinite input. Inf and non-real/non-numeric values are rejected.
- `cluster_rows=True` requires complete finite selected scores; no imputation or
  dropping incomplete rows. Disable clustering for NA data. Clustering is R
  `cutree(hclust(dist(x, row_distance_method), row_hclust_method), k)` through
  the exact ports in `_r/hclust.py`: all R distances (euclidean, maximum,
  manhattan, canberra, binary, minkowski) and linkages (`ward_d` = R ward.D, `ward` = R ward.D2,
  single, complete, average, mcquitty, median, centroid), with R's leaf order
  and tie handling (oracle: tests/regulon/test_pyscenic_plots_r_oracle.py).
- `row_cluster_k` defaults to the observed group count and must be within the
  selected regulon count (R messages). Use an explicit k if fewer regulons are
  selected. Clusters are numbered by first occurrence along `hclust$order`.
  They are regulon row clusters, **not cell types**. Without clustering
  `cluster` is nullable NA; `cluster_number` then raises, while `row_cluster_k`
  is ignored as in R.
- `cluster_number` filters only drawn tiles after complete clustering. `df`
  still contains every selected-regulon/cell combination with `selected` flags.
- `max_plot_entries` bounds the **full returned table** before long expansion,
  including undrawn clusters. It is not a bound on all intermediate memory or
  quadratic hierarchical-clustering distance memory.
- Output columns: cell_id, regulon, auc_raw, auc_score, cell_group, cluster,
  row_order (1 = top), selected. Rows follow row_order then stable cell order.
- `legend_limits` squishes display colors only, never scores or clustering;
  None uses automatic limits. Missing tiles (Python-only NA support) use R's
  `na.value` grey50. `color_palette` follows R: `'coolwarm'`, an exact
  `grDevices::hcl.pals()` name (11 `hcl.colors`, ported in `_rplot_scales`), or
  >= 2 colours parsed like `col2rgb` (R colour names, case/blank-insensitive,
  and hex). Semi-transparent colours are rejected (boundary of the Lab ramp
  port). The fill uses R's Lab `pal_gradient_n` with `values = c(0, .5, 1)`
  for 3-colour palettes when `scale_rows=True`; drawn with `geom_raster`.
- R parity (2026-11-22, synthetic oracle vs the unchanged R script): returned
  df, raster layer data, panels, per-panel labels, fill limits/breaks/labels/
  colours and warning/error messages match. Python keeps `auc_raw`, names the
  facet column `facet_value` (R `.plot_facet`), allows NA without clustering,
  rejects a conflicting `auc_matrix`/`auc_mtx` pair and requires integer
  `max_plot_entries`. R messages that name non-existent arguments
  (`seurat_obj`, `scale_row`, `pyscenic_res`; R lines 119/148/194/202) are not
  copied.

No regulons or AUC are re-inferred, no cells are treated as biological replicates,
and no cluster labels are reinterpreted as cell types. Backed objects require
explicit materialization. Million-cell performance, pixel identity and
real-data scientific validation are not claimed.
