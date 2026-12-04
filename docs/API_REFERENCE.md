# 当前权威 API 参考

覆盖接口：UCell、manual annotation、exact barcode transfer、RCTD 默认 `overwrite=True`；overwrite 不控制 inplace。新增 `sc_annotation.annotate_clusters`（R original/unassigned 规则）、`monocle2_differential.add_monocle2_custom_group`（State 映射）、`monocle3_trajectory.map_umap_to_monocle3`（cell_id/UMAP_1/UMAP_2 CSV）、`sc_qc.add_qc_metrics`（hsa/mm pattern 百分比），均有 PascalCase 同函数别名。CSV 默认取交集且按输入 cell 顺序；inplace 要求完整覆盖，保留其他 reductions。UMAP/QC/Monocle3 的分面参数为 `facet_n_columns`，UMAP/spatial 拼图参数为 `plot_n_columns`，不保留旧 n_columns 兼容参数。公开签名以 AST [manifest](api_manifest.json) 为准。

常用入口的 source/尺度、返回类型、默认复制与 inplace 身份、overwrite/异常、seed 传播及后端逐函数核验见 [COMMON_API_SEMANTICS.md](COMMON_API_SEMANTICS.md)；附实际签名与 [线性合成教程](../examples/common_api_semantics_linear.py)。该表为限定入口合同，不代表全仓 API 审查；公开签名未更改。

## Tidy verbs on ScTidyObject metadata

`ScTidyObject.metadata`/`obj["col"]` and dplyr/Seurat-style `filter`, `arrange`, `select`,
`select_features`, `mutate`, `subset`, `fetch`, `count`, `group_by`, `summarise`,
`slice_head`, `slice_sample`, `distinct`, `rename`, `join`, `separate`, `unite` (methods, and pipeline functions
with the `col_*` selectors, the `col` column reference, the `row_*` matchers and the value functions `case_when`,
`recode`, `coalesce`, `str_c`, `n` in `sctidy.verbs`). The same functions accept pandas
DataFrames and form the DataFrame toolkit, together with the DataFrame-only `bind_rows`,
`pivot_longer` and `pivot_wider`. Non-mutating
by default; `inplace=True` returns the same wrapper. Semantics (NA handling, `@var`,
`drop=` exclusion, embedding naming, fetch ambiguity, `count(prop=True)`, `by=`,
`drop_levels`, join checks) and the R → ScTidy cheat sheet: [TIDY_VERBS.md](TIDY_VERBS.md).

## Native CellChat DB import and bounded selection

`sc_cellchat.import_cellchat_db(*, species, metadata, tables=None, directory=None)`
imports explicit official native tables without downloads or R runtime analysis.
`select_cellchat_resource(data, *, database, source, groupby, species, min_pct=0,
log_fc_cutoff=0, p_value_cutoff=0.05, only_pos=True, variable_both=True, do_fast=False,
design='one-versus-rest', memory_budget_mb=512)` implements the pinned slow
Wilcoxon branch on declared natural-log1p expression, with gene/LR evidence audits.
`infer_cellchat_native(data, *, selection, source, groupby, species, **kwargs)`
bridges selected native LR/cofactor groups to the existing RNA score path while
scaling by all DB signaling genes. Existing flattened estimator is unchanged.
`sc_cellchat_plotting.plot_cellchat_communication_dotplot(communication_table, ...)`
draws such a long table as source -> target x interaction dots (colour = probability,
area = -log10(p) capped at `max_neg_log10_p`, p = 0 floored at the smallest double);
rows with missing probability or p-value are dropped with a warning. It plots an
existing table and does not infer, filter by significance or save.
Pinned schemas, versions, unsupported branches, budget and source/installed example
boundaries: [CELLCHAT.md](CELLCHAT.md). Not full CellChat compatibility.

## Expression table to matrix

`bulk_limma.as_expression_matrix(expression_data, gene_column=0,
log_transform=False)` ports r_scripts `as_expression_matrix.R`: a gene-ID column
plus finite numeric sample columns become a new genes × samples float DataFrame,
order preserved, optional log2(x+1) on non-negative values. `gene_column` is a
name or **0-based** position (R: 1-based); float/bool gene IDs are rejected.
R oracle (sourcing the original script): relative error ≤4e-16.

## Explicit continuous-expression limma design

`bulk_limma.run_bulk_limma_design(expression_data, design, contrasts, *,
log_transform=False, log2_fc_cutoff=np.log2(1.5), p_value_cutoff=0.05,
p_value_column='fdr')` fits labelled genes × samples continuous expression
with caller-supplied samples × coefficients and coefficients × named comparisons.
Batch/numeric covariates, patient fixed effects and explicit interaction columns
enter one native OLS/contrast/eBayes chain. Exact axes, finite numeric values,
backend QR full rank and positive residual df are required. No inference from
sample names, formula parsing, TMM/voom/filtering, mixed effects, mutation or saving.
One dict returns comparison tables/plots, moderated fit, labelled coefficient
estimates/design/contrasts, residual df and provenance; no expression duplication.
Contract and R limma 3.62.2 synthetic evidence: [BULK_LIMMA.md](BULK_LIMMA.md);
runnable [example](../examples/bulk_limma_design_example.py). Existing limma
entry signatures and semantics are unchanged.

## Native general-design glmGamPoi

SCT `predictors` (glmGamPoi/nb_theta_given) and `nonreg_predictors` (four native
entries) accept explicit pandas categorical columns with deterministic treatment
contrasts, declared category order and first-level reference. Missing/unused or
one-level factors and full/library/sampled rank deficiency reject before fit;
actual schema is stored in `categorical_design` metadata. Categorical regularized
terms require `as_is=True` or `return_corrected_umi=False`, matching pinned R's
rejection of categorical median correction. Numeric-only paths are unchanged.
The four native SCT entries expose `batch_column=None`: an explicit categorical column
activates `~ (log_umi + predictors):batch + batch + 0`, with per-batch free depth
slopes even for offset/v2. Full and sampled library designs are preflighted before
any fit; original source depth, exact IDs and declared levels are preserved.
Fixed-control raw combinations and unsafe regex batch labels are rejected.
Regularization-only local exclusion/slope overrides never alter earlier sampling
or raw fits. One copied AnnData is returned, without default saving. Default R
raw stopping parity and entire upstream compatibility are not claimed. There is
no general formula parser; see [SPATIAL_SCT.md](SPATIAL_SCT.md).


`from _sct_glmgampoi_model import fit_glmgampoi` exposes native glmGamPoi
stages (1.18.0 source, validated against 1.26.0) for genes × cells counts and an explicit full-rank numeric design.
Returns one named dict with coefficients, raw NB alpha, initial/final Mu,
optional NB trend and separate QL shrinkage, axes and failure diagnostics.
`size_factors=False` prevents implicit duplicate depth correction. Formula,
ridge and subsampling are unsupported. Public SCT integration is exposed as
`spatial_sct.sctransform_glmgampoi(adata, *, source, library_column, predictors, covariates, random_seed, min_cells=5, n_cells=None, n_genes=2000, theta_regularization="od_factor", bw_adjust=3, min_variance="umi_median", res_clip_range=None, scale_factor=None, nonreg_predictors=(), do_regularize=True, exclude_poisson=True, residual_type='pearson', return_corrected_umi=True, as_is=False, do_round=True, do_pos=True, gmean_eps=1, use_geometric_mean=True, use_geometric_mean_offset=False, fix_intercept=False, fix_slope=False, batch_column=None)`. All three native entries expose these abundance switches: full-library geometric (positive finite epsilon) or arithmetic gene abundance drives actual density sampling and SCT regularization, never cell exposure. Epsilon is inactive for arithmetic abundance. Geometric offset requires an explicit fix flag and uses source eps=1. Either flag in glmGamPoi selects genuine fixed-Mu CR raw fitting; offset/v2 retain their raw estimator. Requested fixed coefficients replace smoothed values after Poisson replacement. Without smoothing these replacements are inactive. Additional regularized predictors with fix flags are rejected. `sctransform_nb_theta_given(adata, *, source, library_column, predictors, covariates, random_seed, theta_given, ...)` uses the same bounded options and requires an exact gene-keyed numeric Series/mapping (positive finite or +Inf). Its raw NB mean keeps theta fixed without alpha trend/QL; optional SCT regularization subsequently smooths theta. No R/MASS/Poisson failure fallback. See [SPATIAL_SCT.md](SPATIAL_SCT.md). 
All three native glmGamPoi SCT entries expose these options plus distinct numeric `nonreg_predictors`: full-cell fixed-theta NB with regularized logMu offset, separate coefficients/status, not OLS. Residual means combine both predictors; correction target means use regularized coefficients only. All three also accept `do_regularize=True, exclude_poisson=True`: disabling regularization fits all sampled-detection-eligible genes without SCT smoothing and forces effective n_genes=None; disabling exclusion includes Poisson candidates with the source fitted-mean theta cap. v2 overrides exclusion to TRUE and records requested/effective controls separately. See SPATIAL_SCT.md. They also expose `residual_type='pearson', return_corrected_umi=True, as_is=False, do_round=True, do_pos=True`. Deviance/none require explicit correction=False; none skips output layers and rejects OLS/explicit clipping. Correction inverts unclipped Pearson at median or per-cell regularized targets, then optional rounding/nonnegative bounding; signed/fractional derived values are not raw counts. Deviance has an explicit finite Poisson limit where pinned R gives nonfinite values. See SPATIAL_SCT.md for ordering, masks and numerical differences; upstream option coverage remains incomplete.
It returns one copied AnnData through residuals and corrected UMI: `predictors`
are regularized numeric NB latent variables with a free log10-depth slope;
`covariates` enter only post-clipping OLS. Actual uniform cell/inverse-density
gene sampling feeds fitting, followed by full-input eligible-gene regularization
and full-cell outputs. `sctransform_glmgampoi_offset` has the same budgets;
`sctransform_v2` defaults to 2000 for both budgets. Explicit Python None means
all, including v2 (unlike R v2 NULL). Libraries have local SHA256-label/PCG64
seed streams, not bitwise R streams; no runtime R or automatic saving. Corrected UMI uses the median of
every NB latent variable. Contract, coordinate-stable upstream equivalent and
default-R numerical limitations: [SPATIAL_SCT.md](SPATIAL_SCT.md).
The four native glmGamPoi SCT entries take `max_dense_bytes=4294967296` instead of
the former 1,000,000-entry output / 100,000-entry library budgets (48 bytes per
spot-gene entry, checked before fitting; never changes numbers).

## Seurat SCTransform facade

`sc_sctransform.run_sctransform(data, *, source, library_column=None, n_cells=5000,
n_genes=2000, min_cells=5, variable_features_n=3000, variable_features_rv_th=1.3,
clip_range=None, do_correct_umi=True, do_center=True, do_scale=False,
vars_to_regress=None, conserve_memory=False, residual_features=None,
return_only_var_genes=True, random_seed=1448145, key_added='sct',
max_dense_bytes=4294967296, chunk_size=None, inplace=False, overwrite=False)`
reproduces Seurat 6.0.1 `SCTransform(vst.flavor = "v2")` for one counts layer
(sctransform 0.4.3, glmGamPoi 1.26.0 reference), with R-stream step-1 cell/gene
sampling and the Seurat C++ output kernels. It returns one copied AnnData (or
ScTidyObject; `inplace=True` returns the input) with `layers['<key>_counts']`
(corrected counts), `layers['<key>_data']` (log1p), `obsm['<key>_scale_data']`
(variable features only by default), `var['<key>_*']` gene attributes and
`uns['sctidy']['sctransform'][key]`. `chunk_size` and `max_dense_bytes` are
execution parameters (bitwise-invariant results). Unsupported Seurat options
and multiple libraries raise. `ScTidyObject.SCTransform(...)` delegates. Details,
rename table and validation: [SPATIAL_SCT.md](SPATIAL_SCT.md).

## Native spatial SCT (explicit nb_offset fallback)

`spatial_sct.sctransform_nb_offset(adata, *, source, library_column, covariates, random_seed, min_cells=5)` returns one independent AnnData, preserving X/counts and metadata, with residual and corrected-UMI layers. Native sctransform 0.4.3 explicit nb_offset-compatible estimator, not glmGamPoi; no R runtime, random subsampling, automatic PCA or saving. `spatial_sct.sctransform_nb(...)` is the bounded free-slope `method='nb'` counterpart: MASS glm.nb-style alternating IRLS/theta.ml with log10(depth), SCT od_factor regularization, and explicit NumPy/IRLS differences. Neither implements glmGamPoi, v2, subsampling or GAM. Full semantics and limits: [SPATIAL_SCT.md](SPATIAL_SCT.md).

## Native RCTD (bounded full/doublet/multi modes)

`spatial_deconvolution.run_rctd` accepts explicit reference/spatial raw-count sources,
reference labels, coordinate key and one capture library.
`run_rctd_list` applies it to several slices that share one reference: it intersects the
slices' features (and any `genes`, in its order) into one gene set, takes one library per
slice (given or inferred when a slice holds exactly one), fits each slice independently with
the same seed, and returns a slice-name -> result dict. Slices are never pooled. It returns one named dict,
never changes inputs, saves files or calls R. Full-mode weights are nonnegative but
not normalized; doublet/multi weights are normalized restricted fits with search
and classification diagnostics. Excluded spots have NA. Official singlet is a
doublet classification, not a separate fitting mode. Search options are
`max_multi_types=4`, `confidence_threshold=5.0`, `doublet_threshold=20.0`.
Regression counts above 1000 per gene/spot are truncated to 1000 inside the non-bulk
likelihood/IRWLS fits exactly as spacexr 2.2.1 (`K_val`); bulk fit, platform factors,
UMI totals and filters use raw counts. `fit` records `count_cap` and `truncated_*`.
`max_dense_bytes=800_000_000` (bytes; 8 per float64 element) bounds only what is densified: the common-gene
filters and bulk use the sparse matrix, and only spots x marker-genes are made dense
(plus the feature-by-type and type-by-type summaries). It is an execution guard:
results are bit-identical for every value that does not raise.
Contract, numerical oracle deviations and runnable example: [SPATIAL_RCTD.md](SPATIAL_RCTD.md).

STARsolo plan/run 接受 `samtools='samtools'`；`fastq_to_object` 的 `samtools` 参数会透传至 STARsolo BAM quickcheck、索引与 idxstats 验证。签名清单与 `docs/api_manifest.json` 使用 `scripts.source_inventory.inventory()` 生成。

独立模块；以下清单按 AST 本地定义生成并由 inspect 回归核对。导入的函数、类（如 get_expression 在 DE 中、check_sample_design 在 paired 中）不是该模块重新导出的 API。私有下划线名称及 HVG_COLUMNS 等实现常量不构成科学 API。

参数分工：sample_column 是 obs/样本表的列选择，sample_id 是 pseudobulk 样本标识字段；groupby 是细胞分组列，group 是 DE 的一个精确组值；features 是展示请求，feature_ids 是矩阵轴选择；layer 是 normalize 的写入目标，source 是读取来源；reduction 是 neighbors 输入表示（obsm['X_<reduction>']），neighbors_key 是 UMAP/Leiden 输入图配置。

## CellPhoneDB statistical（独立接口）

```python
run_cellphonedb_statistical(data, *, source, groupby, species, counts_data, database_zip, n_permutations=1000, threshold=0.1, p_value_cutoff=0.05, n_jobs=1, random_seed=42, memory_budget_mb=None)
```

定义于 `sc_cellphonedb`，仅 human、本地数据库；source 显式选择 X/layer/raw（raw 使用自身 gene axis），
要求现有 `log1p_normalized` 登记，不执行 normalization。完整保留 native 返回与四个支持表，
不接入 facade/pipeline；统计由 CellPhoneDB 5.0.1 的原生移植 `sctidy._cellphonedb_native` 在内存中计算（不导入 cellphonedb，oracle 测试逐位一致；本版本只支持 n_jobs=1），不写临时或最终结果文件。
CPDB 5.0.1 未提供 active TF 时，两个 CellSign 空结果可能为 `pd.DataFrame` **类对象**哨兵而非实例。
`memory_budget_mb` 使用 MiB，是扫描前检查的单矩阵下界、不是硬 RSS 限制。
原生未校正 p 值不是 FDR；细胞标签置换不等于生物学重复推断。categorical shuffle 与上游 RNG 序列一致，
保留上游警告；不据此声称完整置换分布或生物结论已验证。
`tidy_cellphonedb_interactions(significant_means, *, separator='|')` 将原生宽表 significant_means 转为显著互作 long DataFrame（丢弃 NaN/0）；`plot_cellphonedb_interactions(interactions, *, top_n=20, ax=None)` 返回 top_n 最大 mean 的条形图 Axes。两者为 py_scripts `tidy_significant_interactions` / `plot_cpdb_interactions` 的移植，不保存、不改输入。
详见 [CELLPHONEDB.md](CELLPHONEDB.md)。

## Feature CV（只读描述性统计）

```python
feature_cv(data, *, source, feature_ids=None, max_values=1000000)
```

定义于 `feature_statistics`，仅内存 AnnData/ScTidyObject；显式 X/layer/raw（raw 独立 feature axis）。返回 `feature_id/n_observations/n_valid/mean/sd/cv/status` 单表；SciPy variation 使用 ddof=1、忽略 NA，有效 0 计入。零均值及不足两个有效值时 CV 为 NaN，负均值保留 signed CV 并标记 negative_mean。预算在矩阵扫描/复制前校验，CSR/CSC 仅逐 feature 有界 densify；不修改对象，不自动保存或绘图。细胞级结果仅描述异质性，不是生物学重复推断。详见 [FEATURE_STATISTICS.md](FEATURE_STATISTICS.md)。

## 基础输入检查

```python
check_sc_input(data, *, source=None, sample_column=None, library_column=None, gene_symbol_column=None, species=None, cell_calling='unknown')
```

`sc_input` 返回原生 pandas 问题表，固定列为 `severity/check/message/n_affected`；只读检查原生 AnnData 或 ScTidyObject，不推断 counts、不执行 QC/注释/doublet。`ScTidyObject.CheckScInput` 是同实现转发。完整问题语义见 [SC_INPUT_CHECK.md](SC_INPUT_CHECK.md)。

## 离线基因 ID 与 MGI 同源转换

```python
convert_gene_ids(ids, *, db_path=None, species='human', from_type='auto', strip_ensembl_version=False, target_species=None, orthology_db_path=None)
map_gene_ids(ids, *, from_type, to_type, species='human', db_path=None)
build_gene_homology_db(homology_path, crossrefs_path, phenotype_path, db_path, *, manifest_path, overwrite=False)
```

两者定义于 `gene_annotation_db`。`species` 始终表示输入（`'human'` 默认或 `'mouse'`）；`target_species` 为 `None` 或另一物种，与 `species` 相同时报错。默认同物种返回原候选表和 attrs；跨物种返回目标 SYMBOL、原生 SYMBOL、稳定标识、MGI 组键和组内 cardinality，保留重复输入与全部候选，不修改 AnnData。详见 [GENE_HOMOLOGY.md](GENE_HOMOLOGY.md)。原公开查询名称已撤销，无兼容别名。`map_gene_ids` 在 SYMBOL/ENSEMBL/ENTREZID/UNIPROT 之间互转（经 Entrez GeneID 中转；UNIPROT 仅 reviewed/Swiss-Prot），返回 `from_id`/`to_id` 长表；ENSEMBL 输入先去掉 `.版本号` 再查；未映射 ID 保留一行 `to_id` 为缺失并给一条警告。详见 [GENE_ANNOTATION_DB.md](GENE_ANNOTATION_DB.md)。

## Feature annotation（基础流程第 2 项）

```python
annotate_sc_features(data, *, species, from_type='auto', strip_ensembl_version=False, qc_feature_sets=None, overwrite=False, inplace=False)

```

`sc_features` 返回与输入同类型的 AnnData/ScTidyObject；`ScTidyObject.AnnotateScFeatures` 为同实现转发。只写主 var 五列与最新 provenance；默认独立副本，原位保留 AnnData 引用。仅使用模块目录的内部 SQLite，species 必填；ID 来自原始 var_names，不推断其他列或更改 ID。歧义与多对一 label、float64 QC flags 的 1/0/NA 语义见 [SC_FEATURE_ANNOTATION.md](SC_FEATURE_ANNOTATION.md)。低层建库/query 维护工具见 [GENE_ANNOTATION_DB.md](GENE_ANNOTATION_DB.md)。GTF/DataFrame/symbol-column/高层显式数据库路径入口已撤销；不改 CheckScInput 语义，不执行每细胞 QC。

## UCell scoring

```python
add_ucell_score(data, *, signatures, source='X', max_rank=1500, ties_method='average', missing_genes='impute', chunk_size=500, w_neg=1.0, suffix='_UCell', n_jobs=1, overwrite=True, inplace=False, store_ranks=False, ranks=None)
score_ucell_bulk(expression, *, signatures, gene_column=None, sample_metadata=None, sample_column='sample_id', groupby='groups_', max_rank=1500, ties_method='average', missing_genes='impute', chunk_size=500, w_neg=1.0, suffix='_UCell', n_jobs=1, store_ranks=False, ranks=None, overwrite=True)
```

Thin adapter over a vendored pyUCell 0.8.0 CPU backend. The backend is patched for R UCell parity: zero tie blocks get R frankv ranks when `<= max_rank`, and scores are computed in float64. It validates finite nonnegative expression, exact unique IDs, and `GENE+`/`GENE-` signature semantics; selects `X`, an existing layer, or `raw` (using raw's own feature axis). Scores are written through an isolated temporary AnnData, preserving the selected source and all unrelated metadata. CPU execution uses `device='cpu'`; negative scores are clipped to zero by the upstream backend. Default output is an independent object; `inplace=True` preserves the input container reference. Optional `store_ranks=True` stores an official genes×cells CSR record in `uns['ucell_ranks']`; `ranks=record` explicitly reuses strictly ordered axes and matching ranking metadata, never authenticating expression identity. Both rank paths require `n_jobs=1`, honoring `chunk_size` for official cell-block calls. Bulk returns the unchanged three-table dict unless `store_ranks=True` adds a `ranks` field; never returns AnnData. `overwrite` also controls object rank-storage collisions. See [UCELL_SCORING.md](UCELL_SCORING.md).

## CNV inference (infercnvpy)

```python
run_infercnv(data, *, source='X', reference_column=None, reference_categories=None, reference=None, lfc_clip=3, window_size=100, step=10, dynamic_threshold=1.5, exclude_chromosomes=('chrX', 'chrY'), chunk_size=5000, key_added='cnv', calculate_gene_values=False, n_jobs=1, overwrite=False, inplace=False)
score_cnv(data, *, groupby, reduction='cnv', key_added='cnv_score', overwrite=False, inplace=False)
score_ithgex(data, *, groupby, source='X', key_added='ithgex', overwrite=False, inplace=False)
score_ithcna(data, *, groupby, reduction='cnv', key_added='ithcna', overwrite=False, inplace=False)
```

Defined in `sc_cnv`. Thin adapters over a vendored infercnvpy 0.6.1 backend (`_vendor/infercnvpy`, BSD-3-Clause); the external infercnvpy is a test oracle only and results equal it exactly on identical inputs. Genomic positions must already be in the selected source's var (`chromosome`/`start`/`end`; nothing is downloaded); only `chr*` chromosomes except `chrM` are smoothed. `run_infercnv` writes `obsm['X_<key_added>']` (cells x windows CSR), `uns[key_added]['chr_pos']` (int window offsets) and optionally `layers['<key_added>_gene_values']`; the score functions write one float64 `obs[key_added]` column (per-group value for every cell; ITHGEX/ITHCNA give NaN for groups with < 2 cells). Same-type copy by default, `overwrite=False` rejects collisions, h5ad round-trip safe, `n_jobs=1` only. The noise threshold is per `chunk_size` cell chunk, as upstream. Upstream-to-ScTidy name mapping: [CNV_INFERENCE.md](CNV_INFERENCE.md).

## BANKSY spatial features (pybanksy)

```python
build_banksy_matrix(data, *, source, coordinate_key, lambda_value, n_neighbors=15, nbr_weight_decay='scaled_gaussian', max_m=1)
```

Defined in `spatial_banksy`. Thin adapter over a vendored pybanksy 1.3.5 feature-construction closure (`_vendor/banksy`, GPL-3.0); the external pybanksy is a test oracle only and results equal it exactly on identical inputs. Builds the BANKSY matrix (z-scored own expression and distance-weighted neighbour/AGF blocks up to `max_m`, mixed by `lambda_value`) from explicit `source` expression and 2-D `obsm[coordinate_key]` coordinates, and returns a new object of the input type (cells x `(max_m + 2) * n_features` dense float64 `X`, upstream var names and `is_nbr`/`k` plus `feature`, copied obs and coordinates, `uns['banksy']`). The input is never modified; h5ad round-trip safe; no autosave. Chain with `run_pca(..., source='X')`, `build_neighbors` and `cluster_leiden`/`run_clustering`, then `transfer_cell_labels`. Upstream-to-ScTidy mapping: [BANKSY.md](BANKSY.md).

## Spatial niches (Seurat BuildNicheAssay port)

`spatial_niche.build_niche_assay(data, *, coordinate_key, groupby, library_column=None, n_neighbors=20, n_niches=4, n_start=30, max_iter=10, random_seed=1, key_added='niches', overwrite=False, inplace=False)` ports Seurat 6.0.1 `BuildNicheAssay(fov, group.by = groupby, neighbors.k = n_neighbors, niches.k = n_niches)`: label counts over the `n_neighbors` nearest cells in `obsm[coordinate_key]` (exact Euclidean kNN, self included; Seurat's `k.param <- n - 1` rule with its warning for small libraries), Seurat sparse `ScaleData` per label column (`scale.max = 10`), and R `kmeans(nstart = 30)` (Hartigan-Wong, exact port of R 4.6.2 `kmns.f`, in `sctidy/_r_kmeans.py`) on R's `set.seed(random_seed)` stream. Writes `obs[key_added]` (categorical `'1'..n_niches`), `obsm[key_added + '_counts']`, `obsm[key_added + '_scaled']` and `uns[key_added]` (labels, k-means centres, withinss, totss, betweenss, size, iter, ifault, `n_neighbors_used`, parameters). `library_column` (ScTidy extension) restricts neighbours to each library and clusters all cells jointly. Default returns a detached object of the input type; `inplace=True` writes into the input; existing destinations require `overwrite=True`. Validated against live Seurat 6.0.1 / R 4.6.2 (`tests/test_spatial_niche_r_oracle.py`: 4 configurations with Seurat's Annoy search and with an exact RANN search, and 7 `kmeans` configurations; all outputs identical, maximum difference 0). Seurat's default neighbour search (Annoy) is approximate in general; ScTidy's is exact. Details: [SPATIAL_NICHE.md](SPATIAL_NICHE.md).

## Milo neighbourhood differential abundance (pertpy)

```python
build_milo_nhoods(data, *, neighbors_key, reduction=None, prop=0.1, random_seed=0, key_added='nhoods', overwrite=False, inplace=False)
run_milo_da(data, *, sample_column, design, nhoods_key='nhoods', model_contrasts=None, solver='pydeseq2', reml=True, max_iter=50, tol=1e-05)
annotate_milo_nhoods(data, *, groupby, nhoods_key='nhoods')
annotate_milo_nhoods_continuous(data, *, value_column, nhoods_key='nhoods')
```

Defined in `sc_milo`. Thin adapters over a vendored pertpy 1.4.0 Milo closure (`_vendor/milo`, MIT); the external pertpy is a test oracle only and results equal it on identical inputs (maximum difference 0 on the synthetic oracle tests). `build_milo_nhoods` samples `round(n_obs * prop)` index cells with `random_seed`, refines them on the reduction of an existing neighbours result and writes `obsm[key_added]` (CSR cells x neighbourhoods), bool `obs['<key>_index_cell']`/`obs['<key>_sampled_cell']`, float `obs['<key>_kth_distance']` (NaN for non-index cells) and `uns[key_added]`; same-type copy by default, `overwrite=False` rejects collisions, h5ad round-trip safe. `run_milo_da` never writes into `data` and returns `{'results': DataFrame, 'counts': AnnData}`: one row per neighbourhood with `index_cell`, `kth_distance`, `log_fc`, `log_cpm`, `p_value`, `fdr`, `spatial_fdr` (`solver='pydeseq2'`, default: PyDESeq2 likelihood-ratio path, included in `sctidy[all]`), the same plus `f_statistic` for `solver='edger'` (R miloR 2.10.0 `testNhoods` defaults reproduced on the vendored pure-Python edgeR 5.0.0 port: TMM, estimateDisp, glmQLFit(robust=TRUE, legacy=TRUE), QL F-test; needs `formulaic`, no R; agreement with R miloR in [MILO.md](MILO.md)), or `log_fc`, `log_cpm`, `se`, `t_value`, `p_value`, `<column>_variance`, `dispersion`, `log_likelihood`, `converged`, `spatial_fdr` for designs with `(1 | column)` random intercepts (negative binomial mixed model, needs `formulaic`), plus the samples x neighbourhoods count AnnData. The annotation functions return tables indexed like the DA results. Plots, neighbourhood graphs/groups and neighbourhood marker tests are not vendored. Upstream-to-ScTidy mapping: [MILO.md](MILO.md).

## Slingshot lineages and pseudotime (pyslingshot)

```python
run_slingshot(data, *, groupby, reduction, start_cluster=None, end_clusters=None, n_epochs=10, approx_points=None, key_added='slingshot', overwrite=False, inplace=False)
```

Defined in `sc_slingshot`. Thin adapter over a vendored pyslingshot 0.2.0 `Slingshot` closure (`_vendor/slingshot`, declared MIT) with its vendored pcurvepy2 0.2.1 principal curves (`_vendor/pcurvepy2`, GPL-3.0); the external packages are test oracles only and results equal them exactly on identical inputs (maximum difference 0 on the synthetic oracle tests). Fits a cluster minimum spanning tree on the `reduction` embedding with `groupby` clusters, lineages from `start_cluster` (default: first category) to the leaves, optional forced `end_clusters`, and weighted principal curves with shrinkage for `n_epochs` epochs. Writes float64 `obsm['<key>_pseudotime']` and `obsm['<key>_weights']` (cells x lineages), `obs['<key>_unified_pseudotime']` (upstream `unified_pseudotime`: last lineage containing the cell's cluster) and `uns[key_added]` (labelled lineages, tree edges, branch clusters, curves, cluster numbering, parameters). Same-type copy by default, `overwrite=False` rejects collisions, h5ad round-trip safe, no random component (no `random_seed`). At clusters with three or more child curves upstream averages in a memory-address order that varies between runs; the vendored copy uses lineage order, so all fits are deterministic. Plots and pickle IO are not vendored. Upstream-to-ScTidy mapping, the run-to-run variation and the kept end-cluster indexing quirk (avoided by the adapter's cluster numbering): [SLINGSHOT.md](SLINGSHOT.md).

## Seurat module score / cell-cycle scoring

```python
add_module_score(data, *, source, features, pool=None, n_bins=24, n_ctrl=100, random_seed=1, split_column=None, overwrite=False, inplace=False)
score_cell_cycle(data, *, source, s_genes=None, g2m_genes=None, n_ctrl=None, n_bins=24, random_seed=1, split_column=None, overwrite=False, inplace=False)
```

`sc_cell_cycle` ports Seurat 6.0.1 `AddModuleScore` / `CellCycleScoring` as `add_module_score` / `score_cell_cycle` (`ScTidyObject` wrappers `AddModuleScore`, `CellCycleScoring`). Control genes are drawn with an exact port of R's default Mersenne-Twister + Rejection `sample()` stream, so with the same `random_seed` and gene order the scores match Seurat. Expression bins follow `ggplot2::cut_number` on sequentially accumulated gene means. `split_column` scores each group separately while continuing one RNG stream, as Seurat does for `split.by`. `s_genes`/`g2m_genes` default to `CC_GENES_2019` (human symbols). `Phase` is `G1` when both scores are negative, otherwise the larger of S/G2M, with `Undecided` for ties. Default output is an independent copy, existing columns require `overwrite=True`, and the audit is in `uns['sctidy']['module_score'][<function>]`. Agreement with Seurat is checked against the R 4.6.2 fixture in `benchmarks/seurat_cell_cycle/`; it does not cover other Seurat versions or a different R `RNGkind`.

## Seurat SNN graph and Louvain/SLM clustering

```python
build_snn_graph(data, *, reduction, n_dims=None, k_param=20, prune_snn=1/15, key_added='snn', overwrite=False, inplace=False)
find_snn_clusters(data, *, graph_key='snn', resolutions=0.8, algorithm=1, modularity_function=1, n_start=10, n_iter=10, random_seed=0, group_singletons=True, cluster_prefix=None, overwrite=False, inplace=False)
run_seurat_umap(data, *, reduction='pca', dims=None, n_neighbors=30, n_components=2, metric='cosine', n_epochs=None, learning_rate=1.0, min_dist=0.3, spread=1.0, set_op_mix_ratio=1.0, local_connectivity=1, repulsion_strength=1.0, negative_sample_rate=5, a=None, b=None, random_seed=42, reduction_name='umap', overwrite=False, inplace=False)
```

`sc_snn_clustering` ports Seurat 6.0.1 `FindNeighbors` (the SNN step) and `FindClusters` for algorithms 1, 2 and 3. `ScTidyObject` wrappers are `FindNeighborsSNN` and `FindClustersSNN`.

- **`build_snn_graph`** finds exact Euclidean neighbours on `obsm['X_<reduction>'][:, :n_dims]`, with the cell itself included as in Seurat. It computes `ComputeSNN` weights `v/(2k-v)` and prunes those below `prune_snn`. Results are written to `obsp[key_added]` (SNN) and `obsp[key_added + '_nn']` (binary kNN). Seurat's default `nn.method='annoy'` is approximate, so this graph equals Seurat's with `nn.method='rann'` and only approximates the annoy graph.
- **`find_snn_clusters`** is an exact port of Seurat's C++ ModularityOptimizer: the Java `Random` stream, visiting order, tie rules, `n_start`/`n_iter`, and the `orderClustersByNNodes` renumbering. It is followed by `GroupSingletons`, which reproduces R's `set.seed(1)` tie sampling.
  - One categorical column `[{cluster_prefix}_]seurat_{algorithm}_res_{r}` is written per resolution (algorithm 1 -> `louvain`, 2 -> `louvain_mlr`, 3 -> `slm`; for example `seurat_louvain_res_0_8`); the graph key is recorded in `uns['sctidy']['cluster_columns']`, not in the name. Idents are set to the last column; no `seurat_clusters` column is written. An existing column raises unless `overwrite=True` (the message suggests `cluster_prefix`). Seurat `FindClusters` defaults to algorithm 1 (Louvain). Levels are in numeric order. Seurat's metadata column uses character-sorted levels once singletons are merged; the labels themselves are identical.
  - Leiden (algorithm 4) is not part of this port; use `sc_clustering.run_clustering` for Leiden.
- **Validation:** checked against the reference-R fixture in `benchmarks/seurat_snn_louvain/` (Seurat 6.0.1, RANN 2.6.3, R 4.6.2; regenerated 2026-11-30 with identical values). SNN weights match bitwise, and labels are identical across 19 cases per dataset on 2 datasets, plus a GroupSingletons tie case.
- **`run_seurat_umap`** takes Seurat 6.0.1 `RunUMAP(reduction=, dims=)` arguments and defaults (`umap.method='uwot'`), with R's `.` replaced by `_`. Defaults: cosine metric, 30 neighbours, `min_dist` 0.3, spectral initialisation, `random_seed` 42 (R `seed.use`); `n_epochs=None` gives 500 epochs for ≤10000 cells and 200 above, the same rule in uwot and umap-learn. The graph is built from `obsm[reduction][:, :dims]`, as Seurat does, not from a precomputed scanpy neighbour graph (that route is `dimensionality.run_umap` / `ScTidyObject.RunUMAP`). Output: `obsm['X_' + reduction_name]`, `uns[reduction_name]['params']` (a, b) and a record in `uns['sctidy']['snn_clustering']['run_seurat_umap']`.
  - Computed with umap-learn, so coordinates are not uwot's. uwot uses Annoy approximate neighbours for cosine; umap-learn uses exact neighbours below 4096 cells and NN-descent above, and the RNG and SGD details differ.
  - Validation (`tests/test_seurat_umap.py`): on a synthetic 4-cluster embedding, trustworthiness is 0.955 vs Seurat's 0.954 and silhouette 0.920 vs 0.921. The 15-nearest-neighbour overlap between Python and Seurat (0.63) is within Seurat's own seed-42 vs seed-7 overlap (0.62).

## EMT scoring（显式 caller-supplied signature）

```python
score_emt_signed_z(expression, signature, *, expression_scale, memory_budget_mb=512)
score_emt_ks(expression, signature, *, observation_unit, expression_scale, ks_method, memory_budget_mb=512)
```

定义于 `emt_scoring`，只接受 gene × observation DataFrame 和调用者本地显式 signature，无默认基因集。signed-z 为线性非负输入 log2(x+1)、跨 sample 的 ddof=1 标准化和按 gene 键对齐的 signed contribution，共用有效基因分母；常量贡献 NA。KS 不变换输入，六字段直接取 SciPy，按 CDF 方向、严格 .05、原优先级与正 tie 得分。返回 statistics/support/parameters（signed-z 另含 contributions），不保存、不绘图、不写回。MiB 预算为前置估计而非硬 RSS；保留请求 method、SciPy 版本和真实 warnings，不冒充成功算法或 R 逐值等价。不是 EMT/来源/谱系因果证据。详见 [EMT_SCORING.md](EMT_SCORING.md) 与已执行合成 Notebook `notebooks/emt_scoring_validation.ipynb`。

## Marker similarity（独立描述性接口）

```python
compare_marker_sets(query, reference, *, background, adjusted_p_value_cutoff=0.01, min_fraction=0.25, top_n=10)
```

定义于 `marker_similarity`。规范列 `cluster/gene_id/adjusted_p_value/pct_1/pct_2/avg_log2_fc`（`find_all_markers(method='seurat')` 输出列），背景必须为调用者显式声明的共同 tested genes；不猜列、不强行执行 ORA。返回 statistics/support/parameters/diagnostics；保留筛后空组及 signed FC。分项 round3 后均值 round3，无 p 值、无自动注释、无保存/图。前置输入/pairs/MiB 估计是预算而非硬 RSS。公式、NA 原因、稳定 top 与固定分母及数值容差见 [MARKER_SIMILARITY.md](MARKER_SIMILARITY.md)。

## Local ORA

`overrepresentation.enrich_gene_sets` uses local gene sets and a mandatory tested-gene background; IDs match exactly, without mapping or online lookup. It returns every size-eligible term and BH-adjusts the full eligible family including zero-overlap terms. See [OVERREPRESENTATION.md](OVERREPRESENTATION.md).

## Preranked GSEA

```python
run_preranked_gsea(ranking, *, gene_sets, min_gene_set_size=15, max_gene_set_size=500, n_permutations=1000, weight=1.0, random_seed=42, n_jobs=1)
```

Returns GSEApy's native pandas result table; `n_jobs`: only 1 is supported in this release. The ranking is a pandas Series with unique, non-empty string IDs and finite real non-boolean values; numeric object Series are converted to float64. Sorting is stable and tied scores warn. Gene sets are local mappings or GMT files with exact ID matching. Unsafe powered values and positive-weight terms with zero total hit weight are rejected before backend execution. Seed accepts the unsigned 64-bit range. Full numerical and input contract: [PRERANKED_GSEA.md](PRERANKED_GSEA.md).

### fgsea / clusterProfiler-compatible GSEA

```python
from sctidy.fgsea_gsea import fgsea_multilevel, run_fgsea_gsea
fgsea_multilevel(stats, gene_sets, *, sample_size=101, min_gene_set_size=1, max_gene_set_size=None, eps=1e-50,
                 score_type='std', gsea_param=1.0, n_perm_simple=1000, random_seed=1)
run_fgsea_gsea(ranking, *, gene_sets, term_names=None, exponent=1.0, min_gene_set_size=10,
               max_gene_set_size=500, eps=1e-10, p_value_cutoff=0.05, p_adjust_method='BH', random_seed=1,
               enrichit_seed=False, sample_size=101, n_perm_simple=1000, score_type='std', report_na=False)
```

`fgsea_multilevel` ports `fgsea::fgseaMultilevel` (fgsea 1.40.0) and returns the fgsea table (`term_id/p_value/fdr/log2err/es/nes/gene_set_size/leading_edge_genes`; fgsea `pathway`/`pval`/`padj`/`size`/`leadingEdge`, renamed at the public boundary by `FGSEA_PUBLIC_COLUMNS`; `padj` is always BH; ordered by term ID). As in fgsea 1.40, `abs(stats)^gsea_param` is scaled to integer weights summing to about 2^30 before scoring (stats that sum to zero raise `ValueError`), and the multilevel stage compares enrichment scores exactly and breaks ties with per-gene random hashes. `random_seed` is the R `set.seed` value immediately before the call: R's Mersenne-Twister stream supplies `sample.int` seeds, the C++ kernels use `boost::mt19937` with fgsea's `uid_wrapper` and an explicit Fisher-Yates shuffle, and the single-pathway permutation branch reproduces BiocParallel `SerialParam`'s L'Ecuyer-CMRG worker stream. Oracle for this function: `benchmarks/fgsea_multilevel/exporter.R` (R 4.6.2, fgsea 1.40.0, BiocParallel 1.48.0); ES/NES/sizes/leading edges are identical and p/padj/log2err agree within relative 1e-10. `run_fgsea_gsea` ports `clusterProfiler::GSEA` (clusterProfiler 4.22.0), the engine behind `gseKEGG`/`gseGO` in `run_preranked_gsea.R`, which now runs `enrichit::gsea_gson` (enrichit 0.2.7, multilevel method). The enrichit kernel is ported separately from fgsea: `std::mt19937` with libstdc++ `uniform_int_distribution`, twice as many accepted moves per level, the raw `eps`, a single RNG stream across gene-set size groups, and libstdc++ `std::sort` ordering of each level. `enrichit_seed=False` draws the engine seed with `sample.int(1e9, 1)` after `set.seed(random_seed)`; `enrichit_seed=True` uses 12345 and an integer is passed through; the value used is stored in `attrs['sctidy']['seed']`. An unsorted ranking is sorted decreasingly with a warning. Rows whose p-value cannot be estimated (for example an all-positive ranking) are NA; with a cutoff they are dropped with a warning unless `report_na=True`. Output: `term_id`, `term_description`, `gene_set_size` (clusterProfiler `ID`/`Description`/`setSize`, renamed by `GSEA_PUBLIC_COLUMNS`; rows are indexed by `term_id`), `p_value` (clusterProfiler `pvalue`), `adjusted_p_value` (`p.adjust`, method `p_adjust_method`), `q_value` (`qvalue`; `qvalue::qvalue` 2.46 port in `sctidy._qvalue`, NA when it fails), both cutoffs, order by decreasing `|nes|` (by p-value when every nes is NA), `rank`, `leading_edge`, `core_enrichment` and `log2err`. Oracle: `benchmarks/cp_gsea/exporter.R` (R 4.6.2, clusterProfiler 4.22.0, enrichit 0.2.7, qvalue 2.46.0; `tests/test_cp_gsea_r_oracle.py`): 6 kernel variants and 7 full `GSEA()` tables, string columns identical, numeric columns within relative 1e-10, warnings identical. Gene-set retrieval (KEGG/GO, SYMBOL→ENTREZID) is not part of this function. The GSEApy method above remains separate and is not fgsea-equivalent.

### Bounded offline GSEA curve plotting

```python
from sctidy.gsea_plotting import prepare_preranked_gsea_curve, plot_preranked_gsea_gene
prepare_preranked_gsea_curve(ranking, *, gene_sets, gene_set_id, weight=1.0,
                              gsea_result=None, result_format='gseapy')
plot_preranked_gsea_gene(curve, *, gene_set_id, gene_id=None, gene_label=None,
                         gene_symbol=None, species='human', show_pvalue=False, symbol_map=None)
```

这是 **offline bounded implementation**，不是完整 `clusterProfiler`/`gseaResult` 自动适配。`curve` 是全排名 DataFrame（`gene_id/rank/rank_metric/running_es/is_hit`），`curve.attrs['gene_set_id']` 必须与精确 pathway ID 匹配。prepare 复用现有 GSEApy Rust kernel，稳定降序排名，零 permutations；不计算 NES/FDR/p-value，不能把 kernel placeholder 当统计结果。不改输入 ranking、gene sets、结果表或其 attrs，不联网、不保存。

- `gsea_result=None` 保留原无结果调用行为，不新增显著性 attrs。`result_format` 无论有无表均必须显式合法，仅支持 `'gseapy'`（默认）或 `'clusterprofiler'`，不猜格式。
- 可选 `gsea_result` 只接受 pandas DataFrame：`'gseapy'` 使用原生 res2d 精确列 `Term/ES/NES/NOM p-val/FDR q-val`；`'clusterprofiler'` 使用 ScTidy `run_fgsea_gsea` 公共列 `term_id/enrichment_score/nes/p_value/adjusted_p_value`（R 导出的 `ID`/`pvalue`/`p.adjust` 须由调用者显式改名；不接受旧名 `ID`/`Description`/`setSize`/`pvalue`/`p.adjust`/`p_adjust`，报错给出新列名），可选 `term_description`（提供时选中行必须为非空字符串）。不转换 R S4 对象、不用 index 或描述代替 ID。精确 pathway ID 必须恰好选中一行；缺列、重复列、无匹配或所选 ID 重复明确报错。仅校验选中行，不要求其他行的 ID/统计合格。
- 所选 ES/NES 必须为有限实数、非 bool，不接受数字字符串；raw p 和 adjusted p 同样必须有限、非 bool 且在 `[0,1]`，NA/inf 拒绝。结果 ES 须与曲线 ES 在 `rtol=1e-7, atol=1e-9` 下匹配，否则拒绝。此检查只能防明显不一致，**不能认证完整 ranking 相同**；调用者仍须使用同一 ranking、gene sets 和 weight，也须负责外部统计来源与科学适用性。
- 绑定只新增标量 `nes/fdr/pvalue`、存在时的 `description` 及 `statistics_source`（`result_format`、所用精确 `schema`、caller-supplied 来源边界和 `es_check` 容差）；不保存整个结果表/表达矩阵、不继承其任意 attrs。既有 `backend/nperm=0` 只描述曲线内核，**不表示外部统计的 permutation 数**；外部推断方法、permutations 和 provenance 不推测或伪造。

```python
import pandas as pd
from sctidy.preranked_gsea import run_preranked_gsea

# Synthetic plumbing example only; 40 permutations are not scientific evidence.
ranking = pd.Series([5., 4., 3., 2., 1., -1., -2., -3., -4., -5.],
                    index=[str(i) for i in range(10)])
gene_sets = {'positive': ['0', '1', '3'], 'negative': ['7', '8', '9']}
result = run_preranked_gsea(ranking, gene_sets=gene_sets, min_gene_set_size=3,
                           max_gene_set_size=4, n_permutations=40, random_seed=17)
curve = prepare_preranked_gsea_curve(ranking, gene_sets=gene_sets,
                                    gene_set_id='positive', gsea_result=result)
p = plot_preranked_gsea_gene(curve, gene_set_id='positive', show_pvalue=True)
figure = p.draw()  # Caller manages figure lifetime; no attrs editing is needed.
```

- `gene_id` 保持任意 namespace 的 exact-ID marker；`gene_label` 仅改显示文本。`gene_symbol` 与 `gene_id` 互斥。提供 `symbol_map`（SYMBOL → ENTREZID 字符串或列表，等价于 R `AnnotationDbi::mapIds(multiVals = "list")` 的结果，例如从 org.Hs.eg.db/org.Mm.eg.db 导出）时只用该映射：symbol 不在其键中即 R 的 "not in the annotation database"。否则使用项目内置 `gene_annotation_db` 离线 SQLite 的 ENTREZID→SYMBOL 查询在当前 ranking 上反查（内置快照版本可能新于 R 环境的 OrgDb，需版本一致时请传入 R 导出的 `symbol_map`），匹配 SYMBOL 后保留原 exact ENTREZID；不将 SYMBOL 字符串直接当 ID、不猜 namespace/物种、不剥离版本、不转换大小写或跨物种。仅 `species='human'`（默认）/`'mouse'`；符号/Ensembl ranking 需要调用者先显式转换，或使用 exact `gene_id`。
- marker 位置是全排名 1-based rank，与是否属于 pathway 无关。警告文本与 R 相同："Gene symbol is not in the annotation database: ..."、"Gene is absent from the ranked list: ..."（均不画 marker）、"Symbol maps to multiple ranked ENTREZIDs; all positions are marked: ..."（全部标记）。返回 plotnine `Stack`（2026-11-22 起，R patchwork 的三个 gseaplot2 面板：running ES、hits + rank 色带、ranked metric + 红色虚线 marker；`plot.items` 为三个 ggplot；等高，不复现 patchwork heights c(1.5, .5, 1) 与小数 hjust）；`plot.gene_marker` 是独立 DataFrame（R attribute 列 `gene_symbol/entrez_id/rank/statistic/in_pathway`，2026-11-22 前为 `gene_id`），无有效 marker 为 `None`。SYMBOL marker 的 DataFrame attrs 保留数据库路径、版本、物种等查询 provenance；原 exact-ID marker 不伪造 symbol。
- plot 统计仅取 `curve.attrs['nes']`、`['fdr']` 或 `['adjusted_p_value']`、可选 `['p_value']`：可由上述 prepare 绑定，也可由调用者明确提供。提供任意统计字段时必须同时有 NES 与 adjusted p；`show_pvalue=True` 另外要求 raw `p_value`，缺失明确 `ValueError`；旧键 `pvalue`/`p_adjust` 报错并给出新键名。统计必须是有限实数且非 bool，p/FDR 范围为 `[0,1]`，同时提供 `fdr/adjusted_p_value` 必须一致。不从 ES、数据列、默认值或曲线形状推算统计。`show_pvalue=False` 允许完全没有统计，且不显示 raw p。可选非空字符串 `description` 用作标题，单独 description 不要求统计。
- `plot.gsea_statistics` 保留实际提供的统计字段，`plot.gsea_stat_label` 保留实际显示文本（R 格式："NES = %.3f"，FDR/p 低于 0.001 显示 "< 0.001"，否则 3 位小数；无统计为 `None`）。attrs 是调用者负责声明并确保与本 pathway/ranking 一致的 provenance 边界，本函数不认证外部推断过程。不导入 R 对象，不实现 enrichment inference，也不承诺像素等价；R 绘图数据一致性由 `tests/test_gsea_gene_trends_r_oracle.py` 验证（见 R_PLOT_MIGRATION.md 2026-11-22 节）。

## Ordered timecourse fuzzy c-means

```python
run_mfuzz(expression, *, n_clusters, m=None, min_membership=0.6, min_std=0.0, random_seed=123, error=1e-5, max_iter=1000, memory_budget_mb=512)
```

定义于 `timecourse_analysis`，独立 genes × ordered timepoints DataFrame；样本 SD（ddof=1）标准化，成熟 scikit-fuzzy 0.5.0 cmeans，m=None 使用 Schwämmle–Jensen 公式。返回单个 named dict，保留全部非恒定基因表达与软 membership，另给严格阈值 argmax core、常量排除表和诊断；标准 FPC 为 sum(u²)/N，明确不沿用参考的错误公式。拒绝 NA/inf/bool/complex，允许零与负数；无 DE、时间权重、自动选 C、绘图、保存或写回。资源估计在 dense copy 前，单位 MiB 而非硬 RSS；到迭代上限显式 warning/未认证收敛。详见 [TIMECOURSE.md](TIMECOURSE.md)。

另有 `calculate_fpc(membership)` 定义于 `timecourse_analysis`：Bezdek FPC = sum(u²)/N，要求行和为 1，1/c 为下界、不跨 c 比较。`timecourse_plotting.plot_mfuzz_clusters` 绘制 core 基因按 membership 着色的标准化 profile 分面图（标签 `Cluster k (n = core genes)`，空簇保留）；`timecourse_plotting.plot_mfuzz_fpc` 对 2..max_cluster_count 逐次聚类给出 FPC 扫描表与图（虚线标记 1/c 与最大值，最大值本身不构成选 C 依据）。绘图函数返回未绘制 ggplot，不写文件。

## GSVA

```python
run_gsva(expression, *, gene_sets, kcdf='Gaussian', weight=1.0, mx_diff=True, abs_rnk=False, min_gene_set_size=15, max_gene_set_size=1000, random_seed=42, n_jobs=1, duplicate_genes='error')
```

Runs GSEApy 1.3.2's native GSVA on a genes-by-samples DataFrame and returns a copy of the long `Name`/`Term`/`ES` result table. Exact IDs, local dict/GMT sets, Gaussian continuous expression, and Poisson nonnegative integer counts are supported. Negative inputs are rejected. There is no AnnData write, save or download. `duplicate_genes='first'` keeps the first row per ID with a warning, as in R. Rows with constant values are discarded with a warning, as in R GSVA. Rows are fed in reverse so that tie-breaking equals R `colRanks(ties.method="last")`. Agreement with R run_gsva.R (GSVA 3.0.0) is within 1e-12 for Gaussian, Poisson without ties, exact ties, constant rows and duplicates; Poisson near-ties are a boundary. Full contract: [GSVA.md](GSVA.md).

### GSVA multi-group comparison

```python
compare_gsva_groups(gsva_scores, sample_metadata, comparisons, *, adjusted_p_value_cutoff=0.05, sample_column='sample_id', groupby='groups_', pathway_column=0)
```

Defined in `gsva_analysis` as a port of R `compare_score_conditions`. It fits `~0 + group` with variance pooled across all groups and uses `makeContrasts`-style linear contrasts. The model is `lmFit → contrasts_fit → eBayes`, and each table is sorted by B as in `topTable(sort.by="B")`. Each table carries log_fc/ave_expr/t/p_value/fdr/log_odds plus term_id/regulation (R Pathway; R Direction/Significant folded into `regulation`). Agreement with R limma 3.62.2 is rtol 1e-10, with identical row order. Returns `{df, fit, design, contrasts, sample_metadata}`. See [GSVA.md](GSVA.md).

### GSVA continuous score comparison

```python
compare_score_conditions(scores, *, sample_metadata, condition, biological_unit, reference, contrast, design, descriptive=False, memory_budget_mb=512)
```

定义于 `gsva_analysis`。显式 pathways × samples 有符号连续 score；独立生物学重复或完整 subject 配对固定效应，contrast − reference 原 score 差值。使用 vendored limma 移植 `sctidy._vendor.limma` 的 `lm_fit → contrasts_fit → e_bayes`（替代 inmoose），NA mask 完整子集拟合后合并且仅一次共享 prior；finite p 单 contrast family 的成熟 BH。所有 pathway 保留，常数遵循真实统计；含局部 NA（残差 df 不等）时的 prior 已一次性对照 R limma 3.62.2 一致。单个 dict 含 `statistics/support/design/parameters`，无保存或数据库；显式 descriptive 模式保留描述值和 NA 推断，默认拒绝单样本条件。详见 [GSVA.md](GSVA.md)。

## Exact cell-label transfer

```python
transfer_cell_labels(data, source, *, columns, overwrite=True, unmatched='keep', source_only='error', missing_labels='error', inplace=False, output_column=None, fallback_column=None)
```

`sc_annotation_transfer` transfers selected labels by exact shared barcode only; AnnData and ScTidyObject may be mixed, and the return type follows target. Wrapper method `ScTidyObject.TransferCellLabels` lazily delegates. Default is an independent copy; inplace commits only target.obs after preparation. Policies, missing values, categorical behavior and ordinary metadata isolation are documented in [ANNOTATION_TRANSFER.md](ANNOTATION_TRANSFER.md). No prediction, ID rewrite, registry or save behavior.

## CalculateQC（基础流程第 3 项）

```python
# sc_qc 模块；Scanpy 版本为 scanpy_workflow.calculate_scanpy_qc
calculate_qc(data, *, source, overwrite=False, inplace=False)
```

AnnData 输入返回 AnnData，wrapper 输入返回 wrapper；`ScTidyObject.CalculateQC` 局部导入同实现。默认完整独立副本，显式原位返回同对象；source 必填，不改 default。只写 obs 的 nCount_<assay>/nFeature_<assay>（int64；assay 为 RNA，`uns['sctidy']['assay']=='Spatial'` 时为 Spatial）以及 pct_mt/pct_rb/pct_hb 和对应 _unknown（float64，0–100），不写 per-feature QC。所选源 var 三类 flag 支持 bool/numeric 1/0/NA，raw 只查 raw.var。部分未知时已确认比例是下界，全 NA 已确认比例 NA、零 total 全百分比 NA。latest-only `uns['sctidy']['qc']` 保存公式/集合 feature 数；覆盖仅替八列和记录。缺失/unknown 来源单次警告，明确 non-counts 拒绝。拒绝 backed/lazy/原位 view。完整错误、复制、NA、registry 契约及直接可运行合成示例见 [CALCULATE_QC.md](CALCULATE_QC.md)。不实现 PreviewQC 或绘图；Scanpy 版本为独立的 `scanpy_workflow.calculate_scanpy_qc`，两者不互为别名。FilterQC 是独立模块，见下节。

## FilterQC（基础流程第 4 项）

```python
filter_qc(data, *, method='mad', thresholds=None, qc_columns=None, batch_column=None, n_mads=4, directions=None, log_columns=None, min_cells=3, missing='drop', overwrite=False, inplace=False)
```

独立 `sc_qc_filter` 模块；AnnData/ScTidyObject 同类型返回，wrapper 方法局部导入转发。默认独立过滤子集；原位 wrapper 替换 `_adata`，原生 AnnData 保持身份，使用 AnnData `_inplace_subset_obs`（私有 API 依赖）。只读 obs，不重算 QC/降维/图；保留全部 feature，raw 独立轴不裁 feature。fixed/MAD、缺失、逐细胞 audit、h5ad 约束与可运行示例见 [FILTER_QC.md](FILTER_QC.md)。这是描述性过滤规则，不是统计检验或 doublet 判定；不实现 PreviewQC/doublet/normalize，不改旧 Scanpy API。

### R run_qc_report 入口

```python
preview_qc_mad(data, *, qc_columns=('nFeature_RNA', 'nCount_RNA', 'pct_mt'), batch_column='sample_id', n_mads=4, directions=('both', 'both', 'higher'), log_columns=('nFeature_RNA', 'nCount_RNA'))
filter_qc_mad(data, *, qc_columns=('nFeature_RNA', 'nCount_RNA', 'pct_mt'), batch_column=None, n_mads=4, directions=('both', 'both', 'higher'), log_columns=('nFeature_RNA', 'nCount_RNA'), return_table=True, overwrite=False, inplace=False)
run_qc_report(data, *, sample_name='sample', qc_columns=('nFeature_RNA', 'nCount_RNA', 'pct_mt'), batch_column='sample_id', n_mads=4, directions=('both', 'both', 'higher'), log_columns=('nFeature_RNA', 'nCount_RNA'), scatter_x='nCount_RNA', scatter_y='nFeature_RNA', facet_column=None, overwrite=False)
```

`sc_qc_filter` 中复刻 R preview（返回 DataFrame，不打印）、filter（`{'obj_filtered', 'qc_table', 'outlier_cells'}` 或对象）与 report（与 R 列表同键 dict，含 plotnine 图）。引擎为 FilterQC 的 scuttle MAD 规则（C log10、R 运算顺序、全缺失 batch 剔除）；不写文件、无 verbose 打印。R `removed_fraction` 恒为 1/total 的缺陷未复刻。R oracle 范围与差异见 [FILTER_QC.md](FILTER_QC.md#r-run_seurat_qc_reportr-入口)。

## Trajectory input

`downsample_cells(data, *, groupby, target_cells=None, fraction=None, balance_samples=False, sample_column=None, random_seed=42, rng='numpy')` (`rng='r'` reproduces the R script's RNG stream), `build_trajectory_input(data, *, source, groupby, min_cells_expressed=20, min_mean_counts=0.1)` and `prepare_trajectory_input(...)` return independent AnnData/ScTidyObject subsets. Sampling semantics, strict same-axis count validation, sparse handling and registry behavior (including latest sampling configuration) are documented in [TRAJECTORY_INPUT.md](TRAJECTORY_INPUT.md). Wrapper forwards are `DownsampleCells`, `BuildTrajectoryInput` and `PrepareTrajectoryInput`.

## Pseudotime composition

```python
select_pseudotime_composition_bins(data, *, pseudotime_column, groupby, sample_column=None, bin_candidates=None, min_cells_candidates=None, max_bins=40, auto_merge=True, group_order=None)
compare_pseudotime_composition_bin_sensitivity(data, *, pseudotime_column, groupby, sample_column=None, bin_candidates=None, min_cells_values=(10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40), max_bins=40, auto_merge=True, group_order=None)
apply_pseudotime_composition_bins(data, *, binning, pseudotime_column, groupby, sample_column=None, group_order=None)
```

Read-only descriptive categorical composition segmentation for supplied continuous pseudotime; supports DataFrame, AnnData and ScTidyObject. ScTidyObject exposes the same methods in CamelCase and snake_case. The complete objective, deterministic tie rules, support gate, replay contract and resource limits are in [PSEUDOTIME_COMPOSITION.md](PSEUDOTIME_COMPOSITION.md). This is not Monocle State/branch inference or a biological-optimum/significance claim.

## Graph trajectory

`run_paga(data, *, groupby, neighbors_key, key_added='trajectory_paga', inplace=False)` and `run_dpt(data, *, root_cell, neighbors_key, n_components=10, n_dcs=10, random_seed=42, key_added='trajectory_dpt', inplace=False)` use native Scanpy PAGA and diffusion pseudotime on an explicit graph. They are Python alternatives for topology and pseudotime; Monocle-specific ordering/State/branch tests are not implemented. Full graph, root, disconnected-cell, and output contracts: [TRAJECTORY.md](TRAJECTORY.md). `ScTidyObject.RunPAGA`/`RunDPT` are wrapper forwards.

## Monocle2 group/state comparison (compare_monocle2_groups.R)

```python
compare_monocle2_groups(counts, metadata, *, group_1, group_2, size_factors, dispersion_function, cell_type_column='celltype', state_column='State', group_1_name=None, group_2_name=None, fold_change_cutoff=1.5, adjusted_p_value_cutoff=0.05, pseudocount=0.1, gene_ids=None, cell_ids=None, relative_expression=True, count_mode='integer')
compare_monocle2_states(counts, metadata, *, state_values, size_factors, dispersion_function, genes=None, state_column='State', fold_change_cutoff=1.5, gene_detection_minimum_expression=0.2, adjusted_p_value_cutoff=0.01, group_1_name=None, group_2_name=None, pseudocount=0.1, gene_ids=None, cell_ids=None, relative_expression=True, count_mode='integer')
identify_monocle2_branch_genes(trajectory, counts=None, *, state_values, ..., genes=None, state_column='State', gene_detection_minimum_expression=0.2)
prepare_monocle2_branch_volcano(table, *, ..., facet_column=None)
```

`compare_monocle2_groups` (monocle2_differential) returns one dict keyed like the R list: `differential_result`, `significant_genes`, `group_info`, `subset_cell_ids` (replaces the R `cds_subset` object), `comparison`, `parameters`. `compare_monocle2_states` (new) and `identify_monocle2_branch_genes` (monocle2_beam) return the flat R table `gene/mean_group1/mean_group2/log2_fc/fdr/preferred_group/significant/color_group`. Groups/states are matched with R `as.character` equality; failed fits follow the monocle FAIL convention (p_value=fdr=1, R p_value=fdr=1, listed in attrs); BH is restricted to the selected `genes` when given. All are pure Python, non-mutating and never save. Parity with the unmodified R script (monocle 2.34.0 / VGAM 1.1.14, tight epsilon) and the default-epsilon gap are documented in [MONOCLE2_PYTHON_CORE.md](MONOCLE2_PYTHON_CORE.md#compare_monocle2_groupsr-函数级复刻monocle2-groups2026-11-22).

## 对象门面与导入

### `sc_tidy_object`

```python
ScTidyObject(adata, *, copy=False, validate='basic')
```

薄 wrapper；`.adata` 是唯一原生 AnnData，`.meta`/`.features` 为原生 obs/var 引用，`.idents` 返回独立 categorical Series。

| 成员 | 契约 |
|---|---|
| `validate(strict=False)` | 返回 `{'cells', 'features', 'registered'}`；basic 检查基础 AnnData/registry 结构，strict 另验证登记 source、reduction、defaults 与物理矩阵/类别身份列，`validate=False` 构造时跳过 wrapper 校验（类型、backed 与基础结构检查仍执行） |
| `expression(source=None, obs_ids=None, feature_ids=None, copy=True)` | 委托 `single_cell.get_expression`；返回原生 `Expression` NamedTuple，矩阵可 sparse |
| `embedding(name=None)` | 按登记 reduction/default 或明确 obsm key 返回原生 pandas DataFrame |
| `results(kind, name=None)` | 从 `uns['sctidy']['analyses']` 取值并 deepcopy 返回 |
| `SetIdents(column, *, levels=None, ordered=None, inplace=False)` | 转换/登记 obs categorical 身份列；默认复制完整 AnnData 并返回新 wrapper，`inplace=True` 修改并返回自身 |
| `SetDefaultSource(source, *, inplace=False)` | source 必须有物理 X/raw/layer；登记缺项为 unknown，不推断语义；默认独立复制，原位模式返回自身 |
| `History()` | 同 `history.get_history(obj)`：返回 analysis history 的 pandas DataFrame（每 step 一行）；只读，不记录自身 |
| `MethodsText()` | 同 `history.methods_text(obj)`：返回确定性英文 Methods 文本 str；只读，不记录自身 |
| `repr(obj)` / `_repr_html_()` | 首行保持 `ScTidyObject(cells=…, features=…)`，其后为 metadata、layers、reductions、clusters、sources、defaults 及最近 3 个 history step 的紧凑行；HTML 为 html.escape 后的内联表格，无外部 CSS/JS |

`RunVelocity(...)` / `run_velocity` 延迟导入真实 scVelo，返回新 ScTidyObject，`inplace=True` 一律拒绝；`RunCellRankTransition` / `RunCellRankFate`（同名 snake_case）是独立计算薄门面，同样 copy-only。详见 [VELOCITY_ANALYSIS.md](VELOCITY_ANALYSIS.md) 和 [CELLRANK.md](CELLRANK.md)。

### `history`

```python
get_history(data)
session_history()
clear_session_history()
set_history_recording(enabled)
methods_text(data=None, *, session=False)
```

每个 `single_threaded` 公开入口的最外层成功调用记录一个 step（facade 只按 facade 名记一次，失败不记）：写入返回的独立对象（含返回 dict 中的对象）的 `uns['sctidy']['history']`，仅 `inplace=True` 时写入输入；非 inplace 调用从不修改输入，DataFrame 结果不改。params 只存非默认值的无数据摘要，versions 来自 `importlib.metadata`，可经 h5ad 往返。`get_history` 对非 AnnData/ScTidyObject 抛 TypeError；`set_history_recording` 只接受 bool 并返回旧值（进程级开关，默认开启）；`methods_text` 需且仅需 `data` 或 `session=True` 之一。详见 [ANALYSIS_HISTORY.md](ANALYSIS_HISTORY.md)。

### `object_io`

```python
read_sc_object(path, *, data_type='single_cell', format='auto', object_name=None, assay=None, source_kind=None, rscript=None, timeout=None, matrix_file=None, feature_file=None, barcode_file=None, metadata_file=None, orientation=None, metadata_id_column='obs_id', counts_layer=None, data_layer=None, scale_layer=None, x=None, reductions=None, feature_policy=None, value_type=None, samples=None, gene_column=None, **platform_options)
create_sc_object(counts, *, obs=None, var=None, obs_ids=None, feature_ids=None)
read_sc_objects(paths, *, object_names=None, assay=None, counts_layer='counts', data_layer=None, scale_layer=None, x='counts', reductions=True, feature_policy='strict', rscript=None, timeout=120)
```

`read_sc_objects` 是 Seurat 批量入口，返回单个 `dict[str, ScTidyObject]`；接受单个可信 RDS/RData 路径、name→path mapping 或无 stem 冲突的路径序列。多文件内部对象使用 `文件别名::对象名`，`object_names` 显式选择最终 key；不合并、不拆 layers、不并行、不保存。任意失败整次 raise，逐对象转换但结果 dict 占据总内存；命名、选择、报告与反序列化边界见 [OBJECT_IMPORT.md](OBJECT_IMPORT.md#批量-seurat-入口)。

`read_sc_object` 读到 Seurat 对象时走严格 Seurat 路径（None 参数取 Seurat 默认 `counts_layer='counts'`、`x='counts'`、`reductions=True`、`feature_policy='strict'`、`timeout=120`），复用既有 R 稀疏/typed JSON 桥：DefaultAssay、强制 counts、可选显式 data/scale，默认保留全部现有 embeddings（`reductions=True`），返回单个 ScTidyObject。单/批入口缺精确 Seurat reduction `umap` 时发每对象一次、带文件/对象上下文的 UserWarning 并记入 import report，仍成功读取；不计算降维。名称区分大小写且原样映射 `X_<name>`，不猜自定义名称；barcode 错配仍报错。`reductions=False` 跳过加载及缺 UMAP 提示。单/批 `feature_policy='strict'` 默认要求 split 同 feature 集合；显式 `'union'` 才采用并集零填充的 Seurat-compatible representation，并报告每层覆盖与缺失 feature；这不证明缺失测量为真实零，data/scale 同轴约束不放宽。仅可信文件；split counts、不同 feature 轴 scale 及未转换状态边界详见 [OBJECT_IMPORT.md](OBJECT_IMPORT.md#seurat-专用入口推荐)。旧通用 `read_sc_object` 的 SCE/矩阵及历史 Seurat 行为保持兼容；新 Seurat 导入建议使用专用入口。

`read_sc_object` 与 `create_sc_object` 均返回 `ScTidyObject`。创建只接受 obs×features counts，轴 ID 与 metadata 对齐规则详见 [OBJECT_IMPORT.md](OBJECT_IMPORT.md)。读取参数/格式支持、轴方向及 R 报告边界亦见该文档。`r_object_bridge._read_r_adata`/`_read_r_object` 是桥接模块私有实现，不是公开 API。

## RNA velocity

`velocity_analysis.prepare_velocity_input(data, velocity_data, *, source, spliced_source, unspliced_source, obs_ids=None, feature_ids=None, barcode_map=None, cell_policy='exact', gene_policy='exact', overwrite=False, inplace=False)` 只进行明确 ID 对齐与计数层准备，按第一个输入类型返回副本；不运行模型、不保存。`ScTidyObject.PrepareVelocityInput` / `prepare_velocity_input` 为对应转发。

`velocity_analysis.run_velocity(data, *, method='scvelo', n_jobs=1, random_seed=42, min_shared_counts=20, n_top_genes=2000, n_pcs=30, n_neighbors=30, dynamical=False, counts_source='layer:counts', overwrite=False, inplace=False)` 是不同的 CPU stochastic 推断入口。归一化 counts 的临时 log X 上 Seurat HVG、筛基因、输出 log1p X 后 fresh PCA/neighbors/moments/velocity；n_top_genes=None 不选 HVG。只返回副本，不支持 inplace 或 dynamical 训练。冲突和精确来源语义见 [VELOCITY_ANALYSIS.md](VELOCITY_ANALYSIS.md)。

`cellrank_analysis.run_cellrank_transition(data, *, expression_source='layer:Ms', velocity_source='layer:velocity', neighbors_key='neighbors', backward=False, n_jobs=1, random_seed=42, transition_key='cellrank_transition', overwrite=False, inplace=False)` 从显式 layers 与已有图计算 deterministic transition，写 obsp；不计算 fate。`run_cellrank_fate(data, *, terminal_states, transition_key='cellrank_transition', n_jobs=1, overwrite=False, inplace=False)` 接受明确 name→barcode lists，以 GPCCA direct CPU solver 输出同轴 fate DataFrame 到 obsm。无自动终末推断。见 [CELLRANK.md](CELLRANK.md)。

`velocity_analysis.run_velocity_batch(datasets, *, method='scvelo', annotation_column=None, n_jobs=1, random_seed=42, min_shared_counts=20, n_top_genes=2000, n_pcs=30, n_neighbors=30, dynamical=False, counts_source='layer:counts', overwrite=False, output_h5ad=None)` 对显式 dataset_id→对象 dict 串行调用 `run_velocity`，返回同顺序 `{dataset_id: 结果}`；运行前统一校验，默认不写文件，`output_h5ad` 显式 dict 才写新 h5ad（永不覆盖已有文件）。

`velocity_analysis.plot_rna_velocity(data, *, color, plot='stream', reduction='umap', smooth=0.8, min_mass=1.0)` 在副本上调用 scVelo/Scanpy 绘图，单个 color 返回 Matplotlib Axes，列表返回 `{color: Axes}`（8×8 英寸，用 `ax.figure.set_size_inches` 调整）。`plot_velocity_result(data, *, method, annotation_column, smooth=0.8, min_mass=1.0, time_cmap='coolwarm')` 按 scvelo/velovi 显示已有指标面板（UniTVelo 后端已删除，`method='unitvelo'` 抛 ValueError）并加注释 stream 图，返回 `{'embedding': Figure, 'stream': Axes}`（10×8 与 8×8 英寸，事后 `set_size_inches` 调整）；指标只显示不计算。`cellrank_analysis.plot_cellrank_result(data)` 绘制 run_cellrank_fate 的终末成员与 fate 概率，返回 `{'terminal_states': Figure, 'fate_probabilities': Figure}`（均 10×8 英寸，constrained layout，事后 `set_size_inches` 调整）。尺寸约定见 [COMMON_API_SEMANTICS.md](COMMON_API_SEMANTICS.md#图尺寸figure-size)。三者均不 show/保存/改输入；ScTidyObject `PlotRnaVelocity`、`PlotVelocityResult`、`PlotCellRankResult`（及 snake_case）仅转发。py_scripts 移植映射与未移植项见 [VELOCITY_ANALYSIS.md](VELOCITY_ANALYSIS.md) 和 [CELLRANK.md](CELLRANK.md)。

scVelo/CellRank 为可选依赖；测试环境可导入 scVelo 0.3.4、CellRank 2.3.3，UniTVelo/VeloVI 不可导入（绘图入口只读取其结果字段，不需要这两个包）。真实后端合成数值验证使用独立虚拟环境中的 scVelo 0.3.4/CellRank 2.0.7，未向公共 API 注入该依赖路径。不是发表级生物结果验证。

## Seurat 6 sample-level ports (batch 1)

Native Python ports of four Seurat 6.0.1 functions; R is a test oracle only (no rpy2/Rscript at runtime). Mapping, deviations and boundaries: [SEURAT6_SAMPLE_LEVEL.md](SEURAT6_SAMPLE_LEVEL.md); oracles: `tests/test_seurat6_batch1_r_oracle.py`.

```python
sc_sample_density.normalize_chi_squared(counts)
dimensionality.run_diffusion_map(data, *, source, mask_var=None, n_comps=20, metric='cosine', distance_matrix=None, weight_by_var=True, key_added='diffmap', random_seed=101, overwrite=False, inplace=False)
trajectory_differential_expression.run_trajectory_de(adata, *, trajectory_column, counts_source, data_source, latent_columns=None, cells=None, features=None, log2_fc_cutoff=0.0, quantile_breaks=(1/3, 2/3), min_pct=0.1, min_count=10, pseudocount=1.0, complete_results=False)
sc_annotated_heatmap.plot_annotated_heatmap(adata, *, features, sort_by, source, annotation_columns=None, annotation_colors=None, limits=(-2, 0, 2), colors=('#4575b4', 'white', '#d73027'), cluster_rows=False, cluster_columns=False, show_column_names=False, row_font_size=12)
```

- `normalize_chi_squared` (R `NormalizeChiSquared`): landmark × sample raw counts → Pearson residuals; DataFrame in → DataFrame out, otherwise dense ndarray; 0/0 → 0; input never modified.
- `run_diffusion_map` (R `RunDiffusionMap`, destiny 3.28.0): not scanpy `tl.diffmap`. Returns AnnData (copy by default) with obsm `X_<key_added>` and uns `<key_added>` (`stdev` = destiny eigenvalues, `sigma`, `features`, `params`); `source` must be given explicitly (Seurat default is `scale.data`).
- `run_trajectory_de` (R `TrajDETest`, glmGamPoi 1.26.0 model): returns one DataFrame indexed by feature, sorted by `p_value` (R `p_Traj`), with `fdr` as R's `adj_pval`, `beta_trajectory` as `beta_Traj` and (with `complete_results=True`) `log2_fold_change` as glmGamPoi `lfc`; overdispersion is the root of glmGamPoi's score (upstream log-likelihood defect not copied).
- `plot_annotated_heatmap` (R `PlotAnnotatedHeatmap`, circlize `colorRamp2` LAB colours, ComplexHeatmap order): returns a matplotlib `Figure`; body axes label `heatmap_body`, annotation axes `annotation:<column>`. The figure size is derived from the row count, annotations and label widths; override it afterwards with `fig.set_size_inches(w, h)`.

## Seurat 6 sample-level ports (batch 2: scSLIDE workflow)

The rest of the scSLIDE sample-level workflow in `sc_sample_density`, all pure Python; private numerics are in `_scslide_core` and the R `set.seed`/`sample` port is in `_r_random`. Every function is non-mutating and never saves. Mapping, measured errors, deviations and boundaries: [SEURAT6_SAMPLE_LEVEL.md](SEURAT6_SAMPLE_LEVEL.md). Oracles: `tests/test_seurat6_batch2_r_oracle.py`.

```python
sc_sample_density.sketch_data(adata, *, source, n_cells=5000, method='LeverageScore', features=None, layer_column=None, random_seed=123)
sc_sample_density.sketch_data_by_group(adata, *, source, groupby=None, n_cells=1000, method='Uniform', features=None, layer_column=None, min_cells_per_group=10, random_seed=123)
sc_sample_density.quick_cor_test(adata, *, source, response, groupby=None, cor_cutoff=None, top_prop=0.01, min_pct=0.1, min_cells=100)
sc_sample_density.run_pls(adata, *, source, response, features=None, n_comps=20, method='plsr')
sc_sample_density.project_cell_embeddings(query, reference, *, query_source, reference_source, loadings, n_comps=None)
sc_sample_density.find_sm_nn(adata, *, reduction, landmarks, dims=None, k_nn=20, l2_norm=True)
sc_sample_density.find_mm_nn(adata, *, reductions, landmarks, dims=None, k_nn=20, knn_range=200, l2_norm=True, fix_wnn_weights=None)
sc_sample_density.generate_sample_object(adata, *, neighbors, groupby, k_nn=5, normalization_method='ChiSquared', scale_factor=10000.0, rename_column=None, add_metadata=True, cells=None)
sc_sample_density.prepare_sample_object(adata, *, source, response, variable_features, modality='multi', reduction='pca', n_dims=30, add_hvg=True, groupby_cor_test=None, sketch_training=True, groupby_sketch=None, n_cells_per_group=1000, training_sketch_method='Uniform', n_cells_landmark=2000, landmark_sketch_method='LeverageScore', n_comps=10, k_nn=5, knn_range=200, l2_norm=True, fix_wnn_weights=(0.5, 0.5), training_cells=None, landmark_cells=None)
```

- `sketch_data` / `sketch_data_by_group` (R `SketchData` / `SketchDataByGroup`): return `{'cells', 'leverage_score'}`. `cells` holds the selected obs names in adata order; subset with `adata[result['cells']]`. Uniform selection is identical to R because R's RNG, including `set.seed(seed + group_index + layer_index)`, is reproduced. `n_cells` takes an int, a sequence or a mapping, with R `ncells` semantics.
- `quick_cor_test` (R `QuickCorTest`): returns `{'features', 'features_by_group', 'correlations'}`. `features` is R's `unlist = TRUE` output; `features_by_group` is the `unlist = FALSE` output.
- `run_pls` (R `RunPLS`, `pls.function = 'plsr'`, pls 2.9.0 kernelpls): sparse sources are rejected as in R, except the `scale_data(mask_var=...)` CSR layer, which is read as its exact dense equivalent. Returns a dict with `scores`, `projection` (R feature loadings), `loadings`, `stdev` (R `Xvar`), `x_total_var`, `R2`, `RMSEP` (responses × `(Intercept)`, `1 comps`, …), `response` and `features`. `cppls` / `spls` raise `NotImplementedError`.
- `project_cell_embeddings` (R `ProjectCellEmbeddings`, `scale = TRUE`, LogNormalize): returns a cells × components DataFrame.
- `find_sm_nn` / `find_mm_nn` (R `FindsmNN` / `FindmmNN`): exact kNN. They return `{'indices', 'distances', 'cells', 'landmarks'}`; `find_mm_nn` also returns `weights`, `sigma` and `nearest_dist`. Indices are 0-based landmark positions.
- `generate_sample_object` (R `GenerateSampleObject`): returns an AnnData with samples × landmarks. `X` holds the normalised values and `layers['counts']` the raw neighbour counts; it also sets `var['landmark']` and `uns['sample_object']`.
- `prepare_sample_object` (R `PrepareSampleObject`): returns `{'training_cells', 'features', 'cor_test_features', 'landmarks', 'pls', 'embedding', 'neighbors'}`. Pass `neighbors` to `generate_sample_object`.

## 全部本地公开定义与返回

### `differential_expression`

```python
run_pseudobulk_de(adata, *, source, group, condition, biological_unit, reference, contrast, design_mode='independent', sample_column='sample_id', groupby='group', categorical_covariates=None, numeric_covariates=None, min_count=10, min_samples=2, alpha=0.05, max_values=1000000, method='deseq2', robust=False)
```

pandas.DataFrame；完整 source feature 的八列 DE 结果，未拟合统计 NaN，只读。默认 `method='deseq2'` 运行内置原生 DESeq2 1.54.0 移植（`sctidy._vendor.deseq2`，不导入 PyDESeq2）；`'pydeseq2'` 为已弃用别名（结果逐位相同，发出 FutureWarning，attrs 与 history 记录 `'deseq2'`）。`method='edger_qlf'` 改用原生 edgeR 5.0.0 quasi-likelihood 移植（filterByExpr(design)、TMM、glmQLFit legacy=FALSE、glmQLFTest），多一列 `log_cpm`，见 [EDGER_QL.md](EDGER_QL.md)。

### `dimensionality`

```python
run_pca(data, *, source, n_comps=30, mask_var=None, key_added='pca', random_seed=0, overwrite=False, inplace=False)
```

原生 AnnData；默认独立副本，inplace=True 返回同一对象并原位修改；写入/overwrite 族见下文。PCA 输入只复制 `mask_var` 选中的 feature（`mask_var=None` 为全部 feature），交给 Scanpy 的是只含选中 feature 的临时 AnnData；未选中 feature 的 loadings 为精确 0。`scale_data(mask_var=...)` 写出的 CSR scaled layer 只在选中列上稠密化，走 Scanpy 稠密 PCA，与旧稠密 scaled layer 逐位一致；其他稀疏 source 仍走 Scanpy 稀疏 PCA（与之前一致）。

```python
build_neighbors(data, *, reduction, n_neighbors=15, n_pcs=None, key_added='neighbors', random_seed=0, overwrite=False, inplace=False)
```

原生 AnnData；默认独立副本，inplace=True 返回同一对象并原位修改；写入/overwrite 族见下文。

```python
run_umap(data, *, neighbors_key, key_added='umap', min_dist=0.5, spread=1.0, n_components=2, random_seed=0, overwrite=False, inplace=False)
```

原生 AnnData；默认独立副本，inplace=True 返回同一对象并原位修改；写入/overwrite 族见下文。

```python
cluster_leiden(data, *, neighbors_key, key_added=None, resolution=1.0, random_seed=0, overwrite=False, inplace=False)
```

原生 AnnData；默认独立副本，inplace=True 返回同一对象并原位修改；写入/overwrite 族见下文。

```python
run_diffusion_map(data, *, source, mask_var=None, n_comps=20, metric='cosine', distance_matrix=None, weight_by_var=True, key_added='diffmap', random_seed=101, overwrite=False, inplace=False)
```

原生 AnnData；默认独立副本，inplace=True 返回同一对象并原位修改；Seurat 6 `RunDiffusionMap`（destiny）原生移植，见 [SEURAT6_SAMPLE_LEVEL.md](SEURAT6_SAMPLE_LEVEL.md)。

### `object_display`

```python
glimpse(obj, *, max_items=5, max_columns=20, width=100)
peek(obj, *, n=10, max_columns=20, width=100)
```

返回 `None`；只打印到当前 stdout，完整契约见下文。

### `pseudobulk_design`

```python
build_pseudobulk_design(samples, *, condition, biological_unit, design_mode, categorical_references, numeric_terms=None, interactions=None, subject_reference=None, sample_column='sample_id', groupby='group')
run_pseudobulk_design_de(adata, *, source, group, condition, biological_unit, design_mode, design, contrast, sample_column='sample_id', groupby='group', min_count=10, min_samples=2, alpha=0.05, max_values=1000000, method='deseq2', robust=False)
```

Builder 返回一个含 `design_matrix`、`column_mapping` 的 dict；runner 返回完整 source feature 的八列原生 DataFrame。显式 exact sample-ID 设计矩阵和完整 named contrast；多条件、协变量、显式 pairwise interactions、可估且满足独立支持下限的不完整主体固定效应设计。不是 mixed model，不建模任意主体内协方差，不提供任意 contrast shrinkage。详见 [PSEUDOBULK_DESIGN.md](PSEUDOBULK_DESIGN.md)。旧独立/完整配对入口不变。`method='edger_qlf'` 与 `run_pseudobulk_de` 相同地使用 edgeR QL 移植（见 [EDGER_QL.md](EDGER_QL.md)）。

### `pipeline`

```python
compile_pipeline(source: str, filename='<pipeline>')
```

types.CodeType；只编译可信源码，不执行。

```python
exec_pipeline(source, namespace=None, filename='<pipeline>')
```

dict；执行并返回传入 namespace identity（None 时新建），会写命名空间，不是沙箱。

```python
main()
```

int CLI 状态 0/2；设置 sys.argv/sys.path/__main__，不是科研 API；执行错误可传播。

### `pipeline_interactive`

```python
enable_pipeline(shell=None)
```

None；写指定 shell hooks；重复启用幂等。

```python
disable_pipeline(shell=None)
```

None；移除本 shell 自有 hooks，保留第三方改动。

```python
pipeline_enabled(shell=None)
```

bool；只检查已知直接 hook 身份。

### `sample_analysis`

```python
summarize_composition(adata, *, sample_column, groupby, samples=None, groups=None, denominator='all', missing='error', format='pandas')
```

pandas.DataFrame；只读完整样本×组。

```python
aggregate_pseudobulk(adata, *, sample_column, groupby, source, samples=None, groups=None, min_cells=1, missing='error')
```

新原生 AnnData；CSR int64 X，完整 support 审计表，不改输入。

```python
check_sample_design(samples, *, condition, biological_unit, sample_column='sample_id', categorical_covariates=None, numeric_covariates=None, pair_column=None, reference=None)
```

dict：condition_summary/design_matrix/diagnostics/design_info；仅描述性检查。

### `scanpy_workflow`

```python
calculate_scanpy_qc(data, *, source, qc_vars=None, percent_top=None, overwrite=False, inplace=False)
```

原生 AnnData；默认独立副本，inplace=True 返回同一对象并原位修改；写入/overwrite 族见下文。

```python
normalize_log1p(data, *, source, target_sum=10000.0, layer='lognorm', set_x=False, flavor='scanpy', overwrite=False, inplace=False)
```

原生 AnnData；默认独立副本，inplace=True 返回同一对象并原位修改；写入/overwrite 族见下文。

```python
select_highly_variable(data, *, source, flavor, n_top_genes, batch_column=None, n_bins=20, span=0.3, batch_combine='scanpy', overwrite=False, inplace=False)
```

原生 AnnData；默认独立副本，inplace=True 返回同一对象并原位修改；写入/overwrite 族见下文。

### `single_cell`

`Expression(matrix: Any, obs_ids: pandas.Index, feature_ids: pandas.Index)`：实际名称为 Expression（不存在 ExpressionResult）；NamedTuple 公开返回容器，不是新 AnnData class。

```python
get_metadata(adata, *, columns=None)
```

独立 pandas.DataFrame；含显式 ID，只读。

```python
get_features(adata, *, columns=None)
```

独立 pandas.DataFrame；含显式 ID，只读。

```python
get_embedding(adata, key)
```

独立 pandas.DataFrame；含显式 ID，只读。

```python
get_expression(adata, *, source, obs_ids=None, feature_ids=None, order='original', copy=True)
```

Expression；matrix/obs_ids/feature_ids，可保持 sparse，默认独立矩阵 copy；copy=False 不保证零拷贝。

```python
fetch_data(adata, *, obs_columns=None, feature_ids=None, source=None, embeddings=None, max_values=1000000, format='pandas')
```

独立 pandas.DataFrame；含显式 ID，只读。

```python
subset(adata, *, obs_ids=None, feature_ids=None)
```

独立原生 AnnData；保持源轴顺序，警告旧表示/图/uns 需重评估。

```python
set_metadata(adata, table, *, columns=None, id_column='obs_id', overwrite=False, allow_partial=False, inplace=False)
```

原生 AnnData；默认独立副本，inplace=True 返回同一对象并原位修改；写入/overwrite 族见下文。

```python
map_annotations(adata, *, groupby, mapping, column, overwrite=False, unmapped='error', inplace=False)
```

原生 AnnData；默认独立副本，inplace=True 返回同一对象并原位修改；写入/overwrite 族见下文。

```python
transfer_annotations(parent, child, *, columns, overwrite=False, inplace=False)
```

原生 AnnData；默认独立副本，inplace=True 返回同一对象并原位修改；写入/overwrite 族见下文。

### `visualization`

```python
summarize_expression(adata, *, source, features, groupby, groups=None, expression_threshold=0.0, missing_groups='error', statistics=None, sample_column=None, nonzero_only=False)
```

pandas.DataFrame；支持量 + 按请求顺序的统计列，只读。默认仍是七列的支持量/均值/阈值比例；`statistics` 可加 `median`、`sd`、`min`、`max`、`q25`、`q75`、`sum`，`sample_column` 改为亚群 × 样本 × 基因（每个样本一个单位，不再把同组细胞混在一起），`nonzero_only=True` 只在表达该基因的细胞里算数值统计（`pct_expressing` 仍按全部有效细胞计）。零值是真实分布的一部分，默认计入；`source='layer:counts'` 若含负数或非整数会警告该数据可能已标准化/取对数。

```python
plot_embedding(adata, *, reduction, color=None, components=(0, 1), palette=None, na_color='#bdbdbd', point_size=8.0, alpha=0.8, ax=None)
```

原生 matplotlib.axes.Axes；返回调用方 ax identity 或新图 Axes，不写 AnnData，不 show/save。

```python
plot_feature(adata, *, reduction, source, feature, components=(0, 1), cmap='viridis', na_color='#bdbdbd', point_size=8.0, alpha=0.8, ax=None, feature_label=None)
```

原生 matplotlib.axes.Axes；返回调用方 ax identity 或新图 Axes，不写 AnnData，不 show/save。

## dimensionality.py：输出、校验与写入契约

| 函数完整签名（均返回同一原生 AnnData 或独立 copy） | 原生默认输出 | 自定义 `key_added='alt'` 输出 |
| --- | --- | --- |
| `run_pca(data, *, source, n_comps=30, mask_var=None, key_added='pca', random_seed=0, overwrite=False, inplace=False)` | obsm `X_pca`、varm `PCs`、uns `pca` | obsm `X_alt`、varm `alt`、uns `alt` |
| `build_neighbors(data, *, reduction, n_neighbors=15, n_pcs=None, key_added='neighbors', random_seed=0, overwrite=False, inplace=False)` | uns `neighbors`、obsp `distances`/`connectivities` | uns `alt`、obsp `alt_distances`/`alt_connectivities` |
| `run_umap(data, *, neighbors_key, key_added='umap', min_dist=0.5, spread=1.0, n_components=2, random_seed=0, overwrite=False, inplace=False)` | obsm `X_umap`、uns `umap` | obsm `X_alt`、uns `alt` |
| `cluster_leiden(data, *, neighbors_key, key_added=None, resolution=1.0, random_seed=0, overwrite=False, inplace=False)` | obs 字符串 categorical `scanpy_leiden_res_<r>`（如 `scanpy_leiden_res_1_0`）、uns 同名 | obs categorical `alt`、uns `alt` |
| `run_diffusion_map(data, *, source, mask_var=None, n_comps=20, metric='cosine', distance_matrix=None, weight_by_var=True, key_added='diffmap', random_seed=101, overwrite=False, inplace=False)` | obsm `X_diffmap`、uns `diffmap`（`stdev`/`sigma`/`features`/`params`） | obsm `X_alt`、uns `alt` |

Scanpy 原生 PCA/UMAP 的自定义 key 本身不加 `X_`；本适配显式搬运以保证表中映射。
结果仍可由原生 AnnData/Scanpy 消费，不引入另一数据模型。

**共同输入、随机性、提交边界。** 四个操作都只接受显式合法的 AnnData 轴与键；backed 拒绝，view 原位写拒绝，`inplace=False` 返回独立对象。`random_seed` 必须是非 bool 的 uint32 范围整数，默认 0；不接受 None 或 RandomState，不承诺跨版本 bitwise 一致。默认 `inplace=False` 返回独立对象，显式 `inplace=True` 原位返回同一对象；先在临时结果中完成验证和计算，再提交，失败不留下半写入。显式 `inplace=True` 不复制全矩阵；默认完整复制 AnnData，不稠密化整个稀疏矩阵，保留无关矩阵、metadata 和已有结果；这不是并发、内存或磁盘事务保证。键须为非空白且无空白字符的字符串；保留 log1p/hvg/sctidy 与操作专用 pca/neighbors/umap 名称限制，sctidy_kind 防止跨操作覆盖，无标签原生结果也须兼容 schema。输出族有残留任一键时 `overwrite=False` 拒绝，`overwrite=True` 只替换本操作自己的族；非规范但用户引用的图保留并警告，不静默改写。`uns['sctidy']['dimensionality'][operation]` 只保存最近配置，保留未知 dict 键，非 dict 历史节点拒绝，不是完整审计或自动失效追踪。

**PCA。** `source` 显式指定 `X` / `layer:<key>` / `raw`；raw 的 feature IDs 与主轴精确一致。输入须为 finite、real、非 bool 的 dense/sparse 矩阵，内部 canonicalize 为 float64；`mask_var=None` 选全部 feature，否则必须是已有非缺失 bool var 列，至少两项。`n_comps` 为正整数且严格小于 `min(n_obs, n_selected_features)`；使用 centered ARPACK，未选 feature 的完整 loadings 为零。退化、非 finite 或 ARPACK 失败明确转 ValueError。

**Neighbors。** `reduction` 必须对应现有 `obsm['X_<reduction>']`，不消费 X；表示须为 finite real dense/sparse、行轴对齐且至少 3 cells。`n_neighbors` 满足 `2 <= n_neighbors < n_obs`，`n_pcs` 为 None 或正整数且不超过表示维度；固定 `method='umap'`、`metric='euclidean'`、`knn=True`。计算临时对象只复制所选 embedding；默认返回值仍完整复制 AnnData 并保留来源 X，输出距离/连通图及其明确 uns 链接。

**图、UMAP、Leiden。** 图必须是由声明键链接的 distinct sparse `n_obs × n_obs` distances/connectivities，finite、非负；connectivities 在 1e-7 容差内对称且至少一条正边，distances 可全零，允许孤立细胞，不宣称生物学有效。UMAP 要求 method=`umap` 的邻居 metadata，固定 `init='random'`、`densmap=False`、`maxiter=200`；`min_dist` finite 非负且不大于 finite 正 `spread`，`n_components` 正整数且不超过 `n_obs-2`。不能覆盖原 neighbors 的 `params.use_rep`，即使 copy/overwrite=True。Leiden 使用 igraph、无向加权图、2 iterations；resolution 为正，输出完整 nonmissing string categorical 标签，不 fallback、不猜 celltype。

可用 `get_embedding(adata, key)` 和
`get_metadata(adata, *, columns=None)` 读取；图来源键见
`adata.uns['neighbors']['connectivities_key']` / `distances_key`，不是靠名字猜图。

## 主要错误与警告矩阵

类型来自源码及共享 validators，不是跨模块统一承诺。没有本地显式 raise KeyError，但原生 pandas/AnnData/backend 索引仍可能传播 KeyError；不能承诺把所有原生错误包装成 ValueError。

| 模块 | 主要边界 |
|---|---|
| pipeline | 非字符串 compile 为 TypeError；不合法 RHS/作用域/语法为 SyntaxError；exec 的运行时异常原样传播（含 KeyError）；CLI 文件读取 OSError 转状态2 |
| pipeline_interactive | 无有效 shell RuntimeError；加载 compiler 可 ImportError；语法路径 SyntaxError；第三方 hooks 原生异常 |
| single_cell | 非 AnnData/表格/embedding 类型或 deepcopy 失败 TypeError；ID/source/缺列/冲突/预算/view/backed ValueError；subset UserWarning |
| sample_analysis | 共享 TypeError/ValueError；非法 counts、NA ID、溢出 ValueError；不足设计返回 diagnostics，不当作异常 |
| scanpy_workflow | 共享 TypeError/ValueError；缺 Scanpy/skmisc ImportError；后端 LOESS 原生错误；零 library/旧下游 UserWarning |
| dimensionality | TypeError/ValueError，缺后端 ImportError；PCA 特定 ARPACK 失败转 ValueError，其他原生后端异常传播；旧下游/旧非规范图引用警告 |
| visualization | TypeError/ValueError；缺 Matplotlib 原生 ImportError；排除缺失组 UserWarning；绘制后端异常不保证 Axes 回滚 |
| 两 DE 模块 | 共享 TypeError/ValueError；DESeq2 路线为内置原生移植，不需 PyDESeq2；最终模型 RuntimeError/KeyError 等原生异常传播；parametric 失败→DESeq2 自动 locfit local trend（已移植）UserWarning |

可执行代表性错误：`python scripts/validate.py tests --pattern test_validation_tools.py`；真实后端故障传播和依赖缺失边界还由旧 DE/dimensionality suite 验证。

## 完整当前数据与操作契约

以下包含当前通用和逐模块契约；与上面的 API 签名/源码共同为权威参考，不以精简 README 删除契约。

## visualization.py：只读汇总与展示契约

**只读边界。** 不写 uns/obs/var/矩阵，不自动 copy 整 AnnData；支持 view，不 materialize，backed 明确拒绝并提示调用方 `to_memory()`。
复用 P1 严格 obs/var ID/columns 校验与既有 source helper；source 只接受显式 `X` / `layer:<key>` / `raw`，
raw.var 同样校验 IDs/columns，**允许不同 feature 轴**。features 是非空、唯一的精确字符串 ID 序列（不可裸 str），按请求顺序，不猜 symbol/物种/celltype、不聚合重复 symbol。
只验证所选数值，未选 feature 的 NaN/Inf 不影响请求。dense/sparse 为非 bool 实数，所选 Inf 拒绝、NaN 保留；稀疏先选列再浮点化、合并 duplicates，不改源字节。
汇总/feature 仅逐 feature 建 n_obs 向量，不稠密化整表达矩阵；embedding 仅选两列再转 dense。
负表达值合法，无隐式 log/scale/归一化/clipping、抽样或 jitter。

**汇总权威为七列** `group, feature, n_cells, n_valid, n_missing, mean, pct_expressing`，每个 group×feature 唯一一行。
source/threshold 由显式调用确定，attrs 仅附带便利信息，不作为权威来源。
groupby 只能是 obs 字符串列或字符串 categorical（允许真实 NA，数值/混合标签拒绝）；
默认任何 missing group 报错，显式 exclude 时警告排除细胞数量。
groups=None 按声明 category 顺序保留 unused，普通字符串按 observed 顺序；显式 groups 为唯一非空字符串序列，只能取声明/observed labels，按请求顺序。
输出 group/feature categorical **显式 ordered=True** 表示输出顺序，不声称继承输入 ordered flag，也不修改输入分类。
n_cells 为整组支持量，n_valid 为该 feature 非 NaN 数，n_missing 为差；mean 仅非 NA，
`pct_expressing=100*count(value > expression_threshold)/n_valid`。隐式零有效且在负阈值时正确计入；NA 绝不当 0。
全 missing/unused 组均值和百分比为 NaN，支持量仍真实（unused 为 0），不填假 0。
threshold 为有限非 bool real，允许负值；**这只是阈值百分比，scaled 数据尤其不能称为检测率或 marker 生物结论**。
float64 求和/均值若溢出明确报错，不输出 Inf；无 p 值、DE 或 marker 推断。

**绘图。** basis 必须是现有 obsm 精确 key，不补 X_；components 为恰好两个不同的 0-based 非 bool 整数。
embedding 接受 numeric ndarray/sparse，或严格 obs index 对齐且通过 P1 columns/no obs_id 校验的 DataFrame；只验证所选两坐标 finite，不丢细胞。
轴名如 `X_umap 1`、`X_umap 2`。color 仅 obs 列名：非 bool 实数连续值允许 NaN、拒 Inf；bool 离散标作 True/False；
字符串 object/stringdtype/categorical 离散，numeric categorical 和混合 object 明确拒绝。
连续图保留原 obs 顺序及所有点，NA 灰色不参与色条，色条标 color 列名；全 NA 灰图不编造色条范围。
离散图 legend 只显示 observed 类别并按声明/observed 顺序，NA 仅一次 Missing（若与真实标签冲突用 <NA> 并继续动态消歧）。
palette=None 使用 Matplotlib tab20；dict 必须**精确覆盖 observed labels，不接受 extra**，验证每个颜色，绝不读写 uns palette；连续图/无 color 图拒绝 palette。
feature 图只读一个精确 feature，标题为 ID，色条如 `geneA (layer:lognorm)`，零/常数正常，NaN 单独灰色，不进入色条；全 NaN 不建立色条。

Dotplot 复用同一汇总：横轴为 feature 请求顺序，纵轴从上到下为 group 声明/请求顺序；颜色=mean，不 z-score；
**面积=`max_size*(pct_expressing/100)`，0% 真零面积**，因此有有效测量的 0% 位置可无可见点。
无有效值/空组用灰 x，legend 仅一次 No valid cells；25/50/100% size legend 明示 Fraction above threshold (%)，
色条仅有有限均值时建立，标签 `Mean (source)`。另调 summary 核对支持量，不在返回值混入额外表。

Matplotlib 仅调用绘图时导入，无 Matplotlib/Scanpy 仍可 import 模块并汇总。
point_size/max_size 有限正数，alpha 有限 [0,1]，均非 bool；na_color 显式经 Matplotlib 验证，None 拒绝（透明色可用字符串 'none'）。
cmap 预先验证。ax 若提供必须原生 Axes，返回 identity；不提供仅新建一个 Figure。
全部可验证输入和数值准备完成后才建图，输入失败不遗留新 Figure；不承诺 Matplotlib 绘制过程中任意异常回滚调用方 Axes。
不调用 show/save，不改全局 backend/rcParams、不用 seaborn；调用方自行管理 Figure 生命周期。

## tidy_table.py：pandas 元数据辅助（无公开函数）

只保留 `_metadata_columns`（列名校验）与 `_copy_metadata`（含 object 单元的深拷贝），供 `single_cell`、`verbs` 与私有 `_tidy_frame` 共用；不导入 AnnData/SciPy。原 `rename_columns`/`mutate_columns`/`arrange_rows`/`distinct_rows` 已删除，改用 `verbs.rename`/`mutate`/`arrange`/`distinct`（均接受 DataFrame，见 [TIDY_VERBS.md](TIDY_VERBS.md)）。

## single_cell.py：AnnData getters / setters 契约

| 函数 | 契约与默认值 |
| --- | --- |
| `get_metadata(adata, *, columns=None)` | `obs_id` + 选择的 obs 列；None 为全部 |
| `get_features(adata, *, columns=None)` | `feature_id` + var 列；symbol 可以重复，不用于矩阵索引 |
| `get_embedding(adata, key)` | 明确 obsm key；支持二维 ndarray 或对齐 pandas DataFrame；数组坐标为 `key:1` 起，DataFrame 保留列名 |
| `get_expression(adata, *, source, obs_ids=None, feature_ids=None, order='original', copy=True)` | 返回 `Expression(matrix, obs_ids, feature_ids)`，不是 AnnData；source 必填 `'X'` / `'layer:<key>'` / `'raw'`。raw 使用自己的 var_names；默认独立副本且不稠密化；`copy=False` 不承诺零拷贝 |
| `fetch_data(adata, *, obs_columns=None, feature_ids=None, source=None, embeddings=None, max_values=1000000, format='pandas')` | 联合宽表 `obs_id`、`obs:<name>`、`gene:<id>`；ndarray 坐标从 `<obsm key>:1` 起，DataFrame 为 `<obsm key>:<原字段名>`；None 的 obs_columns 不提取 metadata。少量表达需显式 source，细胞×所选基因超预算在读取矩阵/稠密化前拒绝；无表达不要求 source。embeddings 为 key 序列；如 `scores:T_cell` / `scores:B_cell` 保留字段语义；最终名称任何碰撞均报错，不覆盖 |
| `subset(adata, *, obs_ids=None, feature_ids=None)` | 原轴顺序的独立 AnnData；保留完整 metadata/分类 levels，原生 layers/obsm/obsp/varm 同步切片；raw 基因轴不随 var 筛选。警告继承表示、诱导图和 uns 旧结果需重评估，**不**自动删除或重算 |
| `set_metadata(adata, table, *, columns=None, id_column='obs_id', overwrite=False, allow_partial=False, inplace=False)` | ID 对齐，一次提交 obs；None 的 columns 写所有非 ID 输入列。默认全 ID 覆盖且禁止覆盖既有列；部分写需 allow_partial，未选细胞不动，新列未选位置为 NA；NA 真正写入，所有列验证后才提交 |
| `map_annotations(adata, *, groupby, mapping, column, overwrite=False, unmapped='error', inplace=False)` | 显式簇→注释；缺失/未映射默认 error，`'na'` 写 NA，`'keep'` 保留分组值（缺失仍 NA），不是保留旧目标注释。缺失 mapping key 拒绝 |
| `transfer_annotations(parent, child, *, columns, overwrite=False, inplace=False)` | child.obs 按 ID 部分回填；未选 parent 不动，child 的 NA 也回填；内部走同一安全 setter，不聚类 |

### 有意义的 embedding 字段示例

```python
# 假设 adata.obsm['scores'] 是已按 obs_names 对齐、列名为 T_cell/B_cell 的 DataFrame
scores = fetch_data(adata, embeddings=['scores', 'X_umap'], format='pandas')
# obs_id, scores:T_cell, scores:B_cell, X_umap:1, X_umap:2
# get_embedding(adata, 'scores') 仍直接返回 T_cell / B_cell，不改其 API。
# 若同时请求 gene:g1 和 embedding key='gene' 的字段 g1，则 ValueError，不覆盖。
```

### ID、dtype 与修改边界

- 所有对象两轴 ID 均须唯一、非缺失、非空白字符串。显式选择拒绝空列表、重复及未知 ID；None 表示全轴。默认源轴顺序，只有 get_expression 可显式 `order='request'`。不得把布尔、整数、None 或 NaN 强转字符串当 ID。
- 表格 ID 名与原 metadata 冲突明确报错，联合输出也检查最终列名冲突。重复列名、缺 ID、extra ID、lazy 表写入拒绝；lazy 必须由用户显式 collect。写入接受 原生 pandas.DataFrame。
- 所有 get 表格为独立结果；pandas 输出保留 pandas 分类 ordered flag、unused levels 和 nullable dtype。pandas 原生保留分类 levels、ordered flag、nullable dtype、NA 与有效零。写回**既有**分类列时保留目标 ordered flag，按输入类别顺序（非分类则首次出现顺序）追加新 levels，不丢原 levels。新分类列以输入表的语义为准。**既有非分类目标 + categorical 输入**：全覆盖按 ID 重排并采用输入 dtype（保留 unused levels 与 ordered）；局部写入先保留输入 levels，再按源轴首次出现顺序追加未选旧非缺失值，ordered 采用输入 flag，不能直接 cast 使旧值变 NA。选中位置的 None/NA 真正写入。
- 普通 object/string 字符串混合真实 NA、全 NA 字符串列保留字符串与真实缺失，不把缺失字符串化。数值 NaN 保持 NaN，nullable mask 保持 null，合法 0 不变；不擅自 drop NA。混合不可表达类型及非字符串分类 levels 默认报错，指向 pandas 通路；不承诺任意自定义对象的递归复制。
- pandas metadata 独立边界：obs/var、pandas obsm 的 get 输出、fetch 输出、subset 的 obs/var/raw.var 与 pandas obsm，以及 setter 输入和 candidate 的 object 单元格逐格 `deepcopy`，不只依赖 pandas `deep=True`。保留 index、分类与 nullable dtype；不为此额外复制/稠密化表达矩阵。嵌套 list/dict 或混合类型普通嵌套 metadata 按既有 pandas 隔离边界处理；pandas deep copy 不递归保证任意自定义对象。
- setter 默认返回独立 AnnData，需接住返回值；显式 `inplace=True` 原位并返回同一对象。`inplace=False` 在原生复制后额外隔离 obs/var/raw.var 与 pandas obsm 的嵌套 object metadata（含未选择的列）；view 原位写拒绝，view+inplace=False 明确复制。backed 写入和表达读取拒绝，先显式 `.to_memory()`；不隐式加载/修改磁盘文件。
- 对 metadata 的 `deepcopy` 失败报 TypeError 并拒绝提交；不保证任意自定义对象的 `__deepcopy__` 实现、外部引用或任意 uns 内容都能安全隔离，也不能撤销自定义方法自身的外部副作用。失败原子性限本 API 的验证/构建提交边界，不是外部 AnnData 全局保护、磁盘事务或并发安全保证。不能阻止用户直接修改 `.obs`、counts、layers；不推断 X/raw 的生物学含义。原生结果已用小型合成数据直接交给 Scanpy `pp.calculate_qc_metrics(..., percent_top=None)` 验证，不代表真实分析验证。

## sample_analysis.py：共用样本和分组契约

- **sample、library、patient 不自动等同。** `sample_column` 是 obs 列；所有非缺失 ID 必须为非空白字符串，不把数字、bool 或 NA 转成字符串。obs_names / var_names 沿用严格 P1 唯一 ID 验证。
- `samples=None` 仅取 obs 样本首次出现顺序。显式 samples 接受 pandas / pandas.DataFrame（不收集 lazy）；必须含唯一非空白字符串 `sample_id`，覆盖所有 obs 样本，可以额外声明无细胞样本，保留输入行顺序。不按协变量值猜测配对。
- 分组只接受非空字符串或字符串 categorical，unused 类别同样验证。`groups=None` 使用完整分类类别顺序（含 unused），否则首次出现。显式 groups 为无重复合法字符串序列，仅可选择观察到或分类声明的组；未知拼写报错，不静默补 0。选组不改分母或样本支持范围；空选择产生空组成表，pseudobulk 因无合格组合报错。
- sample ID 的 NA 始终拒绝。`missing='error'` 默认拒绝 groupby NA，`'drop'` 只排除缺失组标签，仍计入 n_total/n_missing。非法非缺失值即使 drop 也拒绝。
- 样本协变量与保留列 `group/n_cells/n_total/n_labeled/n_missing/denominator_n/proportion/included/pseudobulk_id` 冲突拒绝。安全按样本 ID 对齐，pandas/AnnData 保留分类、nullable dtype 与普通嵌套 metadata 的 P1 隔离边界；默认 Tibble 的 dtype 限制同 P1。均不修改输入，不维护新结果容器。

## sample_analysis.py：组成与设计契约

### `summarize_composition`

签名：`summarize_composition(adata, *, sample_column, groupby, samples=None, groups=None, denominator='all', missing='error', format='pandas')`。

返回原生 原生 pandas.DataFrame，完整 sample × selected-group 每组合一行，含样本协变量及：
`sample_id, group, n_cells, n_total, n_labeled, n_missing, denominator_n, proportion`。
`n_labeled` 为选组前全部非 NA 标签细胞，`n_missing=n_total-n_labeled`。
`denominator='all'` 除以所有样本细胞数；`'labeled'` 除以所有有标签细胞数，**不随 groups 选择重算**。
无细胞样本分母 0 → 比例 NA（pandas NaN），而非 0；有细胞且正分母、某组未观察 → 比例有效 0。
全缺失标签且 labeled 分母同样为 NA；drop + all 时比例和可小于 1。不做细胞伪重复显著性检验。

### `aggregate_pseudobulk`

签名：`aggregate_pseudobulk(adata, *, sample_column, groupby, source, samples=None, groups=None, min_cells=1, missing='error')`。

- 返回**原生 AnnData**：X 为 CSR int64 counts 求和，var 继承所选来源轴（raw 可以多 features）。source 必填 `'X'` / `'layer:<key>'` / `'raw'`，不根据名称认 counts；backed 要显式 `to_memory()`。
- 仅 numpy dense / SciPy sparse；非负、有限、整数值，允许 float 储存整数，不允许 bool/complex、log 小数、NaN/Inf/负数。先验证原始稀疏 stored values（包括 duplicate entries），再 cast/sum。保守 int64 上界为**全部存储 counts 的 Python 整数总和 ≤ int64 max**；即使每个输出单独不溢出，总和越界也明确拒绝。浮点超过可表示的 int64 范围拒绝，不能恢复浮点存储前已经损失的精度。
- sparse indicator @ counts，不对整个稀疏矩阵调用 toarray，不按组 densify。不平均/标准化、不创建命名 counts layer（AnnData 0.13 原生 layers[None] 是 X 的访问方式，不是本函数复制）。
- min_cells 是非 bool 正整数，只输出 n_cells ≥ min_cells 组合；不足/空组合不造全 0 伪样本。所有组合不足时明确报错。足够细胞的真实全 0 library 保留。
- pb.obs 有 sample_id/group/n_cells、样本协变量及样本细胞总数；obs_names 按 sample 表 × groups 顺序分配稳定唯一 `pb000001` 等，不拼接易碰撞的样本/组字符串。
- 审计路径 **`pb.uns['sctidy']['pseudobulk']['support']`** 是完整支持表 pandas DataFrame，含额外空样本、unused 组和未纳入组合：sample_id/group/n_cells/included/pseudobulk_id/n_total/n_labeled/n_missing 及样本协变量。未纳入的 pseudobulk_id 是 categorical 的真实 missing，不是空字符串。审计字典还记录 source/sample_column/groupby/min_cells/missing。
- 实际 h5ad 往返已验证审计缺失 ID、分类、nullable Int64、稀疏 counts；不修改 `ad.settings`。不保证任意 metadata 都可序列化：保留的嵌套 Python object、用户输入 pandas StringDtype 等仍受原生 AnnData writer 限制（0.12 的 nullable string 写入需要用户显式选择相应设置或预先准备兼容 dtype）；本函数不暗改设置、丢 dtype 或保存文件。

### `check_sample_design`

签名：`check_sample_design(samples, *, condition, biological_unit, sample_column='sample_id', categorical_covariates=None, numeric_covariates=None, pair_column=None, reference=None)`。

输入为样本表而非 cells 表。必须显式 biological_unit；传 sample_id 代表用户明确声明生物重复就是样本，不默认 patient=sample/library。
所有请求 ID/设计列 NA 拒绝；condition/categorical/pair 必须非空字符串或字符串 category，numeric 显式指定且为有限实数非 bool。列表重名、与 condition 冲突、跨类型重用拒绝。
condition 仅用实际观察 levels（分类按类别顺序过滤 observed，否则首次出现），reference 默认首个 observed 或显式选真实 level。
构建设计：intercept + condition reference dummies + 显式协变量 + pair 固定效应（已在 categorical 列表则只加一次），**不自动加 biological_unit 固定效应**。

普通 dict，恰好四个字段：

| 字段 | 内容 |
| --- | --- |
| `condition_summary` | pandas，每 condition 的 n_samples / n_biological_units |
| `design_matrix` | pandas 数值表，以 sample_id 为索引 |
| `diagnostics` | pandas issue / severity / message，不自动删行、聚合或执行 DE |
| `design_info` | plain dict：n_samples/n_units/n_columns/rank/residual_df/full_rank/reference |

rank 使用 `numpy.linalg.matrix_rank`，residual_df = n_samples - rank。
报告 single condition、每条件独立 unit < 2、重复 unit、设计列线性相关（混杂/秩不足，不擅指哪一效应）、residual_df ≤ 0、pair 缺全部 observed 条件、同 pair × condition 多 sample、跨条件 unit 未声明 pair。
合法但不足设计保留全部描述性结果；schema/缺失/非法输入才抛错。
**full_rank 仅描述所构建设计，既不是“可以做 DE”的判断，也不是条件效应 estimability 的完整判定。** 多 cells/多 libraries 不能增加独立生物重复；不推断技术重复或重复测量的随机结构。

## scanpy_workflow.py：工作流契约

**共享写入边界。** source 必填 `X` / `layer:<key>` / `raw`，不猜 counts；两轴 IDs/columns 严格验证。backed 拒绝，view 原位拒绝，默认 `inplace=False` 独立复制；显式 `inplace=True` 原位返回同一对象。普通嵌套 metadata 隔离沿用 P1 边界，不保证任意自定义对象。临时计算并准备 candidate 后提交；显式 `inplace=True` 不复制全 layers，默认完整复制 AnnData；不稠密化整个稀疏矩阵；失败原子性不包括内存耗尽、并发、磁盘或外部副作用。counts 使用非负有限非 bool/complex 整数值与全部 stored counts 总和不超过 int64 max 的保守边界。不自动 filter/subset，仅 normalize_log1p(set_x=True) 明确替换 X；保留 counts/raw 和无关结果，警告旧下游未重算。`uns['sctidy']['scanpy_workflow'][operation]` 仅记录每操作最近配置，保留未知 dict 键，非 dict 历史节点拒绝；不是完整历史或自动审计，保留的未知旧 audit 键不代表本次配置。

Scanpy 按需导入；已核实实际 **Scanpy 1.11.3** API，非跨所有版本兼容承诺。

### `calculate_scanpy_qc`

```python
calculate_scanpy_qc(data, *, source, qc_vars=None, percent_top=None,
                    overwrite=False, inplace=False)
```

- 显式 counts source，调用 `sc.pp.calculate_qc_metrics(..., log1p=False)`，只生成自然计数指标，减少冗余。
- `qc_vars` 为 source var 上**非缺失 bool 列**的唯一列名列表；None / [] 均不额外计算 feature-set 比例。不自动猜物种、线粒体基因名或正则。
- `percent_top=None` 默认不生成 top-N 指标，避免小数据触发 Scanpy 默认 500 越界。显式序列须唯一正整数、非 bool、每项不超过 source n_vars；[] 也允许。
- obs 与 feature QC 均加 `qc:` 前缀（如 `qc:nCount_RNA`、`qc:n_cells_by_counts`）。X/layer 来源写 obs + 主 var；**raw 来源始终仅安装当前 obs QC，并清理主 var 旧 QC**，即使恰巧同轴也不写主 var feature QC，并记录 `feature_qc_written=False`；不写或清理 raw.var。本接口不提供 raw feature-QC 返回表。
- **整个 `qc:` 命名空间保留给本适配器**。`overwrite=False` 时，obs 或主 var 存在任一旧 `qc:` 列即拒绝（包括与本次输出无交集的列及 `qc:` 本身），不提交。`overwrite=True` 时，计算成功后先在独立 candidate 中清理 obs/主 var 的全部 `qc:` 列，再安装当前结果；更换 source、qc_vars 或 percent_top 不残留旧指标，raw 来源也清理主 var 旧 QC。保留前缀外 metadata（如 `user_qc:keep`、`QC:keep`）、分类、nullable dtype 及普通嵌套 metadata，不改任何矩阵。
- 对非 canonical、含 duplicate 的稀疏 counts，在临时 QC counts 上执行 `sum_duplicates()`，避免同一 feature 的重复 stored entries 导致检出数过计；不改源矩阵及其原始存储。

### `normalize_log1p`

```python
normalize_log1p(data, *, source, target_sum=10000.0, layer='lognorm',
                set_x=False, flavor='scanpy', overwrite=False, inplace=False)
```

- source 为严格 counts；raw **feature IDs 集合及顺序必须与主 var 完全一致**，不同轴明确拒绝，不丢弃/重排 features。
- `target_sum` 有限正实数、非 bool；layer 为非空白字符串（不能 None）。目标 layer 已存在默认报错；overwrite=True 也**不能覆盖同 source layer**，保护 counts。
- `set_x` 必须 bool。`source='X', set_x=True` 始终拒绝，即使 overwrite=True；应先由用户保存 counts layer，再明确 source 指该 layer。
- `flavor='scanpy'`（默认）对临时 float CSR 显式执行 `sc.pp.normalize_total(target_sum=...)`，再 `sc.pp.log1p(base=None)`，输出 CSR 浮点 layer。`flavor='seurat'` 逐位复现 Seurat 6.0.1 `NormalizeData(LogNormalize)`：每个细胞 `log1p(x * (int(target_sum) / library_size))`，用 C 库 `log1p`；`target_sum` 须为整数值（Seurat C++ 将 scale.factor 截为整数）。两者仅差约 1 ulp，但会改变并列，影响 Wilcoxon 等基于秩的 marker p 值。audit 记录 `flavor`。源 data/indices/indptr 字节及非canonical duplicate 存储不变。
- 默认保留原 X，不将 layer-only 结果误标为 X 已 log。只有 set_x=True 才替换工作 X，并写标准 `uns['log1p']={'base': None}`，其余 uns 保留。
- 零 library 保持零、警告并记录 `zero_library_cells` 数量，不标 NA、不删除。原生 Scanpy 也可能同时发出 zero-count warning。

### `select_highly_variable`

```python
select_highly_variable(data, *, source, flavor, n_top_genes, batch_column=None,
                       n_bins=20, span=0.3, batch_combine='scanpy',
                       overwrite=False, inplace=False)
```

- 只标记、不 subset，raw 同样要求与主 var 完全同轴。flavor 仅 `'seurat'` / `'seurat_v3'`，不自动切换。
- seurat：**用户显式声明 source 是非负、有限、自然 log1p normalized 数据**。接口仅做实数数值检查，无法自动证明 normalization 真实性，不能以整数/小数判断归一化。稀疏重复先 copy 转浮点并规范化，再验证逻辑值；不在整矩阵上 dense exp。Scanpy 原生在稀疏 stored values 上做 expm1。
- seurat_v3：严格 counts 验证，真实调用 skmisc LOESS。缺 `skmisc` 明确 ImportError，不自动安装；LOESS 数值失败原样报错，不换 flavor。
- `n_top_genes` 正整数非 bool 且 ≤ n_vars，`n_bins` 整数非 bool 且 ≥2，`span` 有限非 bool、在 (0,1]；两 flavor 均验证这些显式参数。
- batch_key 如提供须为 obs 合法列名，值为非缺失、非空白字符串或字符串 categorical；数值 batch 拒绝，unused levels 在临时副本移除，不作为空 batch，不改原 obs 类别。
- `batch_combine` 决定有 batch_key 时如何合并各 batch 的选择。`'scanpy'`（默认）为 Scanpy 原规则。`'seurat'`（仅 `flavor='seurat_v3'` 且必须给 batch_key）复现 Seurat 5+/6 split layers 上 `FindVariableFeatures` + `.GetConsensusFeatures`：每个 batch 按 vst 标准化方差降序取前 n_top_genes，再按入选 batch 数降序、batch 内位次中位数升序、特征名字节序（C locale）排序取前 n_top_genes。此时 `highly_variable_nbatches` 为入选 batch 数，`highly_variable_rank` 为 0 起的共识位次（未入选为 NaN），不写 `highly_variable_intersection`；`means`/`variances`/`variances_norm` 仍为 Scanpy 的 batch 汇总。标准化方差在数学上完全相等的特征，Seurat 按末位舍入噪声排序、ScTidy 按输入顺序，可能导致相邻位次对调。
- 写标准 HVG var 列，以实际 Scanpy 输出为准；`uns['hvg']` 记录 flavor/source/batch_combine/本次参数。
- **保留字段名（HVG 族）**：`highly_variable`, `means`, `dispersions`, `dispersions_norm`, `variances`, `variances_norm`, `highly_variable_rank`, `highly_variable_nbatches`, `highly_variable_intersection`。
  已有任一族字段或 uns['hvg']，即使另一 flavor 本次不会生成它，overwrite=False 仍拒绝；overwrite=True 先在 candidate 清除旧族再写新结果，避免误导旧统计。其他真实 var metadata 不盲删。

### `scale_data`

```python
scale_data(data, *, source, layer='scaled', zero_center=True, max_value=None,
           mask_var=None, allow_dense=False, max_dense_bytes=1_000_000_000,
           flavor='scanpy', vars_to_regress=None, overwrite=False, inplace=False)
```

- `flavor='scanpy'` (default) calls `sc.pp.scale`. It does no regression, clips both tails at `max_value`, and rejects constant features that produce nonfinite values.
- `flavor='seurat'` mirrors Seurat `ScaleData`:
  - `vars_to_regress` (obs column names) are regressed out first as OLS residuals with an intercept. Numeric/bool columns enter as-is, string/categorical columns are treatment-coded (strings use sorted levels), and aliased columns are dropped. The rank is recorded as `regression_rank`.
  - Features are then centred and divided by the sd with n-1.
  - Constant features become 0.
  - Only the **upper** tail is clipped at `max_value`; pass `max_value=10` for the Seurat default.
- `vars_to_regress` without `flavor='seurat'`, an unknown column, or missing values all raise. Agreement with Seurat 6.0.1 is checked against the R 4.6.2 fixture in `benchmarks/seurat_scale_data/` (atol 1e-10).
- Layer storage: `mask_var=None` writes a dense float64 layer over all features. With `mask_var` only the selected features are scaled and the layer is a float64 `scipy.sparse.csr_matrix` that stores every selected value in every row (exact zeros included) and has no stored entries for unselected features; its dense equivalent is bitwise the former dense layer with 0 for unselected features (`layer.toarray()`; scipy writes a stored `-0.0` as `+0.0`, which can only occur for dense sources holding `-0.0`). The latest config records `layer_format` (`'dense'` or `'csr_selected'`).
- `max_dense_bytes` (bytes) bounds the allocations actually made (recorded as `dense_bytes`): the dense work array over the selected features plus the output layer (dense over all features, or the CSR data/indices/indptr).
- ScTidy consumers of a scaled layer (`run_pca`, `run_diffusion_map`, `run_pls`, `add_module_score`/`score_cell_cycle`, `plot_annotated_heatmap`, getters/plots) give bitwise the same results for the CSR layer as for the former dense layer. `get_expression` keeps the stored format, so it returns a CSR slice of this layer.

## sc_expression_comparison.py：描述性表达比较

完整接口：`summarize_celltype_state_expression(data, *, source, group_1, group_2, cell_type_column, state_column, sample_column, expression_scale, normalization, size_factor_column, pseudocount, feature_ids=None, max_values=1000000)` 与 `summarize_state_expression(data, *, source, state_values, state_column, sample_column, expression_scale, normalization, size_factor_column, pseudocount, feature_ids=None, max_values=1000000)`。两者只接受原生 AnnData/ScTidyObject，明确读取 `X`、`layer:<key>` 或 `raw`，通过 `get_expression` 按所选来源 feature ID 对齐；子集结果保持该来源原始 feature 顺序，不按 symbols 合并。

仅支持调用者声明的 `linear_nonnegative` 尺度，以及 `normalization_method='none'`（size_factor_column 必须为 None）或显式 `size_factor`（所有输入细胞的因子均须为有限正实数）。无 log 反变换、自动 library scaling、检测过滤或隐含标准化。比较标签保留字符串/数值/布尔类型区别；缺失选择标签不匹配且会诊断。expression 必须为实数、有限、非负值；不修改输入对象。

`statistics` 是按选中细胞加权的组均值及 `log2((mean_1+pseudocount)/(mean_2+pseudocount))`，方向 group_1/group_2；样本表另按每个观测 sample×group 的细胞计算，不将样本均值平均成 pooled mean。`sample_column=None` 明确表示样本标签未知。样本数不证明独立生物学重复。结果只有 statistics、sample_statistics、group_info、diagnostics、parameters 五张表，无 p/q 值、显著性或 Monocle 推断。pseudocount=0 时保留两侧零的 NaN 和单侧零的正负无穷，并给出 effect_status。max_values 约束 pooled 与实际样本/组/feature 输出表的总标量数，不是输入矩阵预算。

需要跨独立样本进行条件推断时，复用 [aggregate_pseudobulk](#aggregate_pseudobulk)、[check_sample_design](#sample_analysispy-样本设计检查)、[run_pseudobulk_de](#differential_expressionpy-独立-pseudobulk-de-契约)；同一主体的两状态对比应按真实完整配对设计评估并使用 `run_pseudobulk_de(..., design_mode='subject_fixed_effect')`（见[配对设计](#配对-pseudobulk-de-设计design_modesubject_fixed_effect)）。后者的 fitted contrast/reference 系数方向不同于此处描述性 group_1/group_2 效应。它们是样本级计数模型，不是 Monocle2 `differentialGeneTest`/`branchTest` 或 Monocle3 `run_monocle3_graph_test` 的等价物；分支、轨迹依赖检验及原 R 图接口仍未实现。

## differential_expression.py：独立 pseudobulk DE 契约

完整签名：`run_pseudobulk_de(adata, *, source, group, condition, biological_unit, reference, contrast, design_mode='independent', sample_column='sample_id', groupby='group', categorical_covariates=None, numeric_covariates=None, min_count=10, min_samples=2, alpha=0.05, max_values=1000000, method='deseq2', robust=False)`。`design_mode='independent'`（默认）每个生物学单位一个样本；`'subject_fixed_effect'` 为完整配对设计，见下节。不需要 Scanpy 或开启管道。仅小型 pseudobulk；source 必须是用户声明的原始 counts。

只读原生 AnnData，支持 view、拒绝 backed；复用 P1 严格 IDs/columns 和 P2 counts 验证（非 bool/complex、finite、非负整数、int64 保守总和边界）。raw 可不同轴。只验证精确选中 obs['group'] 的 counts，不会被别组 NaN 影响；不自动选择或合并组。sample_id 合法且组内唯一，biological_unit 在所选组的实际纳入样本间唯一；两 observed condition 必须恰好 reference/contrast，任一至少两个 unit。缺条件、第 3 条件、重复 unit、配对不支持。显式协变量无缺失，check_sample_design 数值矩阵满秩且 residual_df>0；不自动加入 unit fixed effect。接口角色及 sample_id 冲突拒绝；不接受 formula/交互。

min_count/min_samples/max_values 为非 bool 正整数；min_samples 不大于组内样本数；保留至少 min_samples 个样本 counts>=min_count 的基因。全过滤、原始或过滤后任一样本 library 全零均拒绝，不自动删样本。dense 前检查 `n_samples*n_source_features<=max_values`，预算不是总内存上限，不展开细胞表达。alpha 为非 bool 有限 (0,1)。

DESeq2 路线（`method='deseq2'`；已弃用别名 `'pydeseq2'` 结果相同并发出 FutureWarning）调用内置原生 DESeq2 1.54.0 移植 `sctidy/_vendor/deseq2`（LGPL (>=3)，含 LICENSE、NOTICE 与记录所读 R 源文件 SHA-256 的 SOURCE_MANIFEST.json；R `optim` L-BFGS-B 驱动移植自 R 4.6.2，GPL (>=2)；local dispersion trend 移植自 locfit 1.5-9.12，GPL (>=2)），运行时不导入 PyDESeq2、不需要 R。固定 `DESeq(test="Wald", fitType="parametric", sfType="poscounts", betaPrior=FALSE, minReplicatesForReplace=7, useT=FALSE, minmu=0.5)` 与 `results(contrast=<数值>, alpha, cooksCutoff 默认, independentFiltering=TRUE, pAdjustMethod="BH")`，设计为数值设计矩阵：poscounts size factors（`sctidy/_deseq2_size_factors.py`：除全零基因外全部基因参与，非零几何均值 `exp(sum(log(x[x>0]))/n)`，逐样本 median 比值后归一到几何均值 1）；gene-wise dispersion（moments/rough 初值、`fitDisp` 线搜索与 `fitDispGrid` 网格回退）；parametric trend 只用 `dispGeneEst > 100*minDisp` 的非全零基因，R `glm.fit` Gamma(identity) IRLS 自 `c(0.1, 1)` 起；prior variance 在残差自由度 m-p>3 时为 `max(varLogDispEsts - trigamma((m-p)/2), 0.25)`（`varLogDispEsts` 用 R `mad`），m-p≤3 时为 DESeq2 KL 模拟（`set.seed(2)`，R Mersenne-Twister/Inversion 逐位一致），m=p 时为 `varLogDispEsts`；MAP dispersion 与 dispersion outlier 规则；`fitNbinomGLMs` IRLS，未收敛或系数越界的行按 DESeq2 改用 R `optim(method="L-BFGS-B")`；Cook 距离、≥7 重复时离群值替换与 refit；`results` 的 Cook cutoff、independent filtering 与 BH。两组 Cook 启发式（≥3 个样本计数超过离群值时保留该基因，DESeq2 results.R 仅对含单个两水平因子的设计公式启用）只在 independent 且无协变量的设计启用；配对、带协变量与 `run_pseudobulk_design_de` 关闭（DESeq2 显式设计矩阵行为）。PyDESeq2 0.5.4 总是启用该启发式，故在这些设计上与旧结果可能不同。DESeq2 parametric 失败时按 DESeq2 自动改用 `fitType="local"`（`localDispersionFit`：对 `dispGeneEst >= 10*minDisp` 的基因 `locfit(log(disp) ~ log(baseMean), weights=baseMean)`，locfit 默认 nn 0.7、二次、tricube、自适应树 cut 0.8；`dispFit = exp(predict())`，Cook refit 时在新 baseMean 上重新求值），该路径已移植（`sctidy/_vendor/deseq2/_locfit.py`，与 R locfit 逐位一致）并发出带 DESeq2 提示的 UserWarning。LFC=contrast/reference，不用 formula 插值、不 shrink、不按显著性删行、不填 NA。attrs 记录 `method='deseq2'`（别名调用同样记录 `'deseq2'`）、`backend`（'native DESeq2 1.54.0 port (sctidy._vendor.deseq2)'）、`backend_version='1.54.0'`、`cooks_two_group_heuristic`、`size_factors_fit_type='poscounts'`、`size_factors_rule`、`alpha`、`dispersion_trend`（type ∈ parametric/local；parametric 含 coefficients；local 含 `requested`/`deseq2_type='local'`/`parametric_error` 与 `locfit` 拟合）、`dispersion_prior`（variance、rule ∈ mad/simulation/no_residual_df、var_log_disp_ests）与 `dispersion_rule`。与 R DESeq2 1.54.0 的一致性：合成数据全流程（含 L-BFGS-B 行、Cook 替换 refit、MAP 离群、零 contrast 组、两组启发式）逐基因各量 rtol 1e-10，测试机实测逐位一致，padj<alpha 选中基因相同（`tests/test_deseq2_native.py`）。后端异常原样传播，不额外重试。

返回八列 `feature_id, base_mean, log2_fold_change, lfc_se, stat, p_value, fdr, passed_filter`，每个 source feature 一行且顺序不变；未拟合六个统计量为真实 NaN，Cook/独立过滤 NA 保留。BH 仅当前 group+contrast 后端可检验/独立过滤基因，不跨组。attrs 只是便利，不是永久审计。两重复仅硬下限，不保证科学有效或统计充分。

`method`：`'deseq2'`（默认，即上述原生 DESeq2 1.54.0 移植；`'pydeseq2'` 为已弃用别名，结果逐位相同，发出 FutureWarning，attrs/history 记录 `'deseq2'`）或 `'edger_qlf'`。后者在同一验证、设计与 contrast 上运行原生 edgeR 5.0.0 quasi-likelihood 移植（`sctidy/_vendor/edger`，GPL (>=2)）：filterByExpr(design, min.count=min_count；不使用 min_samples/alpha)、keep.lib.sizes=FALSE、TMM、glmQLFit(legacy=FALSE, robust)、glmQLFTest。log2_fold_change=edgeR logFC，stat=QL F，p_value=QL F p 值，fdr=过滤通过特征上的 BH，lfc_se=NaN，base_mean=counts 除以 TMM 有效文库大小相对其几何均值后的均值；额外列 `log_cpm`=AveLogCPM。`robust` 只在 `method='edger_qlf'` 时允许为 True。attrs 记录 method、backend、filtering、normalization、norm_factors、robust、dispersion、average_ql_dispersion、df_prior，不含 DESeq2 路线专用的 size_factors_fit_type/size_factors_rule/alpha/backend_version/cooks_two_group_heuristic/dispersion_*。数值与 R edgeR 5.0.0 的一致性见 [EDGER_QL.md](EDGER_QL.md)。

## 配对 pseudobulk DE 设计（design_mode='subject_fixed_effect'）

调用：`run_pseudobulk_de(adata, *, source, group, condition, biological_unit, reference, contrast, design_mode='subject_fixed_effect', ...)`；此模式不接受额外 covariates。原独立 paired 模块与入口已合并移除。

- **完整配对是前提**：选定一个 `obs.group` 后，实际样本的 `obs.sample_id` 必须唯一、非缺失非空字符串，显式 biological_unit 列必须为有效主体字符串；主体重复是配对预期；配对完整性及每主体×条件唯一性检查仅针对所选组实际纳入样本。仅两个 observed 条件，恰为 reference/contrast，每主体恰好各一个样本，至少两个完整独立主体。缺对、同主体同条件技术重复、第三条件、NA/非法 ID 均拒绝；不自动删、合并、补齐。condition/biological_unit/group/sample_id 角色冲突拒绝，`biological_unit='sample_id'` 明确不能组成配对。不从细胞数或列名猜主体。
- **固定模型**：`subject_fixed_effect + condition`，安全内部 `unit/condition` 调用 `check_sample_design(..., biological_unit='unit', pair_column='unit')`。预先严格检查配对，诊断中的 repeated_biological_units 不机械拒绝。数值设计矩阵满秩，`n_samples=2*n_pairs`，`residual_df=n_pairs-1>0`；numeric contrast 只取 condition dummy，**log2FC=contrast/reference**。不用字符串 formula；用户列名/主体 levels 的标点、公式字符、特殊 Unicode 不参与解析或撞内部列名。无额外协变量、交互、时间序列或跨主体因果解释。接口无法证实调用者声明的独立性；两个 pair 只是硬下限，不是功效/科学有效性保证。
- **只读与矩阵**：显式 `X` / `layer:<key>` / `raw`，raw 允许不同 feature 轴；严格 finite、非负、非 bool 整数 counts 与 int64 保守溢出界限。只验所选组数值，组外 NaN 不污染所选组。view 支持、backed 拒绝（显式 to_memory）；无整 AnnData copy，不写任何 slot，不自动保存。metadata/dtype/unused categories/普通嵌套数据不变，沿用既有 helper 的非任意自定义对象保证边界。
- **过滤与预算**：min_count/min_samples/max_values 是非 bool 正整数，alpha 是有限非 bool real `(0,1)`；至少 min_samples 个样本 counts≥min_count 才拟合。原始/过滤后零 library、全过滤拒绝。按组实际样本×完整 source 特征先于 dense 检查 max_values，并非总内存上限。
- **后端与返回**：内置原生 DESeq2 1.54.0 移植（同上；不导入 PyDESeq2），固定 poscounts、Cook 替换 refit（≥7 重复）、显式 alpha、Cook cutoff 默认、independentFiltering=TRUE、数值 contrast；配对设计不启用两组 Cook 启发式（attrs `cooks_two_group_heuristic=False`）。不 shrink、不填 NA、不按显著性删返回行。dispersion trend/prior 与 attrs `dispersion_trend`/`dispersion_prior`/`dispersion_rule` 同上（parametric 失败时按 DESeq2 自动改用已移植的 locfit local trend 并警告）；最终后端异常原样传播，适配器无额外 fallback。
  返回原生 pandas DataFrame，严格八列 `feature_id, base_mean, log2_fold_change, lfc_se, stat, p_value, fdr, passed_filter`，保留全部源 feature 顺序；未拟合六统计真 NaN，Cook/独立过滤 NA 原样保留。FDR 只本次 group/contrast 后端可检验及独立过滤集合，不跨组。attrs 含方向、sample 对应主体、n_pairs、design_matrix、模型/范围，仅便利，不是永久审计或新 class。

## object_display：轻量只读观察

`glimpse(obj, *, max_items=5, max_columns=20, width=100)` 与 R glimpse 用途类似，
但 Python 返回 `None`，不返回原对象，也不替换默认 display。
可在已启用的流水线中写 `obj >>> glimpse()` 作末端观察，之后不要再接处理函数。
`peek(df, *, n=10, max_columns=20, width=100)` 只接受 DataFrame/Series，打印前 n 行，列名下一行给类型标记（`<chr>/<int>/<dbl>/<lgl>/<fct>/<ord>/<dttm>/<drtn>/<cpl>/<obj>`），缺失值按 pandas 原样显示；同样返回 `None`、不修改输入。
输出为终端/Notebook 通用纯文本，不依赖 HTML、rich 或 Jupyter。

- 参数必须是正的 Python `int`，拒绝 bool/非整数（TypeError）；非正值或 width < 40 报 ValueError。
  每行最多 width 个字符（不是终端字体显示单元）；长字符串/行截断。
  max_items 限制每个值预览，max_columns 限制表格列、MultiIndex 层及 AnnData key。
  内置容器最多深入三层，检测循环引用，不任意递归；集合预览不保证顺序。
- 原生 pandas DataFrame 显示行列 shape、索引/列类型，逐位置显示列名、实际 dtype 和少量值，
  支持重复列名、MultiIndex、空行列。Series/Index/Categorical/ExtensionArray 同样保留实际 dtype；
  category 显示 ordered 与 categories 有界预览；NA、None、NaT 与有效 0 不合并。
  不做全列 NA 计数或统计推断，也不兼容 Tibble。
- NumPy ndarray（含 0D、多维、非连续、masked）显示真实类型、shape、dtype 和少量坐标取值，
  不 flatten/ravel 整块；mask 显示 `<masked>`。
  SciPy sparse matrix/array 仅显示 shape、dtype、format、nnz，不 densify 或取全量 repr。
- AnnData 显示 n_obs/n_vars、shape、isbacked/is_view、obs/var 的有限列名与 dtype、
  layers/obsm 的有限 key。不访问 X/raw/layer 值，不读取或计算 backed 表达数据。
- 支持 dict/list/tuple/set/frozenset/range/string、数值、bool、None、日期时间、普通与内置函数。
  函数显示真实名称和有界参数签名（参数种类/默认值；不求值注解），不可获取签名时明确标注。
  generator/iterator 不消费，不调用 next。未知自定义对象仅类型摘要，不调用其 repr/property；
  不承诺覆盖所有第三方类型。repr 仅用于受限的内置/日期时间/NumPy scalar 值预览。
- 导入仅用标准库；类型分派只查 sys.modules 中已加载的 pandas/numpy/scipy.sparse/anndata。
  用户提供原生科学对象时相应包自然已加载；普通对象使用不要求安装科学依赖。
  不修改输入或 pandas/NumPy 全局 options，不注册 display hooks，不自动保存或传输数据。

### FASTQ 上游（单样本 10x GEX）

- `run_cellranger_workflow(sample_id, fastq_dir, transcriptome, output_dir, *, cellranger='cellranger', n_jobs=None, memory_gb=None, include_introns=True, chemistry='auto', total_memory_gb=None, run=False)`：返回阶段计划/结果字典，含 run_dir、BAM、filtered H5/MTX 路径、步骤与工具。默认 dry-run。
- `plan_cellranger_workflow(sample_id, fastq_dir, transcriptome, output_dir, *, cellranger='cellranger', n_jobs=None, memory_gb=None, include_introns=True, chemistry='auto', total_memory_gb=None)` / `execute_cellranger_workflow(plan, *, run=False)`：仅 Cell Ranger count（固定 `--create-bam true`）；不再规划或运行 velocyto，`gtf`、`repeat_mask`、`velocyto`、`samtools`、`samtools_threads`、`samtools_memory_mb` 已删除。
- `fastq_to_object(sample_id, fastq_dir, transcriptome, output_dir, *, backend=None, cellranger='cellranger', samtools='samtools', n_jobs=None, memory_gb=None, include_introns=True, chemistry='auto', output_h5ad=None, run=False, star='STAR', starsolo_genome_dir=None, starsolo_whitelist=None, starsolo_chemistry=None, starsolo_strand='Forward', bam_sort_memory_gb=None, total_memory_gb=None)`：`backend` 必须显式为 `'cellranger'`（仅表达 counts）、`'starsolo'`（counts + spliced/unspliced/ambiguous）或 `'both'`；签名中的 `None` 只是哨兵，缺失/未知值抛出列出选项的 `ValueError`，`'velocyto'` 抛出说明已删除并改用 STARsolo 的 `ValueError`。both 完整预检后顺序运行，返回 `{'cellranger': obj, 'starsolo': obj}`；只有显式 output_h5ad 才保存，both 要求两个独立路径。
- `fastq_to_h5ad(sample_id, fastq_dir, transcriptome, output_dir, *, output_h5ad, backend=None, run=False, **kwargs)`：`fastq_to_object` 薄封装，`output_h5ad` 与 `backend` 必需；`run=True` 返回原生 AnnData（both 为 dict）。
- 已删除：`run_velocity_quantification`、`merge_cellranger_velocity`、`read_cellranger_velocity`（velocyto/loom 路线）；改用 STARsolo 后端或 `starsolo_workflow.read_starsolo_velocity`。
- 厂商子进程（Cell Ranger、Space Ranger、SAW、STARsolo/samtools）执行时只获得白名单最小环境（见 [FASTQ_WORKFLOW.md](FASTQ_WORKFLOW.md)「厂商子进程环境与日志清理」）；SAW `stereo_log` 与 Martian `_log`/`<sample_id>.mri.tgz` 中的 `[environ]` 值在运行结束后（成功或失败）替换为 `<redacted by ScTidy>`，行保留；返回 plan 增加 `log_redaction`（仅路径与计数）。

以上是 10x Gene Expression 上游计数接口，不支持任意裸 BAM 或其他协议；不运行 QC、归一化或 velocity 模型。详见 [FASTQ_WORKFLOW.md](FASTQ_WORKFLOW.md)。

STARsolo 新入口（starsolo_workflow.py）：`plan_starsolo_workflow(sample_id, fastq_dir, genome_dir, whitelist, output_dir, *, chemistry=None, strand="Forward", star="STAR", n_jobs=2, memory_gb=64, bam_sort_memory_gb=4)`；`run_starsolo` 同参数加 `run=False`；`read_starsolo_velocity(run_dir, *, sample_id, output_h5ad=None, overwrite=False)` 返回 ScTidyObject。reader 以 Gene/filtered 为目标，优先 Velocyto/filtered、仅在其目录不存在时回退 raw，并严格按 gene/cell ID 对齐。统一入口增加 backend/star/starsolo_genome_dir/starsolo_whitelist/starsolo_chemistry/starsolo_strand/bam_sort_memory_gb；both 预检、返回和保存契约见 [FASTQ_WORKFLOW.md](FASTQ_WORKFLOW.md)。STAR index 必须兼容运行 binary，工具不会自动重建参考。


## Generated API inventory

The canonical public signatures are generated from `scripts.source_inventory.inventory()` and stored in `docs/api_manifest.json`. STARsolo accepts `samtools` for BAM indexing; `fastq_to_object` forwards its top-level `samtools` value to that backend.

## Scrublet doublets（官方薄封装，独立评分/删除）

`sc_doublets.run_scrublet` 与 `ScTidyObject.RunScrublet`：
必须显式 `source`、`library_column`，每捕获库调用官方 Scrublet，默认副本，显式 inplace。
输出 `scrublet_score` / `scrublet_class`，记录位于 `uns['sctidy']['scrublet']`。
自动阈值失败保留有限分数与 NA 分类；小库、零 counts 不伪造分类。
`remove_doublets` 与 wrapper 方法 `RemoveDoublets` 是独立删除入口，
`unassessed='keep'/'drop'/'error'`，默认 keep。评分应在 QC 后、归一化前执行。
默认 `expected_doublet_rate=0.1` 是固定先验，不从库大小估计；`n_prin_comps=30`、
`min_cells=30`、`random_seed=42`。完整签名见生成 inventory，参数及 RNG 边界见
[SCRUBLET.md](SCRUBLET.md)。旧 scDblFinder 实现与文档为历史保留，不是当前公开评分入口。

## Basic mainline additions and recovery contracts

See [BASIC_MAINLINE.md](BASIC_MAINLINE.md) and the executable
[synthetic notebook](../examples/basic_mainline_workflow.ipynb) for gene QC,
independent QC flags, explicit filtering, unique-cell retention, low-expression
flags, optional scaling, multiple Leiden resolutions, marker support and manual
annotation evidence. Exact current signatures are generated from actual source
in `api_manifest.json`; `scripts/source_inventory.py` is authoritative.

## Optional Harmony integration (task3)

`sc_integration.run_harmony` and the wrapper method
`ScTidyObject.RunHarmony`: native AnnData or wrapper, copy by default, explicit
`inplace=True`, exact output obsm key. Corrects a supplied embedding only.
Full signature, bounds, ownership policy and provenance: [HARMONY_INTEGRATION.md](HARMONY_INTEGRATION.md).

## Seurat CCA/RPCA integration (batch 7)

`sc_seurat_integration.run_seurat_integration` and the wrapper method
`ScTidyObject.IntegrateLayers`: native port of Seurat 6.0.1
`IntegrateLayers(method = CCAIntegration / RPCAIntegration)` for LogNormalize
data in exact mode (exact SVD and exact Euclidean neighbours instead of
irlba/Annoy). `source` is the explicit log-normalized expression, `batch_column`
defines the layers (first-appearance order), `reduction` is the embedding to
correct; CCA uses the joint Seurat-style `scale.data`, RPCA rescales and runs PCA
per batch as Seurat does. Writes `obsm['X_integrated_cca'|'X_integrated_rpca']`
and a JSON-safe record under
`uns['sctidy']['integration']['run_seurat_integration']`; copy by default,
`inplace=True`/`overwrite=True` explicit, no autosave. SCT is not supported.
Details, rename table, oracle tolerances and limits:
[SEURAT_INTEGRATION.md](SEURAT_INTEGRATION.md).

## SingleR single-reference annotation (batch 8)

`sc_singler.run_singler(data, reference, *, label_column, source,
reference_source, ...)`: native port of SingleR 2.16.0 `SingleR()`
(`trainSingleR` + `classifySingleR`) for one reference with classic markers:
scaled-rank Spearman scores, per-label quantile, fine-tuning, `pruneScores`
and cluster mode (`groupby` = R `clusters`). Both sources are explicit
log-expression. Writes obs `<key>_labels`, `<key>_pruned_labels`,
`<key>_delta_next`, obsm `<key>_scores` and a record under
`uns['sctidy']['annotation']['run_singler'][key]`; `return_type` is
`'query'`, `'predictions'` or `'both'`; copy by default,
`inplace=True`/`overwrite=True` explicit, no autosave. `de_method`
`'wilcox'`/`'t'`, `aggr_ref=True` and `features` (R `restrict`) raise
`NotImplementedError`. Rename table, reproduced behaviour, oracle and limits:
[SINGLER.md](SINGLER.md).

## fastMNN batch correction (batches 9, 11)

`sc_fastmnn.run_fastmnn(data, *, batch_column, source=None, reduction=None,
features=None, k=20, prop_k=None, cos_norm=True, n_dist=3, n_comps=50,
weights=None, merge_order=None, auto_merge=False, min_batch_skip=0,
correct_all=False, get_variance=False, nn_method='kmknn',
key_added='X_fastmnn', ...)`: native
port of batchelor 1.30.0 `fastMNN(x, batch)` (with `source`: explicit
log-expression, cosine normalization, multi-batch PCA, MNN correction) or
`reducedMNN(x, batch)` (with `reduction`, e.g. `'pca'`) in exact mode (exact
SVD instead of irlba; exact Euclidean neighbours). `nn_method` is R `BNPARAM`:
`'kmknn'` (default) ports R's default `KmknnParam()` including its order of
exactly tied neighbours; `'exhaustive'` = `ExhaustiveParam()` (ties by lower
index). The two differ only when distances are exactly tied. Writes obsm
`key_added`, varm `<key>_rotation` (record for
`source='raw'`) and a record with merge order, MNN pairs, `batch_size`,
`skipped` and `lost_var` under
`uns['sctidy']['integration']['run_fastmnn'][key]`; copy by default,
`inplace=True`/`overwrite=True` explicit, no autosave. Rename table, tie rule,
oracle and limits: [FASTMNN.md](FASTMNN.md).

## Optional clustering workflow (task4)

```python
run_clustering(data, *, reduction='pca_harmony', resolutions=(0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9), n_pcs=None, neighbors_key='neighbors', cluster_method='leiden', cluster_prefix=None, umap_key='umap', n_neighbors=15, min_dist=0.5, spread=1.0, random_seed=0, default_resolution=None, identity_column=None, overwrite=False, inplace=False)
```

`ScTidyObject.RunClustering` is a thin delegate of `sc_clustering.run_clustering`. Explicit existing representation, graph/all categorical
Leiden resolutions/UMAP, independent same-type copy by default and exception
atomic inplace outputs. Selection requires an explicit identity column and one
matching resolution. Bounds, physical ownership, identity registry, latest
h5ad-safe config and Seurat scientific differences:
[CLUSTERING_WORKFLOW.md](CLUSTERING_WORKFLOW.md).

## Clustering resolution overlay（task5）

`sc_cluster_visualization` 提供只读 `ClusterTransitions(nodes, edges)` 原生 NamedTuple/pandas 表及原生 plotnine ggplot；不聚类、不选择 resolution、不改变 identity。完整参数、表列、incoming 分母和 R 差异见 [CLUSTREE_OVERLAY.md](CLUSTREE_OVERLAY.md)。

```python
summarize_cluster_transitions(data, *, prefix='scanpy_leiden_res_', reduction='umap', dims=(0, 1))
```

`ScTidyObject.SummarizeClusterTransitions` 是同参数薄转发；绘图见 `sc_clustree_plotting.plot_clustree`。`run_clustering` 默认列 `scanpy_leiden_res_<r>` 对应 overlay `prefix='scanpy_leiden_res_'`；Seurat 路线为 `seurat_louvain_res_`。只筛 incoming ≥ prop_filter，分母为原始 target 大小；相邻分区允许拆分与合并，箭头不表示轨迹。

### Task6 marker-to-manual-annotation workflow

See [MARKER_ANNOTATION_WORKFLOW.md](MARKER_ANNOTATION_WORKFLOW.md) and the linear synthetic notebook.
`sc_markers.find_all_markers(data, *, source, groupby, method='seurat', features=None, groups=None, logfc_threshold=0.1, min_pct=None, min_diff_pct=None, only_pos=None, max_cells_per_ident=None, random_seed=None, min_cells_group=3, return_thresh=None, pseudocount=None, base=None, test=None, adjusted_p_value_cutoff=None, final_min_log2_fc=None, final_min_pct_in_group=None, final_min_pct_difference=None, exclude_qc_genes=None, exclude_ensembl=None, top_n=None, sample_column=None, gene_symbol_column=None)` (wrapper `ScTidyObject.FindAllMarkers`, same parameters) runs one-vs-rest markers with one of two distinct algorithms; `None` resolves to each method's own default, and a parameter that belongs only to the other method raises `ValueError`. Both return the columns `p_value, avg_log2_fc, pct_1, pct_2, adjusted_p_value, cluster, gene_id` (Seurat `p_val, pct.1, pct.2, p_val_adj, gene`) and record `attrs['method']`, but `avg_log2_fc`, `p_value` and `adjusted_p_value` (Bonferroni for Seurat, BH for Scanpy) are computed differently per method and are not interchangeable. The comparison table with all per-method defaults is in [MARKERS.md](MARKERS.md).

`method='seurat'` (default) is a Seurat 6.0.1 `FindAllMarkers` port; `test` selects `test.use`: `'wilcox'` (default, presto 1.1.0 ranking), `'t'` (Welch two-sample `t.test`, Seurat `DiffTTest`) or `'LR'` (binomial GLM likelihood-ratio test of the expression of one feature, Seurat `LRDETest` without latent variables; the identity is the response). Identities are taken in categorical (observed) or sorted order, one vs all other cells; `pct_1/pct_2` (R `pct.1/pct.2`) use R `round(x, 3)`; `avg_log2_fc` uses all group cells before downsampling; prefilters `min_pct=0.01`, `min_diff_pct=-inf`, `logfc_threshold=0.1` (signed with `only_pos=True`); `max_cells_per_ident` downsamples with R `set.seed(random_seed)` + `sample` (default seed 1); rows sorted by `p_value`, then `-|pct_1-pct_2|`; `adjusted_p_value` is Bonferroni over all source features; `p_value >= return_thresh` (0.01) and NaN p values dropped; `pseudocount=1.0`, `base=2.0`; identities below `min_cells_group` are skipped with a warning, and an identity whose test fails in Seurat (for `'t'`, data essentially constant) is skipped with a warning as `FindAllMarkers` does. `attrs['test']` records the test. Validation: Wilcoxon against a pinned Seurat 6.0.1 / presto 1.1.0 fixture (R 4.6.2; `benchmarks/seurat_find_all_markers`, `tests/test_sc_find_all_markers_oracle.py`: identical rows and order, relative error < 1e-12); `'t'`/`'LR'` against live Seurat 6.0.1 / lmtest 0.9-40 on synthetic data (`tests/test_seurat_marker_tests_r_oracle.py`, 5 configurations: identical genes, clusters and order, `p_value` relative error ≤ 2.7e-14 (`t`) and ≤ 2.6e-12 (`LR`), `pct` identical). `features`, `min_diff_pct`, `only_pos`, `return_thresh`, `pseudocount`, `base` and `test` are Seurat-only. Details: [MARKERS.md](MARKERS.md).

`method='scanpy'` is Scanpy `rank_genes_groups` Wilcoxon one-vs-rest without tie correction, BH over all source features and Scanpy log2FC (expm1 of group means); thresholds apply after ranking (`min_pct=0.1`, `logfc_threshold=0.1`, `adjusted_p_value_cutoff=0.05`, `final_min_log2_fc=0.25`, `final_min_pct_in_group=0.1`, `final_min_pct_difference=0.1`, `exclude_qc_genes=True`, `exclude_ensembl=False`, `top_n=None`; all Scanpy-only except the first two, like `groups`). A selected group or rest below `min_cells_group` raises. `random_seed=42` reaches the optional NumPy subsampling and Scanpy. Extra columns `score, pct_difference, marker_score, n_cells_group, n_cells_out_group`. `gene_symbol_column` matches QC names on symbols while retaining feature IDs.

For either method, `sample_column` appends `n_samples_group`/`n_samples_out_group` (samples with at least one cell in the group and in the rest) without changing the test, and `gene_symbol_column` appends `gene_symbol`. Cell-level tests; not replicate-aware inference. `tests/test_marker_methods.py` checks both methods value for value against the pre-merge implementations.

`sc_markers.find_conserved_markers(data, *, source, groupby, group, grouping_column, reference=None, test='wilcox', features=None, logfc_threshold=0.1, min_pct=0.01, min_diff_pct=-inf, only_pos=False, max_cells_per_ident=None, random_seed=1, min_cells_group=3, pseudocount=1.0, base=2.0, gene_symbol_column=None)` ports Seurat 6.0.1 `FindConservedMarkers(ident.1 = group, ident.2 = reference, grouping.var = grouping_column)` with the default `meta.method = metap::minimump` (metap 1.14; formula reimplemented, metap is not a dependency). Levels of `grouping_column` are visited in R `names(sort(table(...)))` order; within each level `group` (one label or a list of labels) is compared with `reference` (default: all other labels) by the Seurat `FindMarkers` route of `find_all_markers` (`test` = `'wilcox'`, `'t'` or `'LR'`); a level in which either side is absent or below `min_cells_group` is skipped with Seurat's warning. Output: one row per feature kept in every tested level (order of the first table), `gene_id`, then per level `<level>_p_value`, `<level>_avg_log2_fc`, `<level>_pct_1`, `<level>_pct_2`, `<level>_adjusted_p_value`, then `max_p_value` and `minimump_p_value` (Seurat `max_pval`/`minimump_p_val`; `1 - (1 - min p)^m`, NaN with fewer than two valid p values), sorted stably by `minimump_p_value`; with a single tested level the combined columns are omitted and Seurat's warning is issued. `attrs` records `tested_levels` and `skipped_levels`. Returns a new DataFrame. Validated against live Seurat 6.0.1 / metap 1.14 (`tests/test_seurat_marker_tests_r_oracle.py`, 6 configurations: identical genes, order, levels and warnings; relative error ≤ 1.5e-12). Details: [MARKERS.md](MARKERS.md).

`sc_markers.filter_all_markers(markers, *, adjusted_p_value_cutoff=0.05, final_min_log2_fc=0.25, final_min_pct_in_group=0.1, final_min_pct_difference=0.1, exclude_ensembl=True, exclude_qc_genes=True, qc_gene_pattern=r'^(?:MT-|RPL|RPS|HSP(?!G))', qc_gene_names=('MALAT1',), top_n=None)` reproduces the post-filter block of `find_all_cluster_markers.R` on a `find_all_markers(method='seurat')` table (a `method='scanpy'` table raises `ValueError`; extra columns are carried along): drops Ensembl IDs (`^ENSG\d+(\.\d+)?$`) and QC genes, keeps rows with non-NA statistics passing strict thresholds (`adjusted_p_value <`, `avg_log2_fc >`, `pct_1 >`, `pct_1 - pct_2 >`), adds `marker_score = avg_log2_fc * (pct.1 - pct.2) * pct.1`, and sorts by cluster, then `marker_score` and `avg_log2_fc` descending (ties keep input order). `top_n` keeps the first `top_n` rows per cluster, matching `slice_max(with_ties=FALSE)`. Returns a new DataFrame; the input is not modified. Validated only on a synthetic table against the R block re-run in R 4.6.2 / dplyr 1.2.1 / stringr 1.6.0 (`tests/test_marker_post_filter_r_oracle.py`: identical rows and order for full and top-3 outputs); not run on a Seurat object or real data.

`sc_markers.score_markers(data, *, source, groupby, features=None)` ports scran 1.34 `scoreMarkers` with defaults (no block/pairings, `lfc=0`): pairwise Cohen's d, AUC and `logFC.detected` per unordered group pair, reversed for the opposite direction, summarised per group as `mean/min/median/max/rank` plus `self/other.average` and `self/other.detected`. Returns `{group: DataFrame}` in categorical (observed) or sorted group order, with scran columns renamed (`self.average`→`self_average`, `logFC.cohen`→`log_fc_cohen`, `AUC`→`auc`, `logFC.detected`→`log_fc_detected`, e.g. `mean_log_fc_cohen`, `rank_auc`); `features` acts as `subset.row`. Validated against scran 1.42.0 / scuttle 1.24.0 in R 4.6.2 (`benchmarks/score_markers`, 2 cases / 7 group tables: identical ranks and NaN/Inf patterns, relative error < 1e-13). Cell-level descriptive effect sizes; not replicate-aware inference.
`sc_markers.summarize_marker_consistency` takes explicit `source`, `groupby`, `sample_column`, `markers` (a table with `cluster` and `gene` columns, e.g. `find_all_markers` output of either method), `min_cells=3`, and returns `{'detail', 'summary'}` DataFrames with eligible denominators and unavailable NA.
Dot plots use the single entry `sc_dotplot.prepare_seurat_dotplot(data, *, source, cell_type_column, features=None, additional_features=None, group_order=None, input_scale='log1p', scale=True, scale_min=0, scale_max=2.5, sort_by_percent=True, facet_column=None, feature_label=None)` followed by `plot_dotplot(table, ...)`, which returns a native plotnine ggplot (the earlier `plot_marker_dotplot` and `plot_expression_dotplot` were removed). `feature_label='gene_label'` explicitly selects existing source-var display text without changing the table's exact feature IDs. The same optional keyword is available on `visualization.plot_feature`; raw labels come exclusively from raw.var. Missing/blank text falls back to IDs, duplicate text receives ` [ID]`, absent columns/non-string values raise. No automatic annotation, symbol aggregation or user-column overwrite. Existing matplotlib APIs remain separate. See [SC_FEATURE_ANNOTATION.md](SC_FEATURE_ANNOTATION.md) and [linear synthetic example](../examples/feature_labels_linear.py).
`annotate_cells_manual` retains its existing contract and now rejects output to active identities or an occupied annotation registry without explicit overwrite. Existing composition and expression summaries are reused.

## 子群两路线（7.1）

独立 child，direct 复用精确诱导已有图；rerun 从显式 counts 重新预处理并可选 Harmony。详见 [SUBCLUSTER_WORKFLOW.md](SUBCLUSTER_WORKFLOW.md)。7.2 见 [SPLIT_BY_SAMPLE.md](SPLIT_BY_SAMPLE.md)；7.3 尚未实现。以下签名由实际 AST 生成。

```python
find_subclusters(data, *, groupby, groups, neighbors_key, resolutions, cluster_prefix='subcluster', random_seed=42)
rerun_subclustering(data, *, groupby, groups, counts_source, resolutions, n_top_genes, n_comps, n_neighbors, output_prefix='subcluster', target_sum=10000.0, scale=False, allow_dense=False, max_dense_bytes=1_000_000_000, integration_method='none', batch_column=None, harmony_n_clusters=None, min_dist=0.5, spread=1.0, random_seed=42, hvg_flavor='seurat')
run_subcluster_workflow(data, *, mode, groupby, groups, resolutions, random_seed=42, **route_parameters)
```

`ScTidyObject.RunSubclusterWorkflow` 为薄转发。

### 7.2 样本列表拆分

```python
split_by_sample(data, *, sample_column, missing='error')
```

返回真正 Python list；`ScTidyObject.SplitBySample` 薄转发。样本顺序、缺失值策略与继承整合语义见 [SPLIT_BY_SAMPLE.md](SPLIT_BY_SAMPLE.md)。

```python
split_by_ident(data, *, source, identity_column='sample_id', species='human', keep_metadata_columns=None, preserve_existing_mitochondrial=False, run_qc=False, qc_columns=('nFeature_RNA', 'nCount_RNA', 'pct_mt'), n_mads=4, directions=('both', 'both', 'higher'), log_columns=('nFeature_RNA', 'nCount_RNA'), return_qc_report=False)
rename_cells_to_barcode(data)
remove_cell_prefix(data, *, prefix=None, identity_column='sample_id')
# ScTidyObject thin wrappers: SplitByIdent / RenameCellsToBarcode / RemoveCellPrefix
```

`split_by_ident` reproduces the R `split_seurat_by_ident` composition, including per-sample MAD QC filtering with `run_qc=True`. It returns `{sample_id: child}` (or `{'objects', 'qc_reports'}` with `return_qc_report=True`), and every child has its cells renamed to barcodes, QC percentages added, and metadata cropped. The two renaming functions return copies. See [SPLIT_BY_SAMPLE.md](SPLIT_BY_SAMPLE.md#r-split_seurat_by_ident-组合).

## Latest mutation style

The 13 mutation entrypoints in single_cell, scanpy_workflow and dimensionality accept only `inplace=False`: default independent copy, `inplace=True` identity. Old `copy=` calls raise TypeError. Constructor, read accessors and backend copy arguments are unchanged. ScTidyObject now forwards NormalizeData, MarkLowExpression, FindVariableFeatures, ScaleData, RunPCA, FindNeighbors, RunUMAP and FindAllMarkers with explicit backend arguments; FindAllMarkers returns a DataFrame. CalculateQC still uses the newer sc_qc backend.

## Regulon AUC / hierarchical clustering (Module6 batch1)

Four independent native DataFrame APIs (no AnnData facade):

```python
binarize_pyscenic_activity(auc, thresholds, *, missing_threshold='error')
summarize_pyscenic_auc(auc, metadata, *, cell_type_column='celltype', sample_column='sample_id', level='group', min_cells_per_sample_group=1, cell_policy='exact')
analyze_pyscenic_modules(auc, metadata, *, cell_type_column='celltype', sample_column='sample_id', min_cells_per_sample_group=1, row_cluster_k=None, row_distance_method='euclidean', row_hclust_method='complete', cell_policy='exact', leaf_order='lexical')
select_pyscenic_candidates(table, *, min_delta_auc=0, min_rss=None, min_consistency=None, min_comparable_samples=2, min_nearest_group_gap=None, group_specificity='above_rest')
```

`binarize_pyscenic_activity` resides in `sc_regulon_io`, the others in `sc_regulon_specificity`. AUC input is a cells x regulons AUC DataFrame (e.g. from `run_pyscenic_aucell`); the former pySCENIC AUCell file reader was removed and no file reader replaces it.

`sc_aucell_thresholds.explore_aucell_thresholds(auc, *, random_seed=1, threshold_p_value=0.01, smallest_pop_percent=0.25, dens_adjust=2.0)` ports AUCell 1.28 `AUCell_exploreThresholds(plotHist=FALSE)` (R script `read_pyscenic_regulon_activity(method='binary')`) on a cells x regulons AUC DataFrame: ks.test normality check, hist low-bin rules, `density(adjust=2, cut=0)` minima, mixtools 2.0 `normalmixEM` k=2/3 (ECM, random starts/restarts) and the AUCell candidate selection (`minimumDens` preferred). Random numbers follow R `set.seed(seed)` in regulon order. Returns `{'selected': DataFrame[threshold, method, comment], 'candidates': DataFrame[regulon, method, threshold, n_cells]}`; all-zero regulons warn and get NaN. Use `binarize_pyscenic_activity(auc, result['selected']['threshold'], missing_threshold='na')`. Validated against AUCell 1.36.0 / mixtools 2.0.0.1 in R 4.6.2 (`benchmarks/aucell_thresholds`, 3 cases incl. exact KS for < 100 cells: identical methods/comments/candidate rows, thresholds rel. error < 1e-13, identical final RNG position). Thresholds are descriptive score cut-offs, not activity tests. Exact barcode alignment, sample-balanced means, complete sample grid, cell-weighted observed-cell RSS, global HC (not high confidence), candidate support and input contracts: [REGULON_ANALYSIS.md](REGULON_ANALYSIS.md). Complete synthetic direct-call notebook: [regulon_activity_workflow.ipynb](../examples/regulon_activity_workflow.ipynb). No training/PT/tier/condition/ORA/enet or autosave is included.

## Regulon pseudotime / evidence (Module6 batch2)

```python
analyze_pyscenic_pseudotime_by_sample(auc, metadata, *, cell_type_column='celltype', state_column='State', pseudotime_column='Pseudotime', sample_column='sample_id', level='state', min_cells_for_association=20, min_abs_rho=0.3, min_samples=2, min_pt_coverage=0.5, n_coverage_bins=4, min_covered_bins=3, min_shared_pt_coverage=0.5, min_shared_bins=3, cell_policy='exact')
summarize_pyscenic_pseudotime(auc, metadata, *, cell_type_column='celltype', state_column='State', pseudotime_column='Pseudotime', sample_column='sample_id', level='sample', binning='equal_width', n_bins=4, min_cells_per_bin=20, group_weighting='sample_balanced', cell_policy='exact')
integrate_pyscenic_evidence(table, pseudotime=None, *, hc_min_gap=0, hc_require_candidate=True, hc_require_module=True, pseudotime_require_dynamic=True)
analyze_pyscenic_pseudotime_by_cell(auc, metadata, *, cell_type_column='celltype', state_column='State', pseudotime_column='Pseudotime', sample_column='sample_id', min_cells_for_association=20, min_cells_per_bin=20, min_pt_range=0.0, min_abs_rho=0.3, fdr_cutoff=0.05, row_cluster_k=None, row_distance_method='euclidean', row_hclust_method='complete', cell_policy='exact')
```

First two and `analyze_pyscenic_pseudotime_by_cell`: `sc_regulon_pseudotime`; integration: `sc_regulon_evidence`. `analyze_pyscenic_pseudotime_by_cell` replicates the R cell-level analysis (Spearman p-values on raw cells, one global BH FDR, adaptive-bin profiles, local trajectory HC) and returns a dict with six keys; its p-values and FDR are exploratory because cells are not biological replicates. Native DataFrames only; no Scanpy dependency or facade. All-adequate-sample coverage/effect prioritization, complete State evidence, schemas, configurable descriptive defaults, actual-coordinate curves and scientific limits: [REGULON_PSEUDOTIME.md](REGULON_PSEUDOTIME.md). The first two functions have no local trajectory HC or nonmonotonic inference; `analyze_pyscenic_pseudotime_by_cell` provides local trajectory HC and cell-level FDR. `integrate_pyscenic_evidence` is an R port (oracle: `tests/test_regulon_evidence_r_oracle.py`): it takes the native `select_pyscenic_candidates` table and the `analyze_pyscenic_pseudotime_by_cell` dict/`association_df`, and returns a dict `integrated_df` / `tier1_regulons` / `tier2_regulons` / `settings` with R's HC rule (eligible, candidate, module, `nearest_group_gap > hc_min_gap`), any-State pseudotime summary and tiers.

## Regulon target edges / reused local ORA (Module6 batch3)

```python
read_pyscenic_regulons(path, *, format='ctx', max_file_bytes=67108864, max_field_bytes=4194304, max_ast_nodes=200000, max_ast_depth=16, max_edges=1000000)
annotate_pyscenic_regulons(targets, *, gene_sets, background, regulon_names=None, min_target_genes=5, min_gene_set_size=10, max_gene_set_size=500)
```

Both are independent native DataFrame APIs in `sc_regulon_annotation`, without aliases or AnnData facade. Reader uses explicit local UTF-8-sig ctx/ctx_flat/flat, bounded nonexecuting literals and occurrence-preserving edges; it never changes csv.field_size_limit. Annotation requires exact-ID local Mapping and tested background (all edges must belong), ignores weights, reuses the existing ORA backend and retains all size-eligible terms including zero overlap in each regulon's BH family. Untested placeholders have nullable counts and NaN statistics, unlike tested p=1 rows. It never rewrites candidate/evidence tiers, maps IDs, downloads or saves. Full schemas, safety budgets and limitations, namespace/universe responsibility, source differences and runnable example: [REGULON_ANNOTATION.md](REGULON_ANNOTATION.md), [synthetic notebook](../examples/regulon_annotation_workflow.ipynb).

## clusterProfiler-compatible regulon annotation (R `annotate_pyscenic_regulons`)

```python
annotate_pyscenic_regulons_go_kegg(regulons, *, regulon_names=None, species='human', enrichment_type=('GO_BP', 'KEGG'), p_value_cutoff=0.05, q_value_cutoff=0.2, top_n_terms=3, min_target_genes=5, gene_id_type='SYMBOL', apply_cutoffs=True)
```

Port of the project R function (clusterProfiler 4.22.0 `enrichGO`/`bitr`+`enrichKEGG`, enrichit 0.2.7). `regulons` is a `regulon -> targets` Mapping or a `read_pyscenic_regulons` edge table. Returns `{'regulon_annotation', 'regulon_summary', 'full_results'}` with the R column names. GO is offline (OrgDb 3.24.6 / GO.db 3.24.0 snapshot plus the same-release `annotations/go_3.24_keys.sqlite` key table; SYMBOL/ENSEMBL targets are mapped to Entrez IDs as clusterProfiler 4.22 does, including its hybrid key space when some targets do not map); KEGG is live REST and raises on download failure. `apply_cutoffs=True` (default, current R) applies enrichit `get_enriched` filtering before `top_n_terms`; `False` reproduces the previous R behaviour, whose unfiltered `@result` ignored the cutoffs. Details and oracle: [REGULON_ANNOTATION.md](REGULON_ANNOTATION.md).

## Standalone AUCell (Module6 batch4)

```python
run_pyscenic_aucell(expression, regulons, *, expression_scale, auc_threshold=0.05, noweights=False, normalize=False, random_seed=42, n_jobs=1)
```

`sc_regulon_inference` accepts dense cells-by-genes expression and an exact four-column final-membership table (`regulon`, `tf`, `target`, `weight`). It calls the in-package pySCENIC 0.12.1/ctxcore 0.2.0 AUCell port, validates >=80% target coverage, and returns detached continuous float64 cells-by-regulons scores in explicit input order. No raw CTX conversion, preprocessing, ID mapping, AnnData facade, activity thresholds or exports. `auc_threshold` is a recovery-rank fraction, not an activity threshold. Contract, memory/weight provenance and optional-dependency constraints: [REGULON_INFERENCE.md](REGULON_INFERENCE.md). Implementation tests do not imply biological validation.

## Standalone GRN (Module6 batch5)

```python
run_pyscenic_grn(expression, *, tf_names, expression_scale, method='grnboost2', random_seed=42, n_jobs=1)
```

Dense cells-by-genes input and explicit unique exact TF IDs; in-package Arboreto 0.1.6 GRNBoost2/GENIE3 port only (no Dask, no environment variable), no preprocessing or sign/causality claims. Returns detached canonical `TF,target,importance` edges. `n_jobs`: only 1 is supported in this release; process-global RNG restoration (not thread-concurrent safe). Missing/constant TFs warn with counts; invalid/empty TF intersections fail. Contract and bounded-runtime limitations: [REGULON_INFERENCE.md](REGULON_INFERENCE.md); example: [regulon_grn_workflow.ipynb](../examples/regulon_grn_workflow.ipynb).



## Native cisTarget (Module6 batch6)

`sc_regulon_cistarget.run_pyscenic_cistarget(expression, adjacency, *, ranking_paths, motif_annotations_path, expression_scale, rank_threshold=5000, auc_threshold=0.01, nes_threshold=3.0, min_genes=5, thresholds=(0.75, 0.9), top_n_targets=(50,), top_n_regulators=(5, 10, 50), rho_threshold=0.03, mask_dropouts=True, keep_only_activating=True, motif_similarity_fdr_cutoff=0.001, orthologous_identity_threshold=0.0, weighted_recovery=False, n_jobs=1)` returns one native typed CTX DataFrame. `finalize_pyscenic_regulons(motif_enrichment)` returns exactly `regulon, tf, target, weight`. Both are independent functions; no implicit GRN/AUC, saving, downloads or environment changes. In-package pySCENIC/ctxcore port; pyarrow reads the Feather rankings. Full input/resource, scale, weight and lifecycle limits: [REGULON_INFERENCE.md](REGULON_INFERENCE.md).

## Spatial neighborhood statistics (priority batch2)

`spatial_neighborhood_statistics.spatial_neighborhood_enrichment(data, *, graph_key, library_column, annotation_column, n_permutations, random_seed, exchangeability_strata=None, type_pairs=None, missing='fixed', max_working_bytes=268435456)` returns one per-library/pair DataFrame: undirected counts, conditional random-labeling moments, residual fractions, plus-one enrichment/depletion tails and per-library/per-tail BH. The fixed-graph null does **not** preserve tissue label autocorrelation.

`compare_spatial_neighborhoods(library_statistics, *, libraries, patient_column, sample_column, condition_column, reference, contrast, design, library_replicates='error', categorical_covariates=None, numeric_covariates=None, alpha=0.05)` returns named `library_effects`, `patient_effects`, `inference` tables. Explicit slice aggregation precedes independent-patient or complete-paired difference-score OLS HC3 t inference; no spot/edge pseudoreplication or random-effects claim. Exact null, missing/zero/absent semantics, family and metadata contracts: [SPATIAL_NEIGHBORHOOD_STATISTICS.md](SPATIAL_NEIGHBORHOOD_STATISTICS.md).

## Reference mapping validation (priority batch4)

`reference_mapping_validation.evaluate_reference_mapping` reuses frozen reference-only PCA+kNN with explicit pairwise-disjoint training/calibration/evaluation donors, fixed genes/rank/k/seed/resource bound and optional leave-one-type-out truth. Calibration searches only caller thresholds for maximum macro-donor coverage under an empirical accepted-error constraint; evaluation donors never fit or calibrate. `apply_reference_mapping_rule` applies an available rule separately; `summarize_reference_mapping` returns descriptive donor/class/confusion and macro-donor tables. No calibrated probability, distribution-free bound, batch correction, p-values or automatic persistence. Exact signatures and contracts: [REFERENCE_MAPPING_VALIDATION.md](REFERENCE_MAPPING_VALIDATION.md); runnable example: [reference_mapping_validation.py](../examples/reference_mapping_validation.py).

## Regulon reference-resource registry

`sc_regulon_resources` exposes `create_resource_db(db_path)`, `register_resources(db_path, resources)` and `query_resources(db_path, *, species=None, assembly=None, resource_kind=None, verify_hash=False, limit=None)`. This explicit SQLite registry stores resource metadata and file digests only; it does not download/select resources or store analysis results, and it is not connected to an inference facade. Species/assembly, source provenance, verification semantics, schema and limitations: [REGULON_RESOURCES.md](REGULON_RESOURCES.md).


## Patient-aware trajectory statistics

`trajectory_sample_statistics.trajectory_sample_statistics` provides explicit continuous-score Gaussian OLS with frozen pseudotime splines, covariates and biological donor-cluster CR1 inference. Branch main effects are nuisance; joint spline interactions test trend differences. Cell-weighted, conditional on estimated pseudotime; not NB/VGAM or a trajectory-uncertainty model. Full contract: [TRAJECTORY_SAMPLE_STATISTICS.md](TRAJECTORY_SAMPLE_STATISTICS.md).
