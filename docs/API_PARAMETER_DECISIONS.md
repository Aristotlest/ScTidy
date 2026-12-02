# Python API 参数决策清单

## 范围与状态

本清单由 Python AST 读取 `sctidy/` 包内 `*.py`（不含 `__init__.py`）生成：154 个模块、467 个顶层非下划线函数，每个函数一行，列出全部当前参数名及逐参数状态。仅检查 `module.body` 内的 `FunctionDef` / `AsyncFunctionDef`；不含类方法、嵌套函数、导入符号或别名重复展开。私有模块仍列出，其非下划线函数不因此成为稳定公共 API。无符合条件函数的模块也明确列出。没有导入或执行科学模块，不证明动态装饰器签名。

| 状态 | 定义 |
| --- | --- |
| K | Keep：当前名称保留；默认状态，不表示已完成逐函数科学等价审查。 |
| R | Renamed：下列七个参数及 API batch 2 统一的参数已经更名；不表示科学语义合并。 |
| B | Blocked：存在明确的角色、单位或科学尺度差异，禁止机械合并；当前签名不变。 |
| U | Unresolved：候选名称关系尚需逐函数审查输入类型、轴、统计单位和兼容性；当前签名不变。 |

**B/U 都不是“已统一”，也不意味着重命名或添加别名。** 状态优先级为精确函数/参数匹配 R → B 名称集合 → U 名称集合 → 默认 K。状态是自动规则分类，不是根据名称推断科学等价。

## 候选不能机械合并的科学依据与自动规则

以下名称集合按精确参数名匹配，未列出的名称默认 K；不存在于当前签名的候选不凭空新增。B/U 的理由说明审查边界，不声称每个函数都有相同实现。

| 候选参数名集合 | 状态 | 科学依据 / 需核查的合同 |
| --- | --- | --- |
| `random_seed`, `seed`, `random_state`, `rng` | U | 整数种子、RandomState、Generator 的类型、局部/全局 RNG、随机流消耗和后端种子传递不等价；更名不能改变复现性。 |
| `groupby`, `group_column` | U | 可能是 obs 列、数据框列或分组规则；须核查分类水平、分组轴、NA 处理和检验设计。 |
| `sample`, `samples`, `sample_metadata` | U | 单样本标识、样本集合、索引对齐的元数据表不是同一对象；患者/样本/细胞的独立重复与权重不能互换，避免伪重复。 |
| `features`, `feature_ids`, `genes` | U | feature 可含非基因模态；基因 symbol、稳定 ID、位置索引及 signature mapping 不同，需保护顺序、一对多映射、重复和缺失规则。 |
| `n_components`, `n_comps`, `num_dim` | U | 输出嵌入维数、输入使用维数及算法特定潜变量维数不必相同；须核查轴、边界、默认值和后端含义。 |
| `library`, `library_column`, `library_id`, `library_key` | U | 实验文库标识、元数据列名及空间库键可能不同；不能混淆技术文库与生物学重复。 |
| `output_dir`, `path` | B | 输出目录与输入/输出文件路径的角色、覆盖行为和文件系统副作用不同；不能把 path 一律解释为输出目录。 |
| `memory_mb`, `memory_bytes`, `memory_gb`, `memory_budget_mb`, `max_memory_bytes`, `max_dense_bytes`, `max_dense_gb`, `bam_sort_memory_gb` | B | MB/GB/bytes 的单位、十进制/二进制约定、总预算/每线程预算、稠密化上限不同；合并需显式转换和资源语义审查。 |
| `count_mode`, `expression_scale`, `input_scale`, `expression_transform` | B | 分子/reads 计数模式与 counts/TPM/log/scale 的表达尺度、变换不是同一概念；隐式切换会改变分布假设、效应量与统计检验。 |
| `source`, `layer`, `assay`, `raw`, `expression_source`, `counts_source` | B | 表达来源选择、AnnData 层、assay 与 raw 快照有不同轴及数据尺度；不能仅靠名称推断表达来源或自动变换。 |
| `overwrite`, `inplace`, `copy` | B | 文件/字段覆盖、输入对象原位修改与对象复制不是同一副作用开关，不可互换或简单取反。 |
| `n_jobs`, `threads`, `cores`, `num_workers` | U | 进程、线程、后端 worker 与 BLAS 并行预算不同；需审查嵌套并行和资源边界。 |

其余参数 K 只是保留现状，包括 `data` / `object` / `adata`、reference/query、target/source 等对象角色；并非认定它们互为同义词。

## 已改的七项（R）

依据 [API_CONVENTIONS.md](API_CONVENTIONS.md) 已记录的更名范围，精确匹配以下当前参数；生成时检查它们确实存在，不修改源码。

| 函数 | 旧参数 → 当前参数 |
| --- | --- |
| `scanpy_workflow.normalize_log1p` | `set_X` → `set_x` |
| `monocle2_clustering.cluster_monocle2_cells` | `explicitCluster` → `explicit_cluster` |
| `_monocle3_mnn.reduced_mnn` | `X` → `x` |
| `ddrtree.ddrtree` | `lambda_` → `lambda_value` |
| `sc_regulon_elastic_net.select_pyscenic_elastic_net` | `Cs` → `cs` |
| `sc_cellchat.infer_cellchat_communication` | `Kh` → `kh` |
| `monocle2_trajectory.run_monocle2_trajectory` | `lambda_` → `lambda_value` |

R 仅指参数标识更名，默认值、算法、返回类型及随机流不因该批次改变；旧名不作为这些函数的运行时关键字别名。既有 metadata 键 `set_X`、`explicitCluster`、`lambda_`、`Cs`、`Kh` 保留，不是参数别名。类方法 `ScTidyObject.NormalizeData(set_X=...)` 不在本清单范围内，保持独立 facade 合同。

## 保留的第三方 / 算法术语

不以词形一致为由改写上游术语或算法含义：`assay`、`layer`、`raw`（表达容器/来源），`kcdf`、`mx_diff`、`abs_rnk`（GSVA），`perplexity`、`early_exaggeration`（t-SNE），`min_dist`、`spread`（UMAP），`theta`、`lamb`、`sigma`、`nclust`（仅限 vendored harmonypy 与私有 `_harmony_r` 后端接口；公开 `run_harmony` 已改为 `n_clusters`）、`epsilon_harmony`、`epsilon_cluster`（Harmony 相关），`nboot`、`hill_n`（CellChat 相关），`residual_model_formula_str`、`expression_family`（Monocle 相关）。其中命中 B/U 规则的名称仍按 B/U 标注，而非强制 K。`cs`、`kh`、`lambda_value` 则按上述精确列表标 R，不能据此推导其他函数同名参数也已改。

## Fix batch 1（2026-11-24）：合并、更名与默认值决策

包尚未发布，因此不保留任何兼容别名：旧名称直接移除，调用旧名得到 `ImportError`/`AttributeError`，旧关键字得到 `TypeError`。

**模块级别名。** 审计列出的 68 个模块级别名（PascalCase 及 R 风格名，如 `CalculateQC = calculate_qc`、`fgseaMultilevel`、`DDRTree`、`run_cellchat`）全部删除；`ScTidyObject` 上的 Seurat 风格薄方法（`obj.CalculateQC(...)` 等）保留，与其重复的 snake_case 方法删除。`ScTidyObject.summarize`/`GroupedFrame.summarize`/`verbs.summarize` 删除，只保留 `summarise`。未在审计清单内、未处理的小写别名：`monocle2_beam.beam`（R `BEAM` 对应名）及私有模块 `_velocity_backend.run_velocity`、`_gam_cs.contract_eigen`。

**合并与更名。**

| 旧入口 | 现入口 |
| --- | --- |
| `read_seurat_object`, `read_omics_object` | `object_io.read_sc_object(path, *, data_type='single_cell', ...)`；Seurat 专用参数默认 None = Seurat 默认（`counts_layer='counts'`, `x='counts'`, `reductions=True`, `feature_policy='strict'`, `timeout=120`），对非 Seurat R 对象显式传入即报错；空间平台用 `data_type='auto'` 或平台名 |
| `read_seurat_objects` | `object_io.read_sc_objects`（签名不变） |
| `r_object_bridge.read_r_adata` | 私有 `_read_r_adata`（不是公开 API） |
| `convert_bulk_gene_ids_to_symbol`, `convert_anndata_gene_ids_to_symbol` | `gene_annotation_db.convert_gene_ids_to_symbol`：DataFrame → `{'bulk_data','mapping'}`；AnnData/ScTidyObject → 同类型对象 |
| `paired_differential_expression.run_paired_pseudobulk_de` | `differential_expression.run_pseudobulk_de(..., design_mode='subject_fixed_effect')`；该模式不接受额外 covariates，默认 `design_mode='independent'` 与原独立设计逐值相同 |
| `run_bulk_limma_counts` 与 `run_bulk_limma(reference=, contrast=)` | `bulk_limma.run_bulk_limma(counts, samples, comparisons, *, condition, biological_unit, ...)` |
| `sc_markers.plot_marker_dotplot`, `visualization.plot_expression_dotplot` | `sc_dotplot.prepare_seurat_dotplot` → `plot_seurat_dotplot` |
| `sc_cluster_visualization.plot_seurat_clustree_overlay` 及 `sc_clustree_plotting` 的数据直绘形式 | `sc_clustree_plotting.prepare_clustree_overlay(data, *, prefix, reduction, components)` → `plot_seurat_clustree_overlay(prepared, ...)` |
| `sc_regulon_heatmap.prepare_pyscenic_auc_heatmap` / 其 `plot_pyscenic_auc` | `sc_regulon_auc_plotting.prepare_pyscenic_auc` + `plot_pyscenic_auc` |
| `monocle3_trajectory.learn_monocle3_graph_anndata` / `order_monocle3_cells_anndata` | 同模块 `learn_monocle3_graph(data, *, reduction=None, ...)` / `order_monocle3_cells`（接受嵌入 DataFrame 或 AnnData/ScTidyObject） |
| `spatial_fastq.execute_visium_hd_workflow` | `spatial_fastq.execute_visium_workflow(plan, *, platform, ...)` |
| `tidy_table.select_columns` / `filter_rows` | `verbs.select` / `verbs.filter`（同样接受 pandas DataFrame） |
| `tidy_table.rename_columns(table, mapping)` | `verbs.rename(data, mapping)`（2026-12-01） |
| `tidy_table.mutate_columns(table, **columns)` | `verbs.mutate(data, **columns)`（2026-12-01；Series 未对齐的报错文本不同） |
| `tidy_table.arrange_rows(table, *columns, ascending=, na_position=)` | `verbs.arrange(data, *keys, na_position=)`；降序用 `desc(key)`（2026-12-01） |
| `tidy_table.distinct_rows(table, *columns, keep=)` | `verbs.distinct(data, *columns, keep=)`（2026-12-01） |
| `scanpy_workflow.calculate_qc` | `scanpy_workflow.calculate_scanpy_qc`（避免与 `sc_qc.calculate_qc` 同名；行为不变） |

**降维命名。** 用户参数统一为小写降维名 `reduction='umap'`/`'pca'`（`_api_utils.resolve_reduction`，存储仍为 `obsm['X_umap']`）；`'X_umap'` 与 `'UMAP'` 报错并提示小写名，不做猜测。`fetch` 的嵌入列名为 `umap_1`/`umap_2`（1 起），`UMAP_1`/`X_umap_1` 报错；不提供 `PC_k` 快捷名。

**物种约定。** 用户值只接受 `'human'`/`'mouse'`；`'hsa'`、`'mmu'`、`'mm'`、`'mm10'`、`'Homo sapiens'` 等报 `ValueError` 并给出应传的值。`target_species`（原 `species_conversion='hsa2mmu'/'mmu2hsa'`）为 `None` 或另一物种。依赖基因命名规则的函数默认 `species='human'`（哨兵 `_species.DEFAULT_SPECIES`，行为与 `'human'` 相同）；仅当调用者**省略** species 时运行 mouse-like 检查，且只发 `UserWarning`、从不自动切换物种；显式 `species='human'` 或 `'mouse'` 均跳过检查。启发式阈值（`_species.py`）：
- `MIN_SYMBOLS = 10`：仅当至少 10 个字母开头的符号（排除 Ensembl ID 与非字母开头名）时评估 Title-case 规则，避免小面板误报；
- `TITLE_FRACTION = 0.5`：Title-case（如 `Actb`）占比**严格大于**一半才判为 mouse-like（5/10 不报，6/11 报）；
- 独立规则：存在 `^mt-` 基因且不存在任何 `^MT-` 基因即判为 mouse-like（不受符号数下限约束）。
内部资源键（KEGG `hsa`/`mmu`、taxon ID、基因组版本）由 `_species.species_info`/`kegg_code` 单点映射。

**bulk limma 默认值。** `filter_method='filter_by_expr'`（edgeR `filterByExpr` 默认：`min_count=10`, `min_total_count=15`, `large_n=10`, `min_prop=0.7`）；`'cpm'` 需显式 `min_cpm` 与 `min_samples`，与 `filter_by_expr` 同传即报错；`tmm_reference_sample=None`（过滤后自动选参考样本）；`tmm_method='TMM'`, `trim_lfc=0.3`, `trim_sum=0.05`；`log2_fc_cutoff=log2(1.5)`, `p_value_cutoff=0.05`, `p_value_column='fdr'`（2026-11-25 由 `'adj.P.Val'` 改为 `'adj_P_Val'`，2026-12-01 再改为 `'fdr'`，见下文 Naming batch）。对比名即表达式文本（`'B - A'`），多个对比共享一次加权拟合。连续表达入口默认 `log_transform=True`，显式设计入口默认 `False`。详见 [BULK_LIMMA.md](BULK_LIMMA.md)。

**测试资源路径。** 生产代码与测试不含机器绝对路径。`tests/_paths.py` 依次解析：环境变量（`SCTIDY_RSCRIPT`、`SCTIDY_R_LIBS`、`SCTIDY_R_SCRIPTS_DIR`、`SCTIDY_VALIDATION_DIR`、`SCTIDY_LIMMA_REFERENCE_ROOT`、`SCTIDY_NICHENET_SOURCE_DIR`，其余键为 `SCTIDY_<KEY>`）→ git 忽略的 `tests/local_paths.toml`。`SCTIDY_RSCRIPT` 是唯一的 R 参考环境（R 4.6.2 基线），不再有 legacy Rscript 变量，也不回退到 `sys.executable` 旁或 `PATH` 上的 Rscript；只有 `SCTIDY_R_LIBS` 未配置时默认取参考 Rscript 的 `<prefix>/lib/R/library`。缺失资源解析为不存在的路径（Rscript 为 `MISSING_RSCRIPT`），由已有 `skipif`/conftest Rscript 守卫跳过，而不是失败。

## API batch 2（2026-11-24）：函数更名、参数统一与返回形式

包尚未发布，同样不保留兼容别名：旧函数名得到 `ImportError`/`AttributeError`，旧关键字得到 `TypeError`。除下列明确注明的情况外，只改名称，不改默认值、算法、随机流或数值结果；所有带数值容差的测试（含 R oracle）容差不变。

### 函数更名

| 旧名 | 新名 | 说明 |
| --- | --- | --- |
| `sc_regulon_pseudotime.analyze_pyscenic_pseudotime` | `analyze_pyscenic_pseudotime_by_sample` | 样本级分析单元；两者并存 |
| `sc_regulon_pseudotime.analyze_pyscenic_pseudotime_r` | `analyze_pyscenic_pseudotime_by_cell` | 细胞级，R `analyze_pyscenic_pseudotime.R` 复刻（R oracle 不变） |
| `sc_regulon_annotation.annotate_pyscenic_regulons_clusterprofiler` | `annotate_pyscenic_regulons_go_kegg` | 名称描述结果而非 R 包 |
| `sc_regulon_auc_plotting.plot_pyscenic_auc_ggplot` | `plot_pyscenic_auc` | 去掉 `_ggplot`；无其它公开 `*_ggplot` 名 |
| `sc_regulon_module_plotting.plot_pyscenic_modules_ggplot` | `plot_pyscenic_modules` | 同上 |
| `sc_markers.find_markers` | `find_cluster_markers` → 现 `find_all_markers(method='scanpy')` | 全组 one-vs-rest；2026-11-25 合并入 `find_all_markers`，见下文“marker 两种方法合并” |
| `ScTidyObject.FindMarkers` | `ScTidyObject.FindClusterMarkers` → 现 `ScTidyObject.FindAllMarkers(method='scanpy')` | 原方法调用全组 one-vs-rest，而 Seurat `FindMarkers` 比较两个 identity，故改名；2026-11-25 合并 |
| `fastq_workflow.plan_fastq_workflow` / `execute_fastq_workflow` | `plan_cellranger_workflow` / `execute_cellranger_workflow` | |
| `fastq_workflow.run_cellranger_count` | `run_cellranger_workflow` | |
| `expression_violin.test_seurat_violin_comparisons` | `compare_seurat_violin_groups` | 不再以 `test_` 开头，测试模块的别名规避已删除 |
| `monocle2_smooth.test_monocle2_design` | `run_monocle2_design_test` | 同上 |
| `monocle2_smooth.test_monocle2_models` | `run_monocle2_model_tests` | 同上 |
| `monocle3_clustering.cluster_cells` | `monocle3_cluster_cells` | Monocle3 移植加前缀（REPORT A3） |
| `monocle3_models.fit_models` / `coefficient_table` / `evaluate_fits` / `compare_models` / `model_predictions` | `monocle3_fit_models` / `monocle3_coefficient_table` / `monocle3_evaluate_fits` / `monocle3_compare_models` / `monocle3_model_predictions` | |
| `monocle3_graph_test.graph_test` / `graph_weights` / `spatial_statistic` | `monocle3_graph_test` / `monocle3_graph_weights` / `monocle3_spatial_statistic` | |
| `monocle3_preprocessing.preprocess_cds` / `reduce_dimension` | `monocle3_preprocess_cds` / `monocle3_reduce_dimension` | |
| `monocle3_alignment.align_cds` | `monocle3_align_cds` | |
| `monocle3_gene_modules.find_gene_modules` / `aggregate_gene_expression` | `monocle3_find_gene_modules` / `monocle3_aggregate_gene_expression` | |
| `monocle2_differential.differential_gene_test` | `monocle2_differential_gene_test` | Monocle2 移植 |
| `monocle2_preprocessing.cal_ncenter` | `monocle2_cal_ncenter` | |
| `monocle2_smooth.fit_fixed_size_nb_glm` | `monocle2_fit_fixed_size_nb_glm` | |
| `gsva_analysis.compare_gsva_scores` | `compare_score_conditions` | 条件 vs 参照、显式生物学单位；`compare_gsva_groups`（R `compare_gsva_scores` 的 `~0 + group` 复刻）名称不变，docstring 已说明两者区别 |
| `monocle2_beam.beam` | 删除 | 小写别名；使用 `monocle2_branch_test` |
| `_api_utils.accept_legacy_keywords` 及当时 velocity 私有后端的 `run_velocity` | 删除 | 私有且无调用者（该后端快照自 U1 起不在包内） |

`ScTidyObject` 的 CamelCase 方法保留 R 名称（`PreprocessCDS`、`ClusterCells` 等）。`scanpy_workflow.calculate_qc` 已改为 `calculate_scanpy_qc`，无残留旧名。私有 `_gam_cs` 内的 `eigen` 别名已在 U1（2026-11-26）删除，内部直接调用 `eigen`。

### 参数统一

| 概念 | 旧名 | 新名 | 涉及函数（另含同名 `ScTidyObject` 方法） |
| --- | --- | --- | --- |
| 第一参数 | `object` | `data` | `add_seurat_qc_metrics`、`add_ucell_score`、`annotate_seurat_clusters`、`add_monocle2_custom_group`、`map_seurat_umap_to_monocle3`、`plot_expression_violin`（REPORT §7 的 6 个） |
| 第一参数 | `object` | `query` | `run_seurat_label_transfer(reference, reference_label_column, query, ...)`：第一参数是 reference，`query` 与 `reference` 对称 |
| 第一参数 | `target` | `data` | `transfer_cell_labels`（接受 AnnData/ScTidyObject） |
| 第一参数 | `adata` | `data` | 接受 AnnData 或 ScTidyObject 的函数，如 `run_pca`、`build_neighbors`、`run_umap`、`cluster_leiden(_multiresolution)`、`run_diffusion_map`、`normalize_log1p`、`select_highly_variable`、`scale_data`、`mark_low_expression`、`calculate_scanpy_qc`、`find_all_markers`、`find_cluster_markers`、`score_markers`、`summarize_marker_consistency`、`prepare_seurat_dotplot`、`prepare_seurat_violin`、`prepare_seurat_spatial` 及 `monocle3_*` |
| 第一参数 | `pb` | `adata` | `run_pseudobulk_de`、`run_pseudobulk_design_de`：只接受 pseudobulk AnnData |
| 随机种子 | `seed`、`random_state`、`seed_use` | `random_seed` | 全部公开函数与方法（现 90 处）；默认值逐函数不变。包装 scanpy/sklearn/harmonypy/scVelo 时内部仍传 `random_state=random_seed`；clean-room SoupX `correct_ambient_counts` 默认 0、结果逐值相同 |
| 样本列 | `sample_key` | `sample_column` | `summarize_composition`、`aggregate_pseudobulk`、`check_sample_design`、`run_sample_differential_abundance`、`summarize_celltype_qc`、`build_pseudobulk_design`、`run_pseudobulk_de`、`run_pseudobulk_design_de` |
| 细胞类型列 | `celltype_key` | `cell_type_column` | `summarize_celltype_qc` |
| 分组列 | `group_column`、`group_key` | `groupby` | `run_bulk_limma_expression`、`prepare_bulk_violin`、`prepare_seurat_violin`、`plot_expression_violin`、`correlate_gene_scores`、`calculate_gene_score_correlation`、`compare_gsva_groups`、`compare_monocle2_smooth_groups`、`prepare_seurat_cell_type_percentage`、`score_ucell_bulk`；`group_key`：`build_pseudobulk_design`、`run_pseudobulk_de`、`run_pseudobulk_design_de` |
| 降维 | `use_rep`、`basis`、`embedding_key` | `reduction` | `use_rep`：`build_neighbors`、`run_clustering`、`run_harmony`、`build_snn_graph`、`summarize_cluster_transitions`；`basis`：`prepare_seurat_umap`、`plot_rna_velocity`、`plot_embedding`、`plot_feature`；`embedding_key`：`monocle3_align_cds`、`monocle3_reduce_dimension`、`monocle3_cluster_cells`、`monocle3_graph_test`、`monocle3_graph_weights` |
| 降维列表 | `use_reps` | `reductions` | `find_mm_nn`（U1 移出，2026-11-28 随 Seurat 6.0.1 移植加回 `sctidy/sc_sample_density`） |
| NormalizeData | `set_X` | `set_x` | `ScTidyObject.NormalizeData`（顶层 `normalize_log1p` 已在早前更名） |
| marker 过滤 | `marker_test_min_pct`、`marker_test_logfc_threshold`、`pvalue_adj_threshold`、`top_markers_per_group`、`max_cells_per_group` | `min_pct`、`logfc_threshold`、`p_val_adj_threshold`、`top_n`、`max_cells_per_ident` | 原 `find_cluster_markers` / `FindClusterMarkers`（现 `find_all_markers(method='scanpy')`），采用 `find_all_markers` / `filter_all_markers` 的 Seurat 风格名 |

**降维取值规则。** 用户值为小写降维名（`'umap'`、`'pca'`、`'pca_harmony'`、`'monocle3_umap'` 等），读取 `obsm['X_<reduction>']`；也接受没有 `X_` 前缀的小写 obsm 键原样读取。`'X_umap'` 或非小写值抛 `ValueError` 并提示规范写法，空值/非字符串抛 `TypeError`；全部复用 `_api_utils.resolve_reduction`。**行为变化：** 不存在的降维名现在抛 `KeyError("unknown reduction ...; available: [...]")`（此前部分函数抛 `ValueError`），相关测试已同步。`run_clustering` 默认 `reduction='pca_harmony'`。

**坐标列与轴标签。** 统一为小写 `<reduction>_<n>`：`prepare_seurat_umap` 数据框 `Dim_1/Dim_2` → `umap_1/umap_2`（随 reduction 变化）；`run_pls` 的 `PLS_k` → `pls_k`，投影 `pPLS_k` → `proj_pls_k`；绘图坐标轴同步。R oracle 测试在测试内映射 Seurat 列名，包内不做映射。

**返回形式。** `summarize_marker_consistency` 由 `(detail, summary)` 元组改为 `{'detail': ..., 'summary': ...}`。AST 扫描公开函数后无其它返回裸元组的函数；`summarize_cluster_transitions` 返回具名元组 `ClusterTransitions(nodes, edges)`（字段访问，非裸元组），保留。

**ScTidyObject 门面。** 委托方法统一传 `self`（由 `accepts_sctidy_object` 解包/重新包装），不再 `self._adata` 加手工重包装；结果不变。`PreprocessCDS`、`AlignCDS`、`ReduceDimension`、`ClusterCells`、`AddModuleScore`、`FindNeighborsSNN`、`FindClustersSNN`、`CellCycleScoring`、`FindAllMarkers`、`FindTransferAnchors` 改为显式签名（去掉 `**kwargs`）；`CalculateGeneScoreCorrelation` 暴露 `facet_column`。`SetIdents`/`SetDefaultSource` 是对象自身方法，不是委托。`PlotSeuratClustreeOverlay(**plot_options)` 与 `RunSubclusterWorkflow(**route_parameters)` 保留关键字透传：二者转发的是下游绘图选项与按 mode 分流的路由参数。

**记录键不变。** uns/attrs 中已写出的元数据键（如 `random_state`、`seed`、`use_rep`、`sample_key`、`group_key`、`seed_use`、`set_X`）保持原样，以免改变既有结果结构；例外：基因评分相关 `parameters['groupby']` 与 violin 结果 `attrs['groupby']` 随参数改名。

### 保留的非规范名称

| 名称 | 位置 | 理由 |
| --- | --- | --- |
| `adata`（第一参数） | 只接受 AnnData 的函数（`single_cell.*` accessor、`spatial_sct.sctransform_*`、`sc_sample_density` 的 sketch/PLS/NN 函数、`run_pseudobulk_de`、`run_sample_differential_abundance`、`prepare_seurat_umap`、`visualization.*` 等） | 规则：只接受 AnnData 时保留 `adata` |
| `group_column` + `group_value` | `trajectory_sample_statistics` | 一对 (列, 值) 过滤器，只分析某一组，不是分组变量 |
| `rng='numpy'/'r'` | `downsample_cells`、`prepare_trajectory_input` 及方法 | 字符串选择抽样算法（NumPy 或 R 复刻），不是种子；种子是 `random_seed` |
| `coordinate_key` | `prepare_seurat_spatial`、`build_spatial_neighbors`、`run_rctd`、`find_spatially_variable_features` | 空间坐标（`obsm['spatial']` 等），不是降维 |
| `organism`、`tissue` | `plan_stereoseq_workflow` | SAW 8.3 CLI 参数 `--organism`/`--tissue` 的原样文本（单个 token），不是 `'human'`/`'mouse'` 物种约定 |
| `UMAP_1`/`UMAP_2` CSV 列 | `map_seurat_umap_to_monocle3` | 读取外部 Seurat 导出的 CSV，列名由该文件决定 |
| `Component 1/2` 轴标签 | monocle2 轨迹图 | 与 R monocle2 `plot_cell_trajectory` 标签一致 |
| `sc_qc.calculate_qc` | `sc_qc` | 与 `scanpy_workflow.calculate_scanpy_qc` 是不同方法 |

### marker 两种方法合并（2026-11-25，用户决定）

用户决定：两个 marker 函数做同一件事（全组 one-vs-rest cluster marker），合并为一个函数、以参数选择算法；两种算法本身保持各自原样与各自默认值。此前“未统一的默认值”说明作废。

- 唯一入口 `sc_markers.find_all_markers(data, *, source, groupby, method='seurat', ...)`，facade `ScTidyObject.FindAllMarkers(method=...)`（显式签名，同参数）。`find_cluster_markers` 与 `ScTidyObject.FindClusterMarkers` 删除，不留别名（未发布）。
- `method='seurat'`：原 `find_all_markers`（Seurat 5.4 `FindAllMarkers` + presto 复刻），结果逐位不变，Seurat oracle 测试未改。`method='scanpy'`：原 `find_cluster_markers` 算法（Scanpy `rank_genes_groups` Wilcoxon、无 tie correction、Scanpy log2FC、排序后过滤），数值不变。`tests/test_marker_methods.py` 用合并前实现生成的 `tests/data/marker_methods_reference.json` 对两种方法做逐值 0 差异比较。
- 默认值不同的参数默认 `None`，按 method 解析为各自原默认值；只属于一种方法的参数在另一种方法下显式传入即 `ValueError`。共享参数名：`logfc_threshold`、`min_pct`、`max_cells_per_ident`、`random_seed`、`min_cells_group`、`sample_column`、`gene_symbol_column`。原 Scanpy 路线的 `min_cells` 改为共享名 `min_cells_group`（阈值相同，不足时 seurat 跳过并警告、scanpy 报错）。

| 参数 | `method='seurat'` | `method='scanpy'` |
| --- | --- | --- |
| `min_pct` | 0.01（检验前预过滤） | 0.1（排序后过滤） |
| `logfc_threshold` | 0.1（检验前预过滤） | 0.1（排序后过滤） |
| `random_seed` | 1（R `set.seed`+`sample`） | 42（NumPy `default_rng`） |
| `min_cells_group` | 3，不足时跳过该组 | 3，不足时报错 |
| `max_cells_per_ident` | None | None |
| `features` | None（全部） | 不适用 |
| `min_diff_pct` / `only_pos` / `return_thresh` / `pseudocount` / `base` | -inf / False / 0.01 / 1.0 / 2.0 | 不适用 |
| `groups` | 不适用 | None（全部） |
| `p_val_adj_threshold` / `final_min_log2fc` / `final_min_pct_in_group` / `final_min_pct_difference` | 不适用（`filter_all_markers` 同名参数 0.05 / 0.25 / 0.1 / 0.1） | 0.05 / 0.25 / 0.1 / 0.1 |
| `exclude_qc_genes` / `exclude_ensembl` / `top_n` | 不适用（`filter_all_markers`：True / True / None） | True / False / None |
| `sample_column` / `gene_symbol_column` | None | None |

- 输出：两种方法都返回列 `p_value, avg_log2FC, pct_1, pct_2, adjusted_p_value, cluster, gene_id`（Seurat `pct.1/pct.2/gene`，2026-11-25 去点并统一 `gene_id`；Seurat `p_val/p_val_adj` 于 2026-12-01 改为 `p_value/adjusted_p_value`，见批次 5 输出列统一），`attrs['method']` 记录方法；scanpy 原列 `group/feature/log2fc/pvalue/pvalue_adj/pct_in_group/pct_out_group` 改名为上述列，数值保持其自身定义，之后追加 `score, pct_difference, marker_score, n_cells_group, n_cells_out_group`。`avg_log2FC`、`p_value`、`adjusted_p_value` 两种方法算法不同，不可互换（`adjusted_p_value` 在 seurat 为 Bonferroni、scanpy 为 BH）。
- `sample_column` 对两种方法都追加 `n_samples_group`/`n_samples_out_group`（组内/组外至少有一个细胞的样本数），不改变检验与 p 值；scanpy 不给 `sample_column` 时不再输出全 NA 的这两列。`gene_symbol_column` 对两种方法都追加 `gene_symbol`，scanpy 另按 symbol 匹配 QC 名称。
- `filter_all_markers` 仅用于 `method='seurat'` 输出；`attrs['method'] == 'scanpy'` 的表直接 `ValueError`（其阈值已在排序后应用）。
- `summarize_marker_consistency` 的 `markers` 改为读取 `cluster`/`gene_id` 列，`detail`/`summary` 的键列同步改为 `cluster`/`gene_id`。
- 对照表见 `docs/MARKERS.md`。

## NicheNet（2026-11-25）

新增 `sc_nichenet.py`（nichenetr 2.2.1.1 移植）、`nichenet_prior.py`（先验下载/转换/载入）与私有
`_rds_reader.py`；facade `ScTidyObject.RunNicheNet` 与 `run_nichenet` 同参。详见 `docs/NICHENET.md`。

- 对象入口首参为 `data`，其余参数全部仅关键字；表达来源必须显式 `source=`（登记为
  `log1p_normalized`），分组列为 `groupby`，物种为 `species`（经 `_species` 规范化，只接受 human/mouse）。
- 保留 nichenetr 名称（K）：`receiver`、`sender`、`senders_oi`、`receivers_oi`、`condition_oi`、
  `condition_reference`、`geneset`、`background_expressed_genes`、`ligand_target_matrix`、
  `potential_ligands`、`lr_network`、`lr_network_filtered`、`weighted_networks_lr_sig`、
  `expression_pct`、`lfc_cutoff`、`top_n_targets`、`cutoff_visualization`、`prioritizing_weights`、
  `scenario`、`pct`、`cutoff`、`n`。R 的 `condition_colname` 统一为 ScTidy 已有的 `condition_column`；
  `top_n_ligands` 对应 R `top_n_ligands`。nichenetr 的 Seurat `assay_oi` 由 `source` 取代。
- `prior`（`load_nichenet_prior` 返回的 dict）与 `cache_dir` 为新增参数；未给 `prior` 时只从缓存载入，
  不隐式下载。`download_nichenet_prior(overwrite=False)` 的 `overwrite` 只控制本地转换缓存的重建（B）。
- 无随机步骤，因此不设 `random_seed`；`_rds_reader.read_rds(path)` 的 `path` 按自动规则记 B（只读输入文件）。

## Naming batch (2026-11-25)

只改名称，数值结果逐位不变。规则：输出表与 obs/var 输出列不含 `.`（`.` → `_`）；细胞 ID 列为
`cell_id`，基因 ID 列为 `gene_id`（`gene_symbol` 保留）；输入列名与 AnnData index 名不变。旧名不作别名：
在已知旧名上查找会抛 `RenamedColumnError`（同时是 `KeyError` 与 `ValueError`），信息形如
`'pct.1' was renamed to 'pct_1' (obs column)`（共享实现：`_api_utils.check_renamed` /
`renamed_column_error`）。

**Assay 规则。** `qc_assay(data)`：`uns['sctidy']['assay'] == 'Spatial'`（空间读入器与 Seurat Spatial assay
导入写入）时为 `Spatial`，否则为 `RNA`。QC 计数列为 `nCount_{assay}` / `nFeature_{assay}`。

| 类别 | 旧名 | 新名 | 涉及模块 |
|---|---|---|---|
| QC obs | `total_counts`, `n_genes_by_counts` | `nCount_{assay}`, `nFeature_{assay}` | `sc_qc.calculate_qc`, `sc_qc_filter`, `sc_qc_flags` |
| QC obs | `pct_counts_mt/ribo/hb`（及 `_unknown`） | `pct_mt/pct_rb/pct_hb`（及 `_unknown`） | 同上 |
| QC 记录 | `total_counts_formula`, `n_genes_formula` | `nCount_formula`, `nFeature_formula`；另记 `qc['assay']` | `sc_qc` |
| scanpy QC | `qc:total_counts`, `qc:n_genes_by_counts`, `qc:pct_counts_{mt,ribo,hb}` | `qc:nCount_{assay}`, `qc:nFeature_{assay}`, `qc:pct_{mt,rb,hb}`；未知 qc_var → `qc:pct_{name}` | `scanpy_workflow.calculate_scanpy_qc`（`qc:total_counts_{name}`、`qc:pct_counts_in_top_{N}_genes` 与 var 指标不变） |
| QC 不变 | — | `add_seurat_qc_metrics` 输出不变 | `sc_qc` |
| Seurat 导入 | meta.data / feature metadata 列中的 `.` | `_`；固定名 `percent.mt` → `pct_mt`、`orig.ident` → `orig_ident`；冲突抛 ValueError；映射记于 `uns['sctidy']['import']['renamed_columns'] = {'obs': ..., 'var': ...}` | `r_object_bridge` |
| 样本列默认 | `sample_column`/`batch_column`/`groupby`/`identity_column='orig.ident'` | `'sample_id'`（不自动从 `orig_ident` 复制） | `sc_qc_filter`, `sc_sample_split`, `sc_composition_plotting`, `sc_embedding_plotting`, `sc_spatial_plotting`, `sc_regulon_{conditions,elastic_net,pseudotime,specificity}`, `sc_tidy_object` |
| 样本拆分输出 | `orig.ident` | `orig_ident`（`SEURAT_OUTPUT_COLUMNS`） | `sc_sample_split` |
| 聚类列 | `{graph}_res.{r}`, `seurat_clusters` | `{graph_key}_res_{r}`（`format_resolution`: 0.8 → `0_8`，1 → `1_0`）；不再写 `seurat_clusters`；已存在列抛错，除非 `overwrite=True`；`FindClustersSNN` idents 设为最后一列 | `sc_snn_clustering`, `sc_tidy_object` |
| 聚类列 | `leiden`（`key_added=None`）, `leiden_{r}` | `leiden_res_{r}`；显式 `key_added` 照用 | `dimensionality.cluster_leiden`, `sc_clustering.run_clustering`（`{cluster_prefix}_res_{r}`）, `sc_subcluster` |
| clustree 前缀 | `RNA_snn_res.`, `leiden_` | `snn_res_`, `leiden_res_`；后缀由 `parse_resolution`（`[0-9]+_[0-9]+`）解析 | `sc_clustree_plotting`, `sc_cluster_visualization` |
| markers | `pct.1`, `pct.2`, `gene` | `pct_1`, `pct_2`, `gene_id`；列序 `p_value, avg_log2FC, pct_1, pct_2, adjusted_p_value, cluster, gene_id`（`p_val`/`p_val_adj` 2026-12-01 改名） | `sc_markers`, `sc_annotation`, `overrepresentation`, `sc_nichenet` |
| score_markers | `self.average`, `other.average`, `self.detected`, `other.detected`, `mean.*`, `min.*`, `median.*`, `max.*`, `rank.*` | `self_average`, `other_average`, `self_detected`, `other_detected`, `mean_*`, `min_*`, `median_*`, `max_*`, `rank_*` | `sc_markers.score_markers` |
| trajectory DE | `gene_ID`, `pct.1`, `pct.2` | `gene_id`, `pct_1`, `pct_2` | `trajectory_differential_expression` |
| monocle2 统计 | `gene`（statistics / test 表 index） | `gene_id` | `monocle2_models` |
| CellChat evidence | `features`, `pct.1`, `pct.2`, `pvalues.adj` | `gene_id`, `pct_1`, `pct_2`, `pvalues_adj` | `_cellchat_native` |
| NicheNet | DE 表 `gene`, `pct.1`, `pct.2`；merge 后缀 `.x/.y` | `gene_id`, `pct_1`, `pct_2`；`_x/_y` | `sc_nichenet` |
| ambient RNA | markers / evidence 表 `gene` | `gene_id` | `sc_ambient_rna` |
| expression violin | 统计表 `gene` | `gene_id` | `expression_violin` |
| bulk limma | `gene`, `P.Value`, `adj.P.Val` | `gene_id`, `p_value`, `fdr`（2026-12-01 由 `P_Value`/`adj_P_Val` 再改，见批次 5 输出列统一）；`p_value_column` 仅接受 `'fdr'`/`'p_value'`，旧值（`adj.P.Val`、`P.Value`、`adj_P_Val`、`P_Value`）报错并提示新名 | `bulk_limma`, `gsva_analysis`, `monocle2_ext_sample` |
| 上下调列 | `DEGs` 列，值 `UP`/`DN`/`nonsig` | `regulation` 列，值 `up`/`down`/`not_significant`；被过滤基因保持 NA | `bulk_limma` |
| 富集 | `pvalue`, `p.adjust`, `qvalue` | `p_value`, `adjusted_p_value`, `q_value`（Naming batch 2 曾为 `p_adjust`，2026-12-01 再改，见批次 5 输出列统一） | `_ora_stats`, `_ora_go`, `fgsea_gsea`, `sc_regulon_annotation`, `gsea_plotting` |
| 双细胞 | `scrublet.score/class`, `scDblFinder.score/class` | `scrublet_score/class`, `scDblFinder_score/class` | `sc_doublets`, `sc_annotation`, `sc_qc_flags`, `sc_tidy_object` |
| 细胞周期 | `S.Score`, `G2M.Score` | `S_Score`, `G2M_Score`（`Phase` 不变） | `sc_cell_cycle` |
| anchor transfer | `predicted.id`, `predicted.label`, `prediction.rejected`, `prediction.score.{c}`, `prediction.score.max`, `prediction.score.margin` | `predicted_id`, `predicted_label`, `prediction_rejected`, `prediction_score_{c}`, `prediction_score_max`, `prediction_score_margin` | `sc_anchor_transfer` |
| facet 内部列 | `.plot_facet` | `plot_facet` | `sc_dotplot`, `sc_composition_plotting` |
| 细胞 ID 列 | `cell`, `barcode`, `backend_cell` | `cell_id`, `backend_cell_id` | `sc_qc_plotting`（qc_table）, `sc_qc_filter`（报告表）, `gene_score_correlation`, `cellrank_analysis`（terminal_states）, `sc_cellphonedb`（id_mapping） |

**刻意未改。** 作为 R/外部输入或配置的带点字面量（R oracle 脚本与 fixture、clusterProfiler 输入表
schema：`gsea_plotting` 原读取调用者提供的 `p.adjust`，Naming batch 2 起要求 `p_adjust`，2026-12-01 起要求 `p_value`/`adjusted_p_value`，旧名报错并提示新名）；`monocle2`/dotplot/CellPhoneDB 中以 `feature`/`gene`
命名、语义为特征标签（非基因 ID 输出列）的表；EMT 评分输入列；anchor transfer 的
`reference_cell`/`query_cell`；`.12g` 浮点格式的重复检测规则。

**FASTQ 内存档位**（`fastq_resources`，按总内存 GiB）：

| 总内存 | 档位 | 预算 | 核数 |
|---|---|---|---|
| < 28 | ValueError | — | — |
| 28 至 < 56 | `32 GB class` | `min(floor(total - 8), 24)` | 4 |
| ≥ 56 | `64 GB class (auto ceiling)` | `min(floor(total - 8), 56)`；触顶时 `reason` 说明 | 8 |

手动 `memory_gb` 须 ≥ 20，不设上限。实测 32 GB 为实际最低配置；16 GB PC 与 WSL2 的说明见
[FASTQ_RESOURCES.md](FASTQ_RESOURCES.md)。

## Naming batch 2 (2026-11-25)

只改名称；聚类标签、QC 数值与表格内容不变。上一节中聚类列、clustree 前缀与 Seurat 导入的规则由本节取代。

**聚类列规则。** `[{cluster_prefix}_]{source}_{algorithm}_res_{r}`，`r` 来自 `format_resolution`（0.8 → `0_8`，1 → `1_0`）。显式 `key_added` 原样使用。同名列已存在时报错（除非 `overwrite=True`），信息建议 `cluster_prefix`（Naming batch 3 起建议值取自降维名，见下节）。每列记录于 `uns['sctidy']['cluster_columns'][column]`：`source`、`algorithm`、`implementation`、`graph_key`、`resolution`、`random_seed`（及可选 `prefix`、导入 `status`）。graph key 只进记录，不进列名。

**默认算法。** Seurat `FindClusters` 默认 Louvain（algorithm 1）；ScTidy scanpy 路线默认 Leiden；ScTidy scanpy Louvain 为 igraph multilevel（`community_multilevel`，带权重与 resolution，`random_seed` 决定结果，单线程），不是 vtraag `louvain` 包，标签可能与 scanpy 默认 flavor 不同。

| 类别 | 旧名 | 新名 | 涉及模块 |
|---|---|---|---|
| Seurat 路线 | `snn_res_{r}`（`cluster_prefix` 为 graph 前缀） | algorithm 1/2/3 → `seurat_louvain_res_{r}` / `seurat_louvain_mlr_res_{r}` / `seurat_slm_res_{r}`；`cluster_prefix=None` 为可选额外前缀；idents 设为最后一列；不写 `seurat_clusters` | `sc_snn_clustering.find_snn_clusters`, `ScTidyObject.FindClustersSNN` |
| scanpy Leiden | `leiden_res_{r}`, `{cluster_prefix}_res_{r}` | `scanpy_leiden_res_{r}`（`cluster_prefix='harmony'` → `harmony_scanpy_leiden_res_{r}`） | `dimensionality.cluster_leiden`, `cluster_leiden_multiresolution`（`prefix=` → `cluster_prefix=None`，新增 `cluster_method`）, `sc_clustering.run_clustering`（`cluster_prefix` 默认 None） |
| scanpy Louvain（新增） | — | `scanpy_louvain_res_{r}`；`cluster_method='louvain'` 选择 | `dimensionality.cluster_louvain`, `run_clustering`, `cluster_leiden_multiresolution`, `ScTidyObject.RunClustering` |
| 亚聚类 | `{cluster_prefix}_res_{r}`, `{output_prefix}_res_{r}` | `{cluster_prefix}_scanpy_leiden_res_{r}`（默认 `subcluster_scanpy_leiden_res_{r}`）, `{output_prefix}_scanpy_leiden_res_{r}` | `sc_subcluster` |
| clustree 前缀 | `snn_res_`, `leiden_res_` | `seurat_louvain_res_`（`prepare_clustree_overlay`/`PlotSeuratClustreeOverlay`）, `scanpy_leiden_res_`（`summarize_cluster_transitions`/`SummarizeClusterTransitions`） | `sc_clustree_plotting`, `sc_cluster_visualization`, `sc_tidy_object` |
| Monocle | — | 不变 | — |

**读入时列名标准化（`rename_columns=True`）。** `read_sc_object`（全部格式及 bulk `samples=` 表）与 `read_sc_objects` 新增仅关键字参数 `rename_columns=True`；公开 `column_names.standardize_column_names(data, *, default_assay=None)`（AnnData/ScTidyObject/DataFrame，返回副本）与 `column_names.ColumnsRenamedWarning(UserWarning)`（亦可自 `object_io` 导入）。Seurat 导入的原无条件改名改由该参数控制。

| 规则 | 旧名 | 新名 | 状态 |
|---|---|---|---|
| 1 点号 | 任意 `a.b`；`percent.mt`, `percent.rb`/`percent.ribo`, `percent.hb`, `orig.ident`, `S.Score`, `G2M.Score`, `P.Value`, `adj.P.Val`, `pct.1`/`pct.2`, `p.adjust` | `a_b`；`pct_mt`, `pct_rb`, `pct_hb`, `orig_ident`, `S_Score`, `G2M_Score`, `P_Value`, `adj_P_Val`, `pct_1`/`pct_2`, `p_adjust` | renamed |
| 2 Seurat 聚类 | `{graph}_snn_res.{r}` | `seurat_louvain_res_{r}`；多 graph 时非默认 assay 加前缀（`RNA_snn_res.0.5` → `RNA_seurat_louvain_res_0_5`）；默认 assay 未知且多 graph 时全部加前缀；`seurat_clusters` 保留（not renamed） | inferred（Seurat 默认 algorithm 1；5.4.0 与 6.0.0 相同） |
| 3 scanpy 聚类 | `leiden`, `louvain`（`uns[key]['params']['resolution']`） | `scanpy_{algorithm}_res_{r}`；`uns[key]`、`uns[key_colors]` 随之移动；无 resolution 保留并警告；其他 `key_added` 名不变 | renamed |
| 4 scanpy QC（obs） | `total_counts`, `n_genes_by_counts`, `pct_counts_{mt,ribo,hb}`；旧式 `n_counts`, `n_genes` | `nCount_{assay}`, `nFeature_{assay}`, `pct_{mt,rb,hb}`；旧式仅在核对一致且目标不存在时改名 | verified / unverified；不一致不改名并警告 |
| 5 细胞周期/双细胞 | `S_score`, `G2M_score`, `phase`, `doublet_score`, 布尔 `predicted_doublet` | `S_Score`, `G2M_Score`, `Phase`, `scrublet_score`, `scrublet_class`（`singlet`/`doublet`，同 `sc_doublets`） | renamed |
| 6 不改 | 用户列、`log1p_*`、`total_counts_mt`、`pct_counts_in_top_N_genes`、基因级 var QC、uns 结果、obsm/obsp/layers 键 | — | — |

规则 4 的核对使用 `layers['counts']` 或整数 X 重算；`pct_*` 在 var 有布尔 `mt`/`ribo`/`hb` 标记与 counts 时重算。bulk 对象只用规则 1。目标名已存在（或两列映射到同一名）时报错并列出两列。每次读取一个 `ColumnsRenamedWarning`，列出 old → new 及状态（含 not renamed 与原因），含 `'.' -> '_'; cluster columns -> {source}_{algorithm}_res_{r}` 与 `rename_columns=False` 提示；无改动不警告。映射记于 `uns['sctidy']['import']['renamed_columns']`（`obs`、`var` 及新增 `status`、`not_renamed`）或 DataFrame `attrs['renamed_columns']`；Seurat 导入另记 `import['default_assay']`。`rename_columns=False` 不改任何名（Naming batch 3 起改为只做 `.` → `_`，见下节）。分析函数保持严格：旧名报错给出规范名并提示 `standardize_column_names`；`gsea_plotting` 的 clusterProfiler 结果表改为要求 `p_adjust`，不再接受 `p.adjust`。

**输出表样本列。** 输出表中的 `sample` 列改为 `sample_id`（输入参数如 `sample_column` 不变）：

| 输出表 | 涉及函数 |
|---|---|
| sample 级 AUC 汇总 | `sc_regulon_specificity.summarize_pyscenic_auc(level='sample')`；消费者 `sc_regulon_plotting.plot_pyscenic_sample_diagnostics`（旧 `sample` 列报错提示） |
| 拟时序 sample 表 | `sc_regulon_pseudotime.analyze_pyscenic_pseudotime_by_sample(level='sample')`, `summarize_pyscenic_pseudotime(level='sample')`, `analyze_pyscenic_pseudotime_r` 的 per-sample profile |
| QC 报告 summary | `sc_qc_filter.run_seurat_qc_report`（`sample_name` 参数保留） |
| QC 审计 | `sc_qc_flags.filter_flagged_cells` 批次 summary；`summarize_cell_retention` 的 `cells`/`summary` |
| 细胞类型 QC 支持表 | `sc_annotation.summarize_celltype_qc`（`sample_id, celltype, n_cells, ...`） |
| marker 样本一致性 detail | `sc_markers.summarize_marker_consistency`（`cluster, gene_id, sample_id, ...`） |
| 组成样本支持 | `sc_pseudotime_composition.select_pseudotime_composition_bins` 等返回的 `sample_support` |

`sc_sample_split.split_by_ident` 写入子对象 obs 的 `sample` 列（R `obj$sample` 对应）属 obs 元数据而非输出表，本批未改。

## Naming batch 3 (2026-11-26)

不改聚类标签、QC 数值与列名规则本身；本节修改 `rename_columns=False` 的含义、聚类撞名提示文本与 QC 成对列处理，并新增 graph 类型记录。上一节中 `rename_columns=False` 不改任何名的说法由本节取代。

**A. `rename_columns=False` 只做语法规则。** 适用于 `read_sc_object`、`read_sc_objects` 及所有经 `column_names._rename_read`/`_rename_reads` 的读取（含 bulk `samples=` 表）。obs/var 列名中每个 `.` 改为 `_`；不用规则 1 的固定 QC 名（`percent.mt` → `percent_mt`，不是 `pct_mt`），不做规则 2–5（聚类、scanpy QC、细胞周期/Scrublet）及下述 C。撞名按规则 7 报错（如 `a.b` 与 `a_b` 同时存在），且不再提示改用 `rename_columns=False`；`True` 下纯 `.` → `_` 的撞名同样不再给此提示。有改动时发同一 `ColumnsRenamedWarning`（首行 `'.' -> '_' only (rename_columns=False)`），映射记于 `uns['sctidy']['import']['renamed_columns']`（状态 `renamed`）；无改动不警告。`True` 行为不变。

**B. 聚类撞名提示遵循命名规则。** `cluster_prefix` 描述本次运行的区别（如 `harmony_seurat_louvain_res_0_8`），graph key 只进 uns、不进列名。`_api_utils.cluster_collision_error(adata, column, *, graph_key, use_rep, prefix=None)` 在两条路线（`sc_snn_clustering.find_snn_clusters`；`dimensionality.cluster_leiden_multiresolution` 与 `sc_clustering.run_clustering`）以同一方式调用：本次 graph 所基于的降维取自 graph 配置（scanpy 路线 `uns[neighbors_key]['params']['use_rep']`，`run_clustering` 用本次 `reduction`；Seurat 路线 `uns['sctidy']['snn_clustering']['build_snn_graph']` 的 `use_rep`，仅当其 `snn_key`/`nn_key` 为该 graph，记录只保留最近一次调用），再经 `reduction_names`（`uns['sctidy']['reductions']` 登记名优先）转为小写降维名。信息列出已有列记录的 graph（`uns['sctidy']['cluster_columns'][column]['graph_key']`）及其降维，以及本次 graph 与降维。已有列的降维优先取该列记录的 `use_rep`（聚类时冻结，见下文修正 E，信息写 `built on 'pca'`）；仅当记录无该字段（旧记录）时才回退到该 graph 当前配置给出的降维（信息写 `now built on`）。仅当本次降维名可得、与已有列不同且加前缀后的列名不存在时建议 `cluster_prefix='<降维名>'`；否则只提示 `pass overwrite=True or choose a cluster_prefix`。从不建议由 graph key 派生的值。列名与标签不变。

**C. 映射到同一规范名的 QC 成对列。** `percent.mt` + `pct_counts_mt`（→ `pct_mt`）、`percent.rb`/`percent.ribo` + `pct_counts_ribo`（→ `pct_rb`）、`percent.hb` + `pct_counts_hb`（→ `pct_hb`）、已有 `nCount_{assay}` + `total_counts`、已有 `nFeature_{assay}` + `n_genes_by_counts`。两列同时存在且 scanpy 列会改为目标名（通过或无法进行 counts 核对）时：

| 情形 | 处理 |
|---|---|
| 数值一致（同 `_same`：rtol 1e-5、atol 1e-6、NaN 相等） | 保留已是目标名的列，否则保留 Seurat 列，置于目标名下；删除 scanpy 列，uns 状态 `merged`；警告写明两列均存在、数值一致并合并入目标名；可用 counts 核对且通过时保留列为 `verified` |
| 数值不一致 | `ValueError`：最大绝对差；可能原因（在 normalized/log X 上计算、两次计算间过滤了基因、基因集定义不同）；处理办法（先删除或改名其中一列，或 `rename_columns=False` 读取） |
| scanpy 列未通过 counts 核对 | 按原规则保留原名，不构成成对冲突 |

同一目标有多个 Seurat 侧列（如 `percent.mt` 与 `pct_mt` 同时存在）仍按规则 7 报错。旧式 `n_counts`/`n_genes` 处理不变。`rename_columns=False` 下不适用。

**D. graph 类型记录与警告。** 每个 `uns['sctidy']['cluster_columns'][column]` 新增 `graph_type`，列名不变：

| 路线 | `graph_type` |
|---|---|
| Seurat（`find_snn_clusters`） | `build_snn_graph` 记录（最近一次调用）中的 `key_added` → `'snn'`，其二值 kNN 图 `key_added + '_nn'` → `'nn'`；其他（含不在该记录中的图）→ `'unknown'`。Seurat 导入不转换 graphs，导入的图无来源记录 |
| scanpy（`cluster_leiden`/`cluster_louvain`/`run_clustering`/`cluster_leiden_multiresolution`） | `f"{method}_connectivities"`，`method` 取 `uns[neighbors_key]['params']['method']`（缺失为 `'umap'`） |
| 导入列（规则 2 / 规则 3） | Seurat `{graph}_snn_res.{r}` → `'snn'`（状态仍为 `inferred`）；scanpy `leiden`/`louvain` 按记录的 `neighbors_key` 对应 neighbors 字典，缺失为 `'unknown'` |

`find_snn_clusters` 在 `graph_type != 'snn'` 时每次调用发一个 `UserWarning`（`skip_file_prefixes` 指向调用者），写明实际 graph 类型与 `graph_key`；未传 `cluster_prefix` 时建议标记前缀（`'nn'` → `nn_seurat_louvain_res_0_8`；`'unknown'` 时建议用表示 graph 类型的前缀）。不报错，不改标签或列名。Seurat 路线列默认基于 SNN 图，scanpy 路线列基于 UMAP 加权 connectivities；graph 类型记录在 uns，不进列名。

**E. 聚类列记录冻结降维（修正）。** `build_snn_graph` 记录只保留最近一次调用，先在 `pca` 上建 SNN 并聚类、再以 `key_added='hsnn'` 在 `harmony` 上建图后，已有列的降维无法再从 graph 配置得到。因此每条新的 `cluster_columns` 记录（`find_snn_clusters`；`cluster_leiden`/`cluster_louvain`/`cluster_leiden_multiresolution`；`run_clustering`）在聚类时写入 `use_rep`：取 `graph_reduction(adata, graph_key)` 给出的 obsm 键（如 `'X_pca'`），未知为 None。导入的 Seurat 聚类列 `use_rep=None`（导入记录不含降维）；导入的 scanpy 聚类列取其 neighbors 字典的 `params['use_rep']`，缺失为 None。撞名信息优先用该字段，建议规则不变；列名、标签及其他记录字段不变。

新增 `_api_utils` 内部函数 `reduction_name_of`、`graph_reduction`、`snn_graph_type`、`neighbors_graph_type`；`docs/PYTHON_R_API_INVENTORY.md` 与 `docs/api_manifest.json` 已由 `scripts/source_inventory.py` 重新生成。

## Plot size batch (2026-11-26)

约定：分析函数不接受尺寸参数；绘图函数返回图对象，尺寸在显示或保存时设置（plotnine `theme(figure_size=...)` / `save(width=, height=)`；Matplotlib `set_size_inches`）。按内容自动定尺寸的图（`plot_annotated_heatmap`、`plot_cellphonedb_interactions`）保持不变，可事后覆盖。plotnine 绘图函数与空间组成图的 `save(width=, height=)` 本已符合约定，未改。完整约定见 [COMMON_API_SEMANTICS.md](COMMON_API_SEMANTICS.md#图尺寸figure-size)。

此前只有三个 Matplotlib 绘图函数带尺寸参数，三者均删除全部尺寸参数、内部保留原默认尺寸（分支 a）；直接删除，不留别名（发布前），旧参数名以 TypeError 拒绝。

| 函数（及 ScTidyObject 门面） | 旧参数 | 新参数 | 分支 | 默认创建尺寸（英寸） |
| --- | --- | --- | --- | --- |
| `velocity_analysis.plot_rna_velocity`（`PlotRnaVelocity`） | `figure_width=8.0`, `figure_height=8.0` | 无；`ax.figure.set_size_inches(w, h)` | (a) | 8×8 |
| `velocity_analysis.plot_velocity_result`（`PlotVelocityResult`） | `umap_figure_width=10.0`, `umap_figure_height=8.0`, `figure_width=8.0`, `figure_height=8.0` | 无；`result['embedding'].set_size_inches(w, h)`、`result['stream'].figure.set_size_inches(w, h)` | (a) | embedding 10×8；stream 8×8 |
| `cellrank_analysis.plot_cellrank_result`（`PlotCellRankResult`） | `figure_width=10.0`, `figure_height=8.0`, `fate_figure_width=10.0`, `fate_figure_height=8.0` | 无；`fig.set_size_inches(w, h)`（布局改为 constrained layout） | (a) | 两图均 10×8 |

证据（合成测试夹具，Agg，80 dpi；每张图以旧尺寸参数直接绘制 6×4 与 12×9，再以默认尺寸绘制后 `set_size_inches` 到相同尺寸，比较保存的 PNG 并目视检查）：

- `plot_rna_velocity` 的 stream / grid / embedding（箭头）/ umap 模式，以及 `plot_velocity_result` 的 embedding 面板图与 stream 图：两种方式的 PNG 尺寸相同、逐像素相同（`bbox_inches='tight'` 输出亦相同）。scVelo 的 stream 密度、箭头比例在数据坐标中计算，图例与 colorbar 在绘制时定位，不随创建尺寸固定。`plot_velocity_result` 原实现本就在创建后对 embedding 图调用 `set_size_inches`。
- `plot_cellrank_result` 的两张图：原实现在创建时 `tight_layout`，事后缩小到 6×4 时面板标题与 x 轴标签被裁出画布、colorbar 刻度与相邻面板 y 轴标签重叠（约 12% 像素不同；12×9 下约 5%）。改为创建时 `layout='constrained'`（每次绘制/保存时重算）、删除 `tight_layout` 后，两张图在 6×4 与 12×9 下事后 `set_size_inches` 与直接以该尺寸创建的 PNG 逐像素相同（`bbox_inches='tight'` 亦同），标题、轴标签与刻度均在画布内且跨面板无文字重叠。10×8 默认图与旧 `tight_layout` 版本约 4.6–4.7% 像素不同：面板宽 0.192→0.203、高 0.880→0.908（figure 比例），外边距更小，右侧 colorbar 略向右；散点坐标与颜色值不变。

`tests/test_velocity_plotting_batch.py` 与 py_scripts oracle 比较时，ScTidy 图按默认尺寸绘制后 `set_size_inches` 到 oracle 尺寸，再比较坐标、线段、箭头与图尺寸；`tests/test_cellrank_plotting.py` 同样先按默认尺寸绘制再 `set_size_inches(6, 3)` / `(7, 4)` 对应 oracle 的四个宽高参数，并检查 constrained layout 与事后改尺寸后文字不出画布。旧参数名均以 TypeError 拒绝。`docs/PYTHON_R_API_INVENTORY.md` 与 `docs/api_manifest.json` 已由 `scripts/source_inventory.py` 重新生成。

## History batch (2026-11-26)

不改任何既有公开签名、默认值或科学计算；新增记录层与只读门面。完整行为见 [ANALYSIS_HISTORY.md](ANALYSIS_HISTORY.md)。

| 新增 | 签名 | 决策 |
| --- | --- | --- |
| `history.get_history` | `get_history(data)` | 接受 AnnData/ScTidyObject，返回 DataFrame（列 `step, function, module, input, output, params, defaults, versions, timestamp`），params/defaults/versions 解析为 dict，output 解码为摘要值；function 保留实际调用名（facade 为 `ScTidyObject.<Method>`）；其他类型 TypeError |
| `history.session_history` / `clear_session_history` | 无参数 | 进程内有界（1000）会话日志，含只返回表格的调用；clear 同时重置 step 计数 |
| `history.set_history_recording` | `set_history_recording(enabled)` | 只接受 bool（否则 TypeError），返回旧值；进程级开关（对所有线程生效，非线程级），默认开启；关闭时对象与会话日志均不写 |
| `history.methods_text` | `methods_text(data=None, *, session=False)` | `data` 与 `session=True` 必须且只能给一个（ValueError）；`session` 非 bool TypeError；返回确定性英文 str，不含时间戳 |
| `ScTidyObject.History` / `MethodsText` | `(self)` | 分别等同 `get_history(obj)` / `methods_text(obj)`；不加 `single_threaded`，自身不记录 |

- 记录点：`_threads.single_threaded` 的包装器，仅最外层成功调用（独立的线程局部深度计数）；线程限制语义、`functools.wraps`、签名与 `skip_file_prefixes` 行为不变。facade 按 `ScTidyObject.<Method>` 记一次，失败调用不记。
- 写入：返回的独立对象（含返回 dict 的对象值）；仅 `inplace=True` 时写输入；非 inplace 调用不修改输入（即使返回输入本身），记录 copy-on-write 替换，共享 `uns` 时先分离。这是公开函数对返回对象的唯一附加写入，不改 DataFrame（含 `attrs`）。
- 存储：`uns['sctidy']['history']`，键 `'0001'`…，值只含 str/int；`output`、`params`、`defaults`、`versions` 均为 JSON 字符串（sort_keys，上限 4000 字符），因此普通 anndata `write_h5ad`/`read_h5ad` 无损往返（`step` 读回可能为 NumPy 整数），无需 ScTidy 专用保存/读取函数；早期非 JSON 的 output 读取时按同一值解码。仅含 history 的记录不视为 registration。
- params 只存与签名默认值不同的显式参数；`defaults` 存其余默认值为标量或短标量容器的参数的实际取值（含显式传入等于默认的值），均按 [ANALYSIS_HISTORY.md](ANALYSIS_HISTORY.md#what-is-recorded) 的规则摘要，从不保存数据；JSON 上限 4000 字符。versions 由 `importlib.metadata` 读取所记录函数模块导入的后端，不额外导入。
- Methods 文本：facade 调用按其委托的公开模块函数命名（从 facade 源码的 lazy import 与调用解析，不手写映射；如 `NormalizeData` → `normalize_log1p`）。每个模板在 `_methods_registry.KEY_PARAMETERS` 声明关键参数，始终写出实际取值（显式值优先，否则记录的默认值；`None` 默认不写），再写其他显式方法学参数。存储/IO/执行参数（`source`、`layer`、`key_added`、`overwrite`、`inplace`、`copy`、`set_x`、输出路径/目录、`verbose`/`show`/`progress`、存储 key、线程与内存上限等）由 `_methods_registry.PLUMBING_NAMES`/`PLUMBING_SUFFIXES` 统一定义，不写入文本但保留在 history。
- Methods 文献只取仓库内文件已有的条目，并在 `_methods_registry.REFERENCES` 记录来源文件；无仓库内文献的方法只写名称不引用，不生成 DOI。
- 历史 h5ad 或同一调用两次运行的对象不再逐字节相等（时间戳、facade 与函数名）。比较两次运行对象的测试（`tests/test_common_api_semantics.py`、`tests/test_qc_composition.py`、`tests/test_seurat_h5ad_roundtrip.py`）在比较时去掉 history（或公开读取器新增的 `read_sc_object` 步骤），另断言记录的函数名，不放宽其他字段。
- `docs/PYTHON_R_API_INVENTORY.md` 与 `docs/api_manifest.json` 已由 `scripts/source_inventory.py` 重新生成（含验收修复新增的私有模块函数 `_methods_registry.is_plumbing`，公开签名无变化）；下方逐模块 AST 参数清单本批未重新生成。

## Version unification U1 (2026-11-26)

基线 = legacy R 环境：R 4.4.3 / Seurat 5.4.0 / Bioconductor 3.20。只存在于 Seurat 6 的移植保留在仓库本地、不打包的 `internal/seurat6/`，直至 Seurat 6 更新（2026-11-28 更新：基线改为 R 4.6.2 / Seurat 6.0.1，这些移植已加回 `sctidy/`，暂存目录 `internal/seurat6/` 删除，备份 `backups/pre-delete-internal-seurat6-20261128/`）。本批不改留在 `sctidy/` 中代码的任何数值结果；pre-U1 文件备份在 `validation/backup-unify1-20261126/`。

| 项 | 决定 |
| --- | --- |
| Seurat-6-only 移植 | `sc_sample_density`、`_scslide_core`、`_kernel_pls`、`trajectory_differential_expression`、`_glmgampoi_122`、`sc_annotated_heatmap`、`_destiny_diffmap` 及 `dimensionality.run_diffusion_map` 移出包（含测试、fixture、文档、许可）；`_r_random`、`_r_hclust`、`_rplot_scales` 保留（其他模块使用），R RNG 测试移至 `tests/test_r_random.py` |
| 研究 GAM | Poisson / joint-smooth 研究拟合器移至 `internal/research-gam/`；包内只保留 Gaussian 单 `cs` smooth（`_gam_cs`） |
| 历史快照 | scDblFinder development-v3 模拟、velocity 后端快照及其测试、ordered-validation `load_validation`、空间 SCT 源码字节比对、`_legacy_source`、py_scripts 平面加载器测试移至 `internal/legacy/` |
| 无用私有名 | 删除 `_GRAPH_OPTIONS`、`_cal_ncenter`、`_GSEA_COLUMNS`、`_gam_cs` 的 `eigen` 别名 |
| `fastq_resources.resolve_fastq_resources` | 删除 `samtools_threads` / `samtools_memory_mb` 参数与返回字段，传入即 `TypeError` |
| 依赖声明 | 删除 `cellphonedb` extra（及其在 `all` 中的引用）与 `requirements/cellphonedb.txt`；删除 `mssm==1.2.5` 固定 |
| GO 快照构建 | 私有 `gene_annotation_db._build_go_annotation_db` 移至开发脚本 `scripts/build_go_annotation_db.py`（函数体不变，不进 wheel） |
| `get_metadata` / `get_features` / `get_embedding` | 删除 `format` 参数（传入即 `TypeError`）；`fetch_data` / `summarize_composition` 仍只接受 `format='pandas'`，`'tibble'` 迁移提示删除 |
| `auc_mtx` 键、`celltype` 旧 schema | 保留：原 R 脚本（`plot_pyscenic_auc_ggplot.R`、`analyze_pyscenic_modules.R`、`integrate_pyscenic_evidence.R`）同样接受，可能来自外部 R 结果，而非仅旧 ScTidy 输出 |
| scDblFinder 记录版本 | `_scdblfinder.VERSION` = `'scDblFinder-1.28.0-port'`（2026-11-27 起；此前 `'scDblFinder-1.20.2-port'`，更早 `'sctidy-style-3.0-development'`）；写入 `uns['sctidy']['scdblfinder']['algorithm_version']`，`remove_doublets` 按该值识别自身记录，U1 前或 1.20.2 port 打分的对象需重新打分 |
| SoupX oracle | 改用 legacy Rscript 与 legacy R 库中的 SoupX 1.6.2 |

## Version unification U2 (2026-11-26)

同一算法/辅助函数只保留一份已验证实现；pre-U2 文件备份在 `validation/backup-unify2-20261126/`，逐调用点旧/新对拍脚本与结果在 `validation/unify2-tools/`（`probe_families.py`、`probe_dist_vs_r.py`）。

| 项 | 规范实现 | 改接的调用点 / 保留的独立实现 |
| --- | --- | --- |
| Benjamini–Hochberg | 新私有模块 `_r_stats.p_adjust(p, method, n=None)` / `p_adjust_bh`：R `p.adjust` 形式（NA 保留，默认 n = 非 NA 个数，可显式 `n=`，`n <= 1` 原样返回，`n` 小于非 NA 个数报错），全部 8 种方法；BY 用 `_r_stats.r_sum` | `fgsea_gsea`（原 `_p_adjust` 与 `_ld_sum`）、`expression_violin._r_bh`、`sc_cell_calling._bh`（调用族均为已检验的 Monte Carlo p 值，无 NaN）、`sc_ambient_rna._bh`（任一 NaN 使整族为 NaN 的旧行为在调用点保留）、`monocle2_differential._bh` 及其使用者 `monocle2_smooth` / `monocle2_models` / `monocle3_models` / `monocle3_graph_test`（p 值均来自 `chi2.sf` 或已过滤为有限值）；与旧实现差 ≤ 2.2e-16。保留：`spatial_analysis._bh_full`（有意以全族长度为 n）；qvalue 包的 `p*m/i` 运算顺序与 pi0 由私有模块 `_qvalue`（qvalue 2.46 复刻，2026-11-27 取代 `fgsea_gsea._qvalue`）承担；scipy `false_discovery_control` / statsmodels `multipletests` / gseapy 的库调用不是手写副本，未改 |
| R `quantile(type = 7)` | `_r_stats.r_quantile7(values, probs)`（向量化，原 `sc_cell_cycle._r_quantile7`；空输入不处理） | `sc_cell_cycle`、`expression_violin`、`sc_aucell_thresholds`、`sc_nichenet`（空输入 → NaN 在调用点保留）；差 0 |
| R `mean` | `_r_stats.r_mean`：长双精度顺序求和 / n，结果有限时再做一次残差修正（summary.c）；空输入 → NaN | `sc_qc_filter`、`gene_score_correlation`、`sc_dotplot`、`_seurat_louvain`（空或含非有限值 → NaN 在调用点保留），以及原先非 R 精确的 `sc_aucell_thresholds._mean`（长双精度两两求和、无有限性判断）与 `sc_nichenet._r_mean`（float64 两两求和）。保留：`sc_dotplot._r_sum`（返回扩展精度标量供后续长双精度运算）、`sc_regulon_specificity._mean` 与 `sc_expression_comparison._mean`（为防溢出先缩放，不是 R `mean` 复刻） |
| R `dist` 的 NA 规则 | `_r_hclust.r_dist(..., allow_na=False)`；`allow_na=True` 时 euclidean / maximum / manhattan / minkowski 按 R distance.c：逐对跳过 NA 列，和按 `count/ncol` 缩放（maximum 不缩放），无可用列 → NA → 报错 | `sc_regulon_pseudotime._r_dist`（原 scipy `pdist` + 自写 NA 缩放）改用 `r_dist(..., allow_na=True)`；非有限 bin 视作 NA、无共同有限 bin 报原错误信息；scipy `linkage` + 自定义叶序不变，`monocle2_heatmap` 聚类不变。新距离在含 NA/并列的随机矩阵上与 R 4.4.3 `dist` 逐位一致（旧实现差 ≤ 1.8e-15，并列时 linkage 偶有不同） |
| 相同小辅助函数 | `sc_qc_filter._r_levels`；`_api_utils.nonempty_strings`（原 `expression_violin._label_list` 与 `monocle2_plotting._strings`，逐字相同）；`tidy_table._metadata_columns`（`single_cell._columns` 改为其再导出） | 保留：`sc_trajectory_input._r_levels`（R split/table 语义）、`_positive_int` / `_integer` 等校验器变体 |
| `single_cell._table` | 删除仅剩 `'pandas'` 取值的私有 `format` 参数 | `fetch_data` / `summarize_composition` 仍只接受 `format='pandas'`，由 `_check_format` 在列校验之后检查，错误信息不变 |
| GAM R 参考 | 用 env1119 R 4.4.3 / mgcv 1.9-4（`Rscript --vanilla`），以原输入和原设置重新生成并原地写入：`tests/data/gam_cs_native_r_reference.json`（存档导出器 `reproduce_native_reml.py` 原样运行，版本头由 R 写出），`tests/fixtures/gam/run-20261112-k-range/oracle/reference.csv` 与 `.../run-20261112-weighted-isolation/reference.csv`（存档 `reference.R` 直接输出）。旧/新差：native fit ≤ 5.2e-9、EDF ≤ 9.1e-8、λ 相对 ≤ 4.9e-8；weighted fit ≤ 1.0e-8、λ 相对 ≤ 7.7e-7；k-range fit ≤ 9.9e-3（相对 ≤ 6.3e-5，k = 99 uneven 例）、λ 相对 ≤ 5.4e-5；mp 与收敛全同；测试容差不变 | 后续 U3 已用 `tests/fixtures/gam/exporters/export_gam_references.py` + `gam_cs_refit.R`（输入以原始 float64 二进制传给 R）在同一 R 4.4.3 / mgcv 1.9-4 上重生成 `gam_contract_matrix.json`、`gam_cs_r_reference.json`、`gam_cs_k25_r_reference.json`、`gam_cs_k20_fixed_penalty_r_reference.json`、`gam_high_k_r_reference.json`（`gam_cs_r_reference.json` 此前为 R 4.5.3 / mgcv 1.9-5 研究库拟合，其余四个为 R 4.5.3 / mgcv 1.9-4）；U4 以同一二进制传入路径（`regen_k_range_reference.py`）重生成 k-range `reference.csv`，消除 `read.csv` 对 8 个 uneven_1 例 x 的 1 ulp 解析偏差。未重捕：`gam_*_reduction_r_reference.npz`、`gam_long_ddot_r_reference.npz`、`run-20261111-contract/*-dsymv-step*.npz` 是 OpenBLAS 0.3.33 运算捕获而非 mgcv 输出，重捕会改变逐位目标，属科学决策 |

## Naming batch 4 (2026-11-30)

全包公开参数名统一。只改参数名：默认值、取值范围、校验、数值结果与随机流不变；不保留旧名别名，旧关键字直接 `TypeError`。已写入 `uns`/`attrs`/history 的记录键、DataFrame 输出列、计划/资源返回字段、CLI 标志、私有 helper 参数与 `benchmarks/` 冻结快照均不改。本节取代上文对种子、线程、`num_dim`、`library_key` 的 U 状态说明（这些名称在公开签名中已不存在）。

**规则**

| 角色 | 规范名 | 说明 |
| --- | --- | --- |
| 随机种子 | `random_seed` | 与 API batch 2 一致；后端自身的另一种子保留带前缀的独立参数（`run_fgsea_gsea` 的 enrichit 引擎种子 → `enrichit_seed`）。 |
| 并行度 | `n_jobs` | 与 scikit-learn/Scanpy 一致；原 `cores`/`threads`/`num_workers`。厂商 CLI 标志（`--localcores`、`--threads-num`）不变；返回的 `resources['cores']` 与计划/记录字段 `cores` 已于 2026-12-01 改为 `n_jobs`（见下「记录键 `cores` → `n_jobs`」）。 |
| 显著性阈值 | `p_value_cutoff`、`adjusted_p_value_cutoff`、`q_value_cutoff`、`fdr_cutoff` | 以统计量全名 + `_cutoff` 命名；带作用对象的保留前缀（`partition_q_value_cutoff`、`rho_fdr_cutoff`、`marker_fdr_cutoff`、`motif_similarity_fdr_cutoff`）。`threshold`、`logfc_threshold` 等非 p/q/FDR 阈值不在本批。 |
| 计数 | `n_<名词复数>`；迭代上限 `max_iter` | 与 `n_neighbors`、`n_comps`、`n_top_genes` 一致。 |
| obs / 表格列名 | `*_column` | 与 `sample_column`、`batch_column`、`gene_column` 一致。AnnData 槽位键（`obsm`/`obsp`/`uns` 的键，如 `coordinate_key`、`neighbors_key`、`key_added`）保持 `*_key`。 |
| 基因符号列 / 基因集 | `gene_symbol_column`、`gene_set` | NicheNet `run_nichenet` 的 `geneset` 是 `'DE'/'up'/'down'` 方向模式而非基因集合，改为 `regulation`（与 bulk limma 输出列 `regulation` 的 `up`/`down` 取值一致；取值 `'DE'`/`'up'`/`'down'` 及默认 `'DE'` 不变）；`predict_ligand_activities`/`get_weighted_ligand_target_links` 的 `geneset` 是基因集合，改为 `gene_set`。 |

**更名表（公开函数与 `ScTidyObject` 方法）**

| 旧名 | 新名 | 函数 |
| --- | --- | --- |
| `seed_use` | `random_seed` | `run_sctransform`、`ScTidyObject.SCTransform` |
| `seed`（enrichit 引擎种子） | `enrichit_seed` | `run_fgsea_gsea` |
| `cores` | `n_jobs` | `resolve_fastq_resources`、`plan_cellranger_workflow`、`run_cellranger_workflow`、`fastq_to_object`、`plan_starsolo_workflow`、`run_starsolo`、`plan_visium_workflow`、`plan_visium_hd_workflow`（及转发它们的 run 入口） |
| `threads` | `n_jobs` | `run_gsva`、`run_preranked_gsea`、`run_cellphonedb_statistical`、`plan_stereoseq_workflow` |
| `num_workers` | `n_jobs` | `run_pyscenic_grn`、`run_pyscenic_aucell`、`run_pyscenic_cistarget` |
| `pvalue_cutoff` | `p_value_cutoff` | `run_fgsea_gsea`、`annotate_pyscenic_regulons_go_kegg` |
| `pvalue` | `p_value_cutoff` | `run_cellphonedb_statistical` |
| `qvalue_cutoff` / `qvalue_threshold` / `q_value_threshold` / `qval_thresh` | `q_value_cutoff` | `annotate_pyscenic_regulons_go_kegg` / `learn_monocle3_graph` / `run_monocle2_model_tests` / `compute_monocle3_partitions` |
| `partition_qval` | `partition_q_value_cutoff` | `monocle3_cluster_cells`、`monocle3_find_gene_modules` |
| `padj_cutoff` / `p_val_adj_threshold` | `adjusted_p_value_cutoff`（2026-12-01 起也作用于两者写入的 `parameters`/`attrs` 记录键） | `compare_marker_sets` / `find_all_markers`、`filter_all_markers` |
| `fdr` / `max_fdr` | `fdr_cutoff` | `select_droplet_cells` / `analyze_pyscenic_pseudotime_by_cell` |
| `rho_max_fdr`、`marker_fdr` | `rho_fdr_cutoff`、`marker_fdr_cutoff` | `auto_estimate_ambient_contamination` |
| `motif_similarity_fdr` | `motif_similarity_fdr_cutoff` | `run_pyscenic_cistarget` |
| `npcs`、`ncells`、`nboot`、`nfolds`、`ndist`、`nstart` | `n_pcs`、`n_cells`、`n_boot`、`n_folds`、`n_dist`、`n_start` | anchor transfer、`run_sctransform`、`infer_cellchat_communication`、`select_pyscenic_elastic_net`、`run_fastmnn`、`build_niche_assay` |
| `ncenter` | `n_centers` | `ddrtree` |
| `nclust` / `num_clusters` / `harmony_nclust` | `n_clusters` / `n_clusters` / `harmony_n_clusters` | `run_harmony` / monocle2 聚类与热图 / `rerun_subclustering` |
| `num_dim` | `n_dims` | monocle2/monocle3 降维与预处理 |
| `niters` / `num_iter` / `n_iterations` | `n_iter` | `call_droplet_cells` / `monocle3_cluster_cells` / `run_scdblfinder` |
| `maxiter` / `iter_max` | `max_iter` | `run_mfuzz` / `build_niche_assay` |
| `nmads` | `n_mads` | QC 预览/过滤/标记、`split_by_ident` |
| `num_paths` | `n_paths` | `order_monocle2_ica_cells` |
| `permutation_num` / `iterations` | `n_permutations` | `run_preranked_gsea` / `run_cellphonedb_statistical` |
| `batch_key`、`capture_key`、`cluster_key`、`clusters_column`、`condition_key`、`donor_key`、`label_key`、`library_key`、`pair_key`、`sample_key` | 对应 `*_column`（`clusters_column` → `cluster_column`） | `select_highly_variable`、ambient RNA、`run_scdblfinder`、monocle2 样本检验、reference mapping、spatial SCT、样本设计/差异丰度 |
| `symbol_column` | `gene_symbol_column` | `add_enrichment_gene_symbols`、`check_sc_input` |
| `geneset` | `gene_set` / `regulation` | 见上 |

**保留的名称**：`alpha`（DESeq2 显著性水平、glmnet 混合参数、绘图透明度，三处语义不同，均为原软件术语）；`n_comps`/`n_components`/`n_dims` 不互并（输出维数、使用维数、后端潜变量维数不同）；`output_key`/`result_key`/`key_added` 与 AnnData 槽位 `*_key`；R 参数名在说明文字中按 R 原名引用；`_methods_registry.KEY_PARAMETERS` 已同步为新名。

`docs/PYTHON_R_API_INVENTORY.md` 与 `docs/api_manifest.json` 已由 `scripts/source_inventory.py` 重新生成；下方逐模块清单中更名参数标为 [R]（该清单不含 `monocle2_ext_sample`、`sc_fastmnn`、`sc_sctransform`、`spatial_niche` 四个较晚新增的模块）。

## Naming batch 5 (2026-11-30)

延续 batch 4：不保留旧名别名，旧关键字直接 `TypeError`；默认值、取值范围与数值结果不变（`max_dense_bytes` 的单位换算见下）。本节取代上文 NicheNet 节对 `lfc_cutoff` 的 K 标注与“候选”表中 `max_dense_gb` 的条目。

**参数更名**

| 旧名 | 新名 | 函数 |
| --- | --- | --- |
| `lfc_cutoff` | `log2_fc_cutoff` | `run_nichenet`、`ScTidyObject.RunNicheNet` |
| `logfc_threshold` | `log2_fc_cutoff` | `run_trajectory_de`（仅此函数；`find_all_markers`/`find_conserved_markers` 的 `logfc_threshold` 随 `base` 参数取对数底，与 Seurat 同名，保留） |
| `fold_change_threshold` | `fold_change_cutoff` | `compare_monocle2_groups`、`compare_monocle2_states`、`identify_monocle2_branch_genes`、`prepare_monocle2_branch_volcano` |
| `tune_thresh` | `tune_threshold` | `run_singler` |
| `min_size`/`max_size`、`min_gs_size`/`max_gs_size` | `min_gene_set_size`/`max_gene_set_size` | `fgsea_multilevel`、`run_fgsea_gsea`、`run_gsva`、`enrich_gene_sets`、`run_preranked_gsea`、`annotate_pyscenic_regulons`（与已有 `run_overrepresentation_analysis` 一致） |
| `minimum_cells_per_group` | `min_cells_per_group` | `infer_cellchat_communication` |
| `normalization` / `norm_method` | `normalization_method` | `summarize_state_expression`、`summarize_celltype_state_expression`、`generate_sample_object` / `prepare_monocle2_expression`、`run_monocle2_trajectory`、`monocle3_preprocess_cds`、`monocle3_aggregate_gene_expression`（与已有 `find_transfer_anchors`、`run_seurat_integration` 一致） |
| `top_n_genes` | `top_n` | `run_overrepresentation_analysis` |
| `num` | `n_grid_points` | `calculate_monocle2_abcs`、`calculate_monocle2_ilrs`、`prepare_monocle2_pseudotime_heatmap`、`prepare_monocle2_branched_heatmap` |
| `resolution_parameter` | `resolution` | `cluster_monocle2_cells` |
| `max_dense_gb=1.0` | `max_dense_bytes=1_000_000_000` | `scale_data`、`ScTidyObject.ScaleData`、`rerun_subclustering`（比较 `dense_bytes > max_dense_bytes`，与原 `1.0 * 1e9` 等价） |
| `max_dense_elements=100000000` | `max_dense_bytes=800_000_000` | `run_rctd`（按 8 字节/float64 元素换算，与原元素上限等价） |

已写入的记录键随公开参数改名（2026-12-01，见下「记录键」）；此前的例外（2026-12-01，见下「记录键」）：`compare_marker_sets` 的 `parameters['padj_cutoff']` → `adjusted_p_value_cutoff`、`filter_all_markers` 的 attrs 键 `p_val_adj_threshold` → `adjusted_p_value_cutoff`、`gsea_plotting` 曲线 attrs 键 `pvalue`/`p_adjust` → `p_value`/`adjusted_p_value`；后端调用关键字（gseapy `min_size`、enrichit `min_gs_size` 等）不变。

**Monocle 显著性阈值参数**：`run_monocle2_model_tests` 的 `q_value_cutoff` → `fdr_cutoff`（作用于 BH 值）；`learn_monocle3_graph`、`ScTidyObject.LearnMonocle3Graph` 的 `q_value_cutoff` → `adjusted_p_value_cutoff`（2026-12-01 闭环链接检验由 BH 改为与 R `connect_tips`/`compute_partitions` 一致的 Holm，见下）；`compute_monocle3_partitions` 的 `q_value_cutoff` → `adjusted_p_value_cutoff`，`cluster_monocle3_cells`、`find_monocle3_gene_modules`、`ScTidyObject.ClusterCells` 的 `partition_q_value_cutoff` → `partition_adjusted_p_value_cutoff`（作用于 Holm 值）。记录字段 `qval_thresh`、`partition_qval` 已改为 `adjusted_p_value_cutoff`、`partition_adjusted_p_value_cutoff`（见下「记录键」）。

**learn_monocle3_graph 闭环检验与 R 对齐（2026-12-01，用户批准）**：R 1.4.26/1.4.27 `learn_graph` → `connect_tips` → `compute_partitions` 对 K×K 链接 p 值矩阵做 `stats::p.adjust` 默认 Holm。ScTidy 原用 BH，现改为 Holm；矩阵只含有细胞的主节点（R factor levels），无细胞节点不参与检验与闭环；近邻数上限改为 R 的 `min(k, n_cells - 2)`（原 `max(5, min(k, n_cells - 1))`）。R 的阈值在 `connect_tips` 固定为 0.05，ScTidy 以 `adjusted_p_value_cutoff`（默认 0.05）暴露。保留并记录的偏离：细胞归属用最终主节点（R 用初始 kmeans 标签，其 medoid 在优化中会移动）；近邻为精确欧氏（R 依 `nn_control`）；零方差/NaN 链接记 p = 1（R 记 0，即视为显著）。`tests/test_monocle3_r_oracle.py::test_loop_closure_link_matrix_matches_compute_partitions` 对 R `compute_partitions` 校验 Holm 矩阵（rtol 1e-10）。

**记录键（用户批准）**：Harmony 记录 `nclust`/`effective_nclust` → `n_clusters`/`effective_n_clusters`（值不变，未指定时 `n_clusters='backend_default'`）。

**记录键与公开参数同名（2026-12-01，用户批准）**：参数/来源记录中照抄旧公开参数名的键改为现公开名，值不变，不保留旧键：`ncenter`→`n_centers`（DDRTree）；`sample_key`→`sample_column`（差异表达、pseudobulk、样本分析、monocle2 样本扩展）；`condition_key`→`condition_column`；`donor_key`/`label_key`→`donor_column`/`label_column`；`pair_key`→`pair_column`；`capture_key`/`cluster_key`→`capture_column`/`cluster_column`（SoupX 记录）；`clusters_column`→`cluster_column`、`n_iterations`→`n_iter`（scDblFinder config）；`library_key`→`library_column`（sctransform 元数据）；`fold_change_threshold`→`fold_change_cutoff`（monocle2 差异/BEAM/火山图）；`num_paths`→`n_paths`；`num_dim`→`n_dims`（monocle3 UMAP）；`norm_method`/`normalization`→`normalization_method`（monocle2/monocle3、表达比较、sample object）；`qval_thresh`/`partition_qval`→`adjusted_p_value_cutoff`/`partition_adjusted_p_value_cutoff`（monocle3 Holm 阈值）；`summarize_celltype_qc` attrs `sample_key`/`celltype_key`→`sample_column`/`cell_type_column`；NicheNet `lfc_cutoff`/`geneset`→`log2_fc_cutoff`/`regulation`；`npcs`→`n_pcs`（anchor transfer）；`niters`→`n_iter`（cell calling）；CellPhoneDB `iterations`/`pvalue`→`n_permutations`/`p_value_cutoff`；spatial niche `nstart`/`iter_max`→`n_start`/`max_iter`；`nfolds`→`n_folds`；`num_workers`→`n_jobs`；`max_fdr`→`fdr_cutoff`；`minimum_cells_per_group`→`min_cells_per_group`（CellChat）。照抄后端字段的键保留：CellChat `nboot`/`Kh`、seurat_umap `seed_use`、Scanpy `uns['hvg']` 的 `batch_key`、mfuzz `maxiter`、qc `nmads`、fastmnn `ndist`、singler `tune_thresh`、sctransform `ncells`、leiden `n_iterations`。私有函数参数与后端调用关键字（如 `r_kmeans(nstart=, iter_max=)`）不变。`tests/test_api_parameter_names.py::test_no_retired_record_keys` 检查。

**DataFrame 函数第一批（2026-12-01，用户批准）**：`sctidy.verbs` 新增值函数 `case_when`、`recode`、`coalesce`、`str_c`、`n` 与表格函数 `slice_head`、`slice_sample`、`distinct`、`rename`、`join`（函数形式接受 ScTidyObject/AnnData/DataFrame，`ScTidyObject` 同名方法）；`filter`/`subset` 新增 `drop_levels=False`，`arrange` 新增 `na_position='last'`，`mutate`/`summarise` 新增 `by=None`。原有参数默认值与行为不变；`mutate` 另对调用方传入的数组/Series 做拷贝（object 单元深拷贝，与原 `mutate_columns` 一致）。`tidy_table` 的 `rename_columns`、`mutate_columns`、`arrange_rows`、`distinct_rows` 删除，不保留别名（对照见上「已删除函数」表）。纯 pandas 实现移至私有 `_tidy_frame.py`，公开名只在 `verbs`。有意偏离 dplyr 之处：`slice_head(order_by=)` 合并 `slice_max`/`slice_min`（`with_ties = FALSE`）；`join` 默认 `relationship='many-to-one'` 并检查，NA 键不匹配，键类型须一致，非键同名列须给 `suffix`；`recode` 检查不存在的键；`case_when`/`coalesce` 混合值类型报错，字符串结果为 categorical（levels 按 case 顺序）；`slice_sample` 用 `random_seed`（NumPy `default_rng`）。

**DataFrame 函数第二批（2026-12-01，用户要求执行）**：`sctidy.verbs` 新增 `bind_rows`、`pivot_longer`、`pivot_wider`，只接受 DataFrame（对象报 `TypeError` 并提示 `obj.meta`/`fetch`），无 `ScTidyObject` 方法。参数名沿用 tidyr 的 `names_to`/`values_to`/`names_from`/`values_from`/`values_fill`/`names_sep`；`.id` → `id_column`，`id_cols` → `id_columns`，`values_drop_na` → `drop_na`，新增 `index_to`（保留原行名）与 `ignore_index`。有意偏离 dplyr/tidyr 之处：`bind_rows` 列值类型不一致时报错（不转为 object/character），行名须唯一（否则报错并提示 `ignore_index=True`），有序 categorical 的 levels 不同时报错；`pivot_longer` 结果为 `RangeIndex`，`names_to` 为 categorical；`pivot_wider` 中 categorical `names_from` 的新列按 levels 顺序（仅出现的 level，相当于 tidyr `names_sort = TRUE`），多个 `names_from` 列按逐列嵌套顺序（tidyr 为组合首次出现顺序），重复组合直接报错（tidyr 为警告并生成 list 列），`names_from` 含缺失值报错，`values_fill` 类型须与列一致，填充后无 NA 的整数列保持 `int64`。

**DataFrame 函数第三批（2026-12-01，用户要求执行）**：`sctidy.verbs` 新增 `separate`、`unite`（函数形式接受 ScTidyObject/AnnData/DataFrame，`ScTidyObject` 同名方法，作用于 obs）。`separate` 按 tidyr `separate_wider_delim` 设计：`sep` 按字面匹配（不是正则；tidyr 旧 `separate` 默认正则 `[^[:alnum:]]+`），`too_few`/`too_many` 取值与默认（`'error'`）同 tidyr，`names` → `into`（`None` 跳过一段），`cols_remove` → `remove`；categorical 列拆出 categorical（levels 按原 levels 顺序），`remove=False` 时新列紧跟原列（tidyr 把原列放最后）。`unite` 参数 `col` → `column`、`na.rm` → `skip_na`；有意偏离 tidyr：缺失值默认得 NA（tidyr 写成字符串 `"NA"`），`skip_na=True` 时全缺失得 NA（tidyr 得 `""`）；新列名与非被合并的已有列重名时报错。对象上移除已注册 idents 列报错。

**记录键 `threads` → `n_jobs`（2026-12-01，用户批准）**：`plan_stereoseq_workflow` 计划字段 `threads`（`execute_stereoseq_workflow` 重放校验同步）、`run_cellphonedb_statistical` 的 `provenance['threads']`、`reduce_monocle2_dimension` 与 `order_monocle2_ica_cells` 诊断中的 `threads=1` 统一为 `n_jobs`；值不变。厂商 CLI 标志（SAW `--threads-num`）、后端调用关键字（gseapy `threads=`、`_cellphonedb_native.call(threads=)`）、`_vendor_env.vendor_env(threads=)` 与 STARsolo 计划字段 `index_threads`（samtools `-@` 额外线程数）不变。

**记录键 `cores` → `n_jobs`（2026-12-01，用户批准）**：`resolve_fastq_resources` 返回字典的 `cores`、Cell Ranger（`plan_cellranger_workflow`）、STARsolo（`plan_starsolo_workflow`/`run_starsolo`）与 Space Ranger（`plan_visium_workflow`、`plan_visium_hd_workflow`）计划字段 `cores`、`fastq_to_object` 写入的 `uns['sctidy']['fastq_workflow']['cores']`（Cell Ranger 与 STARsolo）统一为 `n_jobs`；值不变，计划重放校验（Cell Ranger 规范重建、Space Ranger/SAW 的 `_resources_match`）同步读 `n_jobs`。`available_cpus` 与厂商 CLI 标志（`--localcores`、`--runThreadN`、`--threads-num`）不变。不保留别名：此前保存的含 `cores` 的计划或 h5ad 记录不能直接重放，需重新生成计划。`execute_cellranger_workflow`、`execute_visium_workflow` 与 `execute_stereoseq_workflow` 在 `run=True` 时若发现计划或 `resources` 中仍有 `cores`/`threads`，报 `ValueError` 并指明应调用的 plan 函数（代替原来的 `KeyError: 'n_jobs'`）。

**输出列统一（ScTidy 原生表）**。统计列统一为：原始 p 值 `p_value`；恒为 BH 的校正值 `fdr`；校正方法随方法/参数变化时 `adjusted_p_value`（不冒称 FDR）；Storey q 值 `q_value`。Monocle 系列、limma 系列、pseudobulk DESeq2/edgeR QL，以及 2026-12-01（用户批准）起镜像 R 的 Seurat marker、clusterProfiler 与 fgsea 表均按此改名（见下）；效应列 2026-12-01（用户批准 A 类）起在公开边界改为 snake_case（见下「A 类效应列」）；`t`、`stat`、`F`、`LR`、`pct_1`、`pct_2`、`log2err` 保持原名。仍保留 R 名的只有 R 原文警告/信息文本（如 `qvalue::qvalue()` 失败信息）。（`gsea_plotting` 曲线 attrs 键 `pvalue`/`p_adjust` → `p_value`/`adjusted_p_value`、`compare_marker_sets` 参数记录键 `padj_cutoff` → `adjusted_p_value_cutoff`、`filter_all_markers` attrs 键 `p_val_adj_threshold` → `adjusted_p_value_cutoff` 已于 2026-12-01 改名，见批次 5「记录键」。）R 导出的旧列名不作别名：`find_all_markers` 下游入口（`filter_all_markers`、`compare_marker_sets`、`run_overrepresentation_analysis`、`process_table_to_ic`、`prepare_preranked_gsea_curve`）遇到 `p_val`/`p_val_adj`/`pvalue`/`p.adjust`/`p_adjust`/`qvalue` 报错并给出新列名。

| 函数 | 旧列 → 新列 |
| --- | --- |
| `enrich_gene_sets` | `pvalue`、`padj` → `p_value`、`fdr` |
| `annotate_pyscenic_regulons` | `pvalue`、`padj` → `p_value`、`fdr` |
| `spatial_autocorrelation` | `n`、`moran_I`、`pvalue`、`pvalue_adj` → `n_obs`、`morans_I`、`p_value`、`fdr` |
| `compare_score_conditions`（GSVA） | `p_adj` → `fdr`（`effect` 是分数差而非 logFC，保留） |
| `compare_gsva_groups` | `Direction`（UP/DN）+ `Significant` → `regulation`（`up`/`down`/`not_significant`，与 `bulk_limma` 一致） |
| `trajectory_sample_statistics` | `q_value` → `fdr` |
| `feature_cv` | `n_observations` → `n_obs` |
| `summarize_celltype_qc` | `celltype` → `cell_type`（attrs 键 `sample_key`/`celltype_key` 于 2026-12-01 改为 `sample_column`/`cell_type_column`） |
| `run_monocle2_sample_pseudotime_test` | `sample` → `sample_id` |
| `compare_marker_sets` 输入 | `group, feature, padj, fraction_in, fraction_out, log2fc` → `cluster, gene_id, adjusted_p_value, pct_1, pct_2, avg_log2FC`（`find_all_markers(method='seurat')` 输出可直接传入；支持表原因 `padj_not_below_cutoff` → `adjusted_p_value_not_below_cutoff`） |
| `find_all_markers`（seurat/scanpy）、`filter_all_markers` | `p_val`、`p_val_adj` → `p_value`、`adjusted_p_value`（seurat 为 Bonferroni，scanpy 为 BH） |
| `find_conserved_markers` | `L_p_val`、`L_p_val_adj`、`max_pval`、`minimump_p_val` → `L_p_value`、`L_adjusted_p_value`、`max_p_value`、`minimump_p_value` |
| `run_overrepresentation_analysis`、`annotate_pyscenic_regulons_go_kegg`、`run_fgsea_gsea`（clusterProfiler `GSEA`） | `pvalue`、`p_adjust`、`qvalue` → `p_value`、`adjusted_p_value`（方法随 `p_adjust_method`，默认 BH）、`q_value`；`run_overrepresentation_analysis` 默认 `adjusted_p_value_column='adjusted_p_value'` |
| `fgsea_multilevel` | `pval`、`padj` → `p_value`、`fdr`（fgsea 恒为 BH） |
| Monocle2 `run_monocle2_differential_gene_test`、`compare_monocle2_groups`/`_states`、`identify_monocle2_branch_genes`、`run_monocle2_branch_test`、BEAM 扩展、smooth 组间检验、`prepare_monocle2_branch_volcano` | `pval`、`qval` → `p_value`、`fdr`（BH；FAIL 行沿用 monocle 约定记 1）；`qval_all_branch_points` → `fdr_all_branch_points`；`plot_qval`、`neg_log10_qval` → `plot_fdr`、`neg_log10_fdr`（火山图 y 轴标签仍为 R 的 `-log10 q-value`） |
| `run_monocle2_model_tests`、`run_monocle3_graph_test`、`fit_monocle3_models` 系列 | `q_value` → `fdr`（BH） |
| `compute_monocle3_partitions` 的 `links` | `pvalue`、`qvalue` → `p_value`、`adjusted_p_value`（Holm，即 R `p.adjust` 默认方法） |
| limma 系列：`run_bulk_limma`、`run_bulk_limma_expression`、`run_bulk_limma_design`、`compare_gsva_groups`、`run_monocle2_sample_pseudotime_test` | `P_Value`、`adj_P_Val` → `p_value`、`fdr`（BH，topTable `adjust.method="BH"`）；`p_value_column` 取值 `'adj_P_Val'`/`'P_Value'` → `'fdr'`（默认）/`'p_value'`，火山图 y 轴/副标题随之显示 `fdr`/`p_value`；`standardize_column_names` 对外部表仍只做机械去点（`P.Value` → `P_Value`），不做语义改名 |
| `run_pseudobulk_de`、`run_pseudobulk_design_de`（`deseq2` 与 `edger_qlf`） | `pvalue`、`padj` → `p_value`、`fdr`（BH）；内置 DESeq2 移植的内部结果键仍为 R 名 `pvalue`/`padj`，仅在输出表映射 |
| `trajectory_differential_expression` | `p_Traj`、`adj_pval` → `p_value`、`fdr`（BH）；`_glmgampoi_122` 端口内部保留 R 名 |
| `expression_violin` 统计表 | `p_fdr` → `fdr`（BH）；图上标签文本仍为 R 的 `p_fdr = ...` |
| `sc_cell_calling`（DropletUtils `emptyDrops`） | `LogProb`、`PValue`、`FDR` → `log_prob`、`p_value`、`fdr`；`Total`/`Tested`/`Retained`/`Limited` 与参数键 `pvalue_floor` 不变 |
| `sc_cellchat` 的 `interactions` | `pvalue` → `p_value` |
| `sc_regulon_pseudotime` | `pt_pvalue` → `pt_p_value` |
| `spatial_neighborhood_enrichment` | `p_enrichment`、`p_depletion`、`q_enrichment`、`q_depletion` → `enrichment_p_value`、`depletion_p_value`、`enrichment_fdr`、`depletion_fdr` |
| `score_emt_ks` | `p_two`、`p_mes_epi_greater`、`p_epi_mes_greater` → `two_sided_p_value`、`mes_epi_greater_p_value`、`epi_mes_greater_p_value`；参数记录键 `p_cutoff` → `p_value_cutoff` |
| Monocle2 差异/BEAM attrs | `failed_qval`、`qval_source` → `failed_fdr`、`fdr_source` |
| `find_all_markers`（seurat/scanpy）、`find_conserved_markers` attrs | 校正方法记录键 `p_adjust` → `p_adjust_method`（值不变，如 `'bonferroni'`） |
| `auto_estimate_ambient_contamination`（SoupX cleanroom） | `markers.qval`、`evidence.min_cell_q` → `fdr`、`min_cell_fdr`（均为 BH）；cleanroom 端口内部保留 SPEC 名，只在公开返回处改名 |

**厂商包装原则（2026-12-01，用户批准）**：集成包/端口模块内部与 R oracle 比对保持厂商原名；只在公开函数返回边界用一个映射常量改为 ScTidy 统一名（先例 `sc_milo.RESULT_COLUMNS`、`sc_ambient_rna._PUBLIC_COLUMNS`）。oracle 测试把 ScTidy 名映射回厂商名再比较。改名按统计语义而非厂商字面名。

**推广到富集集成包（2026-12-01，用户批准 B 类：结构/描述列）**：

| 公开函数 | 映射常量 | 厂商名 → ScTidy 名 |
| --- | --- | --- |
| `run_overrepresentation_analysis`、`annotate_pyscenic_regulons_go_kegg` 的 `full_results` | `sctidy._ora_stats.PUBLIC_COLUMNS` | `ID`→`term_id`，`Description`→`term_description`，`GeneRatio`→`gene_ratio`，`BgRatio`→`bg_ratio`，`geneID`→`genes`，`Count`→`overlap`，`SetSize`→`gene_set_size`，`DESize`→`query_size`，`UniverseSize`→`background_size`，`ONTOLOGY`→`ontology` |
| `annotate_pyscenic_regulons_go_kegg` 的 `regulon_annotation` | 同上 | `GeneRatio`→`gene_ratio`，`BgRatio`→`bg_ratio` |
| `run_fgsea_gsea` | `fgsea_gsea.GSEA_PUBLIC_COLUMNS` | `ID`→`term_id`（同时为 index），`Description`→`term_description`，`setSize`→`gene_set_size` |
| `fgsea_multilevel` | `fgsea_gsea.FGSEA_PUBLIC_COLUMNS` | `pathway`→`term_id`，`size`→`gene_set_size`，`leadingEdge`→`leading_edge_genes`（基因列表；clusterProfiler 的 `leading_edge` 是 `tags=..%` 文本，二者不同义） |
| `prepare_preranked_gsea_curve(result_format='clusterprofiler')` 输入 | — | 接受 `term_id`/`term_description`；`ID`/`Description`/`setSize` 报错并给出新名（`RETIRED_ENRICHMENT_COLUMNS`，非别名） |

`Count` 不用 `count`（会被 `DataFrame.count` 方法遮蔽），与 `enrich_gene_sets` 的 `overlap`/`*_size` 对齐。未改：C 类 Seurat/Monocle obs 元数据（含细胞周期 `S_Score`/`G2M_Score`/`Phase`）；D 类厂商输入文件字段（GEM/GEF `geneID`、pySCENIC cistarget 交换格式）。gseapy 原生 res2d 输入列（`Term/ES/NES/NOM p-val/FDR q-val`）属于外部对象输入，不改。

**A 类效应列（2026-12-01，用户批准）**：按统计语义机械 snake_case，默认值与数值不变，无别名；端口内部与 R oracle 比对仍用厂商名（oracle 测试经映射常量反向改回）。

| 来源 | 公开函数 | 厂商名 → ScTidy 名 |
| --- | --- | --- |
| DESeq2 / edgeR QL | `run_pseudobulk_differential_expression`、`run_pseudobulk_design`（`differential_expression._STATS`、`_DESEQ2_KEYS`） | `baseMean`→`base_mean`，`log2FoldChange`→`log2_fold_change`，`lfcSE`→`lfc_se`；`stat` 不变；attrs `columns` 键同步 |
| limma | `run_bulk_limma*`、`compare_gsva_groups`、`compare_score_conditions`、Monocle2 样本级 `statistics` | `logFC`→`log_fc`，`AveExpr`→`ave_expr`，`B`→`log_odds`，`FoldChange`→`fold_change`；`t`、`F` 不变 |
| Seurat marker | `find_all_markers`、`find_conserved_markers`、`filter_all_markers`、`run_trajectory_de` 及下游入口（`compare_marker_sets`、`run_overrepresentation_analysis` 默认 `log2_fc_column`、NicheNet） | `avg_log2FC`→`avg_log2_fc`，`avg_logFC`→`avg_log_fc`，`avg_log{base}FC`→`avg_log{base}_fc`，`L_avg_log2FC`→`L_avg_log2_fc`；`compare_marker_sets` 原因标记 `missing_avg_log2_fc` |
| fgsea | `fgsea_multilevel`（`FGSEA_PUBLIC_COLUMNS`） | `ES`→`es`，`NES`→`nes` |
| clusterProfiler GSEA | `run_fgsea_gsea`（`GSEA_PUBLIC_COLUMNS`）、`prepare_preranked_gsea_curve(result_format='clusterprofiler')` 输入 | `enrichmentScore`→`enrichment_score`，`NES`→`nes`；警告文本同步 |
| clusterProfiler ORA | `run_overrepresentation_analysis`、`annotate_pyscenic_regulons_go_kegg` 的 `full_results`（`_ora_stats.PUBLIC_COLUMNS`） | `RichFactor`→`rich_factor`，`FoldEnrichment`→`fold_enrichment`，`oddsRatio`→`odds_ratio`，`zScore`→`z_score` |

旧名作为输入时报错并给出新名（`_api_utils.RETIRED_STAT_COLUMNS` 新增 `avg_log2FC`/`avg_logFC`，`RETIRED_ENRICHMENT_COLUMNS` 新增 `enrichmentScore`/`NES`），不是别名。保留：`t`、`stat`、`LR`（`test=` 取值，不是列）、`log2err`、`bulk_limma` 火山图副标题文字 `FoldChange ≥`、gseapy res2d 输入列、pySCENIC cistarget `NES`、CellChat 原生 `logFC`、Milo（已为 `log_fc`）、NicheNet `avg_ligand`/`avg_receptor`（`expression` 模式为平均表达，DE 模式为 `avg_log2_fc`，沿用 nichenetr 结构）。

**A 类后续（2026-12-01，用户批准）**：同一包装原则，端口内部与 R oracle 比对仍用厂商名。

| 公开函数 | 映射 | 厂商名 → ScTidy 名 |
| --- | --- | --- |
| `score_markers`（scran） | `sc_markers._SCORE_EFFECT_PUBLIC` | `logFC.cohen`→`log_fc_cohen`，`AUC`→`auc`，`logFC.detected`→`log_fc_detected`（前缀 `mean_/min_/median_/max_/rank_` 不变，如 `mean_log_fc_cohen`、`rank_auc`）；`self_average` 等不变 |
| Monocle2 样本级 `statistics`、`trajectory_sample_statistics` | — | `F`→`f_statistic`（与 `run_trajectory_de`、Milo 一致） |
| `run_trajectory_de` | `trajectory_differential_expression._R_TO_PUBLIC` | `beta_Traj`→`beta_trajectory`（其他 `beta_<协变量>` 保留，含用户列名）；`complete_results=True` 的 `lfc`→`log2_fold_change`（glmGamPoi `Beta %*% contrast / log(2)`，log2 尺度，已核对源码） |
| `process_table_to_ic`、`generate_prioritization_tables`（NicheNet） | `sc_nichenet._PUBLIC_COLUMNS` | `p_val_ligand`→`ligand_p_value`，`p_adj_ligand`→`ligand_adjusted_p_value`，`p_val_receptor`→`receptor_p_value`，`p_adj_receptor`→`receptor_adjusted_p_value`（Bonferroni，故不叫 `fdr`），`ligand_receptor_lfc_avg`→`ligand_receptor_avg_log2_fc`；`generate_prioritization_tables` 读入 nichenetr 旧名时报错给新名 |
| `compare_gsva_groups` | — | `Pathway`→`term_id` |
| `enrich_gene_sets`、`annotate_regulons_gene_sets` | — | `term`→`term_id`（与 ORA/GSEA/fgsea 一致） |
| `annotate_pyscenic_regulons_go_kegg` attrs（记录键） | — | `pvalue_cutoff`/`qvalue_cutoff`→`p_value_cutoff`/`q_value_cutoff` |
| `run_fgsea_gsea` attrs（记录键） | — | `pvalue_cutoff`→`p_value_cutoff`，`min_gs_size`/`max_gs_size`→`min_gene_set_size`/`max_gene_set_size` |


**函数更名（Monocle，动词开头 `<动词>_monocle{2,3}_<对象>`，与 `cluster_monocle2_cells`、`reduce_monocle2_dimension` 一致）**

| 旧名 | 新名 |
| --- | --- |
| `monocle3_cluster_cells` | `cluster_monocle3_cells` |
| `monocle3_preprocess_cds` | `preprocess_monocle3_cds` |
| `monocle3_reduce_dimension` | `reduce_monocle3_dimension` |
| `monocle3_align_cds` | `align_monocle3_cds` |
| `monocle3_find_gene_modules` | `find_monocle3_gene_modules` |
| `monocle3_aggregate_gene_expression` | `aggregate_monocle3_gene_expression` |
| `monocle3_graph_test` | `run_monocle3_graph_test` |
| `monocle3_graph_weights` | `compute_monocle3_graph_weights` |
| `monocle3_spatial_statistic` | `compute_monocle3_spatial_statistic` |
| `monocle3_fit_models` | `fit_monocle3_models` |
| `monocle3_coefficient_table` | `get_monocle3_coefficient_table` |
| `monocle3_evaluate_fits` | `evaluate_monocle3_fits` |
| `monocle3_compare_models` | `compare_monocle3_models` |
| `monocle3_model_predictions` | `predict_monocle3_models` |
| `monocle2_branch_test` | `run_monocle2_branch_test` |
| `monocle2_differential_gene_test` | `run_monocle2_differential_gene_test` |
| `monocle2_cal_ncenter` | `calculate_monocle2_n_centers` |
| `monocle2_fit_fixed_size_nb_glm` | `fit_monocle2_fixed_size_nb_glm` |

不保留旧函数名别名；`_methods_registry` 方法键（`monocle3_preprocess`、`monocle3_clusters` 等）作为记录键不变，只更新其对应的函数名；模块名（含 `monocle3_graph_test.py`）不变；`ScTidyObject` 的 R 风格方法名（`ClusterCells`、`PreprocessCDS` 等）不变。

**marker 参数**：`find_all_markers`/`filter_all_markers`/`ScTidyObject.FindAllMarkers` 的 `final_min_log2fc` → `final_min_log2_fc`（与 `final_min_pct_in_group` 的拆词一致）；其余与 Seurat `FindAllMarkers` 同名的参数（`logfc_threshold`、`return_thresh`、`min_cells_group`、`min_pct`）保留。

**缺陷修正**：`filter_all_markers` 遇到只有 `avg_logFC`（Seurat v3 自然对数）的表时，原 R 脚本不换算直接当 log2 使用；现除以 `ln 2` 再写 `avg_log2FC`，使 `final_min_log2_fc` 与 `marker_score` 处于文档声明的 log2 尺度。

**保留**：`trajectory_sample_statistics` 的 `group_column`（与 `group_value` 配合的子集过滤列，已符合 `*_column`）；`find_all_markers` 的 Seurat 同名参数；通用 var 级表的 `feature_id`；`sc_markers` 输出与 R 镜像列。

### ORA 默认输出 `gene_symbols` 列（2026-12-01，用户要求）

`run_overrepresentation_analysis` 的结果在 `genes` 后默认新增 `gene_symbols` 列，内容为 `add_enrichment_gene_symbols(out, species=species)` 的离线 ENTREZID→SYMBOL 标注；不新增开关参数。`add_enrichment_gene_symbols` 保留为独立函数。其他含基因 ID 的表（`enrich_gene_sets`、`run_fgsea_gsea`、`run_preranked_gsea`）的 ID 由用户提供、类型不定，不默认转换；`annotate_pyscenic_regulons_go_kegg` 已输出 symbol。R oracle 比较前删除该列。

### 新增 `map_gene_ids` 与 UniProt 交叉引用（2026-12-01，用户要求）

- 新公开函数 `gene_annotation_db.map_gene_ids(ids, *, from_type, to_type, species='human', db_path=None)`，覆盖 SYMBOL ↔ ENSEMBL ↔ ENTREZID ↔ UNIPROT。输出长表 `from_id`/`to_id`；未映射保留一行、`to_id` 缺失、一条 `UserWarning`（用户确认）。
- ENSEMBL 输入总是去掉末尾 `.版本号` 再查（用户要求），`from_id` 保留原输入。
- UNIPROT 仅 reviewed（Swiss-Prot）条目，来源为 UniProt 官方 `idmapping_selected.tab.gz`（release 2026_04），文件与 sha256 记录在 `annotations/uniprot_idmapping.sources.json`。
- 多对多控制（用户批准方案 1）：所有方向经 Entrez GeneID 中转，在函数内按输入 ID 对目标去重，中间 Entrez 组合不会放大行数；不新增 `collapse=` 或"代表映射"参数。合并用法（折叠为 `/` 拼接、`validate='many_to_one'`）写入 GENE_ANNOTATION_DB.md。
- `build_gene_annotation_db` 新增可选 `uniprot_path`、`uniprot_reviewed_path`、`uniprot_version`（三者同给）；原 `mapping` 表内容不变，经逐行比对 human/mouse 与重建前完全一致。

### R 写法的取值改为 Python 写法（2026-12-01，用户批准）

公开参数取值与记录/图上文字不再使用 R 的点号写法与 `TRUE`/`NA`/`NULL` 字面量；不保留旧取值，旧取值报错。私有 R 端口（`_r_hclust.r_hclust` 等）与 R oracle 仍用 R 名，测试内映射。

- 层次聚类：`'ward.D2'` → `'ward'`（与 SciPy `ward` 相同），`'ward.D'` → `'ward_d'`；其余 `single/complete/average/mcquitty/median/centroid` 不变。涉及 `prepare_monocle2_pseudotime_heatmap`/`prepare_monocle2_branched_heatmap` 的 `hclust_method`（默认 `'ward'`）、`analyze_pyscenic_modules`/`prepare_pyscenic_auc`/`analyze_pyscenic_pseudotime_by_cell` 的 `row_hclust_method`、`prepare_pyscenic_modules_heatmap` 的 `column_hclust_method`。名称映射在 `_r_hclust.LINKAGE_METHODS`/`r_linkage_name`。
- monocle3 空间自相关 `alternative`：`'two.sided'` → `'two-sided'`（SciPy 写法）。
- anchor transfer `weight_reduction` 与 `weight_embeddings` 键：`'rpca.ref'` → `'rpca_ref'`。
- 图上文字：QC 图离群图例、注释热图布尔注释、轨迹图布尔着色标签 `TRUE/FALSE` → `True/False`；相关图标注缺失值 `NA` → `nan`；小提琴图 p 值/数值标签 `NA/NaN/Inf/-Inf` → `nan/inf/-inf`。
- 记录值：fastMNN `prop_k`/`merge_order`/`min_batch_skip`/各 merge 的 `batch_size`、sctransform 记录中所有未设置值（`n_genes`、`variable_features_n` 等）、Seurat integration `k_filter` 的 `'NULL'`/`'NA'` → `None`（anndata 0.12 可写入 h5ad）；elastic net `lambda_choice`/`enet_lambda_choice` `'lambda.1se'/'lambda.min'` → `'lambda_1se'/'lambda_min'`；monocle2 差异检验表 `family` `'negbinomial.size'` → `'negbinomial_size'`；spatial SCT 分类设计记录 `coding` `'contr.treatment'` → `'contr_treatment'`。
- 保留：读入 R/Seurat 数据时的旧列名映射、R 输出解析（如 `r_object_bridge` 读 `TRUE`）、私有 `as.character` 比较、plotnine/patsy 公式中的 `~`、查询字符串中的 `@`（见 2026-12-01 用户决定：`~ @ / $` 不改）。

### dotplot 截断参数与 pseudotime 默认列（2026-12-01，用户批准）

- `prepare_seurat_dotplot` 的 `col_min`/`col_max`（Seurat `col.min`/`col.max`，截断标准化平均表达后着色）→ `scale_min`/`scale_max`，与 monocle2 热图同类截断参数同名，也避免与 `col_*` 列选择器混淆；`attrs` 记录键同步。不保留旧名。
- `run_monocle2_design_test`、`fit_monocle2_gene_trends`、`compare_monocle2_smooth_groups` 的 `pseudotime_column` 默认值 `'pseudotime'` → `'Pseudotime'`，与 monocle2 排序输出列及其余 8 处默认值一致。长表输出中的 `pseudotime` 列（与 `gene_id`、`group`、`fitted_mean` 同属固定 schema）不变。

### bulk 样本列与缩写参数改全称（2026-12-01，用户批准）

不保留旧名，旧名报错；`parameters`/`attrs`/记录键随公开名同步。

- bulk 样本元数据 ID 列：`sample_id_column` → `sample_column`，默认 `'samples_'` → `'sample_id'`（与 `fastq_to_object`、pseudobulk 等的标准样本列一致）。涉及 `run_bulk_limma_expression`、`prepare_bulk_violin`、`plot_expression_violin`、`compare_gsva_groups`、`score_ucell_bulk`；`score_ucell_bulk` 的 `sample_scores` 输出列 `samples_` 同步改为 `sample_id`。`groupby` 默认 `'groups_'` 不变。R oracle 测试仍向 R 传 `samples_` 列，Python 侧显式 `sample_column='samples_'`。
- spatial SCT（`sctransform_glmgampoi`、`sctransform_v2`、`sctransform_glmgampoi_offset`、`sctransform_nb_theta_given`）：`batch_var` → `batch_column`；批次设计字典键与 `uns` 记录键 `batch_var` → `batch_column`。
- monocle2：`min_expr` → `min_expression`，`pseudo_expr` → `pseudo_expression`，`relative_expr` → `relative_expression`，`expr_matrix` → `expression_matrix`（含 `parameters` 记录键）。
- `explore_aucell_thresholds`：`thr_p` → `threshold_p_value`（AUCell `thrP`；`attrs` 键同步）。
- `sc_nichenet.get_expressed_genes`：参数 `celltype` → `cell_type`。数据列/取值中的 `celltype`（如示例 obs 列名、R 旧 schema）不变。

### CellChat 选择阈值（2026-12-01，用户批准）

`select_cellchat_resource`（由 `sc_cellchat` 转出）的 CellChat 照搬名改为项目名，`provenance` 键同步，不保留旧名：`thresh_p` → `p_value_cutoff`（原始 p，非校正 p），`thresh_fc` → `log_fc_cutoff`，`thresh_pc` → `min_pct`。CellChat 2.2.0 `identifyOverExpressedGenes` 的 logFC 为 `log(mean(expm1(x))+1)` 之差，即自然对数，故不用 `log2_fc_cutoff`；阈值数值与 R `thresh.fc` 可直接对应。

### 结果记录键与公开参数同名（2026-12-01，用户批准）

以下记录键沿用了已退役的参数名，改为对应公开参数名，不保留旧键：monocle2 热图（`prepare_monocle2_pseudotime_heatmap`、`prepare_monocle2_branched_heatmap`）`diagnostics['num_clusters']` → `n_clusters`（私有 `_prepare` 参数同步）；`monocle3_cluster_cells` 记录 `parameters['num_iter']` → `n_iter`；`cluster_monocle2_cells` 记录 `parameters['resolution_parameter']` → `resolution`。三者已加入 `RETIRED_RECORD_KEYS`。

## 逐模块当前参数清单（AST）

每行对应一个函数；参数按源码顺序列出，`/` 为仅位置参数分隔符，裸 `*` 为仅关键字参数分隔符，`*args` / `**kwargs` 保留前缀。分隔符不是参数、不带状态；无参数函数记为“无参数”。此表记录完整参数名而不展开默认值或注解，不改变原签名。

### `_api_utils.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `_api_utils.reduction_names` | `adata` [K] |
| `_api_utils.resolve_reduction` | `adata` [K], `reduction` [K], `*`, `param` [K] |
| `_api_utils.data_type_of` | `data` [K] |
| `_api_utils.require_single_cell` | `data` [K], `function` [K] |
| `_api_utils.single_cell_only` | `function` [K] |
| `_api_utils.accepts_sctidy_object` | `function` [K] |
| `_api_utils.nonempty_strings` | `values` [K], `name` [K], `*`, `unique` [K] |

### `_cellchat_native.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `_cellchat_native.import_cellchat_db` | `*`, `species` [K], `metadata` [K], `tables` [K], `directory` [K] |
| `_cellchat_native.select_cellchat_resource` | `data` [K], `*`, `database` [K], `source` [B], `groupby` [U], `species` [K], `min_pct` [K], `log_fc_cutoff` [K], `p_value_cutoff` [K], `only_pos` [K], `variable_both` [K], `do_fast` [K], `design` [K], `memory_budget_mb` [B] |

### `_cellphonedb_native.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `_cellphonedb_native.extract_dataframes_from_db` | `cpdb_file_path` [K] |
| `_cellphonedb_native.get_interactions_genes_complex` | `cpdb_file_path` [K] |
| `_cellphonedb_native.counts_preprocessor` | `counts` [K], `meta` [K] |
| `_cellphonedb_native.get_involved_complex_composition_from_protein` | `proteins` [K], `complex_compositions` [K] |
| `_cellphonedb_native.map_complex_to_protein_row_ids` | `complex_composition` [K], `counts` [K] |
| `_cellphonedb_native.get_significant_means` | `real_mean_analysis` [K], `result_percent` [K], `min_significant_mean` [K] |
| `_cellphonedb_native.shuffle_meta` | `meta` [K] |
| `_cellphonedb_native.build_clusters` | `meta` [K], `counts` [K], `complex_to_protein_row_ids` [K], `skip_percent` [K] |
| `_cellphonedb_native.filter_counts_by_interactions` | `counts` [K], `interactions` [K] |
| `_cellphonedb_native.filter_empty_cluster_counts` | `counts` [K] |
| `_cellphonedb_native.get_cluster_combinations` | `cluster_names` [K] |
| `_cellphonedb_native.build_result_matrix` | `interactions` [K], `cluster_combinations` [K], `separator` [K] |
| `_cellphonedb_native.mean_analysis` | `interactions` [K], `clusters` [K], `cluster_combinations` [K], `separator` [K] |
| `_cellphonedb_native.percent_analysis` | `clusters` [K], `threshold` [K], `interactions` [K], `cluster_combinations` [K], `separator` [K] |
| `_cellphonedb_native.shuffled_greater_than_real` | `shuffled_mean_analysis` [K], `real_mean_analysis` [K] |
| `_cellphonedb_native.shuffled_analysis` | `iterations` [K], `meta` [K], `counts` [K], `interactions` [K], `cluster_combinations` [K], `complex_to_protein_ids` [K], `real_mean_analysis` [K], `threads` [U], `separator` [K] |
| `_cellphonedb_native.build_percent_result` | `real_mean_analysis` [K], `real_percents_analysis` [K], `statistical_mean_analysis` [K], `interactions` [K], `cluster_combinations` [K], `base_result` [K], `separator` [K] |
| `_cellphonedb_native.interacting_pair_build` | `interactions` [K] |
| `_cellphonedb_native.build_significant_means` | `real_mean_analysis` [K], `result_percent` [K], `min_significant_mean` [K] |
| `_cellphonedb_native.filter_interactions_by_counts` | `interactions` [K], `counts` [K], `complex_composition` [K] |
| `_cellphonedb_native.get_involved_complex_from_counts` | `counts` [K], `complex_composition` [K] |
| `_cellphonedb_native.prefilters` | `interactions` [K], `counts` [K], `complexes` [K], `complex_compositions` [K] |
| `_cellphonedb_native.add_multidata_and_means_to_counts` | `counts` [K], `genes` [U], `counts_data` [K] |
| `_cellphonedb_native.deconvolute_interaction_component` | `interactions` [K], `suffix` [K], `counts_data` [K] |
| `_cellphonedb_native.deconvolute_complex_interaction_component` | `complex_compositions` [K], `genes_filtered` [K], `interactions` [K], `suffix` [K], `counts_data` [K] |
| `_cellphonedb_native.deconvoluted_complex_result_build` | `clusters_means` [K], `clusters_percents` [K], `interactions` [K], `complex_compositions` [K], `counts` [K], `genes` [U], `counts_data` [K] |
| `_cellphonedb_native.build_results` | `interactions` [K], `interactions_original` [K], `counts_relations` [K], `real_mean_analysis` [K], `result_percent` [K], `clusters_means` [K], `clusters_percents` [K], `complex_compositions` [K], `counts` [K], `genes` [U], `result_precision` [K], `pvalue` [K], `counts_data` [K], `separator` [K] |
| `_cellphonedb_native.call` | `*`, `cpdb_file_path` [K], `meta` [K], `counts` [K], `counts_data` [K], `iterations` [K], `threshold` [K], `threads` [U], `debug_seed` [K], `result_precision` [K], `pvalue` [K], `separator` [K] |

### `_ctxcore_native.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `_ctxcore_native.derive_rank_cutoff` | `auc_threshold` [K], `total_genes` [K], `rank_threshold` [K] |
| `_ctxcore_native.rcc2d` | `rankings` [K], `weights` [K], `rank_threshold` [K] |
| `_ctxcore_native.recovery` | `rnk` [K], `total_genes` [K], `weights` [K], `rank_threshold` [K], `auc_threshold` [K], `no_auc` [K] |
| `_ctxcore_native.weighted_auc1d` | `ranking` [K], `weights` [K], `rank_cutoff` [K], `max_auc` [K] |
| `_ctxcore_native.auc2d` | `rankings` [K], `weights` [K], `rank_cutoff` [K], `max_auc` [K] |
| `_ctxcore_native.aucs` | `rnk` [K], `total_genes` [K], `weights` [K], `auc_threshold` [K] |
| `_ctxcore_native.leading_edge` | `rcc` [K], `avg2stdrcc` [K], `ranking` [K], `genes` [U], `weights` [K] |
| `_ctxcore_native.is_feather_v1_or_v2` | `path` [B] |
| `_ctxcore_native.get_ct_db_type_from_ct_db_filename` | `path` [B] |

### `_destiny_diffmap.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `_destiny_diffmap.find_dm_k` | `n` [K], `min_k` [K], `small` [K], `big` [K] |
| `_destiny_diffmap.n_local_columns` | `k` [K] |
| `_destiny_diffmap.knn_graph` | `x` [K], `metric` [K], `k` [K] |
| `_destiny_diffmap.diffusion_map` | `x` [K], `*`, `metric` [K], `distance` [K], `n_eigs` [K], `random_state` [U] |

### `_fgsea_core.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `_fgsea_core.mt_new` | `seed` [U] |
| `_fgsea_core.mt_next` | `st` [K] |
| `_fgsea_core.combination` | `a` [K], `b` [K], `k` [K], `st` [K], `kind` [K] |
| `_fgsea_core.gsea_stat_cumulative` | `stats` [K], `selected` [K], `score_type` [K] |
| `_fgsea_core.gsea_stat_cumulative_batch` | `stats` [K], `scores` [K], `sizes` [K], `iterations` [K], `seed` [U], `score_type` [K] |
| `_fgsea_core.es_ruler_extend` | `ranks` [K], `sample_size` [K], `k` [K], `es` [K], `seed` [U], `eps` [K], `kind` [K], `moves_scale` [K] |
| `_fgsea_core.es_ruler_pvalue` | `ruler` [K], `es` [K], `sign` [K] |
| `_fgsea_core.fgsea_multilevel_cpp` | `enrichment_scores` [K], `ranks` [K], `pathway_size` [K], `sample_size` [K], `seed` [U], `eps` [K], `sign` [K] |
| `_fgsea_core.enrichit_signed_es` | `ranks` [K], `sample` [K] |
| `_fgsea_core.enrichit_gsea_multilevel_cpp` | `ranks` [K], `gene_sets` [K], `sample_size` [K], `seed` [U], `eps` [K], `n_perm_simple` [K], `score_type` [K] |

### `_gam_cs.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `_gam_cs.fit_cs` | `x` [K], `y` [K], `*`, `k` [K], `weights` [K] |
| `_gam_cs.fma` | `x` [K], `y` [K], `z` [K] |
| `_gam_cs.short_dot` | `x` [K], `y` [K] |
| `_gam_cs.eigen` | `a` [K] |
| `_gam_cs.short_symv` | `alpha` [K], `a` [K], `x` [K], `lower` [K] |
| `_gam_cs.daxpy` | `x` [K], `y` [K], `a` [K] |
| `_gam_cs.dsyr2` | `alpha` [K], `x` [K], `y` [K], `a` [K], `lower` [K] |
| `_gam_cs.reduction` | `a` [K], `*`, `block_size` [K] |

### `_gam_joint.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `_gam_joint.fit_gam_cs` | `x` [K], `y` [K], `*`, `k` [K], `weights` [K], `terms` [K] |

### `_gam_poisson.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `_gam_poisson.fit_poisson_cs` | `x` [K], `y` [K], `k` [K], `lam` [K], `*`, `weights` [K] |

### `_gam_poisson_weights.py`

无顶层非下划线函数。

### `_glmgampoi_122.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `_glmgampoi_122.r_df_log` | `x` [K], `m` [K], `n` [K] |
| `_glmgampoi_122.nmmin` | `fn` [K], `start` [K], `maxit` [K], `abstol` [K], `reltol` [K], `alpha` [K], `beta` [K], `gamma` [K] |
| `_glmgampoi_122.linpack_qr` | `a` [K] |
| `_glmgampoi_122.linpack_qty` | `qr` [K], `qraux` [K], `y` [K], `k` [K] |
| `_glmgampoi_122.linpack_qy` | `qr` [K], `qraux` [K], `y` [K], `k` [K] |
| `_glmgampoi_122.contrast_rotation` | `contrast` [K] |
| `_glmgampoi_122.ns_basis` | `x` [K], `knots` [K] |
| `_glmgampoi_122.lm_fit_coef` | `design` [K], `y` [K] |
| `_glmgampoi_122.weighted_median` | `x` [K], `w` [K], `interpolate` [K] |
| `_glmgampoi_122.loc_median_fit` | `x` [K], `y` [K], `npoints` [K] |
| `_glmgampoi_122.variance_prior` | `s2` [K], `df` [K], `covariate` [K], `abundance_trend` [K] |
| `_glmgampoi_122.overdispersion_shrinkage` | `disp_est` [K], `gene_means` [K], `df` [K], `ql_disp_trend` [K], `npoints` [K] |
| `_glmgampoi_122.overdispersion_mle` | `Y` [K], `Mu` [K], `X` [K] |
| `_glmgampoi_122.gp_deviance_sum` | `y` [K], `mu` [K], `theta` [K] |
| `_glmgampoi_122.lte_n_equal_rows` | `X` [K], `n` [K], `tol` [K] |
| `_glmgampoi_122.get_row_groups` | `X` [K], `tol` [K] |
| `_glmgampoi_122.estimate_betas_roughly` | `Y` [K], `X` [K], `ridge` [K] |
| `_glmgampoi_122.fisher_scoring` | `Y` [K], `X` [K], `thetas` [K], `beta_init` [K], `ridge` [K], `tol` [K], `max_rel_mu_change` [K], `max_iter` [K] |
| `_glmgampoi_122.fit_one_group` | `Y` [K], `thetas` [K], `beta_start` [K], `tol` [K], `max_iter` [K] |
| `_glmgampoi_122.fit_groupwise` | `Y` [K], `X` [K], `thetas` [K], `groups` [K], `beta_mat_init` [K] |
| `_glmgampoi_122.glm_gp` | `Y` [K], `X` [K] |
| `_glmgampoi_122.test_de_contrast` | `fit` [K], `Y` [K], `coef_index` [K], `max_lfc` [K] |
| `_glmgampoi_122.p_adjust_bh` | `p` [K] |

### `_glmnet_binomial.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `_glmnet_binomial.standardize_binomial` | `x` [K], `w` [K], `isd` [K], `intr` [K] |
| `_glmnet_binomial.compute_lambda_path` | `alpha` [K], `grad_abs_max` [K], `nlam` [K], `flmin` [K], `lambda_user` [K] |
| `_glmnet_binomial.fit_glmnet_binomial` | `x` [K], `y` [K], `w` [K], `alpha` [K], `nlam` [K], `lambda_user` [K], `flmin` [K], `thresh` [K], `intr` [K], `isd` [K], `max_passes` [K], `cl_lower` [K], `cl_upper` [K], `penalty_factor` [K] |
| `_glmnet_binomial.cv_glmnet_binomial` | `x` [K], `y` [K], `w` [K], `foldid` [K], `nfolds` [K], `seed` [U], `prob_min` [K], `**kwargs` [K] |

### `_glmnet_irls.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `_glmnet_irls.binomial_null_deviance` | `y` [K], `w` [K], `intercept` [K], `pmin` [K] |
| `_glmnet_irls.binomial_deviance` | `y` [K], `w` [K], `prob` [K], `pmin` [K] |
| `_glmnet_irls.irls_wls_binomial` | `x` [K], `y` [K], `w` [K], `alpha` [K], `lam` [K], `penalty` [K], `cl_lower` [K], `cl_upper` [K], `intr` [K], `thresh` [K], `max_irls` [K], `max_cd` [K], `exmx` [K], `pmin` [K], `beta_init` [K], `intercept_init` [K] |

### `_grn_native.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `_grn_native.to_tf_matrix` | `expression_matrix` [K], `gene_names` [K], `tf_names` [K] |
| `_grn_native.clean` | `tf_matrix` [K], `tf_matrix_gene_names` [K], `target_gene_name` [K] |
| `_grn_native.fit_model` | `regressor_type` [K], `regressor_kwargs` [K], `tf_matrix` [K], `target_gene_expression` [K], `early_stop_window_length` [K], `seed` [U] |
| `_grn_native.to_feature_importances` | `regressor_type` [K], `regressor_kwargs` [K], `trained_regressor` [K] |
| `_grn_native.infer_partial_network` | `regressor_type` [K], `regressor_kwargs` [K], `tf_matrix` [K], `tf_matrix_gene_names` [K], `target_gene_name` [K], `target_gene_expression` [K], `early_stop_window_length` [K], `seed` [U], `max_retries` [K] |
| `_grn_native.infer_network` | `expression_matrix` [K], `gene_names` [K], `tf_names` [K], `*`, `method` [K], `seed` [U], `n_jobs` [U] |

### `_icu_han_order.py`

无顶层非下划线函数。

### `_kernel_pls.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `_kernel_pls.kernel_pls` | `x` [K], `y` [K], `ncomp` [K] |
| `_kernel_pls.pls_r2_rmsep` | `y` [K], `fitted` [K] |

### `_mgi_homology.py`

无顶层非下划线函数。

### `_monocle3_core.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `_monocle3_core.search_nn_matrix` | `data` [K], `query` [K], `k` [K], `nn_control` [K] |
| `_monocle3_core.pnorm_over_mat` | `num` [K], `var` [K] |

### `_monocle3_mnn.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `_monocle3_mnn.reduced_mnn` | `x` [R], `batch` [K], `*`, `k` [K], `ndist` [K], `batch_order` [K] |

### `_ora_data.py`

无顶层非下划线函数。

### `_ora_go.py`

无顶层非下划线函数。

### `_ora_stats.py`

无顶层非下划线函数。

### `_plotnine_compat.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `_plotnine_compat.stacked_plots` | `plots` [K] |
| `_plotnine_compat.free_facet_wrap` | `*args` [K], `**kwargs` [K] |
| `_plotnine_compat.free_facet_grid` | `*args` [K], `**kwargs` [K] |

### `_pyscenic_native.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `_pyscenic_native.empty_enrichment` | 无参数 |
| `_pyscenic_native.create_rankings` | `ex_mtx` [K], `seed` [U] |
| `_pyscenic_native.aucell` | `exp_mtx` [K], `signatures` [K], `auc_threshold` [K], `noweights` [K], `normalize` [K], `seed` [U] |
| `_pyscenic_native.load_motif_annotations` | `fname` [K], `motif_similarity_fdr` [K], `orthologous_identity_threshold` [K] |
| `_pyscenic_native.masked_rho` | `x` [K], `y` [K], `mask` [K] |
| `_pyscenic_native.masked_rho4pairs` | `mtx` [K], `col_idx_pairs` [K], `mask` [K] |
| `_pyscenic_native.add_correlation` | `adjacencies` [K], `ex_mtx` [K], `rho_threshold` [K], `mask_dropouts` [K] |
| `_pyscenic_native.modules4thr` | `adjacencies` [K], `threshold` [K], `context` [K], `pattern` [K] |
| `_pyscenic_native.modules4top_targets` | `adjacencies` [K], `n` [K], `context` [K] |
| `_pyscenic_native.modules4top_factors` | `adjacencies` [K], `n` [K], `context` [K] |
| `_pyscenic_native.modules_from_adjacencies` | `adjacencies` [K], `ex_mtx` [K], `thresholds` [K], `top_n_targets` [K], `top_n_regulators` [K], `min_genes` [K], `keep_only_activating` [K], `rho_threshold` [K], `rho_mask_dropouts` [K] |
| `_pyscenic_native.module2df` | `db` [K], `module` [K], `motif_annotations` [K], `*`, `rank_threshold` [K], `auc_threshold` [K], `nes_threshold` [K], `weighted_recovery` [K], `filter_for_annotation` [K] |
| `_pyscenic_native.prune2df` | `dbs` [K], `modules` [K], `motif_annotations` [K], `*`, `rank_threshold` [K], `auc_threshold` [K], `nes_threshold` [K], `weighted_recovery` [K], `filter_for_annotation` [K] |
| `_pyscenic_native.df2regulons` | `df` [K] |

### `_qvalue.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `_qvalue.r_seq` | `from_` [K], `to` [K], `by` [K] |
| `_qvalue.pi0est` | `p` [K], `lambda_` [K], `pi0_method` [K], `smooth_df` [K] |
| `_qvalue.qvalue` | `p` [K], `lambda_` [K], `pi0_method` [K] |
| `_qvalue.calculate_qvalue` | `p` [K] |

### `_r_hclust.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `_r_hclust.r_dist` | `x` [K], `method` [K], `p` [K], `allow_na` [K] |
| `_r_hclust.r_hclust` | `distance` [K], `method` [K] |
| `_r_hclust.r_cutree` | `merge` [K], `k` [K] |

### `_r_random.py`

无顶层非下划线函数。

### `_r_stats.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `_r_stats.r_sum` | `values` [K] |
| `_r_stats.r_mean` | `values` [K] |
| `_r_stats.r_quantile7` | `values` [K], `probs` [K] |
| `_r_stats.p_adjust` | `p` [K], `method` [K], `n` [K] |
| `_r_stats.p_adjust_bh` | `p` [K], `n` [K] |
| `_r_stats.r_wilcox_test_p` | `x` [K], `y` [K], `exact` [K], `correct` [K] |

### `_rds_reader.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `_rds_reader.read_rds` | `path` [B] |
| `_rds_reader.real_is_na` | `values` [K] |
| `_rds_reader.column_to_numpy` | `obj` [K] |
| `_rds_reader.to_pandas` | `obj` [K] |

### `_regulon_memory.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `_regulon_memory.dense_bytes` | `shape` [K], `itemsize` [K] |
| `_regulon_memory.expression_preflight` | `expression` [K], `stage` [K], `memory_budget_mb` [B], `*`, `edges` [K], `regulons` [K], `mask_dropouts` [K] |

### `_rplot_scales.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `_rplot_scales.r_rescale` | `x` [K], `to` [K], `_from` [K] |
| `_rplot_scales.scale_color_r_gradientn` | `colors` [K], `**kwargs` [K] |
| `_rplot_scales.r_hue_pal` | `n` [K] |
| `_rplot_scales.r_hcl_colors` | `n` [K], `palette` [K] |
| `_rplot_scales.r_color_ramp_palette` | `colors` [K], `n` [K] |
| `_rplot_scales.icu_numeric_sort` | `labels` [K] |
| `_rplot_scales.r_hcl_pal_colors` | `n` [K], `palette` [K], `rev` [K] |
| `_rplot_scales.r_gradient_n_pal` | `colors` [K], `values` [K] |
| `_rplot_scales.scale_fill_r_gradientn` | `colors` [K], `values` [K], `**kwargs` [K] |
| `_rplot_scales.r_col2hex` | `value` [K] |
| `_rplot_scales.r_seq_length_out` | `start` [K], `stop` [K], `n` [K] |
| `_rplot_scales.r_hue_pal_cl` | `n` [K], `c` [K], `l` [K] |
| `_rplot_scales.r_alpha` | `colours` [K], `alpha` [K] |

### `_scdblfinder.py`

无顶层非下划线函数。

### `_scdblfinder_cluster.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `_scdblfinder_cluster.trim_pools` | `x` [K], `clusters` [K] |
| `_scdblfinder_cluster.draw_pairs` | `pools` [K], `n` [K], `rng` [U] |
| `_scdblfinder_cluster.create_pairs` | `x` [K], `parents` [K], `clusters` [K], `rng` [U], `*`, `adjust` [K], `half` [K], `resamp` [K], `fixed_draws` [K] |
| `_scdblfinder_cluster.metacells` | `x` [K], `pools` [K], `rng` [U], `number` [K], `cap` [K], `*`, `fixed_members` [K] |
| `_scdblfinder_cluster.simulate` | `x` [K], `n` [K], `rng` [U], `clusters` [K], `*`, `fixed_members` [K] |
| `_scdblfinder_cluster.origin_exclusions` | `scores` [K], `nreal` [K], `clusters` [K], `origins` [K] |
| `_scdblfinder_cluster.infer_origins` | `indices` [K], `distances` [K], `known` [K] |
| `_scdblfinder_cluster.difficulty` | `values` [K], `nreal` [K], `origins` [K], `*`, `postfit` [K], `active` [K] |
| `_scdblfinder_cluster.expected_fn` | `artificial_ids` [K], `clusters` [K] |

### `_scran_markers.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `_scran_markers.group_stats_and_auc` | `indptr` [K], `indices` [K], `data` [K], `codes` [K], `ncells` [K], `left` [K], `right` [K] |

### `_scslide_core.py`

无顶层非下划线函数。

### `_sct_glmgampoi_design.py`

无顶层非下划线函数。

### `_sct_glmgampoi_model.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `_sct_glmgampoi_model.fit_glmgampoi` | `counts` [K], `design` [K], `*`, `offset` [K], `size_factors` [K], `overdispersion` [K], `overdispersion_shrinkage` [K], `do_cox_reid_adjustment` [K], `gene_ids` [K], `cell_ids` [K], `mean_max_iter` [K], `dispersion_max_iter` [K] |

### `_sct_glmgampoi_pipeline.py`

无顶层非下划线函数。

### `_sct_glmgampoi_shrinkage.py`

无顶层非下划线函数。

### `_sct_kernels.py`

无顶层非下划线函数。

### `_sct_sampling.py`

无顶层非下划线函数。

### `_seurat_louvain.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `_seurat_louvain.java_random_state` | `seed` [U] |
| `_seurat_louvain.compute_snn` | `nn_index` [K], `prune` [K] |
| `_seurat_louvain.snn_network` | `snn` [K], `modularity_function` [K] |
| `_seurat_louvain.run_modularity_clustering` | `snn` [K], `*`, `resolution` [K], `algorithm` [K], `modularity_function` [K], `n_start` [K], `n_iter` [K], `random_seed` [U] |
| `_seurat_louvain.group_singletons` | `ids` [K], `snn` [K], `*`, `group_singletons` [K] |

### `_smooth_spline.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `_smooth_spline.smooth_spline_df` | `x` [K], `y` [K], `df` [K] |
| `_smooth_spline.predict_fitted` | `spline` [K], `x` [K] |

### `_species.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `_species.check_species` | `species` [K], `*`, `param` [K] |
| `_species.species_info` | `species` [K] |
| `_species.kegg_code` | `species` [K] |
| `_species.species_from_code` | `code` [K] |
| `_species.mouse_like` | `features` [U] |
| `_species.feature_names` | `data` [K] |
| `_species.resolve_species` | `species` [K], `features` [U], `*`, `caller` [K] |

### `bulk_limma.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `bulk_limma.as_expression_matrix` | `expression_data` [K], `gene_column` [K], `log_transform` [K] |
| `bulk_limma.run_bulk_limma` | `counts` [K], `samples` [U], `comparisons` [K], `*`, `condition` [K], `biological_unit` [K], `tmm_reference_sample` [K], `filter_method` [K], `min_cpm` [K], `min_samples` [K], `min_count` [K], `min_total_count` [K], `large_n` [K], `min_prop` [K], `trim_lfc` [K], `trim_sum` [K], `tmm_method` [K], `log2_fc_cutoff` [K], `p_value_cutoff` [K], `p_value_column` [K], `label_log2_fc_up` [K], `label_log2_fc_down` [K] |
| `bulk_limma.run_bulk_limma_expression` | `expression_data` [K], `sample_metadata` [U], `comparisons` [K], `*`, `gene_column` [K], `sample_column` [K], `groupby` [R], `log_transform` [K], `log2_fc_cutoff` [K], `p_value_cutoff` [K], `p_value_column` [K], `label_log2_fc_up` [K], `label_log2_fc_down` [K] |
| `bulk_limma.run_bulk_limma_design` | `expression_data` [K], `design` [K], `contrasts` [K], `*`, `log_transform` [K], `log2_fc_cutoff` [K], `p_value_cutoff` [K], `p_value_column` [K], `label_log2_fc_up` [K], `label_log2_fc_down` [K] |

### `cellrank_analysis.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `cellrank_analysis.run_cellrank_transition` | `data` [K], `*`, `expression_source` [B], `velocity_source` [K], `neighbors_key` [K], `backward` [K], `n_jobs` [U], `random_seed` [U], `transition_key` [K], `overwrite` [B], `inplace` [B] |
| `cellrank_analysis.run_cellrank_fate` | `data` [K], `*`, `terminal_states` [K], `transition_key` [K], `n_jobs` [U], `overwrite` [B], `inplace` [B] |
| `cellrank_analysis.plot_cellrank_result` | `data` [K] |

### `ddrtree.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `ddrtree.ddrtree` | `x` [K], `*`, `dimensions` [K], `n_centers` [R], `max_iter` [K], `sigma` [K], `lambda_value` [R], `gamma` [K], `tol` [K], `random_seed` [U], `initial_centers` [K], `max_memory_bytes` [B] |

### `differential_expression.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `differential_expression.run_pseudobulk_de` | `adata` [K], `*`, `source` [B], `group` [K], `condition` [K], `biological_unit` [K], `reference` [K], `contrast` [K], `design_mode` [K], `sample_column` [R], `groupby` [R], `categorical_covariates` [K], `numeric_covariates` [K], `min_count` [K], `min_samples` [K], `alpha` [K], `max_values` [K] |

### `dimensionality.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `dimensionality.run_pca` | `data` [R], `*`, `source` [B], `n_comps` [U], `mask_var` [K], `key_added` [K], `random_seed` [R], `overwrite` [B], `inplace` [B] |
| `dimensionality.build_neighbors` | `data` [R], `*`, `reduction` [R], `n_neighbors` [K], `n_pcs` [K], `key_added` [K], `random_seed` [R], `overwrite` [B], `inplace` [B] |
| `dimensionality.run_umap` | `data` [R], `*`, `neighbors_key` [K], `key_added` [K], `min_dist` [K], `spread` [K], `n_components` [U], `random_seed` [R], `overwrite` [B], `inplace` [B] |
| `dimensionality.cluster_leiden_multiresolution` | `data` [R], `*`, `neighbors_key` [K], `resolutions` [K], `prefix` [K], `random_seed` [R], `overwrite` [B], `inplace` [B] |
| `dimensionality.cluster_leiden` | `data` [R], `*`, `neighbors_key` [K], `key_added` [K], `resolution` [K], `random_seed` [R], `overwrite` [B], `inplace` [B] |
| `dimensionality.run_diffusion_map` | `data` [R], `*`, `source` [B], `mask_var` [K], `n_comps` [U], `metric` [K], `distance_matrix` [K], `weight_by_var` [K], `key_added` [K], `random_seed` [R], `overwrite` [B], `inplace` [B] |

### `emt_scoring.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `emt_scoring.score_emt_signed_z` | `expression` [K], `signature` [K], `*`, `expression_scale` [B], `memory_budget_mb` [B] |
| `emt_scoring.score_emt_ks` | `expression` [K], `signature` [K], `*`, `observation_unit` [K], `expression_scale` [B], `ks_method` [K], `memory_budget_mb` [B] |

### `expression_violin.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `expression_violin.prepare_bulk_violin` | `expression_data` [K], `sample_metadata` [U], `features` [U], `comparisons` [K], `*`, `gene_column` [K], `sample_column` [K], `groupby` [R], `log_transform` [K], `feature_aliases` [K], `point_size` [K], `plot_n_columns` [K], `p_value_label_offset` [K], `random_seed` [U], `color_values` [K], `row_names` [K], `sample_names` [K], `group_order` [K], `facet_column` [K], `facet_n_columns` [K] |
| `expression_violin.plot_bulk_violin` | `prepared` [K] |
| `expression_violin.prepare_seurat_violin` | `data` [R], `*`, `source` [B], `features` [U], `groupby` [R], `group_order` [K], `facet_column` [K] |
| `expression_violin.compare_seurat_violin_groups` | `table` [K], `*`, `comparisons` [K] |
| `expression_violin.plot_seurat_violin` | `table` [K], `*`, `stats` [K], `point_size` [K], `plot_n_columns` [K], `p_value_label_offset` [K], `random_seed` [U], `color_values` [K], `facet_n_columns` [K] |
| `expression_violin.plot_expression_violin` | `data` [R], `features` [U], `groupby` [R], `comparisons` [K], `*`, `sample_metadata` [U], `source` [B], `group_order` [K], `plot_n_columns` [K], `point_size` [K], `p_value_label_offset` [K], `random_seed` [U], `color_values` [K], `gene_column` [K], `sample_column` [K], `log_transform` [K], `feature_aliases` [K], `row_names` [K], `sample_names` [K], `facet_column` [K], `facet_n_columns` [K] |

### `fastq_resources.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `fastq_resources.resolve_fastq_resources` | `*`, `memory_gb` [B], `total_memory_gb` [K], `n_jobs` [R], `bam_sort_memory_gb` [B], `reference_index_bytes` [K] |

### `fastq_workflow.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `fastq_workflow.run_omics_workflow` | `*`, `platform` [K], `sample_id` [K], `output_dir` [B], `run` [K], `return_result` [K], `reader_options` [K], `**kwargs` [K] |
| `fastq_workflow.plan_cellranger_workflow` | `sample_id` [K], `fastq_dir` [K], `transcriptome` [K], `output_dir` [K], `*`, `cellranger` [K], `n_jobs` [R], `memory_gb` [K], `include_introns` [K], `chemistry` [K], `total_memory_gb` [K] |
| `fastq_workflow.execute_cellranger_workflow` | `plan` [K], `*`, `run` [K] |
| `fastq_workflow.fastq_to_h5ad` | `sample_id` [K], `fastq_dir` [K], `transcriptome` [K], `output_dir` [B], `*`, `output_h5ad` [K], `backend` [K], `run` [K], `**kwargs` [K] |
| `fastq_workflow.run_cellranger_workflow` | `sample_id` [K], `fastq_dir` [K], `transcriptome` [K], `output_dir` [K], `*`, `cellranger` [K], `n_jobs` [R], `memory_gb` [K], `include_introns` [K], `chemistry` [K], `total_memory_gb` [K], `run` [K] |
| `fastq_workflow.fastq_to_object` | `sample_id` [K], `fastq_dir` [K], `transcriptome` [K], `output_dir` [B], `*`, `backend` [K], `cellranger` [K], `samtools` [K], `n_jobs` [R], `memory_gb` [B], `include_introns` [K], `chemistry` [K], `output_h5ad` [K], `run` [K], `star` [K], `starsolo_genome_dir` [K], `starsolo_whitelist` [K], `starsolo_chemistry` [K], `starsolo_strand` [K], `bam_sort_memory_gb` [B], `total_memory_gb` [K] |

### `feature_statistics.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `feature_statistics.feature_cv` | `data` [K], `*`, `source` [B], `feature_ids` [U], `max_values` [K] |

### `fgsea_gsea.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `fgsea_gsea.fgsea_multilevel` | `stats` [K], `gene_sets` [K], `*`, `sample_size` [K], `min_gene_set_size` [R], `max_gene_set_size` [R], `eps` [K], `score_type` [K], `gsea_param` [K], `n_perm_simple` [K], `random_seed` [U] |
| `fgsea_gsea.run_fgsea_gsea` | `ranking` [K], `*`, `gene_sets` [K], `term_names` [K], `exponent` [K], `min_gene_set_size` [R], `max_gene_set_size` [R], `eps` [K], `p_value_cutoff` [R], `p_adjust_method` [K], `random_seed` [U], `enrichit_seed` [R], `sample_size` [K], `n_perm_simple` [K], `score_type` [K], `report_na` [K] |

### `gene_annotation_db.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `gene_annotation_db.build_gene_annotation_db` | `source_path` [K], `db_path` [K], `*`, `species` [K], `source_version` [K], `overwrite` [B], `uniprot_path` [K], `uniprot_reviewed_path` [K], `uniprot_version` [K] |
| `gene_annotation_db.map_gene_ids` | `ids` [K], `*`, `from_type` [K], `to_type` [K], `species` [K], `db_path` [K] |
| `gene_annotation_db.convert_gene_ids` | `ids` [K], `*`, `db_path` [K], `species` [K], `from_type` [K], `strip_ensembl_version` [K], `target_species` [K], `orthology_db_path` [K] |
| `gene_annotation_db.convert_gene_ids_to_symbol` | `data` [K], `*`, `species` [K], `gene_column` [K], `from_type` [K], `ambiguous` [K], `db_path` [K], `inplace` [B], `reference_policy` [K] |
| `gene_annotation_db.build_gene_homology_db` | `homology_path` [K], `crossrefs_path` [K], `phenotype_path` [K], `db_path` [K], `*`, `manifest_path` [K], `overwrite` [B] |

### `gene_score_correlation.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `gene_score_correlation.correlate_gene_scores` | `cell_scores` [K], `*`, `score_names` [K], `groupby` [R], `sample_column` [K], `correlation_method` [K], `facet_column` [K] |
| `gene_score_correlation.calculate_gene_score_correlation` | `data` [K], `gene_vec1` [K], `gene_vec2` [K], `*`, `score_names` [K], `source` [B], `groupby` [R], `sample_column` [K], `correlation_method` [K], `max_rank` [K], `facet_column` [K] |

### `gene_score_correlation_plotting.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `gene_score_correlation_plotting.plot_gene_score_correlation` | `result` [K], `*`, `sample_level` [K], `plot_n_columns` [K] |

### `gsea_plotting.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `gsea_plotting.prepare_preranked_gsea_curve` | `ranking` [K], `*`, `gene_sets` [K], `gene_set_id` [K], `weight` [K], `gsea_result` [K], `result_format` [K] |
| `gsea_plotting.plot_preranked_gsea_gene` | `curve` [K], `*`, `gene_set_id` [K], `gene_id` [K], `gene_label` [K], `gene_symbol` [K], `species` [K], `show_pvalue` [K], `symbol_map` [K] |

### `gsva_analysis.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `gsva_analysis.run_gsva` | `expression` [K], `*`, `gene_sets` [K], `kcdf` [K], `weight` [K], `mx_diff` [K], `abs_rnk` [K], `min_gene_set_size` [R], `max_gene_set_size` [R], `random_seed` [R], `n_jobs` [R], `duplicate_genes` [K] |
| `gsva_analysis.compare_gsva_groups` | `gsva_scores` [K], `sample_metadata` [U], `comparisons` [K], `*`, `adjusted_p_value_cutoff` [K], `sample_column` [K], `groupby` [R], `pathway_column` [K] |
| `gsva_analysis.compare_score_conditions` | `scores` [K], `*`, `sample_metadata` [K], `condition` [K], `biological_unit` [K], `reference` [K], `contrast` [K], `design` [K], `descriptive` [K], `memory_budget_mb` [K] |

### `marker_similarity.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `marker_similarity.compare_marker_sets` | `query` [K], `reference` [K], `*`, `background` [K], `adjusted_p_value_cutoff` [R], `min_fraction` [K], `top_n` [K] |

### `monocle2_beam.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `monocle2_beam.build_monocle2_branch_dataset` | `trajectory` [K], `counts` [K], `*`, `size_factors` [K], `gene_ids` [K], `cell_ids` [K], `branch_point` [K], `branch_states` [K], `branch_labels` [K], `progenitor_method` [K], `stretch` [K], `count_mode` [B] |
| `monocle2_beam.run_monocle2_branch_test` | `branch_dataset` [K], `*`, `dispersion_function` [K], `df` [K], `grid_points` [K], `max_iter` [K], `tol` [K] |
| `monocle2_beam.identify_monocle2_branch_genes` | `trajectory` [K], `counts` [K], `*`, `state_values` [K], `dispersion_function` [K], `size_factors` [K], `gene_ids` [K], `cell_ids` [K], `branch_point` [K], `fold_change_cutoff` [R], `adjusted_p_value_cutoff` [K], `pseudocount` [K], `group_names` [K], `count_mode` [B], `genes` [U], `state_column` [K], `gene_detection_minimum_expression` [K] |

### `monocle2_branch_metrics.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `monocle2_branch_metrics.calculate_monocle2_abcs` | `source` [B], `*`, `n_grid_points` [R], `grid` [K], `mode` [K], `branches` [K], `dispersion_function` [K] |
| `monocle2_branch_metrics.calculate_monocle2_ilrs` | `source` [B], `*`, `n_grid_points` [R], `grid` [K], `limit` [K], `mode` [K], `branches` [K], `output_type` [K], `ancestor_anchor` [K], `dispersion_function` [K] |
| `monocle2_branch_metrics.detect_monocle2_bifurcation_points` | `ilrs` [K], `*`, `threshold` [K], `detect_all` [K], `return_cross_point` [K], `ancestor_anchor` [K] |

### `monocle2_clustering.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `monocle2_clustering.prepare_monocle2_knn_graph` | `embedding` [K], `metadata` [K], `*`, `cell_ids` [K], `k` [K], `weight` [K], `neighbors` [K], `max_memory_bytes` [B] |
| `monocle2_clustering.cluster_monocle2_cells` | `embedding` [K], `metadata` [K], `*`, `method` [K], `cell_ids` [K], `k` [K], `weight` [K], `louvain_iter` [K], `resolution` [R], `random_seed` [R], `explicit_cluster` [R], `principal_result` [K], `counts` [K], `ordering_genes` [K], `n_clusters` [R], `max_memory_bytes` [B], `ddrtree_options` [K], `graph_result` [K] |

### `monocle2_differential.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `monocle2_differential.run_monocle2_differential_gene_test` | `counts` [K], `metadata` [K], `*`, `cell_type_column` [K], `size_factors` [K], `dispersion_function` [K], `gene_ids` [K], `cell_ids` [K], `relative_expression` [K], `count_mode` [K] |
| `monocle2_differential.compare_monocle2_groups` | `counts` [K], `metadata` [K], `*`, `group_1` [K], `group_2` [K], `size_factors` [K], `dispersion_function` [K], `cell_type_column` [K], `state_column` [K], `group_1_name` [K], `group_2_name` [K], `fold_change_cutoff` [R], `adjusted_p_value_cutoff` [K], `pseudocount` [K], `gene_ids` [K], `cell_ids` [K], `relative_expression` [K], `count_mode` [B] |
| `monocle2_differential.compare_monocle2_states` | `counts` [K], `metadata` [K], `*`, `state_values` [K], `size_factors` [K], `dispersion_function` [K], `genes` [U], `state_column` [K], `fold_change_cutoff` [R], `gene_detection_minimum_expression` [K], `adjusted_p_value_cutoff` [K], `group_1_name` [K], `group_2_name` [K], `pseudocount` [K], `gene_ids` [K], `cell_ids` [K], `relative_expression` [K], `count_mode` [B] |
| `monocle2_differential.add_monocle2_custom_group` | `data` [R], `state_to_group` [K], `*`, `output_column` [K], `default_group_label` [K], `state_column` [K], `overwrite` [B], `inplace` [B] |
| `monocle2_differential.select_monocle2_ordering_genes` | `prepared` [K], `*`, `cell_type_column` [K], `mean_expression_cutoff` [K], `dispersion_threshold_multiplier` [K], `max_variable_genes_for_de_test` [K], `adjusted_p_value_cutoff` [K], `relative_expression` [K], `count_mode` [B] |

### `monocle2_heatmap.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `monocle2_heatmap.prepare_monocle2_pseudotime_heatmap` | `source` [B], `metadata` [K], `*`, `genes` [U], `size_factors` [K], `dispersion_function` [K], `gene_ids` [K], `cell_ids` [K], `n_grid_points` [R], `grid` [K], `df` [K], `relative_expression` [K], `count_mode` [B], `pseudocount` [K], `scale_min` [K], `scale_max` [K], `cluster_rows` [K], `n_clusters` [R], `hclust_method` [K], `symbols` [K] |
| `monocle2_heatmap.prepare_monocle2_branched_heatmap` | `source` [B], `*`, `genes` [U], `dispersion_function` [K], `n_grid_points` [R], `grid` [K], `mode` [K], `branches` [K], `ancestor_anchor` [K], `pseudocount` [K], `scale_min` [K], `scale_max` [K], `cluster_rows` [K], `n_clusters` [R], `hclust_method` [K], `symbols` [K] |
| `monocle2_heatmap.plot_monocle2_heatmap` | `prepared` [K], `*`, `show_gene_names` [K] |

### `monocle2_ica_ordering.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `monocle2_ica_ordering.order_monocle2_ica_cells` | `embedding` [K], `metadata` [K], `*`, `n_paths` [R], `root_cell` [K], `root_state` [K], `previous` [K], `reverse` [K], `max_permutations` [K], `max_nodes` [K], `max_memory_bytes` [B] |

### `monocle2_models.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `monocle2_models.fit_monocle2_models` | `expression` [K], `metadata` [K], `formula` [K], `*`, `family` [K], `size` [K], `dispersion_function` [K], `size_factors` [K], `relative_expression` [K], `trials` [K], `censor_limit` [K], `gene_ids` [K], `cell_ids` [K], `allow_extrapolation` [K], `max_iter` [K], `tol` [K], `max_dense_bytes` [B] |
| `monocle2_models.predict_monocle2_models` | `result` [K], `newdata` [K], `*`, `response_type` [K], `max_dense_bytes` [B] |
| `monocle2_models.run_monocle2_model_tests` | `expression` [K], `metadata` [K], `full_formula` [K], `reduced_formula` [K], `*`, `return_detail` [K], `fdr_cutoff` [R], `**kwargs` [K] |

### `monocle2_plotting.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `monocle2_plotting.plot_monocle2_gene_trends` | `expression` [K], `cell_metadata` [K], `feature_metadata` [K], `gene_ids` [K], `state_values` [K], `*`, `color_column` [K], `trend_mode` [K], `free_y_scale` [K], `point_size` [K], `point_alpha` [K], `smooth_method` [K], `gam_k` [K], `line_width` [K], `show_curve_outline` [K], `show_point_legend` [K], `point_colors` [K], `line_colors` [K], `overall_curve_color` [K], `cell_id_column` [K], `pseudotime_column` [K], `state_column` [K], `gene_name_column` [K], `gam_weight_column` [K], `facet_column` [K] |

### `monocle2_preprocessing.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `monocle2_preprocessing.calculate_monocle2_n_centers` | `n_cells` [K] |
| `monocle2_preprocessing.select_monocle2_hvgs` | `feature_stats` [K], `*`, `mean_expression_cutoff` [K], `dispersion_threshold_multiplier` [K], `relax_if_fewer_than` [K] |
| `monocle2_preprocessing.prepare_monocle2` | `counts` [K], `metadata` [K], `*`, `ordering_genes` [K], `gene_ids` [K], `cell_ids` [K], `min_expression` [K], `min_cells` [K], `lower_detection_limit` [K], `dispersion_min_cells` [K], `remove_outliers` [K], `count_mode` [B], `relative_expression` [K], `pseudo_expression` [K], `scaling` [K], `max_memory_bytes` [B] |

### `monocle2_reduction.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `monocle2_reduction.variance_stabilize_monocle2_expression` | `expression` [K], `*`, `asympt_disp` [K], `extra_pois` [K], `size_factors` [K], `expression_matrix` [K], `round_vals` [K], `genes` [U], `gene_ids` [K], `cell_ids` [K], `max_memory_bytes` [B] |
| `monocle2_reduction.prepare_monocle2_expression` | `expression` [K], `metadata` [K], `*`, `size_factors` [K], `normalization_method` [R], `asympt_disp` [K], `extra_pois` [K], `relative_expression` [K], `pseudo_expression` [K], `residual_formula` [K], `scaling` [K], `round_vals` [K], `genes` [U], `gene_ids` [K], `cell_ids` [K], `max_memory_bytes` [B] |
| `monocle2_reduction.reduce_monocle2_dimension` | `prepared` [K], `*`, `method` [K], `n_components` [U], `random_seed` [R], `n_dims` [R], `algorithm` [K], `fun` [K], `alpha` [K], `row_norm` [K], `max_iter` [K], `tol` [K], `perplexity` [K], `tsne_init` [K], `learning_rate` [K], `early_exaggeration` [K], `max_memory_bytes` [B] |

### `monocle2_smooth.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `monocle2_smooth.fit_monocle2_fixed_size_nb_glm` | `design` [K], `response` [K], `size` [K], `*`, `max_iter` [K], `tol` [K] |
| `monocle2_smooth.run_monocle2_design_test` | `counts` [K], `metadata` [K], `*`, `condition_column` [K], `size_factors` [K], `dispersion_function` [K], `test` [K], `batch_column` [K], `numeric_covariates` [K], `pseudotime_column` [K], `df` [K], `gene_ids` [K], `cell_ids` [K], `relative_expression` [K], `count_mode` [K], `max_iter` [K], `tol` [K], `max_memory_bytes` [K] |
| `monocle2_smooth.fit_monocle2_gene_trends` | `counts` [K], `metadata` [K], `*`, `size_factors` [K], `dispersion_function` [K], `gene_ids` [K], `cell_ids` [K], `pseudotime_column` [K], `relative_expression` [K], `count_mode` [B], `df` [K], `grid_points` [K], `max_iter` [K], `tol` [K] |
| `monocle2_smooth.compare_monocle2_smooth_groups` | `counts` [K], `metadata` [K], `*`, `groupby` [R], `size_factors` [K], `dispersion_function` [K], `test` [K], `gene_ids` [K], `cell_ids` [K], `pseudotime_column` [K], `relative_expression` [K], `count_mode` [B], `df` [K], `grid_points` [K], `max_iter` [K], `tol` [K] |

### `monocle2_trajectory.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `monocle2_trajectory.run_monocle2_trajectory` | `counts` [K], `metadata` [K], `*`, `ordering_genes` [K], `gene_ids` [K], `cell_ids` [K], `min_expression` [K], `min_cells` [K], `lower_detection_limit` [K], `dispersion_min_cells` [K], `remove_outliers` [K], `count_mode` [B], `relative_expression` [K], `pseudo_expression` [K], `scaling` [K], `dimensions` [K], `n_principal_points` [K], `max_iter` [K], `sigma` [K], `lambda_value` [R], `gamma` [K], `tol` [K], `random_seed` [U], `root_cell` [K], `root_state` [K], `reverse` [K], `max_memory_bytes` [B], `cell_type_column` [K], `mean_expression_cutoff` [K], `dispersion_threshold_multiplier` [K], `max_variable_genes_for_de_test` [K], `adjusted_p_value_cutoff` [K], `normalization_method` [R], `residual_formula` [K], `asympt_disp` [K], `extra_pois` [K] |
| `monocle2_trajectory.order_monocle2_cells` | `ddrtree_result` [K], `metadata` [K], `*`, `cell_ids` [K], `root_cell` [K], `root_state` [K], `reverse` [K], `max_memory_bytes` [B] |

### `monocle2_volcano_plotting.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `monocle2_volcano_plotting.prepare_monocle2_branch_volcano` | `differential_result` [K], `group_1_name` [K], `group_2_name` [K], `*`, `highlighted_genes` [K], `fold_change_cutoff` [R], `adjusted_p_value_cutoff` [K], `facet_column` [K] |
| `monocle2_volcano_plotting.plot_monocle2_branch_volcano` | `table` [K] |

### `monocle3_alignment.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `monocle3_alignment.align_monocle3_cds` | `data` [R], `*`, `reduction` [R], `alignment_group` [K], `alignment_k` [K], `residual_model_formula_str` [K], `batch_order` [K], `output_key` [K], `result_key` [K], `inplace` [K] |

### `monocle3_clustering.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `monocle3_clustering.compute_monocle3_partitions` | `graph` [K], `membership` [K], `*`, `adjusted_p_value_cutoff` [R] |
| `monocle3_clustering.cluster_monocle3_cells` | `data` [R], `*`, `reduction` [R], `k` [K], `cluster_method` [K], `n_iter` [R], `resolution` [K], `partition_adjusted_p_value_cutoff` [R], `weight` [K], `metric` [K], `random_seed` [R], `cluster_column` [K], `partition_column` [K], `result_key` [K], `max_memory_bytes` [K], `inplace` [K] |

### `monocle3_gene_modules.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `monocle3_gene_modules.find_monocle3_gene_modules` | `data` [R], `*`, `preprocessing_key` [K], `k` [K], `umap_n_neighbors` [K], `umap_metric` [K], `umap_min_dist` [K], `resolution` [K], `leiden_iter` [K], `partition_adjusted_p_value_cutoff` [R], `random_seed` [R], `inplace` [K], `result_key` [K] |
| `monocle3_gene_modules.aggregate_monocle3_gene_expression` | `data` [R], `gene_groups` [K], `cell_groups` [K], `*`, `counts_layer` [K], `size_factor_column` [K], `normalization_method` [R], `pseudocount` [K], `gene_agg_fun` [K], `cell_agg_fun` [K], `scale_agg_values` [K], `min_agg_value` [K], `max_agg_value` [K], `max_dense_bytes` [K] |

### `monocle3_graph_test.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `monocle3_graph_test.compute_monocle3_graph_weights` | `data` [R], `*`, `reduction` [R], `neighbor_graph` [K], `k` [K] |
| `monocle3_graph_test.compute_monocle3_spatial_statistic` | `values` [K], `weights` [K], `*`, `method` [K], `alternative` [K] |
| `monocle3_graph_test.run_monocle3_graph_test` | `data` [R], `*`, `counts_layer` [K], `reduction` [R], `neighbor_graph` [K], `k` [K], `method` [K], `alternative` [K], `size_factor_column` [K], `expression_transform` [K] |

### `monocle3_models.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `monocle3_models.fit_monocle3_models` | `data` [R], `model_formula_str` [K], `*`, `counts_layer` [K], `expression_family` [K], `size_factor_column` [K], `use_size_factors` [K], `offset` [K], `nb_size` [K], `inflation_formula_str` [K], `max_iter` [K], `tol` [K] |
| `monocle3_models.get_monocle3_coefficient_table` | `result` [K] |
| `monocle3_models.evaluate_monocle3_fits` | `result` [K] |
| `monocle3_models.compare_monocle3_models` | `full` [K], `reduced` [K] |
| `monocle3_models.predict_monocle3_models` | `result` [K], `newdata` [K], `*`, `offset` [K], `response_type` [K] |

### `monocle3_preprocessing.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `monocle3_preprocessing.preprocess_monocle3_cds` | `data` [R], `*`, `counts_layer` [K], `method` [K], `n_dims` [R], `normalization_method` [R], `use_genes` [K], `scaling` [K], `random_seed` [R], `output_key` [K], `size_factor_column` [K], `result_key` [K], `inplace` [K] |
| `monocle3_preprocessing.reduce_monocle3_dimension` | `data` [R], `*`, `reduction` [R], `output_key` [K], `result_key` [K], `n_neighbors` [K], `min_dist` [K], `metric` [K], `n_dims` [R], `random_seed` [R], `inplace` [K] |

### `monocle3_trajectory.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `monocle3_trajectory.fit_monocle3_simpleppt` | `embedding` [K], `initial_centers` [K], `*`, `max_iter` [K], `tolerance` [K], `gamma` [K], `sigma` [K] |
| `monocle3_trajectory.map_seurat_umap_to_monocle3` | `data` [R], `umap_coordinates_file` [K], `*`, `overwrite` [B], `inplace` [B] |
| `monocle3_trajectory.learn_monocle3_graph` | `data` [K], `*`, `reduction` [K], `partitions` [K], `clusters` [K], `n_centers` [K], `random_seed` [R], `max_iter` [K], `tolerance` [K], `gamma` [K], `sigma` [K], `close_loop` [K], `prune_graph` [K], `minimal_branch_len` [K], `euclidean_distance_ratio` [K], `geodesic_distance_ratio` [K], `fdr_cutoff` [R], `nn_k` [K], `orthogonal_proj_tip` [K], `inplace` [B], `overwrite` [B] |
| `monocle3_trajectory.order_monocle3_cells` | `data` [K], `*`, `root_cells` [K], `root_pr_nodes` [K], `inplace` [B], `overwrite` [B] |
| `monocle3_trajectory.plot_monocle3_graph` | `graph` [K], `ordering` [K] |

### `monocle_trajectory_plotting.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `monocle_trajectory_plotting.prepare_monocle_trajectory` | `coordinates` [K], `metadata` [K], `*`, `nodes` [K], `edges` [K], `root_nodes` [K] |
| `monocle_trajectory_plotting.plot_monocle2_trajectory` | `prepared` [K], `color_column` [K], `*`, `color_order` [K], `color_values` [K], `facet_column` [K], `facet_order` [K], `point_order` [K], `facet_by_color_column` [K] |
| `monocle_trajectory_plotting.plot_monocle3_trajectory` | `prepared` [K], `color_column` [K], `*`, `facet_column` [K], `facet_n_columns` [K], `color_order` [K], `color_values` [K], `reduction_method` [K], `point_size` [K], `show_trajectory_graph` [K], `trajectory_graph_color` [K], `trajectory_graph_segment_size` [K], `label_cell_groups` [K], `label_leaves` [K], `label_branch_points` [K], `label_principal_points` [K], `graph_label_size` [K], `cluster_column` [K] |
| `monocle_trajectory_plotting.plot_monocle_trajectory` | `prepared` [K], `*`, `method` [K], `color_column` [K], `**kwargs` [K] |

### `nichenet_prior.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `nichenet_prior.download_nichenet_prior` | `*`, `species` [K], `cache_dir` [K], `source_dir` [K], `overwrite` [B] |
| `nichenet_prior.load_nichenet_prior` | `*`, `species` [K], `cache_dir` [K] |

### `object_display.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `object_display.glimpse` | `obj` [K], `*`, `max_items` [K], `max_columns` [K], `width` [K] |

### `object_io.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `object_io.read_sc_objects` | `paths` [K], `*`, `object_names` [K], `assay` [B], `counts_layer` [K], `data_layer` [K], `scale_layer` [K], `x` [K], `reductions` [K], `feature_policy` [K], `rscript` [K], `timeout` [K] |
| `object_io.create_sc_object` | `counts` [K], `*`, `obs` [K], `var` [K], `obs_ids` [K], `feature_ids` [U], `data_type` [K], `value_type` [K] |
| `object_io.read_sc_object` | `path` [B], `*`, `data_type` [K], `format` [K], `object_name` [K], `assay` [B], `source_kind` [K], `rscript` [K], `timeout` [K], `matrix_file` [K], `feature_file` [K], `barcode_file` [K], `metadata_file` [K], `orientation` [K], `metadata_id_column` [K], `counts_layer` [K], `data_layer` [K], `scale_layer` [K], `x` [K], `reductions` [K], `feature_policy` [K], `value_type` [K], `samples` [U], `gene_column` [K], `**platform_options` [K] |

### `overrepresentation.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `overrepresentation.add_enrichment_gene_symbols` | `enrichment_table` [K], `*`, `species` [K], `gene_id_column` [K], `gene_symbol_column` [R] |
| `overrepresentation.enrich_gene_sets` | `gene_list` [K], `*`, `gene_sets` [K], `background` [K], `min_gene_set_size` [R], `max_gene_set_size` [R] |
| `overrepresentation.run_overrepresentation_analysis` | `marker_table` [K], `*`, `pathway_database` [K], `species` [K], `log2_fc_cutoff` [K], `adjusted_p_value_cutoff` [K], `top_n` [R], `ontology` [K], `simplify_go` [K], `simplify_cutoff` [K], `cluster_column` [K], `gene_column` [K], `adjusted_p_value_column` [K], `log2_fc_column` [K], `p_value_cutoff` [K], `q_value_cutoff` [K], `min_gene_set_size` [K], `max_gene_set_size` [K], `universe_genes` [K] |

### `pipeline.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `pipeline.compile_pipeline` | `source` [B], `filename` [K] |
| `pipeline.exec_pipeline` | `source` [B], `namespace` [K], `filename` [K] |
| `pipeline.main` | 无参数 |

### `pipeline_interactive.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `pipeline_interactive.enable_pipeline` | `shell` [K] |
| `pipeline_interactive.disable_pipeline` | `shell` [K] |
| `pipeline_interactive.pipeline_enabled` | `shell` [K] |

### `preranked_gsea.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `preranked_gsea.run_preranked_gsea` | `ranking` [K], `*`, `gene_sets` [K], `min_gene_set_size` [R], `max_gene_set_size` [R], `n_permutations` [R], `weight` [K], `random_seed` [R], `n_jobs` [R] |

### `pseudobulk_design.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `pseudobulk_design.build_pseudobulk_design` | `samples` [U], `*`, `condition` [K], `biological_unit` [K], `design_mode` [K], `categorical_references` [K], `numeric_terms` [K], `interactions` [K], `subject_reference` [K], `sample_column` [R], `groupby` [R] |
| `pseudobulk_design.run_pseudobulk_design_de` | `adata` [K], `*`, `source` [B], `group` [K], `condition` [K], `biological_unit` [K], `design_mode` [K], `design` [K], `contrast` [K], `sample_column` [R], `groupby` [R], `min_count` [K], `min_samples` [K], `alpha` [K], `max_values` [K] |

### `pseudotime_composition_plotting.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `pseudotime_composition_plotting.plot_monocle2_pseudotime_composition_breakpoints` | `prepared` [K], `*`, `color_column` [K], `pseudotime_column` [K], `max_bins` [K], `color_order` [K], `color_values` [K], `facet_column` [K], `point_order` [K], `facet_by_color_column` [K], `mark_boundary_cells` [K], `marker_merge_distance` [K], `state_column` [K], `binning` [K], `auto_merge` [K], `bin_candidates` [K], `min_cells_candidates` [K], `sample_column` [K] |

### `r_object_bridge.py`

无顶层非下划线函数。

### `reference_mapping_validation.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `reference_mapping_validation.apply_reference_mapping_rule` | `predictions` [K], `*`, `rule` [K] |
| `reference_mapping_validation.summarize_reference_mapping` | `predictions` [K] |
| `reference_mapping_validation.evaluate_reference_mapping` | `data` [K], `*`, `donor_column` [R], `label_column` [R], `genes` [U], `source` [B], `expression_scale` [B], `n_components` [U], `k` [K], `random_seed` [R], `max_dense_bytes` [B], `train_donors` [K], `calibration_donors` [K], `evaluation_donors` [K], `thresholds` [K], `max_empirical_error` [K], `withheld_label` [K], `batch_size` [K] |

### `sample_analysis.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `sample_analysis.summarize_composition` | `adata` [K], `*`, `sample_column` [R], `groupby` [U], `samples` [U], `groups` [K], `denominator` [K], `missing` [K], `format` [K] |
| `sample_analysis.aggregate_pseudobulk` | `adata` [K], `*`, `sample_column` [R], `groupby` [U], `source` [B], `samples` [U], `groups` [K], `min_cells` [K], `missing` [K] |
| `sample_analysis.check_sample_design` | `samples` [U], `*`, `condition` [K], `biological_unit` [K], `sample_column` [R], `categorical_covariates` [K], `numeric_covariates` [K], `pair_column` [R], `reference` [K] |

### `sample_differential_abundance.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `sample_differential_abundance.run_sample_differential_abundance` | `adata` [K], `*`, `sample_column` [R], `groupby` [U], `samples` [U], `condition` [K], `biological_unit` [K], `reference` [K], `contrast` [K], `pair_column` [R], `categorical_covariates` [K], `numeric_covariates` [K], `groups` [K], `denominator` [K], `missing` [K], `alpha` [K] |

### `sc_ambient_rna.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `sc_ambient_rna.estimate_ambient_profile` | `raw` [B], `*`, `source` [B], `capture_column` [R], `raw_unfiltered` [K], `counts_source` [B], `called_cells` [K], `soup_range` [K] |
| `sc_ambient_rna.estimate_ambient_contamination` | `cells` [K], `*`, `profile` [K], `negative_gene_sets` [K], `cell_mask` [K], `source` [B], `capture_column` [R], `counts_source` [B] |
| `sc_ambient_rna.auto_estimate_ambient_contamination` | `cells` [K], `*`, `profile` [K], `source` [B], `capture_column` [R], `cluster_column` [R], `counts_source` [B], `tfidf_min` [K], `soup_quantile` [K], `max_markers` [K], `marker_fdr_cutoff` [R], `expression_cut` [K], `maximum_contamination` [K], `rho_fdr_cutoff` [R], `prior_rho` [K], `prior_sd` [K], `credible_level` [K], `min_cluster_cells` [K], `min_expected` [K], `min_evidence` [K], `max_dense_bytes` [B] |
| `sc_ambient_rna.correct_ambient_counts` | `cells` [K], `*`, `profile` [K], `contamination` [K], `source` [B], `capture_column` [R], `counts_source` [B], `cluster_column` [R], `round_to_int` [K], `random_seed` [R], `max_dense_bytes` [B] |

### `sc_anchor_transfer.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `sc_anchor_transfer.find_transfer_anchors` | `reference` [K], `query` [K], `*`, `features` [U], `reference_source` [K], `query_source` [K], `normalization_method` [K], `reduction` [K], `expression_scale` [B], `n_pcs` [R], `k_anchor` [K], `k_score` [K], `k_filter` [K], `l2_norm` [K], `nn_method` [K], `approx_pca` [K], `max_dense_bytes` [B] |
| `sc_anchor_transfer.run_seurat_label_transfer` | `reference` [K], `reference_label_column` [K], `query` [K], `*`, `features` [U], `reference_source` [K], `query_source` [K], `expression_scale` [B], `return_type` [K], `metadata_prefix` [K], `overwrite` [B], `min_prediction_score` [K], `min_score_margin` [K], `rejection_label` [K], `inplace` [B], `n_pcs` [R], `k_anchor` [K], `k_score` [K], `k_filter` [K], `k_weight` [K], `sd_weight` [K], `max_dense_bytes` [B], `reduction` [K], `weight_reduction` [K] |
| `sc_anchor_transfer.transfer_anchor_labels` | `anchor_set` [K], `reference_labels` [K], `*`, `k_weight` [K], `sd_weight` [K], `weight_reduction` [K], `l2_norm` [K], `max_dense_bytes` [B] |

### `sc_annotated_heatmap.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `sc_annotated_heatmap.plot_annotated_heatmap` | `adata` [K], `*`, `features` [U], `sort_by` [K], `source` [B], `annotation_columns` [K], `annotation_colors` [K], `limits` [K], `colors` [K], `cluster_rows` [K], `cluster_columns` [K], `show_column_names` [K], `row_font_size` [K] |

### `sc_annotation.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `sc_annotation.annotate_seurat_clusters` | `data` [R], `cluster_column` [K], `cluster_annotations` [K], `*`, `annotation_column` [K], `unmatched_value` [K], `overwrite` [B], `inplace` [B] |
| `sc_annotation.annotate_cells_manual` | `data` [K], `*`, `groupby` [U], `mapping` [K], `column` [K], `evidence` [K], `unmapped` [K], `uncertain_label` [K], `overwrite` [B], `inplace` [B] |
| `sc_annotation.summarize_celltype_qc` | `data` [K], `*`, `sample_column` [R], `cell_type_column` [R], `qc_flag_column` [K], `qc_review_column` [K], `qc_missing_column` [K], `doublet_column` [K], `missing` [K] |

### `sc_annotation_transfer.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `sc_annotation_transfer.transfer_cell_labels` | `data` [K], `source` [B], `*`, `columns` [K], `overwrite` [B], `unmatched` [K], `source_only` [K], `missing_labels` [K], `inplace` [B], `output_column` [K], `fallback_column` [K] |

### `sc_aucell_thresholds.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `sc_aucell_thresholds.explore_aucell_thresholds` | `auc` [K], `*`, `random_seed` [R], `threshold_p_value` [K], `smallest_pop_percent` [K], `dens_adjust` [K] |

### `sc_cell_calling.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `sc_cell_calling.call_droplet_cells` | `data` [K], `*`, `raw_droplets` [K], `source` [B], `library_column` [U], `lower` [K], `retain` [K], `null_model` [K], `n_iter` [R], `random_seed` [R], `batch_size` [K], `test_ambient` [K] |
| `sc_cell_calling.select_droplet_cells` | `result` [K], `*`, `fdr_cutoff` [R] |

### `sc_cell_cycle.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `sc_cell_cycle.add_module_score` | `data` [K], `*`, `source` [B], `features` [U], `pool` [K], `n_bins` [K], `n_ctrl` [K], `random_seed` [R], `split_column` [K], `overwrite` [B], `inplace` [B] |
| `sc_cell_cycle.score_cell_cycle` | `data` [K], `*`, `source` [B], `species` [K], `s_genes` [K], `g2m_genes` [K], `n_ctrl` [K], `n_bins` [K], `random_seed` [R], `split_column` [K], `overwrite` [B], `inplace` [B] |

### `sc_cellchat.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `sc_cellchat.validate_resource` | `resource` [K] |
| `sc_cellchat.infer_cellchat_communication` | `data` [K], `*`, `source` [B], `groupby` [U], `species` [K], `resource` [K], `n_boot` [R], `random_seed` [R], `aggregator` [K], `kh` [R], `hill_n` [K], `threshold` [K], `memory_budget_mb` [B], `population_size` [K], `min_cells_per_group` [R] |
| `sc_cellchat.infer_cellchat_native` | `data` [K], `*`, `selection` [K], `source` [B], `groupby` [U], `species` [K], `**kwargs` [K] |
| `sc_cellchat.summarize_cellchat_pathways` | `result` [K] |
| `sc_cellchat.summarize_cellchat_network` | `result` [K] |

### `sc_cellphonedb.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `sc_cellphonedb.run_cellphonedb_statistical` | `data` [K], `*`, `source` [B], `groupby` [U], `species` [K], `counts_data` [K], `database_zip` [K], `n_permutations` [R], `threshold` [K], `p_value_cutoff` [R], `n_jobs` [R], `random_seed` [R], `memory_budget_mb` [B] |
| `sc_cellphonedb.tidy_cellphonedb_interactions` | `significant_means` [K], `*`, `separator` [K] |
| `sc_cellphonedb.plot_cellphonedb_interactions` | `interactions` [K], `*`, `top_n` [K], `ax` [K] |

### `sc_cluster_visualization.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `sc_cluster_visualization.summarize_cluster_transitions` | `data` [K], `*`, `prefix` [K], `reduction` [R], `dims` [K] |

### `sc_clustering.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `sc_clustering.run_clustering` | `data` [K], `*`, `reduction` [R], `resolutions` [K], `n_pcs` [K], `neighbors_key` [K], `cluster_prefix` [K], `umap_key` [K], `n_neighbors` [K], `min_dist` [K], `spread` [K], `random_seed` [R], `default_resolution` [K], `identity_column` [K], `overwrite` [B], `inplace` [B] |

### `sc_clustree_plotting.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `sc_clustree_plotting.prepare_clustree_overlay` | `data` [K], `*`, `prefix` [K], `reduction` [K], `components` [K], `library_column` [U] |
| `sc_clustree_plotting.plot_seurat_clustree_overlay` | `prepared` [K], `*`, `point_alpha` [K], `point_size` [K], `prop_filter` [K], `label_nodes` [K], `label_size` [K], `node_size_range` [K], `edge_width` [K], `title` [K], `base_size` [K], `stretch` [K] |

### `sc_composition_plotting.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `sc_composition_plotting.prepare_seurat_cell_type_percentage` | `metadata` [K], `groupby` [R], `cell_type_column` [K], `*`, `group_order` [K], `cell_type_order` [K], `facet_column` [K] |
| `sc_composition_plotting.plot_seurat_cell_type_percentage` | `prepared` [K], `*`, `color_values` [K], `show_value` [K], `show_line` [K], `bar_width` [K], `legend_position` [K], `title` [K] |

### `sc_dotplot.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `sc_dotplot.prepare_seurat_dotplot` | `data` [R], `*`, `source` [B], `cell_type_column` [K], `features` [U], `additional_features` [K], `group_order` [K], `input_scale` [B], `scale` [K], `scale_min` [K], `scale_max` [K], `sort_by_percent` [K], `facet_column` [K], `feature_label` [K] |
| `sc_dotplot.plot_seurat_dotplot` | `table` [K], `*`, `point_size` [K], `legend_position` [K], `x_axis_text_angle` [K], `title` [K], `color_values` [K] |

### `sc_doublets.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `sc_doublets.run_scrublet` | `data` [K], `*`, `source` [B], `library_column` [U], `n_prin_comps` [K], `n_neighbors` [K], `sim_doublet_ratio` [K], `expected_doublet_rate` [K], `threshold` [K], `min_cells` [K], `random_seed` [R], `overwrite` [B], `inplace` [B] |
| `sc_doublets.run_scdblfinder` | `data` [K], `*`, `source` [B], `library_column` [U], `expected_doublet_rate` [K], `cluster_column` [R], `n_features` [K], `n_components` [U], `n_artificial` [K], `n_iter` [R], `min_cells` [K], `random_seed` [R], `n_jobs` [U], `overwrite` [B], `inplace` [B] |
| `sc_doublets.remove_doublets` | `data` [K], `*`, `method` [K], `unassessed` [K], `inplace` [B] |

### `sc_embedding_plotting.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `sc_embedding_plotting.prepare_seurat_umap` | `adata` [K], `*`, `reduction` [R], `cell_type_column` [K], `features` [U], `source` [B], `split_by` [K], `split_levels` [K], `filter_unassigned` [K], `order` [K], `facet_column` [K] |
| `sc_embedding_plotting.plot_seurat_umap` | `prepared` [K], `*`, `point_size` [K], `point_alpha` [K], `color_values` [K], `expression_range` [K], `expression_colors` [K], `label_repel` [K], `show_counts` [K], `count_position` [K], `axis_labels` [K], `facet_n_columns` [K], `legend_position` [K], `plot_n_columns` [K] |

### `sc_expression_comparison.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `sc_expression_comparison.summarize_celltype_state_expression` | `data` [K], `*`, `source` [B], `group_1` [K], `group_2` [K], `cell_type_column` [K], `state_column` [K], `sample_column` [K], `expression_scale` [B], `normalization_method` [R], `size_factor_column` [K], `pseudocount` [K], `feature_ids` [U], `max_values` [K] |
| `sc_expression_comparison.summarize_state_expression` | `data` [K], `*`, `source` [B], `state_values` [K], `state_column` [K], `sample_column` [K], `expression_scale` [B], `normalization_method` [R], `size_factor_column` [K], `pseudocount` [K], `feature_ids` [U], `max_values` [K] |

### `sc_features.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `sc_features.annotate_sc_features` | `data` [K], `*`, `species` [K], `from_type` [K], `strip_ensembl_version` [K], `qc_feature_sets` [K], `overwrite` [B], `inplace` [B] |

### `sc_input.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `sc_input.check_sc_input` | `data` [K], `*`, `source` [B], `sample_column` [K], `library_column` [U], `gene_symbol_column` [R], `species` [K], `cell_calling` [K] |

### `sc_integration.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `sc_integration.run_harmony` | `data` [K], `*`, `batch_column` [K], `reduction` [R], `key_added` [K], `random_seed` [R], `theta` [K], `lamb` [K], `sigma` [K], `n_clusters` [R], `max_iter_harmony` [K], `max_iter_kmeans` [K], `epsilon_harmony` [K], `epsilon_cluster` [K], `backend` [K], `overwrite` [B], `inplace` [B] |

### `sc_label_prediction.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `sc_label_prediction.predict_cell_labels` | `reference` [K], `query` [K], `*`, `label_column` [K], `reference_source` [K], `query_source` [K], `same_scale` [K], `scale_description` [K], `features` [U], `n_components` [U], `n_neighbors` [K], `min_support` [K], `max_dense_bytes` [B], `random_seed` [R], `min_score_margin` [K] |
| `sc_label_prediction.apply_cell_label_prediction` | `data` [K], `predictions` [K], `*`, `prefix` [K], `overwrite` [B], `inplace` [B] |
| `sc_label_prediction.fit_reference_mapping` | `reference` [K], `*`, `label_column` [R], `source` [B], `genes` [U], `expression_scale` [B], `n_components` [U], `random_seed` [R], `max_dense_bytes` [B] |
| `sc_label_prediction.map_query_labels` | `query` [K], `*`, `reference_model` [K], `source` [B], `expression_scale` [B], `k` [K], `min_support` [K], `max_distance` [K], `batch_size` [K], `max_dense_bytes` [B] |

### `sc_markers.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `sc_markers.find_all_markers` | `data` [R], `*`, `source` [B], `groupby` [U], `method` [K], `features` [U], `groups` [K], `logfc_threshold` [K], `min_pct` [K], `min_diff_pct` [K], `only_pos` [K], `max_cells_per_ident` [K], `random_seed` [U], `min_cells_group` [K], `return_thresh` [K], `pseudocount` [K], `base` [K], `adjusted_p_value_cutoff` [R], `final_min_log2_fc` [R], `final_min_pct_in_group` [K], `final_min_pct_difference` [K], `exclude_qc_genes` [K], `exclude_ensembl` [K], `top_n` [K], `sample_column` [K], `gene_symbol_column` [K] |
| `sc_markers.filter_all_markers` | `markers` [K], `*`, `adjusted_p_value_cutoff` [R], `final_min_log2_fc` [R], `final_min_pct_in_group` [K], `final_min_pct_difference` [K], `exclude_ensembl` [K], `exclude_qc_genes` [K], `qc_gene_pattern` [K], `qc_gene_names` [K], `top_n` [K] |
| `sc_markers.score_markers` | `data` [R], `*`, `source` [B], `groupby` [U], `features` [U] |
| `sc_markers.summarize_marker_consistency` | `data` [R], `*`, `source` [B], `groupby` [U], `sample_column` [K], `markers` [K], `min_cells` [K] |

### `sc_nichenet.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `sc_nichenet.predict_ligand_activities` | `gene_set` [R], `*`, `background_expressed_genes` [K], `ligand_target_matrix` [K], `potential_ligands` [K] |
| `sc_nichenet.get_weighted_ligand_target_links` | `ligand` [K], `*`, `gene_set` [R], `ligand_target_matrix` [K], `n` [K] |
| `sc_nichenet.prepare_ligand_target_visualization` | `ligand_target_df` [K], `*`, `ligand_target_matrix` [K], `cutoff` [K] |
| `sc_nichenet.get_weighted_ligand_receptor_links` | `best_upstream_ligands` [K], `*`, `expressed_receptors` [K], `lr_network` [K], `weighted_networks_lr_sig` [K] |
| `sc_nichenet.get_expressed_genes` | `data` [K], `*`, `source` [B], `groupby` [U], `cell_type` [K], `pct` [K] |
| `sc_nichenet.run_nichenet` | `data` [K], `*`, `source` [B], `groupby` [U], `receiver` [K], `condition_column` [K], `condition_oi` [K], `condition_reference` [K], `sender` [K], `species` [K], `prior` [K], `cache_dir` [K], `expression_pct` [K], `log2_fc_cutoff` [R], `regulation` [R], `filter_top_ligands` [K], `top_n_ligands` [K], `top_n_targets` [K], `cutoff_visualization` [K] |
| `sc_nichenet.process_table_to_ic` | `table` [K], `*`, `table_type` [K], `lr_network` [K], `senders_oi` [K], `receivers_oi` [K] |
| `sc_nichenet.generate_info_tables` | `data` [K], `*`, `source` [B], `groupby` [U], `senders_oi` [K], `receivers_oi` [K], `lr_network_filtered` [K], `condition_column` [K], `condition_oi` [K], `condition_reference` [K], `scenario` [K] |
| `sc_nichenet.generate_prioritization_tables` | `sender_receiver_info` [K], `*`, `sender_receiver_de` [K], `ligand_activities` [K], `lr_condition_de` [K], `prioritizing_weights` [K], `scenario` [K] |
| `sc_nichenet.plot_nichenet_ligand_target_heatmap` | `result_or_tables` [K], `*`, `color` [K], `legend_title` [K], `x_label` [K], `y_label` [K] |

### `sc_pseudotime_composition.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `sc_pseudotime_composition.select_pseudotime_composition_bins` | `data` [K], `*`, `pseudotime_column` [K], `groupby` [U], `sample_column` [K], `bin_candidates` [K], `min_cells_candidates` [K], `max_bins` [K], `auto_merge` [K], `group_order` [K] |
| `sc_pseudotime_composition.compare_pseudotime_composition_bin_sensitivity` | `data` [K], `*`, `pseudotime_column` [K], `groupby` [U], `sample_column` [K], `bin_candidates` [K], `min_cells_values` [K], `max_bins` [K], `auto_merge` [K], `group_order` [K] |
| `sc_pseudotime_composition.apply_pseudotime_composition_bins` | `data` [K], `*`, `binning` [K], `pseudotime_column` [K], `groupby` [U], `sample_column` [K], `group_order` [K] |

### `sc_qc.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `sc_qc.calculate_qc` | `data` [K], `*`, `source` [B], `overwrite` [B], `inplace` [B] |
| `sc_qc.calculate_gene_qc` | `data` [K], `*`, `source` [B], `overwrite` [B], `inplace` [B] |
| `sc_qc.calculate_qc_metrics` | `data` [K], `*`, `source` [B], `overwrite` [B], `inplace` [B] |
| `sc_qc.preview_qc` | `data` [K], `*`, `method` [K], `thresholds` [K], `qc_columns` [K], `batch_column` [K], `n_mads` [R], `directions` [K], `log_columns` [K], `min_cells` [K], `missing` [K] |
| `sc_qc.add_seurat_qc_metrics` | `data` [R], `*`, `source` [B], `species` [K], `mitochondrial_column` [K], `hemoglobin_column` [K], `ribosomal_column` [K], `preserve_existing_mitochondrial` [K], `overwrite` [B], `inplace` [B] |

### `sc_qc_filter.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `sc_qc_filter.filter_qc` | `data` [K], `*`, `method` [K], `thresholds` [K], `qc_columns` [K], `batch_column` [K], `n_mads` [R], `directions` [K], `log_columns` [K], `min_cells` [K], `missing` [K], `overwrite` [B], `inplace` [B], `return_type` [K] |
| `sc_qc_filter.preview_seurat_qc` | `data` [K], `*`, `qc_columns` [K], `batch_column` [K], `n_mads` [R], `directions` [K], `log_columns` [K] |
| `sc_qc_filter.filter_seurat_qc` | `data` [K], `*`, `qc_columns` [K], `batch_column` [K], `n_mads` [R], `directions` [K], `log_columns` [K], `return_table` [K], `overwrite` [B], `inplace` [B] |
| `sc_qc_filter.run_seurat_qc_report` | `data` [K], `*`, `sample_name` [K], `qc_columns` [K], `batch_column` [K], `n_mads` [R], `directions` [K], `log_columns` [K], `scatter_x` [K], `scatter_y` [K], `facet_column` [K], `overwrite` [B] |

### `sc_qc_flags.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `sc_qc_flags.flag_sc_qc` | `data` [K], `*`, `method` [K], `thresholds` [K], `qc_columns` [K], `batch_column` [K], `n_mads` [R], `directions` [K], `log_columns` [K], `min_cells` [K], `missing` [K], `review_metrics` [K], `overwrite` [B], `inplace` [B] |
| `sc_qc_flags.filter_flagged_cells` | `data` [K], `*`, `flag_column` [K], `review_column` [K], `exclude_review` [K], `sample_column` [K], `overwrite` [B], `inplace` [B] |
| `sc_qc_flags.summarize_cell_retention` | `data` [K], `*`, `sample_column` [K] |

### `sc_qc_plotting.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `sc_qc_plotting.prepare_seurat_qc_plots` | `metadata` [K], `qc_table` [K] |
| `sc_qc_plotting.plot_seurat_qc_scatter` | `table` [K], `*`, `x` [K], `y` [K], `point_size` [K], `point_alpha` [K], `facet_column` [K] |
| `sc_qc_plotting.plot_seurat_qc_metrics` | `table` [K], `*`, `qc_columns` [K], `batch_column` [K], `plot_type` [K], `facet_n_columns` [K], `point_size` [K], `point_alpha` [K], `random_seed` [R], `facet_column` [K] |

### `sc_regulon_annotation.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `sc_regulon_annotation.read_pyscenic_regulons` | `path` [B], `*`, `format` [K], `max_file_bytes` [K], `max_field_bytes` [K], `max_ast_nodes` [K], `max_ast_depth` [K], `max_edges` [K] |
| `sc_regulon_annotation.annotate_pyscenic_regulons` | `targets` [K], `*`, `gene_sets` [K], `background` [K], `regulon_names` [K], `min_target_genes` [K], `min_gene_set_size` [R], `max_gene_set_size` [R] |
| `sc_regulon_annotation.annotate_pyscenic_regulons_go_kegg` | `regulons` [K], `*`, `regulon_names` [K], `species` [K], `enrichment_type` [K], `p_value_cutoff` [R], `q_value_cutoff` [R], `top_n_terms` [K], `min_target_genes` [K], `gene_id_type` [K], `apply_cutoffs` [K] |

### `sc_regulon_auc_plotting.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `sc_regulon_auc_plotting.prepare_pyscenic_auc` | `activity_result` [K], `data` [K], `*`, `cell_type_column` [K], `top_n` [K], `regulon_names` [K], `group_order` [K], `scale_rows` [K], `cluster_rows` [K], `row_cluster_k` [K], `cluster_number` [K], `row_distance_method` [K], `row_hclust_method` [K], `max_plot_entries` [K], `facet_column` [K] |
| `sc_regulon_auc_plotting.plot_pyscenic_auc` | `prepared` [K], `*`, `legend_limits` [K], `color_palette` [K], `show_row_names` [K], `row_name_size` [K], `group_label_size` [K] |

### `sc_regulon_cistarget.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `sc_regulon_cistarget.run_pyscenic_cistarget` | `expression` [K], `adjacency` [K], `*`, `ranking_paths` [K], `motif_annotations_path` [K], `expression_scale` [B], `rank_threshold` [K], `auc_threshold` [K], `nes_threshold` [K], `min_genes` [K], `thresholds` [K], `top_n_targets` [K], `top_n_regulators` [K], `rho_threshold` [K], `mask_dropouts` [K], `keep_only_activating` [K], `motif_similarity_fdr_cutoff` [R], `orthologous_identity_threshold` [K], `weighted_recovery` [K], `n_jobs` [R], `memory_budget_mb` [B] |
| `sc_regulon_cistarget.finalize_pyscenic_regulons` | `motif_enrichment` [K] |

### `sc_regulon_conditions.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `sc_regulon_conditions.analyze_pyscenic_conditions` | `auc` [K], `metadata` [K], `*`, `sample_design` [K], `genotype_levels` [K], `treatment_levels` [K], `cell_type_column` [K], `sample_column` [K], `min_cells_per_sample_group` [K], `module_table` [K], `cell_policy` [K] |

### `sc_regulon_elastic_net.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `sc_regulon_elastic_net.select_pyscenic_elastic_net` | `auc` [K], `metadata` [K], `*`, `cell_type_column` [K], `sample_column` [K], `alpha` [K], `n_folds` [R], `n_repeats` [K], `cs` [R], `selection_rule` [K], `min_selection_frequency` [K], `random_seed` [U], `class_balance` [K], `max_iter` [K], `tol` [K], `cell_policy` [K], `backend` [K] |

### `sc_regulon_evidence.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `sc_regulon_evidence.integrate_pyscenic_evidence` | `table` [K], `pseudotime` [K], `*`, `hc_min_gap` [K], `hc_require_candidate` [K], `hc_require_module` [K], `pseudotime_require_dynamic` [K] |

### `sc_regulon_group_plotting.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `sc_regulon_group_plotting.prepare_pyscenic_auc_by_group` | `auc` [K], `metadata` [K], `cell_type_column` [K], `regulon_names` [K], `*`, `thresholds` [K], `group_order` [K], `facet_column` [K] |
| `sc_regulon_group_plotting.plot_pyscenic_auc_by_group` | `prepared` [K], `*`, `warning_label` [K] |

### `sc_regulon_heatmap.py`

无顶层非下划线函数。

### `sc_regulon_inference.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `sc_regulon_inference.run_pyscenic_aucell` | `expression` [K], `regulons` [K], `*`, `expression_scale` [B], `auc_threshold` [K], `noweights` [K], `normalize` [K], `random_seed` [U], `n_jobs` [R], `memory_budget_mb` [B] |
| `sc_regulon_inference.run_pyscenic_grn` | `expression` [K], `*`, `tf_names` [K], `expression_scale` [B], `method` [K], `random_seed` [U], `n_jobs` [R], `memory_budget_mb` [B] |

### `sc_regulon_io.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `sc_regulon_io.binarize_pyscenic_activity` | `auc` [K], `thresholds` [K], `*`, `missing_threshold` [K] |

### `sc_regulon_module_plotting.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `sc_regulon_module_plotting.prepare_pyscenic_modules_heatmap` | `module_result` [K], `*`, `regulon_names` [K], `group_order` [K], `cluster_number` [K], `cluster_columns` [K], `column_distance_method` [K], `column_hclust_method` [K], `max_plot_entries` [K] |
| `sc_regulon_module_plotting.plot_pyscenic_modules` | `table` [K], `*`, `show_row_names` [K], `legend_limits` [K], `color_palette` [K], `row_name_size` [K], `group_label_size` [K] |

### `sc_regulon_plotting.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `sc_regulon_plotting.plot_pyscenic_sample_diagnostics` | `sample_summary` [K], `*`, `regulon_names` [K], `cell_groups` [K], `sample_order` [K], `sample_metadata` [U], `condition_columns` [K], `show_mean_line` [K], `point_size` [K], `facet_scales` [K], `facet_column` [K] |

### `sc_regulon_pseudotime.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `sc_regulon_pseudotime.analyze_pyscenic_pseudotime_by_sample` | `auc` [K], `metadata` [K], `*`, `cell_type_column` [K], `state_column` [K], `pseudotime_column` [K], `sample_column` [K], `level` [K], `min_cells_for_association` [K], `min_abs_rho` [K], `min_samples` [K], `min_pt_coverage` [K], `n_coverage_bins` [K], `min_covered_bins` [K], `min_shared_pt_coverage` [K], `min_shared_bins` [K], `cell_policy` [K] |
| `sc_regulon_pseudotime.summarize_pyscenic_pseudotime` | `auc` [K], `metadata` [K], `*`, `cell_type_column` [K], `state_column` [K], `pseudotime_column` [K], `sample_column` [K], `level` [K], `binning` [K], `n_bins` [K], `min_cells_per_bin` [K], `group_weighting` [K], `cell_policy` [K] |
| `sc_regulon_pseudotime.analyze_pyscenic_pseudotime_by_cell` | `auc` [K], `metadata` [K], `*`, `cell_type_column` [K], `state_column` [K], `pseudotime_column` [K], `sample_column` [K], `min_cells_for_association` [K], `min_cells_per_bin` [K], `min_pt_range` [K], `min_abs_rho` [K], `fdr_cutoff` [R], `row_cluster_k` [K], `row_distance_method` [K], `row_hclust_method` [K], `cell_policy` [K] |

### `sc_regulon_resources.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `sc_regulon_resources.create_resource_db` | `db_path` [K] |
| `sc_regulon_resources.register_resources` | `db_path` [K], `resources` [K] |
| `sc_regulon_resources.query_resources` | `db_path` [K], `*`, `species` [K], `assembly` [K], `resource_kind` [K], `verify_hash` [K], `limit` [K] |

### `sc_regulon_specificity.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `sc_regulon_specificity.summarize_pyscenic_auc` | `auc` [K], `metadata` [K], `*`, `cell_type_column` [K], `sample_column` [K], `level` [K], `min_cells_per_sample_group` [K], `cell_policy` [K] |
| `sc_regulon_specificity.analyze_pyscenic_modules` | `auc` [K], `metadata` [K], `*`, `cell_type_column` [K], `sample_column` [K], `min_cells_per_sample_group` [K], `row_cluster_k` [K], `row_distance_method` [K], `row_hclust_method` [K], `cell_policy` [K], `leaf_order` [K] |
| `sc_regulon_specificity.select_pyscenic_candidates` | `table` [K], `*`, `min_delta_auc` [K], `min_rss` [K], `min_consistency` [K], `min_comparable_samples` [K], `min_nearest_group_gap` [K], `group_specificity` [K] |

### `sc_sample_density.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `sc_sample_density.normalize_chi_squared` | `counts` [K] |
| `sc_sample_density.sketch_data` | `adata` [K], `*`, `source` [B], `n_cells` [K], `method` [K], `features` [U], `layer_column` [K], `random_seed` [R] |
| `sc_sample_density.sketch_data_by_group` | `adata` [K], `*`, `source` [B], `groupby` [U], `n_cells` [K], `method` [K], `features` [U], `layer_column` [K], `min_cells_per_group` [K], `random_seed` [R] |
| `sc_sample_density.quick_cor_test` | `adata` [K], `*`, `source` [B], `response` [K], `groupby` [U], `cor_cutoff` [K], `top_prop` [K], `min_pct` [K], `min_cells` [K] |
| `sc_sample_density.run_pls` | `adata` [K], `*`, `source` [B], `response` [K], `features` [U], `n_comps` [U], `method` [K] |
| `sc_sample_density.project_cell_embeddings` | `query` [K], `reference` [K], `*`, `query_source` [K], `reference_source` [K], `loadings` [K], `n_comps` [U] |
| `sc_sample_density.find_sm_nn` | `adata` [K], `*`, `reduction` [R], `landmarks` [K], `dims` [K], `k_nn` [K], `l2_norm` [K] |
| `sc_sample_density.find_mm_nn` | `adata` [K], `*`, `reductions` [K], `landmarks` [K], `dims` [K], `k_nn` [K], `knn_range` [K], `l2_norm` [K], `fix_wnn_weights` [K] |
| `sc_sample_density.generate_sample_object` | `adata` [K], `*`, `neighbors` [K], `groupby` [U], `k_nn` [K], `normalization_method` [R], `scale_factor` [K], `rename_column` [K], `add_metadata` [K], `cells` [K] |
| `sc_sample_density.prepare_sample_object` | `adata` [K], `*`, `source` [B], `response` [K], `variable_features` [K], `modality` [K], `reduction` [R], `n_dims` [K], `add_hvg` [K], `groupby_cor_test` [K], `sketch_training` [K], `groupby_sketch` [K], `n_cells_per_group` [K], `training_sketch_method` [K], `n_cells_landmark` [K], `landmark_sketch_method` [K], `n_comps` [U], `k_nn` [K], `knn_range` [K], `l2_norm` [K], `fix_wnn_weights` [K], `training_cells` [K], `landmark_cells` [K] |

### `sc_sample_split.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `sc_sample_split.split_by_sample` | `data` [K], `*`, `sample_column` [K], `missing` [K], `keep_metadata_columns` [K] |
| `sc_sample_split.rename_cells_to_barcode` | `data` [K] |
| `sc_sample_split.remove_cell_prefix` | `data` [K], `*`, `prefix` [K], `identity_column` [K] |
| `sc_sample_split.split_by_ident` | `data` [K], `*`, `source` [B], `identity_column` [K], `species` [K], `keep_metadata_columns` [K], `preserve_existing_mitochondrial` [K], `run_qc` [K], `qc_columns` [K], `n_mads` [R], `directions` [K], `log_columns` [K], `return_qc_report` [K] |

### `sc_snn_clustering.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `sc_snn_clustering.build_snn_graph` | `data` [K], `*`, `reduction` [R], `n_dims` [K], `k_param` [K], `prune_snn` [K], `key_added` [K], `overwrite` [B], `inplace` [B] |
| `sc_snn_clustering.find_snn_clusters` | `data` [K], `*`, `graph_key` [K], `resolutions` [K], `algorithm` [K], `modularity_function` [K], `n_start` [K], `n_iter` [K], `random_seed` [U], `group_singletons` [K], `cluster_prefix` [K], `overwrite` [B], `inplace` [B] |
| `sc_snn_clustering.run_seurat_umap` | `data` [K], `*`, `reduction` [K], `dims` [K], `n_neighbors` [K], `n_components` [U], `metric` [K], `n_epochs` [K], `learning_rate` [K], `min_dist` [K], `spread` [K], `set_op_mix_ratio` [K], `local_connectivity` [K], `repulsion_strength` [K], `negative_sample_rate` [K], `a` [K], `b` [K], `random_seed` [K], `reduction_name` [K], `overwrite` [B], `inplace` [B] |

### `sc_spatial_plotting.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `sc_spatial_plotting.prepare_seurat_spatial` | `data` [R], `*`, `coordinate_key` [K], `coordinate_columns` [K], `cell_type_column` [K], `features` [U], `source` [B], `split_by` [K], `max_cell_count` [K], `random_seed` [R], `order` [K], `library_column` [U], `image_mapping` [K], `facet_column` [K], `visium` [K] |
| `sc_spatial_plotting.plot_seurat_spatial` | `prepared` [K], `*`, `y_direction` [K], `point_size` [K], `point_alpha` [K], `color_values` [K], `expression_range` [K], `expression_colors` [K], `plot_n_columns` [K], `title` [K], `image` [K], `image_extent` [K] |

### `sc_subcluster.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `sc_subcluster.find_subclusters` | `data` [K], `*`, `groupby` [U], `groups` [K], `neighbors_key` [K], `resolutions` [K], `cluster_prefix` [K], `random_seed` [R] |
| `sc_subcluster.rerun_subclustering` | `data` [K], `*`, `groupby` [U], `groups` [K], `counts_source` [B], `resolutions` [K], `n_top_genes` [K], `n_comps` [U], `n_neighbors` [K], `output_prefix` [K], `target_sum` [K], `scale` [K], `allow_dense` [K], `max_dense_bytes` [R], `integration_method` [K], `batch_column` [K], `harmony_n_clusters` [R], `min_dist` [K], `spread` [K], `random_seed` [R], `hvg_flavor` [K] |
| `sc_subcluster.run_subcluster_workflow` | `data` [K], `*`, `mode` [K], `groupby` [U], `groups` [K], `resolutions` [K], `random_seed` [R], `**route_parameters` [K] |

### `sc_tidy_object.py`

无顶层非下划线函数。

### `sc_trajectory.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `sc_trajectory.run_paga` | `data` [K], `*`, `groupby` [U], `neighbors_key` [K], `key_added` [K], `inplace` [B] |
| `sc_trajectory.run_dpt` | `data` [K], `*`, `root_cell` [K], `neighbors_key` [K], `n_components` [U], `n_dcs` [K], `random_seed` [R], `key_added` [K], `inplace` [B] |

### `sc_trajectory_input.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `sc_trajectory_input.downsample_cells` | `data` [K], `*`, `groupby` [U], `target_cells` [K], `fraction` [K], `balance_samples` [K], `sample_column` [K], `random_seed` [R], `rng` [U] |
| `sc_trajectory_input.build_trajectory_input` | `data` [K], `*`, `source` [B], `groupby` [U], `min_cells_expressed` [K], `min_mean_counts` [K] |
| `sc_trajectory_input.prepare_trajectory_input` | `data` [K], `*`, `source` [B], `groupby` [U], `target_cells` [K], `fraction` [K], `balance_samples` [K], `sample_column` [K], `random_seed` [R], `min_cells_expressed` [K], `min_mean_counts` [K], `rng` [U] |

### `scanpy_workflow.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `scanpy_workflow.calculate_scanpy_qc` | `data` [R], `*`, `source` [B], `qc_vars` [K], `percent_top` [K], `overwrite` [B], `inplace` [B] |
| `scanpy_workflow.normalize_log1p` | `data` [R], `*`, `source` [B], `target_sum` [K], `layer` [B], `set_x` [R], `flavor` [K], `overwrite` [B], `inplace` [B] |
| `scanpy_workflow.mark_low_expression` | `data` [R], `*`, `source` [B], `min_cells` [K], `min_counts` [K], `key_added` [K], `overwrite` [B], `inplace` [B] |
| `scanpy_workflow.scale_data` | `data` [R], `*`, `source` [B], `layer` [B], `zero_center` [K], `max_value` [K], `mask_var` [K], `allow_dense` [K], `max_dense_bytes` [R], `flavor` [K], `vars_to_regress` [K], `overwrite` [B], `inplace` [B] |
| `scanpy_workflow.select_highly_variable` | `data` [R], `*`, `source` [B], `flavor` [K], `n_top_genes` [K], `batch_column` [R], `n_bins` [K], `span` [K], `batch_combine` [K], `overwrite` [B], `inplace` [B] |

### `single_cell.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `single_cell.get_metadata` | `adata` [K], `*`, `columns` [K] |
| `single_cell.get_features` | `adata` [K], `*`, `columns` [K] |
| `single_cell.get_embedding` | `adata` [K], `key` [K] |
| `single_cell.get_expression` | `adata` [K], `*`, `source` [B], `obs_ids` [K], `feature_ids` [U], `order` [K], `copy` [B] |
| `single_cell.fetch_data` | `adata` [K], `*`, `obs_columns` [K], `feature_ids` [U], `source` [B], `embeddings` [K], `max_values` [K], `format` [K] |
| `single_cell.subset` | `adata` [K], `*`, `obs_ids` [K], `feature_ids` [U] |
| `single_cell.set_metadata` | `adata` [K], `table` [K], `*`, `columns` [K], `id_column` [K], `overwrite` [B], `allow_partial` [K], `inplace` [B] |
| `single_cell.map_annotations` | `adata` [K], `*`, `groupby` [U], `mapping` [K], `column` [K], `overwrite` [B], `unmapped` [K], `inplace` [B] |
| `single_cell.transfer_annotations` | `parent` [K], `child` [K], `*`, `columns` [K], `overwrite` [B], `inplace` [B] |

### `spatial_analysis.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `spatial_analysis.build_spatial_neighbors` | `data` [K], `*`, `coordinate_key` [K], `library_column` [U], `key_added` [K], `units` [K], `k` [K], `radius` [K], `overwrite` [B], `inplace` [B] |
| `spatial_analysis.spatial_autocorrelation` | `data` [K], `*`, `source` [B], `graph_key` [K], `library_column` [U], `features` [U], `n_permutations` [K], `random_seed` [R] |
| `spatial_analysis.summarize_spatial_neighborhoods` | `data` [K], `*`, `graph_key` [K], `library_column` [U], `annotation_column` [K] |

### `spatial_deconvolution.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `spatial_deconvolution.run_rctd` | `reference` [K], `spatial` [K], `*`, `cell_type_column` [K], `reference_source` [K], `spatial_source` [K], `coordinate_key` [K], `library_column` [U], `library` [U], `units` [K], `mode` [K], `genes` [U], `gene_cutoff` [K], `fc_cutoff` [K], `gene_cutoff_reg` [K], `fc_cutoff_reg` [K], `random_seed` [R], `max_dense_bytes` [R], `max_multi_types` [K], `confidence_threshold` [K], `doublet_threshold` [K], `cell_type_classes` [K], `return_type` [K], `metadata_prefix` [K], `overwrite` [B], `inplace` [B] |

### `spatial_fastq.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `spatial_fastq.plan_visium_workflow` | `sample_id` [K], `fastq_dir` [K], `output_dir` [B], `*`, `transcriptome` [K], `slide` [K], `area` [K], `image` [K], `spaceranger` [K], `n_jobs` [R], `slidefile` [K] |
| `spatial_fastq.plan_visium_hd_workflow` | `sample_id` [K], `fastq_dir` [K], `output_dir` [B], `*`, `transcriptome` [K], `slide` [K], `area` [K], `image` [K], `probe_set` [K], `cytaimage` [K], `bin_size` [K], `spaceranger` [K], `n_jobs` [R], `slidefile` [K] |
| `spatial_fastq.import_visium_result` | `outs_dir` [K], `*`, `sample_id` [K], `matrix_file` [K], `**kwargs` [K] |
| `spatial_fastq.import_visium_hd_result` | `outs_dir` [K], `*`, `sample_id` [K], `bin_size` [K], `matrix_file` [K], `**kwargs` [K] |
| `spatial_fastq.execute_visium_workflow` | `plan` [K], `*`, `platform` [K], `run` [K], `matrix_file` [K], `positions_file` [K], `load_images` [K] |
| `spatial_fastq.run_visium_workflow` | `*args` [K], `run` [K], `matrix_file` [K], `positions_file` [K], `load_images` [K], `**kwargs` [K] |
| `spatial_fastq.run_visium_hd_workflow` | `*args` [K], `run` [K], `matrix_file` [K], `positions_file` [K], `load_images` [K], `**kwargs` [K] |
| `spatial_fastq.plan_stereoseq_workflow` | `sample_id` [K], `output_dir` [B], `*`, `saw` [K], `chip_sn` [K], `chip_mask` [K], `fastq_r1` [K], `fastq_r2` [K], `kit_version` [K], `sequencing_type` [K], `organism` [K], `tissue` [K], `reference` [K], `n_jobs` [R], `memory_gb` [B], `total_memory_gb` [K], `rrna_remove` [K], `uniquely_mapped_only` [K], `no_bam` [K], `image` [K], `skip_cellbin` [K], `create_gem` [K], `read_matrix` [K], `bin_size` [K] |
| `spatial_fastq.execute_stereoseq_workflow` | `plan` [K], `*`, `run` [K], `return_result` [K] |
| `spatial_fastq.run_stereoseq_workflow` | `*args` [K], `run` [K], `return_result` [K], `**kwargs` [K] |
| `spatial_fastq.import_stereoseq_result` | `path` [B], `*`, `sample_id` [K], `bin_size` [K], `**kwargs` [K] |

### `spatial_io.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `spatial_io.read_visium` | `path` [B], `*`, `sample_id` [K], `library_id` [U], `tissue_only` [K], `matrix_file` [K], `positions_file` [K], `load_images` [K], `image_resolution` [K] |
| `spatial_io.read_visium_hd` | `path` [B], `*`, `sample_id` [K], `bin_size` [K], `library_id` [U], `tissue_only` [K], `matrix_file` [K], `positions_file` [K], `load_images` [K], `image_resolution` [K] |
| `spatial_io.read_stereoseq` | `path` [B], `*`, `sample_id` [K], `bin_size` [K], `library_id` [U], `lattice_pitch` [K], `lattice_pitch_unit` [K], `origin` [K], `y_direction` [K] |

### `spatial_neighborhood_statistics.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `spatial_neighborhood_statistics.spatial_neighborhood_enrichment` | `data` [K], `*`, `graph_key` [K], `library_column` [U], `annotation_column` [K], `n_permutations` [K], `random_seed` [R], `exchangeability_strata` [K], `type_pairs` [K], `missing` [K], `max_working_bytes` [K] |
| `spatial_neighborhood_statistics.compare_spatial_neighborhoods` | `library_statistics` [K], `*`, `libraries` [K], `patient_column` [K], `sample_column` [K], `condition_column` [K], `reference` [K], `contrast` [K], `design` [K], `library_replicates` [K], `categorical_covariates` [K], `numeric_covariates` [K], `alpha` [K] |

### `spatial_sct.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `spatial_sct.sctransform_glmgampoi` | `adata` [K], `*`, `source` [B], `library_column` [R], `predictors` [K], `covariates` [K], `random_seed` [R], `min_cells` [K], `n_cells` [K], `n_genes` [K], `theta_regularization` [K], `bw_adjust` [K], `min_variance` [K], `res_clip_range` [K], `scale_factor` [K], `nonreg_predictors` [K], `do_regularize` [K], `exclude_poisson` [K], `residual_type` [K], `return_corrected_umi` [K], `as_is` [K], `do_round` [K], `do_pos` [K], `gmean_eps` [K], `use_geometric_mean` [K], `use_geometric_mean_offset` [K], `fix_intercept` [K], `fix_slope` [K], `batch_column` [K] |
| `spatial_sct.sctransform_v2` | `adata` [K], `*`, `source` [B], `library_column` [R], `covariates` [K], `random_seed` [R], `min_cells` [K], `sctransform_version` [K], `n_cells` [K], `n_genes` [K], `theta_regularization` [K], `bw_adjust` [K], `min_variance` [K], `res_clip_range` [K], `scale_factor` [K], `nonreg_predictors` [K], `do_regularize` [K], `exclude_poisson` [K], `residual_type` [K], `return_corrected_umi` [K], `as_is` [K], `do_round` [K], `do_pos` [K], `gmean_eps` [K], `use_geometric_mean` [K], `use_geometric_mean_offset` [K], `fix_intercept` [K], `fix_slope` [K], `batch_column` [K] |
| `spatial_sct.sctransform_glmgampoi_offset` | `adata` [K], `*`, `source` [B], `library_column` [R], `covariates` [K], `random_seed` [R], `min_cells` [K], `n_cells` [K], `n_genes` [K], `theta_regularization` [K], `bw_adjust` [K], `min_variance` [K], `res_clip_range` [K], `scale_factor` [K], `nonreg_predictors` [K], `do_regularize` [K], `exclude_poisson` [K], `residual_type` [K], `return_corrected_umi` [K], `as_is` [K], `do_round` [K], `do_pos` [K], `gmean_eps` [K], `use_geometric_mean` [K], `use_geometric_mean_offset` [K], `fix_intercept` [K], `fix_slope` [K], `batch_column` [K] |
| `spatial_sct.sctransform_nb_offset` | `adata` [K], `*`, `source` [B], `library_column` [R], `covariates` [K], `random_seed` [R], `min_cells` [K] |
| `spatial_sct.sctransform_nb` | `adata` [K], `*`, `source` [B], `library_column` [R], `covariates` [K], `random_seed` [R], `min_cells` [K] |
| `spatial_sct.sctransform_nb_theta_given` | `adata` [K], `*`, `source` [B], `library_column` [R], `predictors` [K], `covariates` [K], `random_seed` [R], `theta_given` [K], `min_cells` [K], `n_cells` [K], `n_genes` [K], `theta_regularization` [K], `bw_adjust` [K], `min_variance` [K], `res_clip_range` [K], `scale_factor` [K], `nonreg_predictors` [K], `do_regularize` [K], `exclude_poisson` [K], `residual_type` [K], `return_corrected_umi` [K], `as_is` [K], `do_round` [K], `do_pos` [K], `gmean_eps` [K], `use_geometric_mean` [K], `use_geometric_mean_offset` [K], `fix_intercept` [K], `fix_slope` [K], `batch_column` [K] |

### `spatial_variable_features.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `spatial_variable_features.find_spatially_variable_features` | `data` [K], `*`, `source` [B], `features` [U], `coordinate_key` [K], `library_column` [U], `library` [U], `units` [K], `r_metric` [K], `n_features` [K], `max_pairs` [K] |

### `starsolo_workflow.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `starsolo_workflow.plan_starsolo_workflow` | `sample_id` [K], `fastq_dir` [K], `genome_dir` [K], `whitelist` [K], `output_dir` [B], `*`, `chemistry` [K], `strand` [K], `star` [K], `samtools` [K], `n_jobs` [R], `memory_gb` [B], `bam_sort_memory_gb` [B], `total_memory_gb` [K] |
| `starsolo_workflow.run_starsolo` | `sample_id` [K], `fastq_dir` [K], `genome_dir` [K], `whitelist` [K], `output_dir` [B], `*`, `chemistry` [K], `strand` [K], `star` [K], `samtools` [K], `n_jobs` [R], `memory_gb` [B], `bam_sort_memory_gb` [B], `total_memory_gb` [K], `run` [K] |
| `starsolo_workflow.read_starsolo_velocity` | `run_dir` [K], `*`, `sample_id` [K], `output_h5ad` [K], `overwrite` [B] |

### `tidy_table.py`

无顶层非下划线函数（2026-12-01 起；原四个函数改用 `verbs`）。

### `timecourse_analysis.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `timecourse_analysis.run_mfuzz` | `expression` [K], `*`, `n_clusters` [K], `m` [K], `min_membership` [K], `min_std` [R], `random_seed` [R], `error` [K], `max_iter` [R], `memory_budget_mb` [B] |

### `trajectory_differential_expression.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `trajectory_differential_expression.run_trajectory_de` | `adata` [K], `*`, `trajectory_column` [K], `counts_source` [B], `data_source` [K], `latent_columns` [K], `cells` [K], `features` [U], `log2_fc_cutoff` [R], `quantile_breaks` [K], `min_pct` [K], `min_count` [K], `pseudocount` [K], `complete_results` [K] |

### `trajectory_sample_statistics.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `trajectory_sample_statistics.trajectory_sample_statistics` | `data` [K], `metadata` [K], `*`, `source` [B], `response_scale` [K], `pseudotime_column` [K], `donor_column` [K], `sample_column` [K], `features` [U], `numeric_covariates` [K], `categorical_covariates` [K], `branch_column` [K], `branches` [K], `group_column` [U], `group_value` [K], `spline_df` [K], `min_donors` [K], `min_cells` [K], `min_cells_per_donor` [K], `exploratory` [K], `max_dense_bytes` [B] |

### `ucell_scoring.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `ucell_scoring.add_ucell_score` | `data` [R], `*`, `signatures` [K], `source` [B], `max_rank` [K], `ties_method` [K], `missing_genes` [K], `chunk_size` [K], `w_neg` [K], `suffix` [K], `n_jobs` [U], `overwrite` [B], `inplace` [B], `store_ranks` [K], `ranks` [K] |
| `ucell_scoring.score_ucell_bulk` | `expression` [K], `*`, `signatures` [K], `gene_column` [K], `sample_metadata` [U], `sample_column` [K], `groupby` [R], `max_rank` [K], `ties_method` [K], `missing_genes` [K], `chunk_size` [K], `w_neg` [K], `suffix` [K], `n_jobs` [U], `store_ranks` [K], `ranks` [K], `overwrite` [B] |

### `velocity_analysis.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `velocity_analysis.run_velocity` | `data` [K], `*`, `method` [K], `n_jobs` [U], `random_seed` [U], `min_shared_counts` [K], `n_top_genes` [K], `n_pcs` [K], `n_neighbors` [K], `dynamical` [K], `counts_source` [B], `overwrite` [B], `inplace` [B] |
| `velocity_analysis.prepare_velocity_input` | `data` [K], `velocity_data` [K], `*`, `source` [B], `spliced_source` [K], `unspliced_source` [K], `obs_ids` [K], `feature_ids` [U], `barcode_map` [K], `cell_policy` [K], `gene_policy` [K], `overwrite` [B], `inplace` [B] |
| `velocity_analysis.plot_rna_velocity` | `data` [K], `*`, `color` [K], `plot` [K], `reduction` [R], `smooth` [K], `min_mass` [K] |
| `velocity_analysis.plot_velocity_result` | `data` [K], `*`, `method` [K], `annotation_column` [K], `smooth` [K], `min_mass` [K], `time_cmap` [K] |
| `velocity_analysis.run_velocity_batch` | `datasets` [K], `*`, `method` [K], `annotation_column` [K], `n_jobs` [U], `random_seed` [U], `min_shared_counts` [K], `n_top_genes` [K], `n_pcs` [K], `n_neighbors` [K], `dynamical` [K], `counts_source` [B], `overwrite` [B], `output_h5ad` [K] |

### `verbs.py`

dplyr/Seurat 风格元数据 verbs（2026-11-24 新增，见 [TIDY_VERBS.md](TIDY_VERBS.md)）；`ScTidyObject` 同名方法为类方法，不在本表。`features` 在 `subset` 中是 feature ID/selector/var 条件，按规则仍标 U。

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `verbs.contains` | `*patterns` [K], `ignore_case` [K] |
| `verbs.starts_with` | `*prefixes` [K], `ignore_case` [K] |
| `verbs.ends_with` | `*suffixes` [K], `ignore_case` [K] |
| `verbs.matches` | `*patterns` [K], `ignore_case` [K] |
| `verbs.everything` | 无参数 |
| `verbs.col` | 模块级对象（非函数）：`col.name` / `col("name")` / `col["name"]`，`name` [K]（2026-12-01 新增，列表达式） |
| `verbs.case_when` | `*cases` [K], `default` [K]（2026-12-01 新增） |
| `verbs.recode` | `x` [K], `/`, `mapping` [K], `*`, `unmatched` [K], `check_keys` [K]（2026-12-01 新增） |
| `verbs.coalesce` | `*values` [K]（2026-12-01 新增） |
| `verbs.str_c` | `*values` [K], `sep` [K]（2026-12-01 新增） |
| `verbs.n` | 无参数（2026-12-01 新增） |
| `verbs.filter` | `data` [K], `/`, `*conditions` [K], `drop_levels` [K], `inplace` [B] |
| `verbs.arrange` | `data` [K], `/`, `*keys` [K], `na_position` [K], `inplace` [B]（2026-12-01 新增） |
| `verbs.desc` | `key` [K], `/`（2026-12-01 新增） |
| `verbs.select` | `data` [K], `/`, `*columns` [K], `drop` [K], `inplace` [B] |
| `verbs.select_features` | `data` [K], `/`, `*columns` [K], `drop` [K], `inplace` [B] |
| `verbs.mutate` | `data` [K], `/`, `*`, `by` [K], `inplace` [B], `**columns` [K] |
| `verbs.subset` | `data` [K], `/`, `cells` [K], `features` [U], `*`, `drop_levels` [K], `inplace` [B] |
| `verbs.fetch` | `data` [K], `/`, `*variables` [K], `source` [B], `layer` [B], `max_values` [K] |
| `verbs.count` | `data` [K], `/`, `*columns` [K], `prop` [K], `sort` [K], `name` [K], `drop_unused` [K] |
| `verbs.group_by` | `data` [K], `/`, `*columns` [K], `drop_unused` [K] |
| `verbs.summarise` | `data` [K], `/`, `*`, `by` [K], `**aggregations` [K] |
| `verbs.slice_head` | `data` [K], `/`, `n` [K], `*`, `prop` [K], `by` [K], `order_by` [K], `inplace` [B]（2026-12-01 新增） |
| `verbs.slice_sample` | `data` [K], `/`, `n` [K], `*`, `prop` [K], `by` [K], `replace` [K], `random_seed` [U], `inplace` [B]（2026-12-01 新增） |
| `verbs.distinct` | `data` [K], `/`, `*columns` [K], `keep` [K], `inplace` [B]（2026-12-01 新增） |
| `verbs.rename` | `data` [K], `/`, `mapping` [K], `*`, `inplace` [B]（2026-12-01 新增） |
| `verbs.join` | `data` [K], `y` [K], `/`, `by` [K], `*`, `how` [K], `relationship` [K], `suffix` [K], `inplace` [B]（2026-12-01 新增） |
| `verbs.separate` | `data` [K], `/`, `column` [K], `into` [K], `*`, `sep` [K], `too_few` [K], `too_many` [K], `remove` [K], `inplace` [B]（2026-12-01 新增） |
| `verbs.unite` | `data` [K], `/`, `column` [K], `*columns` [K], `sep` [K], `remove` [K], `skip_na` [K], `inplace` [B]（2026-12-01 新增） |
| `verbs.bind_rows` | `*tables` [K], `id_column` [K], `ignore_index` [K]（2026-12-01 新增） |
| `verbs.pivot_longer` | `data` [K], `/`, `*columns` [K], `names_to` [K], `values_to` [K], `index_to` [K], `drop_na` [K]（2026-12-01 新增） |
| `verbs.pivot_wider` | `data` [K], `/`, `names_from` [K], `values_from` [K], `*`, `id_columns` [K], `values_fill` [K], `names_sep` [K]（2026-12-01 新增） |

### `visualization.py`

| 顶层函数 | 全部当前参数（逐参数状态） |
| --- | --- |
| `visualization.summarize_expression` | `adata` [K], `*`, `source` [B], `features` [U], `groupby` [U], `groups` [K], `expression_threshold` [K], `missing_groups` [K] |
| `visualization.plot_embedding` | `adata` [K], `*`, `reduction` [R], `color` [K], `components` [K], `palette` [K], `na_color` [K], `point_size` [K], `alpha` [K], `ax` [K] |
| `visualization.plot_feature` | `adata` [K], `*`, `reduction` [R], `source` [B], `feature` [K], `components` [K], `cmap` [K], `na_color` [K], `point_size` [K], `alpha` [K], `ax` [K], `feature_label` [K] |
| `visualization.plot_expression_summary` | `summary` [K], `*`, `feature` [K], `groupby` [U] |
| `visualization.plot_composition` | `summary` [K], `*`, `sample_order` [K], `group_order` [K], `color_values` [K], `title` [K], `legend_position` [K] |
