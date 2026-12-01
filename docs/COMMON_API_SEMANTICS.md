# 常用函数语义（顺序优化第 5 批）

限定范围：常用 IO（单对象与 Seurat 批读）、create、离线注释、细胞/基因 QC、过滤、normalize/HVG、PCA/neighbors/UMAP/Leiden 和 marker。不是所有公开 API 的审计，不纳入 ScaleData、空间平台或资源调度。共 19 个入口（包含相邻 `RunClustering` 实际转发），实际签名列于文末；manifest 仍是公开接口 inventory，无新公开函数，不需改写 manifest。

## 共同边界

- 一个调用返回一个可赋值结果。单对象不套 dict；只有真正批读返回命名 dict。不自动保存；教程不写科研产物。
- `source` 明确选择 `X`、`layer:<key>`、`raw`；`X`/`raw` 不自动意味着 counts。数值检查不能证明生物学来源、normalization 或物种。
- `create_sc_object`、所有 reader 返回 `ScTidyObject`。`annotate_sc_features`、三个 `sc_qc` 入口和 `filter_qc` 接受原生或 wrapper，并保持返回类型。`scanpy_workflow` 和 `dimensionality` 的下列自由函数接受原生 AnnData；其 wrapper 方法只转发。`find_all_markers` 接受两者，只返回原生 DataFrame。
- 写入口默认 `inplace=False`，返回独立对象，保护 counts、轴和普通 metadata；深复制有内存成本，不保证任意自定义对象的隔离。显式原位写返回同一输入对象；FilterQC wrapper 身份保持但内部 `.adata` **替换**为子集，先前持有的 `.adata` 引用不会随之变成子集。其他所列 wrapper 方法原位保持内部 AnnData 身份。
- view 原位写拒绝；backed/lazy 按实现拒绝，需用户显式 materialize。普通验证/候选构造错误前不提交；不是并发、OOM 或外部后端任意副作用的事务保证。
- Analysis history 是唯一对返回对象的附加写入：最外层成功调用在返回的独立对象（及 `inplace=True` 时的输入）`uns['sctidy']['history']` 追加一个 step；非 inplace 调用从不修改输入（包括返回输入本身时），DataFrame 结果不改。两次运行的对象因 history（时间戳、facade 名）不同，比较结果时去掉 history 或 `set_history_recording(False)`。见 [ANALYSIS_HISTORY.md](ANALYSIS_HISTORY.md)。
- 确定性函数 seed **不适用**，不伪造统一参数。PCA/neighbors/UMAP/Leiden 的 `random_seed` 为非 bool 整数 `[0, 2**32-1]`。marker 为非 bool 非负整数（适配器无显式上界；传入 NumPy/Scanpy 后端约束仍适用）。固定 seed 仅承诺当前版本/环境给定输入的可复现，不承诺跨版本、跨平台逐位相等。变化 seed 只验证后端确实收到，不要求输出必须变化。

## 逐函数语义表

`原生变换`＝只接受 AnnData，默认新 AnnData，原位同一 AnnData；对应 wrapper 默认新 wrapper，原位 self。`同型变换`＝接受 AnnData/wrapper，默认同型独立副本，原位返回输入。下面逐行记录 source、返回/身份、覆盖与错误及实际后端。

| 函数 | 输入/source/尺度 | 返回与身份 | overwrite / 异常边界 | seed 与后端 |
| --- | --- | --- | --- | --- |
| `object_io.create_sc_object` | cells×features 的非负整数 counts；稀疏/ndarray 需显式双轴 ID；DataFrame 自带轴；metadata 按 ID 对齐 | 一个新 wrapper；X/counts 物理独立，metadata 副本；无 inplace | 无 overwrite；空轴、重复/空 ID、错轴、非整数/非有限/负 counts 拒绝 | 不适用；AnnData/SciPy/pandas |
| `object_io.read_sc_object` | 显式/auto 格式；H5AD 保留既有语义；named table/MTX 需正确 orientation；source_kind 可声明 counts/unknown；data_type 选择 single_cell（默认）/visium/visium_hd/stereoseq/bulk/auto，bare 10x 不推断平台；受信 RDS/RData 的 Seurat 对象走 Seurat 路径（counts 必需，x=counts/data/scale，strict 默认，union 显式） | 一个新 wrapper；不覆盖文件；无 inplace | 无 overwrite；歧义目录、错轴、格式不匹配、counts 声明冲突拒绝；任意 H5AD uns 不保证无损。10x 路径 X/counts 可共享引用，**不同于 create 的独立性保证** | 不适用；AnnData/Scanpy 10x/SciPy；R 分支按需调用既有桥 |
| `object_io.read_sc_objects` | path/序列/命名 mapping；选最终 object_names；不 merge | 一个命名 dict，值为独立 wrapper；单文件 RData 用对象名，多文件 `alias::object`；单 RDS 用 alias；无 inplace | 无 overwrite；批内键冲突/选择不存在拒绝；失败抛异常不返回部分 dict；R 异常带上下文 RuntimeError | 不适用；顺序调用现有 R 桥 |
| `sc_features.annotate_sc_features` | 原始 var_names 查询 bundled SQLite；species 为 'human'（默认）或 'mouse'，省略时 mouse-like 名称仅告警；不改变矩阵或 ID/raw | 同型变换；`ScTidyObject.AnnotateScFeatures` 薄方法转发 | 已有五输出列或 feature_annotation 需 overwrite；错误物种/选项/未知 custom IDs 拒绝；未映射保留 NA/旧 ID label，不联网 | 不适用；本地 SQLite/convert_gene_ids；不自动物种推断 |
| `sc_qc.calculate_qc` | 显式 counts source；raw 可独立 feature 轴，使用其 var flags；计数总和/检出数和 0–100 百分比 | 同型变换；写八 obs 指标和最新 qc 配置；不写表达 | 输出列/已有记录需 overwrite；未知 provenance 警告，已知非 counts 拒绝；零库百分比 NA，未知 flags 不假定非成员 | 不适用；SciPy/NumPy；非旧 scanpy_workflow.calculate_qc |
| `sc_qc.calculate_gene_qc` | 显式 counts；必须主 var 同轴（raw 不重排）；每基因统计 | 同型变换；`ScTidyObject.CalculateGeneQC` 直转发 | 输出/记录冲突需 overwrite；错轴/非法 counts 拒绝 | 不适用；SciPy/NumPy |
| `sc_qc.calculate_qc_metrics` | 同上；组合细胞及基因 QC，主 var 同轴 | 同型单对象，不是重复大对象 dict；`ScTidyObject.CalculateQCMetrics` 直转发 | 两类候选先完成再提交；任一冲突需 overwrite，错误不半写 | 不适用；复用上两个函数 |
| `sc_qc_filter.filter_qc` | 已有 obs 指标，不计算 QC；fixed inclusive bounds，None 无界；或显式 MAD/batch/directions/log10p1 | 同型子集；所有 features/raw 独立轴保留；原位 wrapper 替换 adata，原生保持身份 | 既有 filter 记录需 overwrite；非法指标/阈值/缺失策略拒绝；移除 cells 且继承具体旧图/结果才警告；图仅诱导子图，不重算 | 不适用；NumPy/pandas/AnnData |
| `scanpy_workflow.normalize_log1p` | 显式同轴非负整数 counts；normalize_total(target_sum=10000) 后自然 log1p；目标 layer 默认 lognorm；不自动设置 raw | 原生变换；默认 X 不变；wrapper `NormalizeData(set_x=...)` 对应函数 `set_x` | 目标层已有需 overwrite；目标不能等于 source；source=X 且 set_x=True 拒绝；零库保留零并警告 | 不适用；Scanpy pp.normalize_total/log1p |
| `scanpy_workflow.select_highly_variable` | 显式 flavor：seurat 是用户声明自然 log1p；seurat_v3 是 counts，需 skmisc；raw 必须主轴完全一致 | 原生变换；只写 var/uns，不 subset；FindVariableFeatures 直转发 | HVG 列/uns 冲突需 overwrite；不自动 fallback；n_top_genes 不保证 ties 下精确数量 | 不适用；Scanpy pp.highly_variable_genes；seurat_v3/skmisc |
| `dimensionality.run_pca` | 显式同轴有限 numeric source，可中心化含负值；mask_var=None 用全 feature，不自动 HVG；n_comps < min(cells,selected features) | 原生变换；obsm X_pca、varm PCs、uns pca（自定义 key 遵循实现） | 输出 family 冲突需 overwrite；保留命名所有权/结构保护；退化数据不修补；覆盖提示下游重评估 | uint32 范围；只复制 mask 选中 feature 后传 Scanpy pp.pca（centered arpack），结果与旧全量复制逐位一致；`scale_data(mask_var=...)` 的 CSR layer 按选中列稠密化 |
| `dimensionality.build_neighbors` | 显式 reduction（读 obsm['X_<reduction>']，禁止 X）；Euclidean UMAP kNN，n_neighbors ∈[2,n_obs-1]；可显式 n_pcs | 原生变换；uns 配置和两 obsp graphs，不更改表达 | 输出 family 需 overwrite，跨 owner/非规范不安全图不盲覆盖 | uint32 范围；传 Scanpy pp.neighbors，umap 后端；小样本 exact 图可能不随 seed 变化；n_obs ≥ 8192 时沿用 Scanpy 自身的 PyNNDescentTransformer 参数，仅把其 csr_array 输出转为 csr_matrix（规避 scipy 1.15 缺 getnnz），近邻算法不变 |
| `dimensionality.run_umap` | 显式 neighbors_key、已存在有效图；不要求存在 PCA；不自动建图 | 原生变换；obsm X_umap/uns umap | family 需 overwrite；min_dist>spread、非法图/与原 representation 输出冲突拒绝 | uint32 范围；传 Scanpy tl.umap/umap，固定 init_pos=random/maxiter=200 |
| `dimensionality.cluster_leiden` | 显式 neighbors_key 的加权无向图；resolution>0；不是细胞类型注释 | 原生变换；obs categorical/uns；**无 ClusterLeiden wrapper 方法**，教程直接传 .adata | family 需 overwrite；保留不同输出类型所有权，非法图/分辨率拒绝 | uint32 范围；传 Scanpy tl.leiden，flavor=igraph，directed=False/use_weights=True/n_iterations=2 |
| `dimensionality.cluster_leiden_multiresolution` | 显式图及非空唯一正 resolutions；不重建图 | 原生单 AnnData，多 obs 列；无对应 wrapper；原位同一输入，候选全部完成后提交 | 生成 key 碰撞/已有列需 overwrite；不允许格式化分辨率重名 | uint32 范围；每 resolution 同 seed 转发 cluster_leiden |
| `sc_clustering.run_clustering` | 显式 reduction（默认 'pca_harmony'，读 obsm['X_pca_harmony']，缺失即拒绝，不自动 Harmony）；一次建图、多 resolution Leiden、UMAP | 同型单对象；`RunClustering` 完整直转发；原位 wrapper/self 及内部 AnnData 身份保持 | 输出 family 需 overwrite；不能覆盖调用方注释、活动身份或 representation；default_resolution 与 identity_column 必须显式配套；候选完整完成后提交 | uint32 范围；同 seed 传上述 neighbors/每 Leiden/UMAP；复用 Scanpy/igraph/umap，不另造算法 |
| `sc_markers.find_all_markers(method='scanpy')` | 显式同轴用户声明自然 log1p source；明确 groupby/可选 groups；sample_column 仅支持数，不引入生物重复模型 | 原生 DataFrame（接受 AnnData/wrapper），Seurat 列名；只读，无 inplace；`FindAllMarkers(method='scanpy')` 返回同语义表 | 无 overwrite；少于 min_cells_group/无组/无 marker 通过抛 ValueError；BH 后按配置过滤，不改科学默认阈值 | 非负整数，默认 42，无适配器上限；default_rng 用于可选分组下采样；传 Scanpy rank_genes_groups Wilcoxon/BH/tie_correct=False；无下采样时检验是确定性的。`method='seurat'` 为另一算法（见 MARKERS.md） |

## 图尺寸（Figure size）

全包约定（2026-11-26；不限于上文 19 个入口）：

- 分析函数不接受任何图像尺寸参数。
- 绘图函数返回图对象（plotnine `ggplot`，或 Matplotlib `Figure` / `Axes` / 其命名 dict），不 show、不保存。
- 尺寸在显示或保存时由调用方设置：plotnine 用 `p + theme(figure_size=(w, h))` 或 `p.save(path, width=w, height=h)`；Matplotlib 用 `fig.set_size_inches(w, h)`（返回 Axes 时为 `ax.figure.set_size_inches(w, h)`），或在保存前设置。
- 按内容自动确定尺寸的 Matplotlib 图仍可事后覆盖：`sc_annotated_heatmap.plot_annotated_heatmap`（高度随行数与注释条数）、`sc_cellphonedb.plot_cellphonedb_interactions`（高度随显示的 pair 数；也可传入自定尺寸的 `ax`）。
- 多面板 Matplotlib 图若需在改尺寸后重新排版，在创建时使用 constrained layout（每次绘制/保存时重算），不在创建时调用 `tight_layout`；例如 `cellrank_analysis.plot_cellrank_result`。无例外：没有绘图函数接受尺寸参数。

参数变更与验证证据见 [API_PARAMETER_DECISIONS.md](API_PARAMETER_DECISIONS.md#plot-size-batch-2026-11-26)。

## 可运行教程和验证范围

[线性合成教程](../examples/common_api_semantics_linear.py) 逐步赋值：小稀疏 counts → 显式离线 SQLite → QC/fixed filter → normalize/HVG → PCA → neighbors/UMAP/Leiden → marker。参数就地书写，无统一参数块、自动保存或在线查询。合成 library 只是 metadata，marker 是细胞层探索，不冒充独立生物重复推断。raw 不自动创建；独立 raw 轴行为另由合同测试覆盖。

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg python -B examples/common_api_semantics_linear.py
```

`tests/test_common_api_semantics.py` 补充真实 facade/default-copy/inplace 身份、签名/显式参数转发、变化 seed 到真实后端、marker 下采样复现、raw/source 错轴异常不变异与限定 manifest 一致性。已有指定 tests 覆盖固定 seed 实际链复现、各 output family overwrite、错误路径和普通 metadata 隔离。不是全仓审查；readers 沿用既有 IO 回归，不重新运行 R/Cell Ranger 或科研对象。

## 实际签名（从当前定义提取；合同测试防漂移）


### object_io

```python
create_sc_object(counts, *, obs=None, var=None, obs_ids=None, feature_ids=None)
read_sc_object(path, *, data_type='single_cell', format='auto', object_name=None, assay=None, source_kind=None, rscript=None, timeout=None, matrix_file=None, feature_file=None, barcode_file=None, metadata_file=None, orientation=None, metadata_id_column='obs_id', counts_layer=None, data_layer=None, scale_layer=None, x=None, reductions=None, feature_policy=None, value_type=None, samples=None, gene_column=None, **platform_options)
read_sc_objects(paths, *, object_names=None, assay=None, counts_layer='counts', data_layer=None, scale_layer=None, x='counts', reductions=True, feature_policy='strict', rscript=None, timeout=120)
```

### sc_features

```python
annotate_sc_features(data, *, species, from_type='auto', strip_ensembl_version=False, qc_feature_sets=None, overwrite=False, inplace=False)
```

### sc_qc

```python
calculate_qc(data, *, source, overwrite=False, inplace=False)
calculate_gene_qc(data, *, source, overwrite=False, inplace=False)
calculate_qc_metrics(data, *, source, overwrite=False, inplace=False)
```

### sc_qc_filter

```python
filter_qc(data, *, method='mad', thresholds=None, qc_columns=None, batch_column=None, n_mads=4, directions=None, log_columns=None, min_cells=3, missing='drop', overwrite=False, inplace=False)
```

### scanpy_workflow

```python
normalize_log1p(data, *, source, target_sum=10000.0, layer='lognorm', set_x=False, flavor='scanpy', overwrite=False, inplace=False)
select_highly_variable(data, *, source, flavor, n_top_genes, batch_column=None, n_bins=20, span=0.3, batch_combine='scanpy', overwrite=False, inplace=False)
```

### dimensionality

```python
run_pca(data, *, source, n_comps=30, mask_var=None, key_added='pca', random_seed=0, overwrite=False, inplace=False)
build_neighbors(data, *, reduction, n_neighbors=15, n_pcs=None, key_added='neighbors', random_seed=0, overwrite=False, inplace=False)
run_umap(data, *, neighbors_key, key_added='umap', min_dist=0.5, spread=1.0, n_components=2, random_seed=0, overwrite=False, inplace=False)
cluster_leiden(data, *, neighbors_key, key_added=None, resolution=1.0, random_seed=0, overwrite=False, inplace=False)
cluster_leiden_multiresolution(data, *, neighbors_key, resolutions, cluster_method='leiden', cluster_prefix=None, random_seed=0, overwrite=False, inplace=False)
cluster_louvain(data, *, neighbors_key, key_added=None, resolution=1.0, random_seed=0, overwrite=False, inplace=False)
```

### sc_markers

```python
find_all_markers(data, *, source, groupby, method='seurat', features=None, groups=None, logfc_threshold=0.1, min_pct=None, min_diff_pct=None, only_pos=None, max_cells_per_ident=None, random_seed=None, min_cells_group=3, return_thresh=None, pseudocount=None, base=None, adjusted_p_value_cutoff=None, final_min_log2_fc=None, final_min_pct_in_group=None, final_min_pct_difference=None, exclude_qc_genes=None, exclude_ensembl=None, top_n=None, sample_column=None, gene_symbol_column=None)
```

### sc_clustering

```python
run_clustering(data, *, reduction='pca_harmony', resolutions=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9), n_pcs=None, neighbors_key='neighbors', cluster_method='leiden', cluster_prefix=None, umap_key='umap', n_neighbors=15, min_dist=0.5, spread=1.0, random_seed=0, default_resolution=None, identity_column=None, overwrite=False, inplace=False)
```
