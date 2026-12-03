# Python / R API inventory

> 自动生成：`scripts/source_inventory.py`；请修改生成器而非手工改签名。

## 范围与复现

- Python：`sctidy/` 包内 `*.py`（不含 `__init__.py`），共 **198** 个模块、**669** 个非下划线顶层函数定义。
- 不递归进入 build、benchmarks、tests、examples、docs、scripts；不导入科学模块。
- 公开定义按 AST module.body 判定；nested helper、类方法、导入符号不混作顶层函数。
- 私有模块仍列出以保证完整；其非下划线定义不意味着稳定受支持公共 API。
- 签名由 AST 直接提取（包括返回注解）；不是运行时装饰器/动态导出的 introspection。
- 类/方法与可解析的本地别名单列；manifest 保留历史 public/private/internal_from_imports，并补 top_level_functions。
- R：`--r-root`（或 `$SCTIDY_R_SCRIPTS_DIR`）根目录非 haven’t_revised `*.R`，共 **62** 个文件；不读取子目录。
- R 名称仅作文件级文档映射；“已有对应”不代表算法迁移完成或 R/Python 科学等价。

```bash
python -B scripts/source_inventory.py \
  --r-root "$SCTIDY_R_SCRIPTS_DIR" --output docs/PYTHON_R_API_INVENTORY.md \
  --manifest docs/api_manifest.json
```

无参数保持模块字典 JSON 输出到 stdout；`--output *.json` 可单独生成 manifest。

## 根目录 R 文件 → Python 模块（按文件名）

| R 文件 | Python 模块 | 状态 | 边界 |
| --- | --- | --- | --- |
| `add_enrichment_gene_symbols.R` | [overrepresentation.py](../sctidy/overrepresentation.py) | 已有对应（有边界） | 独立离线 ENTREZID 结果后处理；支持 tuple/list 与 slash 字符串，未映射保留原 ID 并警告，不改变统计推断；同版本 OrgDb 3.24.6 快照下 hsa/mmu R oracle SYMBOL 列逐字一致（含空串、空白、NA、未映射 ID）。 |
| `add_ucell_score.R` | [ucell_scoring.py](../sctidy/ucell_scoring.py) | 已有对应（有边界） | ucell_scoring.add_ucell_score 基于 vendored pyUCell 0.8.0，已按 R UCell 2.18.0（参考环境；排名/评分代码与 2.15.0 相同）打补丁（零值 tie 块按 frankv 排名 ≤max_rank 时计入、float64 评分）；与 R add_ucell_score.R 对拍 3 例（max_rank 50/120/300，impute/skip，w_neg 1/0.5，含 +/- 与缺失基因）相对误差 ≤1e-12；assay/BiocParallel/force_gc 未实现。 |
| `aggregate_seurat_pseudobulk.R` | [sample_analysis.py](../sctidy/sample_analysis.py) | 已有对应（有边界） | 文档对应；不宣称全参数、数值或绘图像素等价。 |
| `analyze_pyscenic_conditions.R` | [sc_regulon_conditions.py](../sctidy/sc_regulon_conditions.py) | 已有对应（有边界） | sc_regulon_conditions.analyze_pyscenic_conditions 与 R 原脚本（source analyze_pyscenic_modules.R 后，原样）对拍 3 组（默认；min_cells=3+模块表+factor 分组；缺设计样本+反向 levels+阈值 2；含 NA AUC、全零 regulon、稀有群、乱序细胞/设计行）：sample_df/response_df/module_summary 行序、字符串、整数、逻辑与 NA 位置一致，浮点 rtol 1e-10，diagnostics/settings 键与覆盖表一致，11 个 stop() 分支同样报错；原生接口为 exact barcode 策略，R 的 barcode 交集与缺失注释剔除不复刻且 ScTidy 不提供（报错），hc_eligible 列名为 hc_tree_eligible。 |
| `analyze_pyscenic_modules.R` | [sc_regulon_specificity.py](../sctidy/sc_regulon_specificity.py) | 已有对应（有边界） | sc_regulon_specificity.analyze_pyscenic_modules(leaf_order='input') 与 R 原脚本对拍（cell/sample 模式、k=2/3/4、11 组 dist×hclust 方法含全零距离并列）：mean/rest/delta/RSS/nearest gap/合格行 z rtol 1e-10，rss_rank/module/row_order/合格性/一致性完全一致；默认 leaf_order='lexical' 对列置换不变（与 R 叶序不同）；不合格 regulon 的 z 为 NaN（R 为 sd:=1 的中心化值）；dist/hclust/cutree 为 R stats 移植（_r_hclust，48 组方法 R oracle 一致）；select_pyscenic_candidates 与 R 原函数对拍（tests/test_regulon_select_r_oracle.py：cell/sample 模式管线，min_consistency NULL/给定，min_comparable_samples 1/2/3，各阈值与 group_specificity，同值并列按 regulon C 序；手工表覆盖阈值边界与 NA；无样本信息时 min_consistency 报错及参数校验报错）：candidate_exploratory=hc_candidate、candidate_rank=hc_selection_rank（含 NA）、候选行序与 settings（attrs['candidate_selection']）完全一致，gap rtol 1e-10；样本支持仅在给定 min_consistency 时要求；hc_main_eligible 与 candidate_main 为 Python 扩展。 |
| `analyze_pyscenic_pseudotime.R` | [sc_regulon_pseudotime.py](../sctidy/sc_regulon_pseudotime.py) | 已有对应（有边界） | R 对应函数为 sc_regulon_pseudotime.analyze_pyscenic_pseudotime_r：与 R 原脚本对拍 4 组参数（tests/test_regulon_pseudotime_r_oracle.py：细胞级 Spearman rho/p、全局 BH FDR、dynamic、support、排除原因、自适应 bin 汇总/分样本 profile、轨迹 HC module/row order；rho/FDR/profile rtol 1e-10，p rtol 1e-8）。同模块 analyze_pyscenic_pseudotime/summarize_pyscenic_pseudotime 为 Python 自有的样本覆盖设计，不是 R 移植；原生接口为 exact barcode 策略。 |
| `annotate_clusters.R` | [sc_annotation.py](../sctidy/sc_annotation.py) | 已有对应（有边界） | sc_annotation.annotate_clusters 与 R 原脚本对拍：字符/因子聚类 × 4 种映射（original/固定 unmatched/unassigned 键）及整数/浮点聚类标签逐字一致（含 NA、空串）。 |
| `annotate_pyscenic_regulons.R` | [sc_regulon_annotation.py](../sctidy/sc_regulon_annotation.py) | 已有对应（有边界） | sc_regulon_annotation.annotate_pyscenic_regulons_go_kegg 复刻 R enrichGO(keyType SYMBOL/ENSEMBL/ENTREZID, readable)/bitr+enrichKEGG、top_n 与 summary pivot（clusterProfiler 4.22/enrichit 0.2.7：非 ENTREZID 键先映射 Entrez，全映射走 Entrez 递归+setReadable，部分未映射走 hybrid 键空间）；GO 用 OrgDb 3.24.6/GO.db 3.24.0 快照及同版本键表，6 组 R oracle（含 KEGG 冻结下载与 ENSEMBL hybrid）字符串、警告与 full_results 全表一致、数值 rtol 1e-10；@result 不按 cutoff 过滤（默认复刻，apply_cutoffs=True 按 get_enriched 过滤）；KEGG 为 live REST，下载失败报错而非 R 的静默 NULL；annotate_pyscenic_regulons 保留显式 gene_sets/background 本地 ORA。 |
| `as_expression_matrix.R` | [bulk_limma.py](../sctidy/bulk_limma.py) | 已有对应（有边界） | bulk_limma.as_expression_matrix 复刻 R 输入校验与 log2(x+1)，返回基因×样本 float DataFrame；gene_column 为 0-based（R 为 1-based），浮点/逻辑型基因 ID 拒绝而非依赖 as.character；R oracle（source 原脚本）相对误差 ≤4e-16。 |
| `build_trajectory_input_from_seurat.R` | [sc_trajectory_input.py](../sctidy/sc_trajectory_input.py) | 已有对应（有边界） | sc_trajectory_input.prepare_trajectory_input(rng='r') 移植 R set.seed/sample.int 流、因子水平顺序、每样本种子 seed+i 与单样本回退；与 R 原脚本对拍 5 例（全局、分数+数值标签、按样本平衡、单样本回退、未用因子水平）选中细胞与保留基因完全一致；默认 rng='numpy' 不等价；字符串按码点排序（等同 R C locale）。 |
| `calculate_seurat_gene_score_correlation.R` | [gene_score_correlation.py](../sctidy/gene_score_correlation.py) | 已有对应（有边界） | gene_score_correlation.calculate_gene_score_correlation 与 R 原脚本（UCell 2.18.0）对拍 spearman/pearson：细胞评分、细胞级与样本级 correlation/r²/p、sample_scores 行序与均值一致；样本均值采用 R mean() 算法以保留精确并列。 |
| `compare_cluster_marker_similarity.R` | — | gap | 文档对应；不宣称全参数、数值或绘图像素等价。 |
| `compare_monocle2_groups.R` | [monocle2_differential.py](../sctidy/monocle2_differential.py), [monocle2_beam.py](../sctidy/monocle2_beam.py), [monocle2_volcano_plotting.py](../sctidy/monocle2_volcano_plotting.py) | 已有对应（有边界） | compare_monocle2_groups/compare_monocle2_states（新增）/identify_monocle2_branch_genes/prepare_monocle2_branch_volcano/add_monocle2_custom_group 与 R（source 未修改原脚本，monocle 2.34.0/VGAM 1.1.14，仅会话内 igraph nei→.nei 适配）对拍：groups 3 例、states 2 例、branch 2 例在 diff_test_helper epsilon=1e-12 下 p/q abs 2e-7+rel 1e-7（实测 ≤3.6e-12）、均值/FC rel 1e-12，字符串/顺序/NA/逻辑及 FAIL→p=q=1 一致；源默认 epsilon=0.1 仅记录差距（q ≤0.046，非逐值等价）；volcano 图层数据 3 例、custom group 2 例、31 个错误分支一致；未复现 cds_subset S4（以 subset_cell_ids 代替）、gene_short_name、verbose/多核及 ggrepel 像素。 |
| `convert_gene_ids_to_symbol.R` | [gene_annotation_db.py](../sctidy/gene_annotation_db.py) | 已有对应（有边界） | gene_annotation_db.convert_gene_ids_to_symbol 单一入口：DataFrame（bulk）返回 {bulk_data, mapping}；AnnData/ScTidyObject 重命名 feature 轴并返回同类型（raw 独立保留、显式 uns 引用策略），边界见 GENE_ID_RENAMING.md；DataFrame 路径在同版本 OrgDb 3.24.6 快照下与 R convert_gene_ids_to_symbol 对拍 7 例（auto/SYMBOL/ENTREZID/ENSEMBL、hsa/mmu，含 ambiguous/unmapped/unrecognized、版本号、duplicate_symbol 与 collision 报错一致）；Seurat 对象重命名不在 oracle 内。 |
| `export_seurat_for_cellphonedb.R` | [sc_cellphonedb.py](../sctidy/sc_cellphonedb.py) | 不适用 | 不适用（非 gap）：R 脚本是 Seurat→h5ad 的 R→Python 桥接导出器；ScTidy 直接从 AnnData 在进程内运行 CellPhoneDB（sc_cellphonedb.run_cellphonedb_statistical），无需导出步骤。 |
| `export_seurat_umap_coordinates.R` | — | gap | 文档对应；不宣称全参数、数值或绘图像素等价。 |
| `filter_seurat_cells_by_gene_expression.R` | — | gap | 文档对应；不宣称全参数、数值或绘图像素等价。 |
| `find_10x_sample_paths.R` | [object_io.py](../sctidy/object_io.py) | 已有对应（有边界） | 文档对应；不宣称全参数、数值或绘图像素等价。 |
| `find_all_cluster_markers.R` | [sc_markers.py](../sctidy/sc_markers.py) | 已有对应（有边界） | sc_markers.find_all_markers 复刻 Seurat 6.0.1 FindAllMarkers（test="wilcox" 用 presto 1.1.0；test="t"/"LR" 复刻 DiffTTest/LRDETest，与 Seurat 6.0.1 实时 oracle 5 例对拍，基因/簇/顺序一致，p 相对误差 ≤2.6e-12）：R round(,3) pct、全组 avg_log2_fc、min.pct/min.diff.pct/logfc 预过滤、set.seed+sample 下采样、presto Wilcoxon、Bonferroni（全特征数）与 return.thresh，fixture 4 例行集合与顺序一致；脚本后过滤与 marker_score 由 sc_markers.filter_all_markers 复刻（排除 ENSG 与 MT-/RPL/RPS/HSP/MALAT1，严格不等号阈值，marker_score=avg_log2_fc*(pct.1-pct.2)*pct.1，簇内按分数降序，top_n 对应 slice_max；仅在合成表上对拍 R 后过滤块，行集合与顺序一致，未用 Seurat 对象与真实数据）；find_all_markers(method="scanpy") 为 scanpy 路线（Scanpy Wilcoxon，非 Seurat 复刻）；compute_score_markers 的 scran::scoreMarkers 由 sc_markers.score_markers 复刻（scran 1.34 默认参数：Cohen d/AUC/logFC.detected 成对效应、对称翻转、mean/min/median/max/rank 与 self/other 统计；2 例 7 组 rank 完全一致、相对误差<1e-13；无 block/pairings/lfc）；FindConservedMarkers 由 sc_markers.find_conserved_markers 复刻（metap 1.14 minimump 公式重实现，6 例 oracle 一致，相对误差 ≤1.5e-12）。 |
| `integrate_pyscenic_evidence.R` | [sc_regulon_evidence.py](../sctidy/sc_regulon_evidence.py) | 已有对应（有边界） | sc_regulon_evidence.integrate_pyscenic_evidence 与 R 原脚本（source analyze_pyscenic_modules.R、analyze_pyscenic_pseudotime.R 后，原样）对拍：同一合成数据分别走 R 与原生 modules→select_pyscenic_candidates→analyze_pyscenic_pseudotime_r→integrate 链 6 组（默认；无 pseudotime；hc_min_gap=0.004+三个 require=FALSE+unique_highest/min_rss 候选+某群无有效 pseudotime；legacy celltype 列+负 gap 阈值；cell 模式无样本列；State 作样本列且单样本群被 min_consistency/min_comparable_samples=2 剔除），另把扰动后的 R 表（cell 模式；NA eligible/module/gap/candidate/dynamic、Inf rho）同时喂给两端，15 个 R 报错分支同样报错：integrated_df 行序/键/逻辑含 NA 位置/整数/字符串/追加列名与顺序、tier 子集行序、settings 完全一致，浮点 rtol 1e-10。原生输入为单张 select_pyscenic_candidates 表（hc_eligible 列名为 hc_tree_eligible，hc_candidate=hc_difference_candidate 对应 candidate_exploratory），hc_selection_rank 按 R 定义新增；列名冲突、非字符串键、非布尔旗标等报错而不强制转换。 |
| `load_10x_samples.R` | [object_io.py](../sctidy/object_io.py) | 已有对应（有边界） | 文档对应；不宣称全参数、数值或绘图像素等价。 |
| `load_rdata.R` | [r_object_bridge.py](../sctidy/r_object_bridge.py), [object_io.py](../sctidy/object_io.py) | 已有对应（有边界） | 受限 R 对象导入桥接，不是任意 R workspace 载入。 |
| `load_scripts_to_env.R` | — | 不适用 | 不适用：R 的 sys.source 批量加载脚本到环境属于 R 会话基础设施；Python 用包导入（pip install -e . 后 import 模块），不迁移以避免执行任意目录代码。 |
| `load_visium_spatial.R` | [spatial_io.py](../sctidy/spatial_io.py) | 已有对应（有边界） | spatial_io.read_visium_list 对应 R load_visium_spatial：每目录以 read_visium 独立读取（保留各自坐标与图像），样品 ID 取自 mapping 名或目录 basename、要求唯一非空且不含冒号；tissue_only 对应 filter.matrix，add_qc_metrics 调 sc_qc.add_qc_metrics 添加 pct_mt/pct_hb/pct_rb，sample_column 写入样品 ID，返回 {sample_id: AnnData} named list，不合并、不归一化；matrix_file/load_images/image_resolution 为显式参数而非 R 的 filename/assay。tests/test_spatial_io.py 覆盖命名、QC、tissue_only 与报错分支；未与真实 Space Ranger 输出逐值对拍，不宣称与 Seurat 对象等价。 |
| `map_seurat_subcluster_annotations.R` | [sc_annotation_transfer.py](../sctidy/sc_annotation_transfer.py) | 已有对应（有边界） | sc_annotation_transfer.transfer_cell_labels(output_column, fallback_column, source_only="ignore") 对应 R 映射：重叠、子集独有细胞忽略、无重叠回退及 NA 子集标签报错与 R 一致；空串子集标签（missing_labels="error"）与 R 一样报错、空白串保留（R oracle 对拍）。 |
| `plot_cell_type_percentage.R` | [sc_composition_plotting.py](../sctidy/sc_composition_plotting.py) | 已有对应（有边界） | sc_composition_plotting.prepare_seurat_cell_type_percentage/plot_cell_type_percentage 与 R 原脚本（source 未修改，Seurat 5.4.0/ggplot2 4.0.1，LC_ALL=C）对拍 10 例（tests/test_cell_type_percentage_r_oracle.py：默认；group/cell_type 顺序+bar_width+图例位置+标题；命名部分配色；无名配色+不显示数值；无边界线；空白串标签；单组；factor/字符 facet；facet 单组）：p$data 与 ggplot_build 柱（x/xmin/xmax/ymin/ymax/fill/colour）、边界线段、数值标签、PANEL 布局、fill 图例（breaks/标题/颜色/反向）、y 刻度/标签/范围、每面板 x 标签、标题与图例位置一致，浮点 rtol 1e-10；14 个报错分支同样报错。默认配色 scales::hue_pal，命名配色部分覆盖并告警未匹配名；未观测的 order 名被忽略（同 R）。R 缺陷：长双精度 cumsum 使 100% 堆叠顶端为 100.00000000000001 时被 limits=c(0,100) 删除该段，Python squish 到 100 保留；像素未比较。 |
| `plot_cellchat_communication_dotplot.R` | [sc_cellchat_plotting.py](../sctidy/sc_cellchat_plotting.py) | 已有对应（有边界） | sc_cellchat_plotting.plot_cellchat_communication_dotplot 对应 R 原脚本（source 未修改）的长表点图：校验列名、丢弃 prob/pval 缺失行并告警、按 source/target 排序生成 "source → target" 有序因子、-log10(p) 以 .Machine$double.xmin 为下限并按 max_neg_log10_p 截顶、color_midpoint NULL 取已绘制概率中位数、scale_size_area(max_size=6) 与 scale_fill_gradient2 及 theme_bw 对齐；tests/test_cellchat_dotplot.py 覆核行序、数值、色阶中点与报错分支；未与 R 绘图对象逐层对拍，不宣称像素等价（shape=21 以 shape="o"+黑色描边近似）。 |
| `plot_clustree_overlay.R` | [sc_clustree_plotting.py](../sctidy/sc_clustree_plotting.py) | 已有对应（有边界） | sc_clustree_plotting.prepare_clustree_overlay/plot_clustree_overlay 与 R 原脚本（source 未修改，clustree 0.5.1/Seurat 5.4.0/ggplot2 4.0.1，LC_ALL=C）对拍 6 例（tests/test_clustree_overlay_r_oracle.py：默认；全部显示参数+dims；数值列+指数后缀；整数/字符混合列 format() 补齐；prop_filter 恰好并列；无保留边）：ggplot_build 各图层 x/y/xend/yend/colour/fill/size/alpha/shape/stroke/linewidth/label、geom 与箭头、scale limits、标签、coord/ratio、面板范围及重设主题项一致，浮点 rtol 1e-10；聚类按 R sort(unique(as.matrix())) 排序（全数值按数值，否则码点序），节点名 r<res>C<cluster> 复刻 R as.character 数字格式，边按 expand.grid 顺序且严格 > prop_filter；18 个报错分支同样报错。R 缺陷（clustree 按位置重标边的 from 分辨率水平，低分辨率无保留边时边着色错位）未复刻，Python 按真实来源分辨率着色。ggrepel 标签位置与像素未比较；components 为 0 起（R dims 1 起）。 |
| `plot_dotplot.R` | [sc_dotplot.py](../sctidy/sc_dotplot.py) | 已有对应（有边界） | sc_dotplot.prepare_seurat_dotplot/plot_dotplot 与 R 原脚本+Seurat 5.4.0 DotPlot（ggplot2 4.0.1，LC_ALL=C）对拍 8 例（tests/test_seurat_umap_dotplot_r_oracle.py：平铺+additional+缺失基因+常数基因+sort；scale_min=-1（R col.min）+group_order 过滤+不排序；命名面板+'' 面板；facet_column 平铺/面板/group_order；单组不缩放）：avg.exp/pct.exp/avg.exp.scaled/feature.groups、点 x/y/size/颜色（hex 逐字）、面板布局与每面板轴标签、size/colour limits、图例标题一致，浮点 rtol 1e-10；4 个报错分支同样报错。R mean/scale 算术（长双精度）已复刻；dot.min/scale.min/scale.max 未由 R 包装暴露；不支持 assay 切换（显式 source）。 |
| `plot_expression_violin.R` | [expression_violin.py](../sctidy/expression_violin.py) | 已有对应（有边界） | expression_violin.plot_expression_violin（及 prepare_*/test_seurat_violin_comparisons/plot_*）与 R 原脚本（source 未修改，Seurat 5.4.0/ggplot2 4.0.1，LC_ALL=C）对拍 13 例（tests/test_expression_violin_r_oracle.py：Seurat 5 例含中文/空白组、单细胞组、并列与常数基因、元数据特征、命名/无名配色、多特征 patchwork；faceted Seurat 3 例；bulk 3 例含 log、alias、缺失/常数/样本不足基因、矩阵输入；faceted bulk 2 例）：ggplot_build 小提琴（density/scaled/violinwidth 与 ggplot2 4.0 分位数行，StatYdensity nrd0+FFT 原生移植）、箱线五数/notch/离群点、中位数点、比较括号与 p 值文本、PANEL 布局与分面条标签、每面板 x 标签与 y 范围、fill 映射、标题/轴标题/caption、图例位置及 stats 表逐列一致（p/BH rtol 1e-10，标签逐字：bulk format.pval、Seurat/faceted signif(.,3)），浮点 rtol 1e-10（FFT 密度另加 1e-12×组最大值绝对下限）；18 个报错分支同样报错；jitter 图层不比较（R RNG）。bulk log_transform 默认 TRUE 与 R 一致（2026-11-22 起；输入应为 TPM 等线性尺度，已 log 数据须显式 False；细胞忽略该参数同 R），默认对拍例不传该参数。保留差异：Seurat 多特征返回逐特征图组合（非单个分面 ggplot）；Python 需显式 source（R FetchData 默认 assay）。未覆盖：包缺失报错、Seurat 全特征常数 y 范围回退、无有效观测报错；像素未比较。 |
| `plot_monocle2_gene_trends.R` | [monocle2_plotting.py](../sctidy/monocle2_plotting.py) | 已有对应（有边界） | monocle2_plotting.plot_monocle2_gene_trends 与 R 原脚本（source 未修改，monocle 2.34.0/ggplot2 4.0.1/ggnewscale 0.5.2/mgcv 1.9-4，LC_ALL=C，newCellDataSet 合成数据）对拍 9 例（tests/test_gsea_gene_trends_r_oracle.py：overall/by_state × loess/gam、命名/无名自定义配色、free_y_scale=FALSE、无描边、重复 gene_ids、单 State 警告、缺失基因警告、非有限 pseudotime/表达、facet_column）：ggplot_build 点（面板内行序、x/y/size/alpha、颜色 hex 逐字：默认 hue_pal(c=100,l=60) alpha .9）、白色描边层（linewidth+.8）、曲线颜色（hue_pal(c=150,l=45)/用户色/overall_curve_color）、PANEL 布局（基因 C 序排序、分面水平）、色阶名称/limits/取值、free y、面板范围、轴标题、图例位置与粗体分面条一致；loess（scikit-misc cloess，同算法）rtol 1e-10（实测最大相对差 ~7e-13）；gam（原生 _gam_cs REML vs mgcv）网格 x rtol 1e-10、拟合值 ≤1e-5×组曲线范围（ALGORITHMIC_REPLACEMENT_GAM.md 预设验收限，实测 2.5e-8）；10 个报错分支同样报错。返回 plotnine ggplot 本身（2026-11-22 起，原 dict plot/df/missing_gene_ids）；by_state 第二个 ggnewscale 图例“<color_column> (curves)”不绘制（曲线颜色一致，测试断言该偏差）；Python 在 loess<8/gam<k 个不同 pseudotime 时报错而非静默缺曲线；gam_weight_column 为 Python 扩展；未发现 R 缺陷；像素未比较。 |
| `plot_preranked_gsea_gene.R` | [gsea_plotting.py](../sctidy/gsea_plotting.py) | 已有对应（有边界） | gsea_plotting.prepare_preranked_gsea_curve + plot_preranked_gsea_gene 与 R 原脚本（source 未修改，enrichplot 1.26.6/clusterProfiler 4.14.6/DOSE 4.0.1/org.Hs/Mm.eg.db 3.20.0/ggplot2 4.0.1/patchwork 1.3.2，LC_ALL=C）对拍 12 例（tests/test_gsea_gene_trends_r_oracle.py：真实 clusterProfiler::GSEA gseaResult（ENTREZID）+ 编辑结果的格式边界；成员/非成员、rank 1/N、一个 SYMBOL 对两个 ranked ENTREZID（HBD）、OrgDb 外 symbol、未排名 symbol、exponent 0.5、mmu）：三个 gseaplot2 面板逐个 ggplot_build——running ES 线 x/y（末点解析为 0，加 1e-12×max|ES| 绝对下限）、颜色 #2a78d6、NES/FDR/p 标签文本与样式、hits linerange、enrichplot findInterval 秩色带（Brewer Blues/Reds）、ranked metric 线段、红色虚线 marker 与文字、标题/轴标题、面板范围（含 c(.05,.25) y 扩展），gene_marker 表（gene_symbol/entrez_id/rank/statistic/in_pathway）与三条 R 警告逐字一致，浮点 rtol 1e-10；5 个报错分支同样报错。SYMBOL→ENTREZID 用调用者提供的 symbol_map（oracle 传入 R mapIds 结果）或内置离线快照（版本新于 3.20.0，测试 symbol 一致；不同 OrgDb 版本可能不同），无 R 运行时依赖。返回三面板 plotnine Stack（2026-11-22 起）；边界：patchwork heights c(1.5,.5,1)、clip='off'、边距与小数 hjust/vjust（对齐取 left/center/right/top）不复刻；未发现 R 缺陷；像素未比较。 |
| `plot_pyscenic_auc_ggplot.R` | [sc_regulon_auc_plotting.py](../sctidy/sc_regulon_auc_plotting.py) | 已有对应（有边界） | sc_regulon_auc_plotting.prepare_pyscenic_auc/plot_pyscenic_auc_ggplot 与 R 原脚本（source 未修改，Seurat 5.4.0/ggplot2 4.0.1，LC_ALL=C）对拍 26 例（tests/test_pyscenic_plots_r_oracle.py：df、geom_raster 层数据、分面、逐面板标签、填充 limits/breaks/labels/颜色、警告/报错文本）：_r_hclust 全部 dist×hclust、R rowMeans/sd 长双精度（常数行 SD=0）、hcl.pals 调色板与 col2rgb 颜色解析、Lab 渐变 values=c(0,.5,1)；R 报错中错误参数名（seurat_obj/scale_row/pyscenic_res，L119/148/194/202）不复制；Python 扩展：auc_raw 列、facet_value 列名、无聚类时允许 NA；不比较像素。 |
| `plot_pyscenic_modules_ggplot.R` | [sc_regulon_module_plotting.py](../sctidy/sc_regulon_module_plotting.py) | 已有对应（有边界） | sc_regulon_module_plotting.prepare_pyscenic_modules_heatmap + plot_pyscenic_modules_ggplot 与 R 原脚本（source 未修改，ggplot2 4.0.1，LC_ALL=C）对拍 16 例（tests/test_pyscenic_plots_r_oracle.py：drawn df=prepare(...).loc[selected]、tile 层数据、行列水平、列聚类 _r_hclust 全部方法（未绘制组置后）、HCL/向量调色板与 Lab 渐变、警告/报错文本）；原生列名 mean_auc/mean_auc_z/... 对应 R hc_*，两步 API 保留；不比较像素与旋转标签对齐。 |
| `plot_pyscenic_sample_diagnostics.R` | [sc_regulon_plotting.py](../sctidy/sc_regulon_plotting.py) | 已有对应（有边界） | sc_regulon_plotting.plot_pyscenic_sample_diagnostics（输入 summarize_pyscenic_auc(level='sample', min_cells_per_sample_group=1)）与 R 原脚本（source 未修改，Seurat 5.4.0/ggplot2 4.0.1，LC_ALL=C）对拍 4 例（tests/test_pyscenic_plots_r_oracle.py：p$data 行序/均值、hline/point 层数据、分面布局、C 区域排序的样本轴与图例、hue_pal 颜色与 pch 16/17/15/3/7/8 形状、标题/副标题）；无有效细胞的组合不绘制；R 在 show_mean_line=FALSE 时仍写“dashed line”副标题（L304，R 缺陷不复制）；pch 7 字形与文字摆放为绘制边界。 |
| `plot_spatial.R` | [sc_spatial_plotting.py](../sctidy/sc_spatial_plotting.py) | 已有对应（有边界） | sc_spatial_plotting.prepare_seurat_spatial/plot_spatial 与 R 原脚本（source 未修改，Seurat 5.4.0/ggplot2 4.0.1，LC_ALL=C）对拍 28 例（tests/test_seurat_spatial_r_oracle.py：无图像元数据坐标分支 13 例——缺失/空白分类、因子、命名/无名配色、基因/得分、order、expression_range+自定义渐变、多特征 ncol、facet/split 含 NA；原生 Seurat 图像分支 15 例——合成 VisiumV2 lowres/hires、pt.size.factor、常数特征、split、多特征）：逐个 patchwork 子图的 ggplot_build x/y/colour/fill/alpha/PANEL、scale limits 与映射颜色、标题/图例标题、分面布局与标签、coord ratio、y 反转、面板范围、图例位置、空白主题项，以及原生分支 spot npc 尺寸、crop、图像尺寸与视口一致，字符串/顺序/NA/颜色精确、浮点 rtol 1e-10；R set.seed/sample 抽样、SpatialColors、viridis、hue、wrap_dims 直接对拍；14 个报错分支同样报错。原生分支经新参数 visium=（单个 AnnData Visium 库）进入；R 静默忽略或绘制异常的选项（point_size/point_alpha/expression_range/expression_colors/order、facet_column 致 crop=FALSE、split_by 时 title 落在未绘制的 patchwork filler、''/NA 字符类别被绘为水平）报错而不复刻。未覆盖：scattermore 渲染（Python 走 geom_point 分支）、非 Visium 图像、多图像、像素。 |
| `plot_umap.R` | [sc_embedding_plotting.py](../sctidy/sc_embedding_plotting.py) | 已有对应（有边界） | sc_embedding_plotting.prepare_seurat_umap/plot_umap 与 R 原脚本（source 未修改，Seurat 5.4.0/ggplot2 4.0.1，LC_ALL=C）对拍 13 例（tests/test_seurat_umap_dotplot_r_oracle.py：默认分类；中文分类标签+命名配色；filter_unassigned+命名部分配色；split+无名配色；split_levels+axis_labels=FALSE；facet_column；facet_column 面板 Dim_2 范围互不重叠；reduction='spatial'；基因/元数据连续值+split/facet；expression_range+expression_colors+order=FALSE；多特征 patchwork 含 facet）：ggplot_build 绘制细胞及顺序、x/y、颜色（hex 逐字）、size/alpha、中位数标签与计数标签图层、PANEL 布局、图例水平/limits、轴/图例标题一致，浮点 rtol 1e-10；6 个报错分支同样报错。有意偏离 R（2026-11-22，test_documented_umap_deviations 逐项断言 R 值、Python 值与原因）：多特征+facet_column 时 R 递归丢弃 facet_column、面板按首次出现排序，Python 保留 facet_column、面板按分面列水平（非分类列同单特征首次出现规则）。计数标签在每个分面面板画一个多行文本块（每类别一行，按类别水平顺序），位置 x = 全图 max(Dim_1)-count_position、y = 全图 max(Dim_2)，与 R 现行脚本一致。stringr::str_sort(numeric=TRUE) 对可打印 ASCII 与中日韩统一汉字（基本区+扩展 A，按 R 生成的部首笔画序表 _icu_han_order.py）逐字复刻并与 R 对拍；其他字符（全角、带重音拉丁、希腊等）按码位回退排序并告警一次，顺序可能与 R 不同；坐标或取值非有限的细胞不绘制并告警移除数量；ggrepel 最终位置、主题字号与像素未比较；多特征时 Python 每次调用一个 source（R FetchData 自动区分基因/元数据）；未实现 assay/layer 选择与 colors 别名。 |
| `read_pyscenic_regulon_activity.R` | [sc_regulon_io.py](../sctidy/sc_regulon_io.py), [sc_aucell_thresholds.py](../sctidy/sc_aucell_thresholds.py), [sc_regulon_group_plotting.py](../sctidy/sc_regulon_group_plotting.py) | 不适用 | 不适用：loom 输入已整体放弃；原 sc_regulon_io.read_pyscenic_regulon_activity（h5py 读取 pySCENIC aucell.loom）已删除，无替代 reader。请用 sc_regulon_inference.run_pyscenic_aucell 原生计算 AUC，或直接传入 cells x regulons AUC DataFrame（例如用 pandas 读取的外部 pySCENIC CSV）。同文件中仍有对应的部分：method="binary" 的 AUCell_exploreThresholds 由 sc_aucell_thresholds.explore_aucell_thresholds 复刻（AUCell 1.28 + mixtools 2.0：ks.test、hist、density、normalmixEM k=2/3 与 R RNG 流，set.seed 后 3 组 fixture 选定方法/阈值/候选表一致，RNG 末位置一致；全零 regulon 阈值 NA），以 sc_regulon_io.binarize_pyscenic_activity 严格 > 二值化；plot_pyscenic_auc_by_group 对应 sc_regulon_group_plotting.prepare_pyscenic_auc_by_group/plot_pyscenic_auc_by_group。 |
| `remove_ambient_rna_soupx.R` | [sc_ambient_rna.py](../sctidy/sc_ambient_rna.py) | 已有对应（有边界） | 文档对应；不宣称全参数、数值或绘图像素等价。 |
| `rerun_seurat_umap.R` | [dimensionality.py](../sctidy/dimensionality.py) | 已有对应（有边界） | 文档对应；不宣称全参数、数值或绘图像素等价。 |
| `run_bulk_deseq2.R` | [bulk_deseq2.py](../sctidy/bulk_deseq2.py) | 已有对应（有边界） | 文档对应；不宣称全参数、数值或绘图像素等价。 |
| `run_bulk_limma.R` | [bulk_limma.py](../sctidy/bulk_limma.py) | 已有对应（有边界） | TPM 路径 run_bulk_limma_expression（经 run_bulk_limma_design）、counts 路径 run_bulk_limma（单一原始 counts 入口，两组即单 contrast）与 R 原脚本对拍（3 组多 contrast 含加权平均；TPM 统计、B、FoldChange、DEGs 与 counts filterByExpr→TMM→voom 统计 rtol 1e-10）；已修正 voom span 默认（R span=0.5, adaptive.span=FALSE）；counts 表保留全部基因（过滤基因 NA），B/FoldChange/DEGs 已补（log2_fc_cutoff/p_value_cutoff/p_value_column；过滤基因这三列为 NA，不标 nonsig；R oracle 对拍 counts 入口的多 contrast 与两组用法）；火山图按 R 复刻（p 下限 double.xmin、简单 ±1 contrast 标题「A vs B」/图例「A-high」，否则 contrast 原文/Positive/Negative contrast，图例计数、副标题、label_log2_fc_up/down 标注基因集合与 R 对拍一致；标签位置 adjustText≠ggrepel 不比较）；组名须为 Python 标识符。 |
| `run_cellchat.R` | [sc_cellchat.py](../sctidy/sc_cellchat.py) | 已有对应（有边界） | sc_cellchat 原生实现，移植自 CellChat 2.2.0（623f48f），以 R 4.6.2 环境的 CellChat 2.2.0.9001（75253cd）验证：数据库子集与 over-expressed 基因/互作选择与冻结的 R CellChat 导出对拍（tests/test_sc_cellchat_db_selection.py）；triMean/truncatedMean 组均值、通讯概率、filterCommunication、通路汇总与 aggregateNet 与实时 R oracle 对拍（tests/test_sc_cellchat_r_oracle.py，rtol 1e-12，count 精确）；置换 p 值在注入 R 置换矩阵时与 R 完全一致，生产路径使用 NumPy RNG，不逐位复现 R RNG，与 R 的差异在预声明二项界内、显著性判定一致；空间分支未移植，不宣称完整 CellChat 等价。 |
| `run_gsva.R` | [gsva_analysis.py](../sctidy/gsva_analysis.py) | 已有对应（有边界） | gsva_analysis.run_gsva（GSEApy 1.3.2 Rust）配合 bulk_limma.as_expression_matrix 与 R run_gsva.R（GSVA 3.0.0 gsvaParam）对拍 Gaussian（log_transform TRUE/FALSE）与 Poisson，绝对误差 ≤1e-12，尺寸过滤后集合一致；常数行（含全零行）按 R 丢弃并告警；compare_gsva_groups 复刻 compare_gsva_scores（~0+group、makeContrasts、eBayes、topTable sort.by=B 含并列顺序；多组合并方差、单样本组、加权 contrast），与 R 的 logFC/AveExpr/t/P/adj.P/B rtol 1e-10、行序/Direction/Significant 一致；duplicate_genes="first" 复刻 R 保留首行并告警（默认 "error"）；输入行序反转使 GSEApy 并列秩等同 R colRanks(ties.method="last")，Gaussian 核饱和产生的精确并列 ≤1e-12。边界：Poisson 核近似并列（末位差异）无法逐位一致；Python 排除覆盖全部背景基因的集合（GSEApy）；组名须为 ASCII 标识符。 |
| `run_mfuzz_clustering.R` | — | gap | 文档对应；不宣称全参数、数值或绘图像素等价。 |
| `run_monocle_trajectory.R` | [monocle2_trajectory.py](../sctidy/monocle2_trajectory.py), [monocle3_trajectory.py](../sctidy/monocle3_trajectory.py), [monocle_trajectory_plotting.py](../sctidy/monocle_trajectory_plotting.py) | 已有对应（有边界） | monocle2_trajectory.run_monocle2_trajectory/order_monocle2_cells、monocle_trajectory_plotting.plot_monocle2_trajectory/plot_monocle3_trajectory/plot_monocle_trajectory、monocle3_trajectory.map_umap_to_monocle3、pseudotime_composition_plotting.plot_monocle2_pseudotime_composition_breakpoints、sc_pseudotime_composition.compare_pseudotime_composition_bin_sensitivity 与 R 原脚本（source 未修改，monocle 2.34.0/monocle3 1.4.26/ggplot2 4.0.1，LC_ALL=C）对拍（tests/test_monocle_trajectory_r_oracle.py，11 例）：monocle2 HVG/DE 顺序/q（diff_test_helper epsilon 0.1→1e-12）/ordering 基因/summary；R Z/Y/MST 输入 ordering 后 Pseudotime（rtol 1e-10）/State/根细胞/分叉点一致；DDRTree 在 R 迭代数（max_iter=3）下端到端一致（Z/Y 逐轴符号除外），默认停止规则不同为已记录边界；monocle2/monocle3 绘图 ggplot_build 图层数据、分面、范围、色阶、轴标签一致；断点图三张表与图层、敏感性 R 命名结果、UMAP 映射报错顺序与子集一致。已记录 R 偏差（不复刻）：堆叠 celltype 面板每面板只用首色（L573–600）；plot_monocle3_trajectory 的 pseudotime 缺失检查不可达（L1753–1754，monocle3::pseudotime 先报错）。边界：seurat_object 标签来源、ggrepel/check_overlap 文本位置、patchwork 高度、monocle3 端到端（UMAP/Leiden RNG）。 |
| `run_overrepresentation_analysis.R` | [overrepresentation.py](../sctidy/overrepresentation.py) | 已有对应（有边界） | overrepresentation.run_overrepresentation_analysis 复刻 clusterProfiler 4.22 enrichGO/enrichKEGG（enrichit 0.2.7 ora_gson + get_enriched：Count>0 家族、逐行 q 过滤、oddsRatio/SetSize/DESize/UniverseSize）；10 组合成 fixture 对拍（R 4.6.2，OrgDb 3.24.6，GO.db 3.24.0，GOSemSim 2.40；p/p.adjust/qvalue rtol 1e-10，字符串与顺序一致）；KEGG 用冻结下载，category 用 4.14.6 冻结表，不宣称 live 数据库一致。 |
| `run_preranked_gsea.R` | [preranked_gsea.py](../sctidy/preranked_gsea.py), [fgsea_gsea.py](../sctidy/fgsea_gsea.py) | 已有对应（有边界） | preranked_gsea 为 GSEApy 置换法（非 fgsea 等价）；fgsea_gsea.fgsea_multilevel 复刻 fgsea 1.40 fgseaMultilevel（prepareStats 整数缩放、R/C++ RNG、凸包累计 ES、EsRuler 多层抽样含精确 score_t 比较与哈希并列），R 4.6.2 fixture 4 组完整调用与 C++ 内核 ES/NES/leading edge 一致、p/log2err 相对误差 <1e-10；run_fgsea_gsea 复刻 clusterProfiler 4.22 GSEA()（enrichit 0.2.7 gsea_gson 多层法：std::mt19937 + libstdc++ 分布、movesScale 2、libstdc++ std::sort 层排序；qvalue 2.46 由 _qvalue 复刻），R 4.6.2 fixture 6 组 C++ 内核与 7 组完整 GSEA() 表字符串列与警告一致、数值相对误差 <1e-10。KEGG/GO 基因集获取与 bitr 映射不在此函数内。 |
| `run_qc_report.R` | [sc_qc.py](../sctidy/sc_qc.py), [sc_qc_flags.py](../sctidy/sc_qc_flags.py), [sc_qc_filter.py](../sctidy/sc_qc_filter.py), [sc_qc_plotting.py](../sctidy/sc_qc_plotting.py) | 已有对应（有边界） | sc_qc_filter.preview_qc_mad/filter_qc_mad/run_qc_report（新增）复刻 R preview/filter/report；MAD 引擎为 filter_qc（scuttle isOutlier：median ± nmads×(1.4826×median|x−median|)，严格越界，log10(x+1) 用 C log10，乘法顺序同 R，缺失值剔除，全缺失 batch 剔除而非报错）；R oracle（tests/test_seurat_qc_report_r_oracle.py，source 原脚本，scuttle 1.16.0/Seurat 5.4.0/ggplot2 4.0.1）对拍 4 组 filter、3 组 preview（打印 %.3g 文本 + 全精度阈值）、4 组 report：qc_table/outlier_cells/保留细胞/metric 与 batch 汇总（factor 水平序、字符 C 序）/params 完全一致，浮点 rtol 1e-10，阈值上恰好保留、超 1 ulp 剔除；散点/小提琴/密度图数据与分面布局（PANEL/ROW/COL）一致（pivot 行序为 metric-major，非 R cell-major，绘制无差别），未比较像素/KDE/jitter；18 个 R 报错分支同样报错。R 缺陷：summary_table 的 removed_fraction 恒为 1/total（tibble 内 length(outlier_cells) 指向刚建列），Python 输出 outlier/total；未实现：verbose 打印、output_directory/prefix/save_* 文件输出、非 log 列 Inf（拒绝）、重复 log_columns（拒绝）；R 脚本不计算 mt/ribo 百分比（由 add_qc_metrics 负责，见 split_seurat_by_ident）。 |
| `run_rctd.R` | [spatial_deconvolution.py](../sctidy/spatial_deconvolution.py) | 已有对应（有边界） | spatial_deconvolution 原生 RCTD：full/doublet/multi 模式与冻结的 spacexr 2.2.1 输出对拍（权重 atol 0.0006–0.0008，似然 atol 3e-12，doublet/multi 分类一致）；为合成 fixture，不宣称完整 spacexr/RCTD 等价。`run_rctd_list` 对应 R `run_rctd_list`：各切片独立拟合、共享 reference 与全部切片共有基因交集（`genes` 给出时按其次序交），逐切片结果与同一基因集、同 seed 的单次 `run_rctd` 完全一致（tests/test_spatial_rctd_list.py 逐权重/fit 对拍，含切片命名、共享基因与报错分支）。 |
| `run_seurat_clustering.R` | [sc_workflow.py](../sctidy/sc_workflow.py), [sc_clustering.py](../sctidy/sc_clustering.py), [sc_snn_clustering.py](../sctidy/sc_snn_clustering.py) | 已有对应（有边界） | sc_workflow.run_seurat_clustering 以固定参数组合 build_snn_graph/find_snn_clusters/run_seurat_umap 对应整个 R 函数（未做端到端 R 对拍）；sc_snn_clustering 复刻 FindNeighbors SNN（精确 kNN，对应 nn.method='rann'；默认 annoy 为近似）与 FindClusters algorithm 1-3（ModularityOptimizer 精确移植 + GroupSingletons，Seurat 5.4.0 fixture 标签一致）；sc_clustering 为 scanpy/Leiden 工作流；sc_snn_clustering.run_seurat_umap 采用 Seurat RunUMAP 参数与默认值（umap-learn 计算，坐标非 uwot 逐位一致；邻域保持度与 Seurat 换 seed 波动相当）。 |
| `run_seurat_integration.R` | [sc_workflow.py](../sctidy/sc_workflow.py), [sc_integration.py](../sctidy/sc_integration.py), [sc_cell_cycle.py](../sctidy/sc_cell_cycle.py) | 已有对应（有边界） | sc_workflow.run_sample_integration 以固定参数组合现有步骤对应整个 R 函数（未做端到端 R 对拍）；相关原生整合模块，不能由命名推断 Seurat 数值等价；CellCycleScoring/AddModuleScore 由 sc_cell_cycle 复刻（R RNG 移植，Seurat 5.4.0 fixture 数值一致），ScaleData 由 scanpy_workflow.scale_data(flavor='seurat', vars_to_regress=...) 复刻；本脚本只用 HarmonyIntegration，同名 sc_seurat_integration.run_seurat_integration 是 Seurat 6.0.1 IntegrateLayers CCA/RPCA 的 exact 模式移植，不对应本脚本。 |
| `run_seurat_label_transfer.R` | [sc_anchor_transfer.py](../sctidy/sc_anchor_transfer.py), [sc_label_prediction.py](../sctidy/sc_label_prediction.py) | 已有对应（有边界） | sc_anchor_transfer 提供 exact 模式 LogNormalize pcaproject/rpca/cca anchors 与元数据写入，R oracle（RANN、精确 SVD）下 anchors 与预测一致；jpca 与 cca 默认 weight 按 Seurat 5.4.0 报错，cca 需 weight_reduction=cca；R 默认 irlba/Annoy 仅作诊断；SCT/lsiproject 未实现；sc_label_prediction 是独立 PCA/kNN baseline。 |
| `run_seurat_subcluster_workflow.R` | [sc_subcluster.py](../sctidy/sc_subcluster.py) | 已有对应（有边界） | sc_subcluster.rerun_subclustering(hvg_flavor='seurat_v3') 对 Seurat 5.4.0 FindVariableFeatures(vst) 对拍（统计量相对误差 ≤5e-14，top-200 集合一致，近并列可换序）；默认 hvg_flavor='seurat' 为 dispersion 法，非 vst；其余步骤为文档对应。 |
| `run_singler_annotation.R` | [sc_singler.py](../sctidy/sc_singler.py) | 已有对应（有边界） | sc_singler.run_singler 在 dense log-expression 上复刻 SingleR 2.16.0 SingleR(test, ref, labels, de.method='classic', de.n, quantile, fine.tune, tune.thresh, prune, clusters)；R oracle（tests/test_singler_r_oracle.py，固定种子合成数据 13 例：默认、de_n、no_fine_tune、字符/因子 clusters、并列、多轮 fine-tune、quantile 0/1、缺失标签与基因顺序、de_n=0、单标签、dgCMatrix 稀疏输入）下每标签对 marker 数、labels/pruned_labels/cluster 名逐字一致，dense scores 与 delta_next 逐位一致，稀疏输入绝对误差 ≤1e-13。未移植：de.method 'wilcox'/'t'、aggr.ref、restrict（features）显式 NotImplementedError；不写 Seurat 对象或文件；R 脚本的绘图/保存步骤未组合。 |
| `run_spatial_sctransform.R` | [sc_sctransform.py](../sctidy/sc_sctransform.py) | 已有对应（有边界） | 文档对应；不宣称全参数、数值或绘图像素等价。 |
| `select_monocle2_composition_bins.R` | [sc_pseudotime_composition.py](../sctidy/sc_pseudotime_composition.py) | 已有对应（有边界） | sc_pseudotime_composition.select_pseudotime_composition_bins 与 R（sys.source run_monocle_trajectory.R）对拍 3 例（合并网格、不合并、默认网格；并列 pseudotime、排除 NA/空类型/NaN）：选择状态、k/m、段数、score（相对 1e-10）、候选表、bin/composition/cell_groups/sample_support 一致，比例相对误差 ≤1e-15。 |
| `select_pyscenic_elastic_net.R` | [sc_regulon_elastic_net.py](../sctidy/sc_regulon_elastic_net.py) | 已有对应（有边界） | sc_regulon_elastic_net.select_pyscenic_elastic_net(backend='glmnet') 复刻 R cv.glmnet one-vs-rest（_glmnet_binomial 路径驱动 + clean-room _glmnet_irls IRLS-WLS 求解器，当前参考 glmnet 5.2 / R 4.6.2，仅作黑盒 oracle，fixture 数值与早先 glmnet 4.1.10 版逐字节相同；R set.seed 流移植使样本折号逐位一致；lambda 相对误差 ≤1.6e-15，入选/方向/频率一致）；默认 backend='sklearn' 为 saga 近似，不等价。 |
| `set_seurat_group_order.R` | [verbs.py](../sctidy/verbs.py) | 已有对应（有边界） | 文档对应；不宣称全参数、数值或绘图像素等价。 |
| `split_seurat_by_ident.R` | [sc_sample_split.py](../sctidy/sc_sample_split.py) | 已有对应（有边界） | sc_sample_split.split_by_ident 复刻 run_qc=FALSE/TRUE 组合（拆分→rename_cells_to_barcode→add_qc_metrics→[filter_qc 每样本 MAD 过滤]→sample→裁剪 metadata），rename_cells_to_barcode/remove_cell_prefix 对应 R 辅助函数；R oracle 对拍样本顺序、细胞名、列与 QC 百分比一致（rtol 1e-14），run_qc=TRUE 三组参数下每样本保留细胞完全一致；R 报告的预览打印/绘图/保存未组合；pct 分母用实际 counts 总数（Seurat 用存储 nCount）；R 显式 prefix 模式多细胞时下标越界，Python 按文档意图实现。 |
| `subtract_cells_from_sample_list.R` | [sc_sample_split.py](../sctidy/sc_sample_split.py) | 已有对应（有边界） | 文档对应；不宣称全参数、数值或绘图像素等价。 |
| `write_pyscenic_loom.R` | — | 不适用 | 不适用：ScTidy 存储统一为 h5ad，loom 已整体放弃；原 sc_regulon_loom.write_pyscenic_loom 已删除，无替代 writer。pySCENIC GRN/AUCell 在进程内直接消费 DataFrame（sc_regulon_inference.run_pyscenic_grn/run_pyscenic_aucell）。 |

## 最近五个 R 文件

“最近”按本次扫描文件系统 mtime（非 Git 提交时间）；相同 mtime 按文件名排序。

| R 文件 | mtime (UTC) | 对应 / gap |
| --- | --- | --- |
| `plot_cell_type_percentage.R` | 2026-12-03T08:41:41.334454+00:00 | `sc_composition_plotting.py` |
| `plot_spatial.R` | 2026-12-03T08:41:41.334454+00:00 | `sc_spatial_plotting.py` |
| `plot_umap.R` | 2026-12-03T08:41:41.330454+00:00 | `sc_embedding_plotting.py` |
| `run_monocle_trajectory.R` | 2026-12-03T08:11:30.326554+00:00 | `monocle2_trajectory.py`, `monocle3_trajectory.py`, `monocle_trajectory_plotting.py` |
| `split_seurat_by_ident.R` | 2026-12-03T08:11:30.326554+00:00 | `sc_sample_split.py` |

## 完整 Python 模块 / 顶层函数 / 签名

### `_api_utils.py`

源码：[_api_utils.py](../sctidy/_api_utils.py)；私有模块（内部实现）。

```python
reduction_names(adata)
resolve_reduction(adata, reduction, *, param='reduction')
data_type_of(data)
require_single_cell(data, function)
single_cell_only(function)
accepts_sctidy_object(function)
format_resolution(resolution)
cluster_column(source, algorithm, resolution, prefix=None)
reduction_name_of(adata, obsm_key)
graph_reduction(adata, graph_key)
snn_graph_type(adata, graph_key)
neighbors_graph_type(adata, neighbors_key)
cluster_collision_error(adata, column, *, graph_key, use_rep, prefix=None)
record_cluster_columns(root, entries)
parse_resolution(token)
qc_assay(data)
renamed_column_error(name, assay='RNA', where='obs')
check_retired_stat_columns(table, where, retired=None)
check_renamed(names, assay='RNA', where='obs')
nonempty_strings(values, name, *, unique=False)
```

类（非顶层函数）：`RenamedColumnError`

```text
{
  "kind": "class",
  "constructor": null,
  "methods": {},
  "props": []
}
```

### `_cellchat_native.py`

源码：[_cellchat_native.py](../sctidy/_cellchat_native.py)；私有模块（内部实现）。

```python
import_cellchat_db(*, species=DEFAULT_SPECIES, metadata, tables=None, directory=None)
select_cellchat_resource(data, *, database, source, groupby, species=DEFAULT_SPECIES, min_pct=0, log_fc_cutoff=0, p_value_cutoff=0.05, only_pos=True, variable_both=True, do_fast=False, design='one-versus-rest', memory_budget_mb=512)
```

### `_cellphonedb_native.py`

源码：[_cellphonedb_native.py](../sctidy/_cellphonedb_native.py)；私有模块（内部实现）。

```python
extract_dataframes_from_db(cpdb_file_path)
get_interactions_genes_complex(cpdb_file_path)
counts_preprocessor(counts, meta)
get_involved_complex_composition_from_protein(proteins, complex_compositions)
map_complex_to_protein_row_ids(complex_composition, counts)
get_significant_means(real_mean_analysis, result_percent, min_significant_mean=None)
shuffle_meta(meta)
build_clusters(meta, counts, complex_to_protein_row_ids, skip_percent)
filter_counts_by_interactions(counts, interactions)
filter_empty_cluster_counts(counts)
get_cluster_combinations(cluster_names)
build_result_matrix(interactions, cluster_combinations, separator)
mean_analysis(interactions, clusters, cluster_combinations, separator)
percent_analysis(clusters, threshold, interactions, cluster_combinations, separator)
shuffled_greater_than_real(shuffled_mean_analysis, real_mean_analysis)
shuffled_analysis(iterations, meta, counts, interactions, cluster_combinations, complex_to_protein_ids, real_mean_analysis, threads, separator)
build_percent_result(real_mean_analysis, real_percents_analysis, statistical_mean_analysis, interactions, cluster_combinations, base_result, separator)
interacting_pair_build(interactions)
build_significant_means(real_mean_analysis, result_percent, min_significant_mean=None)
filter_interactions_by_counts(interactions, counts, complex_composition)
get_involved_complex_from_counts(counts, complex_composition)
prefilters(interactions, counts, complexes, complex_compositions)
add_multidata_and_means_to_counts(counts, genes, counts_data)
deconvolute_interaction_component(interactions, suffix, counts_data)
deconvolute_complex_interaction_component(complex_compositions, genes_filtered, interactions, suffix, counts_data)
deconvoluted_complex_result_build(clusters_means, clusters_percents, interactions, complex_compositions, counts, genes, counts_data)
build_results(interactions, interactions_original, counts_relations, real_mean_analysis, result_percent, clusters_means, clusters_percents, complex_compositions, counts, genes, result_precision, pvalue, counts_data, separator)
call(*, cpdb_file_path, meta, counts, counts_data, iterations=1000, threshold=0.1, threads=1, debug_seed=-1, result_precision=3, pvalue=0.05, separator='|')
```

### `_ctxcore_native.py`

源码：[_ctxcore_native.py](../sctidy/_ctxcore_native.py)；私有模块（内部实现）。

```python
derive_rank_cutoff(auc_threshold: float, total_genes: int, rank_threshold: Optional[int]=None) -> int
rcc2d(rankings, weights, rank_threshold)
recovery(rnk, total_genes, weights, rank_threshold, auc_threshold, no_auc=False)
weighted_auc1d(ranking, weights, rank_cutoff, max_auc)
auc2d(rankings, weights, rank_cutoff, max_auc)
aucs(rnk, total_genes, weights, auc_threshold)
leading_edge(rcc, avg2stdrcc, ranking, genes, weights=None)
is_feather_v1_or_v2(path)
get_ct_db_type_from_ct_db_filename(path)
```

类（非顶层函数）：`Regulon`

```text
{
  "kind": "class",
  "constructor": "self, name, gene2weight, transcription_factor, context=frozenset(), score=0.0",
  "methods": {
    "copy": "self, **kwargs",
    "add": "self, gene_symbol, weight=1.0",
    "noweights": "self",
    "union": "self, other"
  },
  "props": [
    "genes",
    "weights"
  ]
}
```

类（非顶层函数）：`FeatherRankingDatabase`

```text
{
  "kind": "class",
  "constructor": "self, fname, name",
  "methods": {
    "load": "self, gs"
  },
  "props": [
    "geneset"
  ]
}
```

### `_deseq2_dispersion.py`

源码：[_deseq2_dispersion.py](../sctidy/_deseq2_dispersion.py)；私有模块（内部实现）。

```python
r_mad(values)
var_log_disp_ests(disp_gene_est, disp_fit, min_disp=MIN_DISP)
kl_prior_variance(obs_residuals, df, backend=None, details=False)
prior_variance(disp_gene_est, disp_fit, var_log_disp, m, p, min_disp=MIN_DISP, backend=None)
```

### `_deseq2_size_factors.py`

源码：[_deseq2_size_factors.py](../sctidy/_deseq2_size_factors.py)；私有模块（内部实现）。

```python
deseq2_poscounts_size_factors(counts)
```

### `_destiny_diffmap.py`

源码：[_destiny_diffmap.py](../sctidy/_destiny_diffmap.py)；私有模块（内部实现）。

```python
find_dm_k(n, min_k=100, small=1000, big=10000)
n_local_columns(k)
knn_graph(x, metric, k)
diffusion_map(x=None, *, metric='cosine', distance=None, n_eigs=20, random_state=101)
```

### `_fastmnn_core.py`

源码：[_fastmnn_core.py](../sctidy/_fastmnn_core.py)；私有模块（内部实现）。

```python
query_knn(data, query, k, *, distances=False, nn_method='exhaustive')
choose_k(k, prop_k, n)
find_mutual_nns(left, right, k, prop_k, nn_method='exhaustive')
average_correction(refdata, mnn1, curdata, mnn2)
center_along_batch_vector(mat, batch_vec)
orthogonalize_other(data, vectors)
compute_tricube_average(vals, indices, distances, ndist)
tricube_weighted_correction(curdata, correction, in_mnn, k, ndist, nn_method='exhaustive')
compute_perbatch_var(data, index, origin)
get_batch_magnitude(correction, ave)
binarize_tree(tree)
tree_leaves(tree)
fast_mnn(batches, cells, *, k=20, prop_k=None, ndist=3.0, merge_tree=None, auto_merge=False, min_batch_skip=0.0, nn_method='exhaustive')
batch_weights(levels, ncells, weights)
multi_batch_pca(x, codes, nbatches, d, weights, *, get_variance=False, leftovers=None)
```

### `_fgsea_core.py`

源码：[_fgsea_core.py](../sctidy/_fgsea_core.py)；私有模块（内部实现）。

```python
mt_new(seed)
mt_next(st)
combination(a, b, k, st, kind=0)
gsea_stat_cumulative(stats, selected, score_type)
gsea_stat_cumulative_batch(stats, scores, sizes, iterations, seed, score_type)
es_ruler_extend(ranks, sample_size, k, es, seed, eps, kind=KIND_FGSEA, moves_scale=1.0)
es_ruler_pvalue(ruler, es, sign)
fgsea_multilevel_cpp(enrichment_scores, ranks, pathway_size, sample_size, seed, eps, sign)
enrichit_signed_es(ranks, sample)
enrichit_gsea_multilevel_cpp(ranks, gene_sets, sample_size, seed, eps, n_perm_simple=1000, score_type=SCORE_STD)
```

### `_gam_cs.py`

源码：[_gam_cs.py](../sctidy/_gam_cs.py)；私有模块（内部实现）。

```python
fit_cs(x, y, *, k=10, weights=None)
fma(x, y, z)
short_dot(x, y)
eigen(a)
short_symv(alpha, a, x, lower=1)
daxpy(x, y, a=1.0)
dsyr2(alpha, x, y, a, lower=1)
reduction(a, *, block_size=32)
```

类（非顶层函数）：`CardinalCS`

```text
{
  "kind": "class",
  "constructor": "self, x, k=10",
  "methods": {
    "basis": "self, x, event_onset=None, nk=None, **kwargs"
  },
  "props": []
}
```

类（非顶层函数）：`GaussianCSREML`

```text
{
  "kind": "class",
  "constructor": "self, cs, x, y, weights=None",
  "methods": {
    "get_reml": "self",
    "predict": "self, use_terms, n_dat, alpha=0.05, ci=False"
  },
  "props": []
}
```

### `_glmgampoi_122.py`

源码：[_glmgampoi_122.py](../sctidy/_glmgampoi_122.py)；私有模块（内部实现）。

```python
r_df_log(x, m, n)
nmmin(fn, start, maxit=500, abstol=-np.inf, reltol=math.sqrt(_EPS), alpha=1.0, beta=0.5, gamma=2.0)
linpack_qr(a)
linpack_qty(qr, qraux, y, k=None)
linpack_qy(qr, qraux, y, k=None)
contrast_rotation(contrast)
ns_basis(x, knots)
lm_fit_coef(design, y)
weighted_median(x, w, interpolate)
loc_median_fit(x, y, npoints)
variance_prior(s2, df, covariate, abundance_trend)
overdispersion_shrinkage(disp_est, gene_means, df, ql_disp_trend, npoints)
overdispersion_mle(Y, Mu, X)
gp_deviance_sum(y, mu, theta)
lte_n_equal_rows(X, n, tol=1e-10)
get_row_groups(X, tol=1e-10)
estimate_betas_roughly(Y, X, ridge)
fisher_scoring(Y, X, thetas, beta_init, ridge, tol=1e-08, max_rel_mu_change=100000.0, max_iter=1000)
fit_one_group(Y, thetas, beta_start, tol=1e-08, max_iter=100)
fit_groupwise(Y, X, thetas, groups, beta_mat_init=None)
glm_gp(Y, X)
test_de_contrast(fit, Y, coef_index, max_lfc=10)
p_adjust_bh(p)
```

### `_glmgampoi_overdisp.py`

源码：[_glmgampoi_overdisp.py](../sctidy/_glmgampoi_overdisp.py)；私有模块（内部实现）。

```python
make_table_if_small(x, stop_if_larger)
conventional_overdispersion_mle(y, mean_vector, do_cox_reid_adjustment=True, max_iter=200, model_matrix=None, backend=None)
overdispersion_mle_intercept(Y, Mu, do_cox_reid_adjustment=True, max_iter=200, model_matrix=None)
r_log_offset(log10_umi)
loc_median_fit(x, y, npoints)
glm_gp_offset_first_fit(Y, off, backend=None)
glm_gp_offset_refit(Y, off, thetas, beta_start, backend=None)
```

### `_glmnet_binomial.py`

源码：[_glmnet_binomial.py](../sctidy/_glmnet_binomial.py)；私有模块（内部实现）。

```python
standardize_binomial(x, w, isd, intr)
compute_lambda_path(alpha, grad_abs_max, nlam, flmin, lambda_user=None)
fit_glmnet_binomial(x, y, w=None, alpha=1.0, nlam=100, lambda_user=None, flmin=None, thresh=1e-10, intr=True, isd=True, max_passes=100000, cl_lower=None, cl_upper=None, penalty_factor=None)
cv_glmnet_binomial(x, y, w=None, foldid=None, nfolds=10, seed=1, prob_min=1e-05, **kwargs)
```

类（非顶层函数）：`GlmnetConvergenceWarning`

```text
{
  "kind": "class",
  "constructor": null,
  "methods": {},
  "props": []
}
```

类（非顶层函数）：`GlmnetControl`

```text
{
  "kind": "class",
  "constructor": "self",
  "methods": {},
  "props": []
}
```

### `_glmnet_irls.py`

源码：[_glmnet_irls.py](../sctidy/_glmnet_irls.py)；私有模块（内部实现）。

```python
binomial_null_deviance(y, w, intercept, pmin)
binomial_deviance(y, w, prob, pmin)
irls_wls_binomial(x, y, w, alpha, lam, penalty, cl_lower, cl_upper, intr, thresh, max_irls, max_cd, exmx, pmin, beta_init, intercept_init)
```

### `_grn_native.py`

源码：[_grn_native.py](../sctidy/_grn_native.py)；私有模块（内部实现）。

```python
to_tf_matrix(expression_matrix, gene_names, tf_names)
clean(tf_matrix, tf_matrix_gene_names, target_gene_name)
fit_model(regressor_type, regressor_kwargs, tf_matrix, target_gene_expression, early_stop_window_length=EARLY_STOP_WINDOW_LENGTH, seed=None)
to_feature_importances(regressor_type, regressor_kwargs, trained_regressor)
infer_partial_network(regressor_type, regressor_kwargs, tf_matrix, tf_matrix_gene_names, target_gene_name, target_gene_expression, early_stop_window_length=EARLY_STOP_WINDOW_LENGTH, seed=None, max_retries=10)
infer_network(expression_matrix, gene_names, tf_names, *, method, seed, n_jobs=1)
```

类（非顶层函数）：`EarlyStopMonitor`

```text
{
  "kind": "class",
  "constructor": "self, window_length=EARLY_STOP_WINDOW_LENGTH",
  "methods": {
    "window_boundaries": "self, current_round"
  },
  "props": []
}
```

### `_harmony_r.py`

源码：[_harmony_r.py](../sctidy/_harmony_r.py)；私有模块（内部实现）。

```python
run_harmony_r(Z, batches, *, random_seed=None, unif=None, theta=None, sigma=0.1, lambda_=None, nclust=None, max_iter=10, early_stop=True, alpha=0.2, tau=0.0, block_size=0.05, max_iter_cluster=4, epsilon_cluster=0.001, epsilon_harmony=0.01, batch_prop_cutoff=1e-05)
```

### `_icu_han_order.py`

源码：[_icu_han_order.py](../sctidy/_icu_han_order.py)；私有模块（内部实现）。

无公开顶层函数定义。

### `_kernel_pls.py`

源码：[_kernel_pls.py](../sctidy/_kernel_pls.py)；私有模块（内部实现）。

```python
kernel_pls(x, y, ncomp)
pls_r2_rmsep(y, fitted)
```

### `_knncolle_kmknn.py`

源码：[_knncolle_kmknn.py](../sctidy/_knncolle_kmknn.py)；私有模块（内部实现）。

```python
nth_element(a, first, nth, last)
quick_search_tree(coords)
initialize_kmeanspp(data, ncenters, seed=KMEANSPP_SEED)
refine_hartigan_wong(data, ncenters, centers, clusters)
kmeans_compute(data, ncenters, seed=KMEANSPP_SEED)
query_knn(data, query, k)
```

类（非顶层函数）：`KmknnIndex`

```text
{
  "kind": "class",
  "constructor": "self, data",
  "methods": {
    "query": "self, query, k",
    "find": "self, k"
  },
  "props": []
}
```

### `_methods_registry.py`

源码：[_methods_registry.py](../sctidy/_methods_registry.py)；私有模块（内部实现）。

```python
is_plumbing(name)
compose(entries)
```

### `_mgi_homology.py`

源码：[_mgi_homology.py](../sctidy/_mgi_homology.py)；私有模块（内部实现）。

无公开顶层函数定义。

### `_monocle2_ext_common.py`

源码：[_monocle2_ext_common.py](../sctidy/_monocle2_ext_common.py)；私有模块（内部实现）。

```python
check_int(value, name, low, high=None)
check_fraction(value, name, *, allow_one=True)
check_nonnegative(value, name)
check_n_jobs(n_jobs)
parallel_map(function, items, n_jobs)
check_trajectory(trajectory, *, need=('cells', 'nodes', 'edges', 'trajectory_graph'))
```

### `_monocle3_core.py`

源码：[_monocle3_core.py](../sctidy/_monocle3_core.py)；私有模块（内部实现）。

```python
search_nn_matrix(data, query, k, nn_control=None)
pnorm_over_mat(num, var)
```

### `_monocle3_mnn.py`

源码：[_monocle3_mnn.py](../sctidy/_monocle3_mnn.py)；私有模块（内部实现）。

```python
reduced_mnn(x, batch, *, k=20, ndist=3.0, batch_order=None)
```

### `_mt19937_64.py`

源码：[_mt19937_64.py](../sctidy/_mt19937_64.py)；私有模块（内部实现）。

```python
standard_uniform(eng)
```

类（非顶层函数）：`MT19937_64`

```text
{
  "kind": "class",
  "constructor": "self, seed=DEFAULT_SEED",
  "methods": {},
  "props": []
}
```

### `_numba_sum.py`

源码：[_numba_sum.py](../sctidy/_numba_sum.py)；私有模块（内部实现）。

```python
sequential_sum(a)
```

### `_ora_data.py`

源码：[_ora_data.py](../sctidy/_ora_data.py)；私有模块（内部实现）。

无公开顶层函数定义。

### `_ora_go.py`

源码：[_ora_go.py](../sctidy/_ora_go.py)；私有模块（内部实现）。

无公开顶层函数定义。

### `_ora_stats.py`

源码：[_ora_stats.py](../sctidy/_ora_stats.py)；私有模块（内部实现）。

无公开顶层函数定义。

### `_plotnine_compat.py`

源码：[_plotnine_compat.py](../sctidy/_plotnine_compat.py)；私有模块（内部实现）。

```python
stacked_plots(plots)
free_facet_wrap(*args, **kwargs)
free_facet_grid(*args, **kwargs)
```

### `_pyscenic_native.py`

源码：[_pyscenic_native.py](../sctidy/_pyscenic_native.py)；私有模块（内部实现）。

```python
empty_enrichment()
create_rankings(ex_mtx, seed=None)
aucell(exp_mtx, signatures, auc_threshold=0.05, noweights=False, normalize=False, seed=None)
load_motif_annotations(fname, motif_similarity_fdr=0.001, orthologous_identity_threshold=0.0)
masked_rho(x, y, mask=0.0)
masked_rho4pairs(mtx, col_idx_pairs, mask=0.0)
add_correlation(adjacencies, ex_mtx, rho_threshold=0.03, mask_dropouts=False)
modules4thr(adjacencies, threshold, context=frozenset(), pattern='weight>{:.3f}')
modules4top_targets(adjacencies, n, context=frozenset())
modules4top_factors(adjacencies, n, context=frozenset())
modules_from_adjacencies(adjacencies, ex_mtx, thresholds=(0.75, 0.9), top_n_targets=(50,), top_n_regulators=(5, 10, 50), min_genes=20, keep_only_activating=True, rho_threshold=0.03, rho_mask_dropouts=False)
module2df(db, module, motif_annotations, *, rank_threshold, auc_threshold, nes_threshold, weighted_recovery=False, filter_for_annotation=True)
prune2df(dbs, modules, motif_annotations, *, rank_threshold, auc_threshold, nes_threshold, weighted_recovery=False, filter_for_annotation=True)
df2regulons(df)
```

### `_qvalue.py`

源码：[_qvalue.py](../sctidy/_qvalue.py)；私有模块（内部实现）。

```python
r_seq(from_, to, by)
pi0est(p, lambda_=None, pi0_method='smoother', smooth_df=3)
qvalue(p, lambda_=None, pi0_method='smoother')
calculate_qvalue(p)
```

类（非顶层函数）：`QvalueError`

```text
{
  "kind": "class",
  "constructor": null,
  "methods": {},
  "props": []
}
```

### `_r_hclust.py`

源码：[_r_hclust.py](../sctidy/_r_hclust.py)；私有模块（内部实现）。

```python
r_linkage_name(method)
r_dist(x, method='euclidean', p=2.0, allow_na=False)
r_hclust(distance, method='complete')
r_cutree(merge, k)
```

### `_r_kmeans.py`

源码：[_r_kmeans.py](../sctidy/_r_kmeans.py)；私有模块（内部实现）。

```python
r_kmeans(x, k, *, nstart=1, iter_max=10, seed)
```

### `_r_nlminb.py`

源码：[_r_nlminb.py](../sctidy/_r_nlminb.py)；私有模块（内部实现）。

```python
nlminb(start, objective, gradient, hessian=None, lower=-math.inf, upper=math.inf, control=None, scale=1.0)
```

### `_r_random.py`

源码：[_r_random.py](../sctidy/_r_random.py)；私有模块（内部实现）。

无公开顶层函数定义。

### `_r_stats.py`

源码：[_r_stats.py](../sctidy/_r_stats.py)；私有模块（内部实现）。

```python
r_sum(values)
r_mean(values)
r_quantile7(values, probs)
p_adjust(p, method='BH', n=None)
p_adjust_bh(p, n=None)
r_wilcox_test_p(x, y, *, exact=None, correct=True)
```

### `_rds_reader.py`

源码：[_rds_reader.py](../sctidy/_rds_reader.py)；私有模块（内部实现）。

```python
read_rds(path)
real_is_na(values)
column_to_numpy(obj)
to_pandas(obj)
```

类（非顶层函数）：`RObject`

```text
{
  "kind": "class",
  "constructor": null,
  "methods": {
    "attr": "self, name, default=None"
  },
  "props": [
    "r_class",
    "type_name"
  ]
}
```

类（非顶层函数）：`RdsError`

```text
{
  "kind": "class",
  "constructor": null,
  "methods": {},
  "props": []
}
```

### `_regulon_memory.py`

源码：[_regulon_memory.py](../sctidy/_regulon_memory.py)；私有模块（内部实现）。

```python
dense_bytes(shape, itemsize)
expression_preflight(expression, stage, memory_budget_mb, *, edges=0, regulons=0, mask_dropouts=True)
```

### `_rplot_scales.py`

源码：[_rplot_scales.py](../sctidy/_rplot_scales.py)；私有模块（内部实现）。

```python
r_rescale(x, to=(0, 1), _from=None)
scale_color_r_gradientn(colors, **kwargs)
r_hue_pal(n)
r_hcl_colors(n, palette='Dark 3')
r_color_ramp_palette(colors, n)
icu_numeric_sort(labels)
r_hcl_pal_colors(n, palette='viridis', rev=False)
r_gradient_n_pal(colors, values=None)
scale_fill_r_gradientn(colors, values=None, **kwargs)
r_col2hex(value)
r_seq_length_out(start, stop, n)
r_hue_pal_cl(n, c=100.0, l=65.0)
r_alpha(colours, alpha)
```

类（非顶层函数）：`r_colour_ramp`

```text
{
  "kind": "class",
  "constructor": "self, colors",
  "methods": {},
  "props": []
}
```

### `_scdblfinder.py`

源码：[_scdblfinder.py](../sctidy/_scdblfinder.py)；私有模块（内部实现）。

无公开顶层函数定义。

### `_scdblfinder_cluster.py`

源码：[_scdblfinder_cluster.py](../sctidy/_scdblfinder_cluster.py)；私有模块（内部实现）。

```python
trim_pools(x, clusters)
draw_pairs(pools, n, rng)
create_pairs(x, parents, clusters, rng, *, adjust=0.25, half=0.25, resamp=0.25, fixed_draws=None)
metacells(x, pools, rng, number=2, cap=30, *, fixed_members=None)
simulate(x, n, rng, clusters, *, fixed_members=None)
origin_exclusions(scores, nreal, clusters, origins)
infer_origins(indices, distances, known)
difficulty(values, nreal, origins, *, postfit=False, active=None)
expected_fn(artificial_ids, clusters)
```

### `_scran_markers.py`

源码：[_scran_markers.py](../sctidy/_scran_markers.py)；私有模块（内部实现）。

```python
group_stats_and_auc(indptr, indices, data, codes, ncells, left, right)
```

### `_scslide_core.py`

源码：[_scslide_core.py](../sctidy/_scslide_core.py)；私有模块（内部实现）。

无公开顶层函数定义。

### `_sct_glmgampoi_design.py`

源码：[_sct_glmgampoi_design.py](../sctidy/_sct_glmgampoi_design.py)；私有模块（内部实现）。

无公开顶层函数定义。

### `_sct_glmgampoi_model.py`

源码：[_sct_glmgampoi_model.py](../sctidy/_sct_glmgampoi_model.py)；私有模块（内部实现）。

```python
fit_glmgampoi(counts, design, *, offset=0.0, size_factors=False, overdispersion=True, overdispersion_shrinkage=True, do_cox_reid_adjustment=True, gene_ids=None, cell_ids=None, mean_max_iter=200, dispersion_max_iter=200)
```

### `_sct_glmgampoi_pipeline.py`

源码：[_sct_glmgampoi_pipeline.py](../sctidy/_sct_glmgampoi_pipeline.py)；私有模块（内部实现）。

无公开顶层函数定义。

### `_sct_glmgampoi_shrinkage.py`

源码：[_sct_glmgampoi_shrinkage.py](../sctidy/_sct_glmgampoi_shrinkage.py)；私有模块（内部实现）。

无公开顶层函数定义。

### `_sct_kernels.py`

源码：[_sct_kernels.py](../sctidy/_sct_kernels.py)；私有模块（内部实现）。

无公开顶层函数定义。

### `_sct_sampling.py`

源码：[_sct_sampling.py](../sctidy/_sct_sampling.py)；私有模块（内部实现）。

无公开顶层函数定义。

### `_seurat_louvain.py`

源码：[_seurat_louvain.py](../sctidy/_seurat_louvain.py)；私有模块（内部实现）。

```python
java_random_state(seed)
compute_snn(nn_index, prune)
snn_network(snn, modularity_function=1)
run_modularity_clustering(snn, *, resolution=0.8, algorithm=1, modularity_function=1, n_start=10, n_iter=10, random_seed=0)
group_singletons(ids, snn, *, group_singletons=True)
```

### `_singler_core.py`

源码：[_singler_core.py](../sctidy/_singler_core.py)；私有模块（内部实现）。

```python
default_number(num_labels)
quickstats_median_rows(x)
classic_markers(medians, num_keep)
label_medians(get_block, label_index, n_labels, n_genes, budget)
scaled_ranks_rows(x)
scaled_ranks_rows_subset(x, rows, cols)
quantile_details(num, quantile)
initial_scores(query, ref, label_starts, label_order, right_index, find_left, right_prop)
fill_labels_in_use(scores, threshold)
update_labels_in_use(scores, threshold, in_use)
find_best_and_delta(scores)
aggregate_sums(x, groups, n_groups)
prune_scores(scores, best, delta_next, nmads=3.0, min_diff_med=-math.inf, min_diff_next=0.0)
```

类（非顶层函数）：`FineTuner`

```text
{
  "kind": "class",
  "constructor": "self, ref_values, label_cells, markers, details, threshold, cache_bytes",
  "methods": {
    "run": "self, query_values, scores"
  },
  "props": []
}
```

### `_smooth_spline.py`

源码：[_smooth_spline.py](../sctidy/_smooth_spline.py)；私有模块（内部实现）。

```python
smooth_spline_df(x, y, df)
predict_fitted(spline, x=None)
```

类（非顶层函数）：`SmoothSplineError`

```text
{
  "kind": "class",
  "constructor": null,
  "methods": {},
  "props": []
}
```

类（非顶层函数）：`SmoothSplineUnsupported`

```text
{
  "kind": "class",
  "constructor": null,
  "methods": {},
  "props": []
}
```

### `_species.py`

源码：[_species.py](../sctidy/_species.py)；私有模块（内部实现）。

```python
check_species(species, *, param='species')
species_info(species)
kegg_code(species)
species_from_code(code)
mouse_like(features)
feature_names(data)
resolve_species(species, features=None, *, caller)
```

### `_threads.py`

源码：[_threads.py](../sctidy/_threads.py)；私有模块（内部实现）。

```python
single_thread()
single_threaded(function)
require_single_thread(value, name)
```

### `_tidy_frame.py`

源码：[_tidy_frame.py](../sctidy/_tidy_frame.py)；私有模块（内部实现）。

无公开顶层函数定义。

### `_vendor_env.py`

源码：[_vendor_env.py](../sctidy/_vendor_env.py)；私有模块（内部实现）。

```python
vendor_env(*, martian=False, threads=None)
pinned_threads(value='1')
redact_environ_log(path, *, secrets=None)
redact_martian_logs(run_dir, sample_id)
total_redacted(records)
```

### `bulk_deseq2.py`

源码：[bulk_deseq2.py](../sctidy/bulk_deseq2.py)；包内模块。

```python
run_bulk_deseq2(counts, samples=None, comparisons=None, *, condition, biological_unit, log2_fc_cutoff=np.log2(1.5), p_value_cutoff=0.05, p_value_column='fdr', label_log2_fc_up=None, label_log2_fc_down=None)
```

### `bulk_limma.py`

源码：[bulk_limma.py](../sctidy/bulk_limma.py)；包内模块。

```python
as_expression_matrix(expression_data, gene_column=0, log_transform=False)
run_bulk_limma(counts, samples=None, comparisons=None, *, condition, biological_unit, tmm_reference_sample=None, filter_method='filter_by_expr', min_cpm=None, min_samples=None, min_count=10, min_total_count=15, large_n=10, min_prop=0.7, max_n_samples=40, trim_lfc=0.3, trim_sum=0.05, tmm_method='TMM', log2_fc_cutoff=np.log2(1.5), p_value_cutoff=0.05, p_value_column='fdr', label_log2_fc_up=None, label_log2_fc_down=None)
run_bulk_limma_expression(expression_data, sample_metadata=None, comparisons=None, *, gene_column=None, sample_column='sample_id', groupby='groups_', log_transform=True, log2_fc_cutoff=np.log2(1.5), p_value_cutoff=0.05, p_value_column='fdr', label_log2_fc_up=None, label_log2_fc_down=None)
run_bulk_limma_design(expression_data, design, contrasts, *, log_transform=False, log2_fc_cutoff=np.log2(1.5), p_value_cutoff=0.05, p_value_column='fdr', label_log2_fc_up=None, label_log2_fc_down=None)
```

### `cellrank_analysis.py`

源码：[cellrank_analysis.py](../sctidy/cellrank_analysis.py)；包内模块。

```python
run_cellrank_transition(data, *, expression_source='layer:Ms', velocity_source='layer:velocity', neighbors_key='neighbors', backward=False, n_jobs=1, random_seed=42, transition_key='cellrank_transition', overwrite=False, inplace=False)
run_cellrank_fate(data, *, terminal_states, transition_key='cellrank_transition', n_jobs=1, overwrite=False, inplace=False)
plot_cellrank_result(data)
```

### `column_names.py`

源码：[column_names.py](../sctidy/column_names.py)；包内模块。

```python
standardize_column_names(data, *, default_assay=None)
```

类（非顶层函数）：`ColumnsRenamedWarning`

```text
{
  "kind": "class",
  "constructor": null,
  "methods": {},
  "props": []
}
```

### `ddrtree.py`

源码：[ddrtree.py](../sctidy/ddrtree.py)；包内模块。

```python
ddrtree(x, *, dimensions=2, n_centers=None, max_iter=20, sigma=0.001, lambda_value=None, gamma=10.0, tol=0.001, random_seed=42, initial_centers=None, max_memory_bytes=1024 ** 3)
```

### `differential_expression.py`

源码：[differential_expression.py](../sctidy/differential_expression.py)；包内模块。

```python
run_pseudobulk_de(adata, *, source, group, condition, biological_unit, reference, contrast, design_mode='independent', sample_column='sample_id', groupby='group', categorical_covariates=None, numeric_covariates=None, min_count=10, min_samples=2, alpha=0.05, max_values=1000000, method='deseq2', robust=False)
```

### `dimensionality.py`

源码：[dimensionality.py](../sctidy/dimensionality.py)；包内模块。

```python
run_pca(data, *, source, n_comps=30, mask_var=None, key_added='pca', random_seed=0, overwrite=False, inplace=False)
build_neighbors(data, *, reduction, n_neighbors=15, n_pcs=None, key_added='neighbors', random_seed=0, overwrite=False, inplace=False)
run_umap(data, *, neighbors_key, key_added='umap', min_dist=0.5, spread=1.0, n_components=2, random_seed=0, overwrite=False, inplace=False)
cluster_leiden_multiresolution(data, *, neighbors_key, resolutions, cluster_method='leiden', cluster_prefix=None, random_seed=0, overwrite=False, inplace=False)
cluster_leiden(data, *, neighbors_key, key_added=None, resolution=1.0, random_seed=0, overwrite=False, inplace=False)
cluster_louvain(data, *, neighbors_key, key_added=None, resolution=1.0, random_seed=0, overwrite=False, inplace=False)
run_diffusion_map(data, *, source, mask_var=None, n_comps=20, metric='cosine', distance_matrix=None, weight_by_var=True, key_added='diffmap', random_seed=101, overwrite=False, inplace=False)
```

### `emt_scoring.py`

源码：[emt_scoring.py](../sctidy/emt_scoring.py)；包内模块。

```python
score_emt_signed_z(expression, signature, *, expression_scale, memory_budget_mb=512)
score_emt_ks(expression, signature, *, observation_unit, expression_scale, ks_method, memory_budget_mb=512)
```

### `expression_violin.py`

源码：[expression_violin.py](../sctidy/expression_violin.py)；包内模块。

```python
prepare_bulk_violin(expression_data, sample_metadata, features, comparisons, *, gene_column=0, sample_column='sample_id', groupby='groups_', log_transform=True, feature_aliases=None, point_size=1.0, plot_n_columns=5, p_value_label_offset=0.12, random_seed=42, color_values=None, row_names=None, sample_names=None, group_order=None, facet_column=None, facet_n_columns=None)
plot_bulk_violin(prepared)
prepare_seurat_violin(data, *, source, features, groupby, group_order=None, facet_column=None)
compare_seurat_violin_groups(table, *, comparisons)
plot_seurat_violin(table, *, stats=None, point_size=0.02, plot_n_columns=None, p_value_label_offset=0.03, random_seed=42, color_values=None, facet_n_columns=None)
plot_expression_violin(data, features, groupby='groups_', comparisons=None, *, sample_metadata=None, source=None, group_order=None, plot_n_columns=None, point_size=None, p_value_label_offset=None, random_seed=42, color_values=None, gene_column=0, sample_column='sample_id', log_transform=True, feature_aliases=None, row_names=None, sample_names=None, facet_column=None, facet_n_columns=None)
```

### `fastq_resources.py`

源码：[fastq_resources.py](../sctidy/fastq_resources.py)；包内模块。

```python
resolve_fastq_resources(*, memory_gb=None, total_memory_gb=None, n_jobs=None, bam_sort_memory_gb=None, reference_index_bytes=0)
```

### `fastq_workflow.py`

源码：[fastq_workflow.py](../sctidy/fastq_workflow.py)；包内模块。

```python
run_omics_workflow(*, platform, sample_id, output_dir, run=False, return_result=False, reader_options=None, **kwargs)
plan_cellranger_workflow(sample_id, fastq_dir, transcriptome, output_dir, *, cellranger='cellranger', n_jobs=None, memory_gb=None, include_introns=True, chemistry='auto', total_memory_gb=None)
execute_cellranger_workflow(plan, *, run=False)
fastq_to_h5ad(sample_id, fastq_dir, transcriptome, output_dir, *, output_h5ad, backend=None, run=False, **kwargs)
run_cellranger_workflow(sample_id, fastq_dir, transcriptome, output_dir, *, cellranger='cellranger', n_jobs=None, memory_gb=None, include_introns=True, chemistry='auto', total_memory_gb=None, run=False)
fastq_to_object(sample_id, fastq_dir, transcriptome, output_dir, *, backend=None, cellranger='cellranger', samtools='samtools', n_jobs=None, memory_gb=None, include_introns=True, chemistry='auto', output_h5ad=None, run=False, star='STAR', starsolo_genome_dir=None, starsolo_whitelist=None, starsolo_chemistry=None, starsolo_strand='Forward', bam_sort_memory_gb=None, total_memory_gb=None)
```

### `feature_statistics.py`

源码：[feature_statistics.py](../sctidy/feature_statistics.py)；包内模块。

```python
feature_cv(data, *, source, feature_ids=None, max_values=1000000)
```

### `fgsea_gsea.py`

源码：[fgsea_gsea.py](../sctidy/fgsea_gsea.py)；包内模块。

```python
fgsea_multilevel(stats, gene_sets, *, sample_size=101, min_gene_set_size=1, max_gene_set_size=None, eps=1e-50, score_type='std', gsea_param=1.0, n_perm_simple=1000, random_seed=1)
run_fgsea_gsea(ranking, *, gene_sets, term_names=None, exponent=1.0, min_gene_set_size=10, max_gene_set_size=500, eps=1e-10, p_value_cutoff=0.05, p_adjust_method='BH', random_seed=1, enrichit_seed=False, sample_size=101, n_perm_simple=1000, score_type='std', report_na=False)
```

### `gene_annotation_db.py`

源码：[gene_annotation_db.py](../sctidy/gene_annotation_db.py)；包内模块。

```python
build_gene_annotation_db(source_path, db_path, *, species, source_version, overwrite=False, uniprot_path=None, uniprot_reviewed_path=None, uniprot_version=None)
convert_gene_ids(ids, *, db_path=None, species=DEFAULT_SPECIES, from_type='auto', strip_ensembl_version=False, target_species=None, orthology_db_path=None)
map_gene_ids(ids, *, from_type, to_type, species=DEFAULT_SPECIES, db_path=None)
convert_gene_ids_to_symbol(data, *, species=DEFAULT_SPECIES, gene_column=None, from_type='auto', ambiguous='keep', db_path=None, inplace=False, reference_policy='error')
build_gene_homology_db(homology_path, crossrefs_path, phenotype_path, db_path, *, manifest_path, overwrite=False)
```

### `gene_score_correlation.py`

源码：[gene_score_correlation.py](../sctidy/gene_score_correlation.py)；包内模块。

```python
correlate_gene_scores(cell_scores, *, score_names=('score1', 'score2'), groupby=None, sample_column=None, correlation_method='spearman', facet_column=None)
calculate_gene_score_correlation(data, gene_vec1, gene_vec2, *, score_names=('score1', 'score2'), source='X', groupby=None, sample_column=None, correlation_method='spearman', max_rank=1500, facet_column=None)
```

### `gene_score_correlation_plotting.py`

源码：[gene_score_correlation_plotting.py](../sctidy/gene_score_correlation_plotting.py)；包内模块。

```python
plot_gene_score_correlation(result, *, sample_level=False, plot_n_columns=None)
```

### `gsea_plotting.py`

源码：[gsea_plotting.py](../sctidy/gsea_plotting.py)；包内模块。

```python
prepare_preranked_gsea_curve(ranking, *, gene_sets, gene_set_id, weight=1.0, gsea_result=None, result_format='gseapy')
plot_preranked_gsea_gene(curve, *, gene_set_id, gene_id=None, gene_label=None, gene_symbol=None, species=DEFAULT_SPECIES, show_pvalue=False, symbol_map=None)
```

### `gsva_analysis.py`

源码：[gsva_analysis.py](../sctidy/gsva_analysis.py)；包内模块。

```python
run_gsva(expression, *, gene_sets, kcdf='Gaussian', weight=1.0, mx_diff=True, abs_rnk=False, min_gene_set_size=15, max_gene_set_size=1000, random_seed=42, n_jobs=1, duplicate_genes='error')
compare_gsva_groups(gsva_scores, sample_metadata, comparisons, *, adjusted_p_value_cutoff=0.05, sample_column='sample_id', groupby='groups_', pathway_column=0)
compare_score_conditions(scores, *, sample_metadata, condition, biological_unit, reference, contrast, design, descriptive=False, memory_budget_mb=512)
```

### `history.py`

源码：[history.py](../sctidy/history.py)；包内模块。

```python
set_history_recording(enabled)
get_history(data)
session_history()
clear_session_history()
methods_text(data=None, *, session=False)
```

### `marker_similarity.py`

源码：[marker_similarity.py](../sctidy/marker_similarity.py)；包内模块。

```python
compare_marker_sets(query, reference, *, background, adjusted_p_value_cutoff=0.01, min_fraction=0.25, top_n=10, min_shared_genes=3)
```

### `monocle2_beam.py`

源码：[monocle2_beam.py](../sctidy/monocle2_beam.py)；包内模块。

```python
build_monocle2_branch_dataset(trajectory, counts=None, *, size_factors=None, gene_ids=None, cell_ids=None, branch_point=None, branch_states=None, branch_labels=None, progenitor_method='duplicate', stretch=True, count_mode='integer')
run_monocle2_branch_test(branch_dataset, *, dispersion_function, df=3, grid_points=80, max_iter=100, tol=1e-09)
identify_monocle2_branch_genes(trajectory, counts=None, *, state_values, dispersion_function, size_factors=None, gene_ids=None, cell_ids=None, branch_point=1, fold_change_cutoff=1.5, adjusted_p_value_cutoff=0.01, pseudocount=0.1, group_names=None, count_mode='integer', genes=None, state_column='State', gene_detection_minimum_expression=0.2)
```

### `monocle2_branch_metrics.py`

源码：[monocle2_branch_metrics.py](../sctidy/monocle2_branch_metrics.py)；包内模块。

```python
calculate_monocle2_abcs(source, *, n_grid_points=5000, grid=None, mode='observed', branches=None, dispersion_function=None)
calculate_monocle2_ilrs(source, *, n_grid_points=100, grid=None, limit=3.0, mode='observed', branches=None, output_type='all', ancestor_anchor=None, dispersion_function=None)
detect_monocle2_bifurcation_points(ilrs, *, threshold=0.1, detect_all=True, return_cross_point=True, ancestor_anchor=None)
```

### `monocle2_clustering.py`

源码：[monocle2_clustering.py](../sctidy/monocle2_clustering.py)；包内模块。

```python
prepare_monocle2_knn_graph(embedding, metadata=None, *, cell_ids=None, k=50, weight=False, neighbors=None, max_memory_bytes=1024 ** 3)
cluster_monocle2_cells(embedding=None, metadata=None, *, method='leiden', cell_ids=None, k=50, weight=False, louvain_iter=1, resolution=0.1, random_seed=0, explicit_cluster=False, principal_result=None, counts=None, ordering_genes=None, n_clusters=None, max_memory_bytes=1024 ** 3, ddrtree_options=None, graph_result=None)
```

### `monocle2_differential.py`

源码：[monocle2_differential.py](../sctidy/monocle2_differential.py)；包内模块。

```python
run_monocle2_differential_gene_test(counts, metadata, *, cell_type_column='celltype', size_factors, dispersion_function, gene_ids=None, cell_ids=None, relative_expression=True, count_mode='integer')
compare_monocle2_groups(counts, metadata, *, group_1, group_2, size_factors, dispersion_function, cell_type_column='celltype', state_column='State', group_1_name=None, group_2_name=None, fold_change_cutoff=1.5, adjusted_p_value_cutoff=0.05, pseudocount=0.1, gene_ids=None, cell_ids=None, relative_expression=True, count_mode='integer')
compare_monocle2_states(counts, metadata, *, state_values, size_factors, dispersion_function, genes=None, state_column='State', fold_change_cutoff=1.5, gene_detection_minimum_expression=0.2, adjusted_p_value_cutoff=0.01, group_1_name=None, group_2_name=None, pseudocount=0.1, gene_ids=None, cell_ids=None, relative_expression=True, count_mode='integer')
add_monocle2_custom_group(data, state_to_group, *, output_column='custom_group', default_group_label=None, state_column='State', overwrite=True, inplace=False)
select_monocle2_ordering_genes(prepared, *, cell_type_column='celltype', mean_expression_cutoff=0.1, dispersion_threshold_multiplier=1.0, max_variable_genes_for_de_test=2000, adjusted_p_value_cutoff=0.05, relative_expression=True, count_mode='integer')
```

### `monocle2_ext_anndata.py`

源码：[monocle2_ext_anndata.py](../sctidy/monocle2_ext_anndata.py)；包内模块。

```python
add_monocle2_trajectory_to_anndata(data, trajectory, *, key_added='monocle2', stability=None, inplace=False)
```

### `monocle2_ext_beam.py`

源码：[monocle2_ext_beam.py](../sctidy/monocle2_ext_beam.py)；包内模块。

```python
run_monocle2_beam_all_branch_points(trajectory, counts=None, *, dispersion_function, branch_points=None, size_factors=None, gene_ids=None, cell_ids=None, progenitor_method='duplicate', stretch=True, count_mode='integer', df=3, grid_points=80, max_iter=100, tol=1e-09, n_jobs=1)
```

### `monocle2_ext_qc.py`

源码：[monocle2_ext_qc.py](../sctidy/monocle2_ext_qc.py)；包内模块。

```python
diagnose_monocle2_trajectory(trajectory, *, stability=None, gene_tests=None, n_neighbors=15, min_state_cells=10, projection_error_mad_multiplier=3.0, min_neighbor_state_agreement=0.7, max_local_pseudotime_deviation=0.1, min_stability_spearman=0.8, min_stability_same_topology=0.8)
```

### `monocle2_ext_sample.py`

源码：[monocle2_ext_sample.py](../sctidy/monocle2_ext_sample.py)；包内模块。

```python
run_monocle2_sample_pseudotime_test(trajectory, counts, metadata, *, sample_column, condition_column=None, states=None, gene_ids=None, cell_ids=None, n_bins=5, min_cells_per_unit=10, min_units_per_sample=2, spline_df=3, min_count=10, min_total_count=15, large_n=10, min_prop=0.7, max_n_samples=40)
```

### `monocle2_ext_stability.py`

源码：[monocle2_ext_stability.py](../sctidy/monocle2_ext_stability.py)；包内模块。

```python
assess_monocle2_trajectory_stability(counts, metadata, reference, *, gene_ids=None, cell_ids=None, n_resamples=20, cell_fraction=0.8, gene_fraction=1.0, vary_ddrtree_seed=True, random_seed=0, trajectory_kwargs=None, max_pseudotime_iqr=0.1, min_state_agreement=0.8, min_inclusions=5, n_jobs=1)
```

### `monocle2_heatmap.py`

源码：[monocle2_heatmap.py](../sctidy/monocle2_heatmap.py)；包内模块。

```python
prepare_monocle2_pseudotime_heatmap(source, metadata=None, *, genes, size_factors=None, dispersion_function=None, gene_ids=None, cell_ids=None, n_grid_points=100, grid=None, df=3, relative_expression=True, count_mode='integer', pseudocount=1.0, scale_min=-3.0, scale_max=3.0, cluster_rows=True, n_clusters=6, hclust_method='ward', symbols=None)
prepare_monocle2_branched_heatmap(source, *, genes, dispersion_function=None, n_grid_points=100, grid=None, mode='observed', branches=None, ancestor_anchor=None, pseudocount=1.0, scale_min=-3.0, scale_max=3.0, cluster_rows=True, n_clusters=6, hclust_method='ward', symbols=None)
plot_monocle2_heatmap(prepared, *, show_gene_names=True)
```

### `monocle2_ica_ordering.py`

源码：[monocle2_ica_ordering.py](../sctidy/monocle2_ica_ordering.py)；包内模块。

```python
order_monocle2_ica_cells(embedding, metadata=None, *, n_paths=1, root_cell=None, root_state=None, previous=None, reverse=False, max_permutations=100000, max_nodes=2000, max_memory_bytes=1024 ** 3)
```

### `monocle2_models.py`

源码：[monocle2_models.py](../sctidy/monocle2_models.py)；包内模块。

```python
fit_monocle2_models(expression, metadata, formula='~ ns(Pseudotime, df=3)', *, family='nb_fixed', size=None, dispersion_function=None, size_factors=None, relative_expression=True, trials=None, censor_limit=None, gene_ids=None, cell_ids=None, allow_extrapolation=False, max_iter=200, tol=1e-09, max_dense_bytes=256 * 1024 ** 2)
predict_monocle2_models(result, newdata=None, *, response_type='response', max_dense_bytes=None)
run_monocle2_model_tests(expression, metadata, full_formula, reduced_formula, *, return_detail=False, fdr_cutoff=None, **kwargs)
```

### `monocle2_plotting.py`

源码：[monocle2_plotting.py](../sctidy/monocle2_plotting.py)；包内模块。

```python
plot_monocle2_gene_trends(expression, cell_metadata, feature_metadata, gene_ids, state_values, *, color_column='State', trend_mode='overall', free_y_scale=True, point_size=1.2, point_alpha=0.8, smooth_method='loess', gam_k=10, line_width=1.3, show_curve_outline=True, show_point_legend=True, point_colors=None, line_colors=None, overall_curve_color='red', cell_id_column='cell_id', pseudotime_column='Pseudotime', state_column='State', gene_name_column='gene_short_name', gam_weight_column=None, facet_column=None)
```

### `monocle2_preprocessing.py`

源码：[monocle2_preprocessing.py](../sctidy/monocle2_preprocessing.py)；包内模块。

```python
calculate_monocle2_n_centers(n_cells)
select_monocle2_hvgs(feature_stats, *, mean_expression_cutoff=0.1, dispersion_threshold_multiplier=1.0, relax_if_fewer_than=None)
prepare_monocle2(counts, metadata, *, ordering_genes, gene_ids=None, cell_ids=None, min_expression=0.1, min_cells=10, lower_detection_limit=0.5, dispersion_min_cells=1, remove_outliers=True, count_mode='integer', relative_expression=True, pseudo_expression=1.0, scaling=True, max_memory_bytes=1024 ** 3)
```

### `monocle2_reduction.py`

源码：[monocle2_reduction.py](../sctidy/monocle2_reduction.py)；包内模块。

```python
variance_stabilize_monocle2_expression(expression, *, asympt_disp, extra_pois, size_factors=None, expression_matrix=False, round_vals=True, genes=None, gene_ids=None, cell_ids=None, max_memory_bytes=1024 ** 3)
prepare_monocle2_expression(expression, metadata, *, size_factors=None, normalization_method='log', asympt_disp=None, extra_pois=None, relative_expression=True, pseudo_expression=1.0, residual_formula=None, scaling=True, round_vals=False, genes=None, gene_ids=None, cell_ids=None, max_memory_bytes=1024 ** 3)
reduce_monocle2_dimension(prepared, *, method='ICA', n_components=2, random_seed=42, n_dims=50, algorithm='parallel', fun='logcosh', alpha=1.0, row_norm=True, max_iter=200, tol=0.0001, perplexity=30.0, tsne_init='random', learning_rate=200.0, early_exaggeration=12.0, max_memory_bytes=1024 ** 3)
```

### `monocle2_smooth.py`

源码：[monocle2_smooth.py](../sctidy/monocle2_smooth.py)；包内模块。

```python
fit_monocle2_fixed_size_nb_glm(design, response, size, *, max_iter=100, tol=1e-09)
run_monocle2_design_test(counts, metadata, *, condition_column, size_factors, dispersion_function, test='condition', batch_column=None, numeric_covariates=(), pseudotime_column='Pseudotime', df=3, gene_ids=None, cell_ids=None, relative_expression=True, count_mode='integer', max_iter=100, tol=1e-09, max_memory_bytes=512 * 1024 ** 2)
fit_monocle2_gene_trends(counts, metadata, *, size_factors, dispersion_function, gene_ids=None, cell_ids=None, pseudotime_column='Pseudotime', relative_expression=True, count_mode='integer', df=3, grid_points=80, max_iter=100, tol=1e-09)
compare_monocle2_smooth_groups(counts, metadata, *, groupby, size_factors, dispersion_function, test='overall', gene_ids=None, cell_ids=None, pseudotime_column='Pseudotime', relative_expression=True, count_mode='integer', df=3, grid_points=80, max_iter=100, tol=1e-09)
```

类（非顶层函数）：`NaturalSplineBasis`

```text
{
  "kind": "class",
  "constructor": "self, x, df=3",
  "methods": {
    "transform": "self, x",
    "parameters": "self"
  },
  "props": []
}
```

### `monocle2_trajectory.py`

源码：[monocle2_trajectory.py](../sctidy/monocle2_trajectory.py)；包内模块。

```python
run_monocle2_trajectory(counts, metadata, *, ordering_genes=None, gene_ids=None, cell_ids=None, min_expression=0.1, min_cells=10, lower_detection_limit=0.5, dispersion_min_cells=1, remove_outliers=True, count_mode='integer', relative_expression=True, pseudo_expression=1.0, scaling=True, dimensions=2, n_principal_points=None, max_iter=20, sigma=0.001, lambda_value=None, gamma=10.0, tol=0.001, random_seed=42, root_cell=None, root_state=None, reverse=False, max_memory_bytes=1024 ** 3, cell_type_column='celltype', mean_expression_cutoff=0.1, dispersion_threshold_multiplier=1.0, max_variable_genes_for_de_test=2000, adjusted_p_value_cutoff=0.05, normalization_method='log', residual_formula=None, asympt_disp=None, extra_pois=None)
order_monocle2_cells(ddrtree_result, metadata, *, cell_ids=None, root_cell=None, root_state=None, reverse=False, max_memory_bytes=1024 ** 3)
```

### `monocle2_volcano_plotting.py`

源码：[monocle2_volcano_plotting.py](../sctidy/monocle2_volcano_plotting.py)；包内模块。

```python
prepare_monocle2_branch_volcano(differential_result, group_1_name, group_2_name, *, highlighted_genes=None, fold_change_cutoff=1.5, adjusted_p_value_cutoff=0.01, facet_column=None)
plot_monocle2_branch_volcano(table)
```

### `monocle3_alignment.py`

源码：[monocle3_alignment.py](../sctidy/monocle3_alignment.py)；包内模块。

```python
align_monocle3_cds(data, *, reduction, alignment_group=None, alignment_k=20, residual_model_formula_str=None, batch_order=None, output_key='X_monocle3_aligned', result_key='monocle3_alignment', inplace=False)
```

### `monocle3_clustering.py`

源码：[monocle3_clustering.py](../sctidy/monocle3_clustering.py)；包内模块。

```python
compute_monocle3_partitions(graph, membership, *, adjusted_p_value_cutoff=0.05)
cluster_monocle3_cells(data, *, reduction, k=20, cluster_method='leiden', n_iter=2, resolution=None, partition_adjusted_p_value_cutoff=0.05, weight=False, metric='euclidean', random_seed=42, cluster_column='monocle3_clusters', partition_column='monocle3_partitions', result_key='monocle3_clustering', max_memory_bytes=1024 ** 3, inplace=False)
```

### `monocle3_gene_modules.py`

源码：[monocle3_gene_modules.py](../sctidy/monocle3_gene_modules.py)；包内模块。

```python
find_monocle3_gene_modules(data, *, preprocessing_key='monocle3_preprocessing', k=20, umap_n_neighbors=15, umap_metric='cosine', umap_min_dist=0.1, resolution=None, leiden_iter=1, partition_adjusted_p_value_cutoff=0.05, random_seed=2016, inplace=False, result_key='monocle3_gene_modules')
aggregate_monocle3_gene_expression(data, gene_groups, cell_groups, *, counts_layer, size_factor_column='monocle3_size_factor', normalization_method='log', pseudocount=1.0, gene_agg_fun='sum', cell_agg_fun='mean', scale_agg_values=True, min_agg_value=-3.0, max_agg_value=3.0, max_dense_bytes=256 * 1024 ** 2)
```

### `monocle3_graph_test.py`

源码：[monocle3_graph_test.py](../sctidy/monocle3_graph_test.py)；包内模块。

```python
compute_monocle3_graph_weights(data, *, reduction, neighbor_graph='knn', k=25)
compute_monocle3_spatial_statistic(values, weights, *, method='Moran_I', alternative='greater')
run_monocle3_graph_test(data, *, counts_layer, reduction, neighbor_graph='knn', k=25, method='Moran_I', alternative='greater', size_factor_column='monocle3_size_factor', expression_transform='log10')
```

### `monocle3_models.py`

源码：[monocle3_models.py](../sctidy/monocle3_models.py)；包内模块。

```python
fit_monocle3_models(data, model_formula_str, *, counts_layer, expression_family='quasipoisson', size_factor_column='monocle3_size_factor', use_size_factors=None, offset=None, nb_size=None, inflation_formula_str='~ 1', max_iter=300, tol=1e-08)
get_monocle3_coefficient_table(result)
evaluate_monocle3_fits(result)
compare_monocle3_models(full, reduced)
predict_monocle3_models(result, newdata=None, *, offset=None, response_type='response')
```

### `monocle3_preprocessing.py`

源码：[monocle3_preprocessing.py](../sctidy/monocle3_preprocessing.py)；包内模块。

```python
preprocess_monocle3_cds(data, *, counts_layer, method='PCA', n_dims=50, normalization_method='log', use_genes=None, scaling=True, random_seed=2016, output_key=None, size_factor_column='monocle3_size_factor', result_key='monocle3_preprocessing', inplace=False)
reduce_monocle3_dimension(data, *, reduction, output_key='X_monocle3_umap', result_key='monocle3_umap', n_neighbors=15, min_dist=0.1, metric='cosine', n_dims=2, random_seed=2016, inplace=False)
```

### `monocle3_trajectory.py`

源码：[monocle3_trajectory.py](../sctidy/monocle3_trajectory.py)；包内模块。

```python
fit_monocle3_simpleppt(embedding, initial_centers, *, max_iter=100, tolerance=1e-05, gamma=0.5, sigma=0.01)
map_umap_to_monocle3(data, umap_coordinates_file, *, overwrite=True, inplace=False)
learn_monocle3_graph(data, *, reduction=None, partitions=None, clusters=None, n_centers=None, random_seed=2016, max_iter=100, tolerance=1e-05, gamma=0.5, sigma=0.01, close_loop=True, prune_graph=True, minimal_branch_len=10, euclidean_distance_ratio=1.0, geodesic_distance_ratio=1 / 3, adjusted_p_value_cutoff=0.05, nn_k=25, orthogonal_proj_tip=False, inplace=False, overwrite=False)
order_monocle3_cells(data, *, root_cells=None, root_pr_nodes=None, inplace=False, overwrite=False)
run_monocle3_trajectory(data, *, counts_layer, cell_type_column='celltype', root_cell_type_label=None, root_cell_ids=None, umap_coordinates_file=None, n_dims=50, n_centers=None, n_neighbors=15, k=20, resolution=0.001, graph_test_k=25, adjusted_p_value_cutoff=0.05, add_pseudotime=True, random_seed=42, inplace=False, overwrite=False)
plot_monocle3_graph(graph, ordering=None)
```

### `monocle_trajectory_plotting.py`

源码：[monocle_trajectory_plotting.py](../sctidy/monocle_trajectory_plotting.py)；包内模块。

```python
prepare_monocle_trajectory(coordinates, metadata, *, nodes=None, edges=None, root_nodes=None)
plot_monocle2_trajectory(prepared, color_column, *, color_order=None, color_values=None, facet_column=None, facet_order=None, point_order=None, facet_by_color_column=True)
plot_monocle3_trajectory(prepared, color_column='celltype', *, facet_column=None, facet_n_columns=2, color_order=None, color_values=None, reduction_method='UMAP', point_size=0.8, show_trajectory_graph=None, trajectory_graph_color='grey40', trajectory_graph_segment_size=0.8, label_cell_groups=False, label_leaves=False, label_branch_points=False, label_principal_points=False, graph_label_size=2, cluster_column=None)
plot_monocle_trajectory(prepared, *, method='monocle2', color_column='celltype', **kwargs)
```

### `nichenet_prior.py`

源码：[nichenet_prior.py](../sctidy/nichenet_prior.py)；包内模块。

```python
download_nichenet_prior(*, species='human', cache_dir=None, source_dir=None, overwrite=False)
load_nichenet_prior(*, species='human', cache_dir=None)
```

### `object_display.py`

源码：[object_display.py](../sctidy/object_display.py)；包内模块。

```python
glimpse(obj, *, max_items=5, max_columns=20, width=100)
peek(obj, *, n=10, max_columns=20, width=100)
```

### `object_io.py`

源码：[object_io.py](../sctidy/object_io.py)；包内模块。

```python
read_sc_objects(paths, *, object_names=None, assay=None, counts_layer='counts', data_layer=None, scale_layer=None, x='counts', reductions=True, feature_policy='strict', rscript=None, timeout=120, rename_columns=True)
find_10x_sample_paths(data_directory, *, layout='auto', matrix_subdirectory='filtered_feature_bc_matrix', link_directory=None, pattern=None)
load_10x_samples(sample_paths, *, species=DEFAULT_SPECIES, min_cells=3, min_features=200, gene_expression_name='Gene Expression', sample_column='sample_id', add_qc_metrics=True)
create_sc_object(counts, *, obs=None, var=None, obs_ids=None, feature_ids=None, data_type='single_cell', value_type=None)
read_sc_object(path, *, data_type='single_cell', format='auto', object_name=None, assay=None, source_kind=None, rscript=None, timeout=None, matrix_file=None, feature_file=None, barcode_file=None, metadata_file=None, orientation=None, metadata_id_column='obs_id', counts_layer=None, data_layer=None, scale_layer=None, x=None, reductions=None, feature_policy=None, value_type=None, samples=None, gene_column=None, rename_columns=True, **platform_options)
```

### `overrepresentation.py`

源码：[overrepresentation.py](../sctidy/overrepresentation.py)；包内模块。

```python
add_enrichment_gene_symbols(enrichment_table, *, species='human', gene_id_column='genes', gene_symbol_column='gene_symbols') -> pd.DataFrame
enrich_gene_sets(gene_list, *, gene_sets, background, min_gene_set_size: int=10, max_gene_set_size: int=500) -> pd.DataFrame
run_overrepresentation_analysis(marker_table, *, pathway_database='kegg', species=DEFAULT_SPECIES, log2_fc_cutoff=0.5849625007211562, adjusted_p_value_cutoff=0.05, top_n=None, ontology='BP', simplify_go=True, simplify_cutoff=0.7, cluster_column='cluster', gene_column='gene_id', adjusted_p_value_column='adjusted_p_value', log2_fc_column='avg_log2_fc', p_value_cutoff=0.05, q_value_cutoff=0.05, min_gene_set_size=10, max_gene_set_size=500, universe_genes=None) -> pd.DataFrame
```

### `pipeline.py`

源码：[pipeline.py](../sctidy/pipeline.py)；包内模块。

```python
compile_pipeline(source: str, filename='<pipeline>') -> types.CodeType
exec_pipeline(source, namespace=None, filename='<pipeline>')
main()
```

### `pipeline_interactive.py`

源码：[pipeline_interactive.py](../sctidy/pipeline_interactive.py)；包内模块。

```python
enable_pipeline(shell=None)
disable_pipeline(shell=None)
pipeline_enabled(shell=None)
```

### `preranked_gsea.py`

源码：[preranked_gsea.py](../sctidy/preranked_gsea.py)；包内模块。

```python
run_preranked_gsea(ranking, *, gene_sets, min_gene_set_size=15, max_gene_set_size=500, n_permutations=1000, weight=1.0, random_seed=42, n_jobs=1)
```

### `pseudobulk_design.py`

源码：[pseudobulk_design.py](../sctidy/pseudobulk_design.py)；包内模块。

```python
build_pseudobulk_design(samples, *, condition, biological_unit, design_mode, categorical_references, numeric_terms=None, interactions=None, subject_reference=None, sample_column='sample_id', groupby='group')
run_pseudobulk_design_de(adata, *, source, group, condition, biological_unit, design_mode, design, contrast, sample_column='sample_id', groupby='group', min_count=10, min_samples=2, alpha=0.05, max_values=1000000, method='deseq2', robust=False)
```

### `pseudotime_composition_plotting.py`

源码：[pseudotime_composition_plotting.py](../sctidy/pseudotime_composition_plotting.py)；包内模块。

```python
plot_monocle2_pseudotime_composition_breakpoints(prepared, *, color_column='celltype', pseudotime_column='Pseudotime', max_bins=40, color_order=None, color_values=None, facet_column=None, point_order=None, facet_by_color_column=False, mark_boundary_cells=True, marker_merge_distance=0.03, state_column='State', binning=None, auto_merge=True, bin_candidates=None, min_cells_candidates=None, sample_column=None)
```

### `r_object_bridge.py`

源码：[r_object_bridge.py](../sctidy/r_object_bridge.py)；包内模块。

无公开顶层函数定义。

### `reference_mapping_validation.py`

源码：[reference_mapping_validation.py](../sctidy/reference_mapping_validation.py)；包内模块。

```python
apply_reference_mapping_rule(predictions, *, rule)
summarize_reference_mapping(predictions)
evaluate_reference_mapping(data, *, donor_column, label_column, genes, source, expression_scale, n_components, k, random_seed, max_dense_bytes, train_donors, calibration_donors, evaluation_donors, thresholds, max_empirical_error, withheld_label=None, batch_size=256)
```

### `sample_analysis.py`

源码：[sample_analysis.py](../sctidy/sample_analysis.py)；包内模块。

```python
summarize_composition(adata, *, sample_column, groupby, samples=None, groups=None, denominator='all', missing='error', format='pandas')
aggregate_pseudobulk(adata, *, sample_column, groupby, source, samples=None, groups=None, min_cells=1, missing='error')
check_sample_design(samples, *, condition, biological_unit, sample_column='sample_id', categorical_covariates=None, numeric_covariates=None, pair_column=None, reference=None)
```

### `sample_differential_abundance.py`

源码：[sample_differential_abundance.py](../sctidy/sample_differential_abundance.py)；包内模块。

```python
run_sample_differential_abundance(adata, *, sample_column, groupby, samples, condition, biological_unit, reference, contrast, pair_column=None, categorical_covariates=None, numeric_covariates=None, groups=None, denominator='all', missing='error', alpha=0.05)
```

### `sc_ambient_rna.py`

源码：[sc_ambient_rna.py](../sctidy/sc_ambient_rna.py)；包内模块。

```python
estimate_ambient_profile(raw, *, source, capture_column, raw_unfiltered, counts_source=False, called_cells=None, soup_range=(0, 100))
estimate_ambient_contamination(cells, *, profile, negative_gene_sets, cell_mask, source, capture_column, counts_source=False)
auto_estimate_ambient_contamination(cells, *, profile, source, capture_column, cluster_column, counts_source=False, tfidf_min=1.0, soup_quantile=0.9, max_markers=100, marker_fdr_cutoff=0.01, expression_cut=0.9, maximum_contamination=0.8, rho_fdr_cutoff=0.2, prior_rho=0.05, prior_sd=0.1, credible_level=0.95, min_cluster_cells=1, min_expected=1.0, min_evidence=1, max_dense_bytes=64 * 2 ** 20)
correct_ambient_counts(cells, *, profile, contamination, source, capture_column, counts_source=False, cluster_column=None, round_to_int=False, random_seed=0, max_dense_bytes=64 * 2 ** 20)
```

### `sc_anchor_transfer.py`

源码：[sc_anchor_transfer.py](../sctidy/sc_anchor_transfer.py)；包内模块。

```python
find_transfer_anchors(reference, query, *, features=None, reference_source, query_source, normalization_method='LogNormalize', reduction='pcaproject', expression_scale, n_pcs=30, k_anchor=5, k_score=30, k_filter=None, l2_norm=True, nn_method='exact', approx_pca=False, max_dense_bytes=268435456)
run_seurat_label_transfer(reference, reference_label_column, query, *, features=None, reference_source, query_source, expression_scale, return_type='query', metadata_prefix='Transfer_', overwrite=True, min_prediction_score=None, min_score_margin=None, rejection_label='Unassigned', inplace=False, n_pcs=30, k_anchor=5, k_score=30, k_filter=200, k_weight=50, sd_weight=1.0, max_dense_bytes=268435456, reduction='pcaproject', weight_reduction=None)
transfer_anchor_labels(anchor_set, reference_labels, *, k_weight=50, sd_weight=1.0, weight_reduction='pcaproject', l2_norm=False, max_dense_bytes=268435456)
```

### `sc_annotated_heatmap.py`

源码：[sc_annotated_heatmap.py](../sctidy/sc_annotated_heatmap.py)；包内模块。

```python
plot_annotated_heatmap(adata, *, features, sort_by, source, annotation_columns=None, annotation_colors=None, limits=(-2, 0, 2), colors=('#4575b4', 'white', '#d73027'), cluster_rows=False, cluster_columns=False, show_column_names=False, row_font_size=12)
```

### `sc_annotation.py`

源码：[sc_annotation.py](../sctidy/sc_annotation.py)；包内模块。

```python
annotate_clusters(data, cluster_column, cluster_annotations, *, annotation_column='cell_type', unmatched_value='original', overwrite=True, inplace=False)
annotate_cells_manual(data, *, groupby, mapping, column, evidence=None, unmapped='uncertain', uncertain_label='Uncertain', overwrite=True, inplace=False)
summarize_celltype_qc(data, *, sample_column, cell_type_column, qc_flag_column='qc_flag', qc_review_column='qc_review', qc_missing_column='qc_missing', doublet_column='scrublet_class', missing='error')
```

### `sc_annotation_transfer.py`

源码：[sc_annotation_transfer.py](../sctidy/sc_annotation_transfer.py)；包内模块。

```python
transfer_cell_labels(data, source, *, columns, overwrite=True, unmatched='keep', source_only='error', missing_labels='error', inplace=False, output_column=None, fallback_column=None)
```

### `sc_aucell_thresholds.py`

源码：[sc_aucell_thresholds.py](../sctidy/sc_aucell_thresholds.py)；包内模块。

```python
explore_aucell_thresholds(auc, *, random_seed=1, threshold_p_value=0.01, smallest_pop_percent=0.25, dens_adjust=2.0)
```

### `sc_cell_calling.py`

源码：[sc_cell_calling.py](../sctidy/sc_cell_calling.py)；包内模块。

```python
call_droplet_cells(data, *, raw_droplets, source, library_column, lower=100, retain=np.inf, null_model='multinomial', n_iter=10000, random_seed=42, batch_size=256, test_ambient=False)
select_droplet_cells(result, *, fdr_cutoff=0.001)
```

### `sc_cell_cycle.py`

源码：[sc_cell_cycle.py](../sctidy/sc_cell_cycle.py)；包内模块。

```python
add_module_score(data, *, source, features, pool=None, n_bins=24, n_ctrl=100, random_seed=1, split_column=None, overwrite=False, inplace=False)
score_cell_cycle(data, *, source, species=DEFAULT_SPECIES, s_genes=None, g2m_genes=None, n_ctrl=None, n_bins=24, random_seed=1, split_column=None, overwrite=False, inplace=False)
```

### `sc_cellchat.py`

源码：[sc_cellchat.py](../sctidy/sc_cellchat.py)；包内模块。

```python
validate_resource(resource)
infer_cellchat_communication(data, *, source, groupby, species=DEFAULT_SPECIES, resource, n_boot=100, random_seed=1, aggregator='triMean', kh=0.5, hill_n=1, threshold=0.05, memory_budget_mb=512, population_size=True, min_cells_per_group=None)
infer_cellchat_native(data, *, selection, source, groupby, species=DEFAULT_SPECIES, **kwargs)
summarize_cellchat_pathways(result)
summarize_cellchat_network(result)
```

### `sc_cellchat_plotting.py`

源码：[sc_cellchat_plotting.py](../sctidy/sc_cellchat_plotting.py)；包内模块。

```python
plot_cellchat_communication_dotplot(communication_table, *, source_column='source', target_column='target', interaction_column='interaction_name', probability_column='prob', p_value_column='pval', color_low='blue', color_mid='white', color_high='red', color_midpoint=0, max_neg_log10_p=100, point_alpha=0.8)
```

### `sc_cellphonedb.py`

源码：[sc_cellphonedb.py](../sctidy/sc_cellphonedb.py)；包内模块。

```python
run_cellphonedb_statistical(data, *, source, groupby, species=DEFAULT_SPECIES, counts_data, database_zip, n_permutations=1000, threshold=0.1, p_value_cutoff=0.05, n_jobs=1, random_seed=42, memory_budget_mb=None)
tidy_cellphonedb_interactions(significant_means, *, separator='|')
plot_cellphonedb_interactions(interactions, *, top_n=20, ax=None)
```

### `sc_cluster_visualization.py`

源码：[sc_cluster_visualization.py](../sctidy/sc_cluster_visualization.py)；包内模块。

```python
summarize_cluster_transitions(data, *, prefix='scanpy_leiden_res_', reduction='umap', dims=(0, 1))
```

类（非顶层函数）：`ClusterTransitions`

```text
{
  "kind": "NamedTuple",
  "fields": {
    "nodes": "pd.DataFrame",
    "edges": "pd.DataFrame"
  }
}
```

### `sc_clustering.py`

源码：[sc_clustering.py](../sctidy/sc_clustering.py)；包内模块。

```python
run_clustering(data, *, reduction='pca_harmony', resolutions=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9), n_pcs=None, neighbors_key='neighbors', cluster_method='leiden', cluster_prefix=None, umap_key='umap', n_neighbors=15, min_dist=0.5, spread=1.0, random_seed=0, default_resolution=None, identity_column=None, overwrite=False, inplace=False)
```

### `sc_clustree_plotting.py`

源码：[sc_clustree_plotting.py](../sctidy/sc_clustree_plotting.py)；包内模块。

```python
prepare_clustree_overlay(data, *, prefix='seurat_louvain_res_', reduction='umap', components=(0, 1), library_column=None)
plot_clustree_overlay(prepared, *, point_alpha=0.5, point_size=1, prop_filter=0.05, label_nodes=True, label_size=3, node_size_range=(3, 9), edge_width=0.5, title='Clustering resolution overlay', base_size=12, stretch=True)
```

### `sc_cnv.py`

源码：[sc_cnv.py](../sctidy/sc_cnv.py)；包内模块。

```python
run_infercnv(data, *, source='X', reference_column=None, reference_categories=None, reference=None, lfc_clip=3, window_size=100, step=10, dynamic_threshold=1.5, exclude_chromosomes=('chrX', 'chrY'), chunk_size=5000, key_added='cnv', calculate_gene_values=False, n_jobs=1, overwrite=False, inplace=False)
score_cnv(data, *, groupby, reduction='cnv', key_added='cnv_score', overwrite=False, inplace=False)
score_ithgex(data, *, groupby, source='X', key_added='ithgex', overwrite=False, inplace=False)
score_ithcna(data, *, groupby, reduction='cnv', key_added='ithcna', overwrite=False, inplace=False)
```

### `sc_composition_plotting.py`

源码：[sc_composition_plotting.py](../sctidy/sc_composition_plotting.py)；包内模块。

```python
prepare_seurat_cell_type_percentage(metadata, groupby='sample_id', cell_type_column='celltype', *, group_order=None, cell_type_order=None, facet_column=None)
plot_cell_type_percentage(prepared, *, color_values=None, show_value=True, show_line=True, bar_width=0.6, legend_position='right', title=None)
```

### `sc_dotplot.py`

源码：[sc_dotplot.py](../sctidy/sc_dotplot.py)；包内模块。

```python
prepare_seurat_dotplot(data, *, source, cell_type_column, features=None, additional_features=None, group_order=None, input_scale='log1p', scale=True, scale_min=0, scale_max=2.5, sort_by_percent=True, facet_column=None, feature_label=None)
plot_dotplot(table, *, point_size=10, legend_position='right', x_axis_text_angle=45, title=None, color_values=('#D3D3D3', '#0000FF'))
```

### `sc_doublets.py`

源码：[sc_doublets.py](../sctidy/sc_doublets.py)；包内模块。

```python
run_scrublet(data, *, source, library_column, n_prin_comps=30, n_neighbors=None, sim_doublet_ratio=2.0, expected_doublet_rate=0.1, threshold=None, min_cells=30, random_seed=42, overwrite=False, inplace=False)
run_scdblfinder(data, *, source, library_column, expected_doublet_rate=None, cluster_column=None, n_features=1352, n_components=20, n_artificial=None, n_iter=3, min_cells=30, random_seed=42, n_jobs=1, overwrite=False, inplace=False)
remove_doublets(data, *, method='auto', unassessed='keep', inplace=False)
```

### `sc_embedding_plotting.py`

源码：[sc_embedding_plotting.py](../sctidy/sc_embedding_plotting.py)；包内模块。

```python
prepare_seurat_umap(adata, *, reduction='umap', cell_type_column=None, features=None, source=None, split_by=None, split_levels=None, filter_unassigned=False, order=True, facet_column=None)
plot_umap(prepared, *, point_size=0.5, point_alpha=0.6, color_values=None, expression_range=None, expression_colors=None, label_repel=True, show_counts=True, count_position=25, axis_labels=True, facet_n_columns=None, legend_position='top', plot_n_columns=None)
```

### `sc_expression_comparison.py`

源码：[sc_expression_comparison.py](../sctidy/sc_expression_comparison.py)；包内模块。

```python
summarize_celltype_state_expression(data, *, source, group_1, group_2, cell_type_column, state_column, sample_column, expression_scale, normalization_method, size_factor_column, pseudocount, feature_ids=None, max_values=1000000)
summarize_state_expression(data, *, source, state_values, state_column, sample_column, expression_scale, normalization_method, size_factor_column, pseudocount, feature_ids=None, max_values=1000000)
```

### `sc_fastmnn.py`

源码：[sc_fastmnn.py](../sctidy/sc_fastmnn.py)；包内模块。

```python
run_fastmnn(data, *, batch_column, source=None, reduction=None, features=None, k=20, prop_k=None, cos_norm=True, n_dist=3, n_comps=50, weights=None, merge_order=None, auto_merge=False, min_batch_skip=0, correct_all=False, get_variance=False, nn_method='kmknn', key_added='X_fastmnn', overwrite=False, inplace=False, max_dense_bytes=4294967296)
```

### `sc_features.py`

源码：[sc_features.py](../sctidy/sc_features.py)；包内模块。

```python
annotate_sc_features(data, *, species=DEFAULT_SPECIES, from_type='auto', strip_ensembl_version=False, qc_feature_sets=None, overwrite=False, inplace=False)
```

### `sc_input.py`

源码：[sc_input.py](../sctidy/sc_input.py)；包内模块。

```python
check_sc_input(data, *, source=None, sample_column=None, library_column=None, gene_symbol_column=None, species=None, cell_calling='unknown')
```

### `sc_integration.py`

源码：[sc_integration.py](../sctidy/sc_integration.py)；包内模块。

```python
run_harmony(data, *, batch_column, reduction='pca', key_added='X_pca_harmony', random_seed=0, theta=None, lamb=None, sigma=0.1, n_clusters=None, max_iter_harmony=10, max_iter_kmeans=20, epsilon_harmony=None, epsilon_cluster=1e-05, backend='harmonypy', overwrite=False, inplace=False)
```

### `sc_label_prediction.py`

源码：[sc_label_prediction.py](../sctidy/sc_label_prediction.py)；包内模块。

```python
predict_cell_labels(reference, query, *, label_column, reference_source, query_source, same_scale, scale_description, features=None, n_components=30, n_neighbors=15, min_support=None, max_dense_bytes=268435456, random_seed=42, min_score_margin=None)
apply_cell_label_prediction(data, predictions, *, prefix='label_prediction_', overwrite=False, inplace=False)
fit_reference_mapping(reference, *, label_column, source, genes, expression_scale, n_components=20, random_seed=0, max_dense_bytes=268435456)
map_query_labels(query, *, reference_model, source, expression_scale, k=15, min_support=None, max_distance=None, batch_size=256, max_dense_bytes=268435456)
```

### `sc_markers.py`

源码：[sc_markers.py](../sctidy/sc_markers.py)；包内模块。

```python
find_all_markers(data, *, source, groupby, method='seurat', features=None, groups=None, logfc_threshold=0.1, min_pct=None, min_diff_pct=None, only_pos=None, max_cells_per_ident=None, random_seed=None, min_cells_group=3, return_thresh=None, pseudocount=None, base=None, test=None, adjusted_p_value_cutoff=None, final_min_log2_fc=None, final_min_pct_in_group=None, final_min_pct_difference=None, exclude_qc_genes=None, exclude_ensembl=None, top_n=None, sample_column=None, gene_symbol_column=None)
find_conserved_markers(data, *, source, groupby, group, grouping_column, reference=None, test='wilcox', features=None, logfc_threshold=0.1, min_pct=0.01, min_diff_pct=-np.inf, only_pos=False, max_cells_per_ident=None, random_seed=1, min_cells_group=3, pseudocount=1.0, base=2.0, gene_symbol_column=None)
filter_all_markers(markers, *, adjusted_p_value_cutoff=0.05, final_min_log2_fc=0.25, final_min_pct_in_group=0.1, final_min_pct_difference=0.1, exclude_ensembl=True, exclude_qc_genes=True, qc_gene_pattern=_R_QC_GENE, qc_gene_names=('MALAT1',), top_n=None)
score_markers(data, *, source, groupby, features=None)
summarize_marker_consistency(data, *, source, groupby, sample_column, markers, min_cells=3)
```

### `sc_milo.py`

源码：[sc_milo.py](../sctidy/sc_milo.py)；包内模块。

```python
build_milo_nhoods(data, *, neighbors_key, reduction=None, prop=0.1, random_seed=0, key_added='nhoods', overwrite=False, inplace=False)
run_milo_da(data, *, sample_column, design, nhoods_key='nhoods', model_contrasts=None, solver='pydeseq2', reml=True, max_iter=50, tol=1e-05)
annotate_milo_nhoods(data, *, groupby, nhoods_key='nhoods')
annotate_milo_nhoods_continuous(data, *, value_column, nhoods_key='nhoods')
```

### `sc_nichenet.py`

源码：[sc_nichenet.py](../sctidy/sc_nichenet.py)；包内模块。

```python
predict_ligand_activities(gene_set, *, background_expressed_genes, ligand_target_matrix, potential_ligands)
get_weighted_ligand_target_links(ligand, *, gene_set, ligand_target_matrix, n=250)
prepare_ligand_target_visualization(ligand_target_df, *, ligand_target_matrix, cutoff=0.25)
get_weighted_ligand_receptor_links(best_upstream_ligands, *, expressed_receptors, lr_network, weighted_networks_lr_sig)
get_expressed_genes(data, *, source, groupby, cell_type, pct=0.1)
run_nichenet(data, *, source, groupby, receiver, condition_column, condition_oi, condition_reference, sender='all', species=DEFAULT_SPECIES, prior=None, cache_dir=None, expression_pct=0.1, log2_fc_cutoff=0.25, regulation='DE', filter_top_ligands=True, top_n_ligands=30, top_n_targets=200, cutoff_visualization=0.33)
process_table_to_ic(table, *, table_type='expression', lr_network, senders_oi=None, receivers_oi=None)
generate_info_tables(data, *, source, groupby, senders_oi, receivers_oi, lr_network_filtered, condition_column=None, condition_oi=None, condition_reference=None, scenario='case_control')
generate_prioritization_tables(sender_receiver_info, *, sender_receiver_de, ligand_activities, lr_condition_de=None, prioritizing_weights=None, scenario='case_control')
plot_nichenet_ligand_target_heatmap(result_or_tables, *, color='purple', legend_title='Regulatory potential', x_label='Predicted target genes', y_label='Prioritized ligands')
```

### `sc_pseudotime_composition.py`

源码：[sc_pseudotime_composition.py](../sctidy/sc_pseudotime_composition.py)；包内模块。

```python
select_pseudotime_composition_bins(data, *, pseudotime_column, groupby, sample_column=None, bin_candidates=None, min_cells_candidates=None, max_bins=40, auto_merge=True, group_order=None)
compare_pseudotime_composition_bin_sensitivity(data, *, pseudotime_column, groupby, sample_column=None, bin_candidates=None, min_cells_values=(10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40), max_bins=40, auto_merge=True, group_order=None)
apply_pseudotime_composition_bins(data, *, binning, pseudotime_column, groupby, sample_column=None, group_order=None)
```

### `sc_qc.py`

源码：[sc_qc.py](../sctidy/sc_qc.py)；包内模块。

```python
calculate_qc(data, *, source, overwrite=False, inplace=False)
calculate_gene_qc(data, *, source, overwrite=False, inplace=False)
calculate_qc_metrics(data, *, source, overwrite=False, inplace=False)
preview_qc(data, *, method='mad', thresholds=None, qc_columns=None, batch_column=None, n_mads=4, directions=None, log_columns=None, min_cells=3, missing='drop')
add_qc_metrics(data, *, source, species=DEFAULT_SPECIES, mitochondrial_column='pct_mt', hemoglobin_column='pct_hb', ribosomal_column='pct_rb', preserve_existing_mitochondrial=False, overwrite=True, inplace=False)
```

### `sc_qc_filter.py`

源码：[sc_qc_filter.py](../sctidy/sc_qc_filter.py)；包内模块。

```python
filter_qc(data, *, method='mad', thresholds=None, qc_columns=None, batch_column=None, n_mads=4, directions=None, log_columns=None, min_cells=3, missing='drop', overwrite=False, inplace=False, return_type='object')
preview_qc_mad(data, *, qc_columns=_R_QC_COLUMNS, batch_column='sample_id', n_mads=4, directions=_R_DIRECTIONS, log_columns=_R_LOG_COLUMNS)
filter_qc_mad(data, *, qc_columns=_R_QC_COLUMNS, batch_column=None, n_mads=4, directions=_R_DIRECTIONS, log_columns=_R_LOG_COLUMNS, return_table=True, fixed_thresholds=None, overwrite=False, inplace=False)
run_qc_report(data, *, sample_name='sample', qc_columns=_R_QC_COLUMNS, batch_column='sample_id', n_mads=4, directions=_R_DIRECTIONS, log_columns=_R_LOG_COLUMNS, scatter_x='nCount_RNA', scatter_y='nFeature_RNA', facet_column=None, fixed_thresholds=None, overwrite=False)
run_qc_list(datasets, *, qc_columns=_R_QC_COLUMNS, batch_column=None, n_mads=4, directions=_R_DIRECTIONS, log_columns=_R_LOG_COLUMNS, fixed_thresholds=None, overwrite=False, return_table=False)
```

### `sc_qc_flags.py`

源码：[sc_qc_flags.py](../sctidy/sc_qc_flags.py)；包内模块。

```python
flag_sc_qc(data, *, method='mad', thresholds=None, qc_columns=None, batch_column=None, n_mads=4, directions=None, log_columns=None, min_cells=3, missing='error', review_metrics=None, overwrite=False, inplace=False)
filter_flagged_cells(data, *, flag_column='qc_flag', review_column='qc_review', exclude_review=False, sample_column=None, overwrite=False, inplace=False)
summarize_cell_retention(data, *, sample_column=None)
```

### `sc_qc_plotting.py`

源码：[sc_qc_plotting.py](../sctidy/sc_qc_plotting.py)；包内模块。

```python
prepare_qc_plots(metadata, qc_table=None)
plot_qc_scatter(table, *, x='nCount_RNA', y='nFeature_RNA', point_size=0.8, point_alpha=0.7, facet_column=None)
plot_qc_metrics(table, *, qc_columns=('nFeature_RNA', 'nCount_RNA', 'pct_mt'), batch_column=None, plot_type='violin', facet_n_columns=None, point_size=0.2, point_alpha=0.7, random_seed=0, facet_column=None)
plot_qc_overview(data, *, qc_columns=('nFeature_RNA', 'nCount_RNA', 'pct_mt'), log_columns=('nFeature_RNA', 'nCount_RNA'), thresholds=None, batch_column=None, scatter_x='nCount_RNA', scatter_y='nFeature_RNA', color_column='pct_mt', title=None, metric_limits=None, bins=50, point_size=0.3, point_alpha=0.5)
```

### `sc_regulon_annotation.py`

源码：[sc_regulon_annotation.py](../sctidy/sc_regulon_annotation.py)；包内模块。

```python
read_pyscenic_regulons(path, *, format='ctx', max_file_bytes=67108864, max_field_bytes=4194304, max_ast_nodes=200000, max_ast_depth=16, max_edges=1000000)
annotate_pyscenic_regulons(targets, *, gene_sets, background, regulon_names=None, min_target_genes=5, min_gene_set_size=10, max_gene_set_size=500)
annotate_pyscenic_regulons_go_kegg(regulons, *, regulon_names=None, species=DEFAULT_SPECIES, enrichment_type=('GO_BP', 'KEGG'), p_value_cutoff=0.05, q_value_cutoff=0.2, top_n_terms=3, min_target_genes=5, gene_id_type='SYMBOL', apply_cutoffs=True)
```

### `sc_regulon_auc_plotting.py`

源码：[sc_regulon_auc_plotting.py](../sctidy/sc_regulon_auc_plotting.py)；包内模块。

```python
prepare_pyscenic_auc(activity_result, data, *, cell_type_column, top_n=None, regulon_names=None, group_order=None, scale_rows=True, cluster_rows=True, row_cluster_k=None, cluster_number=None, row_distance_method='euclidean', row_hclust_method='complete', max_plot_entries=2000000, facet_column=None)
plot_pyscenic_auc(prepared, *, legend_limits=(-2, 2), color_palette='coolwarm', show_row_names=False, row_name_size=8, group_label_size=8)
```

### `sc_regulon_cistarget.py`

源码：[sc_regulon_cistarget.py](../sctidy/sc_regulon_cistarget.py)；包内模块。

```python
run_pyscenic_cistarget(expression, adjacency, *, ranking_paths, motif_annotations_path, expression_scale, rank_threshold=5000, auc_threshold=0.01, nes_threshold=3.0, min_genes=5, thresholds=(0.75, 0.9), top_n_targets=(50,), top_n_regulators=(5, 10, 50), rho_threshold=0.03, mask_dropouts=True, keep_only_activating=True, motif_similarity_fdr_cutoff=0.001, orthologous_identity_threshold=0.0, weighted_recovery=False, n_jobs=1, memory_budget_mb=None)
finalize_pyscenic_regulons(motif_enrichment)
```

### `sc_regulon_conditions.py`

源码：[sc_regulon_conditions.py](../sctidy/sc_regulon_conditions.py)；包内模块。

```python
analyze_pyscenic_conditions(auc, metadata, *, sample_design, genotype_levels, treatment_levels, cell_type_column='celltype', sample_column='sample_id', min_cells_per_sample_group=1, module_table=None, cell_policy='exact')
```

### `sc_regulon_elastic_net.py`

源码：[sc_regulon_elastic_net.py](../sctidy/sc_regulon_elastic_net.py)；包内模块。

```python
select_pyscenic_elastic_net(auc, metadata, *, cell_type_column='celltype', sample_column='sample_id', alpha=0.5, n_folds=3, n_repeats=5, cs=(0.01, 0.1, 1.0, 10.0), selection_rule='1se', min_selection_frequency=0.5, random_seed=123, class_balance=True, max_iter=5000, tol=1e-05, cell_policy='exact', backend='sklearn')
```

### `sc_regulon_evidence.py`

源码：[sc_regulon_evidence.py](../sctidy/sc_regulon_evidence.py)；包内模块。

```python
integrate_pyscenic_evidence(table, pseudotime=None, *, hc_min_gap=0, hc_require_candidate=True, hc_require_module=True, pseudotime_require_dynamic=True)
```

### `sc_regulon_group_plotting.py`

源码：[sc_regulon_group_plotting.py](../sctidy/sc_regulon_group_plotting.py)；包内模块。

```python
prepare_pyscenic_auc_by_group(auc, metadata, cell_type_column, regulon_names, *, thresholds=None, group_order=None, facet_column=None)
plot_pyscenic_auc_by_group(prepared, *, warning_label='Narrow activity distribution')
```

### `sc_regulon_heatmap.py`

源码：[sc_regulon_heatmap.py](../sctidy/sc_regulon_heatmap.py)；包内模块。

无公开顶层函数定义。

### `sc_regulon_inference.py`

源码：[sc_regulon_inference.py](../sctidy/sc_regulon_inference.py)；包内模块。

```python
run_pyscenic_aucell(expression, regulons, *, expression_scale, auc_threshold=0.05, noweights=False, normalize=False, random_seed=42, n_jobs=1, memory_budget_mb=None)
run_pyscenic_grn(expression, *, tf_names, expression_scale, method='grnboost2', random_seed=42, n_jobs=1, memory_budget_mb=None)
```

### `sc_regulon_io.py`

源码：[sc_regulon_io.py](../sctidy/sc_regulon_io.py)；包内模块。

```python
binarize_pyscenic_activity(auc, thresholds, *, missing_threshold='error')
```

### `sc_regulon_module_plotting.py`

源码：[sc_regulon_module_plotting.py](../sctidy/sc_regulon_module_plotting.py)；包内模块。

```python
prepare_pyscenic_modules_heatmap(module_result, *, regulon_names=None, group_order=None, cluster_number=None, cluster_columns=False, column_distance_method='euclidean', column_hclust_method='complete', max_plot_entries=2000000)
plot_pyscenic_modules(table, *, show_row_names=False, legend_limits=(-2, 2), color_palette='coolwarm', row_name_size=8, group_label_size=8)
```

### `sc_regulon_plotting.py`

源码：[sc_regulon_plotting.py](../sctidy/sc_regulon_plotting.py)；包内模块。

```python
plot_pyscenic_sample_diagnostics(sample_summary, *, regulon_names=None, cell_groups=None, sample_order=None, sample_metadata=None, condition_columns=None, show_mean_line=True, point_size=3, facet_scales='free_y', facet_column=None)
```

### `sc_regulon_pseudotime.py`

源码：[sc_regulon_pseudotime.py](../sctidy/sc_regulon_pseudotime.py)；包内模块。

```python
analyze_pyscenic_pseudotime_by_sample(auc, metadata, *, cell_type_column='celltype', state_column='State', pseudotime_column='Pseudotime', sample_column='sample_id', level='state', min_cells_for_association=20, min_abs_rho=0.3, min_samples=2, min_pt_coverage=0.5, n_coverage_bins=4, min_covered_bins=3, min_shared_pt_coverage=0.5, min_shared_bins=3, cell_policy='exact')
summarize_pyscenic_pseudotime(auc, metadata, *, cell_type_column='celltype', state_column='State', pseudotime_column='Pseudotime', sample_column='sample_id', level='sample', binning='equal_width', n_bins=4, min_cells_per_bin=20, group_weighting='sample_balanced', cell_policy='exact')
analyze_pyscenic_pseudotime_by_cell(auc, metadata, *, cell_type_column='celltype', state_column='State', pseudotime_column='Pseudotime', sample_column='sample_id', min_cells_for_association=20, min_cells_per_bin=20, min_pt_range=0.0, min_abs_rho=0.3, fdr_cutoff=0.05, row_cluster_k=None, row_distance_method='euclidean', row_hclust_method='complete', cell_policy='exact')
```

### `sc_regulon_resources.py`

源码：[sc_regulon_resources.py](../sctidy/sc_regulon_resources.py)；包内模块。

```python
create_resource_db(db_path)
register_resources(db_path, resources)
query_resources(db_path, *, species=None, assembly=None, resource_kind=None, verify_hash=False, limit=None)
```

### `sc_regulon_specificity.py`

源码：[sc_regulon_specificity.py](../sctidy/sc_regulon_specificity.py)；包内模块。

```python
summarize_pyscenic_auc(auc, metadata, *, cell_type_column='celltype', sample_column='sample_id', level='group', min_cells_per_sample_group=1, cell_policy='exact')
analyze_pyscenic_modules(auc, metadata, *, cell_type_column='celltype', sample_column='sample_id', min_cells_per_sample_group=1, row_cluster_k=None, row_distance_method='euclidean', row_hclust_method='complete', cell_policy='exact', leaf_order='lexical')
select_pyscenic_candidates(table, *, min_delta_auc=0, min_rss=None, min_consistency=None, min_comparable_samples=2, min_nearest_group_gap=None, group_specificity='above_rest')
```

### `sc_sample_density.py`

源码：[sc_sample_density.py](../sctidy/sc_sample_density.py)；包内模块。

```python
normalize_chi_squared(counts)
sketch_data(adata, *, source, n_cells=5000, method='LeverageScore', features=None, layer_column=None, random_seed=123)
sketch_data_by_group(adata, *, source, groupby=None, n_cells=1000, method='Uniform', features=None, layer_column=None, min_cells_per_group=10, random_seed=123)
quick_cor_test(adata, *, source, response, groupby=None, cor_cutoff=None, top_prop=0.01, min_pct=0.1, min_cells=100)
run_pls(adata, *, source, response, features=None, n_comps=20, method='plsr')
project_cell_embeddings(query, reference, *, query_source, reference_source, loadings, n_comps=None)
find_sm_nn(adata, *, reduction, landmarks, dims=None, k_nn=20, l2_norm=True)
find_mm_nn(adata, *, reductions, landmarks, dims=None, k_nn=20, knn_range=200, l2_norm=True, fix_wnn_weights=None)
generate_sample_object(adata, *, neighbors, groupby, k_nn=5, normalization_method='ChiSquared', scale_factor=10000.0, rename_column=None, add_metadata=True, cells=None)
prepare_sample_object(adata, *, source, response, variable_features, modality='multi', reduction='pca', n_dims=30, add_hvg=True, groupby_cor_test=None, sketch_training=True, groupby_sketch=None, n_cells_per_group=1000, training_sketch_method='Uniform', n_cells_landmark=2000, landmark_sketch_method='LeverageScore', n_comps=10, k_nn=5, knn_range=200, l2_norm=True, fix_wnn_weights=(0.5, 0.5), training_cells=None, landmark_cells=None)
```

### `sc_sample_split.py`

源码：[sc_sample_split.py](../sctidy/sc_sample_split.py)；包内模块。

```python
split_by_sample(data, *, sample_column, missing='error', keep_metadata_columns=None)
rename_cells_to_barcode(data)
remove_cell_prefix(data, *, prefix=None, identity_column='sample_id')
split_by_ident(data, *, source, identity_column='sample_id', species=DEFAULT_SPECIES, keep_metadata_columns=None, preserve_existing_mitochondrial=False, run_qc=False, qc_columns=_R_QC_COLUMNS, n_mads=4, directions=('both', 'both', 'higher'), log_columns=('nFeature_RNA', 'nCount_RNA'), return_qc_report=False)
subtract_cells_from_samples(samples, subsets, *, sample_column='sample_id', separator='_', source='layer:counts', rebuild_from_counts=True, drop_empty=True)
```

### `sc_sctransform.py`

源码：[sc_sctransform.py](../sctidy/sc_sctransform.py)；包内模块。

```python
run_sctransform(data, *, source, library_column=None, n_cells=5000, n_genes=2000, min_cells=5, variable_features_n=3000, variable_features_rv_th=1.3, clip_range=None, do_correct_umi=True, do_center=True, do_scale=False, vars_to_regress=None, conserve_memory=False, residual_features=None, return_only_var_genes=True, random_seed=1448145, key_added='sct', max_dense_bytes=4294967296, chunk_size=None, inplace=False, overwrite=False)
```

### `sc_seurat_integration.py`

源码：[sc_seurat_integration.py](../sctidy/sc_seurat_integration.py)；包内模块。

```python
run_seurat_integration(data, *, source, batch_column, method='cca', reduction='pca', features=None, dims=30, k_anchor=5, k_score=30, k_filter=None, max_features=200, l2_norm=True, dims_to_integrate=None, k_weight=100, sd_weight=1.0, reference=None, sample_tree=None, preserve_order=False, weight_reduction=None, normalization_method='LogNormalize', nn_method='exact', key_added=None, overwrite=False, inplace=False, max_dense_bytes=4294967296, scale_source=None)
```

### `sc_singler.py`

源码：[sc_singler.py](../sctidy/sc_singler.py)；包内模块。

```python
run_singler(data, reference, *, label_column, source, reference_source, groupby=None, de_method='classic', de_n=None, quantile=0.8, fine_tune=True, tune_threshold=0.05, prune=True, aggr_ref=False, features=None, return_type='query', key_added='singler', overwrite=False, inplace=False, max_dense_bytes=268435456)
```

### `sc_slingshot.py`

源码：[sc_slingshot.py](../sctidy/sc_slingshot.py)；包内模块。

```python
run_slingshot(data, *, groupby, reduction, start_cluster=None, end_clusters=None, n_epochs=10, approx_points=None, key_added='slingshot', overwrite=False, inplace=False)
```

### `sc_snn_clustering.py`

源码：[sc_snn_clustering.py](../sctidy/sc_snn_clustering.py)；包内模块。

```python
build_snn_graph(data, *, reduction, n_dims=None, k_param=20, prune_snn=1 / 15, key_added='snn', overwrite=False, inplace=False)
find_snn_clusters(data, *, graph_key='snn', resolutions=0.8, algorithm=1, modularity_function=1, n_start=10, n_iter=10, random_seed=0, group_singletons=True, cluster_prefix=None, overwrite=False, inplace=False)
run_seurat_umap(data, *, reduction='pca', dims=None, n_neighbors=30, n_components=2, metric='cosine', n_epochs=None, learning_rate=1.0, min_dist=0.3, spread=1.0, set_op_mix_ratio=1.0, local_connectivity=1, repulsion_strength=1.0, negative_sample_rate=5, a=None, b=None, random_seed=42, reduction_name='umap', overwrite=False, inplace=False)
```

### `sc_spatial_plotting.py`

源码：[sc_spatial_plotting.py](../sctidy/sc_spatial_plotting.py)；包内模块。

```python
prepare_seurat_spatial(data, *, coordinate_key=None, coordinate_columns=None, cell_type_column=None, features=None, source=None, split_by=None, max_cell_count=200000, random_seed=42, order=False, library_column=None, image_mapping=None, facet_column=None, visium=None)
plot_spatial(prepared, *, y_direction=None, point_size=1, point_alpha=0.8, color_values=None, expression_range=None, expression_colors=None, plot_n_columns=None, title=None, image=None, image_extent=None)
```

### `sc_subcluster.py`

源码：[sc_subcluster.py](../sctidy/sc_subcluster.py)；包内模块。

```python
find_subclusters(data, *, groupby, groups, neighbors_key, resolutions, cluster_prefix='subcluster', random_seed=42)
rerun_subclustering(data, *, groupby, groups, counts_source, resolutions, n_top_genes, n_comps, n_neighbors, output_prefix='subcluster', target_sum=10000.0, scale=False, allow_dense=False, max_dense_bytes=1000000000, integration_method='none', batch_column=None, harmony_n_clusters=None, min_dist=0.5, spread=1.0, random_seed=42, hvg_flavor='seurat')
run_subcluster_workflow(data, *, mode, groupby, groups, resolutions, random_seed=42, **route_parameters)
```

### `sc_tidy_object.py`

源码：[sc_tidy_object.py](../sctidy/sc_tidy_object.py)；包内模块。

无公开顶层函数定义。

类（非顶层函数）：`ScTidyObject`

```text
{
  "kind": "class",
  "constructor": "self, adata, *, copy=False, validate='basic'",
  "methods": {
    "filter": "self, *conditions, drop_levels=False, inplace=False",
    "arrange": "self, *keys, na_position='last', inplace=False",
    "select": "self, *columns, drop=None, inplace=False",
    "select_features": "self, *columns, drop=None, inplace=False",
    "mutate": "self, /, *, by=None, inplace=False, **columns",
    "subset": "self, cells=None, features=None, *, drop_levels=False, inplace=False",
    "fetch": "self, *variables, source=None, layer=None, max_values=1000000",
    "count": "self, *columns, prop=False, sort=False, name='n', drop_unused=True",
    "group_by": "self, *columns, drop_unused=True",
    "summarise": "self, /, *, by=None, **aggregations",
    "slice_head": "self, n=None, *, prop=None, by=None, order_by=None, inplace=False",
    "slice_sample": "self, n=None, *, prop=None, by=None, replace=False, random_seed=0, inplace=False",
    "distinct": "self, *columns, keep='first', inplace=False",
    "rename": "self, mapping, *, inplace=False",
    "separate": "self, column, into, *, sep='_', too_few='error', too_many='error', remove=True, inplace=False",
    "unite": "self, column, *columns, sep='_', remove=True, skip_na=False, inplace=False",
    "join": "self, y, /, by, *, how='left', relationship='many-to-one', suffix=None, inplace=False",
    "validate": "self, strict=False",
    "expression": "self, source=None, obs_ids=None, feature_ids=None, copy=True",
    "embedding": "self, name=None",
    "PreprocessCDS": "self, *, counts_layer, method='PCA', n_dims=50, normalization_method='log', use_genes=None, scaling=True, random_seed=2016, output_key=None, size_factor_column='monocle3_size_factor', result_key='monocle3_preprocessing', inplace=False",
    "AlignCDS": "self, *, reduction, alignment_group=None, alignment_k=20, residual_model_formula_str=None, batch_order=None, output_key='X_monocle3_aligned', result_key='monocle3_alignment', inplace=False",
    "ReduceDimension": "self, *, reduction, output_key='X_monocle3_umap', result_key='monocle3_umap', n_neighbors=15, min_dist=0.1, metric='cosine', n_dims=2, random_seed=2016, inplace=False",
    "ClusterCells": "self, *, reduction, k=20, cluster_method='leiden', n_iter=2, resolution=None, partition_adjusted_p_value_cutoff=0.05, weight=False, metric='euclidean', random_seed=42, cluster_column='monocle3_clusters', partition_column='monocle3_partitions', result_key='monocle3_clustering', max_memory_bytes=1073741824, inplace=False",
    "LearnMonocle3Graph": "self, *, reduction, partitions=None, clusters=None, n_centers=None, random_seed=2016, max_iter=100, tolerance=1e-05, gamma=0.5, sigma=0.01, close_loop=True, prune_graph=True, minimal_branch_len=10, euclidean_distance_ratio=1.0, geodesic_distance_ratio=1 / 3, adjusted_p_value_cutoff=0.05, nn_k=25, orthogonal_proj_tip=False, inplace=False, overwrite=False",
    "OrderMonocle3Cells": "self, *, root_cells=None, root_pr_nodes=None, inplace=False, overwrite=False",
    "results": "self, kind, name=None",
    "SetIdents": "self, column, *, levels=None, ordered=None, inplace=False",
    "SetDefaultSource": "self, source, *, inplace=False",
    "SummarizeCelltypeStateExpression": "self, *, source, group_1, group_2, cell_type_column, state_column, sample_column, expression_scale, normalization_method, size_factor_column, pseudocount, feature_ids=None, max_values=1000000",
    "SummarizeStateExpression": "self, *, source, state_values, state_column, sample_column, expression_scale, normalization_method, size_factor_column, pseudocount, feature_ids=None, max_values=1000000",
    "SummarizeClusterTransitions": "self, *, prefix='scanpy_leiden_res_', reduction='umap', dims=(0, 1)",
    "PlotSeuratClustreeOverlay": "self, *, prefix='seurat_louvain_res_', reduction='umap', components=(0, 1), library_column=None, **plot_options",
    "TransferCellLabels": "self, source, *, columns, overwrite=True, unmatched='keep', source_only='error', missing_labels='error', inplace=False, output_column=None, fallback_column=None",
    "PredictCellLabels": "self, reference, *, label_column, reference_source, query_source, same_scale, scale_description, features=None, n_components=30, n_neighbors=15, min_support=None, min_score_margin=None, max_dense_bytes=268435456, random_seed=42",
    "FindTransferAnchors": "self, reference, *, features=None, reference_source, query_source, normalization_method='LogNormalize', reduction='pcaproject', expression_scale, n_pcs=30, k_anchor=5, k_score=30, k_filter=None, l2_norm=True, nn_method='exact', approx_pca=False, max_dense_bytes=268435456",
    "ApplyCellLabelPrediction": "self, predictions, *, prefix='label_prediction_', overwrite=False, inplace=False",
    "SplitBySample": "self, *, sample_column, missing='error', keep_metadata_columns=None",
    "SplitByIdent": "self, *, source, identity_column='sample_id', species=DEFAULT_SPECIES, keep_metadata_columns=None, preserve_existing_mitochondrial=False, run_qc=False, qc_columns=('nFeature_RNA', 'nCount_RNA', 'pct_mt'), n_mads=4, directions=('both', 'both', 'higher'), log_columns=('nFeature_RNA', 'nCount_RNA'), return_qc_report=False",
    "RenameCellsToBarcode": "self",
    "RemoveCellPrefix": "self, *, prefix=None, identity_column='sample_id'",
    "RunSubclusterWorkflow": "self, *, mode, groupby, groups, resolutions, random_seed=42, **route_parameters",
    "RunClustering": "self, *, reduction='pca_harmony', resolutions=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9), n_pcs=None, neighbors_key='neighbors', cluster_method='leiden', cluster_prefix=None, umap_key='umap', n_neighbors=15, min_dist=0.5, spread=1.0, random_seed=0, default_resolution=None, identity_column=None, overwrite=False, inplace=False",
    "RunHarmony": "self, *, batch_column, reduction='pca', key_added='X_pca_harmony', random_seed=0, theta=None, lamb=None, sigma=0.1, n_clusters=None, max_iter_harmony=10, max_iter_kmeans=20, epsilon_harmony=None, epsilon_cluster=1e-05, backend='harmonypy', overwrite=False, inplace=False",
    "IntegrateLayers": "self, *, source, batch_column, method='cca', reduction='pca', features=None, dims=30, k_anchor=5, k_score=30, k_filter=None, max_features=200, l2_norm=True, dims_to_integrate=None, k_weight=100, sd_weight=1.0, reference=None, sample_tree=None, preserve_order=False, weight_reduction=None, normalization_method='LogNormalize', nn_method='exact', key_added=None, overwrite=False, inplace=False, max_dense_bytes=4294967296, scale_source=None",
    "SCTransform": "self, *, source, library_column=None, n_cells=5000, n_genes=2000, min_cells=5, variable_features_n=3000, variable_features_rv_th=1.3, clip_range=None, do_correct_umi=True, do_center=True, do_scale=False, vars_to_regress=None, conserve_memory=False, residual_features=None, return_only_var_genes=True, random_seed=1448145, key_added='sct', max_dense_bytes=4294967296, chunk_size=None, inplace=False, overwrite=False",
    "PrepareVelocityInput": "self, velocity_data, *, source, spliced_source, unspliced_source, obs_ids=None, feature_ids=None, barcode_map=None, cell_policy='exact', gene_policy='exact', overwrite=False, inplace=False",
    "RunVelocity": "self, *, method='scvelo', n_jobs=1, random_seed=42, min_shared_counts=20, n_top_genes=2000, n_pcs=30, n_neighbors=30, dynamical=False, counts_source='layer:counts', overwrite=False, inplace=False",
    "PlotRnaVelocity": "self, *, color, plot='stream', reduction='umap', smooth=0.8, min_mass=1.0",
    "PlotVelocityResult": "self, *, method, annotation_column, smooth=0.8, min_mass=1.0, time_cmap='coolwarm'",
    "RunCellRankTransition": "self, *, expression_source='layer:Ms', velocity_source='layer:velocity', neighbors_key='neighbors', backward=False, n_jobs=1, random_seed=42, transition_key='cellrank_transition', overwrite=False, inplace=False",
    "RunCellRankFate": "self, *, terminal_states, transition_key='cellrank_transition', n_jobs=1, overwrite=False, inplace=False",
    "PlotCellRankResult": "self",
    "AnnotateScFeatures": "self, *, species=DEFAULT_SPECIES, from_type='auto', strip_ensembl_version=False, qc_feature_sets=None, overwrite=False, inplace=False",
    "CalculateQC": "self, *, source, overwrite=False, inplace=False",
    "CalculateGeneQC": "self, *, source, overwrite=False, inplace=False",
    "CalculateQCMetrics": "self, *, source, overwrite=False, inplace=False",
    "PreviewQC": "self, *, method='mad', thresholds=None, qc_columns=None, batch_column=None, n_mads=4, directions=None, log_columns=None, min_cells=3, missing='drop'",
    "FilterQC": "self, *, method='mad', thresholds=None, qc_columns=None, batch_column=None, n_mads=4, directions=None, log_columns=None, min_cells=3, missing='drop', overwrite=False, inplace=False, return_type='object'",
    "CallDropletCells": "self, *, raw_droplets, source, library_column, lower=100, retain=float('inf'), null_model='multinomial', n_iter=10000, random_seed=42, batch_size=256, test_ambient=False",
    "RunScrublet": "self, *, source, library_column, n_prin_comps=30, n_neighbors=None, sim_doublet_ratio=2.0, expected_doublet_rate=0.1, threshold=None, min_cells=30, random_seed=42, overwrite=False, inplace=False",
    "RunScDblFinder": "self, *, source, library_column, expected_doublet_rate=None, cluster_column=None, n_features=1352, n_components=20, n_artificial=None, n_iter=3, min_cells=30, random_seed=42, n_jobs=1, overwrite=False, inplace=False",
    "RemoveDoublets": "self, *, method='auto', unassessed='keep', inplace=False",
    "FlagSCQC": "self, *, method='mad', thresholds=None, qc_columns=None, batch_column=None, n_mads=4, directions=None, log_columns=None, min_cells=3, missing='error', review_metrics=None, overwrite=False, inplace=False",
    "FilterFlaggedCells": "self, *, flag_column='qc_flag', review_column='qc_review', exclude_review=False, sample_column=None, overwrite=False, inplace=False",
    "SummarizeCellRetention": "self, *, sample_column=None",
    "AnnotateCellsManual": "self, *, groupby, mapping, column, evidence=None, unmapped='uncertain', uncertain_label='Uncertain', overwrite=True, inplace=False",
    "SummarizeCelltypeQC": "self, *, sample_column, cell_type_column, qc_flag_column='qc_flag', qc_review_column='qc_review', qc_missing_column='qc_missing', doublet_column='scrublet_class', missing='error'",
    "CheckScInput": "self, *, source=None, sample_column=None, library_column=None, gene_symbol_column=None, species=None, cell_calling='unknown'",
    "DownsampleCells": "self, *, groupby, target_cells=None, fraction=None, balance_samples=False, sample_column=None, random_seed=42, rng='numpy'",
    "BuildTrajectoryInput": "self, *, source, groupby, min_cells_expressed=20, min_mean_counts=0.1",
    "PrepareTrajectoryInput": "self, *, source, groupby, target_cells=None, fraction=None, balance_samples=False, sample_column=None, random_seed=42, min_cells_expressed=20, min_mean_counts=0.1, rng='numpy'",
    "RunPAGA": "self, *, groupby, neighbors_key, key_added='trajectory_paga', inplace=False",
    "RunDPT": "self, *, root_cell, neighbors_key, n_components=10, n_dcs=10, random_seed=42, key_added='trajectory_dpt', inplace=False",
    "SelectPseudotimeCompositionBins": "self, *, pseudotime_column, groupby, sample_column=None, bin_candidates=None, min_cells_candidates=None, max_bins=40, auto_merge=True, group_order=None",
    "ComparePseudotimeCompositionBinSensitivity": "self, *, pseudotime_column, groupby, sample_column=None, bin_candidates=None, min_cells_values=(10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40), max_bins=40, auto_merge=True, group_order=None",
    "ApplyPseudotimeCompositionBins": "self, *, binning, pseudotime_column, groupby, sample_column=None, group_order=None",
    "CalculateGeneScoreCorrelation": "self, gene_vec1, gene_vec2, *, score_names=('score1', 'score2'), source='X', groupby=None, sample_column=None, correlation_method='spearman', max_rank=1500, facet_column=None",
    "History": "self",
    "MethodsText": "self",
    "NormalizeData": "self, *, source, target_sum=10000.0, layer='lognorm', set_x=False, flavor='scanpy', overwrite=False, inplace=False",
    "MarkLowExpression": "self, *, source, min_cells=3, min_counts=0, key_added='low_expression', overwrite=False, inplace=False",
    "FindVariableFeatures": "self, *, source, flavor, n_top_genes, batch_column=None, n_bins=20, span=0.3, batch_combine='scanpy', overwrite=False, inplace=False",
    "ScaleData": "self, *, source, layer='scaled', zero_center=True, max_value=None, mask_var=None, allow_dense=False, max_dense_bytes=1000000000, flavor='scanpy', vars_to_regress=None, overwrite=False, inplace=False",
    "AddModuleScore": "self, *, source, features, pool=None, n_bins=24, n_ctrl=100, random_seed=1, split_column=None, overwrite=False, inplace=False",
    "FindNeighborsSNN": "self, *, reduction, n_dims=None, k_param=20, prune_snn=1 / 15, key_added='snn', overwrite=False, inplace=False",
    "FindClustersSNN": "self, *, graph_key='snn', resolutions=0.8, algorithm=1, modularity_function=1, n_start=10, n_iter=10, random_seed=0, group_singletons=True, cluster_prefix=None, overwrite=False, inplace=False",
    "CellCycleScoring": "self, *, source, species=DEFAULT_SPECIES, s_genes=None, g2m_genes=None, n_ctrl=None, n_bins=24, random_seed=1, split_column=None, overwrite=False, inplace=False",
    "RunPCA": "self, *, source, n_comps=30, mask_var=None, key_added='pca', random_seed=0, overwrite=False, inplace=False",
    "FindNeighbors": "self, *, reduction, n_neighbors=15, n_pcs=None, key_added='neighbors', random_seed=0, overwrite=False, inplace=False",
    "RunUMAP": "self, *, neighbors_key, key_added='umap', min_dist=0.5, spread=1.0, n_components=2, random_seed=0, overwrite=False, inplace=False",
    "FindAllMarkers": "self, *, source, groupby, method='seurat', features=None, groups=None, logfc_threshold=0.1, min_pct=None, min_diff_pct=None, only_pos=None, max_cells_per_ident=None, random_seed=None, min_cells_group=3, return_thresh=None, pseudocount=None, base=None, test=None, adjusted_p_value_cutoff=None, final_min_log2_fc=None, final_min_pct_in_group=None, final_min_pct_difference=None, exclude_qc_genes=None, exclude_ensembl=None, top_n=None, sample_column=None, gene_symbol_column=None",
    "RunNicheNet": "self, *, source, groupby, receiver, condition_column, condition_oi, condition_reference, sender='all', species=DEFAULT_SPECIES, prior=None, cache_dir=None, expression_pct=0.1, log2_fc_cutoff=0.25, regulation='DE', filter_top_ligands=True, top_n_ligands=30, top_n_targets=200, cutoff_visualization=0.33"
  },
  "props": [
    "adata",
    "features",
    "idents",
    "meta",
    "metadata"
  ]
}
```

### `sc_trajectory.py`

源码：[sc_trajectory.py](../sctidy/sc_trajectory.py)；包内模块。

```python
run_paga(data, *, groupby, neighbors_key, key_added='trajectory_paga', inplace=False)
run_dpt(data, *, root_cell, neighbors_key, n_components=10, n_dcs=10, random_seed=42, key_added='trajectory_dpt', inplace=False)
```

### `sc_trajectory_input.py`

源码：[sc_trajectory_input.py](../sctidy/sc_trajectory_input.py)；包内模块。

```python
downsample_cells(data, *, groupby, target_cells=None, fraction=None, balance_samples=False, sample_column=None, random_seed=42, rng='numpy')
build_trajectory_input(data, *, source, groupby, min_cells_expressed=20, min_mean_counts=0.1)
prepare_trajectory_input(data, *, source, groupby, target_cells=None, fraction=None, balance_samples=False, sample_column=None, random_seed=42, min_cells_expressed=20, min_mean_counts=0.1, rng='numpy')
```

### `sc_workflow.py`

源码：[sc_workflow.py](../sctidy/sc_workflow.py)；包内模块。

```python
run_sample_integration(data, *, source, batch_column='sample_id', run_doublet_detection=False, min_cells_for_doublet=100, scdblfinder_arguments=None, mitochondrial_pattern='^MT-', variable_feature_count=2000, exclude_genes=None, run_cell_cycle=False, s_genes=None, g2m_genes=None, regress_variables=('pct_mt',), harmony_lambda=1.0, random_seed=42, max_dense_bytes=1000000000, overwrite=False, inplace=False)
run_seurat_clustering(data, *, reduction='pca_harmony', dims=30, resolutions=None, resolution_start=0.1, resolution_end=0.9, resolution_step=0.1, random_seed=42, cluster_prefix=None, default_resolution=None, umap_min_dist=0.3, overwrite=False, inplace=False)
```

### `scanpy_workflow.py`

源码：[scanpy_workflow.py](../sctidy/scanpy_workflow.py)；包内模块。

```python
calculate_scanpy_qc(data, *, source, qc_vars=None, percent_top=None, overwrite=False, inplace=False)
normalize_log1p(data, *, source, target_sum=10000.0, layer='lognorm', set_x=False, flavor='scanpy', overwrite=False, inplace=False)
mark_low_expression(data, *, source, min_cells=3, min_counts=0, key_added='low_expression', overwrite=False, inplace=False)
scale_data(data, *, source, layer='scaled', zero_center=True, max_value=None, mask_var=None, allow_dense=False, max_dense_bytes=1000000000, flavor='scanpy', vars_to_regress=None, overwrite=False, inplace=False)
select_highly_variable(data, *, source, flavor, n_top_genes, batch_column=None, n_bins=20, span=0.3, batch_combine='scanpy', overwrite=False, inplace=False)
```

### `single_cell.py`

源码：[single_cell.py](../sctidy/single_cell.py)；包内模块。

```python
get_metadata(adata, *, columns=None)
get_features(adata, *, columns=None)
get_embedding(adata, key)
get_expression(adata, *, source, obs_ids=None, feature_ids=None, order='original', copy=True)
fetch_data(adata, *, obs_columns=None, feature_ids=None, source=None, embeddings=None, max_values=1000000, format='pandas')
subset(adata, *, obs_ids=None, feature_ids=None)
set_metadata(adata, table, *, columns=None, id_column='obs_id', overwrite=False, allow_partial=False, inplace=False)
map_annotations(adata, *, groupby, mapping, column, overwrite=False, unmapped='error', inplace=False)
transfer_annotations(parent, child, *, columns, overwrite=False, inplace=False)
```

类（非顶层函数）：`Expression`

```text
{
  "kind": "NamedTuple",
  "fields": {
    "matrix": "Any",
    "obs_ids": "pd.Index",
    "feature_ids": "pd.Index"
  }
}
```

### `spatial_analysis.py`

源码：[spatial_analysis.py](../sctidy/spatial_analysis.py)；包内模块。

```python
build_spatial_neighbors(data, *, coordinate_key, library_column, key_added, units, k=None, radius=None, overwrite=False, inplace=False)
spatial_autocorrelation(data, *, source, graph_key, library_column, features, n_permutations, random_seed)
summarize_spatial_neighborhoods(data, *, graph_key, library_column, annotation_column)
```

### `spatial_banksy.py`

源码：[spatial_banksy.py](../sctidy/spatial_banksy.py)；包内模块。

```python
build_banksy_matrix(data, *, source, coordinate_key, lambda_value, n_neighbors=15, nbr_weight_decay='scaled_gaussian', max_m=1)
```

### `spatial_deconvolution.py`

源码：[spatial_deconvolution.py](../sctidy/spatial_deconvolution.py)；包内模块。

```python
run_rctd(reference, spatial, *, cell_type_column, reference_source, spatial_source, coordinate_key, library_column, library, units, mode='full', genes=None, gene_cutoff=0.000125, fc_cutoff=0.5, gene_cutoff_reg=0.0002, fc_cutoff_reg=0.75, random_seed=0, max_dense_bytes=800000000, max_multi_types=4, confidence_threshold=5.0, doublet_threshold=20.0, cell_type_classes=None, return_type='rctd', metadata_prefix='RCTD_', overwrite=True, inplace=False)
run_rctd_list(reference, *, cell_type_column, reference_source, spatial_objects, spatial_source, coordinate_key, library_column, units, libraries=None, genes=None, random_seed=42, **kwargs)
```

### `spatial_fastq.py`

源码：[spatial_fastq.py](../sctidy/spatial_fastq.py)；包内模块。

```python
plan_visium_workflow(sample_id, fastq_dir, output_dir, *, transcriptome, slide, area, image, spaceranger='spaceranger', n_jobs=None, memory_gb=None, total_memory_gb=None, slidefile=None)
plan_visium_hd_workflow(sample_id, fastq_dir, output_dir, *, transcriptome, slide, area, image, probe_set, cytaimage, bin_size, spaceranger='spaceranger', n_jobs=None, memory_gb=None, total_memory_gb=None, slidefile=None)
import_visium_result(outs_dir, *, sample_id, matrix_file, **kwargs)
import_visium_hd_result(outs_dir, *, sample_id, bin_size, matrix_file, **kwargs)
execute_visium_workflow(plan, *, platform, run=False, matrix_file=None, positions_file=None, load_images=True)
run_visium_workflow(*args, run=False, matrix_file=None, positions_file=None, load_images=True, **kwargs)
run_visium_hd_workflow(*args, run=False, matrix_file=None, positions_file=None, load_images=True, **kwargs)
plan_stereoseq_workflow(sample_id, output_dir, *, saw, chip_sn, chip_mask, fastq_r1, fastq_r2, kit_version, sequencing_type, organism, tissue, reference, n_jobs=None, memory_gb=None, total_memory_gb=None, rrna_remove=False, uniquely_mapped_only=False, no_bam=False, image=None, skip_cellbin=True, create_gem=False, read_matrix='tissue', bin_size=1)
execute_stereoseq_workflow(plan, *, run=False, return_result=False)
run_stereoseq_workflow(*args, run=False, return_result=False, **kwargs)
import_stereoseq_result(path, *, sample_id, bin_size, **kwargs)
```

### `spatial_io.py`

源码：[spatial_io.py](../sctidy/spatial_io.py)；包内模块。

```python
read_visium(path, *, sample_id, library_id=None, tissue_only=False, matrix_file=None, positions_file=None, load_images=False, image_resolution='hires')
read_visium_list(paths, *, species=DEFAULT_SPECIES, matrix_file=None, tissue_only=True, sample_column='sample', add_qc_metrics=True, load_images=False, image_resolution='hires')
read_visium_hd(path, *, sample_id, bin_size=None, library_id=None, tissue_only=False, matrix_file=None, positions_file=None, load_images=False, image_resolution='hires')
read_stereoseq(path, *, sample_id, bin_size, library_id=None, lattice_pitch=None, lattice_pitch_unit=None, origin='unknown', y_direction='unknown')
```

### `spatial_neighborhood_statistics.py`

源码：[spatial_neighborhood_statistics.py](../sctidy/spatial_neighborhood_statistics.py)；包内模块。

```python
spatial_neighborhood_enrichment(data, *, graph_key, library_column, annotation_column, n_permutations, random_seed, exchangeability_strata=None, type_pairs=None, missing='fixed', max_working_bytes=268435456)
compare_spatial_neighborhoods(library_statistics, *, libraries, patient_column, sample_column, condition_column, reference, contrast, design, library_replicates='error', categorical_covariates=None, numeric_covariates=None, alpha=0.05)
```

### `spatial_niche.py`

源码：[spatial_niche.py](../sctidy/spatial_niche.py)；包内模块。

```python
build_niche_assay(data, *, coordinate_key, groupby, library_column=None, n_neighbors=20, n_niches=4, n_start=30, max_iter=10, random_seed=1, key_added='niches', overwrite=False, inplace=False)
```

### `spatial_sct.py`

源码：[spatial_sct.py](../sctidy/spatial_sct.py)；包内模块。

```python
sctransform_glmgampoi(adata, *, source, library_column, predictors, covariates, random_seed, min_cells=5, n_cells=None, n_genes=2000, theta_regularization='od_factor', bw_adjust=3, min_variance='umi_median', res_clip_range=None, scale_factor=None, nonreg_predictors=(), do_regularize=True, exclude_poisson=True, residual_type='pearson', return_corrected_umi=True, as_is=False, do_round=True, do_pos=True, gmean_eps=1, use_geometric_mean=True, use_geometric_mean_offset=False, fix_intercept=False, fix_slope=False, batch_column=None, max_dense_bytes=4294967296)
sctransform_v2(adata, *, source, library_column, covariates, random_seed, min_cells=5, sctransform_version='0.4.3', n_cells=2000, n_genes=2000, theta_regularization='od_factor', bw_adjust=3, min_variance='umi_median', res_clip_range=None, scale_factor=None, nonreg_predictors=(), do_regularize=True, exclude_poisson=True, residual_type='pearson', return_corrected_umi=True, as_is=False, do_round=True, do_pos=True, gmean_eps=1, use_geometric_mean=True, use_geometric_mean_offset=False, fix_intercept=False, fix_slope=False, batch_column=None, max_dense_bytes=4294967296)
sctransform_glmgampoi_offset(adata, *, source, library_column, covariates, random_seed, min_cells=5, n_cells=None, n_genes=2000, theta_regularization='od_factor', bw_adjust=3, min_variance='umi_median', res_clip_range=None, scale_factor=None, nonreg_predictors=(), do_regularize=True, exclude_poisson=True, residual_type='pearson', return_corrected_umi=True, as_is=False, do_round=True, do_pos=True, gmean_eps=1, use_geometric_mean=True, use_geometric_mean_offset=False, fix_intercept=False, fix_slope=False, batch_column=None, max_dense_bytes=4294967296)
sctransform_nb_offset(adata, *, source, library_column, covariates, random_seed, min_cells=5)
sctransform_nb(adata, *, source, library_column, covariates, random_seed, min_cells=5)
sctransform_nb_theta_given(adata, *, source, library_column, predictors, covariates, random_seed, theta_given, min_cells=5, n_cells=None, n_genes=2000, theta_regularization='od_factor', bw_adjust=3, min_variance='umi_median', res_clip_range=None, scale_factor=None, nonreg_predictors=(), do_regularize=True, exclude_poisson=True, residual_type='pearson', return_corrected_umi=True, as_is=False, do_round=True, do_pos=True, gmean_eps=1, use_geometric_mean=True, use_geometric_mean_offset=False, fix_intercept=False, fix_slope=False, batch_column=None, max_dense_bytes=4294967296)
```

### `spatial_variable_features.py`

源码：[spatial_variable_features.py](../sctidy/spatial_variable_features.py)；包内模块。

```python
find_spatially_variable_features(data, *, source, features, coordinate_key, library_column, library, units, r_metric=5.0, n_features=2000, max_pairs=2000000)
```

### `starsolo_workflow.py`

源码：[starsolo_workflow.py](../sctidy/starsolo_workflow.py)；包内模块。

```python
plan_starsolo_workflow(sample_id, fastq_dir, genome_dir, whitelist, output_dir, *, chemistry=None, strand='Forward', star='STAR', samtools='samtools', n_jobs=None, memory_gb=None, bam_sort_memory_gb=None, total_memory_gb=None)
run_starsolo(sample_id, fastq_dir, genome_dir, whitelist, output_dir, *, chemistry=None, strand='Forward', star='STAR', samtools='samtools', n_jobs=None, memory_gb=None, bam_sort_memory_gb=None, total_memory_gb=None, run=False)
read_starsolo_velocity(run_dir, *, sample_id, output_h5ad=None, overwrite=False)
```

### `tidy_table.py`

源码：[tidy_table.py](../sctidy/tidy_table.py)；包内模块。

无公开顶层函数定义。

### `timecourse_analysis.py`

源码：[timecourse_analysis.py](../sctidy/timecourse_analysis.py)；包内模块。

```python
run_mfuzz(expression, *, n_clusters, m=None, min_membership=0.6, min_std=0.0, random_seed=123, error=1e-05, max_iter=1000, memory_budget_mb=512)
calculate_fpc(membership)
```

### `timecourse_plotting.py`

源码：[timecourse_plotting.py](../sctidy/timecourse_plotting.py)；包内模块。

```python
plot_mfuzz_clusters(result, *, facet_n_columns=5, colors=('#1ABC9C', '#457B9D', '#FCD581', '#E63946'), line_width=0.5)
plot_mfuzz_fpc(expression, *, max_cluster_count, m=None, min_std=0.0, random_seed=123)
```

### `trajectory_differential_expression.py`

源码：[trajectory_differential_expression.py](../sctidy/trajectory_differential_expression.py)；包内模块。

```python
run_trajectory_de(adata, *, trajectory_column, counts_source, data_source, latent_columns=None, cells=None, features=None, log2_fc_cutoff=0.0, quantile_breaks=(1 / 3, 2 / 3), min_pct=0.1, min_count=10, pseudocount=1.0, complete_results=False)
```

### `trajectory_sample_statistics.py`

源码：[trajectory_sample_statistics.py](../sctidy/trajectory_sample_statistics.py)；包内模块。

```python
trajectory_sample_statistics(data, metadata=None, *, source, response_scale, pseudotime_column, donor_column, sample_column, features=None, numeric_covariates=(), categorical_covariates=(), branch_column=None, branches=None, group_column=None, group_value=None, spline_df=3, min_donors=6, min_cells=20, min_cells_per_donor=5, exploratory=False, max_dense_bytes=67108864)
```

### `ucell_scoring.py`

源码：[ucell_scoring.py](../sctidy/ucell_scoring.py)；包内模块。

```python
add_ucell_score(data, *, signatures, source='X', max_rank=1500, ties_method='average', missing_genes='impute', chunk_size=500, w_neg=1.0, suffix='_UCell', n_jobs=1, overwrite=True, inplace=False, store_ranks=False, ranks=None)
score_ucell_bulk(expression, *, signatures, gene_column=None, sample_metadata=None, sample_column='sample_id', groupby='groups_', max_rank=1500, ties_method='average', missing_genes='impute', chunk_size=500, w_neg=1.0, suffix='_UCell', n_jobs=1, store_ranks=False, ranks=None, overwrite=True)
```

### `velocity_analysis.py`

源码：[velocity_analysis.py](../sctidy/velocity_analysis.py)；包内模块。

```python
run_velocity(data, *, method='scvelo', n_jobs=1, random_seed=42, min_shared_counts=20, n_top_genes=2000, n_pcs=30, n_neighbors=30, dynamical=False, counts_source='layer:counts', overwrite=False, inplace=False)
prepare_velocity_input(data, velocity_data, *, source, spliced_source, unspliced_source, obs_ids=None, feature_ids=None, barcode_map=None, cell_policy='exact', gene_policy='exact', overwrite=False, inplace=False)
plot_rna_velocity(data, *, color, plot='stream', reduction='umap', smooth=0.8, min_mass=1.0)
plot_velocity_result(data, *, method, annotation_column, smooth=0.8, min_mass=1.0, time_cmap='coolwarm')
run_velocity_batch(datasets, *, method='scvelo', annotation_column=None, n_jobs=1, random_seed=42, min_shared_counts=20, n_top_genes=2000, n_pcs=30, n_neighbors=30, dynamical=False, counts_source='layer:counts', overwrite=False, output_h5ad=None)
```

### `verbs.py`

源码：[verbs.py](../sctidy/verbs.py)；包内模块。

```python
col_contains(*patterns, ignore_case=True)
col_starts_with(*prefixes, ignore_case=True)
col_ends_with(*suffixes, ignore_case=True)
col_matches(*patterns, ignore_case=True)
everything()
row_contains(x, /, *patterns, ignore_case=True)
row_starts_with(x, /, *prefixes, ignore_case=True)
row_ends_with(x, /, *suffixes, ignore_case=True)
row_matches(x, /, *patterns, ignore_case=True)
desc(key, /)
case_when(*cases, default=None)
recode(x, /, mapping, *, unmatched='keep', check_keys=True)
coalesce(*values)
str_c(*values, sep='')
lit(value)
n()
filter(data, /, *conditions, drop_levels=False, inplace=False)
arrange(data, /, *keys, na_position='last', inplace=False)
select(data, /, *columns, drop=None, inplace=False)
select_features(data, /, *columns, drop=None, inplace=False)
mutate(data, /, *, by=None, inplace=False, **columns)
subset(data, /, cells=None, features=None, *, drop_levels=False, inplace=False)
fetch(data, /, *variables, source=None, layer=None, max_values=1000000)
count(data, /, *columns, prop=False, sort=False, name='n', drop_unused=True)
group_by(data, /, *columns, drop_unused=True)
summarise(data, /, *, by=None, **aggregations)
slice_head(data, /, n=None, *, prop=None, by=None, order_by=None, inplace=False)
slice_sample(data, /, n=None, *, prop=None, by=None, replace=False, random_seed=0, inplace=False)
distinct(data, /, *columns, keep='first', inplace=False)
rename(data, /, mapping, *, inplace=False)
set_group_order(data, /, column, order, *, drop_unlisted=False, inplace=False)
join(data, y, /, by, *, how='left', relationship='many-to-one', suffix=None, inplace=False)
separate(data, /, column, into, *, sep='_', too_few='error', too_many='error', remove=True, inplace=False)
unite(data, /, column, *columns, sep='_', remove=True, skip_na=False, inplace=False)
bind_rows(*tables, id_column=None, ignore_index=False)
pivot_longer(data, /, *columns, names_to='name', values_to='value', index_to=None, drop_na=False)
pivot_wider(data, /, names_from, values_from, *, id_columns=None, values_fill=None, names_sep='_')
```

类（非顶层函数）：`Selector`

```text
{
  "kind": "class",
  "constructor": "self, kind, patterns=(), ignore_case=True",
  "methods": {
    "resolve": "self, columns"
  },
  "props": []
}
```

类（非顶层函数）：`GroupedFrame`

```text
{
  "kind": "class",
  "constructor": "self, frame, columns, drop_unused=True",
  "methods": {
    "summarise": "self, /, **aggregations",
    "count": "self, *, prop=False, sort=False, name='n'",
    "ungroup": "self"
  },
  "props": [
    "data",
    "groups"
  ]
}
```

### `visualization.py`

源码：[visualization.py](../sctidy/visualization.py)；包内模块。

```python
summarize_expression(adata, *, source, features, groupby, groups=None, expression_threshold=0.0, missing_groups='error', statistics=None, sample_column=None, nonzero_only=False)
plot_embedding(adata, *, reduction, color=None, components=(0, 1), palette=None, na_color='#bdbdbd', point_size=8.0, alpha=0.8, ax=None)
plot_feature(adata, *, reduction, source, feature, components=(0, 1), cmap='viridis', na_color='#bdbdbd', point_size=8.0, alpha=0.8, ax=None, feature_label=None)
plot_expression_summary(summary, *, feature, groupby=None)
plot_composition(summary, *, sample_order=None, group_order=None, color_values=None, title=None, legend_position='right')
```

