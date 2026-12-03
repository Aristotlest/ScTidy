"""Root-only AST inventory; no scientific imports or recursive source discovery.

No arguments retains the historical module-keyed JSON stdout contract. Markdown
and the JSON manifest are generated from the same AST scan, never from imports.
"""
import argparse
import ast
import json
import os
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / 'sctidy'
PACKAGE_PREFIX = 'sctidy.'
R_ROOT_ENV = 'SCTIDY_R_SCRIPTS_DIR'

# Documentation mappings, NOT claims of numerical or full R parameter parity.
# Plot entries map each R plotting script to its native plotting module; remaining entries identify
# the related native module, with scientific differences called out below.
R_MODULES = {
    'add_enrichment_gene_symbols': ('overrepresentation',),
    'add_ucell_score': ('ucell_scoring',),
    'aggregate_seurat_pseudobulk': ('sample_analysis',),
    'analyze_pyscenic_conditions': ('sc_regulon_conditions',),
    'analyze_pyscenic_modules': ('sc_regulon_specificity',),
    'analyze_pyscenic_pseudotime': ('sc_regulon_pseudotime',),
    'annotate_pyscenic_regulons': ('sc_regulon_annotation',),
    'annotate_clusters': ('sc_annotation',),
    'as_expression_matrix': ('bulk_limma',),
    'build_trajectory_input_from_seurat': ('sc_trajectory_input',),
    'calculate_seurat_gene_score_correlation': ('gene_score_correlation',),
    'compare_monocle2_groups': ('monocle2_differential', 'monocle2_beam', 'monocle2_volcano_plotting'),
    'convert_gene_ids_to_symbol': ('gene_annotation_db',),
    'export_seurat_for_cellphonedb': ('sc_cellphonedb',),
    'find_10x_sample_paths': ('object_io',),
    'load_10x_samples': ('object_io',),
    'subtract_cells_from_sample_list': ('sc_sample_split',),
    'find_all_cluster_markers': ('sc_markers',),
    'integrate_pyscenic_evidence': ('sc_regulon_evidence',),
    'load_rdata': ('r_object_bridge', 'object_io'),
    'load_visium_spatial': ('spatial_io',),
    'load_scripts_to_env': (),
    'map_seurat_subcluster_annotations': ('sc_annotation_transfer',),
    'plot_expression_violin': ('expression_violin',),
    'plot_monocle2_gene_trends': ('monocle2_plotting',),
    'plot_preranked_gsea_gene': ('gsea_plotting',),
    'plot_pyscenic_auc_ggplot': ('sc_regulon_auc_plotting',),
    'plot_pyscenic_modules_ggplot': ('sc_regulon_module_plotting',),
    'plot_pyscenic_sample_diagnostics': ('sc_regulon_plotting',),
    'plot_cell_type_percentage': ('sc_composition_plotting',),
    'plot_cellchat_communication_dotplot': ('sc_cellchat_plotting',),
    'plot_clustree_overlay': ('sc_clustree_plotting',),
    'plot_dotplot': ('sc_dotplot',),
    'plot_spatial': ('sc_spatial_plotting',),
    'plot_umap': ('sc_embedding_plotting',),
    'read_pyscenic_regulon_activity': ('sc_regulon_io', 'sc_aucell_thresholds', 'sc_regulon_group_plotting'),
    'remove_ambient_rna_soupx': ('sc_ambient_rna',),
    'rerun_seurat_umap': ('dimensionality',),
    'run_bulk_deseq2': ('bulk_deseq2',),
    'run_bulk_limma': ('bulk_limma',),
    'run_cellchat': ('sc_cellchat',),
    'run_gsva': ('gsva_analysis',),
    'run_monocle_trajectory': ('monocle2_trajectory', 'monocle3_trajectory', 'monocle_trajectory_plotting'),
    'run_overrepresentation_analysis': ('overrepresentation',),
    'run_preranked_gsea': ('preranked_gsea', 'fgsea_gsea'),
    'run_rctd': ('spatial_deconvolution',),
    'run_seurat_clustering': ('sc_workflow', 'sc_clustering', 'sc_snn_clustering'),
    'run_seurat_integration': ('sc_workflow', 'sc_integration', 'sc_cell_cycle'),
    'run_seurat_label_transfer': ('sc_anchor_transfer', 'sc_label_prediction'),
    'run_qc_report': ('sc_qc', 'sc_qc_flags', 'sc_qc_filter', 'sc_qc_plotting'),
    'run_seurat_subcluster_workflow': ('sc_subcluster',),
    'run_singler_annotation': ('sc_singler',),
    'select_monocle2_composition_bins': ('sc_pseudotime_composition',),
    'run_spatial_sctransform': ('sc_sctransform',),
    'select_pyscenic_elastic_net': ('sc_regulon_elastic_net',),
    'set_seurat_group_order': ('verbs',),
    'split_seurat_by_ident': ('sc_sample_split',),
    'write_pyscenic_loom': (),
}
# R files with nothing to port (see R_NOTES): R infrastructure, a Seurat->h5ad
# export bridge, the dropped loom writer and the dropped loom AUC reader. Listed
# modules stay linked for context.
NOT_APPLICABLE = {'load_scripts_to_env', 'export_seurat_for_cellphonedb', 'write_pyscenic_loom',
                  'read_pyscenic_regulon_activity'}
R_NOTES = {
    'run_singler_annotation': "sc_singler.run_singler 在 dense log-expression 上复刻 SingleR 2.16.0 SingleR(test, ref, labels, de.method='classic', de.n, quantile, fine.tune, tune.thresh, prune, clusters)；R oracle（tests/test_singler_r_oracle.py，固定种子合成数据 13 例：默认、de_n、no_fine_tune、字符/因子 clusters、并列、多轮 fine-tune、quantile 0/1、缺失标签与基因顺序、de_n=0、单标签、dgCMatrix 稀疏输入）下每标签对 marker 数、labels/pruned_labels/cluster 名逐字一致，dense scores 与 delta_next 逐位一致，稀疏输入绝对误差 ≤1e-13。未移植：de.method 'wilcox'/'t'、aggr.ref、restrict（features）显式 NotImplementedError；不写 Seurat 对象或文件；R 脚本的绘图/保存步骤未组合。",
    'load_visium_spatial': 'spatial_io.read_visium_list 对应 R load_visium_spatial：每目录以 read_visium 独立读取（保留各自坐标与图像），样品 ID 取自 mapping 名或目录 basename、要求唯一非空且不含冒号；tissue_only 对应 filter.matrix，add_qc_metrics 调 sc_qc.add_qc_metrics 添加 pct_mt/pct_hb/pct_rb，sample_column 写入样品 ID，返回 {sample_id: AnnData} named list，不合并、不归一化；matrix_file/load_images/image_resolution 为显式参数而非 R 的 filename/assay。tests/test_spatial_io.py 覆盖命名、QC、tissue_only 与报错分支；未与真实 Space Ranger 输出逐值对拍，不宣称与 Seurat 对象等价。',
    'compare_monocle2_groups': 'compare_monocle2_groups/compare_monocle2_states（新增）/identify_monocle2_branch_genes/prepare_monocle2_branch_volcano/add_monocle2_custom_group 与 R（source 未修改原脚本，monocle 2.34.0/VGAM 1.1.14，仅会话内 igraph nei→.nei 适配）对拍：groups 3 例、states 2 例、branch 2 例在 diff_test_helper epsilon=1e-12 下 p/q abs 2e-7+rel 1e-7（实测 ≤3.6e-12）、均值/FC rel 1e-12，字符串/顺序/NA/逻辑及 FAIL→p=q=1 一致；源默认 epsilon=0.1 仅记录差距（q ≤0.046，非逐值等价）；volcano 图层数据 3 例、custom group 2 例、31 个错误分支一致；未复现 cds_subset S4（以 subset_cell_ids 代替）、gene_short_name、verbose/多核及 ggrepel 像素。',
    'select_pyscenic_elastic_net': "sc_regulon_elastic_net.select_pyscenic_elastic_net(backend='glmnet') 复刻 R cv.glmnet one-vs-rest（_glmnet_binomial 路径驱动 + clean-room _glmnet_irls IRLS-WLS 求解器，当前参考 glmnet 5.2 / R 4.6.2，仅作黑盒 oracle，fixture 数值与早先 glmnet 4.1.10 版逐字节相同；R set.seed 流移植使样本折号逐位一致；lambda 相对误差 ≤1.6e-15，入选/方向/频率一致）；默认 backend='sklearn' 为 saga 近似，不等价。",
    'run_seurat_subcluster_workflow': "sc_subcluster.rerun_subclustering(hvg_flavor='seurat_v3') 对 Seurat 5.4.0 FindVariableFeatures(vst) 对拍（统计量相对误差 ≤5e-14，top-200 集合一致，近并列可换序）；默认 hvg_flavor='seurat' 为 dispersion 法，非 vst；其余步骤为文档对应。",
    'run_overrepresentation_analysis': 'overrepresentation.run_overrepresentation_analysis 复刻 clusterProfiler 4.22 enrichGO/enrichKEGG（enrichit 0.2.7 ora_gson + get_enriched：Count>0 家族、逐行 q 过滤、oddsRatio/SetSize/DESize/UniverseSize）；10 组合成 fixture 对拍（R 4.6.2，OrgDb 3.24.6，GO.db 3.24.0，GOSemSim 2.40；p/p.adjust/qvalue rtol 1e-10，字符串与顺序一致）；KEGG 用冻结下载，category 用 4.14.6 冻结表，不宣称 live 数据库一致。',
    'annotate_pyscenic_regulons': 'sc_regulon_annotation.annotate_pyscenic_regulons_go_kegg 复刻 R enrichGO(keyType SYMBOL/ENSEMBL/ENTREZID, readable)/bitr+enrichKEGG、top_n 与 summary pivot（clusterProfiler 4.22/enrichit 0.2.7：非 ENTREZID 键先映射 Entrez，全映射走 Entrez 递归+setReadable，部分未映射走 hybrid 键空间）；GO 用 OrgDb 3.24.6/GO.db 3.24.0 快照及同版本键表，6 组 R oracle（含 KEGG 冻结下载与 ENSEMBL hybrid）字符串、警告与 full_results 全表一致、数值 rtol 1e-10；@result 不按 cutoff 过滤（默认复刻，apply_cutoffs=True 按 get_enriched 过滤）；KEGG 为 live REST，下载失败报错而非 R 的静默 NULL；annotate_pyscenic_regulons 保留显式 gene_sets/background 本地 ORA。',
    'add_enrichment_gene_symbols': '独立离线 ENTREZID 结果后处理；支持 tuple/list 与 slash 字符串，未映射保留原 ID 并警告，不改变统计推断；同版本 OrgDb 3.24.6 快照下 hsa/mmu R oracle SYMBOL 列逐字一致（含空串、空白、NA、未映射 ID）。',
    'as_expression_matrix': 'bulk_limma.as_expression_matrix 复刻 R 输入校验与 log2(x+1)，返回基因×样本 float DataFrame；gene_column 为 0-based（R 为 1-based），浮点/逻辑型基因 ID 拒绝而非依赖 as.character；R oracle（source 原脚本）相对误差 ≤4e-16。',
    'convert_gene_ids_to_symbol': 'gene_annotation_db.convert_gene_ids_to_symbol 单一入口：DataFrame（bulk）返回 {bulk_data, mapping}；AnnData/ScTidyObject 重命名 feature 轴并返回同类型（raw 独立保留、显式 uns 引用策略），边界见 GENE_ID_RENAMING.md；DataFrame 路径在同版本 OrgDb 3.24.6 快照下与 R convert_gene_ids_to_symbol 对拍 7 例（auto/SYMBOL/ENTREZID/ENSEMBL、hsa/mmu，含 ambiguous/unmapped/unrecognized、版本号、duplicate_symbol 与 collision 报错一致）；Seurat 对象重命名不在 oracle 内。',
    'write_pyscenic_loom': '不适用：ScTidy 存储统一为 h5ad，loom 已整体放弃；原 sc_regulon_loom.write_pyscenic_loom 已删除，无替代 writer。pySCENIC GRN/AUCell 在进程内直接消费 DataFrame（sc_regulon_inference.run_pyscenic_grn/run_pyscenic_aucell）。',
    'export_seurat_for_cellphonedb': '不适用（非 gap）：R 脚本是 Seurat→h5ad 的 R→Python 桥接导出器；ScTidy 直接从 AnnData 在进程内运行 CellPhoneDB（sc_cellphonedb.run_cellphonedb_statistical），无需导出步骤。',
    'analyze_pyscenic_pseudotime': 'R 对应函数为 sc_regulon_pseudotime.analyze_pyscenic_pseudotime_r：与 R 原脚本对拍 4 组参数（tests/test_regulon_pseudotime_r_oracle.py：细胞级 Spearman rho/p、全局 BH FDR、dynamic、support、排除原因、自适应 bin 汇总/分样本 profile、轨迹 HC module/row order；rho/FDR/profile rtol 1e-10，p rtol 1e-8）。同模块 analyze_pyscenic_pseudotime/summarize_pyscenic_pseudotime 为 Python 自有的样本覆盖设计，不是 R 移植；原生接口为 exact barcode 策略。',
    'select_monocle2_composition_bins': 'sc_pseudotime_composition.select_pseudotime_composition_bins 与 R（sys.source run_monocle_trajectory.R）对拍 3 例（合并网格、不合并、默认网格；并列 pseudotime、排除 NA/空类型/NaN）：选择状态、k/m、段数、score（相对 1e-10）、候选表、bin/composition/cell_groups/sample_support 一致，比例相对误差 ≤1e-15。',
    'annotate_clusters': 'sc_annotation.annotate_clusters 与 R 原脚本对拍：字符/因子聚类 × 4 种映射（original/固定 unmatched/unassigned 键）及整数/浮点聚类标签逐字一致（含 NA、空串）。',
    'map_seurat_subcluster_annotations': 'sc_annotation_transfer.transfer_cell_labels(output_column, fallback_column, source_only="ignore") 对应 R 映射：重叠、子集独有细胞忽略、无重叠回退及 NA 子集标签报错与 R 一致；空串子集标签（missing_labels="error"）与 R 一样报错、空白串保留（R oracle 对拍）。',
    'add_ucell_score': 'ucell_scoring.add_ucell_score 基于 vendored pyUCell 0.8.0，已按 R UCell 2.18.0（参考环境；排名/评分代码与 2.15.0 相同）打补丁（零值 tie 块按 frankv 排名 ≤max_rank 时计入、float64 评分）；与 R add_ucell_score.R 对拍 3 例（max_rank 50/120/300，impute/skip，w_neg 1/0.5，含 +/- 与缺失基因）相对误差 ≤1e-12；assay/BiocParallel/force_gc 未实现。',
    'run_gsva': 'gsva_analysis.run_gsva（GSEApy 1.3.2 Rust）配合 bulk_limma.as_expression_matrix 与 R run_gsva.R（GSVA 3.0.0 gsvaParam）对拍 Gaussian（log_transform TRUE/FALSE）与 Poisson，绝对误差 ≤1e-12，尺寸过滤后集合一致；常数行（含全零行）按 R 丢弃并告警；compare_gsva_groups 复刻 compare_gsva_scores（~0+group、makeContrasts、eBayes、topTable sort.by=B 含并列顺序；多组合并方差、单样本组、加权 contrast），与 R 的 logFC/AveExpr/t/P/adj.P/B rtol 1e-10、行序/Direction/Significant 一致；duplicate_genes="first" 复刻 R 保留首行并告警（默认 "error"）；输入行序反转使 GSEApy 并列秩等同 R colRanks(ties.method="last")，Gaussian 核饱和产生的精确并列 ≤1e-12。边界：Poisson 核近似并列（末位差异）无法逐位一致；Python 排除覆盖全部背景基因的集合（GSEApy）；组名须为 ASCII 标识符。',
    'calculate_seurat_gene_score_correlation': 'gene_score_correlation.calculate_gene_score_correlation 与 R 原脚本（UCell 2.18.0）对拍 spearman/pearson：细胞评分、细胞级与样本级 correlation/r²/p、sample_scores 行序与均值一致；样本均值采用 R mean() 算法以保留精确并列。',
    'build_trajectory_input_from_seurat': "sc_trajectory_input.prepare_trajectory_input(rng='r') 移植 R set.seed/sample.int 流、因子水平顺序、每样本种子 seed+i 与单样本回退；与 R 原脚本对拍 5 例（全局、分数+数值标签、按样本平衡、单样本回退、未用因子水平）选中细胞与保留基因完全一致；默认 rng='numpy' 不等价；字符串按码点排序（等同 R C locale）。",
    'split_seurat_by_ident': "sc_sample_split.split_by_ident 复刻 run_qc=FALSE/TRUE 组合（拆分→rename_cells_to_barcode→add_qc_metrics→[filter_qc 每样本 MAD 过滤]→sample→裁剪 metadata），rename_cells_to_barcode/remove_cell_prefix 对应 R 辅助函数；R oracle 对拍样本顺序、细胞名、列与 QC 百分比一致（rtol 1e-14），run_qc=TRUE 三组参数下每样本保留细胞完全一致；R 报告的预览打印/绘图/保存未组合；pct 分母用实际 counts 总数（Seurat 用存储 nCount）；R 显式 prefix 模式多细胞时下标越界，Python 按文档意图实现。",
    'run_qc_report': "sc_qc_filter.preview_qc_mad/filter_qc_mad/run_qc_report（新增）复刻 R preview/filter/report；MAD 引擎为 filter_qc（scuttle isOutlier：median ± nmads×(1.4826×median|x−median|)，严格越界，log10(x+1) 用 C log10，乘法顺序同 R，缺失值剔除，全缺失 batch 剔除而非报错）；R oracle（tests/test_seurat_qc_report_r_oracle.py，source 原脚本，scuttle 1.16.0/Seurat 5.4.0/ggplot2 4.0.1）对拍 4 组 filter、3 组 preview（打印 %.3g 文本 + 全精度阈值）、4 组 report：qc_table/outlier_cells/保留细胞/metric 与 batch 汇总（factor 水平序、字符 C 序）/params 完全一致，浮点 rtol 1e-10，阈值上恰好保留、超 1 ulp 剔除；散点/小提琴/密度图数据与分面布局（PANEL/ROW/COL）一致（pivot 行序为 metric-major，非 R cell-major，绘制无差别），未比较像素/KDE/jitter；18 个 R 报错分支同样报错。R 缺陷：summary_table 的 removed_fraction 恒为 1/total（tibble 内 length(outlier_cells) 指向刚建列），Python 输出 outlier/total；未实现：verbose 打印、output_directory/prefix/save_* 文件输出、非 log 列 Inf（拒绝）、重复 log_columns（拒绝）；R 脚本不计算 mt/ribo 百分比（由 add_qc_metrics 负责，见 split_seurat_by_ident）。",
    'run_bulk_limma': "TPM 路径 run_bulk_limma_expression（经 run_bulk_limma_design）、counts 路径 run_bulk_limma（单一原始 counts 入口，两组即单 contrast）与 R 原脚本对拍（3 组多 contrast 含加权平均；TPM 统计、B、FoldChange、DEGs 与 counts filterByExpr→TMM→voom 统计 rtol 1e-10）；已修正 voom span 默认（R span=0.5, adaptive.span=FALSE）；counts 表保留全部基因（过滤基因 NA），B/FoldChange/DEGs 已补（log2_fc_cutoff/p_value_cutoff/p_value_column；过滤基因这三列为 NA，不标 nonsig；R oracle 对拍 counts 入口的多 contrast 与两组用法）；火山图按 R 复刻（p 下限 double.xmin、简单 ±1 contrast 标题「A vs B」/图例「A-high」，否则 contrast 原文/Positive/Negative contrast，图例计数、副标题、label_log2_fc_up/down 标注基因集合与 R 对拍一致；标签位置 adjustText≠ggrepel 不比较）；组名须为 Python 标识符。",
    'analyze_pyscenic_conditions': 'sc_regulon_conditions.analyze_pyscenic_conditions 与 R 原脚本（source analyze_pyscenic_modules.R 后，原样）对拍 3 组（默认；min_cells=3+模块表+factor 分组；缺设计样本+反向 levels+阈值 2；含 NA AUC、全零 regulon、稀有群、乱序细胞/设计行）：sample_df/response_df/module_summary 行序、字符串、整数、逻辑与 NA 位置一致，浮点 rtol 1e-10，diagnostics/settings 键与覆盖表一致，11 个 stop() 分支同样报错；原生接口为 exact barcode 策略，R 的 barcode 交集与缺失注释剔除不复刻且 ScTidy 不提供（报错），hc_eligible 列名为 hc_tree_eligible。',
    'integrate_pyscenic_evidence': 'sc_regulon_evidence.integrate_pyscenic_evidence 与 R 原脚本（source analyze_pyscenic_modules.R、analyze_pyscenic_pseudotime.R 后，原样）对拍：同一合成数据分别走 R 与原生 modules→select_pyscenic_candidates→analyze_pyscenic_pseudotime_r→integrate 链 6 组（默认；无 pseudotime；hc_min_gap=0.004+三个 require=FALSE+unique_highest/min_rss 候选+某群无有效 pseudotime；legacy celltype 列+负 gap 阈值；cell 模式无样本列；State 作样本列且单样本群被 min_consistency/min_comparable_samples=2 剔除），另把扰动后的 R 表（cell 模式；NA eligible/module/gap/candidate/dynamic、Inf rho）同时喂给两端，15 个 R 报错分支同样报错：integrated_df 行序/键/逻辑含 NA 位置/整数/字符串/追加列名与顺序、tier 子集行序、settings 完全一致，浮点 rtol 1e-10。原生输入为单张 select_pyscenic_candidates 表（hc_eligible 列名为 hc_tree_eligible，hc_candidate=hc_difference_candidate 对应 candidate_exploratory），hc_selection_rank 按 R 定义新增；列名冲突、非字符串键、非布尔旗标等报错而不强制转换。',
    'analyze_pyscenic_modules': "sc_regulon_specificity.analyze_pyscenic_modules(leaf_order='input') 与 R 原脚本对拍（cell/sample 模式、k=2/3/4、11 组 dist×hclust 方法含全零距离并列）：mean/rest/delta/RSS/nearest gap/合格行 z rtol 1e-10，rss_rank/module/row_order/合格性/一致性完全一致；默认 leaf_order='lexical' 对列置换不变（与 R 叶序不同）；不合格 regulon 的 z 为 NaN（R 为 sd:=1 的中心化值）；dist/hclust/cutree 为 R stats 移植（_r_hclust，48 组方法 R oracle 一致）；select_pyscenic_candidates 与 R 原函数对拍（tests/test_regulon_select_r_oracle.py：cell/sample 模式管线，min_consistency NULL/给定，min_comparable_samples 1/2/3，各阈值与 group_specificity，同值并列按 regulon C 序；手工表覆盖阈值边界与 NA；无样本信息时 min_consistency 报错及参数校验报错）：candidate_exploratory=hc_candidate、candidate_rank=hc_selection_rank（含 NA）、候选行序与 settings（attrs['candidate_selection']）完全一致，gap rtol 1e-10；样本支持仅在给定 min_consistency 时要求；hc_main_eligible 与 candidate_main 为 Python 扩展。",
    'plot_cellchat_communication_dotplot': "sc_cellchat_plotting.plot_cellchat_communication_dotplot 对应 R 原脚本（source 未修改）的长表点图：校验列名、丢弃 prob/pval 缺失行并告警、按 source/target 排序生成 \"source → target\" 有序因子、-log10(p) 以 .Machine$double.xmin 为下限并按 max_neg_log10_p 截顶、color_midpoint NULL 取已绘制概率中位数、scale_size_area(max_size=6) 与 scale_fill_gradient2 及 theme_bw 对齐；tests/test_cellchat_dotplot.py 覆核行序、数值、色阶中点与报错分支；未与 R 绘图对象逐层对拍，不宣称像素等价（shape=21 以 shape=\"o\"+黑色描边近似）。",
    'load_rdata': '受限 R 对象导入桥接，不是任意 R workspace 载入。',
    'load_scripts_to_env': '不适用：R 的 sys.source 批量加载脚本到环境属于 R 会话基础设施；Python 用包导入（pip install -e . 后 import 模块），不迁移以避免执行任意目录代码。',
    'run_seurat_label_transfer': 'sc_anchor_transfer 提供 exact 模式 LogNormalize pcaproject/rpca/cca anchors 与元数据写入，R oracle（RANN、精确 SVD）下 anchors 与预测一致；jpca 与 cca 默认 weight 按 Seurat 5.4.0 报错，cca 需 weight_reduction=cca；R 默认 irlba/Annoy 仅作诊断；SCT/lsiproject 未实现；sc_label_prediction 是独立 PCA/kNN baseline。',
    'run_cellchat': 'sc_cellchat 原生实现，移植自 CellChat 2.2.0（623f48f），以 R 4.6.2 环境的 CellChat 2.2.0.9001（75253cd）验证：数据库子集与 over-expressed 基因/互作选择与冻结的 R CellChat 导出对拍（tests/test_sc_cellchat_db_selection.py）；triMean/truncatedMean 组均值、通讯概率、filterCommunication、通路汇总与 aggregateNet 与实时 R oracle 对拍（tests/test_sc_cellchat_r_oracle.py，rtol 1e-12，count 精确）；置换 p 值在注入 R 置换矩阵时与 R 完全一致，生产路径使用 NumPy RNG，不逐位复现 R RNG，与 R 的差异在预声明二项界内、显著性判定一致；空间分支未移植，不宣称完整 CellChat 等价。',
    'run_rctd': 'spatial_deconvolution 原生 RCTD：full/doublet/multi 模式与冻结的 spacexr 2.2.1 输出对拍（权重 atol 0.0006–0.0008，似然 atol 3e-12，doublet/multi 分类一致）；为合成 fixture，不宣称完整 spacexr/RCTD 等价。`run_rctd_list` 对应 R `run_rctd_list`：各切片独立拟合、共享 reference 与全部切片共有基因交集（`genes` 给出时按其次序交），逐切片结果与同一基因集、同 seed 的单次 `run_rctd` 完全一致（tests/test_spatial_rctd_list.py 逐权重/fit 对拍，含切片命名、共享基因与报错分支）。',
    'run_preranked_gsea': 'preranked_gsea 为 GSEApy 置换法（非 fgsea 等价）；fgsea_gsea.fgsea_multilevel 复刻 fgsea 1.40 fgseaMultilevel（prepareStats 整数缩放、R/C++ RNG、凸包累计 ES、EsRuler 多层抽样含精确 score_t 比较与哈希并列），R 4.6.2 fixture 4 组完整调用与 C++ 内核 ES/NES/leading edge 一致、p/log2err 相对误差 <1e-10；run_fgsea_gsea 复刻 clusterProfiler 4.22 GSEA()（enrichit 0.2.7 gsea_gson 多层法：std::mt19937 + libstdc++ 分布、movesScale 2、libstdc++ std::sort 层排序；qvalue 2.46 由 _qvalue 复刻），R 4.6.2 fixture 6 组 C++ 内核与 7 组完整 GSEA() 表字符串列与警告一致、数值相对误差 <1e-10。KEGG/GO 基因集获取与 bitr 映射不在此函数内。',
    'read_pyscenic_regulon_activity': '不适用：loom 输入已整体放弃；原 sc_regulon_io.read_pyscenic_regulon_activity（h5py 读取 pySCENIC aucell.loom）已删除，无替代 reader。请用 sc_regulon_inference.run_pyscenic_aucell 原生计算 AUC，或直接传入 cells x regulons AUC DataFrame（例如用 pandas 读取的外部 pySCENIC CSV）。同文件中仍有对应的部分：method="binary" 的 AUCell_exploreThresholds 由 sc_aucell_thresholds.explore_aucell_thresholds 复刻（AUCell 1.28 + mixtools 2.0：ks.test、hist、density、normalmixEM k=2/3 与 R RNG 流，set.seed 后 3 组 fixture 选定方法/阈值/候选表一致，RNG 末位置一致；全零 regulon 阈值 NA），以 sc_regulon_io.binarize_pyscenic_activity 严格 > 二值化；plot_pyscenic_auc_by_group 对应 sc_regulon_group_plotting.prepare_pyscenic_auc_by_group/plot_pyscenic_auc_by_group。',
    'find_all_cluster_markers': 'sc_markers.find_all_markers 复刻 Seurat 6.0.1 FindAllMarkers（test="wilcox" 用 presto 1.1.0；test="t"/"LR" 复刻 DiffTTest/LRDETest，与 Seurat 6.0.1 实时 oracle 5 例对拍，基因/簇/顺序一致，p 相对误差 ≤2.6e-12）：R round(,3) pct、全组 avg_log2_fc、min.pct/min.diff.pct/logfc 预过滤、set.seed+sample 下采样、presto Wilcoxon、Bonferroni（全特征数）与 return.thresh，fixture 4 例行集合与顺序一致；脚本后过滤与 marker_score 由 sc_markers.filter_all_markers 复刻（排除 ENSG 与 MT-/RPL/RPS/HSP/MALAT1，严格不等号阈值，marker_score=avg_log2_fc*(pct.1-pct.2)*pct.1，簇内按分数降序，top_n 对应 slice_max；仅在合成表上对拍 R 后过滤块，行集合与顺序一致，未用 Seurat 对象与真实数据）；find_all_markers(method="scanpy") 为 scanpy 路线（Scanpy Wilcoxon，非 Seurat 复刻）；compute_score_markers 的 scran::scoreMarkers 由 sc_markers.score_markers 复刻（scran 1.34 默认参数：Cohen d/AUC/logFC.detected 成对效应、对称翻转、mean/min/median/max/rank 与 self/other 统计；2 例 7 组 rank 完全一致、相对误差<1e-13；无 block/pairings/lfc）；FindConservedMarkers 由 sc_markers.find_conserved_markers 复刻（metap 1.14 minimump 公式重实现，6 例 oracle 一致，相对误差 ≤1.5e-12）。',
    'run_seurat_clustering': 'sc_workflow.run_seurat_clustering 以固定参数组合 build_snn_graph/find_snn_clusters/run_seurat_umap 对应整个 R 函数（未做端到端 R 对拍）；sc_snn_clustering 复刻 FindNeighbors SNN（精确 kNN，对应 nn.method=\'rann\'；默认 annoy 为近似）与 FindClusters algorithm 1-3（ModularityOptimizer 精确移植 + GroupSingletons，Seurat 5.4.0 fixture 标签一致）；sc_clustering 为 scanpy/Leiden 工作流；sc_snn_clustering.run_seurat_umap 采用 Seurat RunUMAP 参数与默认值（umap-learn 计算，坐标非 uwot 逐位一致；邻域保持度与 Seurat 换 seed 波动相当）。',
    'plot_umap': "sc_embedding_plotting.prepare_seurat_umap/plot_umap 与 R 原脚本（source 未修改，Seurat 5.4.0/ggplot2 4.0.1，LC_ALL=C）对拍 13 例（tests/test_seurat_umap_dotplot_r_oracle.py：默认分类；中文分类标签+命名配色；filter_unassigned+命名部分配色；split+无名配色；split_levels+axis_labels=FALSE；facet_column；facet_column 面板 Dim_2 范围互不重叠；reduction='spatial'；基因/元数据连续值+split/facet；expression_range+expression_colors+order=FALSE；多特征 patchwork 含 facet）：ggplot_build 绘制细胞及顺序、x/y、颜色（hex 逐字）、size/alpha、中位数标签与计数标签图层、PANEL 布局、图例水平/limits、轴/图例标题一致，浮点 rtol 1e-10；6 个报错分支同样报错。有意偏离 R（2026-11-22，test_documented_umap_deviations 逐项断言 R 值、Python 值与原因）：多特征+facet_column 时 R 递归丢弃 facet_column、面板按首次出现排序，Python 保留 facet_column、面板按分面列水平（非分类列同单特征首次出现规则）。计数标签在每个分面面板画一个多行文本块（每类别一行，按类别水平顺序），位置 x = 全图 max(Dim_1)-count_position、y = 全图 max(Dim_2)，与 R 现行脚本一致。stringr::str_sort(numeric=TRUE) 对可打印 ASCII 与中日韩统一汉字（基本区+扩展 A，按 R 生成的部首笔画序表 _icu_han_order.py）逐字复刻并与 R 对拍；其他字符（全角、带重音拉丁、希腊等）按码位回退排序并告警一次，顺序可能与 R 不同；坐标或取值非有限的细胞不绘制并告警移除数量；ggrepel 最终位置、主题字号与像素未比较；多特征时 Python 每次调用一个 source（R FetchData 自动区分基因/元数据）；未实现 assay/layer 选择与 colors 别名。",
    'plot_dotplot': "sc_dotplot.prepare_seurat_dotplot/plot_dotplot 与 R 原脚本+Seurat 5.4.0 DotPlot（ggplot2 4.0.1，LC_ALL=C）对拍 8 例（tests/test_seurat_umap_dotplot_r_oracle.py：平铺+additional+缺失基因+常数基因+sort；scale_min=-1（R col.min）+group_order 过滤+不排序；命名面板+'' 面板；facet_column 平铺/面板/group_order；单组不缩放）：avg.exp/pct.exp/avg.exp.scaled/feature.groups、点 x/y/size/颜色（hex 逐字）、面板布局与每面板轴标签、size/colour limits、图例标题一致，浮点 rtol 1e-10；4 个报错分支同样报错。R mean/scale 算术（长双精度）已复刻；dot.min/scale.min/scale.max 未由 R 包装暴露；不支持 assay 切换（显式 source）。",
    'run_seurat_integration': 'sc_workflow.run_sample_integration 以固定参数组合现有步骤对应整个 R 函数（未做端到端 R 对拍）；相关原生整合模块，不能由命名推断 Seurat 数值等价；CellCycleScoring/AddModuleScore 由 sc_cell_cycle 复刻（R RNG 移植，Seurat 5.4.0 fixture 数值一致），ScaleData 由 scanpy_workflow.scale_data(flavor=\'seurat\', vars_to_regress=...) 复刻；本脚本只用 HarmonyIntegration，同名 sc_seurat_integration.run_seurat_integration 是 Seurat 6.0.1 IntegrateLayers CCA/RPCA 的 exact 模式移植，不对应本脚本。',
    'plot_cell_type_percentage': 'sc_composition_plotting.prepare_seurat_cell_type_percentage/plot_cell_type_percentage 与 R 原脚本（source 未修改，Seurat 5.4.0/ggplot2 4.0.1，LC_ALL=C）对拍 10 例（tests/test_cell_type_percentage_r_oracle.py：默认；group/cell_type 顺序+bar_width+图例位置+标题；命名部分配色；无名配色+不显示数值；无边界线；空白串标签；单组；factor/字符 facet；facet 单组）：p$data 与 ggplot_build 柱（x/xmin/xmax/ymin/ymax/fill/colour）、边界线段、数值标签、PANEL 布局、fill 图例（breaks/标题/颜色/反向）、y 刻度/标签/范围、每面板 x 标签、标题与图例位置一致，浮点 rtol 1e-10；14 个报错分支同样报错。默认配色 scales::hue_pal，命名配色部分覆盖并告警未匹配名；未观测的 order 名被忽略（同 R）。R 缺陷：长双精度 cumsum 使 100% 堆叠顶端为 100.00000000000001 时被 limits=c(0,100) 删除该段，Python squish 到 100 保留；像素未比较。',
    'plot_clustree_overlay': "sc_clustree_plotting.prepare_clustree_overlay/plot_clustree_overlay 与 R 原脚本（source 未修改，clustree 0.5.1/Seurat 5.4.0/ggplot2 4.0.1，LC_ALL=C）对拍 6 例（tests/test_clustree_overlay_r_oracle.py：默认；全部显示参数+dims；数值列+指数后缀；整数/字符混合列 format() 补齐；prop_filter 恰好并列；无保留边）：ggplot_build 各图层 x/y/xend/yend/colour/fill/size/alpha/shape/stroke/linewidth/label、geom 与箭头、scale limits、标签、coord/ratio、面板范围及重设主题项一致，浮点 rtol 1e-10；聚类按 R sort(unique(as.matrix())) 排序（全数值按数值，否则码点序），节点名 r<res>C<cluster> 复刻 R as.character 数字格式，边按 expand.grid 顺序且严格 > prop_filter；18 个报错分支同样报错。R 缺陷（clustree 按位置重标边的 from 分辨率水平，低分辨率无保留边时边着色错位）未复刻，Python 按真实来源分辨率着色。ggrepel 标签位置与像素未比较；components 为 0 起（R dims 1 起）。",
    'plot_spatial': "sc_spatial_plotting.prepare_seurat_spatial/plot_spatial 与 R 原脚本（source 未修改，Seurat 5.4.0/ggplot2 4.0.1，LC_ALL=C）对拍 28 例（tests/test_seurat_spatial_r_oracle.py：无图像元数据坐标分支 13 例——缺失/空白分类、因子、命名/无名配色、基因/得分、order、expression_range+自定义渐变、多特征 ncol、facet/split 含 NA；原生 Seurat 图像分支 15 例——合成 VisiumV2 lowres/hires、pt.size.factor、常数特征、split、多特征）：逐个 patchwork 子图的 ggplot_build x/y/colour/fill/alpha/PANEL、scale limits 与映射颜色、标题/图例标题、分面布局与标签、coord ratio、y 反转、面板范围、图例位置、空白主题项，以及原生分支 spot npc 尺寸、crop、图像尺寸与视口一致，字符串/顺序/NA/颜色精确、浮点 rtol 1e-10；R set.seed/sample 抽样、SpatialColors、viridis、hue、wrap_dims 直接对拍；14 个报错分支同样报错。原生分支经新参数 visium=（单个 AnnData Visium 库）进入；R 静默忽略或绘制异常的选项（point_size/point_alpha/expression_range/expression_colors/order、facet_column 致 crop=FALSE、split_by 时 title 落在未绘制的 patchwork filler、''/NA 字符类别被绘为水平）报错而不复刻。未覆盖：scattermore 渲染（Python 走 geom_point 分支）、非 Visium 图像、多图像、像素。",
    'plot_expression_violin': 'expression_violin.plot_expression_violin（及 prepare_*/test_seurat_violin_comparisons/plot_*）与 R 原脚本（source 未修改，Seurat 5.4.0/ggplot2 4.0.1，LC_ALL=C）对拍 13 例（tests/test_expression_violin_r_oracle.py：Seurat 5 例含中文/空白组、单细胞组、并列与常数基因、元数据特征、命名/无名配色、多特征 patchwork；faceted Seurat 3 例；bulk 3 例含 log、alias、缺失/常数/样本不足基因、矩阵输入；faceted bulk 2 例）：ggplot_build 小提琴（density/scaled/violinwidth 与 ggplot2 4.0 分位数行，StatYdensity nrd0+FFT 原生移植）、箱线五数/notch/离群点、中位数点、比较括号与 p 值文本、PANEL 布局与分面条标签、每面板 x 标签与 y 范围、fill 映射、标题/轴标题/caption、图例位置及 stats 表逐列一致（p/BH rtol 1e-10，标签逐字：bulk format.pval、Seurat/faceted signif(.,3)），浮点 rtol 1e-10（FFT 密度另加 1e-12×组最大值绝对下限）；18 个报错分支同样报错；jitter 图层不比较（R RNG）。bulk log_transform 默认 TRUE 与 R 一致（2026-11-22 起；输入应为 TPM 等线性尺度，已 log 数据须显式 False；细胞忽略该参数同 R），默认对拍例不传该参数。保留差异：Seurat 多特征返回逐特征图组合（非单个分面 ggplot）；Python 需显式 source（R FetchData 默认 assay）。未覆盖：包缺失报错、Seurat 全特征常数 y 范围回退、无有效观测报错；像素未比较。',
    'plot_pyscenic_auc_ggplot': "sc_regulon_auc_plotting.prepare_pyscenic_auc/plot_pyscenic_auc_ggplot 与 R 原脚本（source 未修改，Seurat 5.4.0/ggplot2 4.0.1，LC_ALL=C）对拍 26 例（tests/test_pyscenic_plots_r_oracle.py：df、geom_raster 层数据、分面、逐面板标签、填充 limits/breaks/labels/颜色、警告/报错文本）：_r_hclust 全部 dist×hclust、R rowMeans/sd 长双精度（常数行 SD=0）、hcl.pals 调色板与 col2rgb 颜色解析、Lab 渐变 values=c(0,.5,1)；R 报错中错误参数名（seurat_obj/scale_row/pyscenic_res，L119/148/194/202）不复制；Python 扩展：auc_raw 列、facet_value 列名、无聚类时允许 NA；不比较像素。",
    'plot_pyscenic_modules_ggplot': "sc_regulon_module_plotting.prepare_pyscenic_modules_heatmap + plot_pyscenic_modules_ggplot 与 R 原脚本（source 未修改，ggplot2 4.0.1，LC_ALL=C）对拍 16 例（tests/test_pyscenic_plots_r_oracle.py：drawn df=prepare(...).loc[selected]、tile 层数据、行列水平、列聚类 _r_hclust 全部方法（未绘制组置后）、HCL/向量调色板与 Lab 渐变、警告/报错文本）；原生列名 mean_auc/mean_auc_z/... 对应 R hc_*，两步 API 保留；不比较像素与旋转标签对齐。",
    'plot_pyscenic_sample_diagnostics': "sc_regulon_plotting.plot_pyscenic_sample_diagnostics（输入 summarize_pyscenic_auc(level='sample', min_cells_per_sample_group=1)）与 R 原脚本（source 未修改，Seurat 5.4.0/ggplot2 4.0.1，LC_ALL=C）对拍 4 例（tests/test_pyscenic_plots_r_oracle.py：p$data 行序/均值、hline/point 层数据、分面布局、C 区域排序的样本轴与图例、hue_pal 颜色与 pch 16/17/15/3/7/8 形状、标题/副标题）；无有效细胞的组合不绘制；R 在 show_mean_line=FALSE 时仍写“dashed line”副标题（L304，R 缺陷不复制）；pch 7 字形与文字摆放为绘制边界。",
    'plot_preranked_gsea_gene': "gsea_plotting.prepare_preranked_gsea_curve + plot_preranked_gsea_gene 与 R 原脚本（source 未修改，enrichplot 1.26.6/clusterProfiler 4.14.6/DOSE 4.0.1/org.Hs/Mm.eg.db 3.20.0/ggplot2 4.0.1/patchwork 1.3.2，LC_ALL=C）对拍 12 例（tests/test_gsea_gene_trends_r_oracle.py：真实 clusterProfiler::GSEA gseaResult（ENTREZID）+ 编辑结果的格式边界；成员/非成员、rank 1/N、一个 SYMBOL 对两个 ranked ENTREZID（HBD）、OrgDb 外 symbol、未排名 symbol、exponent 0.5、mmu）：三个 gseaplot2 面板逐个 ggplot_build——running ES 线 x/y（末点解析为 0，加 1e-12×max|ES| 绝对下限）、颜色 #2a78d6、NES/FDR/p 标签文本与样式、hits linerange、enrichplot findInterval 秩色带（Brewer Blues/Reds）、ranked metric 线段、红色虚线 marker 与文字、标题/轴标题、面板范围（含 c(.05,.25) y 扩展），gene_marker 表（gene_symbol/entrez_id/rank/statistic/in_pathway）与三条 R 警告逐字一致，浮点 rtol 1e-10；5 个报错分支同样报错。SYMBOL→ENTREZID 用调用者提供的 symbol_map（oracle 传入 R mapIds 结果）或内置离线快照（版本新于 3.20.0，测试 symbol 一致；不同 OrgDb 版本可能不同），无 R 运行时依赖。返回三面板 plotnine Stack（2026-11-22 起）；边界：patchwork heights c(1.5,.5,1)、clip='off'、边距与小数 hjust/vjust（对齐取 left/center/right/top）不复刻；未发现 R 缺陷；像素未比较。",
    'plot_monocle2_gene_trends': "monocle2_plotting.plot_monocle2_gene_trends 与 R 原脚本（source 未修改，monocle 2.34.0/ggplot2 4.0.1/ggnewscale 0.5.2/mgcv 1.9-4，LC_ALL=C，newCellDataSet 合成数据）对拍 9 例（tests/test_gsea_gene_trends_r_oracle.py：overall/by_state × loess/gam、命名/无名自定义配色、free_y_scale=FALSE、无描边、重复 gene_ids、单 State 警告、缺失基因警告、非有限 pseudotime/表达、facet_column）：ggplot_build 点（面板内行序、x/y/size/alpha、颜色 hex 逐字：默认 hue_pal(c=100,l=60) alpha .9）、白色描边层（linewidth+.8）、曲线颜色（hue_pal(c=150,l=45)/用户色/overall_curve_color）、PANEL 布局（基因 C 序排序、分面水平）、色阶名称/limits/取值、free y、面板范围、轴标题、图例位置与粗体分面条一致；loess（scikit-misc cloess，同算法）rtol 1e-10（实测最大相对差 ~7e-13）；gam（原生 _gam_cs REML vs mgcv）网格 x rtol 1e-10、拟合值 ≤1e-5×组曲线范围（ALGORITHMIC_REPLACEMENT_GAM.md 预设验收限，实测 2.5e-8）；10 个报错分支同样报错。返回 plotnine ggplot 本身（2026-11-22 起，原 dict plot/df/missing_gene_ids）；by_state 第二个 ggnewscale 图例“<color_column> (curves)”不绘制（曲线颜色一致，测试断言该偏差）；Python 在 loess<8/gam<k 个不同 pseudotime 时报错而非静默缺曲线；gam_weight_column 为 Python 扩展；未发现 R 缺陷；像素未比较。",
    'run_monocle_trajectory': "monocle2_trajectory.run_monocle2_trajectory/order_monocle2_cells、monocle_trajectory_plotting.plot_monocle2_trajectory/plot_monocle3_trajectory/plot_monocle_trajectory、monocle3_trajectory.map_umap_to_monocle3、pseudotime_composition_plotting.plot_monocle2_pseudotime_composition_breakpoints、sc_pseudotime_composition.compare_pseudotime_composition_bin_sensitivity 与 R 原脚本（source 未修改，monocle 2.34.0/monocle3 1.4.26/ggplot2 4.0.1，LC_ALL=C）对拍（tests/test_monocle_trajectory_r_oracle.py，11 例）：monocle2 HVG/DE 顺序/q（diff_test_helper epsilon 0.1→1e-12）/ordering 基因/summary；R Z/Y/MST 输入 ordering 后 Pseudotime（rtol 1e-10）/State/根细胞/分叉点一致；DDRTree 在 R 迭代数（max_iter=3）下端到端一致（Z/Y 逐轴符号除外），默认停止规则不同为已记录边界；monocle2/monocle3 绘图 ggplot_build 图层数据、分面、范围、色阶、轴标签一致；断点图三张表与图层、敏感性 R 命名结果、UMAP 映射报错顺序与子集一致。已记录 R 偏差（不复刻）：堆叠 celltype 面板每面板只用首色（L573–600）；plot_monocle3_trajectory 的 pseudotime 缺失检查不可达（L1753–1754，monocle3::pseudotime 先报错）。边界：seurat_object 标签来源、ggrepel/check_overlap 文本位置、patchwork 高度、monocle3 端到端（UMAP/Leiden RNG）。",
}


def _functions(tree):
    """Only module-body definitions; never ast.walk for public discovery."""
    return [node for node in tree.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))]


def _signature(node):
    result = f'{node.name}({ast.unparse(node.args)})'
    if node.returns is not None:
        result += ' -> ' + ast.unparse(node.returns)
    return ('async ' if isinstance(node, ast.AsyncFunctionDef) else '') + result


def inventory(root=PACKAGE):
    modules = {p.stem: p for p in Path(root).glob('*.py')
               if p.is_file() and p.name != '__init__.py'}
    result = {}
    for name, path in sorted(modules.items()):
        tree = ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
        public, private, imports, aliases = {}, [], {}, {}
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if node.name.startswith('_'):
                    private.append(node.name)
                else:
                    public[node.name] = ast.unparse(node.args)
            elif isinstance(node, ast.Assign):
                if (len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
                        and isinstance(node.value, ast.Name)
                        and not node.targets[0].id.startswith('_')):
                    aliases[node.targets[0].id] = node.value.id
            elif isinstance(node, ast.ClassDef):
                if node.name.startswith('_'):
                    private.append(node.name)
                else:
                    fields = {field.target.id: ast.unparse(field.annotation)
                              for field in node.body if isinstance(field, ast.AnnAssign)
                              and isinstance(field.target, ast.Name)}
                    is_namedtuple = any(isinstance(base, ast.Name) and base.id == 'NamedTuple'
                                        or isinstance(base, ast.Attribute) and base.attr == 'NamedTuple'
                                        for base in node.bases)
                    if is_namedtuple:
                        public[node.name] = {'kind': 'NamedTuple', 'fields': fields}
                    else:
                        props = {item.name for item in _functions(node)
                                 if any(isinstance(d, ast.Name) and d.id == 'property'
                                        for d in item.decorator_list)}
                        constructor = next((item for item in _functions(node)
                                            if item.name == '__init__'), None)
                        public[node.name] = {
                            'kind': 'class',
                            'constructor': ast.unparse(constructor.args) if constructor else None,
                            'methods': {method.name: ast.unparse(method.args)
                                        for method in _functions(node)
                                        if not method.name.startswith('_') and method.name not in props},
                            'props': sorted(props),
                        }
        # Record only resolvable aliases to local public definitions, not constants.
        unresolved = dict(aliases)
        while unresolved:
            resolved = {alias: target for alias, target in unresolved.items() if target in public}
            if not resolved:
                break
            for alias, target in resolved.items():
                public[alias] = {'alias': target}
                del unresolved[alias]
        for node in ast.walk(tree):
            # Walk is used solely for dependency information, not API discovery.
            # Intra-package imports are keyed by module stem (``sctidy.x`` -> ``x``).
            module = (node.module or '').removeprefix(PACKAGE_PREFIX) if isinstance(node, ast.ImportFrom) else None
            if module in modules and not node.level:
                imports.setdefault(module, []).extend(alias.name for alias in node.names)
        result[name] = dict(
            public=public, private=private,
            internal_from_imports={k: sorted(set(v)) for k, v in sorted(imports.items())},
            top_level_functions={node.name: _signature(node) for node in _functions(tree)
                                 if not node.name.startswith('_')},
        )
    return result


def r_inventory(r_root, modules):
    """Root-only R filenames; never descend into haven’t_revised or other dirs."""
    r_root = Path(r_root)
    if not r_root.is_dir():
        raise FileNotFoundError(f'R root does not exist: {r_root}')
    result = []
    for path in sorted(r_root.glob('*.R')):
        if not path.is_file() or any(word in path.stem.casefold()
                                     for word in ('haven’t_revised', "haven't_revised", 'havent_revised')):
            continue
        candidates = R_MODULES.get(path.stem, (path.stem,))
        existing = [name for name in candidates if name in modules]
        result.append(dict(file=path.name, modules=existing,
                           status='不适用' if path.stem in NOT_APPLICABLE else
                           ('已有对应（有边界）' if existing else 'gap'),
                           note=R_NOTES.get(path.stem, '文档对应；不宣称全参数、数值或绘图像素等价。'),
                           mtime_ns=path.stat().st_mtime_ns))
    return result


def markdown(modules, r_files, r_root):
    count = sum(len(entry['top_level_functions']) for entry in modules.values())
    lines = [
        '# Python / R API inventory', '',
        '> 自动生成：`scripts/source_inventory.py`；请修改生成器而非手工改签名。', '',
        '## 范围与复现', '',
        f'- Python：`sctidy/` 包内 `*.py`（不含 `__init__.py`），共 **{len(modules)}** 个模块、**{count}** 个非下划线顶层函数定义。',
        '- 不递归进入 build、benchmarks、tests、examples、docs、scripts；不导入科学模块。',
        '- 公开定义按 AST module.body 判定；nested helper、类方法、导入符号不混作顶层函数。',
        '- 私有模块仍列出以保证完整；其非下划线定义不意味着稳定受支持公共 API。',
        '- 签名由 AST 直接提取（包括返回注解）；不是运行时装饰器/动态导出的 introspection。',
        '- 类/方法与可解析的本地别名单列；manifest 保留历史 public/private/internal_from_imports，并补 top_level_functions。',
        f'- R：`--r-root`（或 `${R_ROOT_ENV}`）根目录非 haven’t_revised `*.R`，共 **{len(r_files)}** 个文件；不读取子目录。',
        '- R 名称仅作文件级文档映射；“已有对应”不代表算法迁移完成或 R/Python 科学等价。', '',
        '```bash',
        'python -B scripts/source_inventory.py \\',
        '  --r-root "$SCTIDY_R_SCRIPTS_DIR" --output docs/PYTHON_R_API_INVENTORY.md \\',
        '  --manifest docs/api_manifest.json',
        '```', '',
        '无参数保持模块字典 JSON 输出到 stdout；`--output *.json` 可单独生成 manifest。', '',
        '## 根目录 R 文件 → Python 模块（按文件名）', '',
        '| R 文件 | Python 模块 | 状态 | 边界 |',
        '| --- | --- | --- | --- |',
    ]
    for item in r_files:
        links = ', '.join(f'[{name}.py](../sctidy/{name}.py)' for name in item['modules']) or '—'
        lines.append(f"| `{item['file']}` | {links} | {item['status']} | {item['note']} |")
    lines += ['', '## 最近五个 R 文件', '',
              '“最近”按本次扫描文件系统 mtime（非 Git 提交时间）；相同 mtime 按文件名排序。', '',
              '| R 文件 | mtime (UTC) | 对应 / gap |', '| --- | --- | --- |']
    for item in sorted(r_files, key=lambda item: (-item['mtime_ns'], item['file']))[:5]:
        timestamp = datetime.fromtimestamp(item['mtime_ns'] / 1e9, timezone.utc).isoformat()
        names = ', '.join(f"`{name}.py`" for name in item['modules']) or item['status']
        lines.append(f"| `{item['file']}` | {timestamp} | {names} |")
    lines += ['', '## 完整 Python 模块 / 顶层函数 / 签名', '']
    for name, entry in modules.items():
        lines += [f'### `{name}.py`', '', f'源码：[{name}.py](../sctidy/{name}.py)；'
                  + ('私有模块（内部实现）。' if name.startswith('_') else '包内模块。'), '']
        if entry['top_level_functions']:
            lines += ['```python', *entry['top_level_functions'].values(), '```', '']
        else:
            lines += ['无公开顶层函数定义。', '']
        aliases = {key: val['alias'] for key, val in entry['public'].items()
                   if isinstance(val, dict) and 'alias' in val}
        if aliases:
            lines += ['本地兼容别名（不是新增顶层定义；保留原接口，不推荐据此新增 R-facing 导出）：', '']
            lines += [f'- `{alias}` → `{target}`' for alias, target in aliases.items()]
            lines.append('')
        classes = {key: val for key, val in entry['public'].items()
                   if isinstance(val, dict) and val.get('kind') in ('class', 'NamedTuple')}
        for cls, info in classes.items():
            lines += [f'类（非顶层函数）：`{cls}`', '', '```text',
                      json.dumps(info, ensure_ascii=False, indent=2), '```', '']
    return '\n'.join(lines) + '\n'


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, help='Markdown (.md) or module JSON output')
    parser.add_argument('--r-root', type=Path, default=None,
                        help=f'R script root; defaults to ${R_ROOT_ENV}')
    parser.add_argument('--manifest', type=Path, help='also write module JSON manifest')
    args = parser.parse_args(argv)
    modules = inventory()
    if args.r_root is None and os.environ.get(R_ROOT_ENV):
        args.r_root = Path(os.environ[R_ROOT_ENV])
    if args.output and args.output.suffix.lower() == '.md' and args.r_root is None:
        parser.error(f'Markdown output needs --r-root or ${R_ROOT_ENV}')
    serialized = json.dumps(modules, indent=2, ensure_ascii=False) + '\n'
    # Resolve and render before any writes so R discovery failures do not leave
    # a newly written manifest paired with an old Markdown inventory.
    content = (markdown(modules, r_inventory(args.r_root, modules), args.r_root)
               if args.output and args.output.suffix.lower() == '.md' else serialized)
    if args.output:
        args.output.write_text(content, encoding='utf-8')
    else:
        print(serialized, end='')
    if args.manifest:
        args.manifest.write_text(serialized, encoding='utf-8')


if __name__ == '__main__':
    main()
