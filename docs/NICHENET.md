# NicheNet 原生移植

`sctidy.sc_nichenet` 是 nichenetr 2.2.1.1（GitHub `saeyslab/nichenetr`，commit `66f90d5`，GPL-3）
的纯 Python 移植；`sctidy.nichenet_prior` 负责一次性获取并转换 NicheNet v2 先验模型；
`sctidy._rds_reader` 是只读的纯 Python `.rds` 解析器（XDR v2/v3、gzip，不需要 R）。
运行时不调用 R；R 只作为测试 oracle。

## 先验模型（不随包分发）

先验来自 Zenodo record 7074291（DOI `10.5281/zenodo.7074291`，CC-BY 4.0）。ScTidy 不打包、
不再分发这些文件，也不把转换结果放入 wheel 或测试 fixture。

```python
from sctidy.nichenet_prior import download_nichenet_prior, load_nichenet_prior

# one-time: download from Zenodo (HTTPS, explicit timeouts), check MD5, convert
manifest = download_nichenet_prior(species="human")            # or species="mouse"
# or convert local copies of the three published .rds files (no network)
manifest = download_nichenet_prior(species="human", source_dir="path/to/zenodo_files")

prior = load_nichenet_prior(species="human")
prior["ligand_target_matrix"]          # DataFrame, genes x ligands
prior["lr_network"]                    # from, to, database, source
prior["weighted_networks"]["lr_sig"]   # from, to, weight (also "gr")
prior["manifest"]
```

- 每个物种三份文件：`ligand_target_matrix_nsga2r_final[_mouse].rds`、
  `lr_network_{human,mouse}_21122021.rds`、`weighted_networks_nsga2r_final[_mouse].rds`。
  MD5 常量抄自该 record 的 `MD5SUMS`，任何不符都拒绝转换，不写缓存。
- 缓存目录：显式 `cache_dir`，否则 `$SCTIDY_NICHENET_DIR`，否则 `~/.cache/sctidy/nichenet`。
  写出 `nichenet_v2_<species>.h5` 与 `nichenet_v2_<species>.json`（DOI、源文件名与 MD5、
  转换后 SHA-256、转换时间、ScTidy 版本、各表形状、引用）。下载暂存于缓存内临时目录，
  转换后删除；`source_dir` 中的文件不被修改。已有转换默认复用，`overwrite=True` 才重建。
- `load_nichenet_prior` 校验 SHA-256；缺失时报错并说明如何运行 `download_nichenet_prior`，
  从不隐式下载。人类先验约 340 MB、小鼠约 260 MB（HDF5，gzip）；一次转换约 30-40 s、
  峰值内存约 1.6 GB。
- 物种只接受 `human`/`mouse`（经 `sctidy._species` 规范化）；`run_nichenet` 还会核对
  先验 manifest 中的物种。

## 分析

```python
from sctidy import sc_nichenet as nn

result = nn.run_nichenet(
    adata, source="X", groupby="celltype", receiver="Tcell",
    condition_column="condition", condition_oi="stim", condition_reference="ctrl",
    sender="all", species="human",            # prior=None -> load_nichenet_prior(species, cache_dir)
)
result["ligand_activities"]                   # test_ligand, auroc, aupr, aupr_corrected, pearson, rank
result["ligand_target_matrix"]                # ligands x targets, prepared for plotting
nn.plot_nichenet_ligand_target_heatmap(result)

# ScTidyObject facade (same keyword arguments, returns the same dict)
sct.RunNicheNet(source="X", groupby="celltype", receiver="Tcell", condition_column="condition",
                condition_oi="stim", condition_reference="ctrl")
```

`source` 必须在 `adata.uns['sctidy']['sources'][source]['kind']` 登记为
`log1p_normalized`（与 Seurat `data` 层同义：自然对数 log1p 归一化表达）；未登记或其他尺度直接报错，
不猜测。只接受单细胞对象。输入对象不被修改，不保存任何文件。

| 函数 | nichenetr 对应 | 默认值 |
| --- | --- | --- |
| `run_nichenet` | `nichenet_seuratobj_aggregate` | `sender='all'`, `expression_pct=0.10`, `log2_fc_cutoff=0.25`, `regulation='DE'`, `filter_top_ligands=True`, `top_n_ligands=30`, `top_n_targets=200`, `cutoff_visualization=0.33` |
| `predict_ligand_activities` | `predict_ligand_activities`（single ligand） | — |
| `get_weighted_ligand_target_links` | 同名 | `n=250` |
| `prepare_ligand_target_visualization` | 同名 | `cutoff=0.25` |
| `get_weighted_ligand_receptor_links` | 同名 | — |
| `get_expressed_genes` | 同名（Seurat v3+ 分支） | `pct=0.10` |
| `process_table_to_ic` | 同名 | `table_type='expression'` |
| `generate_info_tables` | 同名 | `scenario='case_control'` |
| `generate_prioritization_tables` | 同名 | 权重全为 1（`one_condition` 时两项条件特异性为 0） |
| `plot_nichenet_ligand_target_heatmap` | `make_heatmap_ggplot`（plotnine） | `color='purple'`, `legend_title='Regulatory potential'` |

`run_nichenet` 步骤：表达基因（细胞类型内检出比例 ≥ `expression_pct`）→ 受体细胞条件 DE
（Seurat `FindMarkers` wilcox 移植，`min.pct=expression_pct`、`logfc.threshold=0.1`、
Bonferroni）→ `adjusted_p_value <= 0.05` 且 |avg_log2_fc| ≥ `log2_fc_cutoff` 的基因集 → 有表达受体的表达配体 →
配体活性（AUROC/AUPR/校正 AUPR/Pearson；ROCR 曲线与 caTools 梯形积分）按 `aupr_corrected`
排序，`top_n` 并列保留 → 配体-靶基因与配体-受体矩阵（`ward.D2` 层次聚类排序，R `cor` 逐位复现）
→ 发送细胞配体 log2FC。返回一个 dict：`ligand_activities`, `top_ligands`, `top_targets`,
`top_receptors`, `ligand_target_matrix`, `ligand_target_df`, `ligand_activity_matrix`,
`ligand_receptor_matrix`, `ligand_receptor_df`, `ligand_lfc_matrix`, `sender_de`,
`receiver_de`, `geneset_oi`, `background_expressed_genes`, `expressed_ligands`,
`expressed_receptors`, `potential_ligands`, `parameters`, `provenance`。

## 与 nichenetr 的差异

1. 输出标签不经过 R `make.names`（nichenetr 的聚合矩阵会把 `HLA-A` 变成 `HLA.A`）；保留原始基因名。
2. `regulation='down'` 取 `avg_log2_fc <= -log2_fc_cutoff`。上游 nichenetr 2.2.1.1（`application_prediction.R`）写作
   `avg_log2FC <= log2_fc_cutoff`，即 `<= +log2_fc_cutoff`，会把未变化的基因也算入。ScTidy 有意不复现，仅此选项与上游不同；
   `regulation='DE'` 与 `'up'` 与上游一致。
3. 配体-靶基因矩阵含非有限值时报错（R 中 `sd()` 为 NaN 后在 `if` 处报错）。
4. `generate_info_tables` 的特征为去重后的配体再接受体；`lr_network_filtered` 中不在数据里的基因
   直接报错（R `FindAllMarkers`/`AverageExpression` 同样失败），不静默丢弃。
5. `run_nichenet` 不生成组合图、dotplot、LFC 图或 AUPR 直方图；只提供单独的配体-靶基因热图函数。
   plotnine 无顶部 x 轴，因此 x 轴在底部（ggplot2 版本在顶部）。
6. Seurat `FindMarkers` 移植使用 presto 正态近似（与 Seurat 安装 presto 时一致；参考 R 环境
   R 4.6.2 / Seurat 6.0.1 装有 presto 1.1.0，oracle 即走 `presto::wilcoxauc`，2026-11-30 以
   `trace()` 核实）。未装 presto 的 R 使用 `wilcox.test`，在每组 < 50 且无并列时为精确检验，p 值
   会不同；oracle 数据因而每组 ≥ 60 个细胞且含零值，此时两者使用相同的连续性校正正态近似。
7. 额外返回 `ligand_lfc_matrix`, `sender_de`, `receiver_de`, `ligand_activity_matrix`,
   `expressed_*`, `potential_ligands`, `parameters`, `provenance`，便于追溯。
8. 先验从 HDF5 转换缓存载入并校验物种（nichenetr 由用户 `readRDS`）。
9. 表达输入必须是显式登记的 log1p 来源。
10. 发送细胞 DE 使用 Seurat `FindMarkers` 默认 `min.pct=0.01`：nichenetr 把 `expression_pct`
    经 `...` 传给 `get_lfc_celltype` 再传给 `FindMarkers`，参数名不匹配而被忽略；移植与之一致。

## 验证

- 默认测试 `tests/test_sc_nichenet.py`：合成先验与表达（`tests/fixtures/nichenet/`，
  `make_fixture.py`/`make_fixture.R` 生成，不含 Zenodo 数据）；固定的 nichenetr 输出
  （`benchmarks/nichenet_frozen/` 的 `generate_inputs.py` + `exporter.R` 在 R 4.6.2 /
  Seurat 6.0.1 / presto 1.1.0 下生成，版本见 `versions.json`）、
  错误路径、非变异、facade、mock 下载（`nichenet_prior._download` 被替换，测试中从不联网）。
- `tests/test_sc_nichenet_r_oracle.py`（`SCTIDY_RUN_R_ORACLES=1`）：nichenetr 2.2.1.1 +
  Seurat 6.0.1（R 4.6.2）在同一合成输入上的全部表，容差 1e-10。已观察的最大绝对差：配体活性
  ≤ 1.7e-16，配体-靶基因/配体-受体矩阵与长表 0，ligand LFC 8.9e-16，info 表 ≤ 4.5e-13
  （平均表达量级约 380），三种 prioritization 设置 ≤ 4.5e-13。
- `tests/test_nichenet_prior_rds_oracle.py`（opt-in；需要 `SCTIDY_NICHENET_SOURCE_DIR` 或
  `tests/local_paths.toml` 中的 `nichenet_source_dir`）：6 个真实 `.rds` 文件由 R `readRDS`
  导出类型、class、dimnames、字符串（含 NA 位置）与 double 原始比特，`read_rds` 须完全相同；
  两物种的转换与载入结果须与 rds 内容逐位相同。

## 引用与许可

- Browaeys R, Saelens W, Saeys Y. NicheNet: modeling intercellular communication by linking
  ligands to target genes. *Nat Methods* 17, 159–162 (2020). doi:10.1038/s41592-019-0667-5
- NicheNet v2 先验：Zenodo, doi:10.5281/zenodo.7074291，CC-BY 4.0（使用时需署名；ScTidy 不再分发）。
- nichenetr 2.2.1.1，commit `66f90d5`，GPL-3；移植范围、源文件哈希与修改见
  `licenses/nichenetr/NOTICE.md`。ROCR（GPL ≥ 2）与 caTools（GPL-3）的曲线/积分行为一并移植。

Citation (2026-11-30): ScTidy Methods text cites (verified via Crossref 2026-11-30):
Browaeys R, Saelens W, Saeys Y. NicheNet: modeling intercellular communication by
linking ligands to target genes. Nat Methods 17:159-162 (2020).
doi:10.1038/s41592-019-0667-5.
