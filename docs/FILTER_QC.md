# FilterQC：描述性细胞过滤

本模块仅实现 FilterQC，不实现 PreviewQC、doublet、normalize，不迁移旧 Scanpy API。它按用户明确提供的 QC 指标执行固定阈值或 MAD 规则，属于描述性 QC，不是正式统计检验、质量概率或 doublet 判定；结果不应解释为显著性。

## API

```text
filter_qc(data, *, method='mad', thresholds=None, qc_columns=None,
          batch_column=None, n_mads=4, directions=None, log_columns=None,
          min_cells=3, missing='drop', overwrite=False, inplace=False)
```

从 `sc_qc_filter` 导入 `filter_qc`；对象方法为 `obj.FilterQC(...)`。

原生 AnnData 输入返回 AnnData，ScTidyObject 输入返回 ScTidyObject。`ScTidyObject.FilterQC` 使用局部导入转发同一实现。默认返回独立子集；`inplace=True` 返回原输入。wrapper 原位操作把 `_adata` 替换为已准备的子集；native AnnData 保持对象身份，通过 AnnData `_inplace_subset_obs(mask)` 更新 cell 軸。该原位路径依赖 AnnData 私有 API，需由定向兼容测试持续验证。普通参数、候选对象和报告在原位提交前完成；任意 resource/custom object 异常不承诺事务回滚。

过滤只读 obs，不读取表达矩阵值、不加载 backed/lazy 数据，不计算 QC、降维或图。默认拒绝 backed/lazy；原位 view 拒绝，非原位 view 产生独立结果。保留所有原始 feature；X/layers 只选 cell 行，obsm/obsp 子集相应 cell 轴，varm/varp 保持完整，raw 只选 cell、不裁剪 raw feature。obs/var 分类 levels 与普通嵌套 metadata 隔离保留。旧图成为 induced graph，继承的 uns 分析结果应重新评估；每次过滤发一次 UserWarning。零保留细胞是合法输出。

## 规则

`method='fixed'` 要求非空 `thresholds={metric: (lower, upper)}`。metric 顺序保留；界限可单侧 None，但不可两侧均 None，必须为 finite real 且非 bool，lower 不得大于 upper。两端 inclusive，仅严格小于 lower 或大于 upper 才是异常。fixed 要求 `qc_columns`、`directions`、`log_columns` 均为 None；`n_mads`、`min_cells` 仍检查类型/范围，但不影响固定阈值判定，二者仅适用于 MAD。可选 batch 只用于按实际 batch 汇总，所有 batch 用同一固定规则。

`method='mad'` 要求 `thresholds=None`。默认指标是 `nFeature_{assay}`、`nCount_{assay}`、`pct_mt`（`{assay}` 为 RNA，`uns['sctidy']['assay'] == 'Spatial'` 时为 Spatial）；不会自动从 sample_id 或其他列分 batch。请求的指标若缺失且是 2026-11-25 前的旧名（如 `total_counts`），报错信息给出新名（如 `nCount_RNA`），旧名不作别名。显式 qc_columns 必须非空、唯一、字符串序列。所选 obs 指标需为 real numeric 非 bool/complex；NaN 是 missing，正负无穷拒绝。默认对前两个 count 指标使用 `both`，其他使用 `higher`。directions 可为统一 scalar，或精确覆盖全部指标的 dict；log_columns 默认仅对已选择的 count 指标作 log10(x+1)，显式值必须是所选指标子集。变换列含非缺失值 <= -1 时拒绝。变换为 R `log10(x + 1)`：逐元素调用 C 库 log10（与 R 逐位一致；numpy 向量化 log10/log1p 有末位差异，会翻转恰在阈值上的细胞）。FlagSCQC 使用同一变换与界限函数。

MAD 对每 batch、每指标分别计算非缺失值。有效数少于 `min_cells` 时明确报错，不静默丢弃 batch 或退回 pooled cutoff。评估界限为 median ± `nmads * (1.4826 * median(abs(x - median)))`（运算顺序同 R `nmads * mad()`），按 direction 选用一侧或双侧；严格超界为异常，边界保留。log 尺度 raw cutoff 以 `10**t - 1` 反变换，溢出可为无穷；未启用边界记录为无穷。MAD=0 不加 epsilon、不 pooling，真实 collapsed cutoff 会记录并产生敏感性警告。界限、严格比较与缺失剔除已与 R `run_seurat_qc_report.R`（scuttle::isOutlier）在 batch/无 batch、log/raw、恰在阈值与超 1 ulp 的细胞上对拍一致（见下节）；R 允许的非 log 指标 ±Inf 在此拒绝。

`missing='drop'`（默认）把缺失按 `missing:metric` 原因排除；`keep` 不因缺失排除，但完整记录 missing 原因；`error` 在提交前遇到缺失即失败。缺失不会算作 outlier，不填零、不修改原始指标。任一有效指标的 lower/upper 超界即可排除。

## 报告与 metadata

最新报告写入 `result.adata.uns['sctidy']['qc_filter']`，schema 为 1；存在记录必须 `overwrite=True`，非 dict 的 sctidy root 即使 overwrite 也拒绝。其他 root/sources/defaults/qc/uns 键保留，不写冗余 `qc_pass` obs。报告包含：

- `config`：可 h5ad 保存的实际选项与 n_before/n_kept/n_removed，不写 None。
- `thresholds`：每指标、每 batch 一行，保存原生 batch 值、metric、raw/log10p1 scale、direction、valid/missing n、评估 median/MAD/界限及 raw 界限。fixed 的 median/MAD 为 NaN。
- `cells`：index 为全部原始 cell ID（名为 cell_id），保存原始 batch/metric 值、keep、有效值 outlier、has_missing、分号连接 reasons，并含可核查的逐指标 lower/upper/missing flags。
- `summary`：每个 observed batch 的 before/kept/removed。未分组时 batch 值为 `all_cells`；真实 batch 不字符串化，category 未用 levels 只在 obs 保留、不进入 summary。

所选 percentage metric 若存在对应 `pct_{mt,rb,hb}_unknown` 且有正数，发一次提示：确认成员百分比是未知计数未自动排除的 lower bound，可对 unknown metric 另设 fixed threshold。不会自动调用 CalculateQC、注释或推断指标来源。输入列名重复、空白、类型非法或 metric/report 列冲突均明确拒绝；报告 metric 统一以前缀字段保存以避免覆盖控制列。

## 合成示例

完整可执行例子：创建小型合成 counts，明确指定 fixed 规则并检查阈值、剔除 cell 与 summary。它不访问参考库或真实数据。

```python
import numpy as np
import pandas as pd
from anndata import AnnData
from sctidy.sc_qc_filter import filter_qc

x = np.array([[1, 2], [2, 3], [0, 1]], dtype=np.int32)
a = AnnData(x, obs=pd.DataFrame({'nFeature_RNA': [2, 2, 1],
                                 'nCount_RNA': [3, 5, 1]},
                                index=['c1', 'c2', 'c3']))
r = filter_qc(a, method='fixed', thresholds={'nCount_RNA': (2, None)})
assert r.n_obs == 2
assert r.obs_names.tolist() == ['c1', 'c2']
report = r.uns['sctidy']['qc_filter']
assert report['cells'].loc['c3', 'keep'] == False
assert report['thresholds'].loc[0, 'raw_lower'] == 2
assert report['summary']['removed'].sum() == 1
```

## R run_seurat_qc_report.R 入口

```text
preview_seurat_qc(data, *, qc_columns=('nFeature_RNA','nCount_RNA','pct_mt'), batch_column='sample_id',
                  n_mads=4, directions=('both','both','higher'), log_columns=('nFeature_RNA','nCount_RNA'))
filter_seurat_qc(data, *, qc_columns=..., batch_column=None, n_mads=4, directions=..., log_columns=...,
                 return_table=True, overwrite=False, inplace=False)
run_seurat_qc_report(data, *, sample_name='sample', qc_columns=..., batch_column='sample_id', n_mads=4,
                     directions=..., log_columns=..., scatter_x='nCount_RNA', scatter_y='nFeature_RNA',
                     facet_column=None, overwrite=False)
```

三者位于 `sc_qc_filter`，默认值除命名外与 R 相同（R 的 preview/report 默认 `batch_column='orig.ident'`，Python 为 `'sample_id'`，不会把 `orig_ident` 自动复制为 `sample_id`；filter 默认 `None`），只读已有 obs 指标（mt/ribo 百分比由 `sc_qc.add_seurat_qc_metrics` 预先计算，R 脚本本身不算），决策引擎即 `filter_qc(method='mad', missing='drop')`，但不设 min_cells：某 batch 的某指标全缺失时这些细胞被剔除（R：scuttle 缺失→TRUE），不报错。`directions` 长度 1 时循环（字符串等同长度 1）。重复 `log_columns`（R 会重复取对数）、与 qc_table 冲突的列名（`cell_id`、`is_outlier`、`outlier_*`、`missing_*`）明确拒绝。

- `preview_seurat_qc` 返回 DataFrame 而非打印：每指标 × batch（batch 按首次出现序；无 batch 为 `all_cells`）一行，列 metric、direction、scale（`log10(x+1)`/`raw`）、batch、min/median/mean/max（非缺失原值；mean 为 R long-double 算法）、lower/upper（R 显示尺度：log 指标 `10^t - 1`，未启用侧 ±inf）、lower_n/upper_n（Int64）、missing、eval_lower/eval_upper。全缺失 batch 为 NaN/NA，对应 R 打印 NA。
- `filter_seurat_qc` 默认返回 `{'obj_filtered', 'qc_table', 'outlier_cells'}`；`return_table=False` 只返回对象。qc_table 列为 cell_id（R 为 `cell`）、QC 列（含 batch 列，去重）、`outlier_<m>`（MAD 越界或缺失）、`missing_<m>`、`is_outlier`，行序同输入；outlier_cells 为 list。对象携带 `uns['sctidy']['qc_filter']` audit（已有需 `overwrite=True`）。全部细胞被剔除时报错（R Seurat subset 报 No cells found）；`inplace=True` 时先只读判定再提交。
- `run_seurat_qc_report` 返回与 R 列表同键的 dict：sample_name、params（qc_cols、batch_col、nmads、directions 原样、log_cols）、obj_filtered、qc_table、outlier_cells、summary_table、metric_summary_table（n_outliers 含缺失、missing_cells、valid_cells、valid_outliers、fraction，计数为 int）、batch_summary_table（无 batch 为 None；factor 按水平序、字符按 C/码点序、数值升序，同 dplyr group_by）、plots（plotnine：scatter/violin/density，由 `sc_qc_plotting` 生成）。输入不变。R 的 `verbose` 打印及 output_directory/prefix/save_plot/save_table/尺寸参数不提供（不隐式写文件）；需要时显式调用 preview_seurat_qc 并自行保存。
- 与 R 的已知差异：R `summary_table$removed_fraction` 因 tibble 内 `length(outlier_cells)` 指向刚建的单行列而恒为 `1/total_cells`，Python 输出 `outlier_cells / total_cells`（与 R batch 汇总一致）；小提琴/密度图长表为 metric-major（R pivot_longer 为 cell-major），每指标内细胞顺序一致，绘制无差别。字符 batch 的图分面顺序按码点排序，等同 R 在 `LC_COLLATE=C` 下的 ggplot2 排序（其他 locale 可能不同）。

R oracle：`tests/test_seurat_qc_report_r_oracle.py`（legacy Rscript --vanilla，source 未修改脚本；合成 Seurat 对象含 MT-/RPS/RPL 基因、零 counts 细胞、全缺失 batch、恰在阈值上的细胞）。
