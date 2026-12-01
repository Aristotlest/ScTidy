# Monocle 2 扩展（ScTidy 扩展，不是 Monocle 2 行为）

本页的五个函数是 ScTidy 在复刻版 Monocle 2 之上**另加的**功能，与复刻部分分开：

- 代码在独立的 `sctidy/monocle2_ext_*.py` 模块中（共享工具在 `sctidy/_monocle2_ext_common.py`）。
- 它们只调用已复刻的函数（`run_monocle2_trajectory`、`build_monocle2_branch_dataset`、`run_monocle2_branch_test`；样本级检验调用与 `run_bulk_limma` 相同的 edgeR/limma 移植），不修改复刻算法，也不改变复刻函数的默认值或输出。
- 它们**没有 R oracle**：Monocle 2 没有对应功能。测试只使用已知真值的合成数据（`tests/_monocle2_ext_synthetic.py`：两次分叉的负二项计数树，加上同形状的无信号噪声数据）。
- 每个结果的 `diagnostics['extension']`（AnnData 中为 `uns[key]['extension']`）都带有同一段声明：这是 ScTidy 扩展；诊断值只描述这一次运行，不能证明存在生物学轨迹。

复刻部分的契约见 [MONOCLE2_PYTHON_CORE.md](MONOCLE2_PYTHON_CORE.md)。

| 函数 | 模块 | 用途 |
|---|---|---|
| `assess_monocle2_trajectory_stability` | `monocle2_ext_stability` | 重抽样稳定性：pseudotime 区间、State 一致性、拓扑一致性 |
| `diagnose_monocle2_trajectory` | `monocle2_ext_qc` | 轨迹 QC 报告：DDRTree 收敛、拓扑、表达空间局部一致性、稳定性、逐基因拟合失败 |
| `add_monocle2_trajectory_to_anndata` | `monocle2_ext_anndata` | 显式把轨迹结果写回 AnnData（默认不修改原对象） |
| `run_monocle2_beam_all_branch_points` | `monocle2_ext_beam` | 在每个分叉点运行复刻版 BEAM，可选并行，另加跨分叉点联合 BH |
| `run_monocle2_sample_pseudotime_test` | `monocle2_ext_sample` | 以生物学样本为重复单位的 pseudotime 趋势检验（pseudobulk limma-voom） |

所有并行参数 `n_jobs` 都必须是显式正整数，上限为可见 CPU 数，不接受 `-1`。并行使用 joblib loky 进程，每个进程限制 1 个 BLAS/OpenMP 线程。在同一 `random_seed` 下，结果与 `n_jobs` 无关（测试中逐元素比对）。所有函数都不自动保存文件。

## 重抽样稳定性

```python
from sctidy.monocle2_trajectory import run_monocle2_trajectory
from sctidy.monocle2_ext_stability import assess_monocle2_trajectory_stability

ref = run_monocle2_trajectory(counts, metadata, ordering_genes=genes, min_cells=5, dimensions=3,
                              root_state='3')
stab = assess_monocle2_trajectory_stability(
    counts, metadata, ref, n_resamples=20, cell_fraction=0.8,
    trajectory_kwargs=dict(min_cells=5, dimensions=3), random_seed=0, n_jobs=4)
stab['summary']; stab['cells'].query('flagged')
```

- 每次重抽样无放回抽取 `round(cell_fraction × n_cells)` 个细胞；若 `gene_fraction < 1`，再抽取该比例的参考 ordering genes。然后**完整重跑**复刻流程。
- `trajectory_kwargs` 必须重复参考轨迹使用的非默认参数。ordering genes、ID、root 和 seed 由本函数设置，传入会报错。
- 根细胞：如果参考根细胞被抽中，就用它；否则用抽中细胞里参考 pseudotime 最小的那个。每次的选择记录在 `runs.root_policy`。
- `vary_ddrtree_seed=True` 时每次使用新的 DDRTree seed，`False` 时沿用参考 seed。
- 比较前，每次的 pseudotime 都除以该次的最大值。State 按多数重叠映射到参考 State。
- 输出：
  - `cells`：入选次数、pseudotime 分位数、IQR、SD、State 一致率，以及显式 flag：`insufficient_inclusions`、`unstable_pseudotime`（IQR > `max_pseudotime_iqr`）、`unstable_state`（一致率 < `min_state_agreement`）、`flagged`。
  - `runs`：每次的 Spearman、Kendall、State ARI、分叉点数、DDRTree 收敛情况、失败原因。
  - `pseudotime_samples`：细胞 × 重抽样矩阵。
  - `summary`、`parameters`、`diagnostics`。
- 单次失败按原因记录，其余照常汇总；全部失败时报错。
- 解释边界：这些数值反映的是对细胞（及基因）子集的敏感度，不是“真实生物学排序”的置信区间。

在合成数据上（6 次重抽样，`tests/test_monocle2_ext_stability.py`）：
- 干净的两次分叉树：Spearman 中位数约 0.94，State ARI 中位数约 0.79，每次都恢复 2 个分叉点。
- 无信号噪声数据：Spearman 中位数约 0.05，State ARI 中位数约 0.20，约 99% 的细胞被标记。

## 轨迹 QC 报告

```python
from sctidy.monocle2_ext_qc import diagnose_monocle2_trajectory

qc = diagnose_monocle2_trajectory(ref, stability=stab, gene_tests={'beam': beam['statistics']})
qc['checks']; qc['flags']
```

`checks` 每行包含 check、value、threshold、flagged 和 note；`flagged` 为 NA 的行只作参考。检查项：

- **DDRTree**：`converged`（因 max_iter 停止时标记）、迭代次数、最后一步的相对目标变化。
- **拓扑**：State 数、分叉点数、终端节点数、最小 State 大小（小于 `min_state_cells` 时标记）。
- **投影误差**：超过中位数 + k × 1.4826 MAD 的细胞比例。只作诊断，不删除任何细胞。
- **表达空间**（使用轨迹自带的预处理后 ordering-gene 表达，以细胞为点做欧氏 kNN，不依赖 DDRTree 嵌入）：
  - kNN 图连通分量数；
  - 邻居同 State 比例的均值；
  - |pseudotime − 邻居中位数| / pseudotime 范围，取中位数；
  - State silhouette。
- **稳定性**（提供 `stability` 时）：Spearman 中位数、分叉点数一致比例、ARI、被标记细胞比例、失败的重抽样次数。
- **逐基因拟合失败**（提供 `gene_tests` 时）：优先读 `status` 列（非 `OK` 计为失败），否则读 NaN 的 `p_value`；有 `reason` 列时按原因计数。

所有阈值都是可调的筛查阈值，不是经过校准的判定线。本函数不过滤、不重拟合任何内容。只有 ordering 而没有 DDRTree 的结果会跳过 DDRTree 和表达空间检查，这些行标为 `not_available`。

## 显式写回 AnnData

```python
from sctidy.monocle2_ext_anndata import add_monocle2_trajectory_to_anndata

adata2 = add_monocle2_trajectory_to_anndata(adata, ref, key_added='monocle2', stability=stab)
```

写入的键：

- `obs['<key>_pseudotime']`、`obs['<key>_State']`、`obs['<key>_branch']`（后两者为 categorical）。
- 提供 `stability` 时，另写 `obs['<key>_stability_flagged']`（nullable boolean）和 `obs['<key>_pseudotime_iqr']`。
- `obsm['X_<key>']`：DDRTree 坐标，列名记录在 `uns[key]['coordinate_axes']`。
- `uns[key]`：principal nodes/edges 表、root、terminal 和 branch 节点 ID，以及扩展声明。

行为约定：

- 默认 `inplace=False`，返回副本；`inplace=True` 修改并返回原对象。也接受 ScTidyObject。
- 不在轨迹中的细胞写 NaN 或缺失值。
- 任何已占用的键都不会被覆盖，需要换一个新的 `key_added`。
- 不会重算轨迹。
- 写出的对象可以用 `write_h5ad` 保存并读回（有测试覆盖）。

## 多分叉点 BEAM

```python
from sctidy.monocle2_ext_beam import run_monocle2_beam_all_branch_points

beam = run_monocle2_beam_all_branch_points(ref, counts, dispersion_function=disp, n_jobs=2)
beam['branch_points']; beam['statistics']
```

- Monocle 2 的 BEAM 每次调用只检验一个 `branch_point`。本函数默认对 `trajectory_graph['principal_branch_nodes']` 中的每个分叉点逐一调用未改动的复刻函数，也可以用 `branch_points` 指定子集。
- 每个分叉点的 `p_value` 和 `fdr`（monocle 的单次调用 BH）与单独调用复刻函数**逐元素相同**（有测试覆盖）。
- 新增列 `fdr_all_branch_points`：对所有分叉点的全部有限 p 值做一次联合 BH；拟合失败的基因保持 NaN。
- `branch_points` 汇总表给出每个分叉点的状态、失败原因、ordinal、分支标签、复制后的细胞数、基因数和拟合失败数。
- 单个分叉点失败会被记录，其余照常运行；全部失败时报错。
- 复刻版 BEAM 要求轨迹根位于 root State 的叶节点上（不会重新定根），所以轨迹应使用 `root_state` 而不是任意的 `root_cell` 来定根。
- 在合成树上，两个分叉点各自最显著的基因分别落在已知的 A/B 程序和 B1/B2 程序中。

## 样本级 pseudotime 趋势检验

```python
from sctidy.monocle2_ext_sample import run_monocle2_sample_pseudotime_test

res = run_monocle2_sample_pseudotime_test(ref, counts, metadata, sample_column='donor',
                                          states=['1', '3'], n_bins=5, spline_df=3)
res['statistics'].sort_values('p_value'); res['units'].query('~included')
```

Monocle 2 的 pseudotime 检验把每个细胞当作独立观测。同一样本的细胞并不独立，这些 p 值描述的是细胞，不是生物学重复。本函数改为以样本为重复单位：

1. 按全体所用细胞的 pseudotime 分位数切成 `n_bins` 个区间；
2. 每个（样本, 区间）单位把原始计数求和，得到 pseudobulk；
3. 对单位做 filterByExpr（`group` 为区间；有条件时为条件 × 区间）、TMM 和 voom（limma 4.0 adaptive span），与 `run_bulk_limma` 用同一套移植；
4. 设计矩阵为每个样本一个固定效应，加上单位平均 pseudotime 的自然样条 `ns(df=spline_df)`（R `splines::ns`），即 limma User's Guide 中带受试者的时间序列设计；
5. 用 eBayes 调节 F 统计量对样条列联合检验，再在保留基因内做 BH。

- `trajectory` 可以是轨迹结果（用 `states` 限定 State，例如一条谱系），也可以是按 barcode 索引的 pseudotime Series。分叉轨迹应限定到一条谱系：不同分支的 pseudotime 不可比。
- `counts` 必须是原始整数计数（genes × cells DataFrame，或带 `gene_ids`/`cell_ids` 的稀疏矩阵）；只使用轨迹中的细胞，`metadata` 需包含这些细胞。
- 细胞数少于 `min_cells_per_unit` 的单位先被排除，之后保留单位少于 `min_units_per_sample` 的样本整体排除；`units` 表逐单位记录 `included` 和 `reason`。至少需要 2 个样本。
- 提供样本级 `condition_column` 时，另加条件 × 样条交互列并只检验交互列。H0 是各条件的趋势形状相同；条件主效应被样本固定效应吸收。参考水平为排序后的第一个水平，每个水平至少 2 个样本。条件在样本内必须恒定。
- `statistics` 每个基因一行：`passed_filter`、`ave_expr`、`f_statistic`（limma `F`）、`p_value`、`fdr`，以及与平移无关的效应量。无条件时为 `trend_range_log2`，即拟合的 log2-CPM 趋势在观测 pseudotime 范围内的最大值减最小值；有条件时为 `trend_difference_range_log2_<level>`，即该水平相对参考水平的趋势差的极差。过滤掉的基因为 NaN。
- `diagnostics['biological_replicates']` 为 True，并记录样本数、单位数、残差自由度、`df_prior` 和模型假设。

合成数据校准（`tests/test_monocle2_ext_sample.py`）：8 个样本，在 pseudotime 上错位分布，各自有基因水平偏移，每个单位另有独立的生物学噪声；240 个零假设基因、60 个信号基因。在 5 个 seed 上：

| 指标 | 结果 |
|---|---|
| 零假设基因 p < 0.05 的比例（本函数） | 4.2%–7.5% |
| 信号基因 BH < 0.05 的检出率 | 100% |
| 同一批零假设基因、细胞当重复的朴素相关检验，p < 0.05 的比例 | 72%–78% |
| 条件交互：零假设 p < 0.05 的比例 / 信号检出率 | 5.0%–7.5% / 90%–95% |

模型假设：给定样本效应后，同一样本的各单位相互独立。样本特异的趋势形状（随机斜率）没有建模。如果存在随机斜率，共同趋势检验会偏松：在每个样本有独立随机斜率（均值 0、SD 0.8）的合成零假设下，p < 0.05 的比例为 20.5%。这种情况需要混合模型，不在本函数范围内。

## 范围外

以下内容**未实现**：

- **随机效应 / 混合模型**（例如样本特异的随机斜率、`duplicateCorrelation`）：样本级检验只用样本固定效应。
- **细胞级检验的样本感知**：复刻函数（BEAM、`run_monocle2_differential_gene_test` 等）仍以细胞为单位，`diagnostics['biological_replicates']` 为 False；样本级推断只由 `run_monocle2_sample_pseudotime_test` 提供。
- **自动离群过滤**：只标记，不删除。
- **缓存或断点续算**：与默认不自动保存的原则冲突。
- **批次感知的 pseudotime**：属于新的方法。
- **额外的 Wald、置换或多种 FDR 方案**。
