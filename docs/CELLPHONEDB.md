# CellPhoneDB 独立统计接口

```python
from sctidy.sc_cellphonedb import run_cellphonedb_statistical
result = run_cellphonedb_statistical(
    adata, source="X", groupby="cell_type", species="human",
    counts_data="hgnc_symbol", database_zip="/absolute/local/cellphonedb.zip",
    n_permutations=1000, threshold=0.1, p_value_cutoff=0.05, n_jobs=1, random_seed=42,
    memory_budget_mb=None,
)
result["means"]
result["provenance"]
```

返回一个 named dict，不强包为单表。当前不接入 facade/pipeline；公开签名与内部导入已增量登记到 API manifest。
统计方法是 CellPhoneDB 5.0.1 `cpdb_statistical_analysis_method` 及其 helper 的直接移植
（`sctidy/_cellphonedb_native.py`，MIT，来源与修改见 `NOTICE.md`、`licenses/cellphonedb/`）；
运行时不再导入 `cellphonedb`，也不需要 geosketch、fbpca、ktplotspy、pyCirclize、biopython、numpy-groupies。
未移植：subsampling（geosketch）、score_interactions、active TF/CellSign 分析、结果文件写出。参考了
原 Python 处理脚本 `cellphonedb_process.py` 的参数验证、TSV 保真检查和稠密内存下界估计。
不做 normalization/log1p/采样、ID 大小写转换、Ensembl 版本剥离或同源映射。
CellPhoneDB 不是 CellChat；组对顺序不是通路或因果方向。

## 输入与尺度

- 接收内存 AnnData 或 ScTidyObject。source 必填：`X`、`layer:<key>` 或 `raw`。
- 复用 `adata.uns['sctidy']['sources'][source]['kind']` 登记接口，要求
  `log1p_normalized`（已有对象测试使用的值）。仅当数据确为非负 log1p
  normalized 表达时由调用方登记；登记是声明，不是数值验证证明。
  `normalized`、`log_normalized`、`counts` 或未知登记均不被猜测为等价。
- raw 使用自身 var 轴；非 raw 来源使用主 var 轴。barcode、gene ID 唯一且非空字面字符串；
  groupby 是非缺失非空字符串列或字符串分类列，不自动字符串化数字。至少两组是适配器范围限制。
- 首批只支持 human；mouse 明确拒绝。`counts_data` 必填 `ensembl/gene_name/hgnc_symbol`，
  精确匹配本地数据库 gene_table，零匹配报错，全部输入基因匹配状态返回 `gene_coverage`。
- barcode/group 含 `|`、tab、换行、纯数字样式（如 `001`），或 pandas 默认 TSV 推断不能保真
  （如 `NA`）时明确拒绝。尚未实现覆盖全部原生结果的可逆映射，绝不静默改标签。
  `id_mapping` 因而是原样 identity 映射；基因 ID 不经过 metadata TSV。
- 拒绝空轴、全零、非有限、负值、bool/complex 表达，以及 backed/lazy 矩阵。

## 参数、内存与文件

`random_seed=42, n_jobs=1` 默认；本版本只支持 `n_jobs=1`，其他值（含 bool）报 ValueError
（见 [DESIGN.md](DESIGN.md) 的 Threading 一节）。整数参数拒绝 bool。CPDB 5.0.1 `shuffled_analysis` 单线程路径以
`round(iterations/100, 0)` 作进度步长，少于51次必报错；为保持与上游合同一致，入口继续明确拒绝，
不静默改 iterations。Notebook smoke 使用60次；这是兼容测试，不足以可靠推断显著性。
置换 RNG 与上游一致：`np.random.seed(debug_seed)` 后每次迭代对 `cell_type.values` 的副本执行全局
`np.random.shuffle`。移植版内部保留了 joblib 分块路径（父进程按块快照全局 RNG 状态，worker 以
`RandomState.set_state` 复现同一序列，结果与单线程逐位相同），但本版本公开入口只允许 `n_jobs=1`，
该路径不经公开 API 启用；并行计划在后续版本开放。组均值使用 float32 顺序累加的 numba kernel，
与 numpy-groupies 单线程（`NUMBA_NUM_THREADS=1`）结果相同。原生 CPDB 会将标签转为 pandas
Categorical 后用 NumPy shuffle 并发出“Categorical shuffle 不保证正确”的警告；移植版保留此行为与警告。
`shuffle_meta`（移植自 `cpdb_statistical_analysis_helper.shuffle_meta`）复制 metadata，
再对 `cell_type.values` 执行 `np.random.shuffle`。对组大小 `(12,12)`、`(1,3,8)`、
`(2,5,9,1)`，分别使用 seed `0,1,2,7,42,123,2026,2**32-1`，
在含未使用类别的 categorical 与 object 对照上共48次独立调用：每次标签 multiset/组计数保持、
原输入不变、标签顺序变化；相同 seed 的 categorical 与 object 输出完全一致。
这些小样本回归没有复现标签损坏，不构成对完整置换分布均匀性的证明，也不能外推到其他依赖版本；
警告本身与 seed 可重复性均不被单独当作统计正确性的证据。
移植后端以 `debug_seed=random_seed` 调用；subsampling、score_interactions 与 debug 输出不在移植范围。finally 恢复 NumPy 全局 RNG；同步调用不提供
并发线程修改全局 RNG 的隔离承诺。

稀疏输入保持到后端边界，移植后端按上游 `to_df().T` 稠密化。
`memory_budget_mb=None` 不施加限制；沿用参数名，但单位统一为 **MiB（2**20 bytes）**，
与 module 6 同名参数一致。提供正有限值时，已知 shape/dtype 后、在表达矩阵的
`np.isfinite`/正负值扫描和后端稠密化之前比较
`cells × genes × max(input dtype bytes, 4) / 2**20`，等于预算时允许继续。
`provenance.estimated_dense_mb` 与 `memory_budget_mb` 同用 MiB，另以 `memory_unit` 明示。
这是单矩阵下界，不是峰值 RSS 或硬限制；后端及隔离拷贝可能需要更多内存。
隔离 AnnData 仅传所选 gene axis，不深拷贝无关 var 列；后端 counts 读取仅使用 `to_df().T`。

数据库必须为显式本地只读 ZIP；无查找、下载、重建或覆盖。验证使用本地 v5.0.0 `cellphonedb.zip`，SHA256
`b726745421b6c8f091f9b464e1d20fc676908d18a6669a969eb08877f6dff07f`。
目录名并不证明数据库发行来源；数据库来源与许可尚未核实，不据此授权分发。
CellPhoneDB 5.0.1 代码为 MIT，其 LICENSE 原文保存在 `licenses/cellphonedb/LICENSE`；数据库 ZIP 的许可与本代码许可分开，仍需使用者自行核实。

移植后端完全在内存中计算，不创建临时目录或结果文件。不接受 output_dir，不自动保存最终结果。原 AnnData、obs/var/uns 和所选矩阵不被修改。

## 返回及科学边界

原样保留后端全部实际键（包括未来新增键），不截断 DataFrame。
常见键：`means`、`pvalues`、`significant_means`、`deconvoluted`、`deconvoluted_percents`、
`CellSign_active_interactions`、`CellSign_active_interactions_deconvoluted`。
**CPDB 5.0.1 在未提供 active TF 时，两个 CellSign 空结果实际为 `pd.DataFrame` 类对象，
不是空 DataFrame 实例；移植版保持此行为（oracle 测试核对），不伪造空表。** 使用前检查 `isinstance(value, pd.DataFrame)`。
另返回 `provenance`、`group_sizes`、`id_mapping`、`gene_coverage` 四个支持表；原生键重名时报错。
显著性 long 表与条形图见下文 helper；完整原生表仍原样返回。

pvalues 是原生未校正置换 p 值，不是 FDR。统计单位是细胞标签置换，不是独立生物学重复。
合成 smoke 与 oracle 只能支持移植统计实现与上游一致及适配器合同，不能验证真实生物结论、数据库完备性或 CellSign 分析。

## 验证

仅使用主环境：

```bash
python -m pytest tests/test_sc_cellphonedb.py tests/test_cellphonedb_native_oracle.py -q
```

`tests/test_cellphonedb_native_oracle.py` 在子进程中运行已安装的 CellPhoneDB 5.0.1
（`NUMBA_NUM_THREADS=1`、`threads=1`，仅作测试 oracle），与移植版在同一合成输入上比较：
真实 v5.0.0 数据库中45条互作（≥10条含复合物，其中一个复合物缺失一个亚基）、一个全零基因与两个诱饵基因；
两个用例 `symbols_4groups`（hgnc_symbol，120次置换）与 `ensembl_3groups`（ensembl，77次置换，
threshold 0.25，pvalue 0.2），移植版以 n_jobs=1 运行（n_jobs=2 断言报 ValueError）。`means`、`pvalues`、`significant_means`、
`deconvoluted`、`deconvoluted_percents` 以 `check_exact=True` 完全相等（最大绝对差 0），
两个 CellSign 键均为 `pd.DataFrame` 类对象。未安装 cellphonedb 或无数据库 ZIP 时跳过
（可用 `SCTIDY_CELLPHONEDB_ZIP` 指定）。

`notebooks/cellphonedb_validation.ipynb` 线性构造合成数据，从真实库选取直接分泌配体/受体边，
每组12细胞，执行60次置换并重复 seed。没有使用远程科研数据或官方 fixture。
单元测试的桩只用于边界/错误注入，不替代原生实现验证。

## 显著互作整理与绘图（py_scripts 移植）

```python
from sctidy.sc_cellphonedb import tidy_cellphonedb_interactions, plot_cellphonedb_interactions
long = tidy_cellphonedb_interactions(result["significant_means"], separator="|")
ax = plot_cellphonedb_interactions(long, top_n=20, ax=None)
```

`tidy_cellphonedb_interactions` 移植 `tidy_significant_interactions`：含 separator 的 `cell_a|cell_b` 列 melt 为 `cell_pair`/`means`，其余列按原顺序保留在前；`interacting_pair` 仅在索引时恢复为列。`means` 经 `pd.to_numeric(errors='coerce')`，非数值、NaN（不显著）与 0 被丢弃；行序为 melt 顺序（cell pair 主序），索引重置。输入已有 `cell_pair`/`means` 列时明确报错（旧函数会产生重复列或 pandas 错误）。返回新 DataFrame，不改输入。

`plot_cellphonedb_interactions` 移植 `plot_cpdb_interactions`：对每个 interacting_pair 取跨 cell pair 的最大显著 mean，pandas `nlargest(top_n)` 后水平条形图（最大者在顶部）。只返回 Matplotlib `Axes`（旧函数返回 `(figure, ax)`；figure 可由 `ax.figure` 取得），可传入现有 `ax`；不 show、不保存。未传 `ax` 时图高随 pair 数自动确定（宽 9 英寸、高 `max(3, 0.35 × pair 数)`），可事后 `ax.figure.set_size_inches(w, h)` 覆盖，或传入自定尺寸的 `ax`。条长是描述性平均表达，不是检验统计量或 FDR。

`validate_cpdb_adata` 未移植：`run_cellphonedb_statistical` 已覆盖其全部检查（ID 唯一非空、标签非缺失、至少两组、表达有限非负且非全零、counts_data 取值），并且更严格（显式 source 尺度登记、TSV 保真）。合成验证 `tests/test_sc_cellphonedb_tidy.py` 以路径导入 py_scripts 原函数，比较同一合成宽表的 long 表（逐列/逐行相等）与条形标签、宽度、图尺寸。
