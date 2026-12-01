# Python Monocle2：原生预处理、DDRTree 与排序

当前支持 **counts → 预处理 → 显式或自动 NB ordering genes → 真正联合优化 DDRTree → 排序**，
以及直接对已拟合 DDRTree 排序。没有旧 PCA + KMeans + MST 原型、兼容 alias、
算法 fallback 或 `business_equivalence=True`。旧 DE 入口支持固定 size 的分类组 `~celltype` 对 `~1`；新增有界协变量设计入口见文末，
不接受任意公式或完整 R CellDataSet。独立 `monocle2_beam.py` 支持源式分支构造后的 BEAM（见文末）；`monocle2_smooth.py` 提供已验证的固定 size NB 自然样条趋势／组间检验，不是既有 Gaussian GAM 绘图。
端到端入口只调用已有的 `ddrtree.py` 与 `order_monocle2_cells()` 算法，不修改它们。
稳定性、QC、AnnData 写回、多分叉点 BEAM 和样本级 pseudotime 趋势检验是 ScTidy 扩展，不属于复刻范围，见 [MONOCLE2_EXTENSIONS.md](MONOCLE2_EXTENSIONS.md)。

## 原生端到端入口

```python
from sctidy.monocle2_trajectory import run_monocle2_trajectory
result = run_monocle2_trajectory(
    counts, metadata, ordering_genes=["gene_a", "gene_b", "gene_c"],
    min_expression=0.1, min_cells=10, root_cell="barcode",
    n_principal_points=None, random_seed=42, max_memory_bytes=1024**3,
)
```

- counts 为 **gene × cell DataFrame**，或 scipy sparse 加显式 `gene_ids/cell_ids`。
  DataFrame 已带 ID，不接受重复指定；ID 必须唯一非空字符串。
- metadata 按 barcode 集合精确匹配后重排，原 NA、0、State 沿用排序层保护规则。
- 默认只接受有限非负整数实数计数；拒绝 NA/Inf/复数/布尔/负值。
  非整数只能显式 `count_mode='rounded_reference'`：参考 R 的 ties-to-even rounding
  用于 size factor 和 dispersion；检测与最终 log 仍使用原计数，不暗中全面取整。
- 输入及过滤/四舍五入后任何 zero-library cell 均报错，不发明 size factor=1。
- 检测是 `counts > min_expression`（严格大于），保留检测细胞数 `>= min_cells` 的基因。
  ordering genes 若不存在或被过滤，直接报错；不静默退回全部基因。
- `ordering_genes=None` 调用真实分类 NB DE 自动选择层（见下）；显式列表完全跳过 DE，
  不要求组列、不检查未使用的 DE 参数。指定列表只定义集合，保留源表达行序（R setOrderingFilter 语义）。

### 经源码核对的预处理数学

1. 先检测过滤，随后 rounded counts 每细胞总量为 L，
   `size_factor = L / exp(mean(log(L)))`（并非任意总量/中位数替代）。
2. dispersion 候选须满足 `sum(round(counts) > lower_detection_limit) > dispersion_min_cells`，
   默认分别为 0.5 和 1；这是与业务检测阈值不同的、真实生效的源参数。
3. 令 x 为 rounded counts / size_factor，mu=rowMean(x)，var 为 **总体方差 ddof=0**；
   `disp=max(0,(var - mean(1/size_factor)*mu)/mu²)`。零均值不除零，保留实际统计 0，
   不符合候选条件的 empirical/fit 用真 NA，不能把 unavailable 误当作 0。
4. 趋势是 `asymptDisp + extraPois / mu`。独立实现 **Gamma(identity) Fisher scoring**
   而非 OLS、LOESS 或别的 NB 模型；初值 `[1e-6,1]`，只用 empirical/当前趋势比值
   在 `(1e-6,10000)` 的基因，截距下限 1e-6，斜率须正，外循环按 log 系数变化停止。
   零 empirical 留在统计表，但不进入正响应 Gamma 拟合。
5. 默认 `remove_outliers=True`：以 Gamma GLM Pearson dispersion / leverage 计算 Cook 距离，
   大于 `4/候选基因数` 或不在最后有效拟合集的候选基因剔除后，按同算法重新拟合。
   原始 empirical 表不丢异常基因；`dispersion_fit_used/outlier/cooks_distance` 可追溯。
6. 少量/退化基因或无正斜率等导致拟合失败时，`dispersion_fit.status='unavailable'` 并给原因、
   NA 趋势，**不换模型**。指定基因 DDRTree 不依赖趋势，可继续；HVG 函数在趋势全不可用时报错。
   迭代收敛标志也显式返回；不宣称完整 R glm 边界行为逐位一致。
7. reduceDimension 默认变换为选定基因原 counts / size_factor，`log2(x+pseudo_expression)`（默认 1），
   去除非 finite / 零方差行并记录原因，再每基因中心化并除以 **样本 SD ddof=1**。
   `scaling=False` 不中心化、不缩放。`pseudo_expression=0` 产生的非 finite 行明确剔除并记录。
   当前只实现所需 negbin 默认 log 路径，不冒充支持 VST、其他 family 或残差公式。
8. Python `relative_expression=False` 明确禁用 size-factor 除法；已核读的上游
   `reduceDimension()` 没把该参数传给 normalize_expr_data，因此 R 此参数实际上被忽略。
   默认 True 路径一致，非默认路径为修正转发的有意扩展，不宣称严格 R 等价。
9. n<100 时默认每细胞一个主点；n>=100 使用
   `round(200*log(n)/(log(n)+log(100)))`，对应 `cal_ncenter` 和调用分支。
   只有 `n_principal_points` 一个公开覆盖参数，不再制造 ncenter 同义入口。

### 稀疏、预算及返回值

稀疏计数保持稀疏做过滤、总量、均值、平方矩；**仅在指定基因变换时 densify**。
此前检查变换缓冲区预算；真正 DDRTree 调用前再检查其缓冲区估计及排序的二次内存估计。
预算为每阶段分配估计而非进程 RSS 硬上限，不是大规模 sparse DDRTree 承诺。
不修改输入、不自动存矩阵或其他文件。

返回既有 `cells/nodes/edges/...`，加 `feature_stats`（所有原基因，含过滤状态）、
`size_factors`、实际 `ordering_genes`、`dispersion_fit` 系数及诊断、`ddrtree` 真拟合结果、
`preprocessing` 完整 named dict（过滤后 counts、ID、metadata、选基因 expression、
请求列表、剔除原因、检测统计及参数）。backend 诊断固定描述实际联合优化，不能选择替代模型。
metadata 保留旧列与 State 的行为见下文。

### 显式 HVG 工具（非 DE，由自动选择层消费）

```python
from sctidy.monocle2_preprocessing import prepare_monocle2, select_monocle2_hvgs
prepared = prepare_monocle2(counts, metadata, ordering_genes=known_genes)
hvgs = select_monocle2_hvgs(
    prepared['feature_stats'], mean_expression_cutoff=0.1,
    dispersion_threshold_multiplier=1, relax_if_fewer_than=50,
)
```

条件是均值 >= cutoff 且 empirical >= multiplier × fit。默认不放宽；
显式 `relax_if_fewer_than=50` 才模拟 R 业务封装的一次“双阈值减半”，返回有效阈值与 relaxed 标志。
它本身不做差异检验、不提供 p/q 值。自动选择层另行计算真实 NB likelihood/LRT/BH。

### 分类组 NB DE 与自动 selection

```python
from sctidy.monocle2_differential import run_monocle2_differential_gene_test, select_monocle2_ordering_genes
stats = prepare_monocle2(counts, metadata, ordering_genes=None, min_cells=2)
selection = select_monocle2_ordering_genes(
    stats, cell_type_column='celltype', mean_expression_cutoff=0.1,
    dispersion_threshold_multiplier=1, max_variable_genes_for_de_test=2000,
    adjusted_p_value_cutoff=0.05)
result = run_monocle2_trajectory(
    counts, metadata, ordering_genes=None, cell_type_column='celltype',
    min_cells=2, max_variable_genes_for_de_test=2000, random_seed=42)
# 独立单检验 API：sf 为 barcode 索引 Series，trend 接受标量 raw-rounded mean。
de = run_monocle2_differential_gene_test(counts, metadata, cell_type_column='celltype',
    size_factors=stats['size_factors'], dispersion_function=trend)
```

- 元数据和 size factors 按 barcode 对齐，不按位置猜标签；拒绝 NA 组，不删除任何细胞。
  字符串标签明确作为分类；数字须显式 pandas categorical，未观察类别不计入 df。
- 上游 `diff_test_helper` L25–42 与 `calculate_NB_dispersion_hint` L558–574 亲自核实：
  alpha = `disp_func(mean(round(raw)))`；并非 normalized mean、empirical dispersion 或最大值。
  响应 y=`round(raw/size_factor)`（relative_expression=True），否则 y=`round(raw)`。
  注意预处理自身的 rounded/raw 先后次序与此不同，不能偷换成 raw+offset。
  NumPy rint 与 R round 都为 ties-to-even；非整数须显式 rounded_reference。
- size r=1/alpha 固定，两模型共享该值。单个组的 score 为
  `r*sum(y-mu)/(mu*(r+mu))`，故正均值 MLE 为该组 y 算术平均；零均值组在 mu→0
  取得边界 supremum。null 为总体平均。按 NB 对数似然比较，组合项相消，
  `LR=2*(logL_full-logL_null)`，df=实际组数−1，p 用 chi-square survival function。
  此证明只适用等权固定 size 的分类截距模型，不支持一般公式/offset/IRLS/估计 size。
- 仅全零响应直接 LR=0、p=1；raw_rounded_mean=0 但响应非零时源 hint 为 NULL，采用 VGAM 默认 size=Inf 的 Poisson-limit 似然并标注 `source_default_size_infinite`（不是用户 alpha≤0 的回退）；全零响应的两模型有相同 supremum，
  不伪造 dispersion/size（均 NA）。常量响应 LR=0。正 raw 对应 alpha=0 的 Poisson 极限
  **不支持**；alpha≤0、非有限或无法求 hint 时 p/q/LR 保持 NA，简短 reason，不换算法。
  LR 只有微小负舍入允许截到0，非有限/明显负数不可评估。
- 返回 DataFrame 以 gene_id 为索引，包含所有检验候选行及 LR/df/p_value/fdr/mean/
  raw_rounded_mean/dispersion/size/reason。仅在成功 finite p 的完整候选集合上 BH，
  失败 NA 不参与且仍保留；绝不先筛显著再校正。此处是轨迹 ordering 筛选，不是患者层面研究推断。
- 自动选择：HVG 按原 feature 表行序；少于50双阈值仅折半一次并警告、记录有效值。
  无 HVG 明确失败；超 cap 时按 empirical dispersion 递减、稳定 tie 排序取前 cap，
  cap 不改变原 HVG 表。q < cutoff 选择；无显著取**原 HVG 顺序前1000**。
  单组或所有检验不可用时警告并用全部 HVG（DE 表仍 NA），不冒报成功。
  趋势不可用明确失败；变换后无可用基因或维数不足继续由原入口明确报错。
- `run_monocle2_trajectory` 结果另含 R 同名 `summary`：`n_cells`、`n_genes`、`n_cell_types`
  （R `length(unique())`，NA 计一类）、`n_ordering_genes`。R oracle
  （`tests/test_monocle_trajectory_r_oracle.py`，monocle 的 `diff_test_helper` epsilon 0.1→1e-12）
  核对 HVG 顺序、DE 基因顺序、q 值（rtol 1e-10）、ordering 基因集合与 summary；
  R 默认 epsilon=0.1 的 q 差异保持为已记录边界，不模拟。
- runner 返回完整原 feature_stats、完整候选 differential_test、highly_variable_genes、
  ordering_selection（候选/有效阈值/policy/参数）、实际 ordering_genes 和既有 cells/nodes/edges/seed。
  显式模式 DE/HVG/selection 为 None；原 metadata 的 NA/0 保持。无自动保存。
  为冻结预处理数学，自动路径先 statistics-only，再按选中 genes 调原变换（重复计算统计，未另造拟合）。

### 对照证据与明确差异

上游 DESCRIPTION 2.9.0
声明 Artistic-2.0，已核读许可；独立数学复写、未 copy 大框架。参考 SHA256：
- differential-expression：`7de1471c29da36134e91b354f17cd90138ce39baae044e2d22d32c2ae443f871`
- expr-models：`f2721efa86d01e07077be1e8a551e4977f4d51ceceff26243d33305683ba3a7d`
- 业务 R wrapper：`d754a0dc453bbef1f631caab18c45af5309ba14883970538cbe520e74daa5a7b`

R 4.4.3 / VGAM 1.1.14，对2/3组、relative TRUE/FALSE、半偶/零组/全零24组比较：
解析 LR 与收紧 epsilon=1e-10 的 VGAM 最大绝对差 3.92e-10。
直接调用真实上游 helper（epsilon=.1）也比了响应/hint/BH：最大 p 差0.018415、q差0.027622，
来自上游宽松迭代停止而非同一个精确数值结果；不声称完整 VGAM 等价，阈值附近选择可能不同。
Python BH 在四个完整候选集上与 R p.adjust 对同一 p 数组一致。边界零组用解析 supremum，
不是复刻有限 log-link 参数的迭代行为；chi-square 近似不保证小样本或边界的精确校准。

### 预处理参考、许可及验证范围

先核读 Artistic-2.0 许可和源文件哈希，再独立数学复写，未大块复制 R。
公开参考 `cole-trapnell-lab/monocle-release/master/R/{utils,expr_models,CellDataSet,methods-CellDataSet}.R`
及 order_cells 参考。上游 DESCRIPTION 是 2.9.0，
隔离执行的对照是 monocle **2.34.0** 原函数，这两者不混称一个版本。
公开仓库 LICENSE URL 返回 404；许可声明读取 DESCRIPTION，本地 R share/licenses/Artistic-2.0
核读许可全文并保存证据；没有因此安装或修改任何依赖。

`tests/test_monocle2_preprocessing.py` 覆盖独立手算、稀疏一致、输入不变、检测和过滤对齐、
gene/cell 置换、异常计数/ID、真实 NA/0、显式非整数、预算、HVG 阈值与真实 DDRTree/plotnine.draw。
R 合成 fixture 对照了原 size-factor、empirical、Gamma/Cook、estimateDispersions 最终趋势和
log2/样本 SD 缩放摘要，未保存表达矩阵文件。不是完整 R/VGAM 等价验证。
可运行 `examples/monocle2_trajectory_example.py`；无真实科研数据、无自动保存、无 R 生产依赖。

## 入口及输入

```python
from sctidy.monocle2_trajectory import order_monocle2_cells
result = order_monocle2_cells(
    ddrtree_result, metadata, cell_ids=barcodes_in_Z_column_order,
    root_cell="barcode",  # 或 root_state=首次排序整数 State；两者互斥
    reverse=False, max_memory_bytes=1024**3,
)
```

- `ddrtree_result` 是包含 `Z`（维度 × 细胞）、`Y`（维度 × 主点）、
  `edges`（K−1 × 2，零起点整数端点）的 mapping。可直接消费独立 `ddrtree()` 返回值。
  只需这三个字段，不读取 `stree` 的平方距离猜测连接。
- **必须显式提供 cell_ids**，可作为参数或结果内同名字段；两处均提供时必须一致。
  其顺序描述 Z 列，绝不从 metadata 顺序推断 barcode。
- metadata 为唯一非空字符串 barcode 索引的 DataFrame，barcode 集合须精确匹配，允许重排。
  不丢行，不过滤 NA 或 0，不修改输入。输出细胞顺序始终是 Z 列顺序。
- Z/Y 必须有限实数，两轴一致，至少两个细胞、两个主点；支持一维与更高维。
  非整数边、负端点、越界、重复边、自环、循环、非树均拒绝。
- dense 投影/细胞距离矩阵和潜在 N×K lineage 长表有保守内存预检，超预算直接报错。
  此为分配估计而非 RSS 硬上限，不是 sparse/scalable ordering 实现。

## 已核读的源行为（不要用任意主点最短路替代）

参考公开 `cole-trapnell-lab/monocle-release/master/R/order_cells.R`：
`extract_ddrtree_ordering` L898、`select_root_cell` L961、`orderCells` L1063、
`project2MST` L1584、线段辅助 L1677。
order_cells 参考脚本 SHA256：
`3b928527e1678242c6c111ca0d21e1f836f4b3a8b705631148e8024d4dc238c5`。
同一上游 master DESCRIPTION 声明 Version 2.9.0、License Artistic-2.0；数学部分独立复写，
未 vendoring 或大块翻译 R 实现。可变 master 的源码字节以该 hash 固定；不宣称覆盖所有 Monocle2 版本。

1. nearest principal vertex 用 Z 到 Y 欧氏距离，等距取第一个索引。
2. 每细胞仅检查 nearest vertex 的 incident edges。nearest vertex 是叶时投影到**无限直线**，
   允许 alpha < 0 或 > 1；内部主点用截断线段。多个投影同距按邻居索引选第一个。
3. 对投影点 P 的所有细胞对计算欧氏距离；最小**非零**距离为 offset，
   所有非对角距离都加 offset，随后在这个完整细胞图上构造 MST。
   重合投影间真实距离仍是 0，但 ordering distance 是 offset。
4. `extract_ddrtree_ordering` 在输入树上 DFS，pseudotime 累加父边距离。
   全局 State counter 从 1 开始，父节点无向 degree > 2 时对当前访问节点加 1；
   **不是每主点一个 State，也不是 parent_state + 1**，回溯时不复位全局计数器。
5. **orderCells 的双图切换**：先对主图做 ordering；project2MST 后切换到细胞 MST，
   挑与主根 nearest vertex 对应的首个叶细胞，必要时用细胞图 diameter fallback，
   重新提取细胞 pseudotime。首次调用最终 `State` 却取**主图 ordering 的 State 按 nearest vertex 映射**，
   不使用细胞 MST DFS 的 State；随后恢复主图。提供 root_state 时不重写已有 State。
   因此源行为不是“最终所有字段都由同一细胞图得出”。
6. root_state 的源选择使用既有 State 候选的 Z 空间局部 MST diameter 路径。
   若旧根在该 State 则取路径上最小旧 PT，否则最大旧 PT，再映射到主点。

## root / reroot 与明确偏差

- `root_cell` 精确指定本次**细胞 MST**的根，该 barcode PT=0；主图 State / branch 则以其 nearest
  principal vertex 为主图根。这是相对 R 不暴露显式 root_cell 的有意扩展，不冒充生物学起点。
- 未指定根时，使用主图**欧氏边长加权 diameter**的一个端点，再按上述叶细胞映射策略；
  `reverse=True` 选择另一个主图端点，而非 `max(pt)-pt`。diameter 复现 igraph `get.diameter`
  （monocle select_root_cell）：按顶点序扫描源点，Dijkstra 以 1.0 为起点累加（结尾再减），
  仅当离心率严格更大时替换源点，路径为源点 → 最远点（等距取较小索引）。
  图根、实际细胞根和策略均记录。某些退化情况下 reverse 可以落到同一细胞根，不能保证生物学反向。
- `root_state` 总是基于**本次默认初次 ordering**，不读 metadata 旧 State。
  选根后保留该初次 State，另有 initial_State 可追溯。为避免语义歧义，reverse 不能与显式根一起用。
- reroot 只需对同一 DDRTree 结果再次调用，不重新拟合；实现会重算投影/MST，不提供缓存对象。
- 不复刻源 `cells_mapped_to_graph_root <- root_cell_idx` 的主点索引冒充细胞索引 fallback；
  无匹配叶时明确用细胞加权 diameter。root_state 的源 fallback 在细胞图/主图索引间有歧义，
  本实现同样用明确的细胞 diameter，而非伪造严格一致。
- 无向边端点/行顺序统一规范化；DFS 邻居索引排序；细胞 MST 直接调用 python-igraph Prim
  （`Graph.Full(n).spanning_tree`，与 monocle `minimum.spanning.tree(graph.adjacency(...))` 同一 C 例程），
  等权（例如同一主点上的投影均为 min-nonzero offset）由 igraph 堆决定；显式零权边保留为真实边。
  R oracle（`tests/test_monocle_trajectory_r_oracle.py`，2026-11-22）把 R 的 Z/Y/MST 输入
  `order_monocle2_cells`，Pseudotime（rtol 1e-10）、State、根细胞和分叉点与 R 完全一致；
  端到端在 R 的 DDRTree 迭代数下也一致（见 DDRTREE.md）。节点/细胞重编号在**等距边界**可能改变投影、MST、
  State 边界，不承诺无条件置换不变；非 tie fixture 以分区而非编号比较。
- 零长主边保持连通。源叶直线投影在零长边会除零；这里明确投到端点、alpha=0，并报告次数。
  局部 root_state MST 同样保留零边，不像 R adjacency 自动丢掉零权连接。
- **全部投影重合直接报不可评估**：源 min(nonzero) 为空退化；不人为发明 epsilon 或 PT 顺序。

## 输出合同：多结果 named dict，无自动保存

- `cells`：metadata 原列，加 `cell_id`、Z 坐标 x/y（额外维度 dim_3…）、
  `pseudotime`、`State`、`initial_State`、`cell_tree_State`、`branch`、`parent`、
  `projection_error`、`geometric_pseudotime`。State 按上述源双图规则；cell_tree_State 明确是最终细胞图 DFS counter。
- metadata 与生成字段冲突时，原列移动到 `metadata:<列名>`，再次冲突继续加前缀，
  `diagnostics.metadata_renames` 记录映射。原 NA、0、类别列不会被结果覆盖丢失。
- `nodes` / `edges`：**主图**，节点 ID `Y_1…`、坐标、degree、类型、按本次主根重算的 State；
  边 source/target、真实欧氏 length、branch segment。root_state 时 nodes.State 可与 cells 的保留初次 State 不同。
- `projections`：barcode 索引，nearest_vertex、规范化 source/target、**未丢失的 alpha**、
  投影坐标、垂距。alpha 描述 source→target，线性外延时可在 [0,1] 外。
- `cell_tree`：**投影细胞 MST** source/target barcode，真实 `length`，
  `ordering_distance=length+offset`。pseudotime 沿这个树累计排序距离；
  geometric_pseudotime 是同一路径的真实长度总和，绝非主图 geodesic。
  PT 不归一化，保留路径单位；offset 对每个经过的边增加一次，对细胞排名也可能有影响。
- `branches`：主图以根/分叉/叶为端点的 maximal segment，branch 标识 start/end；
  `cells.branch` 是投影所在拓扑段，精确落根/分叉点用 `junction:Y_*`。
  它不是 terminal lineage、State 或 BEAM 的别名。
- `lineage_membership`：cell_id / terminal_node 长表，基于**主图投影所在边的远端子树**；
  根及分叉点属于所有下游 terminal lineage，共享主干可出现多行。这是 membership，不是复制表达数据。
- `trajectory_graph`：两套图的根、初次根、主图分叉和终端、连通分量。
- `parameters` / `diagnostics`：root 参数、实际策略、offset、内存估计、退化计数、metadata 重命名、
  tie policy、已知偏差及 `r_strict_equivalence='not_claimed'`。

**源算法风险必须保留**：欧氏投影细胞 MST 可以跨越空间接近的不同主图邻支，形成主图没有的捷径。
因此主图 branch/lineage 与细胞 pseudotime 路径不一定一致。这是明确记录的源方法风险，
不是通过把 PT 改成主点最短路“修复”的理由；有独立近邻支 fixture 验证这种情况。

## 验证和下游

`tests/test_monocle2_trajectory.py` 重写旧四项无效测试；另有独立解析 fixture
`tests/test_monocle2_ordering_reference.py`。覆盖直线/分叉/多叉、叶外延/内部线段/incident 限制、
重复节点及投影、显式根/初次 State reroot、方向/非 tie 节点变换、metadata 重排/冲突及输入不变、
非法树与值、内存预算、真实独立 DDRTree 合成 end-to-end 和一次既有 plot.draw()。

可运行示例 `examples/monocle2_ordering_example.py` 不保存文件，显式构建
`prepare_monocle_trajectory(coordinates, metadata, nodes=..., edges=...)` 后消费既有绘图函数。
专项测试通过不等于 R 完整严格等价或完整 Monocle2。
`docs/DDRTREE.md` 中的历史原型说明不能作为新 API 使用说明。
本模块位于 `sctidy` 包内（`pip install .`），无须改打包或依赖。

## 固定 size NB 自然样条趋势与组间模型（新增独立模块）

```python
from sctidy.monocle2_smooth import fit_monocle2_gene_trends, compare_monocle2_smooth_groups
# raw: gene × barcode DataFrame；metadata: barcode 索引，含 pseudotime/group。
common = dict(size_factors=sf, dispersion_function=dispersion_trend, df=3)
trends = fit_monocle2_gene_trends(raw, metadata, **common)
overall = compare_monocle2_smooth_groups(raw, metadata, groupby='group',
                                       test='overall', **common)
interaction = compare_monocle2_smooth_groups(raw, metadata, groupby='group',
                                           test='interaction', **common)
# 用户自己选择输出/保存；接口不写文件，也不先筛基因再 BH。
stats = interaction['statistics']
selected = stats.loc[stats.fdr < .05]
```

### 三个检验，不能混称

- 趋势：full `~sm.ns(PT,df=3)`，reduced `~1`。
- 组整体差异 `test='overall'`（默认）：full `~sm.ns(PT,df=3)*group`，
  reduced `~sm.ns(PT,df=3)`；同时检验组主效应和 interaction。
- 仅交互 `test='interaction'`：同一 full，reduced `~sm.ns(PT,df=3)+group`；
  允许 constant log-scale group offset，只检验曲线形状交互。不是组整体差异的别名。
- df 公开且生效；默认3。所有组在 pooled PT 上构造**同一个冻结的**样条基，
  不在各组分别选 knots 再声称 nested。设计矩阵真实 rank 决定 LRT df，核验 reduced 的列空间嵌套。
  秩亏不偷偷删列；不足细胞/覆盖、零检验 df、非嵌套都保留 NA/reason。

### 源模型与数值实现

实际读取 legacy R 环境中的 VGAM 1.1.14 `sm.ns`：内部 knots 是 df−1 个 type-7 分位数，
边界各重复4次构造三次 B-spline；去掉第一列后，边界二阶导约束的完整 QR 给自然样条零空间。
`NaturalSplineBasis` 独立数学复写，df=1/3/4 的坐标和边界预测与 R fixture 比较。
重复 knots/碰边 knots、少于 df+1 distinct PT 明确不可评估，不改用别的平滑器。
不是 mgcv penalized/shrinkage GAM，也不是既有 Gaussian GAM/LOESS 的检验包装。

`fit_monocle2_fixed_size_nb_glm(X, y, size)` 为下一批共享内核：无惩罚 log-link、固定 size，
以 NB 完整 log likelihood、score、observed information 作 Newton＋回溯；
设计矩阵 QR 正交化只改善坐标尺度，不改统计模型。没有有限参数上界、没有拟合均值 clip；
同时检查 score 和预测线性尺度 Newton step，防止边界处 score 趋零被误报有限 MLE。
返回迭代、score norm、收敛标志、系数、训练 fitted、完整 loglik；失败不返回假系数。

响应严格沿用前批 `round(raw/size_factor)`，`relative_expression=False` 才是 `round(raw)`；
不是 raw count＋offset。dispersion hint 严格取 `dispersion_function(mean(round(raw)))`，
每基因 r=1/alpha 固定且 full/reduced 共用。alpha≤0（包含0）、非有限或 hint 不可用留 NA；
不猜 size=1，不切 Poisson。只有 raw-rounded mean=0 但归一化响应非零时使用源默认 size=Inf，
记录 `source_default_size_infinite`，独立内核显式支持该 Poisson limit。
全零响应的 full/reduced 有相同 supremum，LR=0/p=1、预测0，size/alpha 留 NA，
`converged=False` 不谎称有限系数 MLE。组模型中某组 zero-only 而别组非零时，
`zero_only_group_boundary`、LR/p/q 为 NA，组和零观测不删除，不把边界 chi-square 当作正常成功。
常量正响应可拟合；若减法出现负 LR（包括浮点误差）保守留 NA，不 clip 成显著值。

### 输入输出与 plotnine

计数 DataFrame 自带 ID；稀疏矩阵需显式唯一字符串 `gene_ids/cell_ids`，逐基因 densify，
在任何 sparse float cast 和 duplicate summation 之前拒绝 complex/bool/负值/NA/Inf。
小数只有 `count_mode='rounded_reference'` 显式允许，NumPy/R ties-to-even。
metadata 和严格正 sf Series 按 barcode 集合精确匹配并重排，不修改输入；
缺失 PT/group/sf/counts 拒绝，不静默删除协变量缺失的细胞；无关 metadata 中 NA/0 原样保留。
字符串或显式 categorical 组，unused categories 不计组数；不把数值组标签偷当 slope。

返回 named dict：
- `statistics`：所有输入基因，mean/raw_rounded_mean/dispersion/size/LR/df/p_value/fdr/reason、
  full/reduced convergence 与 loglik。BH 在所有成功 finite p 后进行，失败 NA 保留。
- `predictions`：`gene_id/pseudotime/group/fitted_mean` 长表，是本次 NB full 模型预测，
  仅训练范围内，分组预测进一步限制在各自实际 observed coverage 内。不做区间外推或置信区间。
- `observations`：`gene_id/cell_id/pseudotime/group/raw_count/response` 长表，真实0不删。
- `models`：各基因 full/reduced 参数和诊断；`basis`：冻结 knots/boundary/QR transform；
  `design`：full/reduced 实际矩阵及 barcode 顺序；`parameters/diagnostics` 明确模型及政策。

`examples/monocle2_smooth_example.py` 从合成 counts/PT/groups 跑两个接口，
用 `geom_point` 加 `geom_line(data=result['predictions'])` **实际 draw** 两张图后关闭；
不使用 `geom_smooth` 重新拟合 Gaussian 来冒充 NB 曲线、不自动保存。
轨迹结果可直接取参数，无需再建 workflow：

```python
p = trajectory['preprocessing']
coef = trajectory['dispersion_fit']['coefficients']  # 先检查 status=='ok'
dispersion_trend = lambda mean: coef['asymptDisp'] + coef['extraPois']/mean
raw = p['counts']  # 若为 ndarray，先用下面 IDs 构造 DataFrame
# 稀疏路径；DataFrame 路径不再传重复 IDs。
r = fit_monocle2_gene_trends(raw, trajectory['cells'],
    gene_ids=p['gene_ids'], cell_ids=p['cell_ids'],
    size_factors=trajectory['size_factors'], dispersion_function=dispersion_trend)
```

### 验证范围、许可与下一批界线

仅合成数据；R 4.4.3/VGAM 1.1.14
离线作参考，生产无 R 依赖。df=1/3/4 basis／边界 prediction 最大误差约1.8e−15；
非线性、两组无交互／有交互及不等 coverage 的紧容差 epsilon=1e−12 VGAM 对照，
LR 最大误差约1.1e−12，训练 fitted mean 最大差4.83e−7。原 epsilon=.1 单独比较，
LR 最大差0.04471、交互 p 最大差0.010805；不假称严格 VGAM/mgcv 等价。
上游 fit_model_helper 的失败后换 family fallback 没有复刻，本接口失败明确 NA。

独立数学复写，未 vendoring R 框架。已核读 Artistic-2.0 全文；参考 URL：
- https://github.com/cole-trapnell-lab/monocle-release/blob/master/R/differential_expression.R
- https://github.com/cole-trapnell-lab/monocle-release/blob/master/R/expr_models.R
- https://github.com/cole-trapnell-lab/monocle-release/blob/master/R/BEAM.R （仅下一批接口参照）
- https://cran.r-project.org/src/contrib/Archive/VGAM/VGAM_1.1-14.tar.gz （实际函数从已装包读取）

已读本地源 SHA256：differential `7de1471c29da36134e91b354f17cd90138ce39baae044e2d22d32c2ae443f871`，
expr `f2721efa86d01e07077be1e8a551e4977f4d51ceceff26243d33305683ba3a7d`，
BEAM `5e856ded8359608aa45e6adc05c3107d0ea6dd138d4fe340638603747f96906a`。
实际 `sm.ns` 打印（含包运行时 bytecode 地址，不是上游稳定文件 hash）保存于本地验证证据（不随包分发）；
语义源另存去 bytecode 的 body hash，见 SOURCES.md。
此处**未实现 BEAM**、分支选择／祖细胞复制／重加权、任意 formula、患者随机效应或完整 CellDataSet。
卡方与 BH 是细胞级模型推断，不保证小样本/边界/轨迹选择后检验的精确统计校准。

## BEAM 独立接续批：源式分支构造 + NB 自然样条 LRT

前节“未实现 BEAM”指 smooth 批；本节为之后的独立接续实现，未修改任何 smooth、DDRTree、排序、DE 算法。

```python
from sctidy.monocle2_beam import build_monocle2_branch_dataset, run_monocle2_branch_test
# trajectory 为已有 order_monocle2_cells 或 run_monocle2_trajectory 结果
branch_data = build_monocle2_branch_dataset(
    trajectory, counts, size_factors=size_factors,
    branch_point="Y_3", progenitor_method="duplicate",
    branch_labels=["fate_A", "fate_B"], stretch=True,
)
statistics = run_monocle2_branch_test(branch_data, dispersion_function=lambda mean: a + b / mean)
predictions = statistics.attrs["beam_details"]["predictions"]
```

- `run_monocle2_branch_test`（R `BEAM` 对应）是唯一检验实现。返回全基因 DataFrame，
  包含 LR/df/p_value/fdr、hint、两模型 loglik、收敛和简短原因；模型、设计、预测在明确的 attrs 中。
  无 S4、自动保存、重拟合轨迹或自动换根。先调用明确的 dataset 入口，避免隐藏复制。
- runner 可直接传给 dataset：省略 counts 时使用 preprocessing 中**已检测过滤**的 counts、IDs 和 sf。
  显式传入原始 counts 则统计所有给定行，包括未检测基因；本模块不额外检测／过滤。
  dispersion_function 必须显式给定；runner 拟合成功时可从
  `trajectory['dispersion_fit']['coefficients']` 提取 asymptDisp、extraPois 组成 `a+b/mean`，
  不沿用原每基因 alpha。失败趋势不能伪造默认 alpha。
- branch_point 支持本实现局部 **1-based ordinal 或 node ID**，对照表为
  `branch_data['topology']['branch_points']`，不宣称与 R 或另次拟合编号相同。
  与 branch_states **互斥**；均省略时取 ordinal 1。分叉方向依既有 principal_root。
- point 模式删 junction，识别不含 root 的两个组件，分别加 root→junction 路径。
  祖细胞是两路径 cell 集交集，**含 nearest_vertex 映射到 junction 的 cells**；
  不用 projected cell_tree 或 lineage_membership 快捷替代源 principal-tree membership。
  三向下游分叉显式拒绝，不把第三支合并到另一支；point 模式每个向后组件可含更深分叉。
- branch_states 模式按每个 State 的原 cell 顺序取第一个映射至 degree-one 的末端叶，
  按源取 root 路径，仅该路径的 nearest_vertex cells 入选，实际核实两个不同叶具有同一 binary 分叉。
  未知 State、单枝、非末端 State、三叉均拒绝。labels 顺序与所选路径一一对应，不读表达／类别猜标签。
- 上游根取 root cell 所在 State 内映射到的第一个 principal leaf。本实现核对它必须与既有
  principal_root 一致，且 root 为 leaf；不一致显式拒绝。排序层若保留 initial State，可能触发此限制。
- duplicate 按 path 1、path 2 分块，每块先完整祖细胞，再各支非共有 cells。复制 raw、sf、全部 metadata，
  `original_cell_id` 映射、unit `beam_weight`；不把原 barcode 重复当生物重复。生成 ID 与原 barcode 冲突时加前缀。
  sequential_split 则按共有 cells 的 PT 稳定排序交替分配，**额外**把最低 PT root 复制给第二支，
  不是随机一半、也不是只复制 junction。
- stretch anchor=max(common PT)，两路径最大 PT 分别为 M_i，共同 M=max(M_i)：
  distal PT=(PT-anchor)*(M-anchor)/(M_i-anchor)+anchor，随后所有选中 cells PT 乘 100/M。
  **不减 root PT**；非零起点不会变成零。原 `pseudotime` 原封保留，模型只读 `beam_pseudotime`。
  无祖细胞、无末支 cells、M_i<=anchor、非有限值明确拒绝。原 State／root 不改。
- 返回 native named dict：CSR counts、完整 metadata、size_factors、gene_ids/cell_ids、
  original_cell_mapping、topology（路径／分叉／祖细胞）、parameters（实际参数／anchor／maxima）和 diagnostics。
  Branch、original_cell_id、beam_pseudotime、beam_weight 同名输入 metadata 改名至 metadata: 前缀并记录。
- 构造后调用已验证的 smooth 公开组间接口，**full ~sm.ns(PT,df=3)*Branch，reduced ~sm.ns(PT,df=3)**，
  包含 Branch 主效应 + interaction，绝非 interaction-only。response=round(raw/sf)，
  每个基因 hint=dispersion_function(mean(round(复制后 raw)))。BH 在显著性筛选之前。
  共享内核的 all-zero boundary 返回 LR=0/p=1 并记录原因；不可拟合基因保留 NA 和原因。
- `identify_monocle2_branch_genes(..., state_values=[s1,s2], branch_point=...)` 返回
  gene/mean_group1/mean_group2/log2_fc/fdr/preferred_group/significant/color_group。
  原细胞的 raw/sf 均值和 pseudocount 描述所选两个 State；q 来自独立 branch-point duplicate BEAM，
  两者来源刻意分开，State 不偷偷变成 BEAM 路径选择。默认 pseudocount=.1、FC=1.5、q=.01，严格不等号。
  2026-11-22 起按 R `compare_monocle2_groups.R` 代码复刻：`state_column` 按 R `as.character` 相等匹配；
  `genes` 给定时先把分支数据集限制到这些行（唯一、存在、按请求顺序），BH 只在该子集内；
  拟合失败（`run_monocle2_branch_test` 本身仍为 NA）在此 wrapper 内按 monocle FAIL 约定记 fdr=1（R qval=1），
  失败基因与原因见 attrs `failed_genes`/`failure_reasons`。详见文末 R 对照节。
- 独立数学复写；源 BEAM.R SHA256
  `5e856ded8359608aa45e6adc05c3107d0ea6dd138d4fe340638603747f96906a`，
  https://github.com/cole-trapnell-lab/monocle-release/blob/master/R/BEAM.R ，Artistic-2.0。
  未移植 R 框架，不扩展 calABCs/calILRs／热图／任意公式／患者级推断。

### 实测与边界

对照运行了实际的
`monocle::buildBranchCellDataSet`，仅在本地函数副本将 `nei` 改 `.nei`。
四种 duplicate/sequential_split × stretch on/off 的 counts、barcode、原 ID、Branch、State 完全一致；
PT 容差 1e-13，sf CSV 序列化容差 1e-14。另有 State 路径正反序实测。
实际 `branchTest` 原调用因 igraph 的已废弃 nei 失败；局部 environment 注入兼容 builder 后成功，
其 p/q 与默认 VGAM 对照完全一致。VGAM epsilon=1e-12 与 Python 全／简模型 loglik 最大差
6.83e-13、LR 最大差 1.68e-13、p/q 最大差 2.66e-14；源默认 epsilon=.1 的 p 最大差 .05160、
q 最大差 .01676，单列记录，**不宣称默认容差逐值 R 等价**。
已有专项及前批 164 项回归通过；合成 raw→现有 ordering 输出→真实分支构造→NB→plotnine draw
见 `examples/monocle2_beam_example.py`。
复制是源模型构造，不是独立生物重复；拟时序选择后 LR/BH 不自动获得患者／样本级因果解释。

## 分支描述量、动态热图与层次模块（branch extensions 接续批）

新模块 `monocle2_branch_metrics.py`、`monocle2_heatmap.py` 独立消费已有 NB 模型；
未修改 smooth/BEAM/DDRTree/order/DE/GAM，未扩展 S4 或任意 formula/family。
本节是**描述量与可视化**，不是新的显著性检验；genes 必须由调用者明确给定，
不会按不存在的 p 值或自动阈值选显著集。所有接口不保存文件。

```python
from sctidy.monocle2_branch_metrics import (
    calculate_monocle2_abcs, calculate_monocle2_ilrs,
    detect_monocle2_bifurcation_points,
)
from sctidy.monocle2_heatmap import (
    prepare_monocle2_pseudotime_heatmap, prepare_monocle2_branched_heatmap,
    plot_monocle2_heatmap,
)
# statistics 为已有 run_monocle2_branch_test(branch_data, dispersion_function=...) DataFrame。
# 三个入口均可复用 statistics 或 statistics.attrs['beam_details']，不再拟合。
abc = calculate_monocle2_abcs(statistics, n_grid_points=5000)
ilrs = calculate_monocle2_ilrs(statistics, n_grid_points=100, limit=3)
# anchor 必须是 beam_pseudotime 模型单位，而非原 PT 或列编号。
m = branch_data['metadata']
anchor = m.loc[m.original_cell_id.isin(
    branch_data['topology']['common_ancestor_cells']), 'beam_pseudotime'].max()
times = detect_monocle2_bifurcation_points(ilrs, threshold=.1,
    return_cross_point=False, detect_all=True, ancestor_anchor=anchor)
branched = prepare_monocle2_branched_heatmap(statistics, genes=selected_gene_ids,
    ancestor_anchor=anchor, n_clusters=6)
p = plot_monocle2_heatmap(branched)
# p.draw() 由调用者选择；prepare 不绘图，plot 不保存。

# 也可传 branch_data + dispersion_function，或复用此前 ungrouped trend result。
pt = prepare_monocle2_pseudotime_heatmap(trend_result, genes=selected_gene_ids)
# 原 counts 路径：
pt = prepare_monocle2_pseudotime_heatmap(counts, metadata,
    genes=selected_gene_ids, size_factors=sf, dispersion_function=trend,
    relative_expression=True, count_mode='integer', n_grid_points=100)
```

### 两支必须同一真实 PT 网格；reference 外推为显式选择

- 默认 `mode='observed'`：共同 observed coverage `[max(min_i), min(max_i)]`，
  两支都在**同一个** grid 预测，不把各自等分 grid 按位置相减。可以给 strictly increasing
  numeric `grid` 覆盖默认 num；0 是有效 PT，不因 falsey 丢失。无正共同 coverage 报错。
- `mode='reference'`：显式模拟 R quantification 的 `0..max(PT)` 网格，
  即便 observed minimum>0 也从0开始；用冻结自然样条的边界导数**线性延拓 basis**，
  再经 NB log-link exp 得均值，并非线性延拓均值。范围、各支越界方向在 diagnostics 记录。
  新模块内部预测 helper 重建既有 basis parameters，不修改既有 `NaturalSplineBasis.transform` 的拒外推默认。
- `branches=[原第二标签, 原第一标签]` 可交换顺序；原组编码仍用于设计矩阵，符号与标签严格对应。
  默认顺序沿模型 `group_levels`，不是按基因表达或字母排序推断。
- 也支持带 `gene_id/group/pseudotime/fitted_mean` 的预测长表作为显式曲线输入：
  共同 coverage 内分段线性插值，NA 保留，拒绝重复 gene/branch/PT；这不是重新拟合 NB。
  reference 外推只接受真实 models/basis，不能从长表任意发明自然边界。
- `calculate_monocle2_abcs()` 返回 DataFrame：`signed_abc` 为 round(3) 的 A−B 梯形积分；
  `signed_abc_unrounded` 保留未舍入值，`signed_abc_pt_units` 始终是真 PT 单位积分。
  **R ABC 不是绝对面积**，R 固定 `100/(num-1)`；reference 使用总宽100，observed 使用真实 dx。
  `absolute_abc` 是额外明确命名的“采样绝对差的梯形面积”，不是 calABCs；零交叉位于网格内部时
  它是网格近似值，而非解析绝对面积。reference 非均匀 grid 使用真实间隔按总宽100重标，不宣称 R 原非均匀接口。
- `calculate_monocle2_ilrs()` 返回 named dict：`raw_ilr=log2((A+1)/(B+1))`、
  `clipped_ilr=clip(raw, ±limit)`、`branch_a/branch_b`、`raw_divergence=A−B`、
  `normalized_divergence`、`normalized_ilr`、`diagnostics`。均为 geneID×PT 矩阵。
  source 的 normalized ILR 分母实际是 rowMax(abs(log2((A+.1)/(B+.1))))，分子却是 clipped ILR；
  本实现如实保留这个不同 pseudocount 语义。全零/全缺失 denominator 保留 NA，不除0伪造0。
- `output_type='after_bifurcation'` 按实际 `grid >= ancestor_anchor` 子集；dataset 输入可自动
  从 common_ancestor_cells 的模型 PT 取 anchor，复用 details 时须显式给 anchor。
  源 R 混用原 cds 与 duplicated cds 的索引，且 `[, bif_index:100] <- whole_matrix` 并未正确子集；
  **故意不复制这个 bug**，不把列号假装成 observed PT。

### 分化点不是首次过阈值

`detect_monocle2_bifurcation_points()` 默认 `return_cross_point=True, detect_all=True, threshold=.1`。
输入为 ILR 结果 dict（使用 clipped）或 gene×数值真实 PT DataFrame。

1. 找全行最大 abs(ILR)，相等峰取**最早**一个，tied_peak 标注。
2. 找 `x[i]*x[i+1]<=0` 且 i 在峰之前的**最后**区间。
   返回 crossing 时按源取该区间**左端 grid PT**，不发明插值过零时刻。
3. threshold 模式只在该 crossing→peak 片段中找最早 `abs(ILR)>threshold`，
   不是全轨迹首次过阈值；没有达到 threshold 且 detect_all=True 时回报峰点并标记 fallback。
   只有恰等阈值却没有严格超过时，源会空 max 得 −Inf，本实现返回 NA/reason。
4. 无 prepeak crossing（包括全零、峰在开头、整段同号）为 NA；source 此处 `all(empty)` 也排除。
   partial NA 的 R max/if 会报错，本实现保留该 gene 的 NA/reason，不影响其他 gene；allmissing 同理。
5. 返回实际 `pseudotime` 与独立 `direction`（cross 模式 sign(sum全行)，threshold 模式 sign(sum片段)），
   并有 `peak_time/cross_time/tied_peak/reason`。`signed_source_index` 仅辅助核对 R 的 signed 1-based 列索引；
   实际时间永远不靠正负号编码分支，因此 PT=0 与 branch direction 不冲突。
   源未过阈值 detect_all=False 的 Inf 转为不可用 NA，不伪造 finite 分化点。
   可给 ancestor_anchor 先切掉祖细胞区间，再执行整个算法。

### 热图：先计算、真实层次聚类、再 plotnine 绘图

prepare 返回 `matrix`（已按树叶序排列）、`long_data`、`gene_modules`（geneID 为唯一 key）、
`row_order/column_metadata/diagnostics`，另有 `smoothed_matrix/transformed_matrix/linkage/row_distance`。

- NB 趋势沿用固定 size、冻结 natural spline、log-link；counts 路径先按 genes 选 sparse 行，
  再逐 gene dense；response/hint 不换成别的 Gaussian 平滑或 raw+offset。源默认 relative_expression=True；
  pseudotime counts 路径显式支持 False，单位记录 normalized/raw，输入不改。
- 默认 normalize 是 **log10(predicted mean + 1)**，行中心化除**样本 SD ddof=1**，
  clip到 [-3,3]；`pseudocount/scale_min/scale_max` 显式生效。
  source VST 已核读但**未实现**，不接受假 VST、不静默 fallback；general family/VST 尚未实现。
- allmissing、partial missing、zero、constant（含数值精度内 constant）各自给 row_diagnostics 原因，
  不把 NaN 填0冒充有效动态行。失败行不污染其他 genes；全部无可用行 prepare 仍返回可追溯空结果，plot 明确报错。
- distance 严格为 clipped 行 Pearson `(1-cor)/2`，默认 ward.D2 对应 SciPy Ward 平方距离更新，
  支持 complete/average/single；模块用真实 linkage + cut_tree，而非按表达最大值分组。
  n_clusters 截到有效 gene 数；R/SciPy 树叶的等价旋转／距离 ties 不保证相同叶序。
  cluster_rows=False 保持输入 genes 顺序、不伪造模块（module NA）。
- geneID 必须唯一，symbols 是可选 geneID-indexed Series，可重复且缺值回退 ID；
  不用 symbol 作矩阵 key，因此重复 symbol 不丢基因。
- branched matrix 按实际源 `A[::-1] + B`：左端 A 末支→祖细胞，右半祖细胞→B末支，
  **源实际保留两侧共有祖细胞曲线**，不是只拼一份 ancestor 或先平均曲线。
  column_metadata 保存每列 branch/PT/region，Pre-branch 按真实 PT<=anchor 计算；
  源 floor(ancestorPT) 当列数的注释方式有 off-by-one/非100量纲问题，此处明确纠正。
- plot 返回 plotnine `geom_tile` 真图，模块间横线、分支／祖细胞界线、真实 branch/PT 轴标签；
  不是复制 R pheatmap 的 renderer 或树图布局。不自动保存，draw 由调用者掌握。

### 对照证据、R 默认拟合差异及界线

对照脚本 `reference.R` 实际执行指定源
calABCs/calILRs/detectBifurcationPoint 与两种 heatmap；局部 builder 副本只把 nei 改成 .nei，
通过局部 environment 捕获 genSmoothCurves/pheatmap 的真实结果，无共享 R namespace 修改。
`compare.py` 以 R 曲线为独立输入核验后处理：ABC round3 完全一致，ILR 最大差约8.44e-15，
normalized/divergence 最大差约1.14e-13；两种 row scale 最大差4.27e-14，hclust height差1.34e-15以内，
cutree pairwise membership 一致。分化点5种 source case×4参数组合 signed indices 一致，实际 PT 单独映射。
这不表示 NB 拟合完全相同：`compare_models.py` 实际从 Python NB 重估模型，与 source VGAM 默认
宽容差 epsilon=.1 比较，ILR 最大差 .13053、ABC 最大差127.494（累计且reference width100）、
branched row-zscore最大差 .08809；明确保留数值差异，不宣称 R 完全等价。

参考文件 SHA256：BEAM `5e856ded8359608aa45e6adc05c3107d0ea6dd138d4fe340638603747f96906a`；
plotting `a13f5c0667e9b4e369ef3d9aa48668c8024bd428fdf4b3852408d42c6ee42ed8`；
installed vstExprs `20dc4513551743c06742a7493c7c28decf2a59d189bf9ea970342af7e08223b5`。
独立数学复写，沿用已核读 Artistic-2.0 许可，不移植完整 R 框架。
示例 `examples/monocle2_branch_metrics_example.py` 与
`examples/monocle2_heatmap_example.py` 串联已有 trajectory/BEAM、ABC/ILR/分化点和两种绘图。

## 通用公式模型接续批（独立模块，不更改上述历史算法）

`monocle2_models.py` 提供 `fit_monocle2_models`、`predict_monocle2_models`、
`run_monocle2_model_tests`，而非把旧 DE 的固定 `~group` 接口伪装成任意公式。
本节扩展前面各批的范围说明；不改变旧接口、S4、依赖或既有绘图算法。

```python
from sctidy.monocle2_models import fit_monocle2_models, predict_monocle2_models, run_monocle2_model_tests
fit = fit_monocle2_models(expression, metadata,
    '~ ns(pt,df=3)*branch+batch+nuisance', family='nb_fixed', size=4,
    relative_expression=False)
prediction = predict_monocle2_models(fit, newdata)
table = run_monocle2_model_tests(expression, metadata,
    '~ ns(pt,df=3)*branch+batch+nuisance', '~ ns(pt,df=3)+branch+batch+nuisance',
    family='nb_fixed', size=4, relative_expression=False)
```

### 公式、索引、内存与结果

- 一侧 Python/patsy 公式，支持截距、`0`/`-1` 去截距、连续/分类 covariates、`+ : *`。
  数值分类显式 `C(code)` 或 pandas categorical；非法列名显式 `Q("column name")`。
  只允许已有列、`C()`、`Q()`、`ns(column,df=正整数)`；AST 验证后才交 patsy，
  拒绝任意属性、索引、外部函数、开放 globals、`I()`、random effects 和 R 表达式。
  这不是任意 R formula 兼容层；R `sm.ns` 对应这里显式的 `ns`，不是惩罚 GAM。
- `ns` 复用已验证的 VGAM 自然样条基，训练 DesignInfo 冻结 knots、边界与 categorical levels。
  默认拒绝边界外预测；只有 `allow_extrapolation=True` 才以边界一阶导数线性延伸。
  旧 smooth 默认及算法不变；预测不重新估计 basis，不把未知类别变基线，不静默丢 NA。
  retained unused categorical levels 可能形成 rank deficiency，明确返回失败而非隐藏删列。
- 输入为 gene×cell DataFrame 或 sparse+显式 IDs，metadata/size_factors/trials 的 ID 集合必须精确匹配，
  按原 cell 顺序重排，不修改输入。dense/sparse 均拒绝 bool、complex、非有限值；稀疏原始 dtype/data
  在 float 转换前验证，canonicalize 后再次检查 finite，避免丢虚部或 bool 转 0/1 后误接收。
  稀疏矩阵仅逐基因 densify，不保留全基因训练 fitted 矩阵。
  `max_dense_bytes` 检查单基因、设计、系数表和显式预测输出；为阶段分配预算而非 RSS 硬限制，
  大预测应由调用者分批。每个 model 只保留系数和诊断。
- fit 返回 named dict `models/coefficients/statistics/design/metadata/parameters`；
  design 包含冻结 DesignInfo、原设计矩阵、rank。prediction 为原 gene 顺序×newdata sample 顺序 DataFrame，
  `response_type='link'` 明确请求线性预测子；失败 genes 仍为 NA。
- test 每 gene 一条 LR/df/p/q、full/reduced loglik、参数计数及失败原因；先检查 rank、列空间嵌套、
  正 rank 差，再拟合。`return_detail=True` 显式返回 full/reduced fit。
  BH 对所有成功候选计算后，才应用可选 `fdr_cutoff`；默认不丢失败 genes。
  输入只接受一个共同 family/响应，不能把 NB 和 Poisson 或不同响应模型混成 LRT。

### 支持的 family 与源响应语义

| family | 拟合响应/链接 | nuisance 与边界 |
|---|---|---|
| `nb_fixed` | `round(raw/sf)` / log，relative_expression=False 为 round(raw) | 必须显式正 finite size 或 dispersion_function；hint 在 mean(round(raw))；不改 family |
| `nb_estimated` | 同 NB；每 gene、每假设独立 ML size | profile log(size) 搜索 [-12,18]；触及搜索界或 Poisson 极限给 NA/原因，不返回伪造有限 size |
| `gaussian` | 原数值 / identity；不 round、不 sf | sigma²=RSS/n（ML，不是 REML）；零残差为边界失败 |
| `binomial` | binary 或表达矩阵中的 integer successes 加显式 cell-indexed trials / logit | 返回 probability；不阈值化 counts，不 round、不 sf；LP 检查 complete/quasi-separation |
| `poisson` | 显式非负整数 raw / log；不自动 round、不 sf | 是有意扩展，不声称源 helper arbitrary-family 路径等价 |
| `tobit` | log10(original expression) 的左删失 Gaussian ML | 必须显式 finite log10 censor_limit；raw<=10^limit（含0）为 censored；稳定 logcdf |

Gaussian/Tobit 的 sigma 和 estimated NB 的 size 各占一个 nuisance 参数，H0/H1 分别 ML，
LRT df 是参数数目差（相同 nuisance 个数抵消），不是把 sigma/size 固定共用。
Tobit 零不取 log0；源 helper 直接 log10(0) 得 -Inf，而这里映射到明确有限检测下限，
因此只有选择相同检测下限且正确 censor 标记的参考才可比较。
Tobit response 为 `10**latent_log10_location`，不是含删失观测均值，也不是 lognormal arithmetic mean；
sigma 是 log10 尺度。binomial 概率返回有意修正源 responseMatrix 的明显不合理 `10**pred` 分支。
不复刻源失败后换 family 的 fallback；全零、全删失、全常数零 sigma、分离和 infinite size profile
保留 NA/诊断，不伪造精度或换模型。固定 NB/Poisson 全零响应在调用 dispersion hint 前处理，
记录 `all_zero_boundary` 与 `boundary_loglik=0`（两假设同为 supremum 0），但无有限系数 MLE，
本接口仍保留 LRT/p/q 为 NA；不发明 alpha/size。Gaussian/Tobit 零 sigma 不转成 p=1。
非零 gene 的 hint 抛 ValueError/ArithmeticError（含除零、溢出）或返回非法 scalar/NaN/Inf 时，
仅该 gene 为 `invalid_dispersion_hint`、NA/原因，其他成功候选仍完整 BH；不提供默认 size，
不吞 SyntaxError、TypeError、RuntimeError 或 KeyboardInterrupt。
没有标准误/随机效应/患者独立重复保证。
细胞级、轨迹选择后以及边界上的卡方/BH 不自动获得精确校准或生物学重复解释。

### 参考与执行证据

对照脚本 `reference.R` 实际调用
VGAM、glm、lm、survival::survreg Gaussian 左删失 MLE；`check_reference.py` 对照紧容差
loglik、fitted、LR、df、BH，并单列 epsilon=.1 的不同。无真实数据、无 R 生产运行依赖。
源为本地 expr_models/differential_expression 参考（Artistic-2.0），独立数学及成熟小工具调用，
未复制 VGAM 框架。示例 `examples/monocle2_models_example.py` 为多 covariates+pseudotime 分支组
模型→predict→plotnine.draw，不新建 workflow、不自动保存 fit 或图。

## VST、协变量残差化与非轨迹表示（reduction 专项）

`monocle2_reduction.py` 提供三个入口（无 R/S4 运行依赖）：

```python
from sctidy.monocle2_reduction import (
    variance_stabilize_monocle2_expression,
    prepare_monocle2_expression, reduce_monocle2_dimension,
)
p = prepare_monocle2_expression(
    counts, metadata, size_factors=size_factors, genes=ordering_genes,
    normalization_method='VST', asympt_disp=0.2, extra_pois=0.8,
    residual_formula='~C(batch)+continuous_covariate', scaling=True,
)
r = reduce_monocle2_dimension(p, method='ICA', random_seed=42, max_iter=1000)
# r['embedding']: cells x components; no principal graph.
```

counts 为 genes x cells DataFrame，或带显式 gene_ids/cell_ids 的 sparse；拒绝 bool、complex、
object、NA、负值，允许有限非负 fractional counts（不隐式取整）。原 counts/metadata 不修改。
metadata 的 barcode 集合须精确相同，重排为表达列顺序；只对显式选择 genes 后 densify，
保留源基因顺序。预算为保守工作数组估计，不是 RSS 硬上限，SVD/后端临时分配可能增加峰值。
不自动估计 size factors/dispersion：必须传已拟合值。normalization_method 仅 NB count-scale 的
log/none/VST(vstExprs)，不是 Tobit/binomial/gaussian 分发器。

VST 使用源的完整 `log2((1+b+2*a*q+2*sqrt(a*q*(1+b+a*q)))/(4*a))`，
a=asympt_disp>0，b=extra_pois>=0；不以差常数的 asinh 冒充同值。
独立 VST 默认 raw/sf 后 ties-to-even round，`expression_matrix=True` 路径不 sf、不 round，
并拒绝额外 sf；prepare 内 VST 默认不 round。log=log2((raw/sf 或 raw)+pseudo_expression)，
none=raw/sf+pseudo_expression。默认 pseudo_expression=1，显式 None 为 log 取1、其余取0。
VST 忽略 pseudo/relative，none 忽略 relative，与源一致；Python log 尊重 relative，
实际 installed reduceDimension 没有向 normalize_expr_data 转发该 flag，属于明确源 quirk。

阶段顺序为归一化、初始零方差筛选、残差化、可选行 sample SD(ddof=1) 缩放、nonfinite 筛选；
`dropped_genes` 保原因。归一化 nonfinite 提前标记以避免 NA 设计污染，VST 溢出直接拒绝。
残差化共享通用模型的安全 design 构建器（C/Q/ns、加减/交互、连续 covariate），不调用 family fits。
返回 `Y-beta_nonintercept@X_nonintercept.T`，只保真实名为 Intercept 的列；无截距公式移除所有列，
不误丢第一个变量。秩亏/NA/饱和设计直接报错，不照抄源 NA beta 补0。scaling=True 会再居中，
如需观察保截距水平须 scaling=False。返回 design、coefficients、原 IDs、参数与诊断。

ICA 用成熟 sklearn FastICA，显式在样本 SD gene 标准化后按 1/n 白化；源 row.norm 默认True，
可覆盖；parallel/deflation、logcosh/exp、alpha、max_iter/tol 和 seed 可覆盖。
密集精确 SVD 替代源 irlba，拒绝超过数值 rank 而不降维/换 PCA。
W 为 k x k，K/A 为 genes x k，S 为 k x cells；严格按 installed reduceDimension
计算 S=W@K.T@FM，**不是** helper 中心化标准化后的 scores。另返回 helper_scores、center、gene_scale、
reconstruction_mixing（helper_scores@mixing.T 为标准化中心化输入的 rank-k 重建）。
源 A=K@inv(W) 单独保留，不能误用它作 helper 重建。分量符号/置换不固定，非收敛明确
converged=False/warnings，绝不 fallback PCA。默认seed42，源set.seed2016，两者明确记录。

PCA 是显式辅助表示，不声称上游独立 PCA reduceDimension 分支；sample SD 标准化/full SVD。
tSNE 前置标准化 PCA 实用 n_dims=min(requested,min(shape)-1)，实际数量返回诊断。
sklearn TSNE 与 Rtsne 在初始化、learning-rate 定义、early exaggeration/stopping 上不逐位等价；
seed 传后端，n_jobs=1；不偷降 perplexity，要求0<perplexity<=(n_cells-1)/3，max_iter>=250。
表示结果 principal_graph=None，不能用于 DDRTree ordering/BEAM。
SimplePPT/L1-graph/SGL-tree 虽在 R 参数中但无 body 分支，明确拒绝；DDRTree 使用原入口。

旧 `run_monocle2_trajectory` 仅增加 opt-in normalization_method/residual_formula/asympt_disp/extra_pois
转发，默认 log/no-residual 路径不变，真正 DDRTree/ordering 算法未改。
opt-in 先旧 statistics-only，再新 transform，避免用旧 log 预筛误删 VST genes。
无显式 VST 系数时尝试旧 dispersion_fit 的真实系数；拟合失败不伪造替代。

**未实现 ICA PQ ordering**：无 order_monocle2_ica_cells、无 num_paths/root/reverse/State/lineage
等价声明，也没有拿任意 MST geodesic 代替。重复坐标零边/PQ 非凸路径与对应 R topology
验证均属该未完成范围；不存在隐式断图的假实现。示例仅画 ICA/PCA/tSNE 表示以及实际 DDRTree 排序。
对照证据：实际 installed R VST/normalize/
limma/source ICA helper/Rtsne 的合成对照、完整相关回归及 plotnine.draw。Artistic-2.0 源引用
及 SHA256 在 source-sha256.json；数学独立实现、调用环境现有 sklearn/scipy/patsy，未复制框架、
未改依赖，不对新增非凸后端宣称逐位 R 等价。



## Residual numerical-variance correction and bounded ICA PQ (2026-11-13)

Before sample-SD scaling, residualization now identifies numerical constants
using a floating-point backward-error bound: 8 * machine epsilon * maximum
design dimension * max(input magnitude, absolute fitted-effects bound). Such
genes are dropped as zero_residual_variance; an all-removed error explicitly
names numerically_constant. This is scale-aware, not an absolute 1e-8 cutoff.
scaling=False retains the interpretable intercept and does not apply this filter.

The new monocle2_ica_ordering.order_monocle2_ica_cells accepts a fixed cells x
ICA-components DataFrame or an ICA reduction result. It builds an explicit
complete-distance MST (including zero edges), recursive Q/P/leaf decomposition,
exhaustive P permutations and Q-direction dynamic programming, then selects
num_paths by diam_path_len and reconnects branches. It returns original barcode
ordering, State/Pseudotime/parent, metadata, MST and ordering edges, PQ nodes,
selected branches and shared-trunk root-to-tip lineages. principal_graph is None.
It is not DDRTree, BEAM, or a principal-tree substitute.

max_permutations, max_nodes and max_memory_bytes fail explicitly; no greedy
fallback. Unknown root barcodes fail. root_state requires previous ordering.
Explicit root_cell reroots the reconstructed cell tree; this is a documented
extension beyond the source backbone-root hint. reverse reverses the main
polygonal path once, fixing the source orderCells omission; it does not silently
alter default forward direction. Ties are input-stable where possible, not
bitwise guaranteed across igraph implementations. Unsupported disconnected
Q-branch selection fails, rather than claiming general multi-branch support.

Validation status: genuine R line and branch num_paths=1 default-forward
comparisons passed (complete IDs, State partitions, Euclidean cumulative PT).
R num_paths=2 hit repeatable node stack overflow in source helper reconstruction
after local-only modern-igraph spelling/root-parent compatibility changes.
Further retries stopped. Therefore multi-path ICA source equivalence is NOT
accepted or claimed; the module remains provisional. Python mathematical branch/zero-edge tests and plotnine.draw
synthetic example are separate evidence, not substitutes for that R check.

### ICA PQ business/mathematical validation follow-up

The follow-up uses scientific correctness and PQ identity, not R vertex/State
numbers, tie order, floating-point bits, or a particular random local solution.
Asymmetric synthetic Y (`n_paths=2`) and multi-branch comb (`n_paths=3`)
have externally prescribed root-to-tip barcode memberships. The predeclared
per-lineage symmetric membership difference tolerance is 5%; observed difference
is 0% on every lineage. Shared trunks, exact endpoint sets, strictly increasing
within-branch PT, finite nonnegative PT and Euclidean edge accumulation are
checked separately from the inferred graph's connectivity/acyclicity. Additional
checks cover duplicate coordinates/zero edges, invalid barcodes, input immutability,
root/reverse/reroot, scale/translation, nested recursion and explicit budgets.
An exhaustive independent 2–5-block oracle enumerates Q directions and P child
permutations and agrees with the endpoint DP's minimum connector costs.

`n_paths` counts selected Q nodes ranked by source diameter vertex count,
**not terminal tips**: insufficient selected paths can polygonalize an unselected
side branch. No promise of preserving every spatial ray at arbitrary `n_paths`
is made. The nested recursion probe is bounded, not arbitrary-depth support.
The only algorithm edit in this follow-up extracts the unchanged Q-direction DP
into a private pure kernel for exhaustive auditing; no PCA/geodesic or greedy
replacement is introduced. The example always executes `plotnine.draw()` and
saves nothing unless the user explicitly supplies `--output-dir`.

The full requested `tests/test_ddrtree*.py tests/test_monocle*.py` run passed
380 tests without filtering/skips. This is business/mathematical evidence on
synthetic data. Historical R single-path evidence remains
separate; R multi-path equivalence remains unverified. This section does not
supersede that limitation or claim a complete R Monocle2 package.

## Explicit cell clustering (installed Monocle 2.34 semantics)

`monocle2_clustering.prepare_monocle2_knn_graph(embedding, metadata, k=50,
weight=False)` accepts cells-by-dimensions numeric DataFrames, arrays with
explicit string `cell_ids`, or named reduction results with `embedding` and
`metadata`. Metadata must match barcodes exactly; output aligns to embedding
order and retains original columns and categorical levels (including unobserved
levels). IDs cannot be NA/duplicated. No counts are read for graph clustering.

`cluster_monocle2_cells(reduced, method='leiden', k=5, random_seed=19,
louvain_iter=3)` returns a named dict with `cells`, `graph`, `edges`,
`embedding`, `parameters`, `diagnostics`, and cached `neighbors`.
`cluster_monocle2_cells(graph_result=prepared_graph, ...)` reuses the neighbor
search, revalidating the cached IDs/neighbors and reconstructing source links
rather than trusting a potentially mutated external graph. Cached k/weight take
precedence and are recorded as actual parameters. Existing `Cluster` is protected:
set `explicit_cluster=True` to replace it. Neither `celltype` nor `State` is changed.
Clustering is opt-in and is not injected into trajectory or BEAM runners.

The graph is an **undirected multigraph**, not a simplified neighbor union.
Each row's k neighbors produces k edges; mutual neighbors retain two parallel
edges. Require 1 <= k <= n-2. Self is removed by row ID, safe for duplicates.
Zero-distance neighbors remain edges. `weight=False` gives ones. `weight=True`
uses u/(2k-u) for nonzero shared-neighbor count u, but **u=0 keeps initial 1**,
then all weights are divided by their maximum. This surprising installed C++
behavior is deliberate, named `source_zero_overlap_one`; it is NOT corrected
mathematical Jaccard. Fixed zero-based `neighbors` can be supplied to the graph
preparer for oracle/reproducible graph use. Output edge table retains original
candidate endpoint order even though igraph canonicalizes undirected endpoints.

KNN uses scipy cKDTree, one query row at a time, with distance then original-row
ordering of ties. RANN tie choices may differ. No dense n-by-n distance matrix is
constructed. `max_memory_bytes` checks a conservative graph working estimate,
not a hard process RSS cap; all-tied data may require quadratic time but only
linear per-row distance workspace. Finite real nonboolean input is required;
rescale extreme coordinates if distances overflow.

Louvain uses graph weights, repeats community_multilevel `louvain_iter` times
and keeps maximum weighted modularity. Leiden uses igraph's C CPM backend,
**ignores edge weights**, and uses unit node sizes, source resolution default .1,
and n_iterations=louvain_iter. `diagnostics.objective` names the actual objective.
Leiden `quality` is raw CPM Q = 2*internal_edges - resolution*sum(nc*(nc-1));
`modularity` is separately computed true unweighted modularity. Do not interpret
CPM quality as modularity. Optimization runs in a fresh Python interpreter using
`random.Random(seed)` as igraph RNG, never overwriting the user's global igraph
RNG (even custom generators), Python random or numpy random streams. This costs
process startup/graph serialization and has a 300-second partition timeout;
there is no fallback. Backend version is reported. Graph/objective equivalence
does not imply identical labels or optima across R/Python libraries or versions.
Only leiden, louvain and DDRTree are supported; densityPeak is not implemented.

DDRTree reuse: `cluster_monocle2_cells(method='DDRTree',
principal_result=trajectory_result, metadata=meta)` accepts the existing named
trajectory result or a native fit with `cell_ids`. It maps cells to their nearest
principal vertex, first-index ties, never to State/KMeans. Actual fit parameters
are returned and not silently relabeled as gamma=100. Fit overrides during reuse
are rejected. `graph=None` here (not a fake neighbor graph); native fit is returned
under `principal_result`.

Counts fit: `cluster_monocle2_cells(method='DDRTree', counts=counts,
metadata=meta, ordering_genes=genes, n_clusters=3,
ddrtree_options={'max_iter':20})` calls existing prepare_monocle2 and real DDRTree
with dimensions=2, gamma=100 and n_centers=n_clusters (calculate_monocle2_n_centers if None).
No ordering/State workflow is invoked. Options are limited to max_iter, sigma,
lambda_value, tol, not gamma/ncenter overrides. Original counts, metadata and caller
ordering genes are not modified. Selected preparation/fit/actual parameters are
returned. This entry uses existing default log preprocessing; callers needing
other fitted representations can explicitly reuse an existing principal fit.

`examples/monocle2_clustering_example.py` executes synthetic counts -> log
normalization -> PCA -> cached graph -> Leiden and two plotnine.draw calls,
checking original celltype/State/counts remain unchanged. Real R fixed-neighbor
jaccard_coeff full-edge checks, repeated igraph Louvain, leidenbase source CPM,
and source nearest-principal formula checks are separate from Python tests.
DDRTree R evidence here reuses native fitted coordinates with the source mapping
formula; it is not a claim of identical independently refitted R random solutions.
No real scientific dataset, R/S4 bridge, whole-repository validation, or full
Monocle R package migration is claimed. Earlier provisional ICA multi-path
limitations above remain unresolved and are not hidden by clustering completion.

## 有界协变量设计 NB LRT（monocle2-design-04）

```python
from sctidy.monocle2_smooth import run_monocle2_design_test
common = dict(condition_column='condition', batch_column='batch',
    numeric_covariates=['age'], size_factors=sf, dispersion_function=trend)
adjusted = run_monocle2_design_test(counts, metadata, test='condition', **common)
interaction = run_monocle2_design_test(counts, metadata, test='interaction',
    pseudotime_column='Pseudotime', df=3, **common)
# 一个检验返回一个全基因 DataFrame；不自动过滤、保存或重算轨迹。
```

这是明确参数 API，不解析 formula，也不调用通用公式模型或 R。batch 可省略、numeric_covariates
可为空；condition/batch 必须为非缺失字符串或显式 categorical，数字类别不偷当连续变量，
unused categories 不生成列。numeric_covariates 必须为有限实数非布尔列，拒绝 categorical，
不把字符串转换成数字。选中列必须互异。未使用的 celltype/State/NA 不验证、不改写。

设 N=[截距、batch treatment dummies、numeric covariates]，C 为 condition treatment dummies，
B 是 pooled PT 上一次构造的 NaturalSplineBasis（默认 df=3）。两个精确定义的嵌套检验为：

| test | full | reduced | 理论 df（实际核对 rank 差） |
|---|---|---|---|
| condition | [N,C] | N | observed condition levels−1 |
| interaction | [N,B,C,B:C] | [N,B,C] | spline df × (observed condition levels−1) |

condition 检验不读取 PT；interaction reduced 保留 condition 主效应和共同 spline，不是把
整体 condition 差异误称交互。full/reduced 共享 B 的 knots/range/QR，不各自拟合 basis。
`attrs['design']` 记录两个实际矩阵、列顺序、barcode、rank、观测 levels 和冻结 basis；
`attrs['provenance']` 记录模型、响应、hint、size、BH、优化参数及内存预算语义，不重复存全基因 fitted。

结构错误直接 ValueError：confounding/rank deficient、非嵌套、非有限设计、无正检验 df、
full 无残差 df；condition 每个 observed level 至少2 cells；interaction 每条件至少 df+1
个 distinct PT 且 cells>df+1，并要求各组 PT range 有正长度共同交集。这些只是必要支持下限，
不保证功效或生物学可识别性。counts/sf/metadata 精确 barcode 对齐，不丢细胞、填 NA 或补 category。

每基因复用已有 fixed-size NB Newton/QR optimizer，full/reduced 共用
`alpha=dispersion_function(mean(round(raw)))` 和 `round(raw/sf)` 响应；relative_expression=False
为 round(raw)。小数须显式 count_mode='rounded_reference'，ties-to-even。raw-rounded mean=0
但响应非零时源 NULL hint 对应 size=Inf，reason=`source_default_size_infinite`；显式 alpha=0
仍不支持，不能借此切换 family。全零、zero-only factor level、非收敛/信息退化等保留 NA LR/p/q
与 reason，不自动 p=1（此处与旧解析分类/smooth 的全零政策有意区分）。
仅成功双拟合计算 LR；负 LR 只有在 `64*eps*(1+abs(full_LL)+abs(reduced_LL))` 范围内截为0，
更负或非有限留 NA。df 为实际 rank 差；BH 对完整成功 finite p 候选集合，失败 gene 不删除。
卡方近似、轨迹选择后检验不保证精确校准，cells 不是独立样本/患者重复，不作 count-based pseudoreplication 声明。

默认 max_memory_bytes=512 MiB 是**增量工作数组估计**，包括输入副本、设计/SVD/QR/Newton
工作区、metadata 和结果行；不是 RSS 硬限。预检超预算 MemoryError；稀疏计数保留 CSR，
仅逐基因 dense，不构造 genes×cells dense 表或全基因观测/预测长表。输入不变、无自动保存。

自包含 `tests/test_monocle2_design.py` 使用 seed=404；R oracle 在 pytest tmp_path 内生成，
不读取 validation 导出的 fixture。真实 legacy R 环境 monocle 2.34.0 / VGAM 1.1.14：核对实际 helper
response/hint、sm.ns、model matrices、固定 size nested fits、coordinate-identical beta、预测、
LL/LR/df/p/BH。tight epsilon=1e-12 与原 epsilon=.1 单列，不为迎合早停修改优化容差。
预先固定 matrix 3e-13、LL/LR 2e-8、p/BH abs 2e-9 + rel 2e-7、prediction/beta abs 3e-6
+ rel 3e-7；独立 score/loglik/BFGS、解析分类退化、自然样条嵌套、逆向/置换/稀疏/非变异等另测。
新测试缺 R 是失败而非 skip。已有旧 smooth 离线 fixture 测试属于历史证据，不作为新测试依赖。

示例 `examples/monocle2_design_example.py` 从外部 cwd 可运行；明确 source checkout bootstrap，
不是已安装 distribution 证据，不安装全包。
该入口不改变 DDRTree、排序、BEAM、CellChat、limma、SCT 或旧分类/smooth 算法。

来源沿用前节 Monocle differential_expression.R/expr_models.R（参考 DESCRIPTION 2.9.0，
Artistic-2.0）及实际安装函数定义（2.34.0），二者版本不混称。VGAM 1.1.14 GPL-3 仅为
隔离 oracle 和数学语义参考；新增代码独立构造矩阵并复用既有数学内核，未复制 VGAM 框架。
本次重新读取实际 installed helper/sm.ns/version/license，日志及相关 source hashes 保存在本地验证证据中（不随包分发）。

## compare_monocle2_groups.R 函数级复刻（monocle2-groups，2026-11-22）

源 R 脚本 `compare_monocle2_groups.R` 的五个函数按 **R 代码**（非注释）复刻，运行时纯 Python：

| R 函数 | Python | 返回 |
|---|---|---|
| `compare_monocle2_groups` | `monocle2_differential.compare_monocle2_groups` | dict：`differential_result`、`significant_genes`、`group_info`、`subset_cell_ids`、`comparison`、`parameters` |
| `compare_monocle2_states` | `monocle2_differential.compare_monocle2_states`（新增） | 平表 DataFrame：gene/mean_group1/mean_group2/log2_fc/fdr/preferred_group/significant/color_group |
| `identify_monocle2_branch_genes` | `monocle2_beam.identify_monocle2_branch_genes` | 同上平表 |
| `plot_monocle2_branch_volcano` | `monocle2_volcano_plotting.prepare_…`/`plot_…` | 准备表 / plotnine 对象 |
| `add_monocle2_custom_group` | `monocle2_differential.add_monocle2_custom_group` | 新 AnnData |

- 检验均为 `differentialGeneTest` 同一固定 size NB 分类 LRT：response=round(raw/sf)，
  hint=dispersion_function(mean(round(raw)))，BH 只对 OK 行；FAIL 行 p_value=fdr=1（monocle 约定 pval=qval=1）。
- groups：(celltype, State) 两组按 R `as.character` 相等匹配；子集保持原 cell 顺序；
  默认组名 `<celltype>_State<state>`；均值为 raw/sf 平均，log2_fc=log2((m1+pc)/(m2+pc))；
  `significant_genes` 按 (fdr, -|log2_fc|) 稳定排序。R 的 `cds_subset` S4 对象以 `subset_cell_ids` 代替，
  `use_for_ordering` 与 `gene_short_name` fData 列不复现。
- states：只按 State 选择，子集为 group-1 cells 块再 group-2 块；`genes` 先取唯一且存在的基因，
  BH 在该子集内；行序为 genes 顺序；默认名 `State_<s>`、q=.01；detectGenes 仅注释不过滤，故不影响结果。
- volcano 准备表：plot_fdr=pmax(ifelse(is.na(q),1,q), .Machine$double.xmin)；标注行为
  significant & |fc|>log2(FC) 且不在 highlight 中；highlight 只取存在基因；新增 `facet_column`，
  facet 水平 factor 用 droplevels，否则 unique 出现顺序。空表不再拒绝（R 不拒绝）。
- custom group：State 以 `as.character` 映射；未映射的 State 在 `default_group_label=None` 时保留原 State 标签，否则取 `default_group_label`（与 R 原脚本一致）；键与标签须为非空字符串。
- 不支持的 R 选项（verbose 消息、cores、稀疏 S4 输入路径）不暴露；不合法输入 ValueError。

**R oracle**：`tests/test_monocle2_groups_r_oracle.py`（缺 Rscript 时 skip）在 legacy R 环境
monocle 2.34.0 / VGAM 1.1.14 中 **未修改地 source** 原脚本，仅对 igraph `nei` 做会话内 `.nei` 适配
（buildBranchCellDataSet 需要）。合成 56 cells × 8 genes，固定 seed、sf、`DISPERSION=.15+1.2/q`；
Python 侧打乱 metadata 行检验 barcode 对齐。tight 运行将 `diff_test_helper` 中 8 处 `epsilon = 0.1`
改为 1e-12（断言替换 8 处、剩 0 处）：p/q 容差 abs 2e-7 + rel 1e-7（与 BEAM oracle 同级；实测最大
3.6e-12），均值/FC rel 1e-12，字符串/顺序/NA/逻辑精确。源默认 epsilon=.1 只记录差距
（q 最大 .0458），不断言；该默认下 g_cross 的 `significant_genes` 顺序与 R 不同（cutoff=1 时
q 排序受早停误差影响）。volcano 图层（标注、highlight、hline、x 标签、调色板、facet 水平）、
custom group、31 个 R 错误分支（Python 均 ValueError）精确比对（`tests/test_monocle2_groups_r_oracle.py`）。
未覆盖：ggrepel 像素布局、verbose 输出、多核、R 稀疏矩阵路径。

