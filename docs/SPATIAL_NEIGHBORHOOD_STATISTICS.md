# Spatial neighborhood statistics

本模块是两个可独立赋值的只读函数，不修改 AnnData、全局 RNG 或 metadata，不自动保存。
接受原生 AnnData 或 ScTidyObject；测试只使用合成数据，不能代替科研数据验证。
完整线性示例：[`examples/spatial_neighborhood_statistics.py`](../examples/spatial_neighborhood_statistics.py)。

## 库内 enrichment / avoidance

```python
from sctidy.spatial_neighborhood_statistics import spatial_neighborhood_enrichment
edge_statistics = spatial_neighborhood_enrichment(
    adata, graph_key='spatial_connectivities', library_column='library_id',
    annotation_column='cell_type', n_permutations=999, random_seed=42,
    exchangeability_strata=['region'], type_pairs=[('T', 'B'), ('T', 'T')],
    missing='fixed', max_working_bytes=268435456,
)
```

**零假设是 conditional random labeling，不是保持组织标签自相关的空间零假设。**
固定观测图、每个库、可选显式 exchangeability strata、每块标签数，在块内对非缺失标签均匀随机排列。
缺失标签位置固定（或 `missing='error'` 拒绝），不进入排列；isolates 的非缺失标签参与排列。
随机标记**不保持 tissue label autocorrelation**，不能检验“在相同组织标签自相关背景下额外的相互吸引”。
分层只约束所声明的块，并不自动纠正连续空间自相关、图选择或注释不确定性。

复用 `spatial_analysis._graph`：必须是 sparse、实数、有限、非负 binary、严格对称；
禁止跨库边；重复 sparse entries 合并后仍须 binary；显式零不算边。
binary self-loop 先经过权重验证再忽略，每条无向非自环边只计一次。
既有图模块未修改。没有 expression source 参数，因为只用图与注释。

固定 usable edge total 是“两端均非缺失标签的库内非自环无向边数”，包括所有未请求类型的边；
绝不因某个 pair、某次排列或类型筛选而改变分母。
数值 0 是有效类型，unused categorical level 不自动产生检验；可通过 `type_pairs` 显式请求缺席类型。
默认按所有实测非缺失类型生成 unordered pairs（含同型）；显式反向重复 pair 拒绝。
字符串和有限实数标签可用；缺失、复数、非标量标签不可作为请求类型。

结果每库每请求 pair 一行，包含：

- `observed_count`, `n_graph_edges`（包含缺失端点的边数）, `usable_edge_total`；
- `null_mean`, `null_sd`（B 个 Monte Carlo draws 的 population SD，ddof=0）；
- `effect = observed_count - null_mean`；
- `edge_fraction_residual = effect / usable_edge_total`，范围 [-1,1]，供后续患者汇总；
- `z = effect / null_sd`，仅 `status='ok'`；
- `enrichment_p_value=(1 + # permuted >= observed)/(B+1)`；
- `depletion_p_value=(1 + # permuted <= observed)/(B+1)`，包含 ties；
- `enrichment_fdr`, `depletion_fdr`：**每个库、每个 tail 单独**以所有请求 pairs 为 BH family；
- `status`：`ok`, `zero_null_sd`, `absent_type`, `no_usable_edges`。

B 必须为正整数。零 SD 的 z 为 NA，绝不产生无限显著性；其 tails 仍可计算。
无边或缺席类型时 count/null moments 可为真实 0、tails 为 1，但 z/可解释的 residual fraction 为 NA。
有边且观测等于 null 的 0 residual 则是真实 0（包括零 null variance 的情形）。
缺席类型不被解释为可比较的 interaction effect。推断只针对所请求 family，不跨库纠正。
`attrs['analysis']` 记录 null、分母、strata、seed、B、family 和排序语义。

库按类型名/字符串键排序，观测按 exact obs ID 排序，strata 按该顺序首次出现顺序处理。
因此同一运行环境固定 ID、图、参数的 observation reorder 不改变结果；修改 IDs、添加库、改 strata
可改变随机数流。所有 pairs 共用每次排列，pair 子集不改变 RNG 计划；不承诺跨 NumPy 版本逐位一致。

Workspace preflight 在复制图和分配 pair/permutation workspace 前检查
`128*n_obs + 96*graph.nnz + 128*n_pairs <= max_working_bytes`，全 pairs 生成前也检查 pair 项。
这是 numeric workspace 保守估计，不是 RSS 硬上限（不含 Python 对象、输入和输出 metadata 开销）。
一次只保留一个 permutation vector，在线 Welford moments/tail counts，无 B×cells、B×pairs
或 cells×cells dense buffer；输出必然为 libraries×pairs，运行成本约 O(B*(cells + edges*pairs))。
不做高成本运行的自动授权；大规模分析需调用方控制 B、pairs、图规模。

## 从 library residual 到 patient inference

```python
from sctidy.spatial_neighborhood_statistics import compare_spatial_neighborhoods
result = compare_spatial_neighborhoods(
    edge_statistics, libraries=library_metadata,
    patient_column='patient_id', sample_column='sample_id', condition_column='condition',
    reference='control', contrast='treated', design='independent',
    library_replicates='equal', categorical_covariates=['batch'],
    numeric_covariates=['age'], alpha=0.05,
)
library_effects = result['library_effects']
patient_effects = result['patient_effects']
inference = result['inference']
```

`library_metadata` 必须是独立的 DataFrame，含字面列名 `library` 及声明的 sample、patient、condition，
全部 ID/条件为非空字符串；这四个列角色必须不同。
patient/sample/condition 可使用 `donor_id`、`specimen_id`、`treatment` 等自定义字段名；
`library_effects` 保留这些原始字段名和标签，`inference.attrs['analysis']` 记录声明的角色字段名。
为避免 merge 中统计列被覆盖或自动加后缀，三种角色字段名不得使用保留名
`type_a`, `type_b`, `status`, `observed_count`, `null_mean`, `usable_edge_total`,
`edge_fraction_residual`；冲突在 merge 前以列出冲突与保留名的 `ValueError` 拒绝，不自动重命名。
字面字段名 `patient`、`sample`、`condition` 的既有行为不变。
两个来源表均拒绝重复列名；enrichment 同样在注释选择和图处理前拒绝任何重复 `obs` 列名。
一库一行，重复映射即使完全相同也拒绝；所有库必须与统计表精确匹配；每 pair 完整覆盖全部库。
sample 可明确包含多库/切片，但不能跨患者或条件。患者/条件内多库（包括多 sample）默认拒绝；
必须显式 `library_replicates='equal'` 才允许作为已声明技术/切片结构等权平均。
不能从 metadata 识别伪造的独立 donor ID；真实生物重复身份由调用方负责。

先取每库 bounded residual fraction，再对每个 patient-condition **等权平均各库**，不以 cells、edges、
面积或 sample 数隐式加权。任何库 undefined 都使该患者/条件 effect 为 NA，不静默省略切片；
任一患者 effect 为 NA 则该 pair 的 inference 标记 `undefined_patient_effect`，不移除患者。
原始 counts、图/注释 null 是 conditional evidence，不能把 edges 或细胞作为患者重复。

`design='independent'` 要求每患者只在一个条件，且每条件至少 2 名患者。
模型为 intercept + contrast indicator + 可选 categorical treatment dummies（排序首水平为 baseline）
及 numeric covariates，成熟 statsmodels OLS `cov_type='HC3', use_t=True`，t 使用 n-rank residual df。
协变量必须在患者/条件内完全一致，不能先平均矛盾的协变量。
rank deficient/confounded、残差自由度不足、unit leverage 直接拒绝。

`design='paired'` 要求每患者两个条件完整出现，至少 2 对；不自动删 incomplete pairs。
先在患者内构造 contrast-reference residual 差值，然后对**每患者一行的差值**拟合 OLS HC3：
intercept 是平均配对差异；numeric covariates 也取 contrast-reference 差值，intercept 表示协变量差值为零时的差异。
这是 paired difference-score 模型，不是对两条相关条件行假装独立，也不是 random-effects model；
未使用 spot/slice HC3。paired categorical covariates 明确拒绝；患者不变 numeric covariate 导致零列并拒绝混淆设计。

输出命名 dict 中三个 genuinely distinct 表：
`library_effects` 保留 counts、null mean、分母、raw residual 与映射；
`patient_effects` 固定列 `patient`, `condition`, `type_a`, `type_b`, `effect`, `n_libraries`, `status`；
`inference` 给出 contrast-reference `coefficient`, `standard_error`, `ci_low`, `ci_high`,
双侧 `p_value`, `fdr`, `n_patients`, `n_model_observations`, `residual_df`, `status`。
CI 为 1-alpha t CI；BH family 为**全部请求 pairs（含 undefined），当前单一 contrast**。
真实 constant/零残差可报告估计 coefficient（含真实 0），但不把浮点数值噪声当不确定性：
`zero_residual_variance` 时 SE/CI/p/FDR 为 NA。两个重复/两对只是硬下限，不保证可靠功效。
Monte Carlo null expectation 的误差没有纳入患者 HC3；建议做 B/seed 敏感性检查。
本实现不提供空间因果、随机效应、复杂重复结构或 batch3 pseudobulk complex design。

## Validation

`tests/test_spatial_neighborhood_statistics.py`：手算 path/triangle/disconnected、独立 direct-loop
MC tails、exhaustive triangle、NA/0/unused/strata/graph、稀疏预算与 reorder、独立 HC3 sandwich/t oracle、
患者 slice duplication、independent/paired/covariates/confounding/undefined 等。
