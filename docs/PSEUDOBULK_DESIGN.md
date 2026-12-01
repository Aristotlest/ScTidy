# 显式复杂设计 pseudobulk DE

`pseudobulk_design` 是独立薄适配层，DESeq2 路线（`method='deseq2'`；已弃用别名 `'pydeseq2'` 结果相同并发出 FutureWarning）调用内置原生 DESeq2 1.54.0 移植 `sctidy._vendor.deseq2`（不导入 PyDESeq2，见 [API_REFERENCE.md](API_REFERENCE.md) differential_expression 一节）。`run_pseudobulk_de`（含 `design_mode='subject_fixed_effect'` 配对设计）是独立入口，本模块不改变它。仅合成数据自测，不等于真实科研数据验证或因果证据。

## API 与数据边界

```python
build_pseudobulk_design(samples, *, condition, biological_unit, design_mode,
    categorical_references, numeric_terms=None, interactions=None,
    subject_reference=None, sample_column='sample_id', groupby='group')

run_pseudobulk_design_de(adata, *, source, group, condition, biological_unit,
    design_mode, design, contrast, sample_column='sample_id', groupby='group',
    min_count=10, min_samples=2, alpha=0.05, max_values=1000000)
```

- `pb` 是原生内存 AnnData，已按 sample×group 聚合的非负整数 counts；不是 cells 当作重复。`source` 显式选择 `X`、现有 `layer:<key>` 或 `raw`，不推断计数来源、不自动登记或改登记。来源声明不替代计数合法性验证。`raw` 保留独立原始 feature 轴。
- `group` 是所选 group 的 exact string 值；`condition`、`biological_unit`、`sample_column`、`groupby` 是互异的 metadata 列名。所选 group 内 sample ID 必须唯一，角色列必须是非缺失非空字符串。biological_unit 必须来自真实实验设计；接口无法识破把技术库/细胞重新命名成“独立主体”的错误声明。
- `design` 是实数非 bool DataFrame，**index 是 exact sample_id 值**（或显式 sample_column 值），不是 AnnData obs_names 或行位置。必须覆盖所选 group 的全部样本且没有额外样本；允许顺序不同，内部按 ID 对齐，不静默丢弃行。列名为唯一非空字符串，支持标点和 Unicode，不解释为公式。列不能重复，值不能 NA/非有限/复数/字符串。
- `contrast` 仅接受 named numeric Series/dict，必须将每个 design column **恰好命名一次，包括显式零**。不将缺省项补零、不接收位置向量、不模糊匹配。正 LFC 为 `contrast @ log2(coefficients)`；反转整个向量反转 LFC 和 Wald stat，不改变 SE/p/padj。
- `design_mode` 必须显式为 `independent` 或 `subject_fixed_effect`。独立模式禁止重复 biological_unit。每个观察条件至少有两个不同 biological units；这是硬下限，不是充分功效。

## Builder：有界编码，不执行 formula

`samples` 必须已经显式选成单个 group，一行一个 sample，包含上述四个角色。返回一个命名 dict，仅含两个不同表：`design_matrix` 和 `column_mapping`。不返回 counts 副本。

`categorical_references` 是 term→observed reference 的映射，必须包含 condition。每个分类 term 都必须显式给 reference；其余**已观察** levels 按 exact string 排序，不依赖输入行顺序或未使用 categorical levels。`numeric_terms` 是明确列名列表，保留原数值、不中心化/标准化。所有 term 主效应加 intercept。常数或共线项显式失败，不自动移除。

`interactions=[('condition', 'batch'), ('condition', 'age')]` 只支持两个不同已声明非主体 term 的乘积；两侧所有编码列两两相乘。禁止重复/反向重复、未知 term、自交互、主体交互与高阶式。分类/数值 term 不能与 sample/group/biological_unit 角色冲突，subject 只由重复模式显式添加。

内部列名 `intercept`、`c0_0`、`n0`、`i0_0_0` 等避免用户名字碰撞。mapping 的 `term/level/reference` 保留原名/水平，interaction 的 `left/right` 指向 mapping 中的主效应编码列。不要凭位置猜 contrast；检查 mapping 再明确赋权。可直接绕过 builder 提交自己验证过的 numeric design。

```python
built = build_pseudobulk_design(
    pb.obs.loc[pb.obs['group'].eq('T')], condition='condition',
    biological_unit='donor', design_mode='independent',
    categorical_references={'condition': 'A', 'batch': 'x'},
    interactions=[('condition', 'batch')])
design = built['design_matrix']
# Read column_mapping first: in this declared two-level example i0_0_0 is DID.
contrast = {name: float(name == 'i0_0_0') for name in design.columns}
result = run_pseudobulk_design_de(
    pb, source='X', group='T', condition='condition', biological_unit='donor',
    design_mode='independent', design=design, contrast=contrast)
```

对 A/B/C reference=A 的 builder，mapping 若确认 `c0_0=B-A, c0_1=C-A`，则 `C-(A+B)/2` 的权重为 `c0_0=-0.5, c0_1=1`，其余列为零。含交互的条件主效应是另一分类 term 参考水平/数值 term=0 处的条件效应，不自动解释为 marginal effect。

## 主体固定效应与 incomplete repeated designs

重复模式 builder 要求 `subject_reference` 是已观察主体 ID，加入 reference-coded subject 主效应。不能通过 flag 把一个独立设计冒称主体固定效应：runner 验证**每个主体 indicator 都在 supplied design column space 中**（lstsq 重构，rtol/atol=1e-8）；因此允许等价的可逆重参数化，而非依赖列名猜主体。contrast 必须对纯主体 nuisance shifts 不敏感，不能检验主体差异本身。

同一 biological_unit×condition 多行视为未解决的技术/重复测量结构，拒绝；不自动聚合或选择一行。至少两个主体在不同条件重复测量。允许不完整条件覆盖，**不要求 complete pairs，也不补伪零或删主体**，但必须通过以下全部检验：

1. 设计 full column rank、residual_df=n_samples-n_columns>0、列空间包含 intercept。
2. contrast finite、nonzero、长度/命名精确并在 row space 可估。
3. 每个观察条件至少两个不同主体。
4. 删除任意**一个完整 biological_unit**后的设计仍能估计该 contrast。这是保守的最小独立支持检查，拒绝“整体 full rank 但效应只由一个主体/唯一 bridge 支撑”的伪重复；不是 jackknife 推断或功效估计。某些数学可估但独立支持不足的 incomplete designs 会被明确拒绝。

主体固定效应是负二项均值模型中的 nuisance effects，**不是 mixed/random effects，不建模任意主体内协方差**。残余相关、时间结构、携带效应、个体斜率或方差异质性不由此自动解决；不适合时应另选有依据的方法，而非使用此接口声称已控制。subject-level 不随条件变化的 covariate 与主体固定效应共线时拒绝；condition 完全与主体/批次混淆同样拒绝。对 ill-conditioned 矩阵的 rank 判断使用 NumPy 数值容差，不保证所有极端尺度稳定性，调用方需合理选择单位。

## 后端、结果与资源

runner 返回**单个** DataFrame：`feature_id, base_mean, log2_fold_change, lfc_se, stat, p_value, fdr, passed_filter`，按原 source feature 顺序，保留原 ID。未通过 min_count/min_samples 的 feature 仍在结果中，六个统计量为真实缺失 NaN。通过 count filter 不代表后端可检验或显著；Cook/independent filtering 引入的 NA 保留。BH 范围仅当前 group/contrast 后端可检验/独立过滤集合，不跨多次调用。

严格复用现有整数/非有限/非负/int64 overflow 验证（含非规范 sparse 重复存储保守总和上限），原 library 和过滤后 library 全零均失败。`max_values` 在访问/稠密化选中 counts 前按 selected samples×**全部 source features** 检查，不是进程总内存/RSS 上限；过滤后矩阵才 dense 交给后端。设计矩阵本身是用户提供的 dense 小表，不在该 counts 元素预算中。

原生参数固定：`DESeq(full=<设计矩阵>, test="Wald", fitType="parametric", sfType="poscounts", betaPrior=FALSE, minReplicatesForReplace=7, useT=FALSE, minmu=0.5)` 与 `results(contrast=<数值>, alpha, cooksCutoff 默认, independentFiltering=TRUE, pAdjustMethod="BH")`，alpha 显式可调；poscounts size factors 与 `run_pseudobulk_de` 相同（attrs 记录 `size_factors_fit_type='poscounts'` 与 `size_factors_rule`）。显式设计矩阵不启用 DESeq2 两组 Cook 启发式（attrs `cooks_two_group_heuristic=False`；PyDESeq2 0.5.4 总是启用）。attrs `backend`/`backend_version` 记录原生移植。dispersion trend 与 prior 按 DESeq2 1.54.0 规则（与 `run_pseudobulk_de` 相同：parametric trend 只用 `dispGeneEst > 100*minDisp` 的基因；prior variance 为 MAD 规则或残差自由度 ≤3 时的 DESeq2 KL 模拟；attrs 记录 `dispersion_trend`/`dispersion_prior`/`dispersion_rule`）；DESeq2 parametric 失败时按 DESeq2 自动改用 locfit 1.5-9.12 local trend（`fitType="local"`，已移植）并发出 UserWarning；适配器不额外重试/掩盖异常。SE/stat/p/padj 均来自该原生 unshrunken contrast，而不是对 coefficient 误标。移植范围为 `betaPrior=FALSE`，不含 `lfcShrink`，任意向量 contrast 无可靠收缩保证，因此**此接口不提供 shrinkage 参数**。

不改输入（包括 design/contrast）、不设置全局 RNG、无自动 normalize/remove/save、无后台任务或新依赖。backend 内部 size factor estimation 是 DE 模型所需步骤，不写回 pb。attrs 仅便利 metadata（设计、contrast、sample→unit、范围等），不是永久审计，不包含重复大矩阵。

完整可执行合成示例：`examples/pseudobulk_design.py`。数值测试以同 counts/design/contrast 调用 R DESeq2 1.54.0（`DESeq(full=<设计矩阵>)`，测试 oracle）比较 LFC/SE/stat/p/padj（rtol 1e-10，选中基因相同），含 additive、DID、三条件（该合成数据 parametric trend 失败，与 R DESeq2 自动改用的 `fitType="local"` 对照）、incomplete repeated、complete paired 等价、反向、ID 重排及 raw 轴；只是本任务有限实现验证。
