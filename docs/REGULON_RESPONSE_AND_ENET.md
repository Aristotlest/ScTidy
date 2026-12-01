# Regulon 条件响应与 elastic net

两个独立、可选的辅助分析入口，不修改现有 HC＋pseudotime 的候选分级。条件响应不自动进入 Tier1，elastic net 的入选也不替代 HC/PT 证据。

业务合同参考 `r_scripts/analyze_pyscenic_conditions.R` 和 `select_pyscenic_elastic_net.R`；Python 复用已有 AUC 验证、SciPy/NumPy 和 scikit-learn，运行时不调用 R。elastic net 默认 `backend='sklearn'`；`backend='glmnet'` 用 `_glmnet_binomial` 复刻 R 的 cv.glmnet 路径（见下文“glmnet 后端”）。

## 输入与共同约定

- `auc`：细胞 × regulon 的连续 raw AUC DataFrame，不是 z-score、binary activity 或表达矩阵。regulon 名（包括 (+)/(-)）原样保留。
- `metadata`：barcode-indexed DataFrame；必须与 AUC 有完全相同的唯一非空字符串细胞 ID。AUC 自动按 metadata 对齐，metadata 不被修改。celltype／sample 标签为非缺失、非空字符串；unused categorical 水平不生成假组。
- 单结果表保持 DataFrame，多结果为命名 dict；无隐式文件保存或输入写入。
- 无新增依赖；测试所用 backend 为 scikit-learn 1.7.1。

## 1. 四条件响应

```python
from sctidy.sc_regulon_conditions import analyze_pyscenic_conditions

conditions = analyze_pyscenic_conditions(
    auc, metadata,
    sample_design=sample_design,
    genotype_levels=['reference', 'comparison'],
    treatment_levels=['baseline', 'target'],
    cell_type_column='celltype',
    sample_column='sample_id',
    min_cells_per_sample_group=1,
    module_table=hc_table,  # 可省略；原生 analyze_pyscenic_modules 返回的长表
)
response = conditions['response_df']
sample_auc = conditions['sample_df']
module_response = conditions['module_summary']
```

`sample_design` 必须恰有四行、仅有 `sample_id`、`genotype`、`treatment` 三列，覆盖显式给定的 2×2 组合，每条件一个样本。样本 ID 不解析、不猜测。levels 顺序决定方向，与设计表行序或字母序无关；字符串内的分隔符不参与组合键构造。

`sample_df` 覆盖每个 regulon × 观察到的 celltype × 四个设计样本，包括没有任何输入细胞的设计样本。`cond_n_cells` 为总细胞数，`cond_n_valid` 为该 regulon 的非缺失支持量，均值忽略 NA 但保留有效 0。低于 `min_cells_per_sample_group` 则均值为 NA，不补零。AUC 的 Inf/负值报错；输入样本可为设计的子集，但不可包含设计外样本。

`response_df` 保留所有 regulon × celltype，列出四个条件均值和：

- `cond_reference_treatment_delta = reference target − reference baseline`
- `cond_comparison_treatment_delta = comparison target − comparison baseline`
- `cond_response_difference = comparison delta − reference delta`

任何必需比较项缺失，相关差值就为 NA，并有三个 `cond_*_comparable` 标记。没有细胞 p 值、比例、logFC 或 CI；差之差只是算术响应差，**不是交互作用检验**。这是每条件一个样本、无生物学重复的描述性设计，不支持多重复推断模型。

可选 `module_table` 接受原生 HC 长表的 `regulon`、`module`、`hc_tree_eligible`（对应 R `module_result$modules$hc_eligible`）；独立映射表也可显式命名 `hc_module`。每个 regulon 的模块／tree eligibility 必须一致；同一 regulon 的重复分组行只折叠一致分配。与 R 一致：`hc_tree_eligible` 可为 nullable boolean，NA 视为不合格；合格但 `hc_module` 为 NA 的 regulon 不进入模块汇总（不报错）。`hc_module` 须为正整数或 NA（R 的 `as.integer` 截断不复刻，非整数报错）。输出映射列为 `hc_module`（Int64）、`hc_tree_eligible`（boolean，未在表中的 regulon 为 NA）。不是 hc_main_eligible，也不借此剔除响应行。

`module_summary` 的分母为完整 tree-eligible 模块成员，即使该成员不在当前 AUC 或无法比较也不缩小分母；单独给出可比较比例、平均／中位差、正／负／零数量。正负比例以可比较成员为分母，无可比较成员则 NA。此为成员一致性汇总，不是独立样本检验。未传模块时模块表为空。

行序与 R 一致：`sample_df` 按设计表行序的样本 → cell group → regulon（AUC 列序）；`response_df` 按 cell group → regulon；`module_summary` 按模块号升序 → cell group → contrast（`reference_treatment`、`comparison_treatment`、`response_difference`）。cell group 顺序同 R `.psm_group_levels`：categorical 取已观察的 categories 顺序（unused 剔除），否则按 AUC 行（细胞）顺序首次出现；输出 `cell_group` 保留 metadata 列 dtype。

`diagnostics` 与 `settings` 的键与 R 列表一致（含 `group_levels`、`group_counts`、`sample_coverage`（含 `cond_n_groups_with_cells`）、`observed_input_samples`（码点排序，等同 R C locale）、`missing_design_samples`、`condition_sample_ids`、`response_contrasts`、`contrast_labels`、`module_result_supplied` 等）。因原生接口固定 cells × regulons DataFrame 与 exact barcode 策略，`annotation_source='cell_metadata'`、`auc_orientation='cells_by_regulons'`、`n_cells_unmatched=0`、`n_cells_excluded_missing_annotation=0`。

R oracle（`tests/test_regulon_conditions_r_oracle.py`，source 原 R 脚本，不改动）：3 组参数（默认；`min_cells_per_sample_group=3` + 模块表 + factor 分组含 unused 水平；缺一个设计样本 + 反向 genotype/treatment levels + 阈值 2），含 NA AUC、全零 regulon、稀有细胞群、AUC 与 metadata 细胞顺序不同、打乱的设计行序；`sample_df`/`response_df`/`module_summary` 行序、字符串、整数、逻辑、NA 位置逐项一致，浮点 rtol 1e-10；11 个 R `stop()` 分支在 Python 中同样报错。未覆盖：R 的部分 barcode 交集与缺失注释细胞的剔除（ScTidy 不提供该行为：原生接口采用 exact barcode 策略并报错）、Seurat 对象输入。

## 2. 按样本分折的 elastic net

```python
from sctidy.sc_regulon_elastic_net import select_pyscenic_elastic_net

enet = select_pyscenic_elastic_net(
    auc, metadata,
    cell_type_column='celltype', sample_column='sample_id',
    alpha=.5, n_folds=3, n_repeats=5,
    cs=(.01, .1, 1., 10.), selection_rule='1se',
    min_selection_frequency=.5, random_seed=123,
)
all_coefficients = enet['df']
candidates = enet['candidates']
fold_assignments = enet['fold_assignments']
```

每个 celltype 做一次 one-vs-rest binomial elastic-net 选择，每个重复用分组 CV 调参，再在全部输入细胞上重拟合系数。所有非恒定 regulon 都进入模型，不按 HC、RSS、condition 或 PT 预筛。全局恒定 regulon 保留为 coefficient=0、frequency=0、constant 原因，永不入选；scikit-learn 支持仅一个非恒定特征，无需为了兼容 glmnet 人为补列。

### glmnet 后端（`backend='glmnet'`）

复刻 R `select_pyscenic_elastic_net` 的语义，λ 路径与 CV 由 `_glmnet_binomial` 驱动，每个 λ 的 IRLS＋坐标下降求解器为 clean-room 实现 `_glmnet_irls`（依据 Friedman, Hastie & Tibshirani 2010 及 glmnet 帮助页/vignette 编写，glmnet 4.1.10 仅作黑盒 oracle，现行 oracle 为 glmnet 5.2 / R 4.6.2，重生成的 fixture 数值与 4.1.10 版逐字节相同；规格、决策与出处见 `docs/cleanroom/glmnet/`）。不做 strong-rule 筛选，每个系数均参与循环。收敛阈值为绝对量 `0.5 × thresh × null deviance`（归一化权重尺度，决策 D7：该系数在黑盒比较中重现 glmnet 的坐标下降轮数；本仓库两个 oracle 测试在系数 1.0 与 0.5 下均通过，按 D7 采用 0.5）：

- 每个重复调用 `cv.glmnet(family='binomial', type.measure='deviance', standardize=TRUE)` 的等价实现：全数据 λ 路径，各折沿同一路径拟合，系数取全数据拟合在所选 λ 的值（原 AUC 尺度）。
- `selection_rule='1se'`／`'min'` 对应 `lambda.1se`／`lambda.min`；非有限 λ 报告为数值失败，不静默替换。
- 类平衡权重按 R 在全部细胞上计算一次（`raw_w/mean(raw_w)`），再按折取子集；与 sklearn 后端“训练折内重算权重”不同。
- 样本分折按 R：打乱唯一样本后轮转分配，至多 100 次尝试，训练和测试折都须含两类。随机数用 R 默认 RNG（Mersenne-Twister＋Rejection 抽样，`sc_cell_cycle._RRandom`）在 `set.seed(random_seed)` 后的同一条流，细胞按 AUC 行序、组按 R 水平序（categorical 取观测到的类别顺序，否则按首次出现），因此同一输入、同一 seed 下折号与 R 逐位相同；也意味着折号随 AUC 行序变化（与 R 相同，sklearn 后端则按 barcode 排序不受行序影响）。`random_seed` 须 <2**31（R 整数 seed）。
- 非恒定特征少于两个时按 R 报告 `insufficient_nonconstant_features`，不拟合。
- `cs`、`max_iter`、`tol` 只属于 sklearn 后端，glmnet 后端传入非默认值直接报错。R 默认 `nfolds=5`，本函数默认仍为 3，需要与 R 对齐时显式传入。
- `cv_summary` 列为 `enet_lambda_choice, enet_lambda, enet_deviance, enet_deviance_sd, enet_nfolds, enet_intercept, enet_reason`；`cv_path` 为每个 λ×折的 deviance（`enet_lambda` 代替 `enet_C`）。失败重复的报告方式与 sklearn 后端相同（R 为直接 stop）。

R oracle：`benchmarks/regulon_elastic_net/exporter.R` 在合成 AUC（180 细胞、6 样本、3 组、8 个变化 regulon＋1 个恒定）上运行 R 函数，导出折号与结果；`tests/test_regulon_elastic_net_glmnet_oracle.py` 用相同 seed 端到端运行，折号逐位相同后比较结果。两个用例（`lambda.1se`＋类平衡、`lambda.min`＋等权）中所选 λ 相对误差 ≤1.6e-15，入选集合、方向、选择频率和非零模式完全一致；CV deviance 最大绝对差 1.4e-4、SD 4.7e-5，重复系数最大绝对差 4.5e-3（系数量级 45，约 1e-4 相对），来自两边求解器收敛精度不同。以上数值在换用 clean-room 求解器后重新测量（2026-11-24，阈值系数 0.5 与 1.0 结果相同）。

### 分折、预处理和权重（sklearn 后端；sample_column 要求两后端相同）

- 必须显式或默认使用有效 sample_column；不允许 None，不回退细胞随机分折。默认 n_folds=3，允许四样本数据在各样本均含两类时开展探索性选择；与旧 R 默认五折不同。
- 使用 StratifiedGroupKFold，每个样本整块归一折。对可行性至多尝试 32 个确定性布局，**只检查类别覆盖，不看拟合质量**；不减少折数、不悄悄跳折。训练和测试折都必须含两类。
- 样本数少于折数、承载任一类的样本不足、无法构造合法布局、训练折所有预测量恒定时，保留候选表并明确不可评估。不要将“未能评估”解释成“没有信号”。
- StandardScaler 仅在训练折拟合，测试折只 transform；最终系数模型另在全数据拟合。没有全数据标准化后再 CV 的泄漏。
- `class_balance=True` 默认使训练折两类总权重相等，类内细胞等权；验证 deviance 同样作类平衡。`False` 为细胞等权。两者都**不是样本等权**。按样本分折防止样本跨折，不消除大样本在拟合目标中的细胞权重。
- Elastic net 要求 complete raw AUC。任意 NA/Inf/负值明确报错；不自动填补缺失，不静默整行／整列删除。需要使用者上游显式选择合适的完整矩阵。

### 选参与系数（sklearn 后端）

后端为 `LogisticRegression(penalty='elasticnet', solver='saga')`。alpha 是 L1 mixing ratio，范围 `(0,1]`；纯 ridge 不作稀疏筛选。

cs 是 scikit-learn **逆惩罚**的正有限候选网格；不是 glmnet 的 lambda，不能直接数值换算冒充等价。每个 C 的验证 deviance 为二倍 binary log loss；各折等权平均，SE 为折间 SD/√折数。

- `selection_rule='min'`：最小平均验证 deviance。
- `'1se'`：在最优值加其 SE 范围内，选择最小 C，即最强惩罚。并非 R lambda.1se 的逐位实现。

所有 full-data 系数换回原 raw AUC 尺度，intercept 同步还原，保存在 cv_summary。`enet_coef` 为所有请求重复（包括真零系数）的平均；`enet_selection_frequency` 为非零重复数／请求重复数。跨重复方向可为 positive、negative、mixed 或 zero。达到频率阈值且至少一次非零才 selected，不作 top-N 截断；不同 regulon 的原尺度系数大小不宜直接横向比较。

若任意请求重复失败／不收敛，该组整体 frequency／coef 汇总保留 NA、selected=False；不将分母偷偷改为成功重复数。已成功重复的系数和实际 CV 路径仍保留供审查。

返回：
- `df`：全部 regulon × celltype，包括常数、未入选、不可评估行。
- `candidates`、`regulon_names`：显式入选子集及唯一 ID。
- `repeat_coefficients`：成功重复的全数据原尺度系数。
- `cv_summary`：重复的选定 C、deviance、SE、原尺度 intercept、原因。
- `cv_path`：实际完成的各 C × fold 验证 deviance。
- `fold_assignments`：repeat、目标组、barcode、sample 和 fold，可直接检查 sample leak。
- `diagnostics`：每组完成／请求重复数、是否可评估及原因。
- `settings`：实际后端、seed、惩罚网格、预处理、权重及推断边界。

这些是 **tuning CV 与当前数据集内选择敏感性**，不是外部测试集性能、独立患者稳定性或因果效应。未做 nested CV、患者重复测量校正或条件归因。如果多个测序样本来自同一个患者，应传患者级 ID 以防该患者跨折；不足折数时接受不可评估结论，而非拆细胞凑重复。

## 示例与入口

完整合成示例：[regulon_response_and_enet_example.py](../examples/regulon_response_and_enet_example.py)。从项目根目录运行：

```bash
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
python -B examples/regulon_response_and_enet_example.py
```

已有 `>>>` compiler 可将 AUC 作为第一参数，metadata 和设计仍为显式参数。

本模块没有自动把结果合并进 integrate_pyscenic_evidence，也没有更改其 HC＋PT 的 Tier1 定义。
