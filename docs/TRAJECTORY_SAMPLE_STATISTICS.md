# Patient-aware trajectory statistics（batch5）

## 范围和调用

`trajectory_sample_statistics.trajectory_sample_statistics` 是独立、只读的连续表达/调控子 score Gaussian 回归接口。保留逐细胞连续 pseudotime，不计算平均 PT、不重新估计 DDRTree 或轨迹。已有 Monocle2/3 NB、ZIP、ZINB、BEAM 等接口保持不变；这里不是其 count likelihood、完整 VGAM 或 GLMM 替代品。

完整可执行合成示例：`examples/trajectory_sample_statistics.py`。输入为 cells×features DataFrame（`source='table'`）或 AnnData/ScTidyObject（显式 `X`、`layer:<name>`、`raw`）。raw 使用自己的 feature axis。外部 metadata 必须完整、唯一、精确匹配 barcode，按 ID 重排，绝不按位置猜测。features 保留请求顺序和 exact ID。

必须声明 `response_scale='continuous_expression'` 或 `'continuous_score'`。这是用户对所选尺度适合 Gaussian mean 模型的声明，不是程序科学验证；原始 counts 不受支持，也不偷偷 log/normalize。零有效。实际离散/有界 score 的均值、残差和效应解释仍需用户评估。

必须分别提供 pseudotime_column、donor_column、sample_column；这些角色不得重用同一列。sample 是技术样本/观测来源，不自动等于生物 donor；每个 sample ID 只能映射到一个 donor，一个 donor 可以有多个 sample。独立 n 是 donor 数，不是 cells 或 sample 数。默认 `min_donors=6`（允许明确设置到 3，但不能保证小样本可靠性），并非通用充分功效标准。

## 精确模型与 estimand

使用成熟 statsmodels OLS，**cell-weighted** 最小二乘均值投影。cluster robust 修正不改变系数，不使结果成为 patient-balanced；没有 donor-balanced WLS。不同细胞数的 donor 对均值拟合贡献不同。

不提供任意公式执行。numeric_covariates 是显式连续加性项，categorical_covariates 是显式分类加性项（观察到的字符串 levels 排序，首个参考）。无隐式交互。可选 group_column/group_value 仅分析明确 celltype/group；branch_column 必须同时给出有序 branches（首个为参考），其余 branch 被明确限制排除。

冻结现有 `monocle2_smooth.NaturalSplineBasis`：在限制后全部 metadata-valid cells 上一次生成 natural cubic spline，默认 df=3；knots 为 quantile，边界固定。不同 gene 的 NA mask 不重估 basis/levels。元数据缺失或非有限数拒绝整个调用，response NaN 则 feature-local 删除，inf 使该 feature NA。没有 prediction 公共 API，因此不会在 newdata 上重新估计 basis。

无 branch：`Y = intercept + spline(PT) + numeric + categorical + error`。
有 branch：再加 branch 主效应与 `spline(PT):branch`。

- `trend`：joint spline coefficients=0；有 branch 时是**参考 branch** 的趋势，不是所有 branches 总趋势。
- `branch_interaction`：所有 spline×branch coefficients=0；仅检验趋势差异，branch 主效应始终是 nuisance，非 BEAM 的主效应+交互联合检验。
- `branch_trend:<level>`：对应 branch 的 base spline+interaction 系数联合为零（reference 为 base）。不把单个 spline 坐标符号解释为斜率。

返回 `design` 的 exact X、`contrasts` 的 exact R、`feature_cells` 的 gene-local行 ID、`coefficients`、`covariance` 和 `parameters.spline`（knots/boundary/transform），不重复保存大响应矩阵。多个结果在一个命名 dict。

## 支持、数值边界和不确定性

每个 feature-local mask 重新计算支持、design rank 和 residual df。默认至少 20 cells，N>P，design fullrank；每 branch 至少 min_donors 个合格 donor。每个 donor×branch 至少 max(min_cells_per_donor, spline_df+2) cells 且 `[1,spline]` fullrank（因此足够不同 PT），支持表包含 cells、samples、distinct PT、range、rank、eligible。branch 比较还要求在各 branch PT range 交集内，各 branch 至少 min_donors 个合格 donor，避免完全外推比较；这不保证更精细的分布重叠或不存在混杂。分类 covariate 的每 level 至少两个 donor。无法由单个 donor 独占的设计方向通过 unit cluster leverage 检查；这不是对所有未观测混杂的识别证明。

预检 cell leverage 与 cluster leverage：thin QR Q，max cell row平方和及 max donor `lambda_max(Q_g'Q_g)`；>=1−1e−8 则不推断。常量（含全零）response、数值确定性拟合、too few donors、未复制 covariate、rank-deficient design 都保留 NA 原因，不制造显著 p。确定性阈值为 residual norm <=1e−10 × centered response norm。

使用 CR1：`V = G/(G-1) * (N-1)/(N-P) * (X'X)^-1 [sum_g s_g s_g'] (X'X)^-1`，`s_g=X_g' residual_g`。来自实际 statsmodels `OLS.fit().get_robustcov_results(cov_type='cluster', use_correction=True, df_correction=True, use_t=True)`。

joint Wald：`F=(R beta)' solve(R V R', R beta)/r`，参考 `F(r,G-1)`；系数 t/95% CI 使用 G−1，不是 cell residual df。暴露 df_num、df_denom、residual_df、covariance_rank。cluster score sandwich rank <=G−1；不对 rank-deficient 全 covariance 求逆。仅在 tested subspace 满秩、r<G、最小 eigenvalue >最大绝对 eigenvalue×1e−10，且 >`var(Y)*norm(R (X'X)^-1 R',2)*1e−12` 时检验；否则 `singular_or_insufficient_cluster_test` 且 p/q NA。系数也有相应 variance floor。协方差全矩阵可以奇异而某个预先指定 contrast 可估；不强行求其全逆。

`exploratory=True` 是明确的纯描述模式：可保留单 donor 的系数及设计矩阵（X×beta 可用于训练行描述），所有推断 p/q/SE/CI 均 NA，无 covariance。结构不成立时系数仍 NA；有拟合但支持不足时记录具体 reason。不声称普通 OLS SE 消除了 cell pseudoreplication。

donor-cluster covariance **conditional on supplied estimated pseudotime**，不传播轨迹/root/branch估计的不确定性，不支持因果推断。G−1 是有限 cluster reference，不是一般小样本精确检验。technical duplicate cells 不增加 G；CR1 中 (N−1)/(N−P) 随 N 变，所以不承诺复制行后 p 精确不变。

BH family 为**每个 named joint term 内所有 status=OK 的 selected features**；失败/NA 不填 p=1、不参与分母。不跨 term 合并。系数 p 未校正，无 coefficient q；需由用户事先定义额外解释策略。

## 资源和副作用

在 basis 或 dense gene 提取前检查 selected dimensions 的 dense workspace estimate（默认64 MiB）：X、临时向量、selected-feature covariance/coefficients。不是硬 RSS 上限，不含 Python 对象、输入或稀疏格式转换的全部开销。逐 feature dense 提取，稀疏源不全量 toarray；不支持 backed/lazy，不改变输入、不自动保存。

## 验证边界

合成测试包含独立 X/score sandwich、CR1、t/F/CI 与 statsmodels cov_cluster/实际 robust fit 三方数值核对；已知趋势/null/interaction、混杂校正、响应符号反转、barcode重排、raw独立轴、sparse、有效零、NA后支持重检、常量、确定性、few clusters、奇异协方差、缺失branch、支持不足、单 donor exploratory 与重复技术行。以上仅为合成测试，不代表真实患者数据的科学验证。无真实数据、R、安装、联网或保存分析结果。
