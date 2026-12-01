# EMT expression-pattern scoring

本模块只有两个独立公开函数，不接入 facade/pipeline，不内置或下载 signature，不写回输入，不自动保存科研结果，也不绘图。

```python
score_emt_signed_z(expression, signature, *, expression_scale, memory_budget_mb=512)
score_emt_ks(expression, signature, *, observation_unit, expression_scale, ks_method,
             memory_budget_mb=512)
```

## 输入与责任

`expression` 必须是 **gene × observation pandas DataFrame**。不隐式转 AnnData/稀疏对象。两轴 ID 为唯一、非空字符串；精确键匹配，不改大小写、不猜轴、不聚合重复。整个矩阵必须为有限、非负、实数 numeric dtype；拒绝 bool/complex/NA/NaN/Inf，合法 0 不是缺失。

`signature` 必须由调用者在本地显式读入为 DataFrame，非空且每个 gene 只出现一次（同类重复也拒绝）。signed-z 使用 `gene,sign`，sign 仅实数非布尔 -1/+1；KS 使用 `gene,class`，class 仅 Epi/Mes。不由 sign 推断 Epi/Mes。额外列不进入计算或返回支持表。调用者必须在分析记录中保存 signature 的真实出处、版本、物种和 gene namespace，并确认与表达匹配。API 只验证结构，不能认证签名的生物学权威性。

`memory_budget_mb` 是可覆盖的正有限 MiB 预算（默认 512）。在数值扫描和工作数组复制之前，估计最多 1024 行扫描工作区、匹配签名数组、结果表及支持表开销；超预算报 MemoryError。扫描全输入时分块，不制作整个矩阵的无界副本。估计不是硬 RSS 上限，也不包括已存在输入、Python/pandas/BLAS/SciPy 的全部内部开销。

## signed-z：跨样本标准化

仅接受 `expression_scale="linear_nonnegative"`；至少两个 **sample**，恰好计算一次 `y=log2(x+1)`。不支持把 cell 解释为独立样本的用法。

对测到的签名基因 g：

- `sd_g = SD(y_g., ddof=1)`；`z_gs=(y_gs-mean(y_g.))/sd_g`。
- 按 gene 键连接 sign；`contribution_gs=sign_g*z_gs`，绝不按行位置乘 sign。
- 仅非常量且 `sd_g>0` 的基因 effective；不使用任意 epsilon 删除低方差基因。
- `score_s=sum_effective(contribution_gs)/n_effective`。
- `positive_contribution` 和 `negative_contribution` 分别累加正/负 sign 的 **signed** contribution，均除以同一个 `n_effective`，两项相加等于 score。不是分别除以两侧大小，也不是独立 enrichment，更不默认表示 Mes−Epi。

缺失基因 status=missing，不填表达 0、不进入分母。没有任何测到的签名基因时报错。常量基因（包括全 0）status=constant，其贡献为 NA、不贡献 0、不进入分母。全部常量时每个样本 score 及两侧贡献均 NA，n_effective=0，status=all_constant。总分母>0但某符号侧无有效基因时，该侧贡献为 0。表达 0、标准化后 0、正负抵消的 score=0 都合法。

返回普通 dict：

- `statistics`：observation、score、n_effective、status、n_positive/n_negative、positive_contribution/negative_contribution。
- `support`：gene、sign、present、status，保留原签名顺序和 missing/constant 的显式理由。
- `contributions`：测到的签名 gene × sample；constant 行 NA，missing 不伪造行。
- `parameters`：声明的 scale、transform、ddof、分母定义、sample 单位及内存估计。

样本集合决定标准化；更换 cohort 必须重算，不能把不同 cohort 的分数当共同绝对标尺。修正 legacy R 的 genes/gene 字段不一致与 sweep 位置错配；公式对齐不代表已经得到 R oracle 逐值证明。

## KS：单 observation 内的两个基因分布

必须显式指定 `observation_unit="sample"|"cell"`、`expression_scale="linear_nonnegative"|"log_nonnegative"` 和 `ks_method="exact"|"asymp"|"auto"`。函数内不变换尺度，method 原样传给 `scipy.stats.ks_2samp`。每个 observation 的测到 Epi/Mes 都至少 1 个，允许两侧大小不同；一侧无支持即报错。

`statistics` 六个 SciPy 原生字段：

| 字段 | SciPy 调用 |
|---|---|
| D_two / two_sided_p_value | KS(Mes,Epi,two-sided) |
| D_mes_epi_greater / mes_epi_greater_p_value | KS(Mes,Epi,greater) |
| D_epi_mes_greater / epi_mes_greater_p_value | KS(Epi,Mes,greater) |

**greater 指 CDF 而非表达更高**：`D_me=sup(F_mes−F_epi)`，`D_em=sup(F_epi−F_mes)`。Mes 表达整体更高时 F_epi 较大，D_em 较大，最终倾向正分。

严格保留 legacy 分支优先级：

1. 若 `p_me < .05`，score=`-D_me`，branch=mes_cdf_greater_significant。
2. 否则若 `p_em < .05`，score=`+D_em`，branch=epi_cdf_greater_significant。
3. 否则若 `D_em >= D_me`，score=`+D_em`，branch=nonsignificant_positive_or_tie。
4. 否则 score=`-D_me`，branch=nonsignificant_negative。

恰好 .05 不进入显著分支；同时满足时第一分支优先；D 相等取正，全 0 是有效 score=0。非显著分支的非零分数不代表统计显著。

另返回 observation、score、branch、n_epi/n_mes、mean_epi/mean_mes、ties、scipy_warnings。mean 只是输入尺度上的表达摘要，不是 enrichment。ties 表示合并两向量内存在重复值。support 保留 gene/class/present/status（effective 或 missing）。parameters 保留 SciPy 版本、`method_requested`、scale/unit、固定阈值与资源估计。SciPy 不暴露成功使用的 algorithm，所以 `algorithm_used="not exposed by scipy"`；不会把请求 method 当作已证实成功路径。捕获的警告逐 observation 记录，并以原 category 重新发出，调用者自己的 warning filter 仍生效。

exact 是连续分布零假设下的计算，不是 tie-aware permutation oracle。auto 切换、exact 失败回退及警告、R 版本和 ties 处理都可能影响 p 与最终分支。本实现明确为 **SciPy-backed descriptive score**，没有 R 逐值等价声明。

## 验证与读法

`tests/test_emt_scoring.py` 使用人工 ID/数值，含手算 log2 与 ddof=1、共同分母、无支持/常量/0、输入与签名不变性、重排与拒绝路径；KS 六字段用直接 SciPy 对照（接线 oracle，不是独立 p 算法证明），D 用经验 CDF 独立检查。另测不等签名大小、小样本真实非显著向量、严格 .05/优先级/正 tie 的人工统计量，以及 **窄 mock warning 透传**（不声称真实回退已经发生）。

`notebooks/emt_scoring_validation.ipynb` 是已执行的线性合成示例，签名表仅为算法演示标签，不是真实 EMT 签名；包含两个函数、支持/贡献读法与不变性检查。未使用真实数据，无科研结论。

这是表达模式评分，**不是 EMT 发生、来源、谱系转换或 CAF 来源证据**。单 observation 内的 KS p 不是患者组间检验，基因不保证独立；细胞不能当患者生物学重复。两个估计量也不能与 GSVA/UCell 互换。测量与签名交集只是支持范围，不发明 matched-null 背景或控制基因抽样。
