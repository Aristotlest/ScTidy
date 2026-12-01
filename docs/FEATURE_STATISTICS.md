# Feature CV：显式来源的描述性统计

```python
from sctidy.feature_statistics import feature_cv
result = feature_cv(adata, source='layer:counts', feature_ids=['gene_b', 'gene_a'])
result[['feature_id', 'n_valid', 'mean', 'sd', 'cv', 'status']]
```

`feature_cv(data, *, source, feature_ids=None, max_values=1000000)` 仅接受内存 AnnData 或 ScTidyObject。`source` 必填，使用 `single_cell.get_expression` 相同的 `X`、`layer:<key>`、`raw` 语义；raw 使用自身 feature axis，不按主 var 截断。不会复制整个对象或调用可能提前复制矩阵的 get_expression 路径。

返回单个 pandas DataFrame，固定列：`feature_id/n_obs/n_valid/mean/sd/cv/status`。未指定 feature_ids 时保持来源顺序；指定时保持请求顺序。来源或请求 feature ID 必须唯一且为非空字符串，未知或空请求报错。输入矩阵为 obs × feature，统计沿 obs 进行。

- `mean` 用 NumPy nanmean，`sd` 用 nanstd(ddof=1)，`cv` 用 SciPy stats.variation(ddof=1, nan_policy='omit')；不自行实现 CV 估计器。
- 真 NaN 被忽略；有效 0（包括 sparse 隐式 0）计入 `n_valid`。全 NA feature 保留。
- status 按优先级为 `all_missing`、`insufficient_observations`（有效值不足 2）、`zero_mean`、`negative_mean`、`ok`。前三类 CV 为 NaN；mean 和 sd 在各自可定义时保留。正值常数 CV=0。
- signed 抵消至零也返回 zero_mean。负均值保留 signed CV，不取绝对值；`negative_mean` 不代表无效输入，但不宜作为非负离散指标排名。
- 拒绝 bool、complex、非数值 dtype、选中值中的 Inf，以及统计输出溢出或其他非有限输出；NaN 不被转成 0。

在读取值、切片或复制矩阵前，检查所选 `n_obs * n_features <= max_values` 和原始 dtype。max_values 是非负整数元素预算，不是硬 RSS 保证。只支持 dense ndarray、CSR/CSC；拒绝 backed（请调用者自行显式 to_memory）。稀疏只复制所选列，在局部 float64 副本归并重复项（避免小整数相加溢出），每次仅 densify 一个 feature，不整矩阵 toarray。极端数值若在 float64 后端不可表示则报错，不宣称数值稳定算法已覆盖所有极值。

函数不自动归一化、log、聚合、保存、绘图或写回对象，不增加 facade/pipeline 方法。源矩阵、metadata、raw、layers 均不修改。细胞作为 obs 时结果描述细胞异质性，`n_observations` **不是生物学重复数**；不推断条件效应、不执行 bulk 或空间分析。

合成验证见 `tests/test_feature_statistics.py` 和线性执行的 `notebooks/feature_cv_validation.ipynb`；不使用真实数据。
