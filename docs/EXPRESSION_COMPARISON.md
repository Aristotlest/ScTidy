# 描述性表达比较

该模块计算明确线性尺度上的 pooled cell-weighted 均值、描述性 log2 fold change 和可选的 sample×group 均值。它不拟合模型、不产生 p/q 值、不执行检测过滤，也不等价于 Monocle 推断。

## 可运行示例

```python
import anndata as ad
import numpy as np
import pandas as pd
from sctidy.sc_expression_comparison import summarize_celltype_state_expression

adata = ad.AnnData(
    X=np.array([[2, 0], [8, 4], [3, 2], [9, 0]], dtype=np.int64),
    obs=pd.DataFrame({
        'celltype': ['T', 'T', 'T', 'T'],
        'State': [0, 0, 1, 1],
        'donor': ['A', 'A', 'B', 'B'],
        'Size_Factor': [1, 2, 1, 3],
    }, index=['c1', 'c2', 'c3', 'c4']),
    var=pd.DataFrame(index=['gene_a', 'gene_b']),
)
result = summarize_celltype_state_expression(
    adata, source='X', group_1=('T', 0), group_2=('T', 1),
    cell_type_column='celltype', state_column='State', sample_column='donor',
    expression_scale='linear_nonnegative', normalization_method='size_factor',
    size_factor_column='Size_Factor', pseudocount=0.1,
)
result['statistics']
```

第一组归一化表达为 `[2,4]` 与 `[0,2]`，第二组为 `[3,3]` 与 `[2,0]`；所以 pooled means 分别为 3/3 和 1/1，两个描述性效应均为 0。pooled mean 按所选细胞数加权；`sample_statistics` 是各已观测 sample×group 的独立描述表，不是推断输入。

## 语义与限制

`source` 必须显式为 `X`、已存在的 `layer:<key>` 或 `raw`。feature IDs 严格验证未知、重复、空值；输出按选中 source 的 feature 轴顺序，不做 symbol 合并。`expression_scale` 只接受 `linear_nonnegative`。`normalization_method='none'` 要求 `size_factor_column=None`；`size_factor` 要求显式列且所有输入细胞因子均有限、正、实数、非 bool。不会自动反变换 log 数据或估计 library size。

`group_1`/`group_2` 是两个 `(celltype, State)` 标量值；`state_values` 是两个不同的 State 值。支持字符串、bool 和有限实数，类型身份保留，故数值 `0`、字符串 `'0'`、布尔 `False` 是不同标签。缺失状态/细胞类型不匹配并计入诊断。sample 标签可缺失：该细胞仍进入 pooled mean，但不伪造 sample mean 行；`sample_column=None` 表示样本信息未知。样本数不是独立供体数的认证。

所有被选中的表达项必须为有限、非负的实数非 bool 数值。稀疏数据在验证原始存储项后才规范化重复项，且不将全体 cells×features 转为 dense。五张返回表为 `statistics`、`sample_statistics`、`group_info`、`diagnostics`、`parameters`。`pseudocount=0` 时两组均值为零的效应是 NaN（`undefined_both_zero`）；仅一组为零时为带状态的正/负无穷。没有 epsilon floor。

`max_values` 是返回表总标量字段数量的正整数上限，包含 pooled feature 表和实际有观测的 sample×group×feature 表；不是输入稀疏矩阵的大小上限。

若目标是条件间样本级推断，应先显式构建 [pseudobulk](API_REFERENCE.md#aggregate_pseudobulk)、核查独立单位/设计，再调用现有 `run_pseudobulk_de`。同主体两状态可考虑完整配对的 `run_pseudobulk_de(..., design_mode='subject_fixed_effect')`，但它估计样本级计数条件效应，contrast/reference 方向与这里的 group_1/group_2 描述效应不同。Monocle2 differentialGeneTest、branchTest/BEAM、Monocle3 run_monocle3_graph_test 和原始 R 绘图接口不在本实现中。
