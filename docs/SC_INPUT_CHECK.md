# 基础输入检查

这是基础流程第 1 项，唯一职责是对单细胞输入做只读、问题导向的结构检查。它不执行注释、QC、doublet、过滤、物种推断、ID 转换或下游分析。

## 接口与问题表

```python
check_sc_input(data, *, source=None, sample_column=None, library_column=None,
               gene_symbol_column=None, species=None, cell_calling='unknown')
```

`data` 可以是原生 `anndata.AnnData` 或 `ScTidyObject`。返回原生 `pandas.DataFrame`，列且仅列为：

| 列 | 含义 |
|---|---|
| `severity` | `error`、`warning` 或 `info` |
| `check` | 稳定的检查名称 |
| `message` | 简洁原因和计数，不放 barcode 或大列表 |
| `n_affected` | 可定量影响数；未知为 pandas nullable `Int64` 的 `NA`，不以 0 代替 |

没有问题的检查不会产生成功行；空表只表示本函数没有发现问题，不表示输入通过，也不表示下游 ready。函数不打印、不发 `warnings.warn`，不把问题保存到输入对象。`sc_input.CheckScInput` 是同一函数别名；`ScTidyObject.CheckScInput` 是局部导入转发。

## 来源与矩阵

`source` 只能是 `X`、`layer:<name>` 或 `raw`。省略时只读取 `uns['sctidy']['defaults']['source']`；缺失或损坏会报告问题，不猜 `X`、counts layer 或文件名。明确 source 即使没有 registry 也可以检查，但 provenance 为 unknown warning。registry 的 `kind='counts'` 只是上游来源声明，不是科学真实性证明；矩阵像整数或层名为 `counts` 都不改变这一点。已登记的非 counts 来源（例如 `log_normalized`）报告 error，不自动 register。

只支持内存中的 NumPy 和 SciPy sparse 矩阵。backed 对象报告明确 error，绝不读取或加载矩阵；lazy/Dask/其他矩阵报告 unsupported，绝不隐式 `np.asarray` 或触发计算。稀疏矩阵先复制 COO 检查原始 stored entries，再在复制品中转 CSR、合并重复项并复查；不 dense、不修改输入。检查有限、非负、非 bool/complex/string 的实数计数，整数 float 有效，零有效；不计算总 count、检测基因数或比例，不删除细胞。

观测和所选 source 的 feature ID 必须是唯一、非空、非缺失字符串；检查空轴和 shape mismatch。`raw` 使用 `raw.var`/`raw.var_names`，可以和 `adata.var` 有不同 feature 轴。obs metadata 列名也检查合法、唯一；显式 sample/library/symbol 列缺失或值缺失、空白、非法时报告 error。数值身份值可用且不改值。未提供 sample/library 时只给 info，不把 `orig.ident`、sample、library、donor 互相猜成同一身份；不存在 library 只提示 capture-based doublet 检查需要补充信息。

`species` 只接受 `human`、`mouse` 或 `None`；None 是 unknown info。`gene_symbol_column` 未提供时不猜 `var_names` 是 SYMBOL；提供时只检查所选 var 列，重复 symbol 合法。`cell_calling` 只接受 `unknown`、`filtered`、`raw_droplets`：unknown 给 info，raw droplets 给 warning，filtered 只记录调用者声明，不验证。

## 合成调用

以下示例完整在线性构造输入，不读取真实科研数据：

```python
import anndata as ad
import numpy as np
import pandas as pd
from sctidy.sc_input import check_sc_input

X = np.array([[3, 0, 1], [0, 2, 0]], dtype=float)
adata = ad.AnnData(
    X=X,
    obs=pd.DataFrame(
        {'sample_id': ['s1', 's2'], 'library_id': ['lib1', 'lib1']},
        index=['cell-1', 'cell-2'],
    ),
    var=pd.DataFrame(
        {'symbol': ['GeneA', 'GeneB', 'GeneC']},
        index=['feature-1', 'feature-2', 'feature-3'],
    ),
)
adata.layers['counts'] = X.copy()
adata.uns['sctidy'] = {
    'sources': {
        'layer:counts': {'kind': 'counts'},
    },
    'defaults': {'source': 'layer:counts'},
}
issues = check_sc_input(
    adata,
    sample_column='sample_id',
    library_column='library_id',
    gene_symbol_column='symbol',
    species='human',
    cell_calling='filtered',
)
print(issues)
```

检查结束后 `adata.obs`、`adata.var`、`adata.X`、layers、raw、obsm、obsp 和 uns 都保持调用前内容。后续 QC、注释和 doublet 流程必须获得单独范围确认。

相关对象与导入契约见 [OBJECT_IMPORT.md](OBJECT_IMPORT.md)，公开 API 索引见 [API_REFERENCE.md](API_REFERENCE.md)。
