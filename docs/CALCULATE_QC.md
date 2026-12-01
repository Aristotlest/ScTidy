# CalculateQC：仅每细胞 counts QC

另有 R pattern 入口 `add_seurat_qc_metrics(data, *, source, species='human', mitochondrial_column='pct_mt', hemoglobin_column='pct_hb', ribosomal_column='pct_rb', preserve_existing_mitochondrial=False, overwrite=True, inplace=False)`。它对显式 counts 源按 human（`^MT-`）/mouse（`^mt-`）大小写敏感基因名 pattern 计算百分比，不使用下述 feature flags。零总量返回 NaN；`preserve_existing_mitochondrial=True` 保留已有 mt 列并将其排除在覆盖碰撞检查之外。False 覆盖策略仅检查实际写入的列，输入默认不变。不保存文件。R `run_seurat_qc_report.R` 不计算这些百分比，只读取已有 metadata 列；其 Python 对应 `sc_qc_filter.preview_seurat_qc/filter_seurat_qc/run_seurat_qc_report`（见 [FILTER_QC.md](FILTER_QC.md#r-run_seurat_qc_reportr-入口)）直接使用本函数写入的 `pct_mt` 等列。

基础第 3 项 CalculateQC 契约。本页只描述 CalculateQC，不覆盖后续独立 FilterQC；FilterQC/MAD 见 [FILTER_QC.md](FILTER_QC.md)。

```text
calculate_qc(data, *, source, overwrite=False, inplace=False)
obj.CalculateQC(*, source, overwrite=False, inplace=False)
```

新模块 `sc_qc` 接收 AnnData 或 ScTidyObject，返回同类型；默认完整独立副本，显式 inplace=True 返回同对象。仅接受 Python bool 选项。source 必填 X、layer:<key> 或 raw，不寻找 counts、不推断来源、不改变默认 source。拒绝 backed/lazy、原位 view（默认 view 可复制），空 cell/所选 feature 轴拒绝。全部普通校验与候选构造在提交之前，不承诺内存耗尽、并发或恶意自定义对象事务回滚。

## 输出与缺失

只写 obs 八列：int64 `nCount_{assay}`, `nFeature_{assay}`；float64 `pct_mt/pct_rb/pct_hb` 与 `pct_mt_unknown/pct_rb_unknown/pct_hb_unknown`。`{assay}` 为 `RNA`（单细胞，默认）或 `Spatial`：仅当 `uns['sctidy']['assay'] == 'Spatial'`（空间 reader 与 assay 名为 Spatial 的 Seurat 导入会写入）时用 `Spatial`，其他情况一律 `RNA`；不按数据形状推断。没有 `qc:` prefix、status 或 per-feature QC。非输出 metadata、旧 qc: 列、矩阵/raw/layers/图保持不变。原位不替换任何矩阵引用；默认复制隔离普通嵌套 obs/var/raw.var、uns 及原生槽（包括类别、NA）。大对象完整复制有内存成本；任意自定义对象不作普遍隔离保证。

所选源 var 必须含 qc_mt/qc_ribo/qc_hb；raw 仅查 raw.var，不借主 var 补齐或重排。缺列应先对该 feature 轴注释。flag 允许 bool、numeric 0/1/NA，不接受字符串、complex、inf 或其他数。NA 不能视为 0。

- nCount_{assay} = 每细胞所有 counts 总和；nFeature_{assay} = 合并稀疏重复条目并去存储零后，正 counts feature 数。
- pct_{set} = 100 * sum(counts[flag == 1]) / nCount_{assay}（set: mt、rb（qc_ribo）、hb）。
- pct_{set}_unknown = 100 * sum(counts[isNA(flag)]) / nCount_{assay}。
- 部分 NA：已确认成员比例是真实集合比例的下界，不是假定完整集合。部分已知但某 cell 只表达 unknown 时，已确认比例 0、unknown 100。
- 整类全 NA：已确认比例 NA；非零总量时 unknown 100。全已知空集合：两比例为 0。
- nCount_{assay}=0：全部六个百分比 NA，nFeature_{assay}=0。百分比是 0–100，不是 0–1。

复用 sample_analysis._counts：只接受有限非负整数值（非 bool/complex），全部存储值总量不超过 int64 max 的保守上限；CSR/CSC/稀疏 arrays 支持。只在独立计数副本上 sum_duplicates/eliminate_zeros，不全量 todense，不修改源存储。

## registry 与覆盖

`uns['sctidy']['qc']` 是 latest-only dict，记录 source、declared_kind、metric_version、每集合已知/未知/成员 feature 数、flag 列、公式和 partial interpretation；不存映射表/DataFrame/不支持的 None 值。已有任一输出列或 qc 记录要求 overwrite=True；非 dict namespace 即使覆盖也拒绝。覆盖只替换八列与 qc 记录，其他 uns/source/defaults 和旧 qc: 命名空间均保留。

root/sources/defaults/登记项必须结构合理。所选登记 kind 非 counts/unknown 拒绝；缺失或 unknown 允许显式 source，只发一次 UserWarning：数值检查不证明原始计数。记录 declared_kind='unknown'，不伪造登记或来源。

## 可直接执行的合成线性示例

只用真实内部注释库作参考；表达完全合成。无需读取假路径，不保存分析结果。AnnotateScFeatures 仅注释主 var；raw 有独立轴时应先准备该轴自己的 flag。

```python
import numpy as np
import pandas as pd
from sctidy.object_io import create_sc_object
from sctidy.sc_features import annotate_sc_features
from sctidy.sc_qc import calculate_qc

# TP53 / MT-CYB / 明确未知 ID；以下 counts 不是科研数据。
obj = create_sc_object(
    np.array([[2, 3, 5], [0, 0, 4], [0, 0, 0]], dtype=np.int64),
    obs_ids=['synthetic_c1', 'synthetic_c2', 'synthetic_zero'],
    feature_ids=['TP53', 'MT-CYB', 'SCTIDY_UNKNOWN_FEATURE'],
    obs=pd.DataFrame(index=['synthetic_c1', 'synthetic_c2', 'synthetic_zero']),
    var=pd.DataFrame(index=['TP53', 'MT-CYB', 'SCTIDY_UNKNOWN_FEATURE']),
)
annotated = annotate_sc_features(obj, species='human', from_type='SYMBOL')
qc = calculate_qc(annotated, source='X')
assert qc.meta.nCount_RNA.tolist() == [10, 4, 0]
assert qc.meta.nFeature_RNA.tolist() == [3, 1, 0]
np.testing.assert_allclose(qc.meta.pct_mt, [30., 0., np.nan], equal_nan=True)
np.testing.assert_allclose(qc.meta.pct_mt_unknown, [50., 100., np.nan], equal_nan=True)
assert 'nCount_RNA' not in annotated.meta
# 同实现 wrapper 写法（从未写 QC 的 annotated 出发）
qc_wrapper = annotated.CalculateQC(source='X')
pd.testing.assert_frame_equal(qc.meta, qc_wrapper.meta)
```

Scanpy 版本 `scanpy_workflow.calculate_scanpy_qc`（原名 `calculate_qc`，已更名以免与本函数重名）保留其 bool/nonmissing qc_vars、percent_top、copy 与 qc: 输出及 per-feature scope；与本缺失感知八列接口不同。CalculateQC 本身不实现 PreviewQC、MAD、绘图、percent_top、保存或过滤；过滤由独立 FilterQC API 负责。两者不互为别名。
