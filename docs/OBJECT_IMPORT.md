# ScTidyObject 与导入

`AnnData` 是唯一容器，`ScTidyObject` 是薄门面，真实数据与表达仍在原生 `.adata`（`.X`、`.layers` 等）中；不要求 `.X` 为空。`adata.uns['sctidy']` 可登记 sources、reductions、defaults 与 import 报告，`schema_version='1.0'` 是登记 schema 版本，不是自定义文件格式。缺少来源信息时保留 `unknown`，不根据数值或对象名称伪造来源。

构造 `ScTidyObject(adata, *, copy=False, validate='basic')` 默认只持有原生对象引用，不修改或自动登记它；`copy=True` 完整复制 AnnData，可能有显著内存成本。`validate='basic'` 检查基础结构，`'strict'` 另检查登记项与物理矩阵/身份列一致，`False` 跳过 wrapper 校验（仍执行输入类型、backed 与基础结构检查）。`.meta` 和 `.features` 是原生可写 obs/var 引用，可绕过 wrapper 校验；`.idents` 返回独立 Series。`expression`、`embedding`、`results` 返回原生矩阵/表/值，不包装为新容器。类提供读取访问、`validate`、`SetIdents`、`SetDefaultSource`，基础输入检查/feature annotation/CalculateQC/FilterQC，以及部分分析 verbs；具体列表见 [API_REFERENCE.md](API_REFERENCE.md)。修改型 setter/verb 默认 `inplace=False`，返回持有独立 AnnData 的新 wrapper（结果需接收）；`inplace=True` 修改并返回自身。

dplyr/Seurat 风格的元数据 verbs（`obj.metadata`、`obj["col"]`、`filter`/`select`/`mutate`/`subset`/`fetch`/`count`/`group_by`/`summarise`，及 `sctidy.verbs` 管道函数）见 [TIDY_VERBS.md](TIDY_VERBS.md)。

## 基础输入检查

创建或导入对象后，可调用只读 `sc_input.check_sc_input`（或 `ScTidyObject.CheckScInput`）检查显式来源、轴 ID、身份列及注释上下文。它不修改对象、不把来源声明当作科学验证，也不执行 QC、注释或 doublet。问题表格式、source 解析与合成示例见 [SC_INPUT_CHECK.md](SC_INPUT_CHECK.md)。

## Feature annotation

基础流程第 2 项提供 `ScTidyObject.AnnotateScFeatures` 与同实现函数 `sc_features.annotate_sc_features`；仅标注主 var，不改变 feature ID、矩阵或 raw.var。默认复制，原位保留原生引用；优先推荐一次构建、共享的离线 SQLite OrgDb 索引，见 [GENE_ANNOTATION_DB.md](GENE_ANNOTATION_DB.md)；参数与内部 SQLite 注释入口见 [SC_FEATURE_ANNOTATION.md](SC_FEATURE_ANNOTATION.md)。

## CalculateQC

基础第 3 项 `obj.CalculateQC(*, source, overwrite=False, inplace=False)` 转发独立 `sc_qc.calculate_qc`，原生 AnnData 也可直接调用函数。显式 source 不改 default；默认完整复制、原位返回自身且保留矩阵/raw/layers/图引用。仅 obs 八列和 latest qc 记录，三类源轴 flag 的 NA 不当 0，raw 不借主 var。完整语义与合成 counts 创建→注释→QC 示例见 [CALCULATE_QC.md](CALCULATE_QC.md)。CalculateQC 本身不执行过滤；独立 FilterQC 见下节。明确不实现 PreviewQC，不改变旧 scanpy_workflow 接口。

## FilterQC

基础第 4 项 `obj.FilterQC(...)` 转发独立 `sc_qc_filter.filter_qc`；完整签名、MAD/fixed、missing audit 与对象子集契约见 [FILTER_QC.md](FILTER_QC.md)。默认返回独立 wrapper；原位 wrapper 替换 `_adata`，native AnnData 原位保持身份并依赖 AnnData `_inplace_subset_obs` 私有 API。描述性 QC 不等同正式检验或 doublet；不实现 PreviewQC、doublet、normalize，不改变旧 Scanpy API。

## 创建 counts 对象

`create_sc_object(counts, *, obs=None, var=None, obs_ids=None, feature_ids=None)` 接受 obs×features 原生方向的实数计数矩阵，不转置、不归一化、不做 QC/filter，也不保存文件。DataFrame 的 index/columns 是矩阵轴 ID；与之同时提供的显式 ID 必须完全同序。NumPy/sparse 矩阵必须显式提供两个 ID 序列，metadata index 不能替代矩阵轴 ID。ID 仅接受唯一、非空、非缺失字符串；基因版本和 GEM 后缀按原值保留。

`obs`/`var` 如提供必须是 DataFrame，index 与对应 ID 集合严格相等（可乱序并按矩阵轴重排），列名须唯一合法；重复 symbol 值允许。未提供 metadata 时创建仅含 index 的空表。counts 必须是二维 ndarray、SciPy sparse 或 numeric DataFrame，且值有限、非负、整数（整数 float 可用）；拒绝空轴、bool、复数、字符串和 fractional/NA/Inf。稀疏输入保持稀疏，不改输入；`X`、`layers['counts']`、metadata 与输入彼此独立。新对象登记 X 和 `layer:counts` 为 counts，默认 source 为 `layer:counts`。

```python
import numpy as np
import pandas as pd
from sctidy.object_io import create_sc_object

counts = pd.DataFrame([[4, 0], [1, 7]], index=['cell-A', 'cell-B'], columns=['ENSG1.2', 'ENSG2'])
obs = pd.DataFrame({'batch': ['day1', 'day2']}, index=['cell-B', 'cell-A'])
obj = create_sc_object(counts, obs=obs)
print(obj.adata.shape)  # (2, 2), obs-by-features

# Array/sparse input has no labels; supply the matrix-axis IDs explicitly.
obj2 = create_sc_object(np.array([[4, 0], [1, 7]]), obs_ids=['cell-A', 'cell-B'], feature_ids=['ENSG1.2', 'ENSG2'])
```

该入口新建独立矩阵和 metadata；它不改变 `ScTidyObject(adata, copy=False)` 的既有引用语义，后者默认持有传入 AnnData。首版目标包含单细胞 RNA 与空间转录组；当前先实现单细胞流程，空间读取和专用分析后续接入，通用对象不将所有 obs 绑定为细胞。本文不宣称空间已实现，也不承诺 R 导入无损往返或 velocity 已验证。

## 调用

```python
from sctidy.object_io import read_sc_object

input_path = "/path/to/data/filtered_feature_bc_matrix"
obj = read_sc_object(input_path, format="auto")
print(obj)
from sctidy.object_display import glimpse
glimpse(obj.meta)
obj.adata
```

把完整输入路径直接赋给 `input_path`，按下文规则给所需参数；不在文档中提供或执行真实数据。

### 列名标准化（`rename_columns=True`）

`read_sc_object`（全部 data_type，含 bulk 的 `samples=` 表）与 `read_sc_objects` 默认 `rename_columns=True`，读入后把 obs/var 元数据列名改为 ScTidy 规范名；`rename_columns=False` 只做语法规则：obs/var 列名中每个 `.` 改为 `_`（`percent.mt` → `percent_mt`，`RNA_snn_res.0.5` → `RNA_snn_res_0_5`），不用固定 QC 名，也不做下述聚类、scanpy QC、细胞周期/Scrublet 改名与 QC 成对合并；撞名同样报错，同样发 `ColumnsRenamedWarning` 并在 uns 记录映射，无改动不警告。同一规则可单独调用：`column_names.standardize_column_names(data, *, default_assay=None)`（AnnData、ScTidyObject 或 DataFrame；返回副本，不改输入）。规则：`.` → `_`（固定 `percent.mt/rb/ribo/hb` → `pct_mt/rb/rb/hb`）；Seurat `{graph}_snn_res.{r}` → `seurat_louvain_res_{r}`（状态 `inferred`：Seurat `FindClusters` 默认 algorithm 1 = Louvain；多个 graph 时默认 assay 的 graph 用标准名，其余加 graph 前缀如 `SCT_seurat_louvain_res_0_5`，默认 assay 未知则全部加前缀；`seurat_clusters` 保留）；scanpy `leiden`/`louvain` 列按 `uns[key]['params']['resolution']` 改为 `scanpy_{algorithm}_res_{r}`，`uns[key]` 与 `uns[key + '_colors']` 随之移动（无 resolution 则保留并警告）；scanpy 细胞 QC `total_counts`/`n_genes_by_counts`/`pct_counts_{mt,ribo,hb}` → `nCount_{assay}`/`nFeature_{assay}`/`pct_{mt,rb,hb}`，有 counts（`layers['counts']` 或整数 X）时重算核对（一致 `verified`，不一致不改名并警告，无 counts `unverified`），旧式 `n_counts`/`n_genes` 仅在核对一致且目标列不存在时改名；QC 成对列（`percent.mt` + `pct_counts_mt` → `pct_mt`，`percent.rb`/`percent.ribo` + `pct_counts_ribo` → `pct_rb`，`percent.hb` + `pct_counts_hb` → `pct_hb`，已有 `nCount_{assay}` + `total_counts`，已有 `nFeature_{assay}` + `n_genes_by_counts`）同时存在且 scanpy 列会改为目标名时，数值一致（rtol 1e-5、atol 1e-6、NaN 相等）则合并：保留已是目标名的列，否则保留 Seurat 列，置于目标名下，删除 scanpy 列（状态 `merged`；可用 counts 核对且通过时保留列为 `verified`）；数值不一致报错，给出最大绝对差、可能原因（在 normalized/log X 上计算、两次计算间过滤了基因、基因集定义不同）及处理办法（先删除或改名其中一列，或 `rename_columns=False` 读取）；scanpy 列未通过 counts 核对时保留原名，不构成成对冲突；`S_score`/`G2M_score`/`phase` → `S_Score`/`G2M_Score`/`Phase`，`doublet_score` → `scrublet_score`，布尔 `predicted_doublet` → `scrublet_class`（`singlet`/`doublet`）。用户列、scanpy 附加列（`log1p_*`、`total_counts_mt`、`pct_counts_in_top_N_genes`）、基因级 var QC、uns 结果及 obsm/obsp/layers 键不改。bulk 对象只用 `.` → `_` 规则。目标名已存在时报错并列出两列。每次读取发一个 `ColumnsRenamedWarning`（`UserWarning` 子类）列出 old → new 及状态；无改动不警告。映射记于 `uns['sctidy']['import']['renamed_columns']`（`obs`、`var`、`status`、`not_renamed`；DataFrame 用 `attrs['renamed_columns']`），推断的聚类列另记于 `uns['sctidy']['cluster_columns']`（导入的 Seurat 聚类列 `graph_type='snn'`、`use_rep=None`；导入的 scanpy 聚类列 `use_rep` 取其 neighbors 字典的 `params['use_rep']`）。Seurat 导入额外记录 `import['default_assay']`。分析函数不接受旧名别名，报错提示规范名与 `standardize_column_names`。

## Seurat 输入（`read_sc_object`）

```python
from sctidy.object_io import read_sc_object
obj = read_sc_object(
    '/path/to/trusted.rds',
    rscript='/path/to/Rscript',   # optional; see Rscript lookup order below
)
# Existing UMAP/PCA/other embeddings are retained by default; none are computed.
# To skip embeddings and the missing-UMAP warning: reductions=False.
# Optional explicit mapping; data is NOT assumed to be log1p.
# obj = read_sc_object('/path/to/trusted.RData', object_name='seu',
#                      assay='RNA', data_layer='data', reductions=True)
```

Seurat 对象统一经 `read_sc_object(path, *, object_name=None, assay=None, counts_layer=None, data_layer=None, scale_layer=None, x=None, reductions=None, feature_policy=None, rscript=None, timeout=None, ...)`（Seurat 对象上 None 取 Seurat 默认：`counts_layer='counts'`、`x='counts'`、`reductions=True`、`feature_policy='strict'`、`timeout=120`） 读取，返回一个 `ScTidyObject`，默认不保存、不修改输入。仅读取**可信** `.rds/.RData/.rda`：R 反序列化可以执行代码，隔离 load 环境不是安全沙箱。RData 载入独立环境；仅一个 Seurat 对象时可自动选中（忽略非 Seurat 旁注），多个 Seurat 必须指定 `object_name`。SCE/普通矩阵走同一入口的通用 R 路径，Seurat 专用参数对其显式传入时报错。

默认选择 Seurat `DefaultAssay`；assay 是独立特征空间，不映射为 AnnData layer。counts 必需且须为有限非负整数；不会从 data 伪造 counts。表达矩阵默认只读取 counts（现有降维 embeddings 另行默认保留），`.X` 与 `layers['counts']` 独立存储，符合 `create_sc_object` 的副本规则。可显式给 `data_layer`/`scale_layer` 精确来源名称，分别映射到 `layers['data']`/`layers['scale']`；`x` 可为 counts/data/scale，后两者要求相应显式选择。data 和 scale 的语义登记 unknown，尤其不自动声明 log1p。可选矩阵不会默认加载或制造巨大副本。

支持 Seurat v4 `Assay` 与 v5 `Assay5`。保留原 feature ID（不注释、合并或改名）、Seurat cell 顺序、完整 meta.data（列名按上文 `rename_columns` 规则标准化）、选定 assay 的 feature metadata、factor levels/ordered/NA、integer/logical 缺失与 active identities。ident 放入不冲突的 `active_ident[_...]`，报告记录其列名。中文、分号、tab 和字面量 NA 经 typed UTF-8 JSON 保留，不使用 CSV。list/其他不支持元数据类型拒绝；日期转换为字符串并报告类型损失。counts 必须覆盖对象全部 cells 和 assay 全部 features，保持 counts feature 顺序；可选矩阵只允许同一轴集合，可按 ID 重排，不填零、不丢失变异基因子集。不同轴的 scale.data 明确报错，用户应在 Seurat 端显式处理或不选它。

Seurat v5 在 `counts_layer='counts'` 且缺少精确 counts 时，才尝试按 available layers 顺序稀疏拼接 `counts.*`：每层 feature/cell ID 必须唯一、非空、非缺失；各层 features 必须与选定 assay 同集；cells 必须互斥且合并后恰好覆盖对象全部 cells。features 按 assay 顺序、cells 按全对象顺序重排。精确 counts 存在时优先，不自动拼接其他层；显式选择部分层仍须全轴，不会触发拼接。重复层名、重叠/缺失 cells 始终拒绝。默认 `feature_policy='strict'` 继续拒绝不同 feature 集合，不填零。用户可显式选择 `feature_policy='union'`：按 feature 并集对齐、对各来源层不存在的 feature 填 0；并集必须恰好覆盖 assay 全部 features，输出按 assay feature 顺序，不丢基因。这是用户选择的 **Seurat-compatible representation 策略假设，不是缺失测量已知为零的科学事实**。不求和、不取首层、不混 counts/data，不改变显式部分层的全轴约束；data/scale 不获得填零豁免。生产桥不调用 JoinLayers 或修改原 RDS。单/批入口均默认 `reductions=True`：保留全部现有 embeddings 到 `obsm['X_<name>']`，名称原样保留，按 barcode 对齐；缺失、重复或无效 barcode 明确报错，不当作缺 UMAP。只识别精确、区分大小写的 Seurat reduction 名 `umap`（映射标准 `X_umap`）；`UMAP`、`custom_umap` 或源名称 `X_umap` 分别保留为 `X_UMAP`、`X_custom_umap`、`X_X_umap`，不自动重命名，不猜测二维矩阵就是 UMAP。缺少精确 `umap` 时，每对象发一次清晰 `UserWarning`，包含源文件及内部对象名（如适用），并记录在 import report 的 `warnings`；即使没有任何降维也继续成功读取。已有 PCA/其他 embeddings 仍保留，从不计算新降维或 UMAP。显式 `reductions=False` 跳过 embeddings 及缺 UMAP 检查，不发缺 UMAP 警告。不读取 loadings。

`uns['sctidy']['import']` 列出 selected assay、available/unconverted assays/layers、retained/dropped/warnings；`counts_sources` 记录实际来源层列表，`counts_joined` 标记是否拼接，`counts_axis_order` 记录 feature/cell 顺序规则，`feature_policy` 记录严格/并集策略，`counts_feature_coverage` 记录每层 feature/cell 数量、ID 及缺失 feature ID（不生成每 cell 缺失掩码），`missing_feature_semantics` 明确零填充的表示假设。已拼接来源层不列为 unconverted。多 assay、graphs、spatial/images、misc、tools、commands、loadings 及其他 Seurat 专有状态不转换；不是无损 Seurat↔AnnData 桥。R 只用于 IO，复用既有稀疏 Matrix Market/typed JSON 桥，不依赖 rpy2；仅低维 embeddings 转 dense。Rscript 使用 argv 和 `--vanilla`，非 shell 拼接；依赖缺失、R 失败、超时明确报错，成功/失败/超时都清理临时目录。`timeout` 默认 120 秒，可显式调整。历史单层科研对照不代表 split 验证。一次经授权的 GSE166555 只读对照确认 6,588 cells × 19,951 assay features；三个 counts 层分别为 17,972、18,779、16,110 features。默认 strict 仍拒绝；显式 union 已与内存副本原生 SeuratObject 5.3.0 `JoinLayers` 及独立 ID 映射稀疏 oracle 全元素一致，12 列 cell metadata、20 列 feature metadata、NA/levels/身份与全部 PCA/Harmony/UMAP embeddings 一致，输入前后 SHA256 相同。JoinLayers 的缺层 feature 零填充仍只是表示语义，不证明未测量值为零。

## 批量 Seurat 入口（`read_sc_objects`）

`read_sc_objects(paths, *, object_names=None, assay=None, counts_layer='counts', data_layer=None, scale_layer=None, x='counts', reductions=True, feature_policy='strict', rscript=None, timeout=120)` 返回一个 `dict[str, ScTidyObject]`，每个对象独立，不合并、不将 Seurat 内部 layers 拆成对象、不并行、不自动保存、不注释或改 ID。单对象 `read_sc_object` 合同不变，遇到 RDS list 仍拒绝。

```python
from sctidy.object_io import read_sc_objects
objects = read_sc_objects('/path/to/named-list.rds')
objects = read_sc_objects('/path/to/multiple.RData', object_names=['sample_a'])
objects = read_sc_objects({'control': '/path/to/control.rds',
                              'treated': '/path/to/treated.rds'})
# For collection files in a multi-file call, select exact namespaced keys.
objects = read_sc_objects({'run1': '/path/to/named-list.rds'},
                              object_names=['run1::sample_a'])
```

- 单个路径：RDS 顶层单 Seurat 使用文件 stem 作为稳定 key；命名 list 使用其内部名称；RData 使用 workspace 对象名。单 Seurat 的 key 可用 `{'自定名称': path}` 显式覆盖。
- mapping 或路径序列：单 Seurat RDS 的 key 为 mapping 名或文件 stem；内部多对象（含长度为一的 list/RData）始终使用 `文件名::对象名`，不因对象数改变规则。序列的 stem 必须唯一，冲突时用显式 mapping。空白、重复名称及含保留分隔符 `::` 的名称拒绝，不自动 make-unique，不猜测。
- RDS list 必须非空，所有元素均为 Seurat，且有唯一非空名称；嵌套、混合或未命名 list 即使选择其中有效项也拒绝。RData 在隔离环境 load，只选择顶层 Seurat，非 Seurat 旁注忽略；至少有一个 Seurat。`uns['sctidy']['import']['batch_selection']` 记录 key、available、selected 和 ignored 对象名；隔离环境**不是安全沙箱**，只读取可信文件。
- `object_names` 为最终 key 的非空唯一字符串序列，按给定顺序返回；缺失、重复或选中不可转换对象均报错，不静默跳过。默认读取全部。文件/对象转换出错时整次 raise，含文件及对象上下文，不返回部分成功 dict；已发出的转换 warnings 可能仍可见。
- assay/counts/data/scale/x/reductions/rscript/timeout 与单入口语义相同，所有对象共享这些显式选项；每对象 counts 全轴；split 默认同 feature 集合，显式 `feature_policy='union'` 时采用并集零填充表示策略并记录 coverage。GSE166555 的不同 feature split 已在该授权只读对照中支持该显式策略。
- 先逐文件读取目录信息，再逐对象复用同一 R 稀疏/typed JSON 转换桥。R 的序列化格式仍需每次反序列化整个源容器，**不是磁盘流式读取**；不会预先导出整份对象列表或创建全部矩阵交换副本，但多对象文件会重复反序列化，耗时可能增加。`timeout` 是每次 R 调用的上限（含目录发现及逐对象转换），不是整批总时限。返回 dict 仍将全部结果保留在内存中，调用方须预留总内存。
- 不修改输入，成功/失败/超时均清理内部临时目录；Rscript 使用安全 argv 和 `--vanilla`，没有 shell 插值；现有脚本打包规则覆盖本实现，无新增依赖。

## Seurat 导入后的显式 H5AD 往返

```python
import anndata as ad
from sctidy.object_io import read_sc_object

# No automatic saving occurs during import.
obj.adata.write_h5ad('/path/to/imported.h5ad')
native = ad.read_h5ad('/path/to/imported.h5ad')
restored = read_sc_object('/path/to/imported.h5ad')
```

R character metadata 在导入时使用 **unordered pandas Categorical**，而不是 object 或 nullable StringDtype；类别为实际出现的非缺失文本（顺序不代表 R factor levels）。这是明确的 dtype 边界，不把 R character 伪称为 factor。字面量 `NA`、空字符串、中文和真正缺失分别保留；全缺失字符列使用空 categories。这样原生 `write_h5ad` 可以保存全缺失字符列，且不会在写入时悄悄改变导入字符列 dtype；无需修改 `anndata.settings.allow_write_nullable_strings`。R factor 仍按源 levels/ordered 保留，包括未使用水平；integer/logical 仍为 nullable Int64/boolean，不转字符串、不填零。用户自行添加的 nullable StringDtype 不在此表示保证内，须遵循所用 AnnData 版本的显式 opt-in 规则。

完整 `uns['sctidy']` 使用原生 H5AD 支持的嵌套 mapping、标量与同质列表。读回后列表可能成为 ndarray（包括空列表），Python 容器类型不承诺原样恢复，但每个字段、顺序和值必须保留；没有保留字哨兵或字符串转义，因此字面值不会与编码标记碰撞。本桥产生的报告不使用 None 或 list-of-dict；未引入通用 uns 编解码器。用户额外添加的任意嵌套对象、None、异质列表/list-of-dict 等仍受原生 AnnData 版本限制，不保证可逆，不能把原生保存不报错当作无损证明；不支持的写入应处理原生异常，不得删字段后冒称完整报告。往返只指 **RDS → AnnData → H5AD → AnnData**，不是 Seurat 写回，也不恢复未转换的 Seurat 状态。

测试比较写入前独立快照与原生/公共 reader 的完整矩阵、typed obs/var、全部 embeddings、registry/import report；不是只检查保存成功。X 与 counts 在读回后仍独立。不同轴 scale 继续拒绝，split strict/显式 union 的原有规则不变。

## 支持来源

- `.h5ad`：通过原生 AnnData reader 读取并保留原生内容，包括未知的 `.X`；不强制增加或重排表达矩阵。可选 `source_kind='counts'` 会验证 `.X` 为有限、非负整数值，`unknown` 不改变矩阵位置。原生 `write_h5ad` 可继续使用；格式兼容性仍受 AnnData 类型与版本边界约束。
- 10x MTX 目录：支持 `matrix.mtx[.gz]`、`features.tsv[.gz]` 或 `genes.tsv[.gz]`、`barcodes.tsv[.gz]`；按 feature×cell 转为细胞×feature CSR。`10x` 登记 counts；重复 feature ID 报错，不自动 make-unique 或聚合，feature 第二列保留为 `gene_name`。
- 10x HDF5：使用 Scanpy reader；保留 gene ID 为 var index、原 feature 名称为 `gene_name`，并提供 `counts` layer。重复 gene ID 报错。
- 显式散 MTX：提供 `matrix_file`、`feature_file`、`barcode_file` 和 `orientation='features_by_cells'` 或 `'cells_by_features'`。矩阵保持稀疏，不转 dense。
- CSV/TSV named matrix：首列为 feature 或 cell ID、其余列为另一轴 ID；必须显式提供方向。CSV/TSV 矩阵本身是 dense 输入，读取时有相应内存成本；转换后存为 CSR。重复 ID 报错，不聚合 duplicate gene ID。
- metadata：提供 `metadata_file` 与 `metadata_id_column`（默认 `obs_id`），ID 必须唯一且与矩阵 cell ID 完全相同，再按矩阵顺序对齐。ID 列按字符串读入；非 ID 的空字段为缺失，字面量 `NA` 保留为字符串。CSV/TSV 无法恢复 R factor levels/ordered 属性。
- RDS/RData/rda：只接受受信的 Seurat、SingleCellExperiment 或数值 dense/sparse matrix。RDS 可直接是单个支持对象；只要文件中存有多个对象（包括不支持对象）就必须指定 `object_name`；缺失名称列出全部可选对象，指定不支持类型则明确拒绝。Seurat/SCE 有多个 assay 时必须明确 `assay`；矩阵必须显式指定 `orientation`。R 序列化不是安全沙箱，不接受任意 R 对象或任意目录。

R 桥可通过 `rscript` 指定 Rscript；未指定时按源码探测 `Rscript`，并检查现有固定路径。R 侧需要 `SeuratObject`、`SingleCellExperiment`（及其 SummarizedExperiment）、`Matrix`、`jsonlite`；这些是 R 依赖，不是 Python 包。本实现不需要 zellkonverter 或 pyreadr，也不会安装依赖。导入报告记录 retained、dropped、warnings，并对报告项发出 warning。非对齐 layers 不导入；images、graphs、commands、其他 assays、SCE altExps 等不支持/不保留，不承诺 Seurat 无损往返。无法确认的来源一律登记 unknown。

R bridge 在 `TemporaryDirectory` 内以 Matrix Market 矩阵和 typed JSON manifest 传递数据；这是内部临时交换，不是公开文件格式或新的持久存储格式。

自动识别目录仅接受唯一无歧义的受支持输入：一个 h5ad、一个 10x H5，或完整 MTX 三件套。多个候选或不完整目录明确报错，不扫描任意目录。